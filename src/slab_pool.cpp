#include "elastic_pin/slab_pool.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace elastic_pin {

namespace {
void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}
}  // namespace

// --- SlabLease ---

SlabLease::~SlabLease() {
  if (pool_) {
    pool_->release_immediate(slab_id_);
  }
}

SlabLease::SlabLease(SlabLease&& other) noexcept
    : pool_(other.pool_), slab_id_(other.slab_id_), ptr_(other.ptr_), size_(other.size_) {
  other.pool_ = nullptr;
  other.ptr_ = nullptr;
  other.size_ = 0;
}

SlabLease& SlabLease::operator=(SlabLease&& other) noexcept {
  if (this != &other) {
    if (pool_) pool_->release_immediate(slab_id_);
    pool_ = other.pool_;
    slab_id_ = other.slab_id_;
    ptr_ = other.ptr_;
    size_ = other.size_;
    other.pool_ = nullptr;
    other.ptr_ = nullptr;
    other.size_ = 0;
  }
  return *this;
}

void SlabLease::release_on_stream(cudaStream_t stream) {
  if (!pool_) return;
  auto* p = pool_;
  size_t id = slab_id_;
  pool_ = nullptr;
  ptr_ = nullptr;
  size_ = 0;
  p->release_on_stream(id, stream);
}

void SlabLease::release_now() {
  if (!pool_) return;
  auto* p = pool_;
  size_t id = slab_id_;
  pool_ = nullptr;
  ptr_ = nullptr;
  size_ = 0;
  p->release_immediate(id);
}

// --- ElasticPinPool ---

ElasticPinPool::ElasticPinPool(const PoolConfig& cfg) : cfg_(cfg) {
  if (cfg_.num_slabs == 0) {
    throw std::invalid_argument("PoolConfig::num_slabs must be > 0");
  }
  check_cuda(cudaSetDevice(cfg_.device_id), "cudaSetDevice");
  check_cuda(cudaStreamCreateWithFlags(&h2d_stream_, cudaStreamNonBlocking), "create h2d_stream");
  check_cuda(cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking), "create d2h_stream");

  const size_t usable_bytes = cfg_.num_slabs * kSlabSizeBytes;
  raw_mmap_len_ = usable_bytes + kSlabSizeBytes;
  raw_mmap_ = ::mmap(nullptr, raw_mmap_len_, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw_mmap_ == MAP_FAILED) {
    raw_mmap_ = nullptr;
    throw std::runtime_error("mmap failed for ElasticPinPool virtual arena");
  }
  uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_mmap_);
  uintptr_t aligned_addr = (raw_addr + kSlabSizeBytes - 1) & ~(kSlabSizeBytes - 1);
  aligned_base_ = reinterpret_cast<void*>(aligned_addr);

  ::madvise(aligned_base_, usable_bytes, MADV_HUGEPAGE);

  slabs_.resize(cfg_.num_slabs);
  for (size_t i = 0; i < cfg_.num_slabs; ++i) {
    slabs_[i].id = i;
    slabs_[i].ptr = static_cast<char*>(aligned_base_) + i * kSlabSizeBytes;
    slabs_[i].state = SlabState::RECLAIMED;
  }

  free_events_.reserve(64);
  for (int i = 0; i < 32; ++i) {
    cudaEvent_t ev = nullptr;
    check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
    free_events_.push_back(ev);
  }

  if (cfg_.pre_pin_all) {
    for (size_t i = 0; i < cfg_.num_slabs; ++i) {
      if (!prepin_one(i, /*is_init=*/true)) {
        throw std::runtime_error("Failed to pre-pin slab " + std::to_string(i));
      }
    }
  }

  psi_monitor_ = std::make_unique<PsiMonitor>(
      cfg_.psi_path, cfg_.psi_stall_us, cfg_.psi_window_us,
      cfg_.reclaim_watermark_mb, cfg_.safe_watermark_mb,
      cfg_.psi_some_threshold_pct);

  if (cfg_.enable_bg_daemon) {
    reclaim_thread_ = std::thread(&ElasticPinPool::reclaim_loop, this);
    prepin_thread_ = std::thread(&ElasticPinPool::prepin_loop, this);
  }
}

ElasticPinPool::~ElasticPinPool() {
  stop_.store(true, std::memory_order_release);
  prepin_cv_.notify_all();
  if (prepin_thread_.joinable()) prepin_thread_.join();
  if (reclaim_thread_.joinable()) reclaim_thread_.join();

  {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& e : in_flight_events_) {
      cudaEventSynchronize(e.event);
      free_events_.push_back(e.event);
    }
    in_flight_events_.clear();

    for (auto& s : slabs_) {
      if (s.state == SlabState::SOFT_PINNED || s.state == SlabState::ACTIVE_DMA) {
        cudaHostUnregister(s.ptr);
        s.state = SlabState::RECLAIMED;
      }
    }
    for (cudaEvent_t ev : free_events_) {
      cudaEventDestroy(ev);
    }
    free_events_.clear();
  }

  if (h2d_stream_) cudaStreamDestroy(h2d_stream_);
  if (d2h_stream_) cudaStreamDestroy(d2h_stream_);
  if (raw_mmap_)   ::munmap(raw_mmap_, raw_mmap_len_);
}

void ElasticPinPool::lru_insert_front_locked(SlabMeta& s) {
  if (s.in_lru) return;
  lru_.push_front(s.id);
  s.lru_it = lru_.begin();
  s.in_lru = true;
}

void ElasticPinPool::lru_remove_locked(SlabMeta& s) {
  if (!s.in_lru) return;
  lru_.erase(s.lru_it);
  s.in_lru = false;
}

cudaEvent_t ElasticPinPool::pop_event_locked() {
  if (!free_events_.empty()) {
    cudaEvent_t ev = free_events_.back();
    free_events_.pop_back();
    return ev;
  }
  cudaEvent_t ev = nullptr;
  check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
  return ev;
}

cudaError_t ElasticPinPool::pin_slab_unlocked(void* ptr) {
  volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
  for (size_t off = 0; off < kSlabSizeBytes; off += 4096) {
    p[off] = 0;
  }
  return cudaHostRegister(ptr, kSlabSizeBytes, cudaHostRegisterDefault);
}

cudaError_t ElasticPinPool::unpin_and_drop_unlocked(void* ptr) {
  cudaError_t err = cudaHostUnregister(ptr);
  if (err != cudaSuccess) return err;
  ::madvise(ptr, kSlabSizeBytes, MADV_DONTNEED);
  return cudaSuccess;
}

SlabLease ElasticPinPool::acquire(size_t slab_id) {
  if (slab_id >= cfg_.num_slabs) {
    throw std::out_of_range("slab_id out of range");
  }

  std::unique_lock<std::mutex> lk(mu_);
  SlabMeta& s = slabs_[slab_id];

  while (true) {
    if (s.state == SlabState::PINNING || s.state == SlabState::RECLAIMING) {
      cv_.wait(lk);
      continue;
    }
    if (s.state == SlabState::SOFT_PINNED) {
      lru_remove_locked(s);
      s.state = SlabState::ACTIVE_DMA;
      s.active_leases = 1;
      stat_cache_hits_.fetch_add(1, std::memory_order_relaxed);
      return SlabLease(this, slab_id, s.ptr, kSlabSizeBytes);
    }
    if (s.state == SlabState::ACTIVE_DMA) {
      s.active_leases++;
      stat_cache_hits_.fetch_add(1, std::memory_order_relaxed);
      return SlabLease(this, slab_id, s.ptr, kSlabSizeBytes);
    }
    s.state = SlabState::PINNING;
    void* ptr = s.ptr;
    lk.unlock();

    cudaError_t err = pin_slab_unlocked(ptr);

    lk.lock();
    if (err != cudaSuccess) {
      s.state = SlabState::RECLAIMED;
      cv_.notify_all();
      check_cuda(err, "cudaHostRegister (demand pin)");
    }
    s.state = SlabState::ACTIVE_DMA;
    s.active_leases = 1;
    current_pinned_slabs_++;
    stat_demand_pins_.fetch_add(1, std::memory_order_relaxed);
    cv_.notify_all();
    return SlabLease(this, slab_id, ptr, kSlabSizeBytes);
  }
}

void ElasticPinPool::release_immediate(size_t slab_id) {
  std::lock_guard<std::mutex> lk(mu_);
  SlabMeta& s = slabs_[slab_id];
  if (s.active_leases > 0) {
    s.active_leases--;
    if (s.active_leases == 0 && s.state == SlabState::ACTIVE_DMA) {
      s.state = SlabState::SOFT_PINNED;
      lru_insert_front_locked(s);
    }
  }
}

void ElasticPinPool::release_on_stream(size_t slab_id, cudaStream_t stream) {
  std::lock_guard<std::mutex> lk(mu_);
  cudaEvent_t ev = pop_event_locked();
  check_cuda(cudaEventRecord(ev, stream), "cudaEventRecord (lease)");
  in_flight_events_.push_back(InFlightEvent{ev, slab_id});
  stat_dma_leases_.fetch_add(1, std::memory_order_relaxed);
}

size_t ElasticPinPool::poll_events() {
  std::lock_guard<std::mutex> lk(mu_);
  return poll_events_locked();
}

size_t ElasticPinPool::poll_events_locked() {
  size_t completed = 0;
  size_t i = 0;
  while (i < in_flight_events_.size()) {
    cudaError_t status = cudaEventQuery(in_flight_events_[i].event);
    if (status == cudaSuccess) {
      cudaEvent_t ev = in_flight_events_[i].event;
      size_t id = in_flight_events_[i].slab_id;

      in_flight_events_[i] = in_flight_events_.back();
      in_flight_events_.pop_back();
      free_events_.push_back(ev);

      SlabMeta& s = slabs_[id];
      if (s.active_leases > 0) {
        s.active_leases--;
        if (s.active_leases == 0 && s.state == SlabState::ACTIVE_DMA) {
          s.state = SlabState::SOFT_PINNED;
          lru_insert_front_locked(s);
        }
      }
      completed++;
    } else if (status == cudaErrorNotReady) {
      i++;
    } else {
      check_cuda(status, "cudaEventQuery");
    }
  }
  return completed;
}

bool ElasticPinPool::prepin_one(size_t slab_id, bool is_init, bool* did_pin) {
  if (did_pin) *did_pin = false;
  if (slab_id >= cfg_.num_slabs) return false;

  void* ptr = nullptr;
  {
    std::lock_guard<std::mutex> lk(mu_);
    SlabMeta& s = slabs_[slab_id];
    if (s.state != SlabState::RECLAIMED) return true;
    s.state = SlabState::PINNING;
    ptr = s.ptr;
  }

  cudaError_t err = pin_slab_unlocked(ptr);

  {
    std::lock_guard<std::mutex> lk(mu_);
    SlabMeta& s = slabs_[slab_id];
    if (err != cudaSuccess) {
      s.state = SlabState::RECLAIMED;
      cv_.notify_all();
      return false;
    }
    s.state = SlabState::SOFT_PINNED;
    lru_insert_front_locked(s);
    current_pinned_slabs_++;
    if (is_init) {
      stat_init_pins_.fetch_add(1, std::memory_order_relaxed);
    } else {
      stat_bg_prepins_.fetch_add(1, std::memory_order_relaxed);
    }
    if (did_pin) *did_pin = true;
    cv_.notify_all();
  }
  return true;
}

void ElasticPinPool::prepin_async(size_t slab_id) {
  if (slab_id >= cfg_.num_slabs) return;
  {
    std::lock_guard<std::mutex> lk(prepin_mu_);
    prepin_queue_.push_back(slab_id);
  }
  prepin_cv_.notify_one();
}

size_t ElasticPinPool::reclaim_now(size_t max_slabs) {
  size_t reclaimed = 0;

  for (size_t k = 0; k < max_slabs; ++k) {
    size_t victim_id = 0;
    void* victim_ptr = nullptr;

    {
      std::lock_guard<std::mutex> lk(mu_);
      if (k == 0) poll_events_locked();

      if (lru_.empty() || current_pinned_slabs_ <= cfg_.min_pinned_slabs) {
        break;
      }
      victim_id = lru_.back();
      SlabMeta& s = slabs_[victim_id];
      lru_remove_locked(s);
      s.state = SlabState::RECLAIMING;
      victim_ptr = s.ptr;
    }

    cudaError_t err = unpin_and_drop_unlocked(victim_ptr);

    {
      std::lock_guard<std::mutex> lk(mu_);
      SlabMeta& s = slabs_[victim_id];
      if (err == cudaSuccess) {
        s.state = SlabState::RECLAIMED;
        if (current_pinned_slabs_ > 0) current_pinned_slabs_--;
        stat_bg_reclaims_.fetch_add(1, std::memory_order_relaxed);
        reclaimed++;
      } else {
        s.state = SlabState::SOFT_PINNED;
        lru_insert_front_locked(s);
      }
      cv_.notify_all();
    }
  }
  return reclaimed;
}

void ElasticPinPool::reclaim_loop() {
  cudaSetDevice(cfg_.device_id);

  while (!stop_.load(std::memory_order_acquire)) {
    PressureSample sample = psi_monitor_->wait_and_sample(cfg_.monitor_poll_ms);
    poll_events();

    if (sample.under_pressure) {
      pressure_active_.store(true, std::memory_order_release);
      stat_psi_wakeups_.fetch_add(1, std::memory_order_relaxed);
      reclaim_now(cfg_.reclaim_batch_slabs);
    } else if (sample.safe_to_prepin) {
      bool was_pressured = pressure_active_.exchange(false, std::memory_order_acq_rel);
      if (was_pressured) {
        prepin_cv_.notify_all();
      }
    }
  }
}

void ElasticPinPool::prepin_loop() {
  cudaSetDevice(cfg_.device_id);
  size_t burst_count = 0;

  while (!stop_.load(std::memory_order_acquire)) {
    size_t slab_id = 0;
    bool more_queued = false;
    {
      std::unique_lock<std::mutex> lk(prepin_mu_);
      prepin_cv_.wait(lk, [&]() {
        return stop_.load(std::memory_order_acquire) ||
               (!prepin_queue_.empty() && !pressure_active_.load(std::memory_order_acquire));
      });
      if (stop_.load(std::memory_order_acquire)) break;
      slab_id = prepin_queue_.front();
      prepin_queue_.pop_front();
      more_queued = !prepin_queue_.empty();
    }

    if (!pressure_active_.load(std::memory_order_acquire)) {
      bool did_pin = false;
      prepin_one(slab_id, /*is_init=*/false, &did_pin);
      if (did_pin && cfg_.prepin_pace_burst > 0 && cfg_.prepin_pace_delay_us > 0) {
        burst_count++;
        if (burst_count >= cfg_.prepin_pace_burst) {
          burst_count = 0;
          if (more_queued && !stop_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::microseconds(cfg_.prepin_pace_delay_us));
          }
        }
      }
    }
  }
}

SlabState ElasticPinPool::slab_state(size_t slab_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  return slabs_.at(slab_id).state;
}

PoolStats ElasticPinPool::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  PoolStats st{};
  st.cache_hits = stat_cache_hits_.load(std::memory_order_relaxed);
  st.demand_pins = stat_demand_pins_.load(std::memory_order_relaxed);
  st.init_pins = stat_init_pins_.load(std::memory_order_relaxed);
  st.bg_prepins = stat_bg_prepins_.load(std::memory_order_relaxed);
  st.bg_reclaims = stat_bg_reclaims_.load(std::memory_order_relaxed);
  st.dma_leases = stat_dma_leases_.load(std::memory_order_relaxed);
  st.psi_wakeups = stat_psi_wakeups_.load(std::memory_order_relaxed);
  st.psi_epoll_active = psi_monitor_ ? psi_monitor_->epoll_active() : false;

  for (const auto& s : slabs_) {
    if (s.state == SlabState::ACTIVE_DMA) {
      st.active_dma_slabs++;
      st.pinned_slabs++;
    } else if (s.state == SlabState::SOFT_PINNED) {
      st.pinned_slabs++;
    } else if (s.state == SlabState::RECLAIMED) {
      st.reclaimed_slabs++;
    }
  }
  return st;
}

}  // namespace elastic_pin
