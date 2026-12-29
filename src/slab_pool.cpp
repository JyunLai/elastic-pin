#include "elastic_pin/slab_pool.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif

namespace elastic_pin {

namespace {
void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

size_t align_up(size_t val, size_t align) {
  return (val + align - 1) & ~(align - 1);
}

inline size_t cyclic_forward_dist(size_t id, size_t cursor, size_t n) {
  return (id >= cursor) ? (id - cursor) : (n - cursor + id);
}
}  // namespace

// --- SlabLease ---

SlabLease::~SlabLease() {
  if (pool_) {
    pool_->release_range_immediate(slab_id_, 1);
  }
}

SlabLease::SlabLease(SlabLease&& other) noexcept
    : pool_(other.pool_),
      slab_id_(other.slab_id_),
      ptr_(other.ptr_),
      size_(other.size_),
      readonly_(other.readonly_) {
  other.pool_ = nullptr;
  other.ptr_ = nullptr;
  other.size_ = 0;
  other.readonly_ = false;
}

SlabLease& SlabLease::operator=(SlabLease&& other) noexcept {
  if (this != &other) {
    if (pool_) pool_->release_range_immediate(slab_id_, 1);
    pool_ = other.pool_;
    slab_id_ = other.slab_id_;
    ptr_ = other.ptr_;
    size_ = other.size_;
    readonly_ = other.readonly_;
    other.pool_ = nullptr;
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.readonly_ = false;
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
  readonly_ = false;
  p->release_range_on_stream(id, 1, stream);
}

void SlabLease::release_now() {
  if (!pool_) return;
  auto* p = pool_;
  size_t id = slab_id_;
  pool_ = nullptr;
  ptr_ = nullptr;
  size_ = 0;
  readonly_ = false;
  p->release_range_immediate(id, 1);
}

// --- SlabRangeLease ---

SlabRangeLease::~SlabRangeLease() {
  if (pool_) {
    pool_->release_range_immediate(first_slab_, count_);
  }
}

SlabRangeLease::SlabRangeLease(SlabRangeLease&& other) noexcept
    : pool_(other.pool_),
      first_slab_(other.first_slab_),
      count_(other.count_),
      base_ptr_(other.base_ptr_),
      total_bytes_(other.total_bytes_),
      readonly_(other.readonly_) {
  other.pool_ = nullptr;
  other.first_slab_ = 0;
  other.count_ = 0;
  other.base_ptr_ = nullptr;
  other.total_bytes_ = 0;
  other.readonly_ = false;
}

SlabRangeLease& SlabRangeLease::operator=(SlabRangeLease&& other) noexcept {
  if (this != &other) {
    if (pool_) pool_->release_range_immediate(first_slab_, count_);
    pool_ = other.pool_;
    first_slab_ = other.first_slab_;
    count_ = other.count_;
    base_ptr_ = other.base_ptr_;
    total_bytes_ = other.total_bytes_;
    readonly_ = other.readonly_;
    other.pool_ = nullptr;
    other.first_slab_ = 0;
    other.count_ = 0;
    other.base_ptr_ = nullptr;
    other.total_bytes_ = 0;
    other.readonly_ = false;
  }
  return *this;
}

void SlabRangeLease::release_on_stream(cudaStream_t stream) {
  if (!pool_) return;
  auto* p = pool_;
  size_t first = first_slab_;
  size_t cnt = count_;
  pool_ = nullptr;
  first_slab_ = 0;
  count_ = 0;
  base_ptr_ = nullptr;
  total_bytes_ = 0;
  readonly_ = false;
  p->release_range_on_stream(first, cnt, stream);
}

void SlabRangeLease::release_now() {
  if (!pool_) return;
  auto* p = pool_;
  size_t first = first_slab_;
  size_t cnt = count_;
  pool_ = nullptr;
  first_slab_ = 0;
  count_ = 0;
  base_ptr_ = nullptr;
  total_bytes_ = 0;
  readonly_ = false;
  p->release_range_immediate(first, cnt);
}

// --- ElasticPinPool ---

ElasticPinPool::ElasticPinPool(const PoolConfig& cfg)
    : cfg_(cfg),
      eviction_policy_(cfg.eviction_policy),
      pressure_prepin_mode_(cfg.pressure_prepin_mode) {
  const size_t os_page_size = static_cast<size_t>(::sysconf(_SC_PAGESIZE));

  check_cuda(cudaSetDevice(cfg_.device_id), "cudaSetDevice");

  int ro_supported = 0;
  if (cudaDeviceGetAttribute(&ro_supported, cudaDevAttrHostRegisterReadOnlySupported,
                             cfg_.device_id) == cudaSuccess) {
    use_readonly_register_ = (ro_supported != 0);
  }

  if (cfg_.backing_mode == BackingMode::FILE_BACKED_READONLY) {
    if (cfg_.backing_file_path.empty()) {
      throw std::invalid_argument("backing_file_path is required for FILE_BACKED_READONLY");
    }
    if (cfg_.backing_file_offset % os_page_size != 0) {
      throw std::invalid_argument("backing_file_offset must be OS page-aligned");
    }
    backing_fd_ = ::open(cfg_.backing_file_path.c_str(), O_RDONLY);
    if (backing_fd_ < 0) {
      throw std::runtime_error("Failed to open backing file '" + cfg_.backing_file_path +
                               "': " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(backing_fd_, &st) != 0) {
      ::close(backing_fd_);
      backing_fd_ = -1;
      throw std::runtime_error("fstat failed on backing file");
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    if (file_size <= cfg_.backing_file_offset) {
      ::close(backing_fd_);
      backing_fd_ = -1;
      throw std::invalid_argument("backing file is empty or smaller than backing_file_offset");
    }
    const size_t avail_file_bytes = file_size - cfg_.backing_file_offset;
    const size_t max_slabs_in_file = (avail_file_bytes + kSlabSizeBytes - 1) / kSlabSizeBytes;
    if (cfg_.num_slabs == 0) {
      cfg_.num_slabs = max_slabs_in_file;
    } else if (cfg_.num_slabs > max_slabs_in_file) {
      ::close(backing_fd_);
      backing_fd_ = -1;
      throw std::invalid_argument("num_slabs exceeds backing file size");
    }
    total_valid_bytes_ = std::min(avail_file_bytes, cfg_.num_slabs * kSlabSizeBytes);
  } else {
    if (cfg_.num_slabs == 0) {
      throw std::invalid_argument("PoolConfig::num_slabs must be > 0");
    }
    total_valid_bytes_ = cfg_.num_slabs * kSlabSizeBytes;
  }

  check_cuda(cudaStreamCreateWithFlags(&h2d_stream_, cudaStreamNonBlocking), "create h2d_stream");
  check_cuda(cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking), "create d2h_stream");

  const size_t usable_bytes = cfg_.num_slabs * kSlabSizeBytes;
  raw_mmap_len_ = usable_bytes + kSlabSizeBytes;

  if (cfg_.backing_mode == BackingMode::FILE_BACKED_READONLY) {
    raw_mmap_ = ::mmap(nullptr, raw_mmap_len_, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw_mmap_ == MAP_FAILED) {
      raw_mmap_ = nullptr;
      throw std::runtime_error("mmap PROT_NONE reservation failed for file-backed pool");
    }
    uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_mmap_);
    uintptr_t aligned_addr = (raw_addr + kSlabSizeBytes - 1) & ~(kSlabSizeBytes - 1);
    aligned_base_ = reinterpret_cast<void*>(aligned_addr);

    const int map_prot = use_readonly_register_ ? PROT_READ : (PROT_READ | PROT_WRITE);
    const size_t file_map_len = align_up(total_valid_bytes_, os_page_size);
    void* mapped = ::mmap(aligned_base_, file_map_len, map_prot,
                          MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE, backing_fd_,
                          static_cast<off_t>(cfg_.backing_file_offset));
    if (mapped == MAP_FAILED) {
      ::munmap(raw_mmap_, raw_mmap_len_);
      raw_mmap_ = nullptr;
      throw std::runtime_error(std::string("file-backed MAP_FIXED failed: ") +
                               std::strerror(errno));
    }
    ::madvise(aligned_base_, file_map_len, MADV_HUGEPAGE);
  } else {
    raw_mmap_ = ::mmap(nullptr, raw_mmap_len_, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw_mmap_ == MAP_FAILED) {
      raw_mmap_ = nullptr;
      throw std::runtime_error("mmap failed for ElasticPinPool virtual arena");
    }
    uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_mmap_);
    uintptr_t aligned_addr = (raw_addr + kSlabSizeBytes - 1) & ~(kSlabSizeBytes - 1);
    aligned_base_ = reinterpret_cast<void*>(aligned_addr);

    ::madvise(aligned_base_, usable_bytes, MADV_HUGEPAGE);
  }

  slabs_.resize(cfg_.num_slabs);
  prepin_queued_.assign(cfg_.num_slabs, 0);
  lfu_decay_interval_ = cfg_.lfu_decay_interval > 0
                            ? cfg_.lfu_decay_interval
                            : std::max<size_t>(cfg_.num_slabs * 2, 256);
  for (size_t i = 0; i < cfg_.num_slabs; ++i) {
    slabs_[i].id = i;
    slabs_[i].ptr = static_cast<char*>(aligned_base_) + i * kSlabSizeBytes;
    slabs_[i].state = SlabState::RECLAIMED;

    if (cfg_.backing_mode == BackingMode::FILE_BACKED_READONLY) {
      size_t off = i * kSlabSizeBytes;
      size_t rem = total_valid_bytes_ - off;
      slabs_[i].valid_bytes = std::min(kSlabSizeBytes, rem);
      slabs_[i].reg_bytes = align_up(slabs_[i].valid_bytes, os_page_size);
      slabs_[i].file_offset = cfg_.backing_file_offset + off;
    } else {
      slabs_[i].valid_bytes = kSlabSizeBytes;
      slabs_[i].reg_bytes = kSlabSizeBytes;
      slabs_[i].file_offset = 0;
    }
  }

  free_events_.reserve(64);
  for (int i = 0; i < 32; ++i) {
    cudaEvent_t ev = nullptr;
    check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
    free_events_.push_back(ev);
  }

  if (cfg_.pre_pin_all) {
    for (size_t i = 0; i < cfg_.num_slabs; ++i) {
      cudaError_t pin_err = cudaSuccess;
      if (!prepin_one(i, /*is_init=*/true, nullptr, &pin_err)) {
        throw std::runtime_error("Failed to pre-pin slab " + std::to_string(i) + ": " +
                                 cudaGetErrorString(pin_err));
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
  if (backing_fd_ >= 0) ::close(backing_fd_);
}

void ElasticPinPool::set_eviction_policy(EvictionPolicy policy) {
  eviction_policy_.store(policy, std::memory_order_release);
  prepin_cv_.notify_all();
}

EvictionPolicy ElasticPinPool::eviction_policy() const {
  return eviction_policy_.load(std::memory_order_acquire);
}

void ElasticPinPool::set_pressure_prepin_mode(PressurePrepinMode mode) {
  pressure_prepin_mode_.store(mode, std::memory_order_release);
  prepin_cv_.notify_all();
}

PressurePrepinMode ElasticPinPool::pressure_prepin_mode() const {
  return pressure_prepin_mode_.load(std::memory_order_acquire);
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

void ElasticPinPool::touch_lfu_locked(SlabMeta& s) {
  constexpr uint32_t kMaxFreq = (1U << 30);
  if (s.lfu_freq < kMaxFreq) {
    s.lfu_freq += 1;
  }
  s.lfu_last_seq = ++lfu_access_seq_;
  lfu_touch_counter_ += 1;
  if (lfu_touch_counter_ >= lfu_decay_interval_) {
    lfu_touch_counter_ = 0;
    for (auto& slab : slabs_) {
      slab.lfu_freq >>= 1;
    }
  }
}

bool ElasticPinPool::pick_victim_locked(size_t& out_victim_id) {
  if (lru_.empty() || current_pinned_slabs_ <= cfg_.min_pinned_slabs) {
    return false;
  }

  const EvictionPolicy pol = eviction_policy_.load(std::memory_order_acquire);
  if (pol == EvictionPolicy::LRU) {
    out_victim_id = lru_.back();
    return true;
  }
  if (pol == EvictionPolicy::MRU) {
    out_victim_id = lru_.front();
    return true;
  }
  if (pol == EvictionPolicy::LFU_DECAY) {
    bool found = false;
    size_t best_id = 0;
    uint32_t best_freq = UINT32_MAX;
    uint64_t best_seq = UINT64_MAX;
    for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
      const SlabMeta& s = slabs_[*it];
      if (s.state != SlabState::SOFT_PINNED) continue;
      if (!found || s.lfu_freq < best_freq ||
          (s.lfu_freq == best_freq && s.lfu_last_seq < best_seq)) {
        found = true;
        best_id = s.id;
        best_freq = s.lfu_freq;
        best_seq = s.lfu_last_seq;
        if (best_freq == 0 && best_seq == 0) break;
      }
    }
    if (found) {
      out_victim_id = best_id;
      return true;
    }
    return false;
  }

  // CYCLIC_MIN: Walking backward from (cursor - 1) visits slabs in strictly
  // decreasing order of cyclic forward distance from cursor -> O(1) amortized!
  const size_t n = cfg_.num_slabs;
  const size_t cursor = access_cursor_slab_.load(std::memory_order_acquire) % n;
  for (size_t step = 1; step <= n; ++step) {
    size_t idx = (cursor + n - step) % n;
    if (slabs_[idx].state == SlabState::SOFT_PINNED) {
      out_victim_id = idx;
      return true;
    }
  }
  return false;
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

void ElasticPinPool::advise_willneed_batch_unlocked(const std::vector<SlabOp>& ops,
                                                    size_t count) const {
  if (cfg_.backing_mode != BackingMode::FILE_BACKED_READONLY || backing_fd_ < 0 || count == 0) {
    return;
  }
  // Coalesce contiguous file extents into minimal POSIX_FADV_WILLNEED syscalls
  size_t i = 0;
  while (i < count) {
    size_t start_off = ops[i].file_offset;
    size_t total_len = ops[i].reg_bytes;
    size_t j = i + 1;
    while (j < count && ops[j].file_offset == start_off + total_len) {
      total_len += ops[j].reg_bytes;
      j++;
    }
    ::posix_fadvise(backing_fd_, static_cast<off_t>(start_off),
                    static_cast<off_t>(total_len), POSIX_FADV_WILLNEED);
    i = j;
  }
}

cudaError_t ElasticPinPool::pin_slab_unlocked(void* ptr,
                                              size_t reg_bytes,
                                              size_t file_offset) const {
  if (cfg_.backing_mode == BackingMode::FILE_BACKED_READONLY) {
    const volatile uint8_t* p = static_cast<const volatile uint8_t*>(ptr);
    uint8_t sink = 0;
    for (size_t off = 0; off < reg_bytes; off += 4096) {
      sink ^= p[off];
    }
    (void)sink;
    const unsigned int flags =
        use_readonly_register_ ? cudaHostRegisterReadOnly : cudaHostRegisterDefault;
    cudaError_t err = cudaHostRegister(ptr, reg_bytes, flags);

    // On GeForce CoW fallback, immediately drop redundant clean OS Page Cache copy
    if (err == cudaSuccess && !use_readonly_register_ && backing_fd_ >= 0) {
      ::posix_fadvise(backing_fd_, static_cast<off_t>(file_offset),
                      static_cast<off_t>(reg_bytes), POSIX_FADV_DONTNEED);
    }
    return err;
  }

  volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
  if (cfg_.backing_mode == BackingMode::ANONYMOUS_PERSISTENT) {
    for (size_t off = 0; off < reg_bytes; off += 4096) {
      uint8_t cur = p[off];
      p[off] = cur;
    }
  } else {
    for (size_t off = 0; off < reg_bytes; off += 4096) {
      p[off] = 0;
    }
  }
  return cudaHostRegister(ptr, reg_bytes, cudaHostRegisterDefault);
}

cudaError_t ElasticPinPool::unpin_and_drop_unlocked(void* ptr,
                                                    size_t reg_bytes,
                                                    size_t file_offset) const {
  cudaError_t err = cudaHostUnregister(ptr);
  if (err != cudaSuccess) return err;

  if (cfg_.backing_mode == BackingMode::FILE_BACKED_READONLY) {
    ::madvise(ptr, reg_bytes, MADV_DONTNEED);
    if (backing_fd_ >= 0) {
      ::posix_fadvise(backing_fd_, static_cast<off_t>(file_offset),
                      static_cast<off_t>(reg_bytes), POSIX_FADV_DONTNEED);
    }
  } else if (cfg_.backing_mode == BackingMode::ANONYMOUS_PERSISTENT) {
    ::madvise(ptr, reg_bytes, MADV_PAGEOUT);
  } else {
    ::madvise(ptr, reg_bytes, MADV_DONTNEED);
  }
  return cudaSuccess;
}

SlabLease ElasticPinPool::acquire(size_t slab_id) {
  if (slab_id >= cfg_.num_slabs) {
    throw std::out_of_range("slab_id out of range");
  }

  access_cursor_slab_.store((slab_id + 1) % cfg_.num_slabs, std::memory_order_release);
  const bool is_ro = (cfg_.backing_mode == BackingMode::FILE_BACKED_READONLY);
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
      touch_lfu_locked(s);
      stat_cache_hits_.fetch_add(1, std::memory_order_relaxed);
      return SlabLease(this, slab_id, s.ptr, s.valid_bytes, is_ro);
    }
    if (s.state == SlabState::ACTIVE_DMA) {
      s.active_leases++;
      touch_lfu_locked(s);
      stat_cache_hits_.fetch_add(1, std::memory_order_relaxed);
      return SlabLease(this, slab_id, s.ptr, s.valid_bytes, is_ro);
    }
    s.state = SlabState::PINNING;
    void* ptr = s.ptr;
    size_t reg_bytes = s.reg_bytes;
    size_t valid_bytes = s.valid_bytes;
    size_t file_off = s.file_offset;
    lk.unlock();

    cudaError_t err = pin_slab_unlocked(ptr, reg_bytes, file_off);

    lk.lock();
    if (err != cudaSuccess) {
      s.state = SlabState::RECLAIMED;
      cv_.notify_all();
      check_cuda(err, "cudaHostRegister (demand pin)");
    }
    s.state = SlabState::ACTIVE_DMA;
    s.active_leases = 1;
    touch_lfu_locked(s);
    current_pinned_slabs_++;
    stat_demand_pins_.fetch_add(1, std::memory_order_relaxed);
    cv_.notify_all();
    return SlabLease(this, slab_id, ptr, valid_bytes, is_ro);
  }
}

SlabRangeLease ElasticPinPool::acquire_range(size_t first_slab, size_t count) {
  if (count == 0 || first_slab >= cfg_.num_slabs || count > cfg_.num_slabs - first_slab) {
    throw std::out_of_range("acquire_range slab bounds out of range");
  }

  access_cursor_slab_.store((first_slab + count) % cfg_.num_slabs, std::memory_order_release);
  const bool is_ro = (cfg_.backing_mode == BackingMode::FILE_BACKED_READONLY);

  std::vector<SlabOp> to_pin;
  std::vector<size_t> already_held;
  already_held.reserve(count);
  void* base_ptr = nullptr;
  size_t total_valid = 0;

  {
    std::unique_lock<std::mutex> lk(mu_);
    base_ptr = slabs_[first_slab].ptr;
    uint64_t hits = 0;
    for (size_t i = 0; i < count; ++i) {
      size_t sid = first_slab + i;
      SlabMeta& s = slabs_[sid];
      while (s.state == SlabState::PINNING || s.state == SlabState::RECLAIMING) {
        cv_.wait(lk);
      }
      if (s.state == SlabState::SOFT_PINNED) {
        lru_remove_locked(s);
        s.state = SlabState::ACTIVE_DMA;
        s.active_leases = 1;
        touch_lfu_locked(s);
        already_held.push_back(sid);
        hits++;
      } else if (s.state == SlabState::ACTIVE_DMA) {
        s.active_leases++;
        touch_lfu_locked(s);
        already_held.push_back(sid);
        hits++;
      } else {
        s.state = SlabState::PINNING;
        to_pin.push_back(SlabOp{sid, s.ptr, s.reg_bytes, s.file_offset});
      }
      total_valid += s.valid_bytes;
    }
    if (hits > 0) {
      stat_cache_hits_.fetch_add(hits, std::memory_order_relaxed);
    }
  }

  if (!to_pin.empty()) {
    advise_willneed_batch_unlocked(to_pin, to_pin.size());
    cudaError_t failed_err = cudaSuccess;
    size_t pinned_ok = 0;
    for (; pinned_ok < to_pin.size(); ++pinned_ok) {
      const auto& job = to_pin[pinned_ok];
      cudaError_t err = pin_slab_unlocked(job.ptr, job.reg_bytes, job.file_offset);
      if (err != cudaSuccess) {
        failed_err = err;
        break;
      }
    }

    if (failed_err != cudaSuccess) {
      for (size_t k = 0; k < pinned_ok; ++k) {
        unpin_and_drop_unlocked(to_pin[k].ptr, to_pin[k].reg_bytes, to_pin[k].file_offset);
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& job : to_pin) {
          slabs_[job.id].state = SlabState::RECLAIMED;
        }
        for (size_t sid : already_held) {
          SlabMeta& s = slabs_[sid];
          if (s.active_leases > 0) {
            s.active_leases--;
            if (s.active_leases == 0 && s.state == SlabState::ACTIVE_DMA) {
              s.state = SlabState::SOFT_PINNED;
              lru_insert_front_locked(s);
            }
          }
        }
        cv_.notify_all();
      }
      check_cuda(failed_err, "cudaHostRegister (demand pin range)");
    }

    {
      std::lock_guard<std::mutex> lk(mu_);
      for (const auto& job : to_pin) {
        SlabMeta& s = slabs_[job.id];
        s.state = SlabState::ACTIVE_DMA;
        s.active_leases = 1;
        touch_lfu_locked(s);
      }
      current_pinned_slabs_ += to_pin.size();
      stat_demand_pins_.fetch_add(to_pin.size(), std::memory_order_relaxed);
      cv_.notify_all();
    }
  }

  return SlabRangeLease(this, first_slab, count, base_ptr, total_valid, is_ro);
}

SlabRangeLease ElasticPinPool::try_acquire_range_if_pinned(size_t first_slab, size_t count,
                                                           bool prepin_on_miss) {
  if (count == 0 || first_slab >= cfg_.num_slabs || count > cfg_.num_slabs - first_slab) {
    throw std::out_of_range("try_acquire_range_if_pinned slab bounds out of range");
  }

  const bool is_ro = (cfg_.backing_mode == BackingMode::FILE_BACKED_READONLY);
  void* base_ptr = nullptr;
  size_t total_valid = 0;
  bool all_pinned = true;

  {
    std::lock_guard<std::mutex> lk(mu_);
    // Reap completed DMA events opportunistically without blocking
    poll_events_locked();

    for (size_t i = 0; i < count; ++i) {
      const SlabMeta& s = slabs_[first_slab + i];
      if (s.state != SlabState::SOFT_PINNED && s.state != SlabState::ACTIVE_DMA) {
        all_pinned = false;
        break;
      }
    }

    if (all_pinned) {
      base_ptr = slabs_[first_slab].ptr;
      for (size_t i = 0; i < count; ++i) {
        SlabMeta& s = slabs_[first_slab + i];
        if (s.state == SlabState::SOFT_PINNED) {
          lru_remove_locked(s);
          s.state = SlabState::ACTIVE_DMA;
          s.active_leases = 1;
        } else {
          s.active_leases++;
        }
        touch_lfu_locked(s);
        total_valid += s.valid_bytes;
      }
      access_cursor_slab_.store((first_slab + count) % cfg_.num_slabs, std::memory_order_release);
      stat_cache_hits_.fetch_add(count, std::memory_order_relaxed);
      stat_fast_path_hits_.fetch_add(1, std::memory_order_relaxed);
    } else {
      // Record LFU demand even on miss so frequently routed cold experts earn residency once pre-pinned
      for (size_t i = 0; i < count; ++i) {
        touch_lfu_locked(slabs_[first_slab + i]);
      }
      stat_fast_path_misses_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  if (!all_pinned) {
    if (prepin_on_miss) {
      prepin_range_async(first_slab, count);
    }
    return SlabRangeLease();
  }

  return SlabRangeLease(this, first_slab, count, base_ptr, total_valid, is_ro);
}

bool ElasticPinPool::try_acquire_host_range_raw(size_t first_slab, size_t count,
                                                bool prepin_on_miss) {
  if (count == 0 || first_slab >= cfg_.num_slabs || count > cfg_.num_slabs - first_slab) {
    throw std::out_of_range("try_acquire_host_range_raw slab bounds out of range");
  }

  bool all_pinned = true;
  {
    std::lock_guard<std::mutex> lk(mu_);
    poll_events_locked();
    for (size_t i = 0; i < count; ++i) {
      const SlabMeta& s = slabs_[first_slab + i];
      if (s.state != SlabState::SOFT_PINNED && s.state != SlabState::ACTIVE_DMA) {
        all_pinned = false;
        break;
      }
    }
    if (all_pinned) {
      for (size_t i = 0; i < count; ++i) {
        SlabMeta& s = slabs_[first_slab + i];
        if (s.state == SlabState::SOFT_PINNED) {
          lru_remove_locked(s);
          s.state = SlabState::ACTIVE_DMA;
          s.active_leases = 1;
        } else {
          s.active_leases++;
        }
        touch_lfu_locked(s);
      }
      stat_cache_hits_.fetch_add(count, std::memory_order_relaxed);
    } else {
      for (size_t i = 0; i < count; ++i) {
        touch_lfu_locked(slabs_[first_slab + i]);
      }
    }
  }

  if (!all_pinned && prepin_on_miss) {
    prepin_range_async(first_slab, count);
  }
  return all_pinned;
}

void ElasticPinPool::release_host_range_raw(size_t first_slab, size_t count) {
  release_range_immediate(first_slab, count);
}

void ElasticPinPool::release_range_immediate(size_t first_slab, size_t count) {
  std::lock_guard<std::mutex> lk(mu_);
  for (size_t i = 0; i < count; ++i) {
    SlabMeta& s = slabs_[first_slab + i];
    if (s.active_leases > 0) {
      s.active_leases--;
      if (s.active_leases == 0 && s.state == SlabState::ACTIVE_DMA) {
        s.state = SlabState::SOFT_PINNED;
        lru_insert_front_locked(s);
      }
    }
  }
}

void ElasticPinPool::release_range_on_stream(size_t first_slab, size_t count,
                                             cudaStream_t stream) {
  std::lock_guard<std::mutex> lk(mu_);
  cudaEvent_t ev = pop_event_locked();
  check_cuda(cudaEventRecord(ev, stream), "cudaEventRecord (lease)");
  in_flight_events_.push_back(InFlightEvent{ev, first_slab, count});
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
      size_t first = in_flight_events_[i].first_slab;
      size_t cnt = in_flight_events_[i].count;

      in_flight_events_[i] = in_flight_events_.back();
      in_flight_events_.pop_back();
      free_events_.push_back(ev);

      for (size_t k = 0; k < cnt; ++k) {
        SlabMeta& s = slabs_[first + k];
        if (s.active_leases > 0) {
          s.active_leases--;
          if (s.active_leases == 0 && s.state == SlabState::ACTIVE_DMA) {
            s.state = SlabState::SOFT_PINNED;
            lru_insert_front_locked(s);
          }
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

bool ElasticPinPool::prepin_one(size_t slab_id, bool is_init, bool* did_pin,
                                cudaError_t* out_err) {
  if (did_pin) *did_pin = false;
  if (out_err) *out_err = cudaSuccess;
  if (slab_id >= cfg_.num_slabs) return false;

  void* ptr = nullptr;
  size_t reg_bytes = 0;
  size_t file_off = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    SlabMeta& s = slabs_[slab_id];
    if (s.state != SlabState::RECLAIMED) return true;
    s.state = SlabState::PINNING;
    ptr = s.ptr;
    reg_bytes = s.reg_bytes;
    file_off = s.file_offset;
  }

  cudaError_t err = pin_slab_unlocked(ptr, reg_bytes, file_off);

  {
    std::lock_guard<std::mutex> lk(mu_);
    SlabMeta& s = slabs_[slab_id];
    if (err != cudaSuccess) {
      s.state = SlabState::RECLAIMED;
      if (out_err) *out_err = err;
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
  prepin_range_async(slab_id, 1);
}

void ElasticPinPool::prepin_range_async(size_t first_slab, size_t count) {
  if (count == 0 || first_slab >= cfg_.num_slabs) return;
  const size_t end = std::min(cfg_.num_slabs, first_slab + count);

  std::vector<size_t> missing;
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t sid = first_slab; sid < end; ++sid) {
      if (slabs_[sid].state == SlabState::RECLAIMED) {
        missing.push_back(sid);
      }
    }
  }
  if (missing.empty()) return;

  bool added = false;
  {
    std::lock_guard<std::mutex> lk(prepin_mu_);
    for (size_t sid : missing) {
      if (!prepin_queued_[sid]) {
        prepin_queued_[sid] = 1;
        prepin_queue_.push_back(sid);
        added = true;
      }
    }
  }
  if (added) {
    prepin_cv_.notify_one();
  }
}

size_t ElasticPinPool::reclaim_now(size_t max_slabs) {
  size_t reclaimed = 0;

  for (size_t k = 0; k < max_slabs; ++k) {
    size_t victim_id = 0;
    void* victim_ptr = nullptr;
    size_t victim_reg_bytes = 0;
    size_t victim_file_off = 0;

    {
      std::lock_guard<std::mutex> lk(mu_);
      if (k == 0) poll_events_locked();

      if (!pick_victim_locked(victim_id)) {
        break;
      }
      SlabMeta& s = slabs_[victim_id];
      lru_remove_locked(s);
      s.state = SlabState::RECLAIMING;
      victim_ptr = s.ptr;
      victim_reg_bytes = s.reg_bytes;
      victim_file_off = s.file_offset;
    }

    cudaError_t err = unpin_and_drop_unlocked(victim_ptr, victim_reg_bytes, victim_file_off);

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
      if (cfg_.reclaim_batch_slabs > 0) {
        reclaim_now(cfg_.reclaim_batch_slabs);
      }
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
  constexpr size_t kSwapBatch = 8;
  constexpr size_t kAdviseBatch = 256;  // Coalesce up to an entire 512 MiB layer into 1 syscall
  size_t burst_count = 0;

  std::vector<size_t> raw_batch;
  std::vector<SlabOp> victims;
  std::vector<SlabOp> targets;
  raw_batch.reserve(kAdviseBatch);
  victims.reserve(kSwapBatch);
  targets.reserve(kAdviseBatch);

  while (!stop_.load(std::memory_order_acquire)) {
    raw_batch.clear();
    bool more_queued = false;
    {
      std::unique_lock<std::mutex> lk(prepin_mu_);
      prepin_cv_.wait(lk, [&]() {
        if (stop_.load(std::memory_order_acquire)) return true;
        if (prepin_queue_.empty()) return false;
        const bool under_p = pressure_active_.load(std::memory_order_acquire);
        if (!under_p) return true;
        const auto pmode = pressure_prepin_mode_.load(std::memory_order_acquire);
        if (pmode == PressurePrepinMode::FADV_WILLNEED) return true;
        if (pmode == PressurePrepinMode::SWAP_INPLACE) {
          return eviction_policy_.load(std::memory_order_acquire) == EvictionPolicy::CYCLIC_MIN;
        }
        return false;
      });
      if (stop_.load(std::memory_order_acquire)) break;

      const bool under_p_hint = pressure_active_.load(std::memory_order_acquire);
      const auto pmode_hint = pressure_prepin_mode_.load(std::memory_order_acquire);
      const size_t max_batch =
          (under_p_hint && pmode_hint == PressurePrepinMode::FADV_WILLNEED)
              ? kAdviseBatch
              : kSwapBatch;

      while (!prepin_queue_.empty() && raw_batch.size() < max_batch) {
        size_t sid = prepin_queue_.front();
        prepin_queue_.pop_front();
        prepin_queued_[sid] = 0;
        raw_batch.push_back(sid);
      }
      more_queued = !prepin_queue_.empty();
    }

    const bool under_p = pressure_active_.load(std::memory_order_acquire);
    const EvictionPolicy pol = eviction_policy_.load(std::memory_order_acquire);
    const PressurePrepinMode pmode = pressure_prepin_mode_.load(std::memory_order_acquire);

    // --- v0.3.2 Zero-lock-contention path under pressure ---
    // Never touch cudaHostRegister/Unregister or madvise(MADV_DONTNEED) here:
    // only issue coalesced POSIX_FADV_WILLNEED so NVMe readahead overlaps GPU compute.
    if (under_p && pmode == PressurePrepinMode::FADV_WILLNEED) {
      if (cfg_.backing_mode == BackingMode::FILE_BACKED_READONLY && backing_fd_ >= 0) {
        targets.clear();
        {
          std::lock_guard<std::mutex> lk(mu_);
          const size_t n = cfg_.num_slabs;
          const size_t cursor = access_cursor_slab_.load(std::memory_order_acquire) % n;
          for (size_t sid : raw_batch) {
            if (slabs_[sid].state != SlabState::RECLAIMED) continue;
            if (pol == EvictionPolicy::CYCLIC_MIN && cyclic_forward_dist(sid, cursor, n) > n / 2) {
              continue;  // Skip stale lookahead behind cursor
            }
            targets.push_back(SlabOp{sid, slabs_[sid].ptr, slabs_[sid].reg_bytes,
                                     slabs_[sid].file_offset});
          }
        }
        if (!targets.empty()) {
          std::sort(targets.begin(), targets.end(),
                    [](const SlabOp& a, const SlabOp& b) {
                      return a.file_offset < b.file_offset;
                    });
          advise_willneed_batch_unlocked(targets, targets.size());
          stat_bg_fadvise_slabs_.fetch_add(targets.size(), std::memory_order_relaxed);
        }
      }
      continue;
    }

    if (under_p && (pmode == PressurePrepinMode::DISABLED ||
                    pol != EvictionPolicy::CYCLIC_MIN)) {
      continue;
    }

    victims.clear();
    targets.clear();
    bool is_swap_mode = false;

    {
      std::lock_guard<std::mutex> lk(mu_);
      poll_events_locked();

      const size_t n = cfg_.num_slabs;
      const size_t cursor = access_cursor_slab_.load(std::memory_order_acquire) % n;

      if (!under_p) {
        for (size_t sid : raw_batch) {
          SlabMeta& s = slabs_[sid];
          if (s.state == SlabState::RECLAIMED) {
            s.state = SlabState::PINNING;
            targets.push_back(SlabOp{sid, s.ptr, s.reg_bytes, s.file_offset});
          }
        }
      } else {
        // Optional SWAP_INPLACE mode (1-for-1 zero-net-RAM swap under CYCLIC_MIN)
        std::vector<std::pair<size_t, size_t>> cand;
        cand.reserve(raw_batch.size());
        for (size_t sid : raw_batch) {
          if (slabs_[sid].state != SlabState::RECLAIMED) continue;
          size_t dist = cyclic_forward_dist(sid, cursor, n);
          if (dist <= n / 2) {
            cand.emplace_back(dist, sid);
          }
        }
        if (!cand.empty()) {
          std::sort(cand.begin(), cand.end());
          size_t avail_budget = (current_pinned_slabs_ > cfg_.min_pinned_slabs)
                                    ? (current_pinned_slabs_ - cfg_.min_pinned_slabs)
                                    : 0;
          size_t max_pairs = std::min(cand.size(), avail_budget);
          size_t next_cand = 0;

          for (size_t step = 1; step <= n && next_cand < max_pairs; ++step) {
            size_t v_dist = n - step;
            size_t t_dist = cand[next_cand].first;
            if (v_dist <= t_dist) break;
            size_t vid = (cursor + n - step) % n;
            SlabMeta& vs = slabs_[vid];
            if (vs.state != SlabState::SOFT_PINNED) continue;

            size_t tid = cand[next_cand].second;
            SlabMeta& ts = slabs_[tid];

            lru_remove_locked(vs);
            vs.state = SlabState::RECLAIMING;
            victims.push_back(SlabOp{vid, vs.ptr, vs.reg_bytes, vs.file_offset});

            ts.state = SlabState::PINNING;
            targets.push_back(SlabOp{tid, ts.ptr, ts.reg_bytes, ts.file_offset});
            next_cand++;
          }
          is_swap_mode = !victims.empty();
        }
      }
    }

    if (targets.empty()) continue;

    size_t allowed_pins = targets.size();
    if (is_swap_mode) {
      size_t evicted_ok = 0;
      std::vector<uint8_t> v_ok(victims.size(), 0);
      for (size_t i = 0; i < victims.size(); ++i) {
        cudaError_t err = unpin_and_drop_unlocked(
            victims[i].ptr, victims[i].reg_bytes, victims[i].file_offset);
        if (err == cudaSuccess) {
          v_ok[i] = 1;
          evicted_ok++;
        }
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < victims.size(); ++i) {
          SlabMeta& vs = slabs_[victims[i].id];
          if (v_ok[i]) {
            vs.state = SlabState::RECLAIMED;
            if (current_pinned_slabs_ > 0) current_pinned_slabs_--;
            stat_bg_reclaims_.fetch_add(1, std::memory_order_relaxed);
          } else {
            vs.state = SlabState::SOFT_PINNED;
            lru_insert_front_locked(vs);
          }
        }
        for (size_t j = evicted_ok; j < targets.size(); ++j) {
          slabs_[targets[j].id].state = SlabState::RECLAIMED;
        }
        cv_.notify_all();
      }
      allowed_pins = evicted_ok;
    }

    if (allowed_pins == 0) continue;

    advise_willneed_batch_unlocked(targets, allowed_pins);

    for (size_t j = 0; j < allowed_pins; ++j) {
      const auto& t = targets[j];
      cudaError_t err = pin_slab_unlocked(t.ptr, t.reg_bytes, t.file_offset);

      {
        std::lock_guard<std::mutex> lk(mu_);
        SlabMeta& ts = slabs_[t.id];
        if (err == cudaSuccess) {
          ts.state = SlabState::SOFT_PINNED;
          lru_insert_front_locked(ts);
          current_pinned_slabs_++;
          stat_bg_prepins_.fetch_add(1, std::memory_order_relaxed);
          if (is_swap_mode) {
            stat_bg_swap_prepins_.fetch_add(1, std::memory_order_relaxed);
          }
        } else {
          ts.state = SlabState::RECLAIMED;
        }
        cv_.notify_all();
      }

      if (err == cudaSuccess && cfg_.prepin_pace_burst > 0 && cfg_.prepin_pace_delay_us > 0) {
        burst_count++;
        if (burst_count >= cfg_.prepin_pace_burst) {
          burst_count = 0;
          if ((j + 1 < allowed_pins || more_queued) && !stop_.load(std::memory_order_acquire)) {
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

size_t ElasticPinPool::slab_valid_bytes(size_t slab_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  return slabs_.at(slab_id).valid_bytes;
}

PoolStats ElasticPinPool::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  PoolStats st{};
  st.cache_hits = stat_cache_hits_.load(std::memory_order_relaxed);
  st.demand_pins = stat_demand_pins_.load(std::memory_order_relaxed);
  st.init_pins = stat_init_pins_.load(std::memory_order_relaxed);
  st.bg_prepins = stat_bg_prepins_.load(std::memory_order_relaxed);
  st.bg_swap_prepins = stat_bg_swap_prepins_.load(std::memory_order_relaxed);
  st.bg_fadvise_slabs = stat_bg_fadvise_slabs_.load(std::memory_order_relaxed);
  st.bg_reclaims = stat_bg_reclaims_.load(std::memory_order_relaxed);
  st.dma_leases = stat_dma_leases_.load(std::memory_order_relaxed);
  st.psi_wakeups = stat_psi_wakeups_.load(std::memory_order_relaxed);
  st.fast_path_hits = stat_fast_path_hits_.load(std::memory_order_relaxed);
  st.fast_path_misses = stat_fast_path_misses_.load(std::memory_order_relaxed);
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
