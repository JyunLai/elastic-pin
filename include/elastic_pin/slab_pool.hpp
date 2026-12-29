#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "elastic_pin/psi_monitor.hpp"
#include "elastic_pin/types.hpp"

namespace elastic_pin {

class ElasticPinPool;

class SlabLease {
 public:
  SlabLease() = default;
  SlabLease(ElasticPinPool* pool, size_t slab_id, void* ptr, size_t size, bool readonly)
      : pool_(pool), slab_id_(slab_id), ptr_(ptr), size_(size), readonly_(readonly) {}
  ~SlabLease();

  SlabLease(const SlabLease&) = delete;
  SlabLease& operator=(const SlabLease&) = delete;

  SlabLease(SlabLease&& other) noexcept;
  SlabLease& operator=(SlabLease&& other) noexcept;

  void* data() const { return ptr_; }
  const void* cdata() const { return ptr_; }
  size_t size() const { return size_; }
  size_t slab_id() const { return slab_id_; }
  bool valid() const { return pool_ != nullptr; }
  bool readonly() const { return readonly_; }

  void release_on_stream(cudaStream_t stream);
  void release_now();

 private:
  ElasticPinPool* pool_ = nullptr;
  size_t slab_id_ = 0;
  void* ptr_ = nullptr;
  size_t size_ = 0;
  bool readonly_ = false;
};

class SlabRangeLease {
 public:
  SlabRangeLease() = default;
  SlabRangeLease(ElasticPinPool* pool, size_t first_slab, size_t count,
                 void* base_ptr, size_t total_bytes, bool readonly)
      : pool_(pool),
        first_slab_(first_slab),
        count_(count),
        base_ptr_(base_ptr),
        total_bytes_(total_bytes),
        readonly_(readonly) {}
  ~SlabRangeLease();

  SlabRangeLease(const SlabRangeLease&) = delete;
  SlabRangeLease& operator=(const SlabRangeLease&) = delete;

  SlabRangeLease(SlabRangeLease&& other) noexcept;
  SlabRangeLease& operator=(SlabRangeLease&& other) noexcept;

  void* data() const { return base_ptr_; }
  const void* cdata() const { return base_ptr_; }
  size_t first_slab() const { return first_slab_; }
  size_t count() const { return count_; }
  size_t size() const { return total_bytes_; }
  bool valid() const { return pool_ != nullptr; }
  bool readonly() const { return readonly_; }

  void release_on_stream(cudaStream_t stream);
  void release_now();

 private:
  ElasticPinPool* pool_ = nullptr;
  size_t first_slab_ = 0;
  size_t count_ = 0;
  void* base_ptr_ = nullptr;
  size_t total_bytes_ = 0;
  bool readonly_ = false;
};

class ElasticPinPool {
 public:
  explicit ElasticPinPool(const PoolConfig& cfg);
  ~ElasticPinPool();

  ElasticPinPool(const ElasticPinPool&) = delete;
  ElasticPinPool& operator=(const ElasticPinPool&) = delete;

  SlabLease acquire(size_t slab_id);
  SlabRangeLease acquire_range(size_t first_slab, size_t count);
  SlabRangeLease try_acquire_range_if_pinned(size_t first_slab, size_t count,
                                             bool prepin_on_miss = true);
  const void* host_base_ptr() const noexcept { return aligned_base_; }
  bool try_acquire_host_range_raw(size_t first_slab, size_t count,
                                  bool prepin_on_miss = false);
  void release_host_range_raw(size_t first_slab, size_t count);
  void prepin_async(size_t slab_id);
  void prepin_range_async(size_t first_slab, size_t count);
  size_t reclaim_now(size_t max_slabs);
  size_t poll_events();

  void set_eviction_policy(EvictionPolicy policy);
  EvictionPolicy eviction_policy() const;

  void set_pressure_prepin_mode(PressurePrepinMode mode);
  PressurePrepinMode pressure_prepin_mode() const;

  cudaStream_t h2d_stream() const { return h2d_stream_; }
  cudaStream_t d2h_stream() const { return d2h_stream_; }

  SlabState slab_state(size_t slab_id) const;
  size_t slab_valid_bytes(size_t slab_id) const;
  PoolStats stats() const;
  size_t num_slabs() const { return cfg_.num_slabs; }
  size_t total_valid_bytes() const { return total_valid_bytes_; }
  BackingMode backing_mode() const { return cfg_.backing_mode; }
  bool using_readonly_register() const { return use_readonly_register_; }
  bool pressure_active() const { return pressure_active_.load(std::memory_order_acquire); }

 private:
  friend class SlabLease;
  friend class SlabRangeLease;

  struct SlabMeta {
    size_t id = 0;
    void* ptr = nullptr;
    size_t valid_bytes = kSlabSizeBytes;
    size_t reg_bytes = kSlabSizeBytes;
    size_t file_offset = 0;
    SlabState state = SlabState::RECLAIMED;
    uint32_t active_leases = 0;
    bool in_lru = false;
    std::list<size_t>::iterator lru_it;
    uint32_t lfu_freq = 0;
    uint64_t lfu_last_seq = 0;
  };

  struct InFlightEvent {
    cudaEvent_t event = nullptr;
    size_t first_slab = 0;
    size_t count = 1;
  };

  struct SlabOp {
    size_t id = 0;
    void* ptr = nullptr;
    size_t reg_bytes = 0;
    size_t file_offset = 0;
  };

  void release_range_immediate(size_t first_slab, size_t count);
  void release_range_on_stream(size_t first_slab, size_t count, cudaStream_t stream);

  void lru_insert_front_locked(SlabMeta& s);
  void lru_remove_locked(SlabMeta& s);
  void touch_lfu_locked(SlabMeta& s);
  bool pick_victim_locked(size_t& out_victim_id);
  size_t poll_events_locked();
  cudaEvent_t pop_event_locked();

  void advise_willneed_batch_unlocked(const std::vector<SlabOp>& ops, size_t count) const;
  cudaError_t pin_slab_unlocked(void* ptr, size_t reg_bytes, size_t file_offset) const;
  cudaError_t unpin_and_drop_unlocked(void* ptr, size_t reg_bytes, size_t file_offset) const;

  void reclaim_loop();
  void prepin_loop();
  bool prepin_one(size_t slab_id, bool is_init = false, bool* did_pin = nullptr,
                  cudaError_t* out_err = nullptr);

  PoolConfig cfg_;
  void* raw_mmap_ = nullptr;
  size_t raw_mmap_len_ = 0;
  void* aligned_base_ = nullptr;
  int backing_fd_ = -1;
  size_t total_valid_bytes_ = 0;
  bool use_readonly_register_ = false;

  cudaStream_t h2d_stream_ = nullptr;
  cudaStream_t d2h_stream_ = nullptr;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::vector<SlabMeta> slabs_;
  std::list<size_t> lru_;
  size_t current_pinned_slabs_ = 0;

  std::atomic<EvictionPolicy> eviction_policy_{EvictionPolicy::LRU};
  std::atomic<PressurePrepinMode> pressure_prepin_mode_{PressurePrepinMode::FADV_WILLNEED};
  std::atomic<size_t> access_cursor_slab_{0};
  uint64_t lfu_touch_counter_ = 0;
  uint64_t lfu_access_seq_ = 0;
  size_t lfu_decay_interval_ = 256;

  std::vector<cudaEvent_t> free_events_;
  std::vector<InFlightEvent> in_flight_events_;

  std::mutex prepin_mu_;
  std::condition_variable prepin_cv_;
  std::deque<size_t> prepin_queue_;
  std::vector<uint8_t> prepin_queued_;

  std::unique_ptr<PsiMonitor> psi_monitor_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> pressure_active_{false};
  std::thread reclaim_thread_;
  std::thread prepin_thread_;

  std::atomic<uint64_t> stat_cache_hits_{0};
  std::atomic<uint64_t> stat_demand_pins_{0};
  std::atomic<uint64_t> stat_init_pins_{0};
  std::atomic<uint64_t> stat_bg_prepins_{0};
  std::atomic<uint64_t> stat_bg_swap_prepins_{0};
  std::atomic<uint64_t> stat_bg_fadvise_slabs_{0};
  std::atomic<uint64_t> stat_bg_reclaims_{0};
  std::atomic<uint64_t> stat_dma_leases_{0};
  std::atomic<uint64_t> stat_psi_wakeups_{0};
  std::atomic<uint64_t> stat_fast_path_hits_{0};
  std::atomic<uint64_t> stat_fast_path_misses_{0};
};

}  // namespace elastic_pin
