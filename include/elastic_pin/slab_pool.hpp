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
  SlabLease(ElasticPinPool* pool, size_t slab_id, void* ptr, size_t size)
      : pool_(pool), slab_id_(slab_id), ptr_(ptr), size_(size) {}
  ~SlabLease();

  SlabLease(const SlabLease&) = delete;
  SlabLease& operator=(const SlabLease&) = delete;

  SlabLease(SlabLease&& other) noexcept;
  SlabLease& operator=(SlabLease&& other) noexcept;

  void* data() const { return ptr_; }
  size_t size() const { return size_; }
  size_t slab_id() const { return slab_id_; }
  bool valid() const { return pool_ != nullptr; }

  void release_on_stream(cudaStream_t stream);
  void release_now();

 private:
  ElasticPinPool* pool_ = nullptr;
  size_t slab_id_ = 0;
  void* ptr_ = nullptr;
  size_t size_ = 0;
};

class ElasticPinPool {
 public:
  explicit ElasticPinPool(const PoolConfig& cfg);
  ~ElasticPinPool();

  ElasticPinPool(const ElasticPinPool&) = delete;
  ElasticPinPool& operator=(const ElasticPinPool&) = delete;

  SlabLease acquire(size_t slab_id);
  void prepin_async(size_t slab_id);
  size_t reclaim_now(size_t max_slabs);
  size_t poll_events();

  cudaStream_t h2d_stream() const { return h2d_stream_; }
  cudaStream_t d2h_stream() const { return d2h_stream_; }

  SlabState slab_state(size_t slab_id) const;
  PoolStats stats() const;
  size_t num_slabs() const { return cfg_.num_slabs; }
  bool pressure_active() const { return pressure_active_.load(std::memory_order_acquire); }

 private:
  friend class SlabLease;

  struct SlabMeta {
    size_t id = 0;
    void* ptr = nullptr;
    SlabState state = SlabState::RECLAIMED;
    uint32_t active_leases = 0;
    bool in_lru = false;
    std::list<size_t>::iterator lru_it;
  };

  struct InFlightEvent {
    cudaEvent_t event = nullptr;
    size_t slab_id = 0;
  };

  void release_immediate(size_t slab_id);
  void release_on_stream(size_t slab_id, cudaStream_t stream);

  void lru_insert_front_locked(SlabMeta& s);
  void lru_remove_locked(SlabMeta& s);
  size_t poll_events_locked();
  cudaEvent_t pop_event_locked();

  static cudaError_t pin_slab_unlocked(void* ptr);
  static cudaError_t unpin_and_drop_unlocked(void* ptr);

  void reclaim_loop();
  void prepin_loop();
  bool prepin_one(size_t slab_id, bool is_init = false, bool* did_pin = nullptr);

  PoolConfig cfg_;
  void* raw_mmap_ = nullptr;
  size_t raw_mmap_len_ = 0;
  void* aligned_base_ = nullptr;

  cudaStream_t h2d_stream_ = nullptr;
  cudaStream_t d2h_stream_ = nullptr;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::vector<SlabMeta> slabs_;
  std::list<size_t> lru_;
  size_t current_pinned_slabs_ = 0;

  std::vector<cudaEvent_t> free_events_;
  std::vector<InFlightEvent> in_flight_events_;

  std::mutex prepin_mu_;
  std::condition_variable prepin_cv_;
  std::deque<size_t> prepin_queue_;

  std::unique_ptr<PsiMonitor> psi_monitor_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> pressure_active_{false};
  std::thread reclaim_thread_;
  std::thread prepin_thread_;

  std::atomic<uint64_t> stat_cache_hits_{0};
  std::atomic<uint64_t> stat_demand_pins_{0};
  std::atomic<uint64_t> stat_init_pins_{0};
  std::atomic<uint64_t> stat_bg_prepins_{0};
  std::atomic<uint64_t> stat_bg_reclaims_{0};
  std::atomic<uint64_t> stat_dma_leases_{0};
  std::atomic<uint64_t> stat_psi_wakeups_{0};
};

}  // namespace elastic_pin
