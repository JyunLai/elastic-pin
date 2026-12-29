#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace elastic_pin {

constexpr size_t kSlabSizeBytes = 2ULL * 1024 * 1024;  // 2 MiB aligned to Linux THP

enum class SlabState : uint8_t {
  RECLAIMED = 0,   // Virtual address reserved, physical backing dropped or paged out
  PINNING,         // Transient: faulting pages + cudaHostRegister (outside pool mutex)
  SOFT_PINNED,     // Pinned & idle in pool; zero-cost reuse, eligible for reclamation
  ACTIVE_DMA,      // Leased by CPU or in-flight GPU cudaEvent; immune to reclamation
  RECLAIMING,      // Transient: cudaHostUnregister + reclaim advise (outside pool mutex)
};

enum class BackingMode : uint8_t {
  ANONYMOUS_EPHEMERAL = 0,  // MAP_ANONYMOUS + MADV_DONTNEED (zeros on reclaim; fastest scratch)
  ANONYMOUS_PERSISTENT,     // MAP_ANONYMOUS + MADV_PAGEOUT  (preserves writable data via swap/zRAM)
  FILE_BACKED_READONLY,     // MAP_PRIVATE file + RO pin (or GeForce CoW fallback) + FADV_DONTNEED
};

enum class EvictionPolicy : uint8_t {
  LRU = 0,         // Least Recently Used (general purpose)
  MRU = 1,         // Most Recently Used (evict just-finished slabs first)
  CYCLIC_MIN = 2,  // Approximate Belady's MIN for cyclic sequential scans (LLM layers)
  LFU_DECAY = 3,   // Frequency-weighted eviction with periodic half-life decay (MoE experts)
};

enum class PressurePrepinMode : uint8_t {
  DISABLED = 0,       // Freeze background prepin worker while under pressure
  FADV_WILLNEED = 1,  // Zero-lock pure POSIX_FADV_WILLNEED async readahead (v0.3.2 default)
  SWAP_INPLACE = 2,   // 1-for-1 zero-net-RAM eviction + pre-pin (requires CYCLIC_MIN)
};

inline const char* slab_state_name(SlabState s) {
  switch (s) {
    case SlabState::RECLAIMED:   return "RECLAIMED";
    case SlabState::PINNING:     return "PINNING";
    case SlabState::SOFT_PINNED: return "SOFT_PINNED";
    case SlabState::ACTIVE_DMA:  return "ACTIVE_DMA";
    case SlabState::RECLAIMING:  return "RECLAIMING";
  }
  return "UNKNOWN";
}

inline const char* backing_mode_name(BackingMode m) {
  switch (m) {
    case BackingMode::ANONYMOUS_EPHEMERAL:  return "ANONYMOUS_EPHEMERAL";
    case BackingMode::ANONYMOUS_PERSISTENT: return "ANONYMOUS_PERSISTENT";
    case BackingMode::FILE_BACKED_READONLY: return "FILE_BACKED_READONLY";
  }
  return "UNKNOWN";
}

inline const char* eviction_policy_name(EvictionPolicy p) {
  switch (p) {
    case EvictionPolicy::LRU:        return "LRU";
    case EvictionPolicy::MRU:        return "MRU";
    case EvictionPolicy::CYCLIC_MIN: return "CYCLIC_MIN";
    case EvictionPolicy::LFU_DECAY:  return "LFU_DECAY";
  }
  return "UNKNOWN";
}

inline const char* pressure_prepin_mode_name(PressurePrepinMode m) {
  switch (m) {
    case PressurePrepinMode::DISABLED:      return "DISABLED";
    case PressurePrepinMode::FADV_WILLNEED: return "FADV_WILLNEED";
    case PressurePrepinMode::SWAP_INPLACE:  return "SWAP_INPLACE";
  }
  return "UNKNOWN";
}

struct PoolConfig {
  size_t num_slabs = 512;              // 0 = auto-size from backing file when FILE_BACKED_READONLY
  size_t min_pinned_slabs = 32;        // Protected hot floor (default 64 MiB)
  bool pre_pin_all = false;            // Pre-pin entire pool on construction
  int device_id = 0;                   // Target CUDA device

  // Backing store, eviction & pressure prepin policies
  BackingMode backing_mode = BackingMode::ANONYMOUS_EPHEMERAL;
  EvictionPolicy eviction_policy = EvictionPolicy::LRU;
  PressurePrepinMode pressure_prepin_mode = PressurePrepinMode::FADV_WILLNEED;
  std::string backing_file_path = "";  // Required when backing_mode == FILE_BACKED_READONLY
  size_t backing_file_offset = 0;      // Page-aligned byte offset into backing file

  // Memory pressure hysteresis (in MiB; overridden by make_auto_pool_config)
  double reclaim_watermark_mb = 1280.0;  // Start reclaiming below this MemAvailable
  double safe_watermark_mb = 1792.0;     // Resume unswapped background pre-pinning above this
  size_t reclaim_batch_slabs = 32;       // 64 MiB per background reclaim cycle

  // LFU_DECAY halving cadence (0 = auto: max(num_slabs * 2, 256) slab touches)
  size_t lfu_decay_interval = 0;

  // Background pre-pin pacing (mitigates mmap_lock & driver lock contention)
  size_t prepin_pace_burst = 2;          // Slabs pinned per burst before yielding
  uint32_t prepin_pace_delay_us = 1000;  // Pause between bursts (0 = unthrottled)

  // Linux PSI configuration
  bool enable_bg_daemon = true;
  std::string psi_path = "/proc/pressure/memory";
  uint32_t psi_stall_us = 50000;         // 50 ms stall trigger
  uint32_t psi_window_us = 1000000;      // in 1 s window
  double psi_some_threshold_pct = 5.0;   // Fallback polling trigger (%)
  int monitor_poll_ms = 20;              // Event reap & fallback poll cadence
};

struct PoolStats {
  uint64_t cache_hits = 0;       // acquire() / acquire_range() hit SOFT_PINNED or ACTIVE_DMA
  uint64_t demand_pins = 0;      // slabs synchronously pinned from RECLAIMED on critical path
  uint64_t init_pins = 0;        // slabs pinned during pool construction (pre_pin_all)
  uint64_t bg_prepins = 0;       // total slabs pinned asynchronously by prepin worker
  uint64_t bg_swap_prepins = 0;  // subset of bg_prepins done via 1-for-1 zero-net-RAM swap
  uint64_t bg_fadvise_slabs = 0; // slabs issued pure zero-lock POSIX_FADV_WILLNEED under pressure
  uint64_t bg_reclaims = 0;      // slabs reclaimed (background + swap + manual)
  uint64_t dma_leases = 0;       // async cudaEvent-backed releases (1 per coalesced range)
  uint64_t psi_wakeups = 0;      // pressure events observed by PsiMonitor
  uint64_t fast_path_hits = 0;   // non-blocking try_acquire_range_if_pinned hits
  uint64_t fast_path_misses = 0; // non-blocking try_acquire_range_if_pinned misses
  size_t pinned_slabs = 0;       // current SOFT_PINNED + ACTIVE_DMA slabs
  size_t active_dma_slabs = 0;   // current ACTIVE_DMA slabs
  size_t reclaimed_slabs = 0;    // current RECLAIMED slabs
  bool psi_epoll_active = false; // true if kernel EPOLLPRI trigger succeeded
};

}  // namespace elastic_pin
