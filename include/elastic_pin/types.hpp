#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace elastic_pin {

constexpr size_t kSlabSizeBytes = 2ULL * 1024 * 1024;  // 2 MiB aligned to Linux THP

enum class SlabState : uint8_t {
  RECLAIMED = 0,   // Virtual address reserved, physical backing dropped (MADV_DONTNEED)
  PINNING,         // Transient: faulting THP + cudaHostRegister (outside pool mutex)
  SOFT_PINNED,     // Pinned & idle in LRU; zero-cost reuse, eligible for reclamation
  ACTIVE_DMA,      // Leased by CPU or in-flight GPU cudaEvent; immune to reclamation
  RECLAIMING,      // Transient: cudaHostUnregister + MADV_DONTNEED (outside pool mutex)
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

struct PoolConfig {
  size_t num_slabs = 512;              // Default 1 GiB virtual pool (512 x 2 MiB)
  size_t min_pinned_slabs = 32;        // Protected hot floor (default 64 MiB)
  bool pre_pin_all = false;            // Pre-pin entire pool on construction
  int device_id = 0;                   // Target CUDA device

  // Memory pressure hysteresis (in MiB)
  double reclaim_watermark_mb = 3072.0;  // Start reclaiming below this MemAvailable
  double safe_watermark_mb = 4096.0;     // Resume background pre-pinning above this
  size_t reclaim_batch_slabs = 32;       // 64 MiB per background reclaim cycle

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
  uint64_t cache_hits = 0;       // acquire() hit SOFT_PINNED or ACTIVE_DMA
  uint64_t demand_pins = 0;      // acquire() had to synchronously pin RECLAIMED slab
  uint64_t init_pins = 0;        // slabs pinned during pool construction (pre_pin_all)
  uint64_t bg_prepins = 0;       // slabs pinned asynchronously by prepin worker
  uint64_t bg_reclaims = 0;      // slabs reclaimed (Unreg + MADV_DONTNEED)
  uint64_t dma_leases = 0;       // async cudaEvent-backed releases
  uint64_t psi_wakeups = 0;      // pressure events observed by PsiMonitor
  size_t pinned_slabs = 0;       // current SOFT_PINNED + ACTIVE_DMA slabs
  size_t active_dma_slabs = 0;   // current ACTIVE_DMA slabs
  size_t reclaimed_slabs = 0;    // current RECLAIMED slabs
  bool psi_epoll_active = false; // true if kernel EPOLLPRI trigger succeeded
};

}  // namespace elastic_pin
