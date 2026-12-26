#include <cuda_runtime.h>

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "elastic_pin/slab_pool.hpp"

using namespace elastic_pin;
using Clock = std::chrono::steady_clock;

static long long read_anon_hugepages_kb() {
  std::ifstream f("/proc/self/smaps_rollup");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("AnonHugePages:", 0) == 0) {
      return std::stoll(line.substr(14));
    }
  }
  return -1;
}

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n";         \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

int main() {
  std::cout << "====================================================================\n";
  std::cout << "  libelasticpin Milestone 2 Core Unit Tests\n";
  std::cout << "====================================================================\n";

  // --- Test 1: 2 MB Contiguous THP Arena & Retention ---
  {
    long long thp_before = read_anon_hugepages_kb();
    PoolConfig cfg;
    cfg.num_slabs = 32;          // 64 MiB
    cfg.min_pinned_slabs = 4;    // 8 MiB floor
    cfg.pre_pin_all = true;
    cfg.enable_bg_daemon = false;

    ElasticPinPool pool(cfg);
    long long thp_after = read_anon_hugepages_kb();
    double thp_delta_mb = static_cast<double>(thp_after - thp_before) / 1024.0;

    PoolStats st = pool.stats();
    std::cout << "[Test 1] Contiguous 64 MiB THP pre-pin: delta AnonHugePages = "
              << std::fixed << std::setprecision(1) << thp_delta_mb << " MiB"
              << " | pinned_slabs = " << st.pinned_slabs << "/32\n";
    CHECK(st.pinned_slabs == 32 && st.init_pins == 32 && st.bg_prepins == 0, "Expected 32 init_pins and 0 bg_prepins");
    CHECK(thp_delta_mb >= 56.0, "Expected >= 56 MiB backed by 2 MB THP");
  }

  // --- Test 2: ACTIVE_DMA Protection Against Forced Reclamation ---
  {
    PoolConfig cfg;
    cfg.num_slabs = 32;
    cfg.min_pinned_slabs = 0;  // Allow full reclaim of SOFT_PINNED
    cfg.pre_pin_all = true;
    cfg.enable_bg_daemon = false;

    ElasticPinPool pool(cfg);
    std::vector<SlabLease> active_leases;
    for (size_t i = 0; i < 8; ++i) {
      active_leases.push_back(pool.acquire(i));
    }

    size_t reclaimed = pool.reclaim_now(32);
    PoolStats st = pool.stats();
    std::cout << "[Test 2] Forced reclaim with 8 ACTIVE_DMA slabs: reclaimed = "
              << reclaimed << " (expected 24) | active_dma = " << st.active_dma_slabs << "\n";
    CHECK(reclaimed == 24, "Only the 24 SOFT_PINNED slabs should be reclaimed");
    CHECK(st.active_dma_slabs == 8, "All 8 ACTIVE_DMA slabs must survive");
    for (size_t i = 0; i < 8; ++i) {
      CHECK(pool.slab_state(i) == SlabState::ACTIVE_DMA, "Leased slab state corrupted");
    }

    // Release active leases -> should become SOFT_PINNED -> now reclaimable
    active_leases.clear();
    size_t reclaimed_rest = pool.reclaim_now(16);
    CHECK(reclaimed_rest == 8, "Released slabs should now be reclaimable");
  }

  // --- Test 3: Non-Blocking cudaEvent Lease + Full-Duplex H2D/D2H Roundtrip ---
  {
    PoolConfig cfg;
    cfg.num_slabs = 16;
    cfg.min_pinned_slabs = 0;
    cfg.pre_pin_all = false;
    cfg.enable_bg_daemon = true;
    cfg.reclaim_watermark_mb = 512.0;  // Don't trigger pressure during unit test
    cfg.safe_watermark_mb = 1024.0;

    ElasticPinPool pool(cfg);
    void* d_buf = nullptr;
    CHECK(cudaMalloc(&d_buf, kSlabSizeBytes) == cudaSuccess, "cudaMalloc failed");

    // Prepare pattern in slab 0, H2D -> GPU -> D2H into slab 1 using async event leases
    auto src = pool.acquire(0);
    std::memset(src.data(), 0xAB, kSlabSizeBytes);
    CHECK(cudaMemcpyAsync(d_buf, src.data(), kSlabSizeBytes,
                          cudaMemcpyHostToDevice, pool.h2d_stream()) == cudaSuccess,
          "H2D copy failed");
    src.release_on_stream(pool.h2d_stream());

    // Wait for H2D before D2H on the second stream
    cudaEvent_t sync_ev = nullptr;
    cudaEventCreateWithFlags(&sync_ev, cudaEventDisableTiming);
    cudaEventRecord(sync_ev, pool.h2d_stream());
    cudaStreamWaitEvent(pool.d2h_stream(), sync_ev, 0);

    auto dst = pool.acquire(1);
    std::memset(dst.data(), 0x00, kSlabSizeBytes);
    CHECK(cudaMemcpyAsync(dst.data(), d_buf, kSlabSizeBytes,
                          cudaMemcpyDeviceToHost, pool.d2h_stream()) == cudaSuccess,
          "D2H copy failed");
    dst.release_on_stream(pool.d2h_stream());

    CHECK(cudaStreamSynchronize(pool.d2h_stream()) == cudaSuccess, "D2H sync failed");

    // Let background daemon reap the completed cudaEvents
    for (int i = 0; i < 20; ++i) {
      if (pool.slab_state(0) == SlabState::SOFT_PINNED &&
          pool.slab_state(1) == SlabState::SOFT_PINNED) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    CHECK(pool.slab_state(0) == SlabState::SOFT_PINNED, "Slab 0 did not return to SOFT_PINNED");
    CHECK(pool.slab_state(1) == SlabState::SOFT_PINNED, "Slab 1 did not return to SOFT_PINNED");

    // Verify roundtrip byte integrity
    auto verify = pool.acquire(1);
    const auto* bytes = static_cast<const uint8_t*>(verify.data());
    bool match = (bytes[0] == 0xAB && bytes[kSlabSizeBytes / 2] == 0xAB &&
                  bytes[kSlabSizeBytes - 1] == 0xAB);
    CHECK(match, "H2D -> D2H roundtrip data mismatch");

    PoolStats st = pool.stats();
    std::cout << "[Test 3] Async cudaEvent H2D->D2H roundtrip: PASS | dma_leases = "
              << st.dma_leases << " | psi_epoll = "
              << (st.psi_epoll_active ? "NATIVE_EPOLLPRI" : "POLL_FALLBACK") << "\n";

    cudaEventDestroy(sync_ev);
    cudaFree(d_buf);
  }

  // --- Test 4: Background Pre-pin Latency Hiding (Cold Demand vs. Pre-pinned Hit) ---
  {
    PoolConfig cfg;
    cfg.num_slabs = 16;
    cfg.min_pinned_slabs = 0;
    cfg.pre_pin_all = false;
    cfg.enable_bg_daemon = true;
    cfg.reclaim_watermark_mb = 512.0;
    cfg.safe_watermark_mb = 1024.0;

    ElasticPinPool pool(cfg);

    // Cold acquire (synchronous demand pin)
    auto t0 = Clock::now();
    {
      auto l0 = pool.acquire(0);
    }
    double cold_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();

    // Queue async pre-pin for slabs 4..7 and wait briefly for background worker
    for (size_t i = 4; i < 8; ++i) pool.prepin_async(i);
    for (int w = 0; w < 50; ++w) {
      if (pool.slab_state(7) == SlabState::SOFT_PINNED) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(pool.slab_state(7) == SlabState::SOFT_PINNED, "Background prepin did not complete");

    // Hot acquire on pre-pinned slab
    auto t1 = Clock::now();
    {
      auto l7 = pool.acquire(7);
    }
    double hot_us = std::chrono::duration<double, std::micro>(Clock::now() - t1).count();

    std::cout << "[Test 4] Critical-path acquire latency: Cold demand-pin = "
              << std::fixed << std::setprecision(1) << cold_us << " us"
              << " -> Pre-pinned hit = " << hot_us << " us"
              << " (" << std::setprecision(1) << (cold_us / std::max(0.1, hot_us)) << "x faster)\n";
    CHECK(hot_us < cold_us * 0.2, "Pre-pinned acquire should be dramatically faster than cold pin");
  }

  std::cout << "====================================================================\n";
  std::cout << "  ALL MILESTONE 2A CORE TESTS PASSED!\n";
  std::cout << "====================================================================\n";
  return 0;
}
