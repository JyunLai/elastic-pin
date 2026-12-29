#include <unistd.h>
#include <cuda_runtime.h>

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "elastic_pin/hardware.hpp"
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

static uint8_t pattern_byte(size_t slab_id, size_t offset) {
  return static_cast<uint8_t>(((slab_id * 37 + offset * 131 + 17) ^ (offset >> 8)) & 0xFF);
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
  std::cout << "  libelasticpin Portable Core Unit Tests (Tests 1 - 14)\n";
  std::cout << "====================================================================\n";

  // --- Test 1: 2 MB Contiguous THP Arena & Retention ---
  {
    long long thp_before = read_anon_hugepages_kb();
    PoolConfig cfg;
    cfg.num_slabs = 32;
    cfg.min_pinned_slabs = 4;
    cfg.pre_pin_all = true;
    cfg.enable_bg_daemon = false;

    ElasticPinPool pool(cfg);
    long long thp_after = read_anon_hugepages_kb();
    double thp_delta_mb = static_cast<double>(thp_after - thp_before) / 1024.0;

    PoolStats st = pool.stats();
    std::cout << "[Test 1] Contiguous 64 MiB THP pre-pin: delta AnonHugePages = "
              << std::fixed << std::setprecision(1) << thp_delta_mb << " MiB"
              << " | init_pins = " << st.init_pins << "/32\n";
    CHECK(st.pinned_slabs == 32 && st.init_pins == 32 && st.bg_prepins == 0,
          "Expected 32 init_pins and 0 bg_prepins");
    CHECK(thp_delta_mb >= 56.0, "Expected >= 56 MiB backed by 2 MB THP");
  }

  // --- Test 2: ACTIVE_DMA Protection Against Forced Reclamation ---
  {
    PoolConfig cfg;
    cfg.num_slabs = 32;
    cfg.min_pinned_slabs = 0;
    cfg.pre_pin_all = true;
    cfg.enable_bg_daemon = false;

    ElasticPinPool pool(cfg);
    std::vector<SlabLease> active_leases;
    for (size_t i = 0; i < 8; ++i) active_leases.push_back(pool.acquire(i));

    size_t reclaimed = pool.reclaim_now(32);
    PoolStats st = pool.stats();
    std::cout << "[Test 2] Forced reclaim with 8 ACTIVE_DMA slabs: reclaimed = "
              << reclaimed << " (expected 24) | active_dma = " << st.active_dma_slabs << "\n";
    CHECK(reclaimed == 24, "Only the 24 SOFT_PINNED slabs should be reclaimed");
    CHECK(st.active_dma_slabs == 8, "All 8 ACTIVE_DMA slabs must survive");
    for (size_t i = 0; i < 8; ++i) {
      CHECK(pool.slab_state(i) == SlabState::ACTIVE_DMA, "Leased slab state corrupted");
    }

    active_leases.clear();
    CHECK(pool.reclaim_now(16) == 8, "Released slabs should now be reclaimable");
  }

  // --- Test 3: Non-Blocking cudaEvent Lease + Full-Duplex H2D/D2H Roundtrip ---
  {
    PoolConfig cfg;
    cfg.num_slabs = 16;
    cfg.min_pinned_slabs = 0;
    cfg.pre_pin_all = false;
    cfg.enable_bg_daemon = true;
    cfg.reclaim_watermark_mb = 512.0;
    cfg.safe_watermark_mb = 1024.0;

    ElasticPinPool pool(cfg);
    void* d_buf = nullptr;
    CHECK(cudaMalloc(&d_buf, kSlabSizeBytes) == cudaSuccess, "cudaMalloc failed");

    auto src = pool.acquire(0);
    std::memset(src.data(), 0xAB, kSlabSizeBytes);
    CHECK(cudaMemcpyAsync(d_buf, src.data(), kSlabSizeBytes,
                          cudaMemcpyHostToDevice, pool.h2d_stream()) == cudaSuccess,
          "H2D copy failed");
    src.release_on_stream(pool.h2d_stream());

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

    for (int i = 0; i < 20; ++i) {
      if (pool.slab_state(0) == SlabState::SOFT_PINNED &&
          pool.slab_state(1) == SlabState::SOFT_PINNED) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    CHECK(pool.slab_state(0) == SlabState::SOFT_PINNED, "Slab 0 did not return to SOFT_PINNED");
    CHECK(pool.slab_state(1) == SlabState::SOFT_PINNED, "Slab 1 did not return to SOFT_PINNED");

    auto verify = pool.acquire(1);
    const auto* bytes = static_cast<const uint8_t*>(verify.data());
    CHECK(bytes[0] == 0xAB && bytes[kSlabSizeBytes / 2] == 0xAB && bytes[kSlabSizeBytes - 1] == 0xAB,
          "H2D -> D2H roundtrip data mismatch");

    PoolStats st = pool.stats();
    std::cout << "[Test 3] Async cudaEvent H2D->D2H roundtrip: PASS | dma_leases = "
              << st.dma_leases << " | psi_epoll = "
              << (st.psi_epoll_active ? "NATIVE_EPOLLPRI" : "POLL_FALLBACK") << "\n";

    cudaEventDestroy(sync_ev);
    cudaFree(d_buf);
  }

  // --- Test 4: Background Pre-pin Latency Hiding ---
  {
    PoolConfig cfg;
    cfg.num_slabs = 16;
    cfg.min_pinned_slabs = 0;
    cfg.pre_pin_all = false;
    cfg.enable_bg_daemon = true;
    cfg.reclaim_watermark_mb = 512.0;
    cfg.safe_watermark_mb = 1024.0;
    cfg.prepin_pace_burst = 0;
    cfg.prepin_pace_delay_us = 0;

    ElasticPinPool pool(cfg);

    auto t0 = Clock::now();
    { auto l0 = pool.acquire(0); }
    double cold_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();

    for (size_t i = 4; i < 8; ++i) pool.prepin_async(i);
    for (int w = 0; w < 50; ++w) {
      if (pool.slab_state(7) == SlabState::SOFT_PINNED) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(pool.slab_state(7) == SlabState::SOFT_PINNED, "Background prepin did not complete");

    auto t1 = Clock::now();
    { auto l7 = pool.acquire(7); }
    double hot_us = std::chrono::duration<double, std::micro>(Clock::now() - t1).count();

    std::cout << "[Test 4] Critical-path acquire latency: Cold = "
              << std::fixed << std::setprecision(1) << cold_us << " us"
              << " -> Pre-pinned hit = " << hot_us << " us"
              << " (" << (cold_us / std::max(0.1, hot_us)) << "x faster)\n";
    CHECK(hot_us < cold_us * 0.2, "Pre-pinned acquire should be much faster than cold pin");
  }

  // --- Test 5: Portable Hardware Auto-Detection & Adaptive Watermarks ---
  {
    SystemHardwareInfo hw = detect_hardware(0);
    PoolConfig auto_cfg = make_auto_pool_config(256, BackingMode::FILE_BACKED_READONLY, 0);
    std::cout << "[Test 5] Auto-detected GPU: " << hw.gpu_name
              << " (SM " << hw.compute_major << "." << hw.compute_minor
              << ", " << std::fixed << std::setprecision(0) << hw.vram_total_mb << " MiB VRAM"
              << ", " << hw.async_engine_count << " Copy Engines, RO_Reg=" << (hw.host_register_readonly_supported ? "YES" : "NO-CoW_Fallback") << ")"
              << " | Host RAM = " << hw.host_ram_total_mb << " MiB"
              << " -> Watermarks: reclaim<" << auto_cfg.reclaim_watermark_mb
              << " / safe>" << auto_cfg.safe_watermark_mb << " MiB\n";
    CHECK(hw.vram_total_mb > 0.0 && hw.host_ram_total_mb > 0.0, "Hardware detection failed");
    CHECK(auto_cfg.safe_watermark_mb > auto_cfg.reclaim_watermark_mb, "Invalid watermark hysteresis");
  }

  // --- Test 6: FILE_BACKED_READONLY Lossless Weight Reclaim (65 MiB incl. partial tail slab) ---
  {
    const std::string tmp_path = "/tmp/elastic_pin_test_weights.bin";
    const size_t full_slabs = 32;
    const size_t tail_bytes = 1ULL * 1024 * 1024;  // 1 MiB partial tail -> total 65 MiB (33 slabs)
    const size_t total_bytes = full_slabs * kSlabSizeBytes + tail_bytes;

    // Generate deterministic weight file
    {
      std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
      CHECK(out.good(), "Failed to create temporary weight file");
      std::vector<uint8_t> buf(kSlabSizeBytes);
      for (size_t s = 0; s < full_slabs + 1; ++s) {
        size_t sz = (s < full_slabs) ? kSlabSizeBytes : tail_bytes;
        for (size_t off = 0; off < sz; ++off) buf[off] = pattern_byte(s, off);
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(sz));
      }
      out.flush();
    }

    PoolConfig cfg;
    cfg.backing_mode = BackingMode::FILE_BACKED_READONLY;
    cfg.backing_file_path = tmp_path;
    cfg.num_slabs = 0;  // Auto-size from file (expect 33 slabs)
    cfg.min_pinned_slabs = 0;
    cfg.pre_pin_all = true;
    cfg.enable_bg_daemon = false;

    {
      ElasticPinPool pool(cfg);
      CHECK(pool.num_slabs() == 33, "Expected auto-sized 33 slabs for 65 MiB file");
      CHECK(pool.total_valid_bytes() == total_bytes, "Total valid bytes mismatch");
      CHECK(pool.slab_valid_bytes(32) == tail_bytes, "Tail slab valid bytes mismatch");

      // Reclaim ALL 33 slabs (cudaHostUnregister + MADV_DONTNEED + POSIX_FADV_DONTNEED)
      size_t reclaimed = pool.reclaim_now(33);
      CHECK(reclaimed == 33, "Expected all 33 file-backed slabs reclaimed");
      CHECK(pool.stats().pinned_slabs == 0, "Expected 0 pinned slabs after full reclaim");

      // Re-acquire slab 0, slab 17, and partial tail slab 32 -> DMA H2D -> GPU -> D2H -> verify bit-exact!
      void* d_buf = nullptr;
      CHECK(cudaMalloc(&d_buf, kSlabSizeBytes) == cudaSuccess, "cudaMalloc failed");
      std::vector<uint8_t> host_check(kSlabSizeBytes);

      for (size_t sid : {size_t{0}, size_t{17}, size_t{32}}) {
        auto lease = pool.acquire(sid);
        CHECK(lease.readonly(), "File-backed lease should be read-only");
        size_t expected_sz = (sid == 32) ? tail_bytes : kSlabSizeBytes;
        CHECK(lease.size() == expected_sz, "Lease size mismatch");

        CHECK(cudaMemcpyAsync(d_buf, lease.cdata(), lease.size(),
                              cudaMemcpyHostToDevice, pool.h2d_stream()) == cudaSuccess,
              "Read-only file-backed H2D DMA failed");
        CHECK(cudaStreamSynchronize(pool.h2d_stream()) == cudaSuccess, "H2D sync failed");
        lease.release_now();

        CHECK(cudaMemcpy(host_check.data(), d_buf, expected_sz, cudaMemcpyDeviceToHost) == cudaSuccess,
              "Verification D2H failed");
        for (size_t off = 0; off < expected_sz; off += 257) {
          CHECK(host_check[off] == pattern_byte(sid, off),
                "File-backed weight corrupted after reclaim + H2D DMA");
        }
        CHECK(host_check[expected_sz - 1] == pattern_byte(sid, expected_sz - 1),
              "Tail byte corrupted after reclaim + H2D DMA");
      }
      cudaFree(d_buf);
    }

    std::filesystem::remove(tmp_path);
    std::cout << "[Test 6] FILE_BACKED_READONLY 65 MiB (33 slabs incl. 1 MiB tail): "
                 "Full reclaim -> re-pin -> H2D DMA bit-exact PASS\n";
  }

  // --- Test 7: ANONYMOUS_PERSISTENT (MADV_PAGEOUT) Lossless Reclaim ---
  {
    PoolConfig cfg;
    cfg.backing_mode = BackingMode::ANONYMOUS_PERSISTENT;
    cfg.num_slabs = 8;  // 16 MiB
    cfg.min_pinned_slabs = 0;
    cfg.pre_pin_all = false;
    cfg.enable_bg_daemon = false;

    ElasticPinPool pool(cfg);
    for (size_t s = 0; s < 8; ++s) {
      auto l = pool.acquire(s);
      auto* p = static_cast<uint8_t*>(l.data());
      for (size_t off = 0; off < l.size(); ++off) p[off] = pattern_byte(s + 100, off);
    }

    size_t reclaimed = pool.reclaim_now(8);
    CHECK(reclaimed == 8, "Expected all 8 persistent slabs reclaimed via MADV_PAGEOUT");

    for (size_t s = 0; s < 8; ++s) {
      auto l = pool.acquire(s);
      const auto* p = static_cast<const uint8_t*>(l.cdata());
      for (size_t off = 0; off < l.size(); off += 4096) {
        CHECK(p[off] == pattern_byte(s + 100, off), "Persistent slab corrupted at 4KB boundary");
      }
      CHECK(p[l.size() - 1] == pattern_byte(s + 100, l.size() - 1), "Persistent tail byte corrupted");
    }

    std::cout << "[Test 7] ANONYMOUS_PERSISTENT 16 MiB (MADV_PAGEOUT): "
                 "Full reclaim -> re-pin lossless data integrity PASS\n";
  }


  // --- Test 8: Coalesced SlabRangeLease + Single Shared cudaEvent ---
  {
    PoolConfig cfg;
    cfg.num_slabs = 16;
    cfg.min_pinned_slabs = 0;
    cfg.pre_pin_all = true;
    cfg.enable_bg_daemon = false;

    ElasticPinPool pool(cfg);
    auto range = pool.acquire_range(4, 8);  // 8 slabs = 16 MiB under 1 lock
    CHECK(range.count() == 8 && range.size() == 8 * kSlabSizeBytes, "Range metadata mismatch");
    CHECK(pool.stats().active_dma_slabs == 8, "Expected 8 ACTIVE_DMA slabs");

    // Reclaim must spare all 8 range-leased slabs and only reclaim the other 8
    size_t rec = pool.reclaim_now(16);
    CHECK(rec == 8, "Range-leased slabs must be immune to reclamation");

    // Release entire 8-slab range with ONE cudaEvent_t
    range.release_on_stream(pool.h2d_stream());
    CHECK(cudaStreamSynchronize(pool.h2d_stream()) == cudaSuccess, "Stream sync failed");
    pool.poll_events();

    PoolStats st = pool.stats();
    CHECK(st.dma_leases == 1, "Expected 1 coalesced cudaEvent lease for all 8 slabs");
    CHECK(st.active_dma_slabs == 0 && st.pinned_slabs == 8, "All 8 slabs should return to SOFT_PINNED");
    std::cout << "[Test 8] Coalesced SlabRangeLease (8 slabs -> 1 cudaEvent): PASS | dma_leases = "
              << st.dma_leases << "\n";
  }

  // --- Test 9: Cyclic Scan Thrashing Resistance (LRU vs CYCLIC_MIN) ---
  {
    auto run_cyclic_sim = [](EvictionPolicy pol) -> uint64_t {
      PoolConfig cfg;
      cfg.num_slabs = 16;         // Working set = 16 slabs
      cfg.min_pinned_slabs = 0;
      cfg.eviction_policy = pol;
      cfg.pre_pin_all = false;
      cfg.enable_bg_daemon = false;
      ElasticPinPool pool(cfg);

      constexpr size_t kCap = 12; // RAM can hold 12 of 16 slabs (75%)
      for (int pass = 0; pass < 4; ++pass) {
        for (size_t sid = 0; sid < 16; ++sid) {
          if (pool.slab_state(sid) == SlabState::RECLAIMED && pool.stats().pinned_slabs >= kCap) {
            pool.reclaim_now(1);
          }
          auto l = pool.acquire(sid);
        }
      }
      return pool.stats().cache_hits;
    };

    uint64_t lru_hits = run_cyclic_sim(EvictionPolicy::LRU);
    uint64_t cmin_hits = run_cyclic_sim(EvictionPolicy::CYCLIC_MIN);
    std::cout << "[Test 9] Cyclic scan (12/16 RAM cap, 4 passes): LRU hits = "
              << lru_hits << "/48 (0%) vs CYCLIC_MIN hits = "
              << cmin_hits << "/48 (" << std::fixed << std::setprecision(1)
              << (cmin_hits / 48.0 * 100.0) << "%)\n";
    CHECK(lru_hits == 0, "Expected pure LRU to thrash with 0 steady-state hits");
    CHECK(cmin_hits == 36, "Expected CYCLIC_MIN to hit 75% (36/48) steady-state");
  }


  // --- Test 10: Zero-Net-RAM 1-for-1 Swap Pre-Pin under Pressure (CYCLIC_MIN) ---
  {
    const std::string swap_file = "/tmp/ep_test_swap_32mb.bin";
    {
      std::ofstream ofs(swap_file, std::ios::binary | std::ios::trunc);
      std::vector<uint8_t> chunk(kSlabSizeBytes, 0x5A);
      for (int i = 0; i < 16; ++i) {
        chunk[0] = static_cast<uint8_t>(i);
        ofs.write(reinterpret_cast<const char*>(chunk.data()), chunk.size());
      }
    }

    PoolConfig cfg;
    cfg.num_slabs = 16;
    cfg.min_pinned_slabs = 0;
    cfg.backing_mode = BackingMode::FILE_BACKED_READONLY;
    cfg.backing_file_path = swap_file;
    cfg.eviction_policy = EvictionPolicy::CYCLIC_MIN;
    cfg.pressure_prepin_mode = PressurePrepinMode::SWAP_INPLACE;
    cfg.pre_pin_all = false;
    cfg.enable_bg_daemon = true;
    cfg.reclaim_watermark_mb = 9999999.0;  // Force pressure_active_ = true
    cfg.safe_watermark_mb = 9999999.0;
    cfg.reclaim_batch_slabs = 0;           // Isolate prepin_loop's 1-for-1 swap
    cfg.prepin_pace_burst = 0;
    cfg.prepin_pace_delay_us = 0;
    cfg.monitor_poll_ms = 5;

    {
      ElasticPinPool pool(cfg);
      // Pin slabs 0..11 (12 slabs = 24 MiB)
      for (size_t sid = 0; sid < 12; ++sid) {
        auto l = pool.acquire(sid);
      }
      // Wait for PsiMonitor to enter pressure_active_
      for (int t = 0; t < 200 && !pool.pressure_active(); ++t) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      CHECK(pool.pressure_active(), "Expected pool to enter pressure_active_");

      // Advance cursor to 8 by accessing slab 7 (slabs 4..7 are furthest behind cursor)
      { auto l = pool.acquire(7); }

      // Enqueue upcoming RECLAIMED slabs 12..15 (forward distance 4..7 from cursor 8)
      pool.prepin_range_async(12, 4);

      for (int t = 0; t < 400 && pool.stats().bg_swap_prepins < 4; ++t) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }

      PoolStats st = pool.stats();
      CHECK(st.bg_swap_prepins == 4, "Expected 4 zero-net-RAM swap prepins under pressure");
      CHECK(st.pinned_slabs == 12, "Pinned count must stay strictly 12 (net RAM delta = 0)");
      for (size_t sid = 12; sid < 16; ++sid) {
        CHECK(pool.slab_state(sid) == SlabState::SOFT_PINNED, "Target slab should be pre-pinned");
      }
      for (size_t sid = 4; sid < 8; ++sid) {
        CHECK(pool.slab_state(sid) == SlabState::RECLAIMED, "Furthest-future slab should be swapped out");
      }
      for (size_t sid = 8; sid < 12; ++sid) {
        CHECK(pool.slab_state(sid) == SlabState::SOFT_PINNED, "Near-future slab must NOT be evicted");
      }
      std::cout << "[Test 10] Pressure 1-for-1 Swap Pre-Pin (CYCLIC_MIN + FADV_WILLNEED): PASS | "
                << "swaps = " << st.bg_swap_prepins << " | pinned = " << st.pinned_slabs
                << "/12 (net +0 MiB)\n";
    }
    ::unlink(swap_file.c_str());
  }


  // --- Test 11: Zero-Lock Pure POSIX_FADV_WILLNEED under Pressure ---
  {
    const std::string fadv_file = "/tmp/ep_test_fadv_32mb.bin";
    {
      std::ofstream ofs(fadv_file, std::ios::binary | std::ios::trunc);
      std::vector<uint8_t> chunk(kSlabSizeBytes, 0xA5);
      for (int i = 0; i < 16; ++i) {
        chunk[0] = static_cast<uint8_t>(i);
        ofs.write(reinterpret_cast<const char*>(chunk.data()), chunk.size());
      }
    }

    PoolConfig cfg;
    cfg.num_slabs = 16;
    cfg.min_pinned_slabs = 0;
    cfg.backing_mode = BackingMode::FILE_BACKED_READONLY;
    cfg.backing_file_path = fadv_file;
    cfg.eviction_policy = EvictionPolicy::CYCLIC_MIN;
    cfg.pressure_prepin_mode = PressurePrepinMode::FADV_WILLNEED;
    cfg.pre_pin_all = false;
    cfg.enable_bg_daemon = true;
    cfg.reclaim_watermark_mb = 9999999.0;  // Force pressure_active_ = true
    cfg.safe_watermark_mb = 9999999.0;
    cfg.reclaim_batch_slabs = 0;           // Keep pinned slabs stable
    cfg.monitor_poll_ms = 5;

    {
      ElasticPinPool pool(cfg);
      for (size_t sid = 0; sid < 8; ++sid) {
        auto l = pool.acquire(sid);
      }
      for (int t = 0; t < 200 && !pool.pressure_active(); ++t) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      CHECK(pool.pressure_active(), "Expected pool to enter pressure_active_");

      // Cursor is at 8; request upcoming RECLAIMED slabs 8..11
      pool.prepin_range_async(8, 4);
      for (int t = 0; t < 400 && pool.stats().bg_fadvise_slabs < 4; ++t) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }

      PoolStats st = pool.stats();
      CHECK(st.bg_fadvise_slabs == 4, "Expected 4 pure POSIX_FADV_WILLNEED slabs");
      CHECK(st.bg_prepins == 0 && st.bg_swap_prepins == 0 && st.bg_reclaims == 0,
            "Zero register/unregister/reclaim calls allowed in FADV_WILLNEED mode");
      CHECK(st.pinned_slabs == 8, "Pinned slab count must stay untouched");
      for (size_t sid = 8; sid < 12; ++sid) {
        CHECK(pool.slab_state(sid) == SlabState::RECLAIMED,
              "Target slabs must remain RECLAIMED until demand acquire");
      }
      std::cout << "[Test 11] Pressure Zero-Lock POSIX_FADV_WILLNEED: PASS | "
                << "fadvise = " << st.bg_fadvise_slabs << " | bg_prepins = "
                << st.bg_prepins << " | pinned = " << st.pinned_slabs << "/8 (0 lock churn)\n";
    }
    ::unlink(fadv_file.c_str());
  }

  // ------------------------------------------------------------------
  // Test 12: LFU_DECAY skewed MoE routing (beats LRU & adapts on phase shift)
  // ------------------------------------------------------------------
  {
    auto run_skewed_workload = [](EvictionPolicy policy, uint64_t& phase1_hits, uint64_t& phase2_hits) {
      PoolConfig cfg;
      cfg.num_slabs = 16;
      cfg.min_pinned_slabs = 0;
      cfg.pre_pin_all = false;
      cfg.enable_bg_daemon = false;
      cfg.backing_mode = BackingMode::ANONYMOUS_EPHEMERAL;
      cfg.eviction_policy = policy;
      cfg.lfu_decay_interval = 32;

      ElasticPinPool pool(cfg);
      const size_t ram_cap = 6;
      auto access_and_cap = [&](size_t sid) {
        {
          auto lease = pool.acquire(sid);
          lease.release_now();
        }
        PoolStats st = pool.stats();
        if (st.pinned_slabs > ram_cap) {
          pool.reclaim_now(st.pinned_slabs - ram_cap);
        }
      };

      // Phase 1: Hot set {0,1,2,3} interleaved with cold sequential scans {4..15}
      for (int round = 0; round < 6; ++round) {
        for (size_t h = 0; h < 4; ++h) access_and_cap(h);
        for (size_t h = 0; h < 4; ++h) access_and_cap(h);
        for (int c = 0; c < 4; ++c) {
          size_t cold = 4 + ((round * 4 + c) % 12);
          access_and_cap(cold);
        }
      }
      phase1_hits = pool.stats().cache_hits;

      // Phase 2: Topic shift! New hot set {8,9,10,11} takes over while {0..7} go cold.
      uint64_t before_p2 = pool.stats().cache_hits;
      for (int round = 0; round < 10; ++round) {
        for (size_t h = 8; h < 12; ++h) access_and_cap(h);
        for (size_t h = 8; h < 12; ++h) access_and_cap(h);
        size_t cold = (round * 2) % 8;
        access_and_cap(cold);
        access_and_cap((cold + 1) % 8);
      }
      phase2_hits = pool.stats().cache_hits - before_p2;
    };

    uint64_t lru_p1 = 0, lru_p2 = 0;
    uint64_t lfu_p1 = 0, lfu_p2 = 0;
    run_skewed_workload(EvictionPolicy::LRU, lru_p1, lru_p2);
    run_skewed_workload(EvictionPolicy::LFU_DECAY, lfu_p1, lfu_p2);

    CHECK(lfu_p1 > lru_p1, "Expected LFU_DECAY to outperform LRU on skewed MoE hot-set");
    CHECK(lfu_p2 >= 60, "Expected LFU_DECAY to adapt via half-life decay on topic shift");
    std::cout << "[Test 12] LFU_DECAY skewed routing + phase shift: PASS | "
              << "Phase1 hits: LFU_DECAY=" << lfu_p1 << " vs LRU=" << lru_p1
              << " | Phase2 adapted hits=" << lfu_p2 << "\n";
  }

  // ------------------------------------------------------------------
  // Test 13: Non-blocking try_acquire_range_if_pinned fast path
  // ------------------------------------------------------------------
  {
    PoolConfig cfg;
    cfg.num_slabs = 12;
    cfg.min_pinned_slabs = 0;
    cfg.pre_pin_all = false;
    cfg.enable_bg_daemon = true;
    cfg.backing_mode = BackingMode::ANONYMOUS_EPHEMERAL;
    cfg.eviction_policy = EvictionPolicy::LFU_DECAY;
    cfg.reclaim_watermark_mb = 0.0;
    cfg.safe_watermark_mb = 0.0;
    cfg.prepin_pace_delay_us = 0;
    cfg.monitor_poll_ms = 5;

    ElasticPinPool pool(cfg);

    auto l0 = pool.try_acquire_range_if_pinned(0, 4, /*prepin_on_miss=*/false);
    CHECK(!l0.valid(), "Expected miss on RECLAIMED slabs");
    PoolStats st0 = pool.stats();
    CHECK(st0.demand_pins == 0 && st0.fast_path_misses == 1 && st0.fast_path_hits == 0,
          "Miss must not trigger synchronous demand pin");

    {
      auto warm = pool.acquire_range(0, 2);
      warm.release_now();
    }
    auto l1 = pool.try_acquire_range_if_pinned(0, 4, /*prepin_on_miss=*/true);
    CHECK(!l1.valid(), "Expected atomic miss on partially pinned range");
    CHECK(pool.slab_state(0) == SlabState::SOFT_PINNED && pool.slab_state(1) == SlabState::SOFT_PINNED,
          "Already-pinned slabs must remain SOFT_PINNED on partial miss");

    for (int t = 0; t < 400; ++t) {
      if (pool.slab_state(2) == SlabState::SOFT_PINNED && pool.slab_state(3) == SlabState::SOFT_PINNED) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    auto l2 = pool.try_acquire_range_if_pinned(0, 4, /*prepin_on_miss=*/false);
    CHECK(l2.valid() && l2.count() == 4, "Expected fast-path hit after background warm-up");
    l2.release_now();

    PoolStats st2 = pool.stats();
    CHECK(st2.fast_path_hits == 1 && st2.fast_path_misses == 2 && st2.demand_pins == 2,
          "Unexpected fast-path counters");
    std::cout << "[Test 13] Non-blocking try_acquire_range_if_pinned: PASS | "
              << "fast_hits=" << st2.fast_path_hits << " fast_misses=" << st2.fast_path_misses
              << " bg_prepins=" << st2.bg_prepins << " demand_pins=" << st2.demand_pins << "\n";
  }

  // ------------------------------------------------------------------
  // Test 14: Shared host_base_ptr + non-blocking pinned host lease (zero DONTNEED fault)
  // ------------------------------------------------------------------
  {
    const std::string host_file = "/tmp/ep_test14_shared_host.bin";
    const size_t total_slabs = 8;
    {
      std::ofstream ofs(host_file, std::ios::binary | std::ios::trunc);
      std::vector<uint8_t> slab_buf(kSlabSizeBytes);
      for (size_t s = 0; s < total_slabs; ++s) {
        std::fill(slab_buf.begin(), slab_buf.end(), static_cast<uint8_t>(0x30 + s));
        ofs.write(reinterpret_cast<const char*>(slab_buf.data()), slab_buf.size());
      }
    }

    PoolConfig cfg;
    cfg.backing_mode = BackingMode::FILE_BACKED_READONLY;
    cfg.backing_file_path = host_file;
    cfg.num_slabs = total_slabs;
    cfg.min_pinned_slabs = 0;
    cfg.pre_pin_all = false;
    cfg.enable_bg_daemon = false;

    {
      ElasticPinPool pool(cfg);
      const uint8_t* base = static_cast<const uint8_t*>(pool.host_base_ptr());
      CHECK(base != nullptr, "host_base_ptr must be non-null");

      // Pin slabs 0..3 (triggers POSIX_FADV_DONTNEED on GeForce CoW fallback)
      {
        auto warm = pool.acquire_range(0, 4);
        warm.release_now();
      }

      // Acquire non-blocking host lease on pinned slabs 0..3 -> must block reclaim!
      bool acq_pinned = pool.try_acquire_host_range_raw(0, 4, false);
      CHECK(acq_pinned, "Expected host lease acquisition to succeed on pinned slabs 0..3");
      CHECK(pool.reclaim_now(4) == 0, "Leased host slabs must be immune to reclaim");

      for (size_t s = 0; s < 4; ++s) {
        uint8_t v0 = base[s * kSlabSizeBytes];
        uint8_t v1 = base[s * kSlabSizeBytes + kSlabSizeBytes - 1];
        CHECK(v0 == static_cast<uint8_t>(0x30 + s) && v1 == static_cast<uint8_t>(0x30 + s),
              "Shared host_base_ptr data mismatch on pinned slab");
      }
      pool.release_host_range_raw(0, 4);
      CHECK(pool.slab_state(0) == SlabState::SOFT_PINNED, "Released slab must return to SOFT_PINNED");

      // Unpinned slabs 4..7: host lease returns false, yet direct file-backed read remains valid
      bool acq_cold = pool.try_acquire_host_range_raw(4, 4, false);
      CHECK(!acq_cold, "Expected host lease to return false on RECLAIMED slabs");
      for (size_t s = 4; s < 8; ++s) {
        uint8_t v = base[s * kSlabSizeBytes + 123];
        CHECK(v == static_cast<uint8_t>(0x30 + s), "Shared host_base_ptr data mismatch on cold slab");
      }
      std::cout << "[Test 14] Shared host_base_ptr + Pinned Host Lease: PASS | "
                << "pinned_protected=4 cold_readable=4\n";
    }
    ::unlink(host_file.c_str());
  }

  std::cout << "====================================================================\n";
  std::cout << "  ALL 14 PORTABLE CORE UNIT TESTS PASSED!\n";
  std::cout << "====================================================================\n";
  return 0;
}
