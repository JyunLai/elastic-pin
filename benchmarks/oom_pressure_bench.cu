#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "elastic_pin/slab_pool.hpp"

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " -> "   \
                << cudaGetErrorString(err) << "\n";                            \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

using Clock = std::chrono::steady_clock;

static double percentile(std::vector<double> samples, double p) {
  if (samples.empty()) return 0.0;
  std::sort(samples.begin(), samples.end());
  double rank = (p / 100.0) * static_cast<double>(samples.size());
  size_t idx = (rank <= 1.0) ? 0 : static_cast<size_t>(std::ceil(rank)) - 1;
  if (idx >= samples.size()) idx = samples.size() - 1;
  return samples[idx];
}

struct MemInfo {
  double mem_avail_mb = 0;
  double mem_free_mb = 0;
  double cached_mb = 0;
  double unevictable_mb = 0;
  double mlocked_mb = 0;
  double swap_used_mb = 0;
};

static MemInfo read_meminfo() {
  MemInfo info;
  double swap_total = 0, swap_free = 0;
  std::ifstream f("/proc/meminfo");
  std::string key, unit;
  long long val = 0;
  while (f >> key >> val >> unit) {
    if (key == "MemAvailable:") info.mem_avail_mb = val / 1024.0;
    else if (key == "MemFree:") info.mem_free_mb = val / 1024.0;
    else if (key == "Cached:") info.cached_mb = val / 1024.0;
    else if (key == "Unevictable:") info.unevictable_mb = val / 1024.0;
    else if (key == "Mlocked:") info.mlocked_mb = val / 1024.0;
    else if (key == "SwapTotal:") swap_total = val / 1024.0;
    else if (key == "SwapFree:") swap_free = val / 1024.0;
  }
  info.swap_used_mb = std::max(0.0, swap_total - swap_free);
  return info;
}

static unsigned long long read_psi_some_total_us() {
  std::ifstream f("/proc/pressure/memory");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("some ", 0) == 0) {
      auto pos = line.find("total=");
      if (pos != std::string::npos) return std::stoull(line.substr(pos + 6));
    }
  }
  return 0;
}

enum NeighborState : int {
  NB_IDLE = 0,
  NB_RUNNING = 1,
  NB_CLAMPED = 2,
  NB_DONE = 3,
  NB_OOM_KILLED = 4,
  NB_ALLOC_FAIL = 5,
};

struct SharedState {
  int cmd;          // 0=wait, 1=start, 2=stop
  int state;        // NeighborState
  long long alloc_mb;
};

static const char* state_name(int s) {
  switch (s) {
    case NB_IDLE: return "IDLE";
    case NB_RUNNING: return "RUNNING";
    case NB_CLAMPED: return "CLAMPED";
    case NB_DONE: return "DONE";
    case NB_OOM_KILLED: return "OOM_KILLED";
    case NB_ALLOC_FAIL: return "ALLOC_FAIL";
    default: return "UNKNOWN";
  }
}

static void run_neighbor_child(SharedState* sh, long long target_mb,
                               long long safe_floor_mb, bool real_oom) {
  if (FILE* f = std::fopen("/proc/self/oom_score_adj", "w")) {
    std::fputs("1000\n", f);
    std::fclose(f);
  }

  while (__atomic_load_n(&sh->cmd, __ATOMIC_ACQUIRE) == 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }

  __atomic_store_n(&sh->state, NB_RUNNING, __ATOMIC_RELEASE);
  constexpr size_t kStepBytes = 128ULL * 1024 * 1024;
  constexpr long long kStepMB = 128;

  std::vector<void*> blocks;
  long long allocated = 0;

  while (__atomic_load_n(&sh->cmd, __ATOMIC_ACQUIRE) == 1) {
    if (allocated < target_mb) {
      MemInfo mi = read_meminfo();
      if (!real_oom && mi.mem_avail_mb <= static_cast<double>(safe_floor_mb)) {
        __atomic_store_n(&sh->state, NB_CLAMPED, __ATOMIC_RELEASE);
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        continue;
      }
      void* p = mmap(nullptr, kStepBytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (p == MAP_FAILED) {
        __atomic_store_n(&sh->state, NB_ALLOC_FAIL, __ATOMIC_RELEASE);
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        continue;
      }
      std::memset(p, static_cast<int>((blocks.size() % 250) + 1), kStepBytes);
      blocks.push_back(p);
      allocated += kStepMB;
      __atomic_store_n(&sh->alloc_mb, allocated, __ATOMIC_RELEASE);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(90));
  }

  for (void* p : blocks) {
    munmap(p, kStepBytes);
  }
  __atomic_store_n(&sh->alloc_mb, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&sh->state, NB_DONE, __ATOMIC_RELEASE);
  _exit(0);
}

struct Slab2M {
  void* raw = nullptr;
  size_t raw_len = 0;
  void* ptr = nullptr;
  bool pinned = false;
};

static Slab2M alloc_slab_2m() {
  constexpr size_t k2M = 2ULL * 1024 * 1024;
  Slab2M s;
  s.raw_len = 2 * k2M;
  s.raw = mmap(nullptr, s.raw_len, PROT_READ | PROT_WRITE,
               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (s.raw == MAP_FAILED) {
    std::perror("slab mmap failed");
    std::exit(EXIT_FAILURE);
  }
  uintptr_t addr = reinterpret_cast<uintptr_t>(s.raw);
  s.ptr = reinterpret_cast<void*>((addr + k2M - 1) & ~(k2M - 1));
  madvise(s.ptr, k2M, MADV_HUGEPAGE);
  std::memset(s.ptr, 0x2A, k2M);
  CUDA_CHECK(cudaHostRegister(s.ptr, k2M, cudaHostRegisterDefault));
  s.pinned = true;
  return s;
}

static void yield_slab_2m(Slab2M& s) {
  constexpr size_t k2M = 2ULL * 1024 * 1024;
  if (!s.pinned) return;
  CUDA_CHECK(cudaHostUnregister(s.ptr));
  madvise(s.ptr, k2M, MADV_DONTNEED);
  s.pinned = false;
}

static void repin_slab_2m(Slab2M& s) {
  constexpr size_t k2M = 2ULL * 1024 * 1024;
  if (s.pinned) return;
  madvise(s.ptr, k2M, MADV_HUGEPAGE);
  std::memset(s.ptr, 0x2A, k2M);
  CUDA_CHECK(cudaHostRegister(s.ptr, k2M, cudaHostRegisterDefault));
  s.pinned = true;
}

struct Options {
  std::string mode = "static_pinned";
  long long pool_mb = 0;
  long long neighbor_mb = 0;
  long long safe_floor_mb = 1024;
  int duration_sec = 22;
  bool real_oom = false;
  std::string csv_path = "results/pressure_timeline.csv";
  std::string summary_csv_path = "";
  bool append = false;
};

static Options parse_args(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next_val = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << a << "\n";
        std::exit(EXIT_FAILURE);
      }
      return argv[++i];
    };
    if (a == "--mode") opt.mode = next_val();
    else if (a == "--pool-mb") opt.pool_mb = std::stoll(next_val());
    else if (a == "--neighbor-mb") opt.neighbor_mb = std::stoll(next_val());
    else if (a == "--safe-floor-mb") opt.safe_floor_mb = std::stoll(next_val());
    else if (a == "--duration-sec") opt.duration_sec = std::stoi(next_val());
    else if (a == "--csv") opt.csv_path = next_val();
    else if (a == "--summary-csv") opt.summary_csv_path = next_val();
    else if (a == "--real-oom") opt.real_oom = true;
    else if (a == "--append") opt.append = true;
    else {
      std::cerr << "Unknown arg: " << a << "\n";
      std::exit(EXIT_FAILURE);
    }
  }
  return opt;
}

int main(int argc, char** argv) {
  Options opt = parse_args(argc, argv);
  if (opt.mode != "static_pinned" && opt.mode != "pageable" &&
      opt.mode != "reclaimable" && opt.mode != "elastic_pin") {
    std::cerr << "Invalid --mode (use static_pinned | pageable | reclaimable | elastic_pin)\n";
    return EXIT_FAILURE;
  }

  MemInfo start_mi = read_meminfo();
  if (opt.pool_mb <= 0) {
    opt.pool_mb = (static_cast<long long>(start_mi.mem_avail_mb * 0.58) / 64) * 64;
  }
  if (opt.neighbor_mb <= 0) {
    opt.neighbor_mb = (static_cast<long long>(start_mi.mem_avail_mb * 0.62) / 128) * 128;
  }
  if (opt.pool_mb < 512) opt.pool_mb = 512;

  std::cout << "[PressureBench] mode=" << opt.mode
            << " | initial_avail=" << std::fixed << std::setprecision(0) << start_mi.mem_avail_mb << " MiB"
            << " | pool=" << opt.pool_mb << " MiB"
            << " | neighbor_target=" << opt.neighbor_mb << " MiB"
            << " | real_oom=" << (opt.real_oom ? "ON" : "OFF (safe floor)")
            << "\n";

  auto parent_dir = std::filesystem::path(opt.csv_path).parent_path();
  if (!parent_dir.empty()) std::filesystem::create_directories(parent_dir);

  SharedState* sh = static_cast<SharedState*>(
      mmap(nullptr, sizeof(SharedState), PROT_READ | PROT_WRITE,
           MAP_SHARED | MAP_ANONYMOUS, -1, 0));
  if (sh == MAP_FAILED) {
    std::perror("shared mmap failed");
    return EXIT_FAILURE;
  }
  sh->cmd = 0;
  sh->state = NB_IDLE;
  sh->alloc_mb = 0;

  // CRITICAL: fork() BEFORE touching any CUDA API or constructing ElasticPinPool
  pid_t child_pid = fork();
  if (child_pid < 0) {
    std::perror("fork failed");
    return EXIT_FAILURE;
  }
  if (child_pid == 0) {
    run_neighbor_child(sh, opt.neighbor_mb, opt.safe_floor_mb, opt.real_oom);
  }

  // --- Parent: initialize CUDA and allocate pool ---
  constexpr size_t kChunk64M = 64ULL * 1024 * 1024;
  constexpr size_t kSlab2M = 2ULL * 1024 * 1024;
  constexpr size_t kHotMB = 512;
  constexpr size_t kHotChunks64 = kHotMB / 64;   // 8 chunks
  constexpr size_t kHotSlabs2 = kHotMB / 2;      // 256 slabs

  void* d_buf = nullptr;
  CUDA_CHECK(cudaMalloc(&d_buf, kChunk64M));
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  std::vector<void*> chunks64;
  std::vector<Slab2M> slabs2;
  std::unique_ptr<elastic_pin::ElasticPinPool> ep_pool;
  size_t resident_slabs2 = 0;
  double pool_resident_mb = static_cast<double>(opt.pool_mb);

  const double yield_watermark_mb = 3072.0;
  const double repin_floor_mb = 4096.0;
  constexpr size_t kBatchSlabs = 128; // 256 MiB for M1 sync prototype

  std::cout << "  Allocating " << opt.pool_mb << " MiB pool..." << std::flush;
  if (opt.mode == "static_pinned" || opt.mode == "pageable") {
    size_t n_chunks = static_cast<size_t>(opt.pool_mb / 64);
    chunks64.reserve(n_chunks);
    for (size_t i = 0; i < n_chunks; ++i) {
      void* p = nullptr;
      if (opt.mode == "static_pinned") {
        cudaError_t err = cudaHostAlloc(&p, kChunk64M, cudaHostAllocDefault);
        if (err != cudaSuccess) {
          std::cerr << "\n  cudaHostAlloc failed at chunk " << i << ": "
                    << cudaGetErrorString(err) << "\n";
          break;
        }
      } else {
        if (posix_memalign(&p, 4096, kChunk64M) != 0) break;
      }
      std::memset(p, 0x1B, kChunk64M);
      chunks64.push_back(p);
    }
    pool_resident_mb = static_cast<double>(chunks64.size() * 64);
  } else if (opt.mode == "reclaimable") {
    size_t n_slabs = static_cast<size_t>(opt.pool_mb / 2);
    slabs2.reserve(n_slabs);
    for (size_t i = 0; i < n_slabs; ++i) {
      slabs2.push_back(alloc_slab_2m());
    }
    resident_slabs2 = slabs2.size();
    pool_resident_mb = static_cast<double>(resident_slabs2 * 2);
  } else {
    // Milestone 2: libelasticpin with async background PSI reclaim & prepin
    elastic_pin::PoolConfig cfg;
    cfg.num_slabs = static_cast<size_t>(opt.pool_mb / 2);
    cfg.min_pinned_slabs = kHotSlabs2;
    cfg.pre_pin_all = true;
    cfg.reclaim_watermark_mb = yield_watermark_mb;
    cfg.safe_watermark_mb = repin_floor_mb;
    cfg.reclaim_batch_slabs = 64;   // 128 MiB per 20 ms cycle (>5 GB/s shedding rate)
    cfg.monitor_poll_ms = 20;
    cfg.enable_bg_daemon = true;

    ep_pool = std::make_unique<elastic_pin::ElasticPinPool>(cfg);
    pool_resident_mb = static_cast<double>(ep_pool->stats().pinned_slabs * 2);
  }
  std::cout << " ready (" << pool_resident_mb << " MiB resident)\n";

  bool write_header = !opt.append || !std::filesystem::exists(opt.csv_path);
  std::ofstream csv(opt.csv_path, opt.append ? std::ios::app : std::ios::out);
  if (write_header) {
    csv << "mode,time_s,mem_avail_mb,pool_resident_mb,neighbor_alloc_mb,"
           "neighbor_target_mb,neighbor_state,h2d_gbps,max_batch_ms,swap_used_mb,psi_some_pct\n";
  }

  auto t_start = Clock::now();
  auto last_log = t_start;
  auto last_repin = t_start;
  unsigned long long prev_psi_us = read_psi_some_total_us();
  size_t dma_idx = 0;
  double tick_bytes = 0.0;
  double tick_max_batch_ms = 0.0;
  std::vector<double> all_batch_ms;
  all_batch_ms.reserve(5000);

  bool child_reaped = false;
  bool child_started = false;
  bool child_stopped = false;
  bool recovery_queued = false;
  int final_state = NB_IDLE;
  long long peak_neighbor_mb = 0;
  double min_avail_mb = start_mi.mem_avail_mb;
  double sum_gbps = 0.0;
  double min_gbps = 1e9;
  int gbps_samples = 0;

  while (true) {
    auto now = Clock::now();
    double t_sec = std::chrono::duration<double>(now - t_start).count();
    if (t_sec >= static_cast<double>(opt.duration_sec)) break;

    if (!child_started && t_sec >= 4.0) {
      __atomic_store_n(&sh->cmd, 1, __ATOMIC_RELEASE);
      child_started = true;
    }
    if (!child_stopped && t_sec >= 16.0) {
      __atomic_store_n(&sh->cmd, 2, __ATOMIC_RELEASE);
      child_stopped = true;
    }

    if (!child_reaped) {
      int status = 0;
      pid_t r = waitpid(child_pid, &status, WNOHANG);
      if (r == child_pid) {
        child_reaped = true;
        if (WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL) {
          __atomic_store_n(&sh->state, NB_OOM_KILLED, __ATOMIC_RELEASE);
          final_state = NB_OOM_KILLED;
          std::cout << "  [t=" << std::fixed << std::setprecision(1) << t_sec
                    << "s] >>> Competing neighbor OOM-KILLED (SIGKILL)! <<<\n";
        } else {
          final_state = __atomic_load_n(&sh->state, __ATOMIC_ACQUIRE);
        }
      }
    }

    auto iter_t0 = Clock::now();

    // M1 synchronous reclaim/repin (runs on main thread -> visible DMA stalls)
    if (opt.mode == "reclaimable") {
      MemInfo mi = read_meminfo();
      if (mi.mem_avail_mb < yield_watermark_mb && resident_slabs2 > kHotSlabs2) {
        size_t to_yield = std::min(kBatchSlabs, resident_slabs2 - kHotSlabs2);
        for (size_t k = 0; k < to_yield; ++k) {
          yield_slab_2m(slabs2[--resident_slabs2]);
        }
        pool_resident_mb = static_cast<double>(resident_slabs2 * 2);
      } else if (child_stopped && resident_slabs2 < slabs2.size() &&
                 mi.mem_avail_mb > repin_floor_mb &&
                 std::chrono::duration<double, std::milli>(now - last_repin).count() >= 60.0) {
        size_t to_repin = std::min(kBatchSlabs, slabs2.size() - resident_slabs2);
        for (size_t k = 0; k < to_repin; ++k) {
          repin_slab_2m(slabs2[resident_slabs2++]);
        }
        pool_resident_mb = static_cast<double>(resident_slabs2 * 2);
        last_repin = now;
      }
    } else if (opt.mode == "elastic_pin") {
      // M2 non-blocking recovery trigger: hand cold slabs to background prepin worker
      if (child_stopped && !recovery_queued && !ep_pool->pressure_active()) {
        for (size_t i = kHotSlabs2; i < ep_pool->num_slabs(); ++i) {
          if (ep_pool->slab_state(i) == elastic_pin::SlabState::RECLAIMED) {
            ep_pool->prepin_async(i);
          }
        }
        recovery_queued = true;
      }
    }

    // Continuous 64 MiB hot-set H2D DMA loop
    if (opt.mode == "static_pinned" || opt.mode == "pageable") {
      size_t hot = std::min(kHotChunks64, chunks64.size());
      void* src = chunks64[dma_idx % hot];
      CUDA_CHECK(cudaMemcpyAsync(d_buf, src, kChunk64M, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      tick_bytes += static_cast<double>(kChunk64M);
    } else if (opt.mode == "reclaimable") {
      size_t batch_start = (dma_idx * 32) % kHotSlabs2;
      for (size_t i = 0; i < 32; ++i) {
        void* src = slabs2[(batch_start + i) % kHotSlabs2].ptr;
        void* dst = static_cast<char*>(d_buf) + i * kSlab2M;
        CUDA_CHECK(cudaMemcpyAsync(dst, src, kSlab2M, cudaMemcpyHostToDevice, stream));
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      tick_bytes += static_cast<double>(kChunk64M);
    } else {
      size_t batch_start = (dma_idx * 32) % kHotSlabs2;
      cudaStream_t ep_stream = ep_pool->h2d_stream();
      for (size_t i = 0; i < 32; ++i) {
        auto lease = ep_pool->acquire((batch_start + i) % kHotSlabs2);
        void* dst = static_cast<char*>(d_buf) + i * kSlab2M;
        CUDA_CHECK(cudaMemcpyAsync(dst, lease.data(), kSlab2M, cudaMemcpyHostToDevice, ep_stream));
        lease.release_on_stream(ep_stream);
      }
      CUDA_CHECK(cudaStreamSynchronize(ep_stream));
      ep_pool->poll_events();
      tick_bytes += static_cast<double>(kChunk64M);
    }

    double batch_ms = std::chrono::duration<double, std::milli>(Clock::now() - iter_t0).count();
    all_batch_ms.push_back(batch_ms);
    if (batch_ms > tick_max_batch_ms) tick_max_batch_ms = batch_ms;
    ++dma_idx;

    auto log_now = Clock::now();
    double dt_ms = std::chrono::duration<double, std::milli>(log_now - last_log).count();
    if (dt_ms >= 200.0) {
      double dt_s = dt_ms / 1000.0;
      double gbps = (tick_bytes / 1e9) / dt_s;
      MemInfo mi = read_meminfo();
      if (opt.mode == "elastic_pin") {
        pool_resident_mb = static_cast<double>(ep_pool->stats().pinned_slabs * 2);
      }
      unsigned long long cur_psi = read_psi_some_total_us();
      double psi_pct = static_cast<double>(cur_psi - prev_psi_us) / (dt_ms * 1000.0) * 100.0;
      prev_psi_us = cur_psi;

      long long nb_mb = __atomic_load_n(&sh->alloc_mb, __ATOMIC_ACQUIRE);
      int nb_state = child_reaped ? final_state : __atomic_load_n(&sh->state, __ATOMIC_ACQUIRE);
      if (nb_mb > peak_neighbor_mb) peak_neighbor_mb = nb_mb;
      if (nb_state == NB_CLAMPED && final_state != NB_OOM_KILLED) final_state = NB_CLAMPED;
      if (mi.mem_avail_mb < min_avail_mb) min_avail_mb = mi.mem_avail_mb;

      sum_gbps += gbps;
      if (gbps < min_gbps) min_gbps = gbps;
      ++gbps_samples;

      csv << std::fixed
          << opt.mode << ","
          << std::setprecision(2) << t_sec << ","
          << std::setprecision(1) << mi.mem_avail_mb << ","
          << pool_resident_mb << ","
          << nb_mb << ","
          << opt.neighbor_mb << ","
          << state_name(nb_state) << ","
          << std::setprecision(2) << gbps << ","
          << std::setprecision(2) << tick_max_batch_ms << ","
          << std::setprecision(1) << mi.swap_used_mb << ","
          << std::setprecision(2) << psi_pct << "\n";

      tick_bytes = 0.0;
      tick_max_batch_ms = 0.0;
      last_log = log_now;
    }
  }

  __atomic_store_n(&sh->cmd, 2, __ATOMIC_RELEASE);
  if (!child_reaped) {
    int status = 0;
    waitpid(child_pid, &status, 0);
    if (WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL) {
      final_state = NB_OOM_KILLED;
    } else if (final_state == NB_IDLE) {
      final_state = NB_DONE;
    }
  }

  double avg_gbps = (gbps_samples > 0) ? (sum_gbps / gbps_samples) : 0.0;
  double p50_ms = percentile(all_batch_ms, 50.0);
  double p99_ms = percentile(all_batch_ms, 99.0);
  double max_ms = all_batch_ms.empty() ? 0.0 : *std::max_element(all_batch_ms.begin(), all_batch_ms.end());

  std::cout << "  [Summary] mode=" << opt.mode
            << " | neighbor=" << peak_neighbor_mb << "/" << opt.neighbor_mb << " MiB"
            << " | min_Avail=" << std::fixed << std::setprecision(0) << min_avail_mb << " MiB"
            << " | H2D avg/min=" << std::setprecision(2) << avg_gbps << "/" << min_gbps << " GB/s"
            << " | 64MiB batch P50/P99/Max=" << p50_ms << "/" << p99_ms << "/" << max_ms << " ms\n";

  if (ep_pool) {
    auto st = ep_pool->stats();
    std::cout << "  [libelasticpin] cache_hits=" << st.cache_hits
              << " | demand_pins=" << st.demand_pins
              << " | bg_reclaims=" << st.bg_reclaims
              << " | init_pins=" << st.init_pins << " | bg_prepins=" << st.bg_prepins
              << " | dma_leases=" << st.dma_leases
              << " | psi_wakeups=" << st.psi_wakeups
              << " | psi_mode=" << (st.psi_epoll_active ? "EPOLLPRI" : "POLL_FALLBACK") << "\n";
  }
  std::cout << "\n";

  if (!opt.summary_csv_path.empty()) {
    bool write_sum_hdr = !opt.append || !std::filesystem::exists(opt.summary_csv_path);
    std::ofstream scsv(opt.summary_csv_path, opt.append ? std::ios::app : std::ios::out);
    if (write_sum_hdr) {
      scsv << "mode,neighbor_peak_mb,neighbor_target_mb,min_avail_mb,"
              "avg_h2d_gbps,min_h2d_gbps,batch_p50_ms,batch_p99_ms,batch_max_ms\n";
    }
    scsv << opt.mode << "," << peak_neighbor_mb << "," << opt.neighbor_mb << ","
         << std::fixed << std::setprecision(1) << min_avail_mb << ","
         << std::setprecision(3) << avg_gbps << "," << min_gbps << ","
         << p50_ms << "," << p99_ms << "," << max_ms << "\n";
  }

  // Cleanup
  ep_pool.reset();
  for (void* p : chunks64) {
    if (opt.mode == "static_pinned") CUDA_CHECK(cudaFreeHost(p));
    else std::free(p);
  }
  for (auto& s : slabs2) {
    if (s.pinned) CUDA_CHECK(cudaHostUnregister(s.ptr));
    if (s.raw && s.raw != MAP_FAILED) munmap(s.raw, s.raw_len);
  }
  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaFree(d_buf));
  munmap(sh, sizeof(SharedState));
  return 0;
}
