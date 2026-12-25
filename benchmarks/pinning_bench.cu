#include <cuda_runtime.h>
#include <sys/mman.h>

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
#include <string>
#include <vector>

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

struct AlignedMmap {
  void* raw = nullptr;
  size_t raw_len = 0;
  void* ptr = nullptr;
  size_t usable_len = 0;
};

static AlignedMmap alloc_aligned_mmap(size_t bytes, size_t align) {
  AlignedMmap m;
  m.raw_len = bytes + align;
  m.usable_len = bytes;
  m.raw = mmap(nullptr, m.raw_len, PROT_READ | PROT_WRITE,
               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (m.raw == MAP_FAILED) {
    std::perror("mmap failed");
    std::exit(EXIT_FAILURE);
  }
  uintptr_t addr = reinterpret_cast<uintptr_t>(m.raw);
  uintptr_t aligned = (addr + align - 1) & ~(align - 1);
  m.ptr = reinterpret_cast<void*>(aligned);
  return m;
}

static void free_aligned_mmap(AlignedMmap& m) {
  if (m.raw && m.raw != MAP_FAILED) {
    munmap(m.raw, m.raw_len);
    m.raw = nullptr;
    m.ptr = nullptr;
  }
}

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

static std::string read_first_line(const char* path) {
  std::ifstream f(path);
  std::string line;
  if (std::getline(f, line)) return line;
  return "unknown";
}

static double percentile(std::vector<double> samples, double p) {
  std::sort(samples.begin(), samples.end());
  double rank = (p / 100.0) * static_cast<double>(samples.size());
  size_t idx = (rank <= 1.0) ? 0 : static_cast<size_t>(std::ceil(rank)) - 1;
  if (idx >= samples.size()) idx = samples.size() - 1;
  return samples[idx];
}

static void print_header() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::cout << "===================================================================================\n";
  std::cout << "GPU: " << prop.name
            << " | VRAM: " << (prop.totalGlobalMem / (1024ULL * 1024ULL)) << " MiB"
            << " | Async Copy Engines: " << prop.asyncEngineCount << "\n";
  std::cout << "THP enabled: " << read_first_line("/sys/kernel/mm/transparent_hugepage/enabled")
            << " | defrag: " << read_first_line("/sys/kernel/mm/transparent_hugepage/defrag") << "\n";
  std::cout << "===================================================================================\n\n";
}

// Test 1: Pageable vs Pinned Bandwidth (H2D, D2H, Simultaneous BiDir)
static void run_bandwidth_bench(size_t bytes, int warmup, int iters,
                                const std::string& csv_path) {
  std::cout << "[Test 1] PCIe Transfer Bandwidth (Buffer = "
            << (bytes / (1024 * 1024)) << " MiB, Iters = " << iters << ")\n";
  std::cout << std::left << std::setw(24) << "Mode"
            << std::right << std::setw(14) << "H2D (GB/s)"
            << std::setw(14) << "D2H (GB/s)"
            << std::setw(18) << "BiDir Sum (GB/s)\n";
  std::cout << std::string(70, '-') << "\n";

  std::ofstream csv(csv_path);
  csv << "mode,h2d_gbps,d2h_gbps,bidir_gbps\n";

  void *d_a = nullptr, *d_b = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));

  cudaStream_t s_h2d = nullptr, s_d2h = nullptr;
  CUDA_CHECK(cudaStreamCreate(&s_h2d));
  CUDA_CHECK(cudaStreamCreate(&s_d2h));

  auto measure = [&](const std::string& label, bool pinned) {
    void *h_a = nullptr, *h_b = nullptr;
    if (pinned) {
      CUDA_CHECK(cudaHostAlloc(&h_a, bytes, cudaHostAllocDefault));
      CUDA_CHECK(cudaHostAlloc(&h_b, bytes, cudaHostAllocDefault));
    } else {
      if (posix_memalign(&h_a, 4096, bytes) != 0 ||
          posix_memalign(&h_b, 4096, bytes) != 0) {
        std::cerr << "Host allocation failed\n";
        std::exit(EXIT_FAILURE);
      }
    }
    std::memset(h_a, 0x5A, bytes);
    std::memset(h_b, 0xA5, bytes);

    const double gb = static_cast<double>(bytes) / 1e9;

    // H2D
    for (int i = 0; i < warmup; ++i)
      CUDA_CHECK(cudaMemcpyAsync(d_a, h_a, bytes, cudaMemcpyHostToDevice, s_h2d));
    CUDA_CHECK(cudaStreamSynchronize(s_h2d));
    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i)
      CUDA_CHECK(cudaMemcpyAsync(d_a, h_a, bytes, cudaMemcpyHostToDevice, s_h2d));
    CUDA_CHECK(cudaStreamSynchronize(s_h2d));
    double bw_h2d = (gb * iters) / std::chrono::duration<double>(Clock::now() - t0).count();

    // D2H
    for (int i = 0; i < warmup; ++i)
      CUDA_CHECK(cudaMemcpyAsync(h_b, d_b, bytes, cudaMemcpyDeviceToHost, s_d2h));
    CUDA_CHECK(cudaStreamSynchronize(s_d2h));
    t0 = Clock::now();
    for (int i = 0; i < iters; ++i)
      CUDA_CHECK(cudaMemcpyAsync(h_b, d_b, bytes, cudaMemcpyDeviceToHost, s_d2h));
    CUDA_CHECK(cudaStreamSynchronize(s_d2h));
    double bw_d2h = (gb * iters) / std::chrono::duration<double>(Clock::now() - t0).count();

    // Simultaneous BiDir
    for (int i = 0; i < warmup; ++i) {
      CUDA_CHECK(cudaMemcpyAsync(d_a, h_a, bytes, cudaMemcpyHostToDevice, s_h2d));
      CUDA_CHECK(cudaMemcpyAsync(h_b, d_b, bytes, cudaMemcpyDeviceToHost, s_d2h));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
      CUDA_CHECK(cudaMemcpyAsync(d_a, h_a, bytes, cudaMemcpyHostToDevice, s_h2d));
      CUDA_CHECK(cudaMemcpyAsync(h_b, d_b, bytes, cudaMemcpyDeviceToHost, s_d2h));
    }
    CUDA_CHECK(cudaStreamSynchronize(s_h2d));
    CUDA_CHECK(cudaStreamSynchronize(s_d2h));
    double bw_bi = (2.0 * gb * iters) / std::chrono::duration<double>(Clock::now() - t0).count();

    std::cout << std::left << std::setw(24) << label
              << std::right << std::fixed << std::setprecision(2)
              << std::setw(14) << bw_h2d
              << std::setw(14) << bw_d2h
              << std::setw(17) << bw_bi << "\n";
    csv << std::fixed << std::setprecision(4)
        << label << "," << bw_h2d << "," << bw_d2h << "," << bw_bi << "\n";

    if (pinned) {
      CUDA_CHECK(cudaFreeHost(h_a));
      CUDA_CHECK(cudaFreeHost(h_b));
    } else {
      std::free(h_a);
      std::free(h_b);
    }
  };

  measure("Pageable (malloc)", false);
  measure("Pinned (cudaHostAlloc)", true);
  std::cout << "\n";

  CUDA_CHECK(cudaStreamDestroy(s_h2d));
  CUDA_CHECK(cudaStreamDestroy(s_d2h));
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
}

struct RegResult {
  double reg_p50, reg_p95, reg_p99;
  double unreg_p50, unreg_p99;
  double eff_gbps;
  double thp_before_pct;
  double thp_after_reg_pct;
};

static RegResult measure_register_case(size_t bytes, size_t align, int advice, int iters) {
  long long thp_base = read_anon_hugepages_kb();
  AlignedMmap m = alloc_aligned_mmap(bytes, align);

  if (advice != 0) {
    if (madvise(m.ptr, bytes, advice) != 0) {
      std::perror("madvise warning");
    }
  }
  // Pre-fault pages so OS allocates physical backing before timing cudaHostRegister
  std::memset(m.ptr, 0x3C, bytes);
  long long thp_after_fault = read_anon_hugepages_kb();

  double total_kb = static_cast<double>(bytes) / 1024.0;
  double thp_before_pct = 0.0;
  if (thp_base >= 0 && thp_after_fault >= 0) {
    thp_before_pct = std::max(0.0, static_cast<double>(thp_after_fault - thp_base) / total_kb * 100.0);
    if (thp_before_pct > 100.0) thp_before_pct = 100.0;
  }

  for (int i = 0; i < 5; ++i) {
    CUDA_CHECK(cudaHostRegister(m.ptr, bytes, cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostUnregister(m.ptr));
  }

  std::vector<double> reg_us, unreg_us;
  reg_us.reserve(iters);
  unreg_us.reserve(iters);
  double thp_after_reg_pct = 0.0;

  for (int i = 0; i < iters; ++i) {
    auto t0 = Clock::now();
    CUDA_CHECK(cudaHostRegister(m.ptr, bytes, cudaHostRegisterDefault));
    auto t1 = Clock::now();

    if (i == iters - 1) {
      long long thp_now = read_anon_hugepages_kb();
      if (thp_base >= 0 && thp_now >= 0) {
        thp_after_reg_pct = std::max(0.0, static_cast<double>(thp_now - thp_base) / total_kb * 100.0);
        if (thp_after_reg_pct > 100.0) thp_after_reg_pct = 100.0;
      }
    }

    CUDA_CHECK(cudaHostUnregister(m.ptr));
    auto t2 = Clock::now();

    reg_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    unreg_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
  }

  free_aligned_mmap(m);

  RegResult r{};
  r.reg_p50 = percentile(reg_us, 50.0);
  r.reg_p95 = percentile(reg_us, 95.0);
  r.reg_p99 = percentile(reg_us, 99.0);
  r.unreg_p50 = percentile(unreg_us, 50.0);
  r.unreg_p99 = percentile(unreg_us, 99.0);
  r.eff_gbps = (static_cast<double>(bytes) / 1e9) / ((r.reg_p50 + r.unreg_p50) * 1e-6);
  r.thp_before_pct = thp_before_pct;
  r.thp_after_reg_pct = thp_after_reg_pct;
  return r;
}

// Test 2: Full Chunk Size Sweep (4 KB baseline)
static void run_register_sweep(const std::string& csv_path) {
  std::cout << "[Test 2] Dynamic Pinning Sweep (MADV_NOHUGEPAGE 4KB pages, in us)\n";
  std::cout << std::left << std::setw(10) << "Chunk"
            << std::right << std::setw(10) << "Reg P50"
            << std::setw(10) << "Reg P95"
            << std::setw(10) << "Reg P99"
            << std::setw(12) << "Unreg P50"
            << std::setw(12) << "Unreg P99"
            << std::setw(16) << "Eff Rate(GB/s)\n";
  std::cout << std::string(80, '-') << "\n";

  std::ofstream csv(csv_path);
  csv << "chunk_label,chunk_bytes,reg_p50_us,reg_p95_us,reg_p99_us,unreg_p50_us,unreg_p99_us,eff_gbps\n";

  struct Case { const char* name; size_t bytes; int iters; };
  const std::vector<Case> cases = {
      {"4 KB",   4ULL * 1024,          200},
      {"64 KB",  64ULL * 1024,         200},
      {"512 KB", 512ULL * 1024,        150},
      {"2 MB",   2ULL * 1024 * 1024,   120},
      {"16 MB",  16ULL * 1024 * 1024,   60},
      {"64 MB",  64ULL * 1024 * 1024,   30},
  };

  for (const auto& c : cases) {
    RegResult r = measure_register_case(c.bytes, 4096, MADV_NOHUGEPAGE, c.iters);
    std::cout << std::left << std::setw(10) << c.name
              << std::right << std::fixed << std::setprecision(1)
              << std::setw(10) << r.reg_p50
              << std::setw(10) << r.reg_p95
              << std::setw(10) << r.reg_p99
              << std::setw(12) << r.unreg_p50
              << std::setw(12) << r.unreg_p99
              << std::setprecision(2) << std::setw(15) << r.eff_gbps << "\n";
    csv << c.name << "," << c.bytes << ","
        << std::fixed << std::setprecision(2)
        << r.reg_p50 << "," << r.reg_p95 << "," << r.reg_p99 << ","
        << r.unreg_p50 << "," << r.unreg_p99 << "," << r.eff_gbps << "\n";
  }
  std::cout << "\n";
}

// Test 2b: MADV_NOHUGEPAGE (4KB) vs MADV_HUGEPAGE (2MB THP)
static void run_hugepage_compare(const std::string& csv_path) {
  std::cout << "[Test 2b] 4KB (MADV_NOHUGEPAGE) vs 2MB THP (MADV_HUGEPAGE) Pinning Latency (in us)\n";
  std::cout << std::left << std::setw(8) << "Chunk"
            << std::setw(10) << "Backing"
            << std::right << std::setw(9) << "Reg P50"
            << std::setw(9) << "Reg P99"
            << std::setw(10) << "UnregP50"
            << std::setw(11) << "Eff(GB/s)"
            << std::setw(9) << "THP Pre"
            << std::setw(10) << "THP Post\n";
  std::cout << std::string(76, '-') << "\n";

  std::ofstream csv(csv_path);
  csv << "chunk_label,chunk_bytes,backing,reg_p50_us,reg_p95_us,reg_p99_us,"
         "unreg_p50_us,unreg_p99_us,eff_gbps,thp_before_pct,thp_after_reg_pct\n";

  struct Case { const char* name; size_t bytes; int iters; };
  const std::vector<Case> cases = {
      {"2 MB",  2ULL * 1024 * 1024,  120},
      {"4 MB",  4ULL * 1024 * 1024,  100},
      {"8 MB",  8ULL * 1024 * 1024,   80},
      {"16 MB", 16ULL * 1024 * 1024,  60},
      {"64 MB", 64ULL * 1024 * 1024,  30},
  };

  constexpr size_t kAlign2M = 2ULL * 1024 * 1024;
  for (const auto& c : cases) {
    for (int mode = 0; mode < 2; ++mode) {
      const char* backing = (mode == 0) ? "4KB" : "THP_2MB";
      int advice = (mode == 0) ? MADV_NOHUGEPAGE : MADV_HUGEPAGE;
      RegResult r = measure_register_case(c.bytes, kAlign2M, advice, c.iters);

      std::cout << std::left << std::setw(8) << c.name
                << std::setw(10) << backing
                << std::right << std::fixed << std::setprecision(1)
                << std::setw(9) << r.reg_p50
                << std::setw(9) << r.reg_p99
                << std::setw(10) << r.unreg_p50
                << std::setprecision(2) << std::setw(11) << r.eff_gbps
                << std::setprecision(0) << std::setw(8) << r.thp_before_pct << "%"
                << std::setw(9) << r.thp_after_reg_pct << "%\n";

      csv << c.name << "," << c.bytes << "," << backing << ","
          << std::fixed << std::setprecision(2)
          << r.reg_p50 << "," << r.reg_p95 << "," << r.reg_p99 << ","
          << r.unreg_p50 << "," << r.unreg_p99 << "," << r.eff_gbps << ","
          << std::setprecision(1) << r.thp_before_pct << "," << r.thp_after_reg_pct << "\n";
    }
  }
  std::cout << "\n";
}

int main() {
  std::filesystem::create_directories("results");
  print_header();
  run_bandwidth_bench(256ULL * 1024 * 1024, 3, 20, "results/bandwidth.csv");
  run_register_sweep("results/register_sweep.csv");
  run_hugepage_compare("results/hugepage_compare.csv");
  std::cout << "Saved CSVs to results/{bandwidth,register_sweep,hugepage_compare}.csv\n";
  return 0;
}
