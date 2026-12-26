#include <cublas_v2.h>
#include <cuda_runtime.h>

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define HAS_NVTX3 1
#else
#define HAS_NVTX3 0
#endif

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

#define CUBLAS_CHECK(call)                                                     \
  do {                                                                         \
    cublasStatus_t st = (call);                                                \
    if (st != CUBLAS_STATUS_SUCCESS) {                                         \
      std::cerr << "cuBLAS error at " << __FILE__ << ":" << __LINE__           \
                << " -> code " << static_cast<int>(st) << "\n";                \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

using Clock = std::chrono::steady_clock;

struct NvtxRange {
  explicit NvtxRange(const char* name) {
#if HAS_NVTX3
    nvtxRangePushA(name);
#else
    (void)name;
#endif
  }
  ~NvtxRange() {
#if HAS_NVTX3
    nvtxRangePop();
#endif
  }
};

struct Options {
  std::string mode = "elastic_pin";      // pageable | static_pinned | elastic_pin
  std::string scenario = "steady";       // steady | cold_switch
  int layers = 24;                       // Layers per model (24 * 32 MiB = 768 MiB/model)
  int switches = 4;                      // Number of model forward passes in steady mode
  int lookahead = 1;                     // For cold_switch: 0=demand-pin, 1=prepin_async
  std::string csv_path = "";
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
    else if (a == "--scenario") opt.scenario = next_val();
    else if (a == "--layers") opt.layers = std::stoi(next_val());
    else if (a == "--switches") opt.switches = std::stoi(next_val());
    else if (a == "--lookahead") opt.lookahead = std::stoi(next_val());
    else if (a == "--csv") opt.csv_path = next_val();
    else if (a == "--append") opt.append = true;
    else {
      std::cerr << "Unknown argument: " << a << "\n";
      std::exit(EXIT_FAILURE);
    }
  }
  return opt;
}

static void fill_float_slab(void* ptr, size_t bytes, float val) {
  float* f = static_cast<float*>(ptr);
  size_t n = bytes / sizeof(float);
  for (size_t i = 0; i < n; ++i) f[i] = val;
}

int main(int argc, char** argv) {
  Options opt = parse_args(argc, argv);
  if (opt.mode != "pageable" && opt.mode != "static_pinned" && opt.mode != "elastic_pin") {
    std::cerr << "Invalid --mode (use pageable | static_pinned | elastic_pin)\n";
    return EXIT_FAILURE;
  }
  if (opt.scenario != "steady" && opt.scenario != "cold_switch") {
    std::cerr << "Invalid --scenario (use steady | cold_switch)\n";
    return EXIT_FAILURE;
  }

  // Layer geometry: W is 4096 x 2048 FP32 = 32 MiB exact (= 16 x 2 MiB slabs)
  constexpr int kM = 4096;
  constexpr int kK = 2048;
  constexpr int kN = 1024;
  constexpr size_t kSlabBytes = elastic_pin::kSlabSizeBytes;
  constexpr size_t kSlabsPerLayer = 16;  // 32 MiB per layer
  constexpr size_t kLayerBytes = kSlabsPerLayer * kSlabBytes;
  constexpr size_t kKvSlots = 8;         // 8 x 32 MiB = 256 MiB KV offload ring

  const size_t model_slabs = static_cast<size_t>(opt.layers) * kSlabsPerLayer;
  const size_t kv_slabs = kKvSlots * kSlabsPerLayer;
  const size_t total_slabs = 2 * model_slabs + kv_slabs;  // Model A + Model B + KV ring

  const size_t model_a_base = 0;
  const size_t model_b_base = model_slabs;
  const size_t kv_base = 2 * model_slabs;

  CUDA_CHECK(cudaSetDevice(0));

  // --- Device VRAM double-buffered slots (total ~152 MiB VRAM) ---
  float* d_weight[2] = {nullptr, nullptr};
  float* d_kv[2] = {nullptr, nullptr};
  float* d_x = nullptr;
  float* d_y = nullptr;

  for (int s = 0; s < 2; ++s) {
    CUDA_CHECK(cudaMalloc(&d_weight[s], kLayerBytes));
    CUDA_CHECK(cudaMalloc(&d_kv[s], kLayerBytes));
    CUDA_CHECK(cudaMemset(d_kv[s], 0x3C, kLayerBytes));
  }
  const size_t x_bytes = static_cast<size_t>(kK) * kN * sizeof(float);
  const size_t y_bytes = static_cast<size_t>(kM) * kN * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
  CUDA_CHECK(cudaMalloc(&d_y, y_bytes));

  // Initialize input activations X to 1.0f
  std::vector<float> h_x_init(static_cast<size_t>(kK) * kN, 1.0f);
  CUDA_CHECK(cudaMemcpy(d_x, h_x_init.data(), x_bytes, cudaMemcpyHostToDevice));

  // Streams & synchronization events
  cudaStream_t h2d_stream = nullptr;
  cudaStream_t compute_stream = nullptr;
  cudaStream_t d2h_stream = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));

  cudaEvent_t ev_h2d_done[2], ev_compute_done[2];
  for (int s = 0; s < 2; ++s) {
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_h2d_done[s], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_compute_done[s], cudaEventDisableTiming));
  }

  cublasHandle_t cublas = nullptr;
  CUBLAS_CHECK(cublasCreate(&cublas));
  CUBLAS_CHECK(cublasSetStream(cublas, compute_stream));

  // --- Host Memory Setup ---
  std::vector<void*> raw_slabs;
  std::unique_ptr<elastic_pin::ElasticPinPool> pool;

  if (opt.mode == "elastic_pin") {
    elastic_pin::PoolConfig cfg;
    cfg.num_slabs = total_slabs;
    cfg.min_pinned_slabs = 0;
    cfg.pre_pin_all = (opt.scenario == "steady");
    cfg.enable_bg_daemon = true;
    cfg.reclaim_watermark_mb = 512.0;   // Don't trigger OS-pressure eviction during demo
    cfg.safe_watermark_mb = 1024.0;
    // Unthrottled lookahead prefetching when actively streaming next model
    cfg.prepin_pace_burst = 0;
    cfg.prepin_pace_delay_us = 0;

    pool = std::make_unique<elastic_pin::ElasticPinPool>(cfg);
    h2d_stream = pool->h2d_stream();
    d2h_stream = pool->d2h_stream();

    if (opt.scenario == "steady") {
      // Populate Model A (0.01f) and Model B (0.02f) weights
      for (size_t i = 0; i < model_slabs; ++i) {
        auto la = pool->acquire(model_a_base + i);
        fill_float_slab(la.data(), kSlabBytes, 0.01f);
        auto lb = pool->acquire(model_b_base + i);
        fill_float_slab(lb.data(), kSlabBytes, 0.02f);
      }
    } else {
      // cold_switch: Model A + KV ring are warm (SOFT_PINNED); Model B stays RECLAIMED
      for (size_t i = 0; i < model_slabs; ++i) {
        auto la = pool->acquire(model_a_base + i);
        fill_float_slab(la.data(), kSlabBytes, 0.01f);
      }
      for (size_t i = 0; i < kv_slabs; ++i) {
        auto lk = pool->acquire(kv_base + i);
        std::memset(lk.data(), 0, kSlabBytes);
      }
    }
  } else {
    CUDA_CHECK(cudaStreamCreateWithFlags(&h2d_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking));
    raw_slabs.resize(total_slabs, nullptr);
    for (size_t i = 0; i < total_slabs; ++i) {
      if (opt.mode == "static_pinned") {
        CUDA_CHECK(cudaHostAlloc(&raw_slabs[i], kSlabBytes, cudaHostAllocDefault));
      } else {
        if (posix_memalign(&raw_slabs[i], 4096, kSlabBytes) != 0) {
          std::cerr << "posix_memalign failed\n";
          return EXIT_FAILURE;
        }
      }
      float v = (i < model_b_base) ? 0.01f : ((i < kv_base) ? 0.02f : 0.0f);
      fill_float_slab(raw_slabs[i], kSlabBytes, v);
    }
  }

  // Helper: execute one full model forward pass (layers x [H2D + cuBLAS GEMM + D2H])
  auto run_model_pass = [&](size_t model_base, const char* tag, bool trigger_prefetch_b) {
    NvtxRange model_range(tag);
    const float alpha = 1.0f;
    const float beta = 0.0f;

    if (trigger_prefetch_b && pool) {
      NvtxRange pf("Schedule_Lookahead_Prepin_ModelB");
      for (size_t i = 0; i < model_slabs; ++i) {
        pool->prepin_async(model_b_base + i);
      }
    }

    for (int layer = 0; layer < opt.layers; ++layer) {
      int slot = layer % 2;
      size_t w_slab_start = model_base + static_cast<size_t>(layer) * kSlabsPerLayer;
      size_t kv_slab_start = kv_base + (static_cast<size_t>(layer) % kKvSlots) * kSlabsPerLayer;

      // Prevent overwriting double-buffered VRAM weight slot still in use by GEMM
      if (layer >= 2) {
        CUDA_CHECK(cudaStreamWaitEvent(h2d_stream, ev_compute_done[slot], 0));
      }

      // 1) H2D Stream: stream 32 MiB layer weights from Host -> GPU
      {
        NvtxRange r_h2d("H2D_Layer_Weights");
        for (size_t s = 0; s < kSlabsPerLayer; ++s) {
          char* dst = reinterpret_cast<char*>(d_weight[slot]) + s * kSlabBytes;
          if (pool) {
            auto lease = pool->acquire(w_slab_start + s);
            CUDA_CHECK(cudaMemcpyAsync(dst, lease.data(), kSlabBytes,
                                       cudaMemcpyHostToDevice, h2d_stream));
            lease.release_on_stream(h2d_stream);
          } else {
            CUDA_CHECK(cudaMemcpyAsync(dst, raw_slabs[w_slab_start + s], kSlabBytes,
                                       cudaMemcpyHostToDevice, h2d_stream));
          }
        }
        CUDA_CHECK(cudaEventRecord(ev_h2d_done[slot], h2d_stream));
      }

      // 2) Compute Stream: wait for weight H2D, then launch cuBLAS FP32 GEMM (4096x2048 * 2048x1024)
      {
        NvtxRange r_comp("Compute_cuBLAS_GEMM");
        CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_h2d_done[slot], 0));
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                 kM, kN, kK,
                                 &alpha,
                                 d_weight[slot], kM,
                                 d_x, kK,
                                 &beta,
                                 d_y, kM));
        CUDA_CHECK(cudaEventRecord(ev_compute_done[slot], compute_stream));
      }

      // 3) D2H Stream: concurrently offload outgoing model's 32 MiB KV cache block GPU -> Host
      {
        NvtxRange r_d2h("D2H_KV_Offload");
        for (size_t s = 0; s < kSlabsPerLayer; ++s) {
          const char* src = reinterpret_cast<const char*>(d_kv[slot]) + s * kSlabBytes;
          if (pool) {
            auto lease = pool->acquire(kv_slab_start + s);
            CUDA_CHECK(cudaMemcpyAsync(lease.data(), src, kSlabBytes,
                                       cudaMemcpyDeviceToHost, d2h_stream));
            lease.release_on_stream(d2h_stream);
          } else {
            CUDA_CHECK(cudaMemcpyAsync(raw_slabs[kv_slab_start + s], src, kSlabBytes,
                                       cudaMemcpyDeviceToHost, d2h_stream));
          }
        }
      }

      if (pool) pool->poll_events();
    }

    CUDA_CHECK(cudaStreamSynchronize(h2d_stream));
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    CUDA_CHECK(cudaStreamSynchronize(d2h_stream));
    if (pool) pool->poll_events();
  };

  // --- Warmup (initializes cuBLAS kernels & GPU boost clocks before timing) ---
  {
    NvtxRange wu("Warmup");
    int orig_layers = opt.layers;
    opt.layers = std::min(4, orig_layers);
    run_model_pass(model_a_base, "Warmup_ModelA", false);
    opt.layers = orig_layers;
  }

  // Verify cuBLAS numerical correctness on Model A (2048 * 0.01 * 1.0 = 20.48)
  float check_y0 = 0.0f;
  CUDA_CHECK(cudaMemcpy(&check_y0, d_y, sizeof(float), cudaMemcpyDeviceToHost));
  if (std::fabs(check_y0 - 20.48f) > 0.1f) {
    std::cerr << "[WARN] Unexpected GEMM output y[0]=" << check_y0 << " (expected 20.48)\n";
  }

  elastic_pin::PoolStats st_before{};
  if (pool) st_before = pool->stats();

  double total_ms = 0.0;
  double model_a_ms = 0.0;
  double model_b_ms = 0.0;
  int total_layers_run = 0;

  if (opt.scenario == "steady") {
    NvtxRange bench("M3_Steady_MultiModel_Switching");
    auto t0 = Clock::now();
    for (int sw = 0; sw < opt.switches; ++sw) {
      size_t base = (sw % 2 == 0) ? model_a_base : model_b_base;
      const char* tag = (sw % 2 == 0) ? "ModelA_Forward" : "ModelB_Forward";
      run_model_pass(base, tag, false);
    }
    total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    total_layers_run = opt.switches * opt.layers;
  } else {
    NvtxRange bench(opt.lookahead ? "M3_ColdSwitch_WithLookahead" : "M3_ColdSwitch_DemandPin");
    auto t0 = Clock::now();
    run_model_pass(model_a_base, "ModelA_Forward", opt.lookahead != 0);
    auto t1 = Clock::now();
    run_model_pass(model_b_base, "ModelB_Cold_Switch", false);
    auto t2 = Clock::now();

    model_a_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    model_b_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    total_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
    total_layers_run = 2 * opt.layers;
  }

  uint64_t delta_hits = 0, delta_demand = 0, delta_bg_prepins = 0;
  if (pool) {
    auto st_after = pool->stats();
    delta_hits = st_after.cache_hits - st_before.cache_hits;
    delta_demand = st_after.demand_pins - st_before.demand_pins;
    delta_bg_prepins = st_after.bg_prepins - st_before.bg_prepins;
  }

  // Total bidirectional PCIe bytes moved (32 MiB H2D + 32 MiB D2H = 64 MiB per layer)
  const double total_pcie_gb =
      (static_cast<double>(total_layers_run) * 2.0 * static_cast<double>(kLayerBytes)) / 1e9;
  const double avg_layer_ms = total_ms / static_cast<double>(total_layers_run);
  const double eff_pcie_gbps = total_pcie_gb / (total_ms / 1000.0);

  std::cout << std::fixed << std::setprecision(2);
  if (opt.scenario == "steady") {
    std::cout << "[M3 Steady] mode=" << std::left << std::setw(13) << opt.mode << std::right
              << " | switches=" << opt.switches
              << " (" << total_layers_run << " layers)"
              << " | total=" << total_ms << " ms"
              << " | per_layer=" << avg_layer_ms << " ms"
              << " | eff_BiDir_PCIe=" << eff_pcie_gbps << " GB/s"
              << " | gemm_check=" << check_y0 << "\n";
  } else {
    std::cout << "[M3 ColdSwitch] lookahead=" << opt.lookahead
              << " | ModelA=" << model_a_ms << " ms"
              << " | ModelB(cold)=" << model_b_ms << " ms"
              << " | total=" << total_ms << " ms"
              << " | demand_pins=" << delta_demand
              << " | bg_prepins=" << delta_bg_prepins
              << " | cache_hits=" << delta_hits << "\n";
  }

  if (!opt.csv_path.empty()) {
    auto pdir = std::filesystem::path(opt.csv_path).parent_path();
    if (!pdir.empty()) std::filesystem::create_directories(pdir);
    bool write_hdr = !opt.append || !std::filesystem::exists(opt.csv_path);
    std::ofstream csv(opt.csv_path, opt.append ? std::ios::app : std::ios::out);
    if (write_hdr) {
      csv << "scenario,mode,lookahead,layers_total,total_ms,model_a_ms,model_b_ms,"
             "avg_layer_ms,eff_bidir_gbps,demand_pins,bg_prepins,cache_hits\n";
    }
    csv << opt.scenario << "," << opt.mode << "," << opt.lookahead << ","
        << total_layers_run << ","
        << std::fixed << std::setprecision(3)
        << total_ms << "," << model_a_ms << "," << model_b_ms << ","
        << avg_layer_ms << "," << eff_pcie_gbps << ","
        << delta_demand << "," << delta_bg_prepins << "," << delta_hits << "\n";
  }

  // Cleanup
  CUBLAS_CHECK(cublasDestroy(cublas));
  for (int s = 0; s < 2; ++s) {
    CUDA_CHECK(cudaEventDestroy(ev_h2d_done[s]));
    CUDA_CHECK(cudaEventDestroy(ev_compute_done[s]));
    CUDA_CHECK(cudaFree(d_weight[s]));
    CUDA_CHECK(cudaFree(d_kv[s]));
  }
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));
  CUDA_CHECK(cudaStreamDestroy(compute_stream));

  if (pool) {
    pool.reset();
  } else {
    CUDA_CHECK(cudaStreamDestroy(h2d_stream));
    CUDA_CHECK(cudaStreamDestroy(d2h_stream));
    for (void* p : raw_slabs) {
      if (opt.mode == "static_pinned") CUDA_CHECK(cudaFreeHost(p));
      else std::free(p);
    }
  }
  return 0;
}
