#include "elastic_pin/hardware.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace elastic_pin {

SystemHardwareInfo detect_hardware(int device_id) {
  SystemHardwareInfo info{};
  info.device_id = device_id;
  info.cpu_threads = std::max(1u, std::thread::hardware_concurrency());

  {
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    long long val_kb = 0;
    while (f >> key >> val_kb >> unit) {
      if (key == "MemTotal:") info.host_ram_total_mb = static_cast<double>(val_kb) / 1024.0;
      else if (key == "MemAvailable:") info.host_ram_avail_mb = static_cast<double>(val_kb) / 1024.0;
      else if (key == "SwapTotal:") info.host_swap_total_mb = static_cast<double>(val_kb) / 1024.0;
    }
  }

  cudaError_t err = cudaSetDevice(device_id);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("detect_hardware cudaSetDevice failed: ") +
                             cudaGetErrorString(err));
  }

  cudaDeviceProp prop{};
  err = cudaGetDeviceProperties(&prop, device_id);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaGetDeviceProperties failed: ") +
                             cudaGetErrorString(err));
  }

  info.gpu_name = prop.name;
  info.compute_major = prop.major;
  info.compute_minor = prop.minor;
  info.async_engine_count = prop.asyncEngineCount;

  int ro_supported = 0;
  if (cudaDeviceGetAttribute(&ro_supported, cudaDevAttrHostRegisterReadOnlySupported,
                             device_id) == cudaSuccess) {
    info.host_register_readonly_supported = (ro_supported != 0);
  }

  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
    info.vram_free_mb = static_cast<double>(free_b) / (1024.0 * 1024.0);
    info.vram_total_mb = static_cast<double>(total_b) / (1024.0 * 1024.0);
  } else {
    info.vram_total_mb = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0);
  }

  return info;
}

PoolConfig make_auto_pool_config(size_t num_slabs, BackingMode mode, int device_id) {
  SystemHardwareInfo hw = detect_hardware(device_id);

  PoolConfig cfg{};
  cfg.device_id = device_id;
  cfg.num_slabs = num_slabs;
  cfg.backing_mode = mode;

  double total_mb = hw.host_ram_total_mb > 0.0 ? hw.host_ram_total_mb : 16384.0;
  cfg.reclaim_watermark_mb = std::clamp(total_mb * 0.18, 1024.0, 8192.0);
  cfg.safe_watermark_mb = std::clamp(total_mb * 0.26,
                                     cfg.reclaim_watermark_mb + 512.0, 12288.0);

  if (num_slabs > 0) {
    cfg.min_pinned_slabs = std::min<size_t>(64, std::max<size_t>(1, num_slabs / 8));
  } else {
    cfg.min_pinned_slabs = 32;
  }

  cfg.reclaim_batch_slabs = (total_mb >= 32768.0) ? 64 : 32;
  cfg.pre_pin_all = false;
  cfg.enable_bg_daemon = true;
  
  // v0.3.2 calibrated watermarks: 8% Host RAM clamped to [1024, 2048] MiB, safe = reclaim + 512 MiB
  {
    const double _ram_mb = elastic_pin::detect_hardware(cfg.device_id).host_ram_total_mb;
    const double _rw = _ram_mb * 0.08;
    cfg.reclaim_watermark_mb = (_rw < 1024.0) ? 1024.0 : ((_rw > 2048.0) ? 2048.0 : _rw);
    cfg.safe_watermark_mb = cfg.reclaim_watermark_mb + 512.0;
  }
  return cfg;
}

}  // namespace elastic_pin
