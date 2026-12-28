#pragma once

#include <cstddef>
#include <string>

#include "elastic_pin/types.hpp"

namespace elastic_pin {

struct SystemHardwareInfo {
  int device_id = 0;
  std::string gpu_name = "Unknown GPU";
  int compute_major = 0;
  int compute_minor = 0;
  int async_engine_count = 0;
  bool host_register_readonly_supported = false;
  double vram_total_mb = 0.0;
  double vram_free_mb = 0.0;

  double host_ram_total_mb = 0.0;
  double host_ram_avail_mb = 0.0;
  double host_swap_total_mb = 0.0;
  unsigned int cpu_threads = 1;

  bool supports_full_duplex_dma() const { return async_engine_count >= 2; }
};

SystemHardwareInfo detect_hardware(int device_id = 0);

PoolConfig make_auto_pool_config(size_t num_slabs,
                                 BackingMode mode = BackingMode::ANONYMOUS_EPHEMERAL,
                                 int device_id = 0);

}  // namespace elastic_pin
