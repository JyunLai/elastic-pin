#include "elastic_pin/c_api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

#include "elastic_pin/hardware.hpp"
#include "elastic_pin/slab_pool.hpp"

struct EpPoolOpaque {
  std::unique_ptr<elastic_pin::ElasticPinPool> pool;
};

namespace {

void write_err(char* err_buf, size_t err_buf_len, const std::string& msg) {
  if (!err_buf || err_buf_len == 0) return;
  size_t n = std::min(msg.size(), err_buf_len - 1);
  std::memcpy(err_buf, msg.data(), n);
  err_buf[n] = '\0';
}

bool validate_range(const elastic_pin::ElasticPinPool* pool,
                    size_t byte_offset,
                    size_t num_bytes,
                    char* err_buf,
                    size_t err_buf_len) {
  const size_t total = pool->total_valid_bytes();
  if (byte_offset > total || num_bytes > total - byte_offset) {
    write_err(err_buf, err_buf_len, "Requested byte range exceeds pool total_valid_bytes");
    return false;
  }
  return true;
}

}  // namespace

extern "C" {

int ep_detect_hardware(int32_t device_id, EpHardwareInfo* out,
                       char* err_buf, size_t err_buf_len) {
  if (!out) {
    write_err(err_buf, err_buf_len, "out pointer is null");
    return 1;
  }
  try {
    elastic_pin::SystemHardwareInfo hw = elastic_pin::detect_hardware(device_id);
    std::memset(out, 0, sizeof(*out));
    out->device_id = hw.device_id;
    std::snprintf(out->gpu_name, sizeof(out->gpu_name), "%s", hw.gpu_name.c_str());
    out->compute_major = hw.compute_major;
    out->compute_minor = hw.compute_minor;
    out->async_engine_count = hw.async_engine_count;
    out->host_register_readonly_supported = hw.host_register_readonly_supported ? 1 : 0;
    out->vram_total_mb = hw.vram_total_mb;
    out->vram_free_mb = hw.vram_free_mb;
    out->host_ram_total_mb = hw.host_ram_total_mb;
    out->host_ram_avail_mb = hw.host_ram_avail_mb;
    out->host_swap_total_mb = hw.host_swap_total_mb;
    out->cpu_threads = hw.cpu_threads;
    return 0;
  } catch (const std::exception& e) {
    write_err(err_buf, err_buf_len, e.what());
    return 2;
  }
}

int ep_pool_create_file_backed(const char* file_path,
                               int32_t device_id,
                               double reclaim_wm_mb,
                               double safe_wm_mb,
                               size_t min_pinned_slabs,
                               int32_t enable_bg_daemon,
                               size_t prepin_pace_burst,
                               uint32_t prepin_pace_delay_us,
                               EpPoolHandle* out_handle,
                               char* err_buf,
                               size_t err_buf_len) {
  if (!file_path || !out_handle) {
    write_err(err_buf, err_buf_len, "file_path or out_handle is null");
    return 1;
  }
  *out_handle = nullptr;
  try {
    elastic_pin::PoolConfig cfg = elastic_pin::make_auto_pool_config(
        /*num_slabs=*/0,
        elastic_pin::BackingMode::FILE_BACKED_READONLY,
        device_id);
    cfg.backing_file_path = file_path;
    cfg.eviction_policy = elastic_pin::EvictionPolicy::CYCLIC_MIN;
    cfg.pressure_prepin_mode = elastic_pin::PressurePrepinMode::FADV_WILLNEED;
    if (reclaim_wm_mb >= 0.0) cfg.reclaim_watermark_mb = reclaim_wm_mb;
    if (safe_wm_mb >= 0.0) cfg.safe_watermark_mb = safe_wm_mb;
    cfg.min_pinned_slabs = min_pinned_slabs;
    cfg.pre_pin_all = false;
    cfg.enable_bg_daemon = (enable_bg_daemon != 0);
    cfg.prepin_pace_burst = prepin_pace_burst;
    cfg.prepin_pace_delay_us = prepin_pace_delay_us;

    auto handle = std::make_unique<EpPoolOpaque>();
    handle->pool = std::make_unique<elastic_pin::ElasticPinPool>(cfg);
    *out_handle = handle.release();
    return 0;
  } catch (const std::exception& e) {
    write_err(err_buf, err_buf_len, e.what());
    return 2;
  }
}

int ep_pool_create_anonymous(size_t num_slabs,
                             int32_t backing_mode,
                             int32_t device_id,
                             double reclaim_wm_mb,
                             double safe_wm_mb,
                             size_t min_pinned_slabs,
                             int32_t enable_bg_daemon,
                             int32_t pre_pin_all,
                             size_t prepin_pace_burst,
                             uint32_t prepin_pace_delay_us,
                             EpPoolHandle* out_handle,
                             char* err_buf,
                             size_t err_buf_len) {
  if (num_slabs == 0 || !out_handle) {
    write_err(err_buf, err_buf_len, "num_slabs is 0 or out_handle is null");
    return 1;
  }
  if (backing_mode != 0 && backing_mode != 1) {
    write_err(err_buf, err_buf_len,
              "Invalid anonymous backing_mode (expected 0=EPHEMERAL, 1=PERSISTENT)");
    return 1;
  }
  *out_handle = nullptr;
  try {
    const auto mode = (backing_mode == 1)
                          ? elastic_pin::BackingMode::ANONYMOUS_PERSISTENT
                          : elastic_pin::BackingMode::ANONYMOUS_EPHEMERAL;
    elastic_pin::PoolConfig cfg = elastic_pin::make_auto_pool_config(
        num_slabs, mode, device_id);
    cfg.num_slabs = num_slabs;
    cfg.backing_mode = mode;
    cfg.eviction_policy = elastic_pin::EvictionPolicy::CYCLIC_MIN;
    cfg.pressure_prepin_mode = elastic_pin::PressurePrepinMode::SWAP_INPLACE;
    if (reclaim_wm_mb >= 0.0) cfg.reclaim_watermark_mb = reclaim_wm_mb;
    if (safe_wm_mb >= 0.0) cfg.safe_watermark_mb = safe_wm_mb;
    cfg.min_pinned_slabs = min_pinned_slabs;
    cfg.pre_pin_all = (pre_pin_all != 0);
    cfg.enable_bg_daemon = (enable_bg_daemon != 0);
    cfg.prepin_pace_burst = prepin_pace_burst;
    cfg.prepin_pace_delay_us = prepin_pace_delay_us;

    auto handle = std::make_unique<EpPoolOpaque>();
    handle->pool = std::make_unique<elastic_pin::ElasticPinPool>(cfg);
    *out_handle = handle.release();
    return 0;
  } catch (const std::exception& e) {
    write_err(err_buf, err_buf_len, e.what());
    return 2;
  }
}

int ep_pool_set_eviction_policy(EpPoolHandle handle,
                                int32_t policy,
                                char* err_buf,
                                size_t err_buf_len) {
  if (!handle) {
    write_err(err_buf, err_buf_len, "handle is null");
    return 1;
  }
  if (policy < 0 || policy > 3) {
    write_err(err_buf, err_buf_len, "Invalid eviction policy (expected 0=LRU, 1=MRU, 2=CYCLIC_MIN, 3=LFU_DECAY)");
    return 1;
  }
  handle->pool->set_eviction_policy(static_cast<elastic_pin::EvictionPolicy>(policy));
  return 0;
}

int ep_pool_set_pressure_prepin_mode(EpPoolHandle handle,
                                     int32_t mode,
                                     char* err_buf,
                                     size_t err_buf_len) {
  if (!handle) {
    write_err(err_buf, err_buf_len, "handle is null");
    return 1;
  }
  if (mode < 0 || mode > 2) {
    write_err(err_buf, err_buf_len,
              "Invalid pressure prepin mode (expected 0=DISABLED, 1=FADV_WILLNEED, 2=SWAP_INPLACE)");
    return 1;
  }
  handle->pool->set_pressure_prepin_mode(static_cast<elastic_pin::PressurePrepinMode>(mode));
  return 0;
}

void ep_pool_destroy(EpPoolHandle handle) {
  delete handle;
}

size_t ep_slab_size_bytes(void) {
  return elastic_pin::kSlabSizeBytes;
}

size_t ep_pool_num_slabs(EpPoolHandle handle) {
  return handle ? handle->pool->num_slabs() : 0;
}

size_t ep_pool_total_bytes(EpPoolHandle handle) {
  return handle ? handle->pool->total_valid_bytes() : 0;
}

int32_t ep_pool_using_readonly_reg(EpPoolHandle handle) {
  return (handle && handle->pool->using_readonly_register()) ? 1 : 0;
}

uintptr_t ep_pool_h2d_stream(EpPoolHandle handle) {
  return handle ? reinterpret_cast<uintptr_t>(handle->pool->h2d_stream()) : 0;
}

uintptr_t ep_pool_d2h_stream(EpPoolHandle handle) {
  return handle ? reinterpret_cast<uintptr_t>(handle->pool->d2h_stream()) : 0;
}

uintptr_t ep_pool_host_base_ptr(EpPoolHandle handle) {
  return handle ? reinterpret_cast<uintptr_t>(handle->pool->host_base_ptr()) : 0;
}

int ep_pool_try_acquire_host_range(EpPoolHandle handle,
                                   size_t byte_offset,
                                   size_t num_bytes,
                                   int32_t prepin_on_miss,
                                   int32_t* out_acquired,
                                   uintptr_t* out_host_ptr,
                                   char* err_buf,
                                   size_t err_buf_len) {
  if (!handle || !out_acquired || !out_host_ptr) {
    write_err(err_buf, err_buf_len, "handle, out_acquired, or out_host_ptr is null");
    return 1;
  }
  *out_acquired = 0;
  *out_host_ptr = 0;
  if (num_bytes == 0) {
    *out_host_ptr = reinterpret_cast<uintptr_t>(handle->pool->host_base_ptr()) + byte_offset;
    return 0;
  }
  try {
    auto* pool = handle->pool.get();
    if (!validate_range(pool, byte_offset, num_bytes, err_buf, err_buf_len)) {
      return 1;
    }
    const size_t slab_sz = elastic_pin::kSlabSizeBytes;
    const size_t first_slab = byte_offset / slab_sz;
    const size_t last_slab = (byte_offset + num_bytes - 1) / slab_sz;
    const size_t slab_count = last_slab - first_slab + 1;

    *out_host_ptr = reinterpret_cast<uintptr_t>(pool->host_base_ptr()) + byte_offset;
    const bool ok = pool->try_acquire_host_range_raw(first_slab, slab_count, prepin_on_miss != 0);
    *out_acquired = ok ? 1 : 0;
    return 0;
  } catch (const std::exception& e) {
    write_err(err_buf, err_buf_len, e.what());
    return 2;
  }
}

int ep_pool_release_host_range(EpPoolHandle handle,
                               size_t byte_offset,
                               size_t num_bytes,
                               char* err_buf,
                               size_t err_buf_len) {
  if (!handle) {
    write_err(err_buf, err_buf_len, "handle is null");
    return 1;
  }
  if (num_bytes == 0) return 0;
  try {
    auto* pool = handle->pool.get();
    if (!validate_range(pool, byte_offset, num_bytes, err_buf, err_buf_len)) {
      return 1;
    }
    const size_t slab_sz = elastic_pin::kSlabSizeBytes;
    const size_t first_slab = byte_offset / slab_sz;
    const size_t last_slab = (byte_offset + num_bytes - 1) / slab_sz;
    pool->release_host_range_raw(first_slab, last_slab - first_slab + 1);
    return 0;
  } catch (const std::exception& e) {
    write_err(err_buf, err_buf_len, e.what());
    return 2;
  }
}

int ep_pool_prepin_range_async(EpPoolHandle handle,
                               size_t byte_offset,
                               size_t num_bytes,
                               char* err_buf,
                               size_t err_buf_len) {
  if (!handle) {
    write_err(err_buf, err_buf_len, "handle is null");
    return 1;
  }
  if (num_bytes == 0) return 0;
  try {
    if (!validate_range(handle->pool.get(), byte_offset, num_bytes, err_buf, err_buf_len)) {
      return 1;
    }
    const size_t slab_sz = elastic_pin::kSlabSizeBytes;
    const size_t first = byte_offset / slab_sz;
    const size_t last = (byte_offset + num_bytes - 1) / slab_sz;
    handle->pool->prepin_range_async(first, last - first + 1);
    return 0;
  } catch (const std::exception& e) {
    write_err(err_buf, err_buf_len, e.what());
    return 2;
  }
}

int ep_pool_copy_to_device_async(EpPoolHandle handle,
                                 size_t byte_offset,
                                 size_t num_bytes,
                                 uintptr_t dst_gpu_ptr,
                                 uintptr_t cuda_stream_val,
                                 char* err_buf,
                                 size_t err_buf_len) {
  if (!handle || dst_gpu_ptr == 0) {
    write_err(err_buf, err_buf_len, "handle or dst_gpu_ptr is null");
    return 1;
  }
  if (num_bytes == 0) return 0;
  try {
    auto* pool = handle->pool.get();
    if (!validate_range(pool, byte_offset, num_bytes, err_buf, err_buf_len)) {
      return 1;
    }
    cudaStream_t stream = cuda_stream_val
                              ? reinterpret_cast<cudaStream_t>(cuda_stream_val)
                              : pool->h2d_stream();

    const size_t slab_sz = elastic_pin::kSlabSizeBytes;
    const size_t first_slab = byte_offset / slab_sz;
    const size_t last_slab = (byte_offset + num_bytes - 1) / slab_sz;
    const size_t slab_count = last_slab - first_slab + 1;

    auto lease = pool->acquire_range(first_slab, slab_count);
    const uint8_t* range_base = static_cast<const uint8_t*>(lease.cdata());
    uint8_t* dst = reinterpret_cast<uint8_t*>(dst_gpu_ptr);

    size_t remaining = num_bytes;
    size_t cur_off = byte_offset;
    size_t copied = 0;

    while (remaining > 0) {
      const size_t rel_slab = (cur_off / slab_sz) - first_slab;
      const size_t in_slab_off = cur_off % slab_sz;
      const size_t chunk = std::min(remaining, slab_sz - in_slab_off);
      const uint8_t* src = range_base + rel_slab * slab_sz + in_slab_off;

      cudaError_t err = cudaMemcpyAsync(dst + copied, src, chunk,
                                        cudaMemcpyHostToDevice, stream);
      if (err != cudaSuccess) {
        write_err(err_buf, err_buf_len,
                  std::string("cudaMemcpyAsync H2D failed: ") + cudaGetErrorString(err));
        return 3;
      }

      cur_off += chunk;
      copied += chunk;
      remaining -= chunk;
    }

    lease.release_on_stream(stream);
    pool->poll_events();
    return 0;
  } catch (const std::exception& e) {
    write_err(err_buf, err_buf_len, e.what());
    return 2;
  }
}

int ep_pool_try_copy_to_device_if_pinned(EpPoolHandle handle,
                                         size_t byte_offset,
                                         size_t num_bytes,
                                         uintptr_t dst_gpu_ptr,
                                         uintptr_t cuda_stream_val,
                                         int32_t prepin_on_miss,
                                         int32_t* out_copied,
                                         char* err_buf,
                                         size_t err_buf_len) {
  if (!handle || dst_gpu_ptr == 0 || !out_copied) {
    write_err(err_buf, err_buf_len, "handle, dst_gpu_ptr, or out_copied is null");
    return 1;
  }
  *out_copied = 0;
  if (num_bytes == 0) {
    *out_copied = 1;
    return 0;
  }
  try {
    auto* pool = handle->pool.get();
    if (!validate_range(pool, byte_offset, num_bytes, err_buf, err_buf_len)) {
      return 1;
    }
    cudaStream_t stream = cuda_stream_val
                              ? reinterpret_cast<cudaStream_t>(cuda_stream_val)
                              : pool->h2d_stream();

    const size_t slab_sz = elastic_pin::kSlabSizeBytes;
    const size_t first_slab = byte_offset / slab_sz;
    const size_t last_slab = (byte_offset + num_bytes - 1) / slab_sz;
    const size_t slab_count = last_slab - first_slab + 1;

    auto lease = pool->try_acquire_range_if_pinned(first_slab, slab_count, prepin_on_miss != 0);
    if (!lease.valid()) {
      *out_copied = 0;
      return 0;
    }

    const uint8_t* range_base = static_cast<const uint8_t*>(lease.cdata());
    uint8_t* dst = reinterpret_cast<uint8_t*>(dst_gpu_ptr);

    size_t remaining = num_bytes;
    size_t cur_off = byte_offset;
    size_t copied = 0;

    while (remaining > 0) {
      const size_t rel_slab = (cur_off / slab_sz) - first_slab;
      const size_t in_slab_off = cur_off % slab_sz;
      const size_t chunk = std::min(remaining, slab_sz - in_slab_off);
      const uint8_t* src = range_base + rel_slab * slab_sz + in_slab_off;

      cudaError_t err = cudaMemcpyAsync(dst + copied, src, chunk,
                                        cudaMemcpyHostToDevice, stream);
      if (err != cudaSuccess) {
        write_err(err_buf, err_buf_len,
                  std::string("cudaMemcpyAsync H2D (fast path) failed: ") + cudaGetErrorString(err));
        return 3;
      }

      cur_off += chunk;
      copied += chunk;
      remaining -= chunk;
    }

    lease.release_on_stream(stream);
    *out_copied = 1;
    return 0;
  } catch (const std::exception& e) {
    write_err(err_buf, err_buf_len, e.what());
    return 2;
  }
}

int ep_pool_copy_from_device_async(EpPoolHandle handle,
                                   size_t byte_offset,
                                   size_t num_bytes,
                                   uintptr_t src_gpu_ptr,
                                   uintptr_t cuda_stream_val,
                                   char* err_buf,
                                   size_t err_buf_len) {
  if (!handle || src_gpu_ptr == 0) {
    write_err(err_buf, err_buf_len, "handle or src_gpu_ptr is null");
    return 1;
  }
  if (num_bytes == 0) return 0;
  try {
    auto* pool = handle->pool.get();
    if (pool->backing_mode() == elastic_pin::BackingMode::FILE_BACKED_READONLY) {
      write_err(err_buf, err_buf_len,
                "copy_from_device_async is not allowed on FILE_BACKED_READONLY pool");
      return 1;
    }
    if (!validate_range(pool, byte_offset, num_bytes, err_buf, err_buf_len)) {
      return 1;
    }
    cudaStream_t stream = cuda_stream_val
                              ? reinterpret_cast<cudaStream_t>(cuda_stream_val)
                              : pool->d2h_stream();

    const size_t slab_sz = elastic_pin::kSlabSizeBytes;
    const size_t first_slab = byte_offset / slab_sz;
    const size_t last_slab = (byte_offset + num_bytes - 1) / slab_sz;
    const size_t slab_count = last_slab - first_slab + 1;

    auto lease = pool->acquire_range(first_slab, slab_count);
    uint8_t* range_base = static_cast<uint8_t*>(lease.data());
    const uint8_t* src = reinterpret_cast<const uint8_t*>(src_gpu_ptr);

    size_t remaining = num_bytes;
    size_t cur_off = byte_offset;
    size_t copied = 0;

    while (remaining > 0) {
      const size_t rel_slab = (cur_off / slab_sz) - first_slab;
      const size_t in_slab_off = cur_off % slab_sz;
      const size_t chunk = std::min(remaining, slab_sz - in_slab_off);
      uint8_t* dst = range_base + rel_slab * slab_sz + in_slab_off;

      cudaError_t err = cudaMemcpyAsync(dst, src + copied, chunk,
                                        cudaMemcpyDeviceToHost, stream);
      if (err != cudaSuccess) {
        write_err(err_buf, err_buf_len,
                  std::string("cudaMemcpyAsync D2H failed: ") + cudaGetErrorString(err));
        return 3;
      }

      cur_off += chunk;
      copied += chunk;
      remaining -= chunk;
    }

    lease.release_on_stream(stream);
    pool->poll_events();
    return 0;
  } catch (const std::exception& e) {
    write_err(err_buf, err_buf_len, e.what());
    return 2;
  }
}

size_t ep_pool_poll_events(EpPoolHandle handle) {
  return handle ? handle->pool->poll_events() : 0;
}

size_t ep_pool_reclaim_now(EpPoolHandle handle, size_t max_slabs) {
  return handle ? handle->pool->reclaim_now(max_slabs) : 0;
}

int ep_pool_get_stats(EpPoolHandle handle, EpPoolStats* out,
                      char* err_buf, size_t err_buf_len) {
  if (!handle || !out) {
    write_err(err_buf, err_buf_len, "handle or out is null");
    return 1;
  }
  try {
    elastic_pin::PoolStats st = handle->pool->stats();
    out->cache_hits = st.cache_hits;
    out->demand_pins = st.demand_pins;
    out->init_pins = st.init_pins;
    out->bg_prepins = st.bg_prepins;
    out->bg_swap_prepins = st.bg_swap_prepins;
    out->bg_fadvise_slabs = st.bg_fadvise_slabs;
    out->bg_reclaims = st.bg_reclaims;
    out->dma_leases = st.dma_leases;
    out->psi_wakeups = st.psi_wakeups;
    out->fast_path_hits = st.fast_path_hits;
    out->fast_path_misses = st.fast_path_misses;
    out->pinned_slabs = st.pinned_slabs;
    out->active_dma_slabs = st.active_dma_slabs;
    out->reclaimed_slabs = st.reclaimed_slabs;
    out->psi_epoll_active = st.psi_epoll_active ? 1 : 0;
    return 0;
  } catch (const std::exception& e) {
    write_err(err_buf, err_buf_len, e.what());
    return 2;
  }
}

int ep_sync_stream(uintptr_t cuda_stream_val, char* err_buf, size_t err_buf_len) {
  cudaError_t err = cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(cuda_stream_val));
  if (err != cudaSuccess) {
    write_err(err_buf, err_buf_len,
              std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(err));
    return 3;
  }
  return 0;
}

}  // extern "C"
