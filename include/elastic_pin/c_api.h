#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EpPoolOpaque* EpPoolHandle;

typedef struct EpHardwareInfo {
  int32_t device_id;
  char gpu_name[128];
  int32_t compute_major;
  int32_t compute_minor;
  int32_t async_engine_count;
  int32_t host_register_readonly_supported;
  double vram_total_mb;
  double vram_free_mb;
  double host_ram_total_mb;
  double host_ram_avail_mb;
  double host_swap_total_mb;
  uint32_t cpu_threads;
} EpHardwareInfo;

typedef struct EpPoolStats {
  uint64_t cache_hits;
  uint64_t demand_pins;
  uint64_t init_pins;
  uint64_t bg_prepins;
  uint64_t bg_swap_prepins;
  uint64_t bg_fadvise_slabs;
  uint64_t bg_reclaims;
  uint64_t dma_leases;
  uint64_t psi_wakeups;
  size_t pinned_slabs;
  size_t active_dma_slabs;
  size_t reclaimed_slabs;
  int32_t psi_epoll_active;
} EpPoolStats;

// Eviction policies: 0 = LRU, 1 = MRU, 2 = CYCLIC_MIN (Belady approximation for LLM layers)
// Pressure prepin modes: 0 = DISABLED, 1 = FADV_WILLNEED (default), 2 = SWAP_INPLACE
int ep_detect_hardware(int32_t device_id, EpHardwareInfo* out,
                       char* err_buf, size_t err_buf_len);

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
                               size_t err_buf_len);

// Backing modes for anonymous pools: 0 = ANONYMOUS_EPHEMERAL, 1 = ANONYMOUS_PERSISTENT (MADV_PAGEOUT)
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
                             size_t err_buf_len);

int ep_pool_set_eviction_policy(EpPoolHandle handle,
                                int32_t policy,
                                char* err_buf,
                                size_t err_buf_len);

int ep_pool_set_pressure_prepin_mode(EpPoolHandle handle,
                                     int32_t mode,
                                     char* err_buf,
                                     size_t err_buf_len);

void ep_pool_destroy(EpPoolHandle handle);

size_t ep_slab_size_bytes(void);
size_t ep_pool_num_slabs(EpPoolHandle handle);
size_t ep_pool_total_bytes(EpPoolHandle handle);
int32_t ep_pool_using_readonly_reg(EpPoolHandle handle);

uintptr_t ep_pool_h2d_stream(EpPoolHandle handle);
uintptr_t ep_pool_d2h_stream(EpPoolHandle handle);

int ep_pool_prepin_range_async(EpPoolHandle handle,
                               size_t byte_offset,
                               size_t num_bytes,
                               char* err_buf,
                               size_t err_buf_len);

int ep_pool_copy_to_device_async(EpPoolHandle handle,
                                 size_t byte_offset,
                                 size_t num_bytes,
                                 uintptr_t dst_gpu_ptr,
                                 uintptr_t cuda_stream,
                                 char* err_buf,
                                 size_t err_buf_len);

int ep_pool_copy_from_device_async(EpPoolHandle handle,
                                   size_t byte_offset,
                                   size_t num_bytes,
                                   uintptr_t src_gpu_ptr,
                                   uintptr_t cuda_stream,
                                   char* err_buf,
                                   size_t err_buf_len);

size_t ep_pool_poll_events(EpPoolHandle handle);
size_t ep_pool_reclaim_now(EpPoolHandle handle, size_t max_slabs);
int ep_pool_get_stats(EpPoolHandle handle, EpPoolStats* out,
                      char* err_buf, size_t err_buf_len);

int ep_sync_stream(uintptr_t cuda_stream, char* err_buf, size_t err_buf_len);

#ifdef __cplusplus
}  // extern "C"
#endif
