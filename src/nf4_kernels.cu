#include "elastic_pin/nf4_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

// Exact QLoRA NormalFloat4 codebook (matches python/elastic_pin/quant4.py NF4_LUT_LIST)
__device__ __constant__ float kNf4Lut[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f,
};

constexpr int kWarpsPerBlock = 4;
constexpr int kMaxActiveExperts = 16;

struct ActiveExpertsParam {
    int32_t ids[kMaxActiveExperts];
    float wts[kMaxActiveExperts];
    int count;
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float dot8_nf4(
    uint32_t qw4,
    const float* __restrict__ s_lut,
    float2 f0,
    float2 f1,
    float2 f2,
    float2 f3
) {
    float d = 0.0f;
    d = fmaf(s_lut[qw4 & 0xFu], f0.x, d);
    d = fmaf(s_lut[(qw4 >> 4) & 0xFu], f0.y, d);
    d = fmaf(s_lut[(qw4 >> 8) & 0xFu], f1.x, d);
    d = fmaf(s_lut[(qw4 >> 12) & 0xFu], f1.y, d);
    d = fmaf(s_lut[(qw4 >> 16) & 0xFu], f2.x, d);
    d = fmaf(s_lut[(qw4 >> 20) & 0xFu], f2.y, d);
    d = fmaf(s_lut[(qw4 >> 24) & 0xFu], f3.x, d);
    d = fmaf(s_lut[(qw4 >> 28) & 0xFu], f3.y, d);
    return d;
}

template <int kGrpShift>
__global__ void nf4_gemv_f16_kernel(
    const uint4* __restrict__ x_u4,
    const uint32_t* __restrict__ qw_u32,
    const __half* __restrict__ scales,
    const __half* __restrict__ bias,
    __half* __restrict__ y,
    int out_features,
    int k_u32,
    int num_grps
) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) {
        s_lut[threadIdx.x] = kNf4Lut[threadIdx.x];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= out_features) {
        return;
    }

    const uint32_t* row_qw = qw_u32 + static_cast<size_t>(row) * static_cast<size_t>(k_u32);
    const __half* row_sc = scales + static_cast<size_t>(row) * static_cast<size_t>(num_grps);

    float acc = 0.0f;
    for (int idx = lane; idx < k_u32; idx += 32) {
        const uint32_t qw4 = __ldg(row_qw + idx);
        const float sc = __half2float(__ldg(row_sc + (idx >> kGrpShift)));
        const uint4 xv = __ldg(x_u4 + idx);

        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));

        acc = fmaf(dot8_nf4(qw4, s_lut, f0, f1, f2, f3), sc, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) {
            acc += __half2float(__ldg(bias + row));
        }
        y[row] = __float2half(acc);
    }
}

template <int kGrpShift>
__global__ void nf4_gate_up_silu_f16_kernel(
    const uint4* __restrict__ x_u4,
    const uint32_t* __restrict__ gate_qw_u32,
    const __half* __restrict__ gate_sc,
    const __half* __restrict__ gate_bias,
    const uint32_t* __restrict__ up_qw_u32,
    const __half* __restrict__ up_sc,
    const __half* __restrict__ up_bias,
    __half* __restrict__ out,
    int inter_features,
    int k_u32,
    int num_grps
) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) {
        s_lut[threadIdx.x] = kNf4Lut[threadIdx.x];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= inter_features) {
        return;
    }

    const size_t qw_off = static_cast<size_t>(row) * static_cast<size_t>(k_u32);
    const size_t sc_off = static_cast<size_t>(row) * static_cast<size_t>(num_grps);

    const uint32_t* g_qw = gate_qw_u32 + qw_off;
    const __half* g_sc = gate_sc + sc_off;
    const uint32_t* u_qw = up_qw_u32 + qw_off;
    const __half* u_sc = up_sc + sc_off;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int idx = lane; idx < k_u32; idx += 32) {
        const uint4 xv = __ldg(x_u4 + idx);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));

        const int g = idx >> kGrpShift;
        const uint32_t qw_g = __ldg(g_qw + idx);
        const float sc_g = __half2float(__ldg(g_sc + g));
        acc_g = fmaf(dot8_nf4(qw_g, s_lut, f0, f1, f2, f3), sc_g, acc_g);

        const uint32_t qw_u = __ldg(u_qw + idx);
        const float sc_u = __half2float(__ldg(u_sc + g));
        acc_u = fmaf(dot8_nf4(qw_u, s_lut, f0, f1, f2, f3), sc_u, acc_u);
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        if (gate_bias != nullptr) {
            acc_g += __half2float(__ldg(gate_bias + row));
        }
        if (up_bias != nullptr) {
            acc_u += __half2float(__ldg(up_bias + row));
        }
        const float silu_g = acc_g / (1.0f + __expf(-acc_g));
        out[row] = __float2half(silu_g * acc_u);
    }
}

template <int kGrpShift>
__global__ void nf4_moe_gate_up_silu_host_kernel(
    const uint4* __restrict__ x_u4,
    ActiveExpertsParam active,
    const uint8_t* __restrict__ buf_u8,
    __half* __restrict__ mid_f16,
    int inter_dim,
    int k_u32,
    int num_grps,
    size_t stride_exp_b,
    size_t gu_sc_off_b
) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) {
        s_lut[threadIdx.x] = kNf4Lut[threadIdx.x];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    const int k = blockIdx.y;
    if (row >= inter_dim || k >= active.count) {
        return;
    }

    const int sid = active.ids[k];
    const uint8_t* exp_base = buf_u8 + static_cast<size_t>(sid) * stride_exp_b;
    const uint32_t* qw_base = reinterpret_cast<const uint32_t*>(exp_base);
    const __half* sc_base = reinterpret_cast<const __half*>(exp_base + gu_sc_off_b);

    const uint32_t* g_qw = qw_base + static_cast<size_t>(row) * static_cast<size_t>(k_u32);
    const uint32_t* u_qw = qw_base + static_cast<size_t>(row + inter_dim) * static_cast<size_t>(k_u32);
    const __half* g_sc = sc_base + static_cast<size_t>(row) * static_cast<size_t>(num_grps);
    const __half* u_sc = sc_base + static_cast<size_t>(row + inter_dim) * static_cast<size_t>(num_grps);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int idx = lane; idx < k_u32; idx += 32) {
        const uint4 xv = __ldg(x_u4 + idx);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));

        const int g = idx >> kGrpShift;
        const uint32_t qw_g = __ldg(g_qw + idx);
        const float sc_g = __half2float(__ldg(g_sc + g));
        acc_g = fmaf(dot8_nf4(qw_g, s_lut, f0, f1, f2, f3), sc_g, acc_g);

        const uint32_t qw_u = __ldg(u_qw + idx);
        const float sc_u = __half2float(__ldg(u_sc + g));
        acc_u = fmaf(dot8_nf4(qw_u, s_lut, f0, f1, f2, f3), sc_u, acc_u);
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        const float silu_g = acc_g / (1.0f + __expf(-acc_g));
        mid_f16[static_cast<size_t>(k) * static_cast<size_t>(inter_dim) + static_cast<size_t>(row)] =
            __float2half(silu_g * acc_u);
    }
}

template <int kGrpShift>
__global__ void nf4_moe_down_reduce_host_kernel(
    const __half* __restrict__ mid_f16,
    ActiveExpertsParam active,
    const uint8_t* __restrict__ buf_u8,
    __half* __restrict__ out_f16,
    int hidden_dim,
    int inter_dim,
    int k_u32,
    int num_grps,
    size_t stride_exp_b,
    size_t dn_qw_off_b,
    size_t dn_sc_off_b,
    int accum
) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) {
        s_lut[threadIdx.x] = kNf4Lut[threadIdx.x];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= hidden_dim) {
        return;
    }

    const size_t row_qw_off = static_cast<size_t>(row) * static_cast<size_t>(k_u32);
    const size_t row_sc_off = static_cast<size_t>(row) * static_cast<size_t>(num_grps);

    float total_acc = 0.0f;
    for (int k = 0; k < active.count; ++k) {
        const int sid = active.ids[k];
        const float wt = active.wts[k];
        const uint8_t* exp_base = buf_u8 + static_cast<size_t>(sid) * stride_exp_b;
        const uint32_t* d_qw = reinterpret_cast<const uint32_t*>(exp_base + dn_qw_off_b) + row_qw_off;
        const __half* d_sc = reinterpret_cast<const __half*>(exp_base + dn_sc_off_b) + row_sc_off;
        const uint4* m_u4 = reinterpret_cast<const uint4*>(
            mid_f16 + static_cast<size_t>(k) * static_cast<size_t>(inter_dim)
        );

        float exp_acc = 0.0f;
        for (int idx = lane; idx < k_u32; idx += 32) {
            const uint32_t qw4 = __ldg(d_qw + idx);
            const float sc = __half2float(__ldg(d_sc + (idx >> kGrpShift)));
            const uint4 mv = __ldg(m_u4 + idx);

            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&mv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&mv.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&mv.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&mv.w));

            exp_acc = fmaf(dot8_nf4(qw4, s_lut, f0, f1, f2, f3), sc, exp_acc);
        }
        total_acc = fmaf(wt, exp_acc, total_acc);
    }

    total_acc = warp_reduce_sum(total_acc);
    if (lane == 0) {
        if (accum != 0) {
            total_acc += __half2float(out_f16[row]);
        }
        out_f16[row] = __float2half(total_acc);
    }
}

}  // namespace

extern "C" {

int ep_nf4_gemv_f16(
    const void* x_f16,
    const uint8_t* qweight_u8,
    const void* scales_f16,
    const void* bias_f16,
    void* y_f16,
    int out_features,
    int k_bytes,
    int group_size,
    void* cuda_stream
) {
    if (out_features <= 0 || k_bytes <= 0 || (k_bytes & 3) != 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(x_f16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(qweight_u8) & 3u) != 0u) {
        return -2;
    }
    const int in_features = k_bytes * 2;
    if (in_features % group_size != 0) {
        return -3;
    }

    const int k_u32 = k_bytes >> 2;
    const int num_grps = in_features / group_size;
    const dim3 block(kWarpsPerBlock * 32);
    const dim3 grid((out_features + kWarpsPerBlock - 1) / kWarpsPerBlock);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    if (group_size == 64) {
        nf4_gemv_f16_kernel<3><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_f16),
            reinterpret_cast<const uint32_t*>(qweight_u8),
            reinterpret_cast<const __half*>(scales_f16),
            reinterpret_cast<const __half*>(bias_f16),
            reinterpret_cast<__half*>(y_f16),
            out_features,
            k_u32,
            num_grps
        );
    } else if (group_size == 128) {
        nf4_gemv_f16_kernel<4><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_f16),
            reinterpret_cast<const uint32_t*>(qweight_u8),
            reinterpret_cast<const __half*>(scales_f16),
            reinterpret_cast<const __half*>(bias_f16),
            reinterpret_cast<__half*>(y_f16),
            out_features,
            k_u32,
            num_grps
        );
    } else {
        return -4;
    }
    return 0;
}

int ep_nf4_gate_up_silu_f16(
    const void* x_f16,
    const uint8_t* gate_qw_u8,
    const void* gate_sc_f16,
    const void* gate_bias_f16,
    const uint8_t* up_qw_u8,
    const void* up_sc_f16,
    const void* up_bias_f16,
    void* out_f16,
    int inter_features,
    int k_bytes,
    int group_size,
    void* cuda_stream
) {
    if (inter_features <= 0 || k_bytes <= 0 || (k_bytes & 3) != 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(x_f16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(gate_qw_u8) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(up_qw_u8) & 3u) != 0u) {
        return -2;
    }
    const int in_features = k_bytes * 2;
    if (in_features % group_size != 0) {
        return -3;
    }

    const int k_u32 = k_bytes >> 2;
    const int num_grps = in_features / group_size;
    const dim3 block(kWarpsPerBlock * 32);
    const dim3 grid((inter_features + kWarpsPerBlock - 1) / kWarpsPerBlock);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    if (group_size == 64) {
        nf4_gate_up_silu_f16_kernel<3><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_f16),
            reinterpret_cast<const uint32_t*>(gate_qw_u8),
            reinterpret_cast<const __half*>(gate_sc_f16),
            reinterpret_cast<const __half*>(gate_bias_f16),
            reinterpret_cast<const uint32_t*>(up_qw_u8),
            reinterpret_cast<const __half*>(up_sc_f16),
            reinterpret_cast<const __half*>(up_bias_f16),
            reinterpret_cast<__half*>(out_f16),
            inter_features,
            k_u32,
            num_grps
        );
    } else if (group_size == 128) {
        nf4_gate_up_silu_f16_kernel<4><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_f16),
            reinterpret_cast<const uint32_t*>(gate_qw_u8),
            reinterpret_cast<const __half*>(gate_sc_f16),
            reinterpret_cast<const __half*>(gate_bias_f16),
            reinterpret_cast<const uint32_t*>(up_qw_u8),
            reinterpret_cast<const __half*>(up_sc_f16),
            reinterpret_cast<const __half*>(up_bias_f16),
            reinterpret_cast<__half*>(out_f16),
            inter_features,
            k_u32,
            num_grps
        );
    } else {
        return -4;
    }
    return 0;
}

int ep_nf4_moe_fused_swiglu_host_f16(
    const void* x_f16,
    const int32_t* slot_ids_host,
    const float* slot_wts_host,
    int num_active,
    const uint8_t* buf_u8,
    void* mid_f16,
    void* out_f16,
    int num_slots,
    int hidden_dim,
    int inter_dim,
    int group_size,
    int64_t stride_exp_b,
    int64_t gu_sc_off_b,
    int64_t dn_qw_off_b,
    int64_t dn_sc_off_b,
    int accum,
    void* cuda_stream
) {
    if (num_active <= 0 || num_active > kMaxActiveExperts || num_slots <= 0) {
        return -1;
    }
    if (hidden_dim <= 0 || inter_dim <= 0 || (hidden_dim & 7) != 0 || (inter_dim & 7) != 0) {
        return -2;
    }
    if ((group_size != 64 && group_size != 128) ||
        (hidden_dim % group_size) != 0 ||
        (inter_dim % group_size) != 0) {
        return -3;
    }
    if ((stride_exp_b & 3) != 0 || (gu_sc_off_b & 1) != 0 ||
        (dn_qw_off_b & 3) != 0 || (dn_sc_off_b & 1) != 0) {
        return -4;
    }
    if ((reinterpret_cast<uintptr_t>(x_f16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(mid_f16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(buf_u8) & 3u) != 0u) {
        return -5;
    }

    ActiveExpertsParam active;
    active.count = num_active;
    for (int i = 0; i < num_active; ++i) {
        const int32_t sid = slot_ids_host[i];
        if (sid < 0 || sid >= num_slots) {
            return -6;
        }
        active.ids[i] = sid;
        active.wts[i] = slot_wts_host[i];
    }

    const int gu_k_u32 = hidden_dim >> 3;
    const int gu_num_grps = hidden_dim / group_size;
    const int dn_k_u32 = inter_dim >> 3;
    const int dn_num_grps = inter_dim / group_size;

    const dim3 block(kWarpsPerBlock * 32);
    const dim3 grid_gu((inter_dim + kWarpsPerBlock - 1) / kWarpsPerBlock, num_active);
    const dim3 grid_dn((hidden_dim + kWarpsPerBlock - 1) / kWarpsPerBlock);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    if (group_size == 64) {
        nf4_moe_gate_up_silu_host_kernel<3><<<grid_gu, block, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_f16),
            active,
            buf_u8,
            reinterpret_cast<__half*>(mid_f16),
            inter_dim,
            gu_k_u32,
            gu_num_grps,
            static_cast<size_t>(stride_exp_b),
            static_cast<size_t>(gu_sc_off_b)
        );
        nf4_moe_down_reduce_host_kernel<3><<<grid_dn, block, 0, stream>>>(
            reinterpret_cast<const __half*>(mid_f16),
            active,
            buf_u8,
            reinterpret_cast<__half*>(out_f16),
            hidden_dim,
            inter_dim,
            dn_k_u32,
            dn_num_grps,
            static_cast<size_t>(stride_exp_b),
            static_cast<size_t>(dn_qw_off_b),
            static_cast<size_t>(dn_sc_off_b),
            accum
        );
    } else {
        nf4_moe_gate_up_silu_host_kernel<4><<<grid_gu, block, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_f16),
            active,
            buf_u8,
            reinterpret_cast<__half*>(mid_f16),
            inter_dim,
            gu_k_u32,
            gu_num_grps,
            static_cast<size_t>(stride_exp_b),
            static_cast<size_t>(gu_sc_off_b)
        );
        nf4_moe_down_reduce_host_kernel<4><<<grid_dn, block, 0, stream>>>(
            reinterpret_cast<const __half*>(mid_f16),
            active,
            buf_u8,
            reinterpret_cast<__half*>(out_f16),
            hidden_dim,
            inter_dim,
            dn_k_u32,
            dn_num_grps,
            static_cast<size_t>(stride_exp_b),
            static_cast<size_t>(dn_qw_off_b),
            static_cast<size_t>(dn_sc_off_b),
            accum
        );
    }
    return 0;
}

}  // extern "C"
