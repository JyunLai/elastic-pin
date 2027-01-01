#include "elastic_pin/kv_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kWarpsPerBlock = 4;

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

__device__ __forceinline__ uint8_t quant_i8(float v, float inv_s) {
    int q = __float2int_rn(v * inv_s);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<uint8_t>(static_cast<int8_t>(q));
}

// One warp handles one (n, row) vector of head_dim FP16 elements (head_dim % 4 == 0).
__global__ void kv_int8_pack_f16_kernel(
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    int64_t k_stride_b,
    int64_t k_stride_h,
    int64_t k_stride_n,
    int64_t v_stride_b,
    int64_t v_stride_h,
    int64_t v_stride_n,
    uint8_t* __restrict__ dst_u8,
    int batch_size,
    int num_kv_heads,
    int seq_len,
    int d_u2,
    int row_count,
    size_t scales_off_bytes,
    size_t token_bytes
) {
    const int n = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y * kWarpsPerBlock + warp_id;
    if (n >= seq_len || r >= row_count) {
        return;
    }

    const int bh_stride = batch_size * num_kv_heads;
    const int kv = (r >= bh_stride) ? 1 : 0;
    const int rem = kv ? (r - bh_stride) : r;
    const int b = rem / num_kv_heads;
    const int h = rem - b * num_kv_heads;

    const __half* src_ptr = (kv == 0)
        ? (k_f16 + b * k_stride_b + h * k_stride_h + n * k_stride_n)
        : (v_f16 + b * v_stride_b + h * v_stride_h + n * v_stride_n);
    const uint2* src_u2 = reinterpret_cast<const uint2*>(src_ptr);

    float local_max = 0.0f;
    for (int i = lane; i < d_u2; i += 32) {
        const uint2 v = __ldg(src_u2 + i);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }

    const float amax = warp_reduce_max(local_max);
    float s_raw = fminf(amax * (1.0f / 127.0f), 65504.0f);
    __half s_h = __float2half_rn(s_raw);
    float s_f = __half2float(s_h);
    if (amax > 0.0f && s_f == 0.0f) {
        // Avoid flushing very small positive scales to 0 in FP16
        s_h = __float2half_ru(s_raw);
        s_f = __half2float(s_h);
    }
    const float inv_s = (s_f > 0.0f) ? (1.0f / s_f) : 0.0f;

    uint8_t* tok_base = dst_u8 + static_cast<size_t>(n) * token_bytes;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(tok_base) + static_cast<size_t>(r) * static_cast<size_t>(d_u2);

    for (int i = lane; i < d_u2; i += 32) {
        const uint2 v = __ldg(src_u2 + i);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const uint32_t q0 = quant_i8(f0.x, inv_s);
        const uint32_t q1 = quant_i8(f0.y, inv_s);
        const uint32_t q2 = quant_i8(f1.x, inv_s);
        const uint32_t q3 = quant_i8(f1.y, inv_s);
        dst_u32[i] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    if (lane == 0) {
        __half* dst_sc = reinterpret_cast<__half*>(tok_base + scales_off_bytes);
        dst_sc[r] = s_h;
    }
}

// One warp unpacks one (n, row) vector directly into dst_kv[kv, b, h, dst_offset + n, :].
__global__ void kv_int8_unpack_f16_kernel(
    const uint8_t* __restrict__ src_u8,
    uint2* __restrict__ dst_kv_u2,
    int batch_size,
    int num_kv_heads,
    int seq_len,
    int d_u2,
    int row_count,
    size_t scales_off_bytes,
    size_t token_bytes,
    int dst_seq_stride,
    int dst_offset
) {
    const int n = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y * kWarpsPerBlock + warp_id;
    if (n >= seq_len || r >= row_count) {
        return;
    }

    const uint8_t* tok_base = src_u8 + static_cast<size_t>(n) * token_bytes;
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(tok_base) + static_cast<size_t>(r) * static_cast<size_t>(d_u2);
    const __half* src_sc = reinterpret_cast<const __half*>(tok_base + scales_off_bytes);
    const float s = __half2float(__ldg(src_sc + r));

    const size_t dst_row_base = (static_cast<size_t>(r) * static_cast<size_t>(dst_seq_stride)
        + static_cast<size_t>(dst_offset + n)) * static_cast<size_t>(d_u2);
    uint2* dst_u2 = dst_kv_u2 + dst_row_base;

    for (int i = lane; i < d_u2; i += 32) {
        const uint32_t packed = __ldg(src_u32 + i);
        const float f0 = static_cast<float>(static_cast<int8_t>(packed & 0xFFu)) * s;
        const float f1 = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu)) * s;
        const float f2 = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu)) * s;
        const float f3 = static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFFu)) * s;
        const __half2 h0 = __floats2half2_rn(f0, f1);
        const __half2 h1 = __floats2half2_rn(f2, f3);
        uint2 out_v;
        out_v.x = *reinterpret_cast<const uint32_t*>(&h0);
        out_v.y = *reinterpret_cast<const uint32_t*>(&h1);
        dst_u2[i] = out_v;
    }
}


__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

// Pass 1: Each block processes one (b, h_q, split_idx) chunk of [0, seq_len).
// Supports head_dim % 4 == 0 and head_dim <= 256 (up to 2 uint2s = 8 elements per lane).
__global__ void kv_int8_flash_decode_split_kernel(
    const __half* __restrict__ q_f16,
    int64_t q_stride_b,
    int64_t q_stride_h,
    const uint8_t* __restrict__ kv_u8,
    uint2* __restrict__ out_u2,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_acc,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    int d_u2,
    size_t scales_off_bytes,
    size_t token_bytes,
    float softmax_scale,
    int num_splits
) {
    const int bh = blockIdx.x;
    const int split_idx = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int b = bh / num_q_heads;
    const int h_q = bh - b * num_q_heads;
    const int group_size = num_q_heads / num_kv_heads;
    const int h_kv = h_q / group_size;

    const int kv_bh_stride = batch_size * num_kv_heads;
    const int r_k = b * num_kv_heads + h_kv;
    const int r_v = kv_bh_stride + r_k;

    const int toks_per_split = (seq_len + num_splits - 1) / num_splits;
    const int t_start = split_idx * toks_per_split;
    const int t_end = min(seq_len, t_start + toks_per_split);

    // Load Q vector (pre-scaled by softmax_scale) into registers
    const uint2* q_row_u2 = reinterpret_cast<const uint2*>(q_f16 + b * q_stride_b + h_q * q_stride_h);
    float q0[2], q1[2], q2[2], q3[2];
    float a0[2], a1[2], a2[2], a3[2];

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = lane + k * 32;
        if (i < d_u2) {
            const uint2 qv = __ldg(q_row_u2 + i);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&qv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&qv.y));
            q0[k] = f0.x * softmax_scale;
            q1[k] = f0.y * softmax_scale;
            q2[k] = f1.x * softmax_scale;
            q3[k] = f1.y * softmax_scale;
        } else {
            q0[k] = 0.0f; q1[k] = 0.0f; q2[k] = 0.0f; q3[k] = 0.0f;
        }
        a0[k] = 0.0f; a1[k] = 0.0f; a2[k] = 0.0f; a3[k] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const size_t k_row_off = static_cast<size_t>(r_k) * static_cast<size_t>(d_u2);
    const size_t v_row_off = static_cast<size_t>(r_v) * static_cast<size_t>(d_u2);

    for (int t = t_start + warp_id; t < t_end; t += kWarpsPerBlock) {
        const uint8_t* tok_base = kv_u8 + static_cast<size_t>(t) * token_bytes;
        const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(tok_base) + k_row_off;
        const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(tok_base) + v_row_off;
        const __half* sc_ptr = reinterpret_cast<const __half*>(tok_base + scales_off_bytes);

        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i = lane + k * 32;
            if (i < d_u2) {
                const uint32_t pk = __ldg(k_u32 + i);
                dot = fmaf(q0[k], static_cast<float>(static_cast<int8_t>(pk & 0xFFu)), dot);
                dot = fmaf(q1[k], static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)), dot);
                dot = fmaf(q2[k], static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)), dot);
                dot = fmaf(q3[k], static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)), dot);
            }
        }
        const float s_k = __half2float(__ldg(sc_ptr + r_k));
        const float score = warp_reduce_sum(dot) * s_k;

        const float m_new = fmaxf(m_i, score);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        const float s_v = __half2float(__ldg(sc_ptr + r_v));
        const float pv = p * s_v;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i = lane + k * 32;
            if (i < d_u2) {
                const uint32_t pv_pack = __ldg(v_u32 + i);
                a0[k] = fmaf(pv, static_cast<float>(static_cast<int8_t>(pv_pack & 0xFFu)), a0[k] * alpha);
                a1[k] = fmaf(pv, static_cast<float>(static_cast<int8_t>((pv_pack >> 8) & 0xFFu)), a1[k] * alpha);
                a2[k] = fmaf(pv, static_cast<float>(static_cast<int8_t>((pv_pack >> 16) & 0xFFu)), a2[k] * alpha);
                a3[k] = fmaf(pv, static_cast<float>(static_cast<int8_t>((pv_pack >> 24) & 0xFFu)), a3[k] * alpha);
            }
        }
    }

    // Merge the kWarpsPerBlock warps via shared memory
    __shared__ float sm_m[kWarpsPerBlock];
    __shared__ float sm_l[kWarpsPerBlock];
    __shared__ float sm_acc[kWarpsPerBlock][256];

    if (lane == 0) {
        sm_m[warp_id] = m_i;
        sm_l[warp_id] = l_i;
    }
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = lane + k * 32;
        if (i < d_u2) {
            const int base = i << 2;
            sm_acc[warp_id][base + 0] = a0[k];
            sm_acc[warp_id][base + 1] = a1[k];
            sm_acc[warp_id][base + 2] = a2[k];
            sm_acc[warp_id][base + 3] = a3[k];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_blk = -INFINITY;
        #pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            if (sm_l[w] > 0.0f) {
                m_blk = fmaxf(m_blk, sm_m[w]);
            }
        }
        float w_scale[kWarpsPerBlock];
        float l_blk = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            if (sm_l[w] > 0.0f) {
                w_scale[w] = expf(sm_m[w] - m_blk);
                l_blk += sm_l[w] * w_scale[w];
            } else {
                w_scale[w] = 0.0f;
            }
        }

        if (num_splits == 1) {
            const float inv_l = (l_blk > 0.0f) ? (1.0f / l_blk) : 0.0f;
            uint2* dst_row = out_u2 + static_cast<size_t>(bh) * static_cast<size_t>(d_u2);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = lane + k * 32;
                if (i < d_u2) {
                    const int base = i << 2;
                    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < kWarpsPerBlock; ++w) {
                        const float ws = w_scale[w];
                        if (ws != 0.0f) {
                            o0 = fmaf(sm_acc[w][base + 0], ws, o0);
                            o1 = fmaf(sm_acc[w][base + 1], ws, o1);
                            o2 = fmaf(sm_acc[w][base + 2], ws, o2);
                            o3 = fmaf(sm_acc[w][base + 3], ws, o3);
                        }
                    }
                    const __half2 h0 = __floats2half2_rn(o0 * inv_l, o1 * inv_l);
                    const __half2 h1 = __floats2half2_rn(o2 * inv_l, o3 * inv_l);
                    uint2 out_v;
                    out_v.x = *reinterpret_cast<const uint32_t*>(&h0);
                    out_v.y = *reinterpret_cast<const uint32_t*>(&h1);
                    dst_row[i] = out_v;
                }
            }
        } else {
            const size_t slot = static_cast<size_t>(bh) * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx);
            if (lane == 0) {
                partial_m[slot] = m_blk;
                partial_l[slot] = l_blk;
            }
            float* dst_acc = partial_acc + slot * static_cast<size_t>(head_dim);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = lane + k * 32;
                if (i < d_u2) {
                    const int base = i << 2;
                    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < kWarpsPerBlock; ++w) {
                        const float ws = w_scale[w];
                        if (ws != 0.0f) {
                            o0 = fmaf(sm_acc[w][base + 0], ws, o0);
                            o1 = fmaf(sm_acc[w][base + 1], ws, o1);
                            o2 = fmaf(sm_acc[w][base + 2], ws, o2);
                            o3 = fmaf(sm_acc[w][base + 3], ws, o3);
                        }
                    }
                    dst_acc[base + 0] = o0;
                    dst_acc[base + 1] = o1;
                    dst_acc[base + 2] = o2;
                    dst_acc[base + 3] = o3;
                }
            }
        }
    }
}

// Pass 2: Combine split-K partial accumulators into final FP16 output [B, H_q, 1, D].
__global__ void kv_int8_flash_decode_reduce_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_acc,
    uint2* __restrict__ out_u2,
    int head_dim,
    int d_u2,
    int num_splits
) {
    const int bh = blockIdx.x;
    const int lane = threadIdx.x;
    const size_t base_slot = static_cast<size_t>(bh) * static_cast<size_t>(num_splits);

    float m_global = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[base_slot + s];
        if (ls > 0.0f) {
            m_global = fmaxf(m_global, partial_m[base_slot + s]);
        }
    }

    float l_global = 0.0f;
    float o0[2] = {0.0f, 0.0f};
    float o1[2] = {0.0f, 0.0f};
    float o2[2] = {0.0f, 0.0f};
    float o3[2] = {0.0f, 0.0f};

    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[base_slot + s];
        if (ls <= 0.0f) continue;
        const float ws = expf(partial_m[base_slot + s] - m_global);
        l_global += ls * ws;
        const float* src_acc = partial_acc + (base_slot + static_cast<size_t>(s)) * static_cast<size_t>(head_dim);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i = lane + k * 32;
            if (i < d_u2) {
                const int base = i << 2;
                o0[k] = fmaf(src_acc[base + 0], ws, o0[k]);
                o1[k] = fmaf(src_acc[base + 1], ws, o1[k]);
                o2[k] = fmaf(src_acc[base + 2], ws, o2[k]);
                o3[k] = fmaf(src_acc[base + 3], ws, o3[k]);
            }
        }
    }

    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    uint2* dst_row = out_u2 + static_cast<size_t>(bh) * static_cast<size_t>(d_u2);
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = lane + k * 32;
        if (i < d_u2) {
            const __half2 h0 = __floats2half2_rn(o0[k] * inv_l, o1[k] * inv_l);
            const __half2 h1 = __floats2half2_rn(o2[k] * inv_l, o3[k] * inv_l);
            uint2 out_v;
            out_v.x = *reinterpret_cast<const uint32_t*>(&h0);
            out_v.y = *reinterpret_cast<const uint32_t*>(&h1);
            dst_row[i] = out_v;
        }
    }
}


__device__ __forceinline__ float warp_reduce_min(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float halfwarp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float halfwarp_reduce_min(float val) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

__device__ __forceinline__ uint8_t quant_u4(float v, float min_f, float inv_s) {
    int q = __float2int_rn((v - min_f) * inv_s);
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    return static_cast<uint8_t>(q);
}

// One warp packs one (n, row) vector of head_dim FP16 elements into asymmetric uint4 nibbles.
// Supports group_size == 64 (full 32-lane warp per group) and group_size == 32 (16-lane half-warp per group).
template <int GROUP_SIZE>
__global__ void kv_int4_pack_f16_kernel(
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    int64_t k_stride_b,
    int64_t k_stride_h,
    int64_t k_stride_n,
    int64_t v_stride_b,
    int64_t v_stride_h,
    int64_t v_stride_n,
    uint8_t* __restrict__ dst_u8,
    int batch_size,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    int row_count,
    size_t params_off_bytes,
    size_t token_bytes
) {
    const int n = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y * kWarpsPerBlock + warp_id;
    if (n >= seq_len || r >= row_count) {
        return;
    }

    const int bh_stride = batch_size * num_kv_heads;
    const int kv = (r >= bh_stride) ? 1 : 0;
    const int rem = kv ? (r - bh_stride) : r;
    const int b = rem / num_kv_heads;
    const int h = rem - b * num_kv_heads;

    const __half* src_ptr = (kv == 0)
        ? (k_f16 + b * k_stride_b + h * k_stride_h + n * k_stride_n)
        : (v_f16 + b * v_stride_b + h * v_stride_h + n * v_stride_n);
    const __half2* src_h2 = reinterpret_cast<const __half2*>(src_ptr);

    const int d_h2 = head_dim >> 1;
    const int groups_per_row = head_dim / GROUP_SIZE;

    uint8_t* tok_base = dst_u8 + static_cast<size_t>(n) * token_bytes;
    uint8_t* dst_row = tok_base + static_cast<size_t>(r) * static_cast<size_t>(d_h2);
    __half2* dst_params = reinterpret_cast<__half2*>(tok_base + params_off_bytes)
                        + static_cast<size_t>(r) * static_cast<size_t>(groups_per_row);

    if constexpr (GROUP_SIZE == 64) {
        for (int g = 0; g < groups_per_row; ++g) {
            const int idx = g * 32 + lane;
            const float2 f = __half22float2(__ldg(src_h2 + idx));
            const float gmin = warp_reduce_min(fminf(f.x, f.y));
            const float gmax = warp_reduce_max(fmaxf(f.x, f.y));

            const __half min_h = __float2half_rn(gmin);
            const float min_f = __half2float(min_h);
            const float range = fmaxf(gmax - min_f, 0.0f);
            const float s_raw = fminf(range * (1.0f / 15.0f), 65504.0f);
            __half s_h = __float2half_rn(s_raw);
            float s_f = __half2float(s_h);
            if (range > 0.0f && s_f == 0.0f) {
                s_h = __float2half_ru(s_raw);
                s_f = __half2float(s_h);
            }
            const float inv_s = (s_f > 0.0f) ? (1.0f / s_f) : 0.0f;
            const uint8_t q0 = quant_u4(f.x, min_f, inv_s);
            const uint8_t q1 = quant_u4(f.y, min_f, inv_s);
            dst_row[idx] = static_cast<uint8_t>(q0 | (q1 << 4));
            if (lane == 0) {
                dst_params[g] = __halves2half2(s_h, min_h);
            }
        }
    } else {
        // GROUP_SIZE == 32: each half-warp (16 lanes x 2 elems = 32 elems) processes one group
        const int sub_id = lane >> 4;
        const int sub_lane = lane & 15;
        for (int base_g = 0; base_g < groups_per_row; base_g += 2) {
            const int g = base_g + sub_id;
            const bool active = (g < groups_per_row);
            const int idx = g * 16 + sub_lane;
            float2 f = make_float2(0.0f, 0.0f);
            if (active) {
                f = __half22float2(__ldg(src_h2 + idx));
            }
            const float gmin = halfwarp_reduce_min(fminf(f.x, f.y));
            const float gmax = halfwarp_reduce_max(fmaxf(f.x, f.y));

            if (active) {
                const __half min_h = __float2half_rn(gmin);
                const float min_f = __half2float(min_h);
                const float range = fmaxf(gmax - min_f, 0.0f);
                const float s_raw = fminf(range * (1.0f / 15.0f), 65504.0f);
                __half s_h = __float2half_rn(s_raw);
                float s_f = __half2float(s_h);
                if (range > 0.0f && s_f == 0.0f) {
                    s_h = __float2half_ru(s_raw);
                    s_f = __half2float(s_h);
                }
                const float inv_s = (s_f > 0.0f) ? (1.0f / s_f) : 0.0f;
                const uint8_t q0 = quant_u4(f.x, min_f, inv_s);
                const uint8_t q1 = quant_u4(f.y, min_f, inv_s);
                dst_row[idx] = static_cast<uint8_t>(q0 | (q1 << 4));
                if (sub_lane == 0) {
                    dst_params[g] = __halves2half2(s_h, min_h);
                }
            }
        }
    }
}

template <int GROUP_SIZE>
__global__ void kv_int4_unpack_f16_kernel(
    const uint8_t* __restrict__ src_u8,
    __half2* __restrict__ dst_kv_h2,
    int batch_size,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    int row_count,
    size_t params_off_bytes,
    size_t token_bytes,
    int dst_seq_stride,
    int dst_offset
) {
    const int n = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y * kWarpsPerBlock + warp_id;
    if (n >= seq_len || r >= row_count) {
        return;
    }

    const int d_h2 = head_dim >> 1;
    const int groups_per_row = head_dim / GROUP_SIZE;

    const uint8_t* tok_base = src_u8 + static_cast<size_t>(n) * token_bytes;
    const uint8_t* src_row = tok_base + static_cast<size_t>(r) * static_cast<size_t>(d_h2);
    const __half2* src_params = reinterpret_cast<const __half2*>(tok_base + params_off_bytes)
                              + static_cast<size_t>(r) * static_cast<size_t>(groups_per_row);

    const size_t dst_row_base = (static_cast<size_t>(r) * static_cast<size_t>(dst_seq_stride)
                               + static_cast<size_t>(dst_offset + n)) * static_cast<size_t>(d_h2);
    __half2* dst_row = dst_kv_h2 + dst_row_base;

    for (int i = lane; i < d_h2; i += 32) {
        const int g = (GROUP_SIZE == 64) ? (i >> 5) : (i >> 4);
        const uint8_t pk = __ldg(src_row + i);
        const float2 pf = __half22float2(__ldg(src_params + g));
        const float v0 = fmaf(static_cast<float>(pk & 0xFu), pf.x, pf.y);
        const float v1 = fmaf(static_cast<float>((pk >> 4) & 0xFu), pf.x, pf.y);
        dst_row[i] = __floats2half2_rn(v0, v1);
    }
}

// Pass 1: Fused Split-K INT4 Flash-Decoding kernel (q_len == 1, head_dim <= 256, group_size in {32, 64}).
// Reuses kv_int8_flash_decode_reduce_kernel for Pass 2 when num_splits > 1.
template <int GROUP_SIZE, int MAX_K>
__global__ void kv_int4_flash_decode_f16_kernel(
    const __half* __restrict__ q_f16,
    int64_t q_stride_b,
    int64_t q_stride_h,
    const uint8_t* __restrict__ kv_u8,
    __half2* __restrict__ out_h2,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_acc,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    size_t params_off_bytes,
    size_t token_bytes,
    float softmax_scale,
    int num_splits
) {
    const int bh = blockIdx.x;
    const int split_idx = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int b = bh / num_q_heads;
    const int hq = bh - b * num_q_heads;
    const int gqa_group = num_q_heads / num_kv_heads;
    const int hkv = hq / gqa_group;
    const int bh_kv_stride = batch_size * num_kv_heads;
    const int r_k = b * num_kv_heads + hkv;
    const int r_v = bh_kv_stride + r_k;

    const int d_h2 = head_dim >> 1;
    const int groups_per_row = head_dim / GROUP_SIZE;

    const int tokens_per_split = (seq_len + num_splits - 1) / num_splits;
    const int t_start = split_idx * tokens_per_split;
    int t_end = t_start + tokens_per_split;
    if (t_end > seq_len) t_end = seq_len;

    if (t_start >= t_end) {
        if (num_splits > 1 && warp_id == 0 && lane == 0) {
            const size_t slot = static_cast<size_t>(bh) * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx);
            partial_m[slot] = -INFINITY;
            partial_l[slot] = 0.0f;
        }
        return;
    }

    // Load Q[b, hq, :] scaled by softmax_scale into registers (2 elements per k-iteration per lane)
    const __half2* q_row_h2 = reinterpret_cast<const __half2*>(q_f16 + b * q_stride_b + hq * q_stride_h);
    float q0[MAX_K], q1[MAX_K];
    float a0[MAX_K], a1[MAX_K];
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        const int i = lane + k * 32;
        if (i < d_h2) {
            const float2 f = __half22float2(__ldg(q_row_h2 + i));
            q0[k] = f.x * softmax_scale;
            q1[k] = f.y * softmax_scale;
        } else {
            q0[k] = 0.0f;
            q1[k] = 0.0f;
        }
        a0[k] = 0.0f;
        a1[k] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const size_t k_row_off = static_cast<size_t>(r_k) * static_cast<size_t>(d_h2);
    const size_t v_row_off = static_cast<size_t>(r_v) * static_cast<size_t>(d_h2);
    const size_t k_param_off = static_cast<size_t>(r_k) * static_cast<size_t>(groups_per_row);
    const size_t v_param_off = static_cast<size_t>(r_v) * static_cast<size_t>(groups_per_row);

    for (int t = t_start + warp_id; t < t_end; t += kWarpsPerBlock) {
        const uint8_t* tok_base = kv_u8 + static_cast<size_t>(t) * token_bytes;
        const uint8_t* k_u8 = tok_base + k_row_off;
        const uint8_t* v_u8 = tok_base + v_row_off;
        const __half2* params_base = reinterpret_cast<const __half2*>(tok_base + params_off_bytes);
        const __half2* k_params = params_base + k_param_off;
        const __half2* v_params = params_base + v_param_off;

        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            const int i = lane + k * 32;
            if (i < d_h2) {
                const int g = (GROUP_SIZE == 64) ? k : (i >> 4);
                const uint8_t pk = __ldg(k_u8 + i);
                const float2 kp = __half22float2(__ldg(k_params + g));
                const float k0 = fmaf(static_cast<float>(pk & 0xFu), kp.x, kp.y);
                const float k1 = fmaf(static_cast<float>((pk >> 4) & 0xFu), kp.x, kp.y);
                dot = fmaf(q0[k], k0, dot);
                dot = fmaf(q1[k], k1, dot);
            }
        }
        const float score = warp_reduce_sum(dot);

        const float m_new = fmaxf(m_i, score);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            const int i = lane + k * 32;
            if (i < d_h2) {
                const int g = (GROUP_SIZE == 64) ? k : (i >> 4);
                const uint8_t pv_b = __ldg(v_u8 + i);
                const float2 vp = __half22float2(__ldg(v_params + g));
                const float ps = p * vp.x;
                const float pm = p * vp.y;
                a0[k] = fmaf(ps, static_cast<float>(pv_b & 0xFu), fmaf(a0[k], alpha, pm));
                a1[k] = fmaf(ps, static_cast<float>((pv_b >> 4) & 0xFu), fmaf(a1[k], alpha, pm));
            }
        }
    }

    // Merge kWarpsPerBlock warps via shared memory
    __shared__ float sm_m[kWarpsPerBlock];
    __shared__ float sm_l[kWarpsPerBlock];
    __shared__ float sm_acc[kWarpsPerBlock][256];

    if (lane == 0) {
        sm_m[warp_id] = m_i;
        sm_l[warp_id] = l_i;
    }
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        const int i = lane + k * 32;
        if (i < d_h2) {
            const int base = i << 1;
            sm_acc[warp_id][base + 0] = a0[k];
            sm_acc[warp_id][base + 1] = a1[k];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_blk = -INFINITY;
        #pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            if (sm_l[w] > 0.0f) {
                m_blk = fmaxf(m_blk, sm_m[w]);
            }
        }
        float w_scale[kWarpsPerBlock];
        float l_blk = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            if (sm_l[w] > 0.0f) {
                w_scale[w] = expf(sm_m[w] - m_blk);
                l_blk += sm_l[w] * w_scale[w];
            } else {
                w_scale[w] = 0.0f;
            }
        }

        if (num_splits == 1) {
            const float inv_l = (l_blk > 0.0f) ? (1.0f / l_blk) : 0.0f;
            __half2* dst_row = out_h2 + static_cast<size_t>(bh) * static_cast<size_t>(d_h2);
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                const int i = lane + k * 32;
                if (i < d_h2) {
                    const int base = i << 1;
                    float o0 = 0.0f, o1 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < kWarpsPerBlock; ++w) {
                        const float ws = w_scale[w];
                        if (ws != 0.0f) {
                            o0 = fmaf(sm_acc[w][base + 0], ws, o0);
                            o1 = fmaf(sm_acc[w][base + 1], ws, o1);
                        }
                    }
                    dst_row[i] = __floats2half2_rn(o0 * inv_l, o1 * inv_l);
                }
            }
        } else {
            const size_t slot = static_cast<size_t>(bh) * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx);
            if (lane == 0) {
                partial_m[slot] = m_blk;
                partial_l[slot] = l_blk;
            }
            float* dst_acc = partial_acc + slot * static_cast<size_t>(head_dim);
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                const int i = lane + k * 32;
                if (i < d_h2) {
                    const int base = i << 1;
                    float o0 = 0.0f, o1 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < kWarpsPerBlock; ++w) {
                        const float ws = w_scale[w];
                        if (ws != 0.0f) {
                            o0 = fmaf(sm_acc[w][base + 0], ws, o0);
                            o1 = fmaf(sm_acc[w][base + 1], ws, o1);
                        }
                    }
                    dst_acc[base + 0] = o0;
                    dst_acc[base + 1] = o1;
                }
            }
        }
    }
}


__device__ __forceinline__ float warp_reduce_max_m3(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

template <int MAX_E>
__global__ void kv_page_minmax_update_f16_kernel(
    const __half* __restrict__ k_f16,
    int64_t k_stride_b,
    int64_t k_stride_h,
    int64_t k_stride_n,
    int8_t* __restrict__ minmax_i8,
    __half* __restrict__ scales_f16,
    int batch_size,
    int num_kv_heads,
    int head_dim,
    int old_len,
    int new_len,
    int page_size,
    int first_page
) {
    const int p = first_page + static_cast<int>(blockIdx.x);
    const int bh = static_cast<int>(blockIdx.y);
    const int lane = threadIdx.x & 31;

    const int b = bh / num_kv_heads;
    const int h = bh - b * num_kv_heads;

    const int t_page_base = p * page_size;
    const int t0 = (old_len > t_page_base) ? old_len : t_page_base;
    const int total_end = old_len + new_len;
    const int t1 = (total_end < (t_page_base + page_size)) ? total_end : (t_page_base + page_size);
    if (t0 >= t1) return;

    const size_t bh_total = static_cast<size_t>(batch_size) * static_cast<size_t>(num_kv_heads);
    const size_t page_bh_idx = static_cast<size_t>(p) * bh_total + static_cast<size_t>(bh);
    int8_t* min_row = minmax_i8 + (page_bh_idx * 2u) * static_cast<size_t>(head_dim);
    int8_t* max_row = min_row + static_cast<size_t>(head_dim);

    float cmin[MAX_E];
    float cmax[MAX_E];
    const bool is_fresh = (t0 == t_page_base);
    if (is_fresh) {
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            cmin[e] = INFINITY;
            cmax[e] = -INFINITY;
        }
    } else {
        const float old_scale = __half2float(scales_f16[page_bh_idx]);
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            const int d = lane + e * 32;
            if (d < head_dim) {
                cmin[e] = static_cast<float>(min_row[d]) * old_scale;
                cmax[e] = static_cast<float>(max_row[d]) * old_scale;
            } else {
                cmin[e] = 0.0f;
                cmax[e] = 0.0f;
            }
        }
    }

    const __half* k_bh = k_f16 + static_cast<int64_t>(b) * k_stride_b + static_cast<int64_t>(h) * k_stride_h;
    for (int t = t0; t < t1; ++t) {
        const __half* k_tok = k_bh + static_cast<int64_t>(t - old_len) * k_stride_n;
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            const int d = lane + e * 32;
            if (d < head_dim) {
                const float v = __half2float(__ldg(k_tok + d));
                cmin[e] = fminf(cmin[e], v);
                cmax[e] = fmaxf(cmax[e], v);
            }
        }
    }

    float local_abs = 0.0f;
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) {
        const int d = lane + e * 32;
        if (d < head_dim) {
            local_abs = fmaxf(local_abs, fmaxf(fabsf(cmin[e]), fabsf(cmax[e])));
        }
    }
    const float page_abs = warp_reduce_max_m3(local_abs);
    const float new_scale = fmaxf(page_abs / 127.0f, 1.0e-6f);
    const float inv_scale = 1.0f / new_scale;

    if (lane == 0) {
        scales_f16[page_bh_idx] = __float2half(new_scale);
    }
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) {
        const int d = lane + e * 32;
        if (d < head_dim) {
            int qmin = static_cast<int>(floorf(cmin[e] * inv_scale));
            int qmax = static_cast<int>(ceilf(cmax[e] * inv_scale));
            if (qmin < -127) qmin = -127;
            if (qmin > 127) qmin = 127;
            if (qmax < -127) qmax = -127;
            if (qmax > 127) qmax = 127;
            min_row[d] = static_cast<int8_t>(qmin);
            max_row[d] = static_cast<int8_t>(qmax);
        }
    }
}

template <int MAX_E>
__global__ void kv_quest_score_pages_i8_kernel(
    const __half* __restrict__ q_f16,
    int64_t q_stride_b,
    int64_t q_stride_h,
    const int8_t* __restrict__ minmax_i8,
    const __half* __restrict__ scales_f16,
    float* __restrict__ scores_f32,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int num_pages,
    int head_dim,
    int sink_pages,
    int recent_pages
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (p >= num_pages) return;

    const int bh_kv = static_cast<int>(blockIdx.y);
    const int b = bh_kv / num_kv_heads;
    const int hkv = bh_kv - b * num_kv_heads;
    const size_t score_idx = static_cast<size_t>(bh_kv) * static_cast<size_t>(num_pages) + static_cast<size_t>(p);

    if (p < sink_pages || p >= (num_pages - recent_pages)) {
        if (lane == 0) {
            scores_f32[score_idx] = 1.0e30f;
        }
        return;
    }

    const size_t bh_total = static_cast<size_t>(batch_size) * static_cast<size_t>(num_kv_heads);
    const size_t page_bh_idx = static_cast<size_t>(p) * bh_total + static_cast<size_t>(bh_kv);
    const float p_scale = __half2float(__ldg(scales_f16 + page_bh_idx));
    const int8_t* min_row = minmax_i8 + (page_bh_idx * 2u) * static_cast<size_t>(head_dim);
    const int8_t* max_row = min_row + static_cast<size_t>(head_dim);

    float vmin[MAX_E];
    float vmax[MAX_E];
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) {
        const int d = lane + e * 32;
        if (d < head_dim) {
            vmin[e] = static_cast<float>(__ldg(min_row + d));
            vmax[e] = static_cast<float>(__ldg(max_row + d));
        } else {
            vmin[e] = 0.0f;
            vmax[e] = 0.0f;
        }
    }

    const int gqa_group = num_q_heads / num_kv_heads;
    float best_score = -INFINITY;
    for (int g = 0; g < gqa_group; ++g) {
        const int hq = hkv * gqa_group + g;
        const __half* q_row = q_f16 + static_cast<int64_t>(b) * q_stride_b + static_cast<int64_t>(hq) * q_stride_h;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            const int d = lane + e * 32;
            if (d < head_dim) {
                const float qv = __half2float(__ldg(q_row + d));
                dot += fmaxf(qv * vmin[e], qv * vmax[e]);
            }
        }
        const float s = warp_reduce_sum(dot) * p_scale;
        best_score = fmaxf(best_score, s);
    }

    if (lane == 0) {
        scores_f32[score_idx] = best_score;
    }
}

template <int GROUP_SIZE, int MAX_K>
__global__ void kv_int4_sparse_flash_decode_f16_kernel(
    const __half* __restrict__ q_f16,
    int64_t q_stride_b,
    int64_t q_stride_h,
    const uint8_t* __restrict__ kv_u8,
    const int64_t* __restrict__ page_indices,
    __half2* __restrict__ out_h2,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_acc,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int num_selected_pages,
    int page_size,
    int head_dim,
    size_t params_off_bytes,
    size_t token_bytes,
    float softmax_scale,
    int num_splits
) {
    const int bh = static_cast<int>(blockIdx.x);
    const int split_idx = static_cast<int>(blockIdx.y);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int b = bh / num_q_heads;
    const int hq = bh - b * num_q_heads;
    const int gqa_group = num_q_heads / num_kv_heads;
    const int hkv = hq / gqa_group;
    const int bh_kv_stride = batch_size * num_kv_heads;
    const int r_k = b * num_kv_heads + hkv;
    const int r_v = bh_kv_stride + r_k;

    const int d_h2 = head_dim >> 1;
    const int groups_per_row = head_dim / GROUP_SIZE;

    const int total_virt = num_selected_pages * page_size;
    const int virt_per_split = (total_virt + num_splits - 1) / num_splits;
    const int v_start = split_idx * virt_per_split;
    int v_end = v_start + virt_per_split;
    if (v_end > total_virt) v_end = total_virt;

    if (v_start >= v_end) {
        if (num_splits > 1 && warp_id == 0 && lane == 0) {
            const size_t slot = static_cast<size_t>(bh) * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx);
            partial_m[slot] = -INFINITY;
            partial_l[slot] = 0.0f;
        }
        return;
    }

    const __half2* q_row_h2 = reinterpret_cast<const __half2*>(q_f16 + b * q_stride_b + hq * q_stride_h);
    float q0[MAX_K], q1[MAX_K];
    float a0[MAX_K], a1[MAX_K];
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        const int i = lane + k * 32;
        if (i < d_h2) {
            const float2 f = __half22float2(__ldg(q_row_h2 + i));
            q0[k] = f.x * softmax_scale;
            q1[k] = f.y * softmax_scale;
        } else {
            q0[k] = 0.0f;
            q1[k] = 0.0f;
        }
        a0[k] = 0.0f;
        a1[k] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    const size_t k_row_off = static_cast<size_t>(r_k) * static_cast<size_t>(d_h2);
    const size_t v_row_off = static_cast<size_t>(r_v) * static_cast<size_t>(d_h2);
    const size_t k_param_off = static_cast<size_t>(r_k) * static_cast<size_t>(groups_per_row);
    const size_t v_param_off = static_cast<size_t>(r_v) * static_cast<size_t>(groups_per_row);
    const int64_t* page_row = page_indices + static_cast<size_t>(r_k) * static_cast<size_t>(num_selected_pages);

    for (int v = v_start + warp_id; v < v_end; v += kWarpsPerBlock) {
        const int p_slot = v / page_size;
        const int p_off = v - p_slot * page_size;
        const int t = static_cast<int>(__ldg(page_row + p_slot)) * page_size + p_off;
        if (t < 0 || t >= seq_len) continue;

        const uint8_t* tok_base = kv_u8 + static_cast<size_t>(t) * token_bytes;
        const uint8_t* k_u8 = tok_base + k_row_off;
        const uint8_t* v_u8 = tok_base + v_row_off;
        const __half2* params_base = reinterpret_cast<const __half2*>(tok_base + params_off_bytes);
        const __half2* k_params = params_base + k_param_off;
        const __half2* v_params = params_base + v_param_off;

        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            const int i = lane + k * 32;
            if (i < d_h2) {
                const int g = (GROUP_SIZE == 64) ? k : (i >> 4);
                const uint8_t pk = __ldg(k_u8 + i);
                const float2 kp = __half22float2(__ldg(k_params + g));
                const float k0 = fmaf(static_cast<float>(pk & 0xFu), kp.x, kp.y);
                const float k1 = fmaf(static_cast<float>((pk >> 4) & 0xFu), kp.x, kp.y);
                dot = fmaf(q0[k], k0, dot);
                dot = fmaf(q1[k], k1, dot);
            }
        }
        const float score = warp_reduce_sum(dot);

        const float m_new = fmaxf(m_i, score);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            const int i = lane + k * 32;
            if (i < d_h2) {
                const int g = (GROUP_SIZE == 64) ? k : (i >> 4);
                const uint8_t pv_b = __ldg(v_u8 + i);
                const float2 vp = __half22float2(__ldg(v_params + g));
                const float ps = p * vp.x;
                const float pm = p * vp.y;
                a0[k] = fmaf(ps, static_cast<float>(pv_b & 0xFu), fmaf(a0[k], alpha, pm));
                a1[k] = fmaf(ps, static_cast<float>((pv_b >> 4) & 0xFu), fmaf(a1[k], alpha, pm));
            }
        }
    }

    __shared__ float sm_m[kWarpsPerBlock];
    __shared__ float sm_l[kWarpsPerBlock];
    __shared__ float sm_acc[kWarpsPerBlock][256];

    if (lane == 0) {
        sm_m[warp_id] = m_i;
        sm_l[warp_id] = l_i;
    }
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        const int i = lane + k * 32;
        if (i < d_h2) {
            const int base = i << 1;
            sm_acc[warp_id][base + 0] = a0[k];
            sm_acc[warp_id][base + 1] = a1[k];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_blk = -INFINITY;
        #pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            if (sm_l[w] > 0.0f) {
                m_blk = fmaxf(m_blk, sm_m[w]);
            }
        }
        float w_scale[kWarpsPerBlock];
        float l_blk = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            if (sm_l[w] > 0.0f) {
                w_scale[w] = expf(sm_m[w] - m_blk);
                l_blk += sm_l[w] * w_scale[w];
            } else {
                w_scale[w] = 0.0f;
            }
        }

        if (num_splits == 1) {
            const float inv_l = (l_blk > 0.0f) ? (1.0f / l_blk) : 0.0f;
            __half2* dst_row = out_h2 + static_cast<size_t>(bh) * static_cast<size_t>(d_h2);
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                const int i = lane + k * 32;
                if (i < d_h2) {
                    const int base = i << 1;
                    float o0 = 0.0f, o1 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < kWarpsPerBlock; ++w) {
                        const float ws = w_scale[w];
                        if (ws != 0.0f) {
                            o0 = fmaf(sm_acc[w][base + 0], ws, o0);
                            o1 = fmaf(sm_acc[w][base + 1], ws, o1);
                        }
                    }
                    dst_row[i] = __floats2half2_rn(o0 * inv_l, o1 * inv_l);
                }
            }
        } else {
            const size_t slot = static_cast<size_t>(bh) * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx);
            if (lane == 0) {
                partial_m[slot] = m_blk;
                partial_l[slot] = l_blk;
            }
            float* dst_acc = partial_acc + slot * static_cast<size_t>(head_dim);
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k) {
                const int i = lane + k * 32;
                if (i < d_h2) {
                    const int base = i << 1;
                    float o0 = 0.0f, o1 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < kWarpsPerBlock; ++w) {
                        const float ws = w_scale[w];
                        if (ws != 0.0f) {
                            o0 = fmaf(sm_acc[w][base + 0], ws, o0);
                            o1 = fmaf(sm_acc[w][base + 1], ws, o1);
                        }
                    }
                    dst_acc[base + 0] = o0;
                    dst_acc[base + 1] = o1;
                }
            }
        }
    }
}

}  // namespace

extern "C" {

int ep_kv_int8_pack_f16(
    const void* k_f16,
    const void* v_f16,
    int64_t k_stride_b,
    int64_t k_stride_h,
    int64_t k_stride_n,
    int64_t v_stride_b,
    int64_t v_stride_h,
    int64_t v_stride_n,
    uint8_t* dst_u8,
    int batch_size,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    int64_t scales_off_bytes,
    int64_t token_bytes,
    void* cuda_stream
) {
    if (batch_size <= 0 || num_kv_heads <= 0 || seq_len <= 0 || head_dim <= 0) {
        return -1;
    }
    if ((head_dim & 3) != 0 || (k_stride_b & 3) != 0 || (k_stride_h & 3) != 0 || (k_stride_n & 3) != 0 ||
        (v_stride_b & 3) != 0 || (v_stride_h & 3) != 0 || (v_stride_n & 3) != 0) {
        return -2;
    }
    if ((reinterpret_cast<uintptr_t>(k_f16) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(v_f16) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(dst_u8) & 15u) != 0u) {
        return -3;
    }
    const int row_count = 2 * batch_size * num_kv_heads;
    const int64_t data_bytes = static_cast<int64_t>(row_count) * static_cast<int64_t>(head_dim);
    if ((scales_off_bytes & 1) != 0 || scales_off_bytes < data_bytes ||
        (token_bytes & 15) != 0 || token_bytes < scales_off_bytes + static_cast<int64_t>(row_count) * 2) {
        return -4;
    }

    const int d_u2 = head_dim >> 2;
    const dim3 block(kWarpsPerBlock * 32);
    const dim3 grid(seq_len, (row_count + kWarpsPerBlock - 1) / kWarpsPerBlock);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    kv_int8_pack_f16_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(k_f16),
        reinterpret_cast<const __half*>(v_f16),
        k_stride_b, k_stride_h, k_stride_n,
        v_stride_b, v_stride_h, v_stride_n,
        dst_u8,
        batch_size, num_kv_heads, seq_len, d_u2, row_count,
        static_cast<size_t>(scales_off_bytes),
        static_cast<size_t>(token_bytes)
    );
    return 0;
}

int ep_kv_int8_unpack_f16(
    const uint8_t* src_u8,
    void* dst_kv_f16,
    int batch_size,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    int64_t scales_off_bytes,
    int64_t token_bytes,
    int dst_seq_stride,
    int dst_offset,
    void* cuda_stream
) {
    if (batch_size <= 0 || num_kv_heads <= 0 || seq_len <= 0 || head_dim <= 0) {
        return -1;
    }
    if ((head_dim & 3) != 0 || dst_offset < 0 || dst_offset + seq_len > dst_seq_stride) {
        return -2;
    }
    if ((reinterpret_cast<uintptr_t>(src_u8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(dst_kv_f16) & 7u) != 0u) {
        return -3;
    }
    const int row_count = 2 * batch_size * num_kv_heads;
    const int64_t data_bytes = static_cast<int64_t>(row_count) * static_cast<int64_t>(head_dim);
    if ((scales_off_bytes & 1) != 0 || scales_off_bytes < data_bytes ||
        (token_bytes & 15) != 0 || token_bytes < scales_off_bytes + static_cast<int64_t>(row_count) * 2) {
        return -4;
    }

    const int d_u2 = head_dim >> 2;
    const dim3 block(kWarpsPerBlock * 32);
    const dim3 grid(seq_len, (row_count + kWarpsPerBlock - 1) / kWarpsPerBlock);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    kv_int8_unpack_f16_kernel<<<grid, block, 0, stream>>>(
        src_u8,
        reinterpret_cast<uint2*>(dst_kv_f16),
        batch_size, num_kv_heads, seq_len, d_u2, row_count,
        static_cast<size_t>(scales_off_bytes),
        static_cast<size_t>(token_bytes),
        dst_seq_stride, dst_offset
    );
    return 0;
}


int ep_kv_int8_flash_decode_f16(
    const void* q_f16,
    int64_t q_stride_b,
    int64_t q_stride_h,
    const uint8_t* kv_u8,
    void* out_f16,
    float* workspace_f32,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    int64_t scales_off_bytes,
    int64_t token_bytes,
    float softmax_scale,
    int max_splits,
    void* cuda_stream
) {
    if (batch_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || seq_len <= 0 || head_dim <= 0) {
        return -1;
    }
    if ((num_q_heads % num_kv_heads) != 0 || (head_dim & 3) != 0 || head_dim > 256) {
        return -2;
    }
    if ((q_stride_b & 3) != 0 || (q_stride_h & 3) != 0) {
        return -3;
    }
    if ((reinterpret_cast<uintptr_t>(q_f16) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(kv_u8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_f16) & 7u) != 0u) {
        return -4;
    }
    const int row_count = 2 * batch_size * num_kv_heads;
    const int64_t data_bytes = static_cast<int64_t>(row_count) * static_cast<int64_t>(head_dim);
    if ((scales_off_bytes & 1) != 0 || scales_off_bytes < data_bytes ||
        (token_bytes & 15) != 0 || token_bytes < scales_off_bytes + static_cast<int64_t>(row_count) * 2) {
        return -5;
    }

    const int bh_total = batch_size * num_q_heads;
    const int d_u2 = head_dim >> 2;
    int num_splits = 1;
    if (max_splits > 1 && seq_len > 64) {
        // Target >= 192 blocks to saturate 24+ SMs while keeping >= 32 tokens per split
        const int want_splits = (256 + bh_total - 1) / bh_total;
        const int max_by_len = (seq_len + 31) / 32;
        num_splits = want_splits;
        if (num_splits > max_by_len) num_splits = max_by_len;
        if (num_splits > max_splits) num_splits = max_splits;
        if (num_splits < 1) num_splits = 1;
    }
    if (num_splits > 1 && workspace_f32 == nullptr) {
        return -6;
    }

    const size_t total_slots = static_cast<size_t>(bh_total) * static_cast<size_t>(num_splits);
    float* partial_m = workspace_f32;
    float* partial_l = workspace_f32 + total_slots;
    float* partial_acc = workspace_f32 + 2 * total_slots;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    const dim3 grid1(bh_total, num_splits);
    const dim3 block1(kWarpsPerBlock * 32);

    kv_int8_flash_decode_split_kernel<<<grid1, block1, 0, stream>>>(
        reinterpret_cast<const __half*>(q_f16),
        q_stride_b,
        q_stride_h,
        kv_u8,
        reinterpret_cast<uint2*>(out_f16),
        partial_m,
        partial_l,
        partial_acc,
        batch_size,
        num_q_heads,
        num_kv_heads,
        seq_len,
        head_dim,
        d_u2,
        static_cast<size_t>(scales_off_bytes),
        static_cast<size_t>(token_bytes),
        softmax_scale,
        num_splits
    );

    if (num_splits > 1) {
        kv_int8_flash_decode_reduce_kernel<<<bh_total, 32, 0, stream>>>(
            partial_m,
            partial_l,
            partial_acc,
            reinterpret_cast<uint2*>(out_f16),
            head_dim,
            d_u2,
            num_splits
        );
    }
    return 0;
}


int ep_kv_int4_pack_f16(
    const void* k_f16,
    const void* v_f16,
    int64_t k_stride_b,
    int64_t k_stride_h,
    int64_t k_stride_n,
    int64_t v_stride_b,
    int64_t v_stride_h,
    int64_t v_stride_n,
    uint8_t* dst_u8,
    int batch_size,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    int group_size,
    int64_t params_off_bytes,
    int64_t token_bytes,
    void* cuda_stream
) {
    if (seq_len <= 0) return 0;
    if (batch_size <= 0 || num_kv_heads <= 0 || head_dim <= 0) return -1;
    if ((group_size != 32 && group_size != 64) || (head_dim % group_size) != 0) return -1;
    if ((k_stride_b & 1) != 0 || (k_stride_h & 1) != 0 || (k_stride_n & 1) != 0) return -1;
    if ((v_stride_b & 1) != 0 || (v_stride_h & 1) != 0 || (v_stride_n & 1) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(k_f16) & 3) != 0 || (reinterpret_cast<uintptr_t>(v_f16) & 3) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(dst_u8) & 3) != 0) return -1;
    if ((params_off_bytes & 3) != 0 || (token_bytes & 3) != 0) return -1;

    const int row_count = 2 * batch_size * num_kv_heads;
    const int groups_per_row = head_dim / group_size;
    const int64_t data_bytes = static_cast<int64_t>(row_count) * static_cast<int64_t>(head_dim >> 1);
    const int64_t param_bytes = static_cast<int64_t>(row_count) * static_cast<int64_t>(groups_per_row) * 4;
    if (params_off_bytes < data_bytes || token_bytes < params_off_bytes + param_bytes) return -1;

    const dim3 grid(seq_len, (row_count + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const dim3 block(kWarpsPerBlock * 32);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    if (group_size == 64) {
        kv_int4_pack_f16_kernel<64><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(k_f16),
            reinterpret_cast<const __half*>(v_f16),
            k_stride_b, k_stride_h, k_stride_n,
            v_stride_b, v_stride_h, v_stride_n,
            dst_u8, batch_size, num_kv_heads, seq_len, head_dim, row_count,
            static_cast<size_t>(params_off_bytes), static_cast<size_t>(token_bytes)
        );
    } else {
        kv_int4_pack_f16_kernel<32><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(k_f16),
            reinterpret_cast<const __half*>(v_f16),
            k_stride_b, k_stride_h, k_stride_n,
            v_stride_b, v_stride_h, v_stride_n,
            dst_u8, batch_size, num_kv_heads, seq_len, head_dim, row_count,
            static_cast<size_t>(params_off_bytes), static_cast<size_t>(token_bytes)
        );
    }
    return 0;
}

int ep_kv_int4_unpack_f16(
    const uint8_t* src_u8,
    void* dst_kv_f16,
    int batch_size,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    int group_size,
    int64_t params_off_bytes,
    int64_t token_bytes,
    int dst_seq_stride,
    int dst_offset,
    void* cuda_stream
) {
    if (seq_len <= 0) return 0;
    if (batch_size <= 0 || num_kv_heads <= 0 || head_dim <= 0) return -1;
    if ((group_size != 32 && group_size != 64) || (head_dim % group_size) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(src_u8) & 3) != 0 || (reinterpret_cast<uintptr_t>(dst_kv_f16) & 3) != 0) return -1;
    if ((params_off_bytes & 3) != 0 || (token_bytes & 3) != 0) return -1;

    const int row_count = 2 * batch_size * num_kv_heads;
    const dim3 grid(seq_len, (row_count + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const dim3 block(kWarpsPerBlock * 32);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    if (group_size == 64) {
        kv_int4_unpack_f16_kernel<64><<<grid, block, 0, stream>>>(
            src_u8,
            reinterpret_cast<__half2*>(dst_kv_f16),
            batch_size, num_kv_heads, seq_len, head_dim, row_count,
            static_cast<size_t>(params_off_bytes), static_cast<size_t>(token_bytes),
            dst_seq_stride, dst_offset
        );
    } else {
        kv_int4_unpack_f16_kernel<32><<<grid, block, 0, stream>>>(
            src_u8,
            reinterpret_cast<__half2*>(dst_kv_f16),
            batch_size, num_kv_heads, seq_len, head_dim, row_count,
            static_cast<size_t>(params_off_bytes), static_cast<size_t>(token_bytes),
            dst_seq_stride, dst_offset
        );
    }
    return 0;
}

int ep_kv_int4_flash_decode_f16(
    const void* q_f16,
    int64_t q_stride_b,
    int64_t q_stride_h,
    const uint8_t* kv_u8,
    void* out_f16,
    float* workspace_f32,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    int group_size,
    int64_t params_off_bytes,
    int64_t token_bytes,
    float softmax_scale,
    int max_splits,
    void* cuda_stream
) {
    if (batch_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || seq_len <= 0 || head_dim <= 0) {
        return -1;
    }
    if ((num_q_heads % num_kv_heads) != 0) return -1;
    if ((group_size != 32 && group_size != 64) || (head_dim % group_size) != 0 || head_dim > 256) return -1;
    if ((q_stride_b & 1) != 0 || (q_stride_h & 1) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(q_f16) & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(kv_u8) & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(out_f16) & 7) != 0) {
        return -1;
    }
    if ((params_off_bytes & 3) != 0 || (token_bytes & 3) != 0) return -1;

    const int bh_total = batch_size * num_q_heads;
    int num_splits = 1;
    if (max_splits > 1 && seq_len >= 128) {
        const int target_splits = (seq_len + 127) / 128;
        const int sm_target = (bh_total < 64) ? (64 / bh_total + 1) : 2;
        num_splits = target_splits < sm_target ? target_splits : sm_target;
        if (seq_len >= 2048) {
            const int long_splits = (seq_len + 511) / 512;
            if (long_splits > num_splits) num_splits = long_splits;
        }
        if (num_splits > max_splits) num_splits = max_splits;
        if (num_splits < 1) num_splits = 1;
    }

    float* partial_m = workspace_f32;
    float* partial_l = workspace_f32 + static_cast<size_t>(bh_total) * static_cast<size_t>(num_splits);
    float* partial_acc = partial_l + static_cast<size_t>(bh_total) * static_cast<size_t>(num_splits);

    const dim3 grid(bh_total, num_splits);
    const dim3 block(kWarpsPerBlock * 32);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    if (group_size == 64) {
        if (head_dim <= 128) {
            kv_int4_flash_decode_f16_kernel<64, 2><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __half*>(q_f16), q_stride_b, q_stride_h,
                kv_u8, reinterpret_cast<__half2*>(out_f16),
                partial_m, partial_l, partial_acc,
                batch_size, num_q_heads, num_kv_heads, seq_len, head_dim,
                static_cast<size_t>(params_off_bytes), static_cast<size_t>(token_bytes),
                softmax_scale, num_splits
            );
        } else {
            kv_int4_flash_decode_f16_kernel<64, 4><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __half*>(q_f16), q_stride_b, q_stride_h,
                kv_u8, reinterpret_cast<__half2*>(out_f16),
                partial_m, partial_l, partial_acc,
                batch_size, num_q_heads, num_kv_heads, seq_len, head_dim,
                static_cast<size_t>(params_off_bytes), static_cast<size_t>(token_bytes),
                softmax_scale, num_splits
            );
        }
    } else {
        if (head_dim <= 128) {
            kv_int4_flash_decode_f16_kernel<32, 2><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __half*>(q_f16), q_stride_b, q_stride_h,
                kv_u8, reinterpret_cast<__half2*>(out_f16),
                partial_m, partial_l, partial_acc,
                batch_size, num_q_heads, num_kv_heads, seq_len, head_dim,
                static_cast<size_t>(params_off_bytes), static_cast<size_t>(token_bytes),
                softmax_scale, num_splits
            );
        } else {
            kv_int4_flash_decode_f16_kernel<32, 4><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __half*>(q_f16), q_stride_b, q_stride_h,
                kv_u8, reinterpret_cast<__half2*>(out_f16),
                partial_m, partial_l, partial_acc,
                batch_size, num_q_heads, num_kv_heads, seq_len, head_dim,
                static_cast<size_t>(params_off_bytes), static_cast<size_t>(token_bytes),
                softmax_scale, num_splits
            );
        }
    }

    if (num_splits > 1) {
        const int d_u2 = head_dim >> 2;
        kv_int8_flash_decode_reduce_kernel<<<bh_total, 32, 0, stream>>>(
            partial_m, partial_l, partial_acc,
            reinterpret_cast<uint2*>(out_f16),
            head_dim, d_u2, num_splits
        );
    }
    return 0;
}


int ep_kv_page_minmax_update_f16(
    const void* k_f16,
    int64_t k_stride_b,
    int64_t k_stride_h,
    int64_t k_stride_n,
    int8_t* minmax_i8,
    void* scales_f16,
    int batch_size,
    int num_kv_heads,
    int head_dim,
    int old_len,
    int new_len,
    int page_size,
    int cap_pages,
    void* cuda_stream
) {
    if (new_len <= 0) return 0;
    if (batch_size <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 || page_size <= 0 || old_len < 0) {
        return -1;
    }
    const int first_page = old_len / page_size;
    const int last_page = (old_len + new_len - 1) / page_size;
    if (last_page >= cap_pages) return -2;

    const int num_touched = last_page - first_page + 1;
    const dim3 grid(num_touched, batch_size * num_kv_heads);
    const dim3 block(32);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    if (head_dim <= 128) {
        kv_page_minmax_update_f16_kernel<4><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(k_f16),
            k_stride_b, k_stride_h, k_stride_n,
            minmax_i8,
            reinterpret_cast<__half*>(scales_f16),
            batch_size, num_kv_heads, head_dim, old_len, new_len, page_size, first_page
        );
    } else {
        kv_page_minmax_update_f16_kernel<8><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(k_f16),
            k_stride_b, k_stride_h, k_stride_n,
            minmax_i8,
            reinterpret_cast<__half*>(scales_f16),
            batch_size, num_kv_heads, head_dim, old_len, new_len, page_size, first_page
        );
    }
    return 0;
}

int ep_kv_quest_score_pages_i8(
    const void* q_f16,
    int64_t q_stride_b,
    int64_t q_stride_h,
    const int8_t* minmax_i8,
    const void* scales_f16,
    float* scores_f32,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int num_pages,
    int head_dim,
    int sink_pages,
    int recent_pages,
    void* cuda_stream
) {
    if (num_pages <= 0) return 0;
    if (batch_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || head_dim > 256) {
        return -1;
    }
    if ((num_q_heads % num_kv_heads) != 0) return -2;

    const dim3 grid((num_pages + kWarpsPerBlock - 1) / kWarpsPerBlock, batch_size * num_kv_heads);
    const dim3 block(kWarpsPerBlock * 32);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    if (head_dim <= 128) {
        kv_quest_score_pages_i8_kernel<4><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(q_f16),
            q_stride_b, q_stride_h,
            minmax_i8,
            reinterpret_cast<const __half*>(scales_f16),
            scores_f32,
            batch_size, num_q_heads, num_kv_heads, num_pages, head_dim, sink_pages, recent_pages
        );
    } else {
        kv_quest_score_pages_i8_kernel<8><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(q_f16),
            q_stride_b, q_stride_h,
            minmax_i8,
            reinterpret_cast<const __half*>(scales_f16),
            scores_f32,
            batch_size, num_q_heads, num_kv_heads, num_pages, head_dim, sink_pages, recent_pages
        );
    }
    return 0;
}

int ep_kv_int4_sparse_flash_decode_f16(
    const void* q_f16,
    int64_t q_stride_b,
    int64_t q_stride_h,
    const uint8_t* kv_u8,
    const int64_t* page_indices,
    void* out_f16,
    float* workspace_f32,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int num_selected_pages,
    int page_size,
    int head_dim,
    int group_size,
    int64_t params_off_bytes,
    int64_t token_bytes,
    float softmax_scale,
    int max_splits,
    void* cuda_stream
) {
    if (batch_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || seq_len <= 0 ||
        num_selected_pages <= 0 || page_size <= 0 || head_dim <= 0) {
        return -1;
    }
    if ((num_q_heads % num_kv_heads) != 0) return -1;
    if ((group_size != 32 && group_size != 64) || (head_dim % group_size) != 0 || head_dim > 256) return -1;
    if ((q_stride_b & 1) != 0 || (q_stride_h & 1) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(q_f16) & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(kv_u8) & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(out_f16) & 7) != 0) {
        return -1;
    }
    if ((params_off_bytes & 3) != 0 || (token_bytes & 3) != 0) return -1;

    const int bh_total = batch_size * num_q_heads;
    const int total_virt = num_selected_pages * page_size;
    int num_splits = 1;
    if (max_splits > 1 && total_virt >= 128) {
        const int target_splits = (total_virt + 127) / 128;
        const int sm_target = (bh_total < 64) ? (64 / bh_total + 1) : 2;
        num_splits = target_splits < sm_target ? target_splits : sm_target;
        if (total_virt >= 2048) {
            const int long_splits = (total_virt + 511) / 512;
            if (long_splits > num_splits) num_splits = long_splits;
        }
        if (num_splits > max_splits) num_splits = max_splits;
        if (num_splits < 1) num_splits = 1;
    }

    float* partial_m = workspace_f32;
    float* partial_l = workspace_f32 + static_cast<size_t>(bh_total) * static_cast<size_t>(num_splits);
    float* partial_acc = partial_l + static_cast<size_t>(bh_total) * static_cast<size_t>(num_splits);

    const dim3 grid(bh_total, num_splits);
    const dim3 block(kWarpsPerBlock * 32);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    if (group_size == 64) {
        if (head_dim <= 128) {
            kv_int4_sparse_flash_decode_f16_kernel<64, 2><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __half*>(q_f16), q_stride_b, q_stride_h,
                kv_u8, page_indices, reinterpret_cast<__half2*>(out_f16),
                partial_m, partial_l, partial_acc,
                batch_size, num_q_heads, num_kv_heads, seq_len, num_selected_pages, page_size, head_dim,
                static_cast<size_t>(params_off_bytes), static_cast<size_t>(token_bytes),
                softmax_scale, num_splits
            );
        } else {
            kv_int4_sparse_flash_decode_f16_kernel<64, 4><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __half*>(q_f16), q_stride_b, q_stride_h,
                kv_u8, page_indices, reinterpret_cast<__half2*>(out_f16),
                partial_m, partial_l, partial_acc,
                batch_size, num_q_heads, num_kv_heads, seq_len, num_selected_pages, page_size, head_dim,
                static_cast<size_t>(params_off_bytes), static_cast<size_t>(token_bytes),
                softmax_scale, num_splits
            );
        }
    } else {
        if (head_dim <= 128) {
            kv_int4_sparse_flash_decode_f16_kernel<32, 2><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __half*>(q_f16), q_stride_b, q_stride_h,
                kv_u8, page_indices, reinterpret_cast<__half2*>(out_f16),
                partial_m, partial_l, partial_acc,
                batch_size, num_q_heads, num_kv_heads, seq_len, num_selected_pages, page_size, head_dim,
                static_cast<size_t>(params_off_bytes), static_cast<size_t>(token_bytes),
                softmax_scale, num_splits
            );
        } else {
            kv_int4_sparse_flash_decode_f16_kernel<32, 4><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __half*>(q_f16), q_stride_b, q_stride_h,
                kv_u8, page_indices, reinterpret_cast<__half2*>(out_f16),
                partial_m, partial_l, partial_acc,
                batch_size, num_q_heads, num_kv_heads, seq_len, num_selected_pages, page_size, head_dim,
                static_cast<size_t>(params_off_bytes), static_cast<size_t>(token_bytes),
                softmax_scale, num_splits
            );
        }
    }

    if (num_splits > 1) {
        const int d_u2 = head_dim >> 2;
        kv_int8_flash_decode_reduce_kernel<<<bh_total, 32, 0, stream>>>(
            partial_m, partial_l, partial_acc,
            reinterpret_cast<uint2*>(out_f16),
            head_dim, d_u2, num_splits
        );
    }
    return 0;
}

}  // extern "C"
