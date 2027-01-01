#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Pack & symmetrically quantize FP16 K,V [B, H, N, D] into token-major INT8 records:
 *   per token: [2*B*H*D bytes int8 (K then V)] [pad to 2B] [2*B*H fp16 scales] [pad to 16B]
 *
 * Strides are in FP16 elements (innermost D stride must be 1).
 * Returns 0 on success, non-zero on unsupported shape/alignment (caller falls back).
 */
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
);

/**
 * Unpack & dequantize token-major INT8 KV records [N, token_bytes] directly into
 * dst_kv [2, B, H, dst_seq_stride, D] FP16 at sequence offset `dst_offset`.
 *
 * Returns 0 on success, non-zero on unsupported shape/alignment (caller falls back).
 */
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
);


/**
 * Fused Split-K INT8 Flash-Decoding for single-token decode (q_len == 1).
 *
 * Reads Q [B, H_q, 1, D] (FP16) and token-major INT8 KV [S, token_bytes] (uint8)
 * directly (no FP16 active_kv unpack), supporting both MHA and GQA (H_q % H_kv == 0),
 * and writes O [B, H_q, 1, D] (FP16, contiguous).
 *
 * `workspace_f32` must hold at least `B * H_q * max_splits * (D + 2)` floats.
 * Returns 0 on success, non-zero on unsupported shape/alignment (caller falls back).
 */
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
);


/**
 * Pack & asymmetrically quantize FP16 K,V [B, H, N, D] into token-major INT4 records:
 *   per token: [2*B*H*(D/2) bytes uint4 packed nibbles (K then V)]
 *              [pad to 4B] [2*B*H*(D/G) half2 (scale, min) params] [pad to 16B]
 *
 * Supports group_size in {32, 64} with head_dim % group_size == 0.
 * Returns 0 on success, non-zero on unsupported shape/alignment (caller falls back).
 */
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
);

/**
 * Unpack & dequantize token-major INT4 KV records [N, token_bytes] directly into
 * dst_kv [2, B, H, dst_seq_stride, D] FP16 at sequence offset `dst_offset`.
 */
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
);

/**
 * Fused Split-K INT4 Flash-Decoding for single-token decode (q_len == 1).
 *
 * Reads Q [B, H_q, 1, D] (FP16) and token-major INT4 KV [S, token_bytes] (uint8)
 * directly (no FP16 active_kv unpack), supporting both MHA and GQA (H_q % H_kv == 0),
 * and writes O [B, H_q, 1, D] (FP16, contiguous).
 */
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
);


/*
 * Update GPU-resident per-page INT8 Key min/max index incrementally for Quest-style sparse KV.
 *
 * k_f16:      [B, H_kv, new_len, D] FP16 (arbitrary B/H/N strides, contiguous D).
 * minmax_i8:  [cap_pages, B, H_kv, 2, D] int8 (0 = min, 1 = max), conservative floor/ceil bounds.
 * scales_f16: [cap_pages, B, H_kv] FP16 per-(page, b, h_kv) symmetric scale.
 */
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
);

/*
 * Compute Quest upper-bound attention scores per (B, H_kv, page) on GPU.
 * Sink pages (< sink_pages) and recent pages (>= num_pages - recent_pages) receive +1e30f
 * so downstream GPU torch.topk always selects them without CPU synchronization.
 */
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
);

/*
 * Sparse Split-K Flash-Decoding directly over token-major INT4 KV using per-(B, H_kv) page indices.
 * page_indices: [B, H_kv, num_selected_pages] int64_t (directly accepts torch.topk indices on GPU).
 */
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
);

#ifdef __cplusplus
}
#endif
