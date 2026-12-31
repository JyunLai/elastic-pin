#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Warp-level W4A16 NF4 GEMV for single-token decode (M == 1), FP16 input/output.
 * Returns 0 on success, non-zero on unsupported shape/alignment (caller falls back).
 */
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
);

/**
 * Fused W4A16 NF4 SwiGLU gate+up projection: out = silu(gate(x)) * up(x), FP16 input/output.
 * Returns 0 on success, non-zero on unsupported shape/alignment (caller falls back).
 */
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
);

/**
 * Fused 2-kernel Routed NF4 MoE SwiGLU (gate_up_silu + weighted down_reduce) for M == 1.
 * Accepts host-side active slot IDs & weights directly (zero H2D staging copy).
 * Returns 0 on success, non-zero on unsupported shape/alignment (caller falls back to Triton).
 */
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
);

#ifdef __cplusplus
}
#endif
