"""Group-wise NF4 (4-bit NormalFloat) quantization & Triton kernels for SM 7.5+.

Zero external dependencies beyond PyTorch and Triton. Designed to sit directly
on top of libelasticpin's 2 MiB-aligned FILE_BACKED_READONLY slab pool:
  - Decode (M == 1): fused W4A16 GEMV reads packed 4-bit weights once (no FP16 layer buffer)
  - Prefill (M > 1): coalesced fp16x2 dequant into a single shared matrix scratch + cuBLAS
"""

from typing import List, Optional, Tuple

import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dispatch import detect_arch_profile

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


# Standard QLoRA NormalFloat4 codebook (strictly ascending, exact 0.0 at index 7)
NF4_LUT_LIST: Tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)
NF4_MIDPOINTS_LIST: Tuple[float, ...] = tuple(
    0.5 * (NF4_LUT_LIST[i] + NF4_LUT_LIST[i + 1]) for i in range(15)
)
_MIDPOINT_CACHE = {}
_LUT_CACHE = {}


def _get_midpoints(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _MIDPOINT_CACHE.get(key)
    if t is None:
        t = torch.tensor(NF4_MIDPOINTS_LIST, dtype=torch.float32, device=device)
        _MIDPOINT_CACHE[key] = t
    return t


def _get_lut(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (str(device), dtype)
    t = _LUT_CACHE.get(key)
    if t is None:
        t = torch.tensor(NF4_LUT_LIST, dtype=dtype, device=device)
        _LUT_CACHE[key] = t
    return t


def quantize_nf4_groupwise(
    weight: torch.Tensor, group_size: int = 64
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight tensor (out_f, in_f) into packed NF4 uint8 + FP16 scales.

    Returns:
      qweight: uint8 contiguous tensor of shape (out_f, in_f // 2)
               low nibble = even col, high nibble = odd col
      scales : float16 contiguous tensor of shape (out_f, in_f // group_size)
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    out_f, in_f = weight.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features ({in_f}) must be divisible by group_size ({group_size})")
    if group_size % 2 != 0:
        raise ValueError(f"group_size ({group_size}) must be even")

    num_groups = in_f // group_size
    w_f32 = weight.to(torch.float32).contiguous().view(out_f, num_groups, group_size)

    absmax = w_f32.abs().amax(dim=-1)
    scales = absmax.to(torch.float16)
    scales_f32 = scales.to(torch.float32)
    denom = torch.where(scales_f32 > 0.0, scales_f32, torch.ones_like(scales_f32))

    w_norm = (w_f32 / denom.unsqueeze(-1)).contiguous()
    mids = _get_midpoints(weight.device)
    q = torch.searchsorted(mids, w_norm).to(torch.uint8).view(out_f, in_f)

    low = q[:, 0::2] & 0x0F
    high = (q[:, 1::2] & 0x0F) << 4
    qweight = (low | high).contiguous()
    return qweight, scales.contiguous()


def dequantize_nf4_ref(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 64,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Pure PyTorch reference NF4 dequantizer (for unit tests and CPU fallback)."""
    out_f, k_bytes = qweight.shape
    in_f = k_bytes * 2
    num_groups = in_f // group_size

    q_lo = (qweight & 0x0F).to(torch.long)
    q_hi = ((qweight >> 4) & 0x0F).to(torch.long)
    q_full = torch.empty((out_f, in_f), dtype=torch.long, device=qweight.device)
    q_full[:, 0::2] = q_lo
    q_full[:, 1::2] = q_hi

    lut = _get_lut(qweight.device, torch.float32)
    vals = lut[q_full].view(out_f, num_groups, group_size)
    out = (vals * scales.to(torch.float32).unsqueeze(-1)).view(out_f, in_f)
    return out.to(out_dtype)


if HAS_TRITON:

    @triton.jit
    def _nf4_dequant_elem(q):
        # Balanced 4-level mux tree in registers (zero gather memory traffic)
        b0 = (q & 1) != 0
        b1 = (q & 2) != 0
        b2 = (q & 4) != 0
        b3 = (q & 8) != 0

        v01 = tl.where(b0, -0.6961928009986877, -1.0)
        v23 = tl.where(b0, -0.39491748809814453, -0.5250730514526367)
        v45 = tl.where(b0, -0.18477343022823334, -0.28444138169288635)
        v67 = tl.where(b0, 0.0, -0.09105003625154495)
        v89 = tl.where(b0, 0.16093020141124725, 0.07958029955625534)
        vAB = tl.where(b0, 0.33791524171829224, 0.24611230194568634)
        vCD = tl.where(b0, 0.5626170039176941, 0.44070982933044434)
        vEF = tl.where(b0, 1.0, 0.7229568362236023)

        v03 = tl.where(b1, v23, v01)
        v47 = tl.where(b1, v67, v45)
        v8B = tl.where(b1, vAB, v89)
        vCF = tl.where(b1, vEF, vCD)

        v07 = tl.where(b2, v47, v03)
        v8F = tl.where(b2, vCF, v8B)
        return tl.where(b3, v8F, v07).to(tl.float32)

    @triton.jit
    def _nf4_dequant_kernel(
        qw_ptr,
        sc_ptr,
        lut_ptr,
        out_i32_ptr,
        total_bytes,
        K_bytes,
        HALF_GROUP: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_p = pid * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES)
        mask = offs_p < total_bytes

        row = offs_p // K_bytes
        col_b = offs_p - row * K_bytes
        grp = col_b // HALF_GROUP
        num_grps = K_bytes // HALF_GROUP

        qw = tl.load(qw_ptr + offs_p, mask=mask, other=0).to(tl.int32)
        sc = tl.load(sc_ptr + row * num_grps + grp, mask=mask, other=0.0).to(tl.float32)

        w_lo = (tl.load(lut_ptr + (qw & 0x0F)) * sc).to(tl.float16)
        w_hi = (tl.load(lut_ptr + ((qw >> 4) & 0x0F)) * sc).to(tl.float16)

        # Pack two adjacent fp16 values into a single little-endian int32 for coalesced stores
        lo_bits = w_lo.to(tl.uint16, bitcast=True).to(tl.int32)
        hi_bits = w_hi.to(tl.uint16, bitcast=True).to(tl.int32)
        tl.store(out_i32_ptr + offs_p, lo_bits | (hi_bits << 16), mask=mask)

    @triton.jit
    def _nf4_gemv_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        bias_ptr,
        lut_ptr,
        y_ptr,
        N,
        K_bytes,
        num_grps,
        stride_qwn,
        stride_scn,
        HAS_BIAS: tl.constexpr,
        HALF_GROUP: tl.constexpr,
        G_PER_TILE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        EVEN_N: tl.constexpr,
        EVEN_G: tl.constexpr,
        X_IS_FP16: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        BLOCK_KB: tl.constexpr = G_PER_TILE * HALF_GROUP
        acc = tl.zeros((BLOCK_N, G_PER_TILE), dtype=tl.float32)

        for g0 in range(0, num_grps, G_PER_TILE):
            offs_g = g0 + tl.arange(0, G_PER_TILE)
            offs_kb = g0 * HALF_GROUP + tl.arange(0, BLOCK_KB)
            mask_kb = offs_kb < K_bytes

            if X_IS_FP16:
                if EVEN_G:
                    x_u32 = tl.load(x_ptr + offs_kb)
                else:
                    x_u32 = tl.load(x_ptr + offs_kb, mask=mask_kb, other=0)
                x_lo = (x_u32 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                x_hi = ((x_u32 >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            else:
                x_lo = tl.load(x_ptr + offs_kb * 2, mask=mask_kb, other=0.0).to(tl.float32)
                x_hi = tl.load(x_ptr + offs_kb * 2 + 1, mask=mask_kb, other=0.0).to(tl.float32)

            x_lo_3d = tl.reshape(x_lo, (1, G_PER_TILE, HALF_GROUP))
            x_hi_3d = tl.reshape(x_hi, (1, G_PER_TILE, HALF_GROUP))

            if EVEN_G and EVEN_N:
                qw = tl.load(qw_ptr + offs_n[:, None] * stride_qwn + offs_kb[None, :]).to(tl.int32)
                sc = tl.load(sc_ptr + offs_n[:, None] * stride_scn + offs_g[None, :]).to(tl.float32)
            else:
                mask_g = offs_g < num_grps
                qw = tl.load(
                    qw_ptr + offs_n[:, None] * stride_qwn + offs_kb[None, :],
                    mask=mask_n[:, None] & mask_kb[None, :],
                    other=0,
                ).to(tl.int32)
                sc = tl.load(
                    sc_ptr + offs_n[:, None] * stride_scn + offs_g[None, :],
                    mask=mask_n[:, None] & mask_g[None, :],
                    other=0.0,
                ).to(tl.float32)

            w_lo = tl.load(lut_ptr + (qw & 0x0F))
            w_hi = tl.load(lut_ptr + ((qw >> 4) & 0x0F))

            dot = tl.sum(
                tl.reshape(w_lo, (BLOCK_N, G_PER_TILE, HALF_GROUP)) * x_lo_3d
                + tl.reshape(w_hi, (BLOCK_N, G_PER_TILE, HALF_GROUP)) * x_hi_3d,
                axis=2,
            )
            acc += dot * sc

        out = tl.sum(acc, axis=1)
        if HAS_BIAS:
            out += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        if EVEN_N:
            tl.store(y_ptr + offs_n, out.to(y_ptr.dtype.element_ty))
        else:
            tl.store(y_ptr + offs_n, out.to(y_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _nf4_moe_gate_up_silu_kernel(
        x_i32_ptr,
        topk_idx_ptr,
        buf_u8_ptr,
        buf_f16_ptr,
        lut_ptr,
        mid_ptr,
        num_experts,
        inter_dim,
        K_bytes,
        num_grps,
        stride_exp_b,
        stride_exp_f16,
        gu_sc_off_f16,
        HALF_GROUP: tl.constexpr,
        G_PER_TILE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        EVEN_N: tl.constexpr,
        EVEN_G: tl.constexpr,
        USE_LUT: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < inter_dim

        eidx = tl.load(topk_idx_ptr + pid_k).to(tl.int64)
        if eidx < 0 or eidx >= num_experts:
            zeros = tl.zeros((BLOCK_N,), dtype=mid_ptr.dtype.element_ty)
            if EVEN_N:
                tl.store(mid_ptr + pid_k * inter_dim + offs_n, zeros)
            else:
                tl.store(mid_ptr + pid_k * inter_dim + offs_n, zeros, mask=mask_n)
            return

        gu_qw_base = buf_u8_ptr + eidx * stride_exp_b
        gu_sc_base = buf_f16_ptr + eidx * stride_exp_f16 + gu_sc_off_f16

        BLOCK_KB: tl.constexpr = G_PER_TILE * HALF_GROUP
        acc_g = tl.zeros((BLOCK_N, G_PER_TILE), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N, G_PER_TILE), dtype=tl.float32)
        row_g = offs_n[:, None]
        row_u = (offs_n + inter_dim)[:, None]

        for g0 in range(0, num_grps, G_PER_TILE):
            offs_g = g0 + tl.arange(0, G_PER_TILE)
            offs_kb = g0 * HALF_GROUP + tl.arange(0, BLOCK_KB)

            if EVEN_G:
                x_u32 = tl.load(x_i32_ptr + offs_kb)
            else:
                x_u32 = tl.load(x_i32_ptr + offs_kb, mask=offs_kb < K_bytes, other=0)

            x_lo = (x_u32 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            x_hi = ((x_u32 >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            x_lo_3d = tl.reshape(x_lo, (1, G_PER_TILE, HALF_GROUP))
            x_hi_3d = tl.reshape(x_hi, (1, G_PER_TILE, HALF_GROUP))

            if EVEN_G and EVEN_N:
                qw_g = tl.load(gu_qw_base + row_g * K_bytes + offs_kb[None, :]).to(tl.int32)
                sc_g = tl.load(gu_sc_base + row_g * num_grps + offs_g[None, :]).to(tl.float32)
                qw_u = tl.load(gu_qw_base + row_u * K_bytes + offs_kb[None, :]).to(tl.int32)
                sc_u = tl.load(gu_sc_base + row_u * num_grps + offs_g[None, :]).to(tl.float32)
            else:
                mask_kb = offs_kb < K_bytes
                mask_g = offs_g < num_grps
                mk = mask_n[:, None] & mask_kb[None, :]
                mg = mask_n[:, None] & mask_g[None, :]
                qw_g = tl.load(gu_qw_base + row_g * K_bytes + offs_kb[None, :], mask=mk, other=0).to(tl.int32)
                sc_g = tl.load(gu_sc_base + row_g * num_grps + offs_g[None, :], mask=mg, other=0.0).to(tl.float32)
                qw_u = tl.load(gu_qw_base + row_u * K_bytes + offs_kb[None, :], mask=mk, other=0).to(tl.int32)
                sc_u = tl.load(gu_sc_base + row_u * num_grps + offs_g[None, :], mask=mg, other=0.0).to(tl.float32)

            if USE_LUT:
                w_lo_g = tl.load(lut_ptr + (qw_g & 0x0F))
                w_hi_g = tl.load(lut_ptr + ((qw_g >> 4) & 0x0F))
                w_lo_u = tl.load(lut_ptr + (qw_u & 0x0F))
                w_hi_u = tl.load(lut_ptr + ((qw_u >> 4) & 0x0F))
            else:
                w_lo_g = _nf4_dequant_elem(qw_g & 0x0F)
                w_hi_g = _nf4_dequant_elem((qw_g >> 4) & 0x0F)
                w_lo_u = _nf4_dequant_elem(qw_u & 0x0F)
                w_hi_u = _nf4_dequant_elem((qw_u >> 4) & 0x0F)

            dot_g = tl.sum(
                tl.reshape(w_lo_g, (BLOCK_N, G_PER_TILE, HALF_GROUP)) * x_lo_3d
                + tl.reshape(w_hi_g, (BLOCK_N, G_PER_TILE, HALF_GROUP)) * x_hi_3d,
                axis=2,
            )
            dot_u = tl.sum(
                tl.reshape(w_lo_u, (BLOCK_N, G_PER_TILE, HALF_GROUP)) * x_lo_3d
                + tl.reshape(w_hi_u, (BLOCK_N, G_PER_TILE, HALF_GROUP)) * x_hi_3d,
                axis=2,
            )
            acc_g += dot_g * sc_g
            acc_u += dot_u * sc_u

        gate = tl.sum(acc_g, axis=1)
        up = tl.sum(acc_u, axis=1)
        out = (gate * tl.sigmoid(gate)) * up
        if EVEN_N:
            tl.store(mid_ptr + pid_k * inter_dim + offs_n, out.to(mid_ptr.dtype.element_ty))
        else:
            tl.store(mid_ptr + pid_k * inter_dim + offs_n, out.to(mid_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _nf4_moe_down_reduce_kernel(
        mid_i32_ptr,
        topk_idx_ptr,
        topk_wt_ptr,
        buf_u8_ptr,
        buf_f16_ptr,
        lut_ptr,
        y_ptr,
        num_experts,
        hidden_dim,
        K_bytes,
        num_grps,
        stride_exp_b,
        stride_exp_f16,
        dn_qw_off_b,
        dn_sc_off_f16,
        num_active,
        HALF_GROUP: tl.constexpr,
        G_PER_TILE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        EVEN_N: tl.constexpr,
        EVEN_G: tl.constexpr,
        USE_LUT: tl.constexpr,
        ACCUM: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < hidden_dim
        row_n = offs_n[:, None]

        BLOCK_KB: tl.constexpr = G_PER_TILE * HALF_GROUP
        out_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k in range(num_active):
            eidx = tl.load(topk_idx_ptr + k).to(tl.int64)
            wt = tl.load(topk_wt_ptr + k).to(tl.float32)
            valid = (eidx >= 0) & (eidx < num_experts)
            safe_e = tl.where(valid, eidx, 0)
            eff_wt = tl.where(valid, wt, 0.0)

            dn_qw_base = buf_u8_ptr + safe_e * stride_exp_b + dn_qw_off_b
            dn_sc_base = buf_f16_ptr + safe_e * stride_exp_f16 + dn_sc_off_f16
            x_row_i32 = mid_i32_ptr + k * K_bytes

            acc = tl.zeros((BLOCK_N, G_PER_TILE), dtype=tl.float32)
            for g0 in range(0, num_grps, G_PER_TILE):
                offs_g = g0 + tl.arange(0, G_PER_TILE)
                offs_kb = g0 * HALF_GROUP + tl.arange(0, BLOCK_KB)

                if EVEN_G:
                    x_u32 = tl.load(x_row_i32 + offs_kb)
                else:
                    x_u32 = tl.load(x_row_i32 + offs_kb, mask=offs_kb < K_bytes, other=0)

                x_lo = (x_u32 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                x_hi = ((x_u32 >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                x_lo_3d = tl.reshape(x_lo, (1, G_PER_TILE, HALF_GROUP))
                x_hi_3d = tl.reshape(x_hi, (1, G_PER_TILE, HALF_GROUP))

                if EVEN_G and EVEN_N:
                    qw = tl.load(dn_qw_base + row_n * K_bytes + offs_kb[None, :]).to(tl.int32)
                    sc = tl.load(dn_sc_base + row_n * num_grps + offs_g[None, :]).to(tl.float32)
                else:
                    mask_kb = offs_kb < K_bytes
                    mask_g = offs_g < num_grps
                    qw = tl.load(
                        dn_qw_base + row_n * K_bytes + offs_kb[None, :],
                        mask=mask_n[:, None] & mask_kb[None, :],
                        other=0,
                    ).to(tl.int32)
                    sc = tl.load(
                        dn_sc_base + row_n * num_grps + offs_g[None, :],
                        mask=mask_n[:, None] & mask_g[None, :],
                        other=0.0,
                    ).to(tl.float32)

                if USE_LUT:
                    w_lo = tl.load(lut_ptr + (qw & 0x0F))
                    w_hi = tl.load(lut_ptr + ((qw >> 4) & 0x0F))
                else:
                    w_lo = _nf4_dequant_elem(qw & 0x0F)
                    w_hi = _nf4_dequant_elem((qw >> 4) & 0x0F)

                dot = tl.sum(
                    tl.reshape(w_lo, (BLOCK_N, G_PER_TILE, HALF_GROUP)) * x_lo_3d
                    + tl.reshape(w_hi, (BLOCK_N, G_PER_TILE, HALF_GROUP)) * x_hi_3d,
                    axis=2,
                )
                acc += dot * sc

            out_acc += eff_wt * tl.sum(acc, axis=1)

        if ACCUM:
            if EVEN_N:
                out_acc += tl.load(y_ptr + offs_n).to(tl.float32)
            else:
                out_acc += tl.load(y_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        if EVEN_N:
            tl.store(y_ptr + offs_n, out_acc.to(y_ptr.dtype.element_ty))
        else:
            tl.store(y_ptr + offs_n, out_acc.to(y_ptr.dtype.element_ty), mask=mask_n)


def nf4_dequant_into(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    out_fp16: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    """Dequantize packed NF4 weights into an existing contiguous float16 buffer."""
    out_f, k_bytes = qweight.shape
    if not HAS_TRITON or not qweight.is_cuda or out_fp16.dtype != torch.float16:
        out_fp16.copy_(dequantize_nf4_ref(qweight, scales, group_size, out_fp16.dtype))
        return out_fp16

    total_bytes = out_f * k_bytes
    BLOCK_BYTES = 1024
    grid = (triton.cdiv(total_bytes, BLOCK_BYTES),)
    lut = _get_lut(qweight.device, torch.float32)
    _nf4_dequant_kernel[grid](
        qweight,
        scales,
        lut,
        out_fp16.view(torch.int32),
        total_bytes,
        k_bytes,
        HALF_GROUP=group_size // 2,
        BLOCK_BYTES=BLOCK_BYTES,
        num_warps=4,
    )
    return out_fp16


def nf4_gemv(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 64,
) -> torch.Tensor:
    """Fused W4A16 NF4 matrix-vector multiply for single-token decode (M == 1)."""
    orig_shape = x.shape
    out_f, k_bytes = qweight.shape
    x_1d = x.reshape(-1)
    if not x_1d.is_contiguous():
        x_1d = x_1d.contiguous()

    if not HAS_TRITON or not qweight.is_cuda:
        w = dequantize_nf4_ref(qweight, scales, group_size, x.dtype)
        return F.linear(x, w, bias)

    half_group = group_size // 2
    if (half_group & (half_group - 1)) != 0:
        w = dequantize_nf4_ref(qweight, scales, group_size, x.dtype)
        return F.linear(x, w, bias)

    num_grps = (k_bytes * 2) // group_size
    y = torch.empty((out_f,), dtype=x.dtype, device=x.device)
    lut = _get_lut(qweight.device, torch.float32)
    block_n = 4 if out_f <= 1024 else 8
    g_tile = 8
    while g_tile > 1 and (g_tile > num_grps or num_grps % g_tile != 0):
        g_tile //= 2
    grid = (triton.cdiv(out_f, block_n),)
    has_bias = bias is not None
    bias_arg = bias if has_bias else y  # unused when HAS_BIAS=False
    x_is_fp16 = x_1d.dtype == torch.float16
    x_arg = x_1d.view(torch.int32) if x_is_fp16 else x_1d

    _nf4_gemv_kernel[grid](
        x_arg,
        qweight,
        scales,
        bias_arg,
        lut,
        y,
        out_f,
        k_bytes,
        num_grps,
        qweight.stride(0),
        scales.stride(0),
        HAS_BIAS=has_bias,
        HALF_GROUP=half_group,
        G_PER_TILE=g_tile,
        BLOCK_N=block_n,
        EVEN_N=(out_f % block_n == 0),
        EVEN_G=(num_grps % g_tile == 0),
        X_IS_FP16=x_is_fp16,
        num_warps=4,
        num_stages=2,
    )
    return y.view(*orig_shape[:-1], out_f)


def nf4_linear_dequant(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    group_size: int,
    scratch_holder: List[Optional[torch.Tensor]],
) -> torch.Tensor:
    """Prefill / batch path: dequant into single shared FP16 scratch buffer + cuBLAS."""
    out_f, k_bytes = qweight.shape
    in_f = k_bytes * 2
    needed = out_f * in_f

    buf = scratch_holder[0]
    if buf is None or buf.device != qweight.device or buf.numel() < needed:
        buf = torch.empty((needed,), dtype=torch.float16, device=qweight.device)
        scratch_holder[0] = buf

    w_out = buf[:needed].view(out_f, in_f)
    nf4_dequant_into(qweight, scales, w_out, group_size=group_size)
    if x.dtype != torch.float16:
        return F.linear(x, w_out.to(x.dtype), bias)
    return F.linear(x, w_out, bias)


def nf4_moe_fused_swiglu(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    layer_buf_u8: torch.Tensor,
    layer_buf_f16: torch.Tensor,
    *,
    num_experts: int,
    hidden_dim: int,
    inter_dim: int,
    group_size: int,
    gu_sc_off_f16: int,
    dn_qw_off_b: int,
    dn_sc_off_f16: int,
    mid_holder: Optional[List[Optional[torch.Tensor]]] = None,
    out: Optional[torch.Tensor] = None,
    accum: bool = False,
    num_slots: Optional[int] = None,
    use_lut: bool = True,
    gu_block_n: int = 8,
    gu_g_tile: int = 8,
    gu_warps: int = 4,
    dn_block_n: int = 8,
    dn_g_tile: int = 4,
    dn_warps: int = 4,
) -> torch.Tensor:
    """Zero-D2H-sync 2-kernel fused Top-K NF4 MoE SwiGLU forward for single-token decode (M == 1)."""
    orig_shape = x.shape
    x_1d = x.reshape(-1)
    if x_1d.dtype != torch.float16 or not x_1d.is_contiguous():
        x_1d = x_1d.to(torch.float16).contiguous()
    if not topk_idx.is_contiguous():
        topk_idx = topk_idx.contiguous()
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    top_k = topk_idx.numel()
    half_group = group_size // 2
    kb_gu = hidden_dim // 2
    grps_gu = hidden_dim // group_size
    kb_dn = inter_dim // 2
    grps_dn = inter_dim // group_size

    needed_mid = top_k * inter_dim
    if mid_holder is not None:
        mid_raw = mid_holder[0]
        if mid_raw is None or mid_raw.device != x_1d.device or mid_raw.numel() < needed_mid:
            mid_raw = torch.empty((needed_mid,), dtype=torch.float16, device=x_1d.device)
            mid_holder[0] = mid_raw
        mid = mid_raw[:needed_mid].view(top_k, inter_dim)
    else:
        mid = torch.empty((top_k, inter_dim), dtype=torch.float16, device=x_1d.device)

    if top_k == 0:
        if out is not None:
            return out if accum else out.zero_()
        return torch.zeros((*orig_shape[:-1], hidden_dim), dtype=torch.float16, device=x_1d.device)

    if out is not None:
        if out.dtype != torch.float16 or not out.is_contiguous() or out.numel() != hidden_dim:
            raise ValueError(
                f"out must be contiguous float16 with {hidden_dim} elements, "
                f"got dtype={out.dtype}, shape={tuple(out.shape)}"
            )
        y = out.view(-1)
    else:
        y = torch.empty((hidden_dim,), dtype=torch.float16, device=x_1d.device)
    slot_limit = num_experts if num_slots is None else num_slots
    lut = _get_lut(x_1d.device, torch.float32)

    g_tile_gu = gu_g_tile
    while g_tile_gu > 1 and (g_tile_gu > grps_gu or (grps_gu % g_tile_gu != 0 and g_tile_gu > 1)):
        g_tile_gu //= 2
    g_tile_dn = dn_g_tile
    while g_tile_dn > 1 and (g_tile_dn > grps_dn or (grps_dn % g_tile_dn != 0 and g_tile_dn > 1)):
        g_tile_dn //= 2

    stride_exp_b = layer_buf_u8.stride(0)
    stride_exp_f16 = layer_buf_f16.stride(0)

    _nf4_moe_gate_up_silu_kernel[(triton.cdiv(inter_dim, gu_block_n), top_k)](
        x_1d.view(torch.int32),
        topk_idx,
        layer_buf_u8,
        layer_buf_f16,
        lut,
        mid,
        slot_limit,
        inter_dim,
        kb_gu,
        grps_gu,
        stride_exp_b,
        stride_exp_f16,
        gu_sc_off_f16,
        HALF_GROUP=half_group,
        G_PER_TILE=g_tile_gu,
        BLOCK_N=gu_block_n,
        EVEN_N=(inter_dim % gu_block_n == 0),
        EVEN_G=(grps_gu % g_tile_gu == 0),
        USE_LUT=use_lut,
        num_warps=gu_warps,
        num_stages=2,
    )

    _nf4_moe_down_reduce_kernel[(triton.cdiv(hidden_dim, dn_block_n),)](
        mid.view(torch.int32),
        topk_idx,
        topk_weights,
        layer_buf_u8,
        layer_buf_f16,
        lut,
        y,
        slot_limit,
        hidden_dim,
        kb_dn,
        grps_dn,
        stride_exp_b,
        stride_exp_f16,
        dn_qw_off_b,
        dn_sc_off_f16,
        top_k,
        HALF_GROUP=half_group,
        G_PER_TILE=g_tile_dn,
        BLOCK_N=dn_block_n,
        EVEN_N=(hidden_dim % dn_block_n == 0),
        EVEN_G=(grps_dn % g_tile_dn == 0),
        USE_LUT=use_lut,
        ACCUM=accum,
        num_warps=dn_warps,
        num_stages=2,
    )
    return out if out is not None else y.view(*orig_shape[:-1], hidden_dim)


class ElasticNF4Linear(nn.Module):
    """Lightweight Linear replacement whose qweight/scales views swap in O(1) per layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = False,
        group_size: int = 64,
        scratch_holder: Optional[List[Optional[torch.Tensor]]] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = has_bias
        self.group_size = group_size
        self.qweight: Optional[torch.Tensor] = None
        self.scales: Optional[torch.Tensor] = None
        self.bias: Optional[torch.Tensor] = None
        self._scratch_holder: List[Optional[torch.Tensor]] = (
            scratch_holder if scratch_holder is not None else [None]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == self.in_features:
            return nf4_gemv(x, self.qweight, self.scales, self.bias, self.group_size)
        return nf4_linear_dequant(
            x, self.qweight, self.scales, self.bias, self.group_size, self._scratch_holder
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.has_bias}, quant=nf4(g{self.group_size})"
        )
