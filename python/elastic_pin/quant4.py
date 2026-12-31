"""Group-wise NF4 (4-bit NormalFloat) quantization & Triton kernels for SM 7.5+.

Zero external dependencies beyond PyTorch and Triton. Designed to sit directly
on top of libelasticpin's 2 MiB-aligned FILE_BACKED_READONLY slab pool:
  - Decode (M == 1): fused W4A16 GEMV reads packed 4-bit weights once (no FP16 layer buffer)
  - Prefill (M > 1): coalesced fp16x2 dequant into a single shared matrix scratch + cuBLAS
"""

import hashlib
import json
import os
import time
from typing import Dict, List, Optional, Tuple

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
    def _nf4_dequant_fp32_kernel(
        qw_ptr,
        sc_ptr,
        lut_ptr,
        out_i64_ptr,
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

        w_lo = tl.load(lut_ptr + (qw & 0x0F)) * sc
        w_hi = tl.load(lut_ptr + ((qw >> 4) & 0x0F)) * sc

        # Pack two adjacent fp32 values into a single little-endian int64 for coalesced 8B stores
        lo_bits = w_lo.to(tl.uint32, bitcast=True).to(tl.uint64)
        hi_bits = w_hi.to(tl.uint32, bitcast=True).to(tl.uint64)
        packed = (lo_bits | (hi_bits << 32)).to(tl.int64, bitcast=True)
        tl.store(out_i64_ptr + offs_p, packed, mask=mask)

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
    """Dequantize packed NF4 weights into an existing contiguous float16 or float32 buffer."""
    out_f, k_bytes = qweight.shape
    if not HAS_TRITON or not qweight.is_cuda or out_fp16.dtype not in (torch.float16, torch.float32):
        out_fp16.copy_(dequantize_nf4_ref(qweight, scales, group_size, out_fp16.dtype))
        return out_fp16

    total_bytes = out_f * k_bytes
    BLOCK_BYTES = 1024
    grid = (triton.cdiv(total_bytes, BLOCK_BYTES),)
    lut = _get_lut(qweight.device, torch.float32)
    if out_fp16.dtype == torch.float32:
        _nf4_dequant_fp32_kernel[grid](
            qweight,
            scales,
            lut,
            out_fp16.view(torch.int64),
            total_bytes,
            k_bytes,
            HALF_GROUP=group_size // 2,
            BLOCK_BYTES=BLOCK_BYTES,
            num_warps=4,
        )
    else:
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



import ctypes
from pathlib import Path

_NF4_CUDA_CHECKED = False
_EP_NF4_GEMV_F16 = None
_EP_NF4_GATE_UP_SILU_F16 = None
_EP_NF4_MOE_FUSED_HOST_F16 = None
_HOST_IDS_ARR = (ctypes.c_int32 * 16)()
_HOST_WTS_ARR = (ctypes.c_float * 16)()
_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _current_cuda_stream_ptr(device: torch.device) -> int:
    if _GET_RAW_STREAM is not None:
        return int(_GET_RAW_STREAM(device.index if device.index is not None else 0))
    return int(torch.cuda.current_stream(device).cuda_stream)


def _load_nf4_cuda_kernels() -> bool:
    global _NF4_CUDA_CHECKED, _EP_NF4_GEMV_F16, _EP_NF4_GATE_UP_SILU_F16, _EP_NF4_MOE_FUSED_HOST_F16
    if _NF4_CUDA_CHECKED:
        return _EP_NF4_GEMV_F16 is not None
    _NF4_CUDA_CHECKED = True
    if os.environ.get("ELASTIC_PIN_DISABLE_CUDA_KERNELS", "0") == "1":
        return False

    here = Path(__file__).resolve().parent
    candidates = [
        here / "_lib" / "libelasticpin_kernels.so",
        here.parent.parent / "build" / "libelasticpin_kernels.so",
    ]
    lib_path = None
    for c in candidates:
        if c.exists():
            lib_path = str(c)
            break
    if lib_path is None:
        return False
    try:
        lib = ctypes.CDLL(lib_path)
        fn_gemv = lib.ep_nf4_gemv_f16
        fn_gemv.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        fn_gemv.restype = ctypes.c_int

        fn_gu = lib.ep_nf4_gate_up_silu_f16
        fn_gu.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        fn_gu.restype = ctypes.c_int

        fn_moe = lib.ep_nf4_moe_fused_swiglu_host_f16
        fn_moe.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_void_p,
        ]
        fn_moe.restype = ctypes.c_int

        _EP_NF4_GEMV_F16 = fn_gemv
        _EP_NF4_GATE_UP_SILU_F16 = fn_gu
        _EP_NF4_MOE_FUSED_HOST_F16 = fn_moe
        return True
    except Exception:
        _EP_NF4_GEMV_F16 = None
        _EP_NF4_GATE_UP_SILU_F16 = None
        return False


def has_native_nf4_cuda_kernels() -> bool:
    return _load_nf4_cuda_kernels()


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

    if (
        qweight.is_cuda
        and x_1d.dtype == torch.float16
        and group_size in (64, 128)
        and (k_bytes & 3) == 0
        and (_EP_NF4_GEMV_F16 is not None or _load_nf4_cuda_kernels())
    ):
        y = torch.empty((out_f,), dtype=torch.float16, device=x_1d.device)
        rc = _EP_NF4_GEMV_F16(
            x_1d.data_ptr(),
            qweight.data_ptr(),
            scales.data_ptr(),
            bias.data_ptr() if bias is not None else 0,
            y.data_ptr(),
            out_f,
            k_bytes,
            group_size,
            _current_cuda_stream_ptr(x_1d.device),
        )
        if rc == 0:
            return y.view(*orig_shape[:-1], out_f)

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


_GEMM_PROBE_SCHEMA = "gemm_probe_v1"
_GEMM_DTYPE_CACHE: Dict[int, torch.dtype] = {}
_GEMM_PROBE_STATS: Dict[int, Tuple[torch.dtype, float, float]] = {}


def _parse_gemm_dtype_env() -> Optional[torch.dtype]:
    raw = os.environ.get("ELASTIC_PIN_GEMM_DTYPE", "").strip().lower()
    if raw in ("fp16", "float16", "half"):
        return torch.float16
    if raw in ("fp32", "float32", "float"):
        return torch.float32
    return None


def _gemm_probe_fingerprint(dev_idx: int) -> str:
    name = torch.cuda.get_device_name(dev_idx)
    cc = torch.cuda.get_device_capability(dev_idx)
    get_drv = getattr(torch._C, "_cuda_getDriverVersion", None)
    drv = int(get_drv()) if callable(get_drv) else 0
    payload = {
        "schema": _GEMM_PROBE_SCHEMA,
        "gpu": name,
        "cc": f"{cc[0]}.{cc[1]}",
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "driver": drv,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def select_gemm_dtype_from_timings(
    t_fp16_ms: float, t_fp32_ms: float, *, fp32_speedup_threshold: float = 1.25
) -> torch.dtype:
    """Choose FP32 only when end-to-end FP32 is decisively faster (hysteresis >= 1.25x)."""
    if t_fp32_ms > 0.0 and t_fp16_ms > t_fp32_ms * fp32_speedup_threshold:
        return torch.float32
    return torch.float16


def set_gemm_compute_dtype(
    dtype: Optional[torch.dtype], device: Optional[torch.device | int] = None
) -> None:
    """Explicitly pin (or clear with None) the cached GEMM compute dtype for a CUDA device."""
    if device is None:
        dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    elif isinstance(device, int):
        dev_idx = device
    else:
        dev_idx = device.index if device.index is not None else 0
    if dtype is None:
        _GEMM_DTYPE_CACHE.pop(dev_idx, None)
        _GEMM_PROBE_STATS.pop(dev_idx, None)
    else:
        _GEMM_DTYPE_CACHE[dev_idx] = dtype


def clear_gemm_compute_dtype_cache() -> None:
    _GEMM_DTYPE_CACHE.clear()
    _GEMM_PROBE_STATS.clear()


def probe_gemm_compute_dtype(
    device: Optional[torch.device | int] = None,
    *,
    force: bool = False,
    cache_dir: Optional[str | Path] = None,
) -> Tuple[torch.dtype, float, float]:
    """Empirically probe FP16 vs FP32 end-to-end GEMM throughput on this GPU+CUDA stack.

    Returns (preferred_dtype, fp16_tflops, fp32_tflops). Results are cached on disk keyed
    by (gpu_name, compute_cap, torch_version, cuda_version, driver_version).
    """
    if not torch.cuda.is_available():
        return torch.float16, 0.0, 0.0

    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, int):
        dev_idx = device
    else:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()

    if not force and dev_idx in _GEMM_PROBE_STATS:
        return _GEMM_PROBE_STATS[dev_idx]

    cdir = Path(cache_dir) if cache_dir is not None else (Path.home() / ".cache" / "elastic_pin")
    fp = _gemm_probe_fingerprint(dev_idx)
    cpath = cdir / f"gemm_probe_{fp}.json"

    if not force and cpath.exists():
        try:
            d = json.loads(cpath.read_text(encoding="utf-8"))
            if d.get("schema") == _GEMM_PROBE_SCHEMA and d.get("fingerprint") == fp:
                dt = torch.float32 if d.get("preferred_dtype") == "float32" else torch.float16
                res = (dt, float(d.get("fp16_tflops", 0.0)), float(d.get("fp32_tflops", 0.0)))
                _GEMM_DTYPE_CACHE[dev_idx] = dt
                _GEMM_PROBE_STATS[dev_idx] = res
                return res
        except Exception:
            pass

    dev = torch.device(f"cuda:{dev_idx}")
    if torch.cuda.is_current_stream_capturing():
        return torch.float16, 0.0, 0.0

    # Pick probe shape that fits safely within available VRAM
    try:
        free_b, _ = torch.cuda.mem_get_info(dev_idx)
    except Exception:
        free_b = 512 * 1024 * 1024
    if free_b >= 96 * 1024 * 1024:
        M, N, K = 256, 2048, 2048
    elif free_b >= 32 * 1024 * 1024:
        M, N, K = 128, 1024, 1024
    else:
        _GEMM_DTYPE_CACHE[dev_idx] = torch.float16
        return torch.float16, 0.0, 0.0

    flops = 2.0 * M * N * K
    try:
        with torch.no_grad():
            x16 = torch.randn((M, K), dtype=torch.float16, device=dev)
            w16 = torch.randn((N, K), dtype=torch.float16, device=dev)
            w32 = w16.float()

            for _ in range(2):
                _ = F.linear(x16, w16)
                _ = F.linear(x16.float(), w32).half()
            torch.cuda.synchronize(dev)

            iters = 6
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = F.linear(x16, w16)
            torch.cuda.synchronize(dev)
            t16_ms = (time.perf_counter() - t0) * 1000.0 / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                _ = F.linear(x16.float(), w32).half()
            torch.cuda.synchronize(dev)
            t32_ms = (time.perf_counter() - t0) * 1000.0 / iters

            del x16, w16, w32
    except torch.cuda.OutOfMemoryError:
        _GEMM_DTYPE_CACHE[dev_idx] = torch.float16
        return torch.float16, 0.0, 0.0

    fp16_tflops = flops / max(t16_ms * 1e-3, 1e-9) / 1e12
    fp32_tflops = flops / max(t32_ms * 1e-3, 1e-9) / 1e12
    dt = select_gemm_dtype_from_timings(t16_ms, t32_ms)
    res = (dt, fp16_tflops, fp32_tflops)
    _GEMM_DTYPE_CACHE[dev_idx] = dt
    _GEMM_PROBE_STATS[dev_idx] = res

    try:
        cdir.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "schema": _GEMM_PROBE_SCHEMA,
                    "fingerprint": fp,
                    "preferred_dtype": "float32" if dt == torch.float32 else "float16",
                    "fp16_tflops": round(fp16_tflops, 4),
                    "fp32_tflops": round(fp32_tflops, 4),
                    "t_fp16_ms": round(t16_ms, 4),
                    "t_fp32_ms": round(t32_ms, 4),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(tmp, cpath)
    except OSError:
        pass
    return res


def resolve_gemm_compute_dtype(device: torch.device) -> torch.dtype:
    """Fast O(1) lookup for preferred prefill GEMM dtype on this CUDA device."""
    env_dt = _parse_gemm_dtype_env()
    if env_dt is not None:
        return env_dt
    if device.type != "cuda":
        return torch.float16
    dev_idx = device.index if device.index is not None else 0
    cached = _GEMM_DTYPE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    dt, _, _ = probe_gemm_compute_dtype(dev_idx)
    return dt


def nf4_linear_dequant(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    group_size: int,
    scratch_holder: List[Optional[torch.Tensor]],
) -> torch.Tensor:
    """Prefill / batch path: dequant into single shared scratch buffer + cuBLAS.

    Automatically uses direct NF4->FP32 dequant + FP32 GEMM on GPUs/stacks where
    empirical probing shows FP32 decisively outperforms FP16 (e.g. non-Tensor-Core
    Turing/Pascal or cuBLAS FP16 fallback), while staying zero-overhead FP16 on
    Tensor Core GPUs. Gracefully falls back to FP16 if FP32 scratch allocation OOMs.
    """
    out_f, k_bytes = qweight.shape
    in_f = k_bytes * 2
    needed = out_f * in_f

    compute_dtype = torch.float16
    if x.dtype == torch.float16 and qweight.is_cuda:
        compute_dtype = resolve_gemm_compute_dtype(qweight.device)

    buf = scratch_holder[0]
    if buf is None or buf.device != qweight.device or buf.dtype != compute_dtype or buf.numel() < needed:
        try:
            scratch_holder[0] = None  # free previous buffer before allocating
            buf = torch.empty((needed,), dtype=compute_dtype, device=qweight.device)
            scratch_holder[0] = buf
        except torch.cuda.OutOfMemoryError:
            if compute_dtype == torch.float32:
                compute_dtype = torch.float16
                buf = torch.empty((needed,), dtype=torch.float16, device=qweight.device)
                scratch_holder[0] = buf
            else:
                raise

    w_out = buf[:needed].view(out_f, in_f)
    nf4_dequant_into(qweight, scales, w_out, group_size=group_size)
    if compute_dtype == torch.float32:
        bias_f32 = bias.float() if (bias is not None and bias.dtype != torch.float32) else bias
        return F.linear(x.float(), w_out, bias_f32).to(x.dtype)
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


def nf4_gate_up_silu(
    x: torch.Tensor,
    gate_proj: "ElasticNF4Linear",
    up_proj: "ElasticNF4Linear",
    out_buf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused single-token SwiGLU gate+up projection: silu(gate_proj(x)) * up_proj(x)."""
    orig_shape = x.shape
    inter_f, k_bytes = gate_proj.qweight.shape
    x_1d = x.reshape(-1)
    if not x_1d.is_contiguous():
        x_1d = x_1d.contiguous()

    gs = gate_proj.group_size
    if (
        gate_proj.qweight.is_cuda
        and x_1d.dtype == torch.float16
        and gs == up_proj.group_size
        and gs in (64, 128)
        and (k_bytes & 3) == 0
        and (_EP_NF4_GATE_UP_SILU_F16 is not None or _load_nf4_cuda_kernels())
    ):
        y = out_buf if (out_buf is not None and out_buf.numel() == inter_f) else torch.empty(
            (inter_f,), dtype=torch.float16, device=x_1d.device
        )
        rc = _EP_NF4_GATE_UP_SILU_F16(
            x_1d.data_ptr(),
            gate_proj.qweight.data_ptr(),
            gate_proj.scales.data_ptr(),
            gate_proj.bias.data_ptr() if gate_proj.bias is not None else 0,
            up_proj.qweight.data_ptr(),
            up_proj.scales.data_ptr(),
            up_proj.bias.data_ptr() if up_proj.bias is not None else 0,
            y.data_ptr(),
            inter_f,
            k_bytes,
            gs,
            _current_cuda_stream_ptr(x_1d.device),
        )
        if rc == 0:
            return y.view(*orig_shape[:-1], inter_f)

    return F.silu(gate_proj(x)) * up_proj(x)


class ElasticNF4SwiGLUMLP(nn.Module):
    """Drop-in wrapper around a SiLU MLP whose gate/up/down are ElasticNF4Linear.

    Preserves .gate_proj/.up_proj/.down_proj/.act_fn attributes and fuses M==1 decode
    into 2 native CUDA launches (ep_nf4_gate_up_silu_f16 + ep_nf4_gemv_f16).
    """

    def __init__(self, orig_mlp: nn.Module, mid_holder: List[Optional[torch.Tensor]]):
        super().__init__()
        self.gate_proj: ElasticNF4Linear = orig_mlp.gate_proj
        self.up_proj: ElasticNF4Linear = orig_mlp.up_proj
        self.down_proj: ElasticNF4Linear = orig_mlp.down_proj
        self.act_fn = orig_mlp.act_fn
        self._in_features = int(self.gate_proj.in_features)
        self._inter_features = int(self.gate_proj.out_features)
        self._mid_holder = mid_holder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == self._in_features:
            mid = self._mid_holder[0]
            if mid is None or mid.device != x.device or mid.numel() != self._inter_features:
                mid = torch.empty((self._inter_features,), dtype=x.dtype, device=x.device)
                self._mid_holder[0] = mid
            act = nf4_gate_up_silu(x, self.gate_proj, self.up_proj, out_buf=mid)
            return self.down_proj(act)
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def nf4_moe_fused_swiglu_host(
    x: torch.Tensor,
    slot_ids: List[int],
    slot_wts: List[float],
    buf_u8: torch.Tensor,
    num_slots: int,
    hidden_dim: int,
    inter_dim: int,
    group_size: int,
    gu_sc_off_b: int,
    dn_qw_off_b: int,
    dn_sc_off_b: int,
    mid_holder: List[Optional[torch.Tensor]],
    out: torch.Tensor,
    accum: bool = False,
) -> bool:
    """Native CUDA 2-kernel Routed NF4 MoE SwiGLU using host-side slot IDs (zero H2D staging)."""
    count = len(slot_ids)
    if count <= 0 or count > 16:
        return False
    if (
        not buf_u8.is_cuda
        or x.dtype != torch.float16
        or out.dtype != torch.float16
        or group_size not in (64, 128)
        or not (_EP_NF4_MOE_FUSED_HOST_F16 is not None or _load_nf4_cuda_kernels())
    ):
        return False

    x_1d = x.reshape(-1)
    if not x_1d.is_contiguous():
        x_1d = x_1d.contiguous()

    needed_mid = count * inter_dim
    mid = mid_holder[0]
    if mid is None or mid.device != buf_u8.device or mid.dtype != torch.float16 or mid.numel() < needed_mid:
        mid = torch.empty((max(needed_mid, 8 * inter_dim),), dtype=torch.float16, device=buf_u8.device)
        mid_holder[0] = mid

    for i in range(count):
        _HOST_IDS_ARR[i] = int(slot_ids[i])
        _HOST_WTS_ARR[i] = float(slot_wts[i])

    rc = _EP_NF4_MOE_FUSED_HOST_F16(
        x_1d.data_ptr(),
        ctypes.addressof(_HOST_IDS_ARR),
        ctypes.addressof(_HOST_WTS_ARR),
        count,
        buf_u8.data_ptr(),
        mid.data_ptr(),
        out.data_ptr(),
        int(num_slots),
        int(hidden_dim),
        int(inter_dim),
        int(group_size),
        int(buf_u8.stride(0)),
        int(gu_sc_off_b),
        int(dn_qw_off_b),
        int(dn_sc_off_b),
        1 if accum else 0,
        _current_cuda_stream_ptr(buf_u8.device),
    )
    return rc == 0
