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

        q_lo = qw & 0x0F
        q_hi = (qw >> 4) & 0x0F
        w_lo = (_nf4_dequant_elem(q_lo) * sc).to(tl.float16)
        w_hi = (_nf4_dequant_elem(q_hi) * sc).to(tl.float16)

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
        y_ptr,
        N,
        K_bytes,
        stride_qwn,
        stride_scn,
        HAS_BIAS: tl.constexpr,
        HALF_GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KB: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_N, BLOCK_KB), dtype=tl.float32)

        for k0 in range(0, K_bytes, BLOCK_KB):
            offs_kb = k0 + tl.arange(0, BLOCK_KB)
            mask_kb = offs_kb < K_bytes

            x_lo = tl.load(x_ptr + offs_kb * 2, mask=mask_kb, other=0.0).to(tl.float32)
            x_hi = tl.load(x_ptr + offs_kb * 2 + 1, mask=mask_kb, other=0.0).to(tl.float32)

            qw_ptrs = qw_ptr + offs_n[:, None] * stride_qwn + offs_kb[None, :]
            qw = tl.load(qw_ptrs, mask=mask_n[:, None] & mask_kb[None, :], other=0).to(tl.int32)

            grp_idx = offs_kb // HALF_GROUP
            sc_ptrs = sc_ptr + offs_n[:, None] * stride_scn + grp_idx[None, :]
            sc = tl.load(sc_ptrs, mask=mask_n[:, None] & mask_kb[None, :], other=0.0).to(tl.float32)

            q_lo = qw & 0x0F
            q_hi = (qw >> 4) & 0x0F
            w_lo = _nf4_dequant_elem(q_lo)
            w_hi = _nf4_dequant_elem(q_hi)

            acc += sc * (w_lo * x_lo[None, :] + w_hi * x_hi[None, :])

        out = tl.sum(acc, axis=1)
        if HAS_BIAS:
            out += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(y_ptr + offs_n, out.to(y_ptr.dtype.element_ty), mask=mask_n)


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
    _nf4_dequant_kernel[grid](
        qweight,
        scales,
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

    y = torch.empty((out_f,), dtype=x.dtype, device=x.device)
    block_n = 1 if out_f <= 1024 else 4
    block_kb = 256 if block_n == 1 else 128
    grid = (triton.cdiv(out_f, block_n),)
    has_bias = bias is not None
    bias_arg = bias if has_bias else y  # unused when HAS_BIAS=False

    _nf4_gemv_kernel[grid](
        x_1d,
        qweight,
        scales,
        bias_arg,
        y,
        out_f,
        k_bytes,
        qweight.stride(0),
        scales.stride(0),
        HAS_BIAS=has_bias,
        HALF_GROUP=group_size // 2,
        BLOCK_N=block_n,
        BLOCK_KB=block_kb,
        num_warps=4,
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
