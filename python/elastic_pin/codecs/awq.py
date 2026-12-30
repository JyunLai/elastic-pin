"""Zero-dependency AutoAWQ (version='gemm', 4-bit, zero_point=True) WeightCodec & Triton kernels."""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..dispatch import detect_arch_profile
from .base import DenseLayerBinding, LayerBinding, TensorWriter, WeightCodec, resolve_submodule

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

# AutoAWQ GEMM packs 8 logical output columns [0..7] into one int32 word in interleaved order:
#   nibble bit-positions 0..7 store logical columns [0, 2, 4, 6, 1, 3, 5, 7].
# Equivalently, logical column j in [0..7] lives at bit shift AWQ_REVERSE_SHIFTS[j]:
#   j -> ((j & 1) * 16) + ((j >> 1) * 4) = [0, 16, 4, 20, 8, 24, 12, 28].
AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
AWQ_REVERSE_SHIFTS = (0, 16, 4, 20, 8, 24, 12, 28)


def pack_awq_gemm_ref(
    weight_kn: torch.Tensor,
    group_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Reference asymmetric 4-bit group-wise quantizer producing AutoAWQ GEMM tensors.
    Input:
      weight_kn: [K, N] floating-point matrix (K % group_size == 0, N % 8 == 0)
    Returns:
      qweight: [K, N // 8] int32
      qzeros:  [K // group_size, N // 8] int32
      scales:  [K // group_size, N] float16
    """
    assert weight_kn.ndim == 2, f"Expected 2D [K, N] weight, got {weight_kn.shape}"
    K, N = weight_kn.shape
    assert K % group_size == 0, f"K={K} must be divisible by group_size={group_size}"
    assert N % 8 == 0, f"N={N} must be divisible by 8"

    dev = weight_kn.device
    w_f32 = weight_kn.float().view(K // group_size, group_size, N)
    w_min = w_f32.amin(dim=1)  # [G, N]
    w_max = w_f32.amax(dim=1)  # [G, N]

    scales_f32 = (w_max - w_min).clamp(min=1e-8) / 15.0
    scales_fp16 = scales_f32.to(torch.float16)
    scales_eff = scales_fp16.float().clamp(min=1e-8)

    zeros = torch.round(-w_min / scales_eff).clamp(0, 15).to(torch.int32)  # [G, N]
    q = torch.round(w_f32 / scales_eff[:, None, :] + zeros[:, None, :]).clamp(0, 15).to(torch.int32)
    q = q.view(K, N)

    def _pack_cols(t_2d: torch.Tensor) -> torch.Tensor:
        rows, cols = t_2d.shape
        t_8 = t_2d.view(rows, cols // 8, 8)
        packed = torch.zeros((rows, cols // 8), dtype=torch.int32, device=dev)
        for nibble_idx, col_idx in enumerate(AWQ_ORDER):
            packed |= (t_8[:, :, col_idx] & 0xF) << (nibble_idx * 4)
        return packed

    return _pack_cols(q).contiguous(), _pack_cols(zeros).contiguous(), scales_fp16.contiguous()


def dequantize_awq_ref(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Pure-PyTorch reference dequantizer for AutoAWQ GEMM -> [K, N]."""
    K, n_pack = qweight.shape
    N = n_pack * 8
    shifts = torch.tensor(AWQ_REVERSE_SHIFTS, dtype=torch.int32, device=qweight.device)

    q = ((qweight.unsqueeze(-1) >> shifts) & 0xF).view(K, N).float()
    z = ((qzeros.unsqueeze(-1) >> shifts) & 0xF).view(qzeros.shape[0], N).float()
    z_exp = z.repeat_interleave(group_size, dim=0)
    s_exp = scales.float().repeat_interleave(group_size, dim=0)
    return ((q - z_exp) * s_exp).to(out_dtype)


if HAS_TRITON:

    @triton.jit
    def _awq_dequant_kernel(
        qweight_ptr,
        qzeros_ptr,
        scales_ptr,
        out_ptr,
        K,
        N,
        stride_qwk,
        stride_qzk,
        stride_sk,
        stride_ok,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        pid_n = tl.program_id(1)

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        k_mask = k_offs < K
        n_mask = n_offs < N
        mask = k_mask[:, None] & n_mask[None, :]

        n_pack = n_offs >> 3
        j = n_offs & 7
        shifts = ((j & 1) * 16) + ((j >> 1) * 4)

        g_offs = k_offs // GROUP_SIZE

        qw_packed = tl.load(
            qweight_ptr + k_offs[:, None] * stride_qwk + n_pack[None, :],
            mask=mask,
            other=0,
        )
        qz_packed = tl.load(
            qzeros_ptr + g_offs[:, None] * stride_qzk + n_pack[None, :],
            mask=mask,
            other=0,
        )
        sc = tl.load(
            scales_ptr + g_offs[:, None] * stride_sk + n_offs[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        q = ((qw_packed >> shifts[None, :]) & 0xF).to(tl.float32)
        z = ((qz_packed >> shifts[None, :]) & 0xF).to(tl.float32)
        w = ((q - z) * sc).to(tl.float16)

        tl.store(out_ptr + k_offs[:, None] * stride_ok + n_offs[None, :], w, mask=mask)

    @triton.jit
    def _awq_gemv_kernel(
        x_ptr,
        qweight_ptr,
        qzeros_ptr,
        scales_ptr,
        bias_ptr,
        out_ptr,
        K,
        N,
        stride_xm,
        stride_qwk,
        stride_qzk,
        stride_sk,
        stride_om,
        HAS_BIAS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)

        PACK_N: tl.constexpr = BLOCK_N // 8
        n_pack_total = N >> 3
        p_offs = pid_n * PACK_N + tl.arange(0, PACK_N)
        p_mask = p_offs < n_pack_total
        j = tl.arange(0, 8)
        shifts = ((j & 1) * 16) + ((j >> 1) * 4)
        n_offs_2d = p_offs[:, None] * 8 + j[None, :]

        acc = tl.zeros((PACK_N, 8), dtype=tl.float32)
        x_row = x_ptr + pid_m * stride_xm
        num_groups = K // GROUP_SIZE

        for g_idx in range(0, num_groups):
            k_g = g_idx * GROUP_SIZE
            qz_p = tl.load(qzeros_ptr + g_idx * stride_qzk + p_offs, mask=p_mask, other=0)
            z = ((qz_p[:, None] >> shifts[None, :]) & 0xF).to(tl.float32)
            sc = tl.load(scales_ptr + g_idx * stride_sk + n_offs_2d, mask=p_mask[:, None], other=0.0).to(tl.float32)

            grp_dot = tl.zeros((PACK_N, 8), dtype=tl.float32)
            x_sum = 0.0
            for sub in range(0, GROUP_SIZE, BLOCK_K):
                k_offs = k_g + sub + tl.arange(0, BLOCK_K)
                k_mask = k_offs < K
                x_k = tl.load(x_row + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                x_sum += tl.sum(x_k, axis=0)
                qwp = tl.load(
                    qweight_ptr + k_offs[:, None] * stride_qwk + p_offs[None, :],
                    mask=k_mask[:, None] & p_mask[None, :],
                    other=0,
                )
                q = ((qwp[:, :, None] >> shifts[None, None, :]) & 0xF).to(tl.float32)
                grp_dot += tl.sum(q * x_k[:, None, None], axis=0)

            acc += (grp_dot - z * x_sum) * sc

        if HAS_BIAS:
            b = tl.load(bias_ptr + n_offs_2d, mask=p_mask[:, None], other=0.0).to(tl.float32)
            acc += b

        tl.store(out_ptr + pid_m * stride_om + n_offs_2d, acc.to(tl.float16), mask=p_mask[:, None])


def awq_dequant_into(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    out_fp16: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Dequantize AutoAWQ GEMM weights into a pre-allocated [K, N] FP16 buffer."""
    K, n_pack = qweight.shape
    N = n_pack * 8
    if not (HAS_TRITON and qweight.is_cuda):
        out_fp16.copy_(dequantize_awq_ref(qweight, qzeros, scales, group_size=group_size, out_dtype=out_fp16.dtype))
        return out_fp16

    BLOCK_K = 32
    arch = detect_arch_profile(qweight.device.index or 0)
    BLOCK_N = arch.awq_dequant.block_n
    grid = (triton.cdiv(K, BLOCK_K), triton.cdiv(N, BLOCK_N))
    _awq_dequant_kernel[grid](
        qweight,
        qzeros,
        scales,
        out_fp16,
        K,
        N,
        qweight.stride(0),
        qzeros.stride(0),
        scales.stride(0),
        out_fp16.stride(0),
        GROUP_SIZE=group_size,
        BLOCK_K=BLOCK_K,
        BLOCK_N=BLOCK_N,
        num_warps=arch.awq_dequant.num_warps,
        num_stages=arch.awq_dequant.num_stages,
    )
    return out_fp16


def awq_gemv(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 128,
) -> torch.Tensor:
    """Fused W4A16 AutoAWQ GEMV for decode (M <= 4)."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    M, K = x_2d.shape
    N = qweight.shape[1] * 8

    if not (HAS_TRITON and x_2d.is_cuda):
        w = dequantize_awq_ref(qweight, qzeros, scales, group_size=group_size, out_dtype=orig_dtype)
        y = torch.matmul(x_2d, w)
        if bias is not None:
            y = y + bias.to(orig_dtype)
        return y.reshape(*orig_shape[:-1], N)

    arch = detect_arch_profile(x_2d.device.index or 0)
    block_k = _pick_awq_block_k(group_size, arch.awq_gemv.block_k)
    block_n = arch.awq_gemv.block_n

    x_in = x_2d if x_2d.dtype == torch.float16 else x_2d.to(torch.float16)
    out = torch.empty((M, N), dtype=torch.float16, device=x.device)
    has_bias = bias is not None
    bias_arg = bias.contiguous() if has_bias else out

    grid = (triton.cdiv(N, block_n), M)
    _awq_gemv_kernel[grid](
        x_in,
        qweight,
        qzeros,
        scales,
        bias_arg,
        out,
        K,
        N,
        x_in.stride(0),
        qweight.stride(0),
        qzeros.stride(0),
        scales.stride(0),
        out.stride(0),
        HAS_BIAS=has_bias,
        GROUP_SIZE=group_size,
        BLOCK_K=block_k,
        BLOCK_N=block_n,
        num_warps=arch.awq_gemv.num_warps,
        num_stages=arch.awq_gemv.num_stages,
    )
    if orig_dtype != torch.float16:
        out = out.to(orig_dtype)
    return out.reshape(*orig_shape[:-1], N)


def awq_linear_dequant(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 128,
    scratch_holder: Optional[List[Optional[torch.Tensor]]] = None,
) -> torch.Tensor:
    """Dequantize [K, N] into shared scratch buffer + cuBLAS matmul for prefill (M > 1)."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    x_2d = x.reshape(-1, orig_shape[-1])
    K = qweight.shape[0]
    N = qweight.shape[1] * 8
    needed = K * N

    if scratch_holder is not None:
        buf = scratch_holder[0]
        if buf is None or buf.numel() < needed or buf.device != qweight.device:
            buf = torch.empty(needed, dtype=torch.float16, device=qweight.device)
            scratch_holder[0] = buf
        w_fp16 = buf[:needed].view(K, N)
    else:
        w_fp16 = torch.empty((K, N), dtype=torch.float16, device=qweight.device)

    awq_dequant_into(qweight, qzeros, scales, w_fp16, group_size=group_size)
    x_in = x_2d if x_2d.dtype == torch.float16 else x_2d.to(torch.float16)
    y = torch.matmul(x_in, w_fp16)
    if bias is not None:
        y = y + (bias if bias.dtype == torch.float16 else bias.to(torch.float16))
    if orig_dtype != torch.float16:
        y = y.to(orig_dtype)
    return y.reshape(*orig_shape[:-1], N)


class ElasticAWQLinear(nn.Module):
    """Drop-in nn.Linear replacement backed by zero-copy AutoAWQ GEMM GPU slot views."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = False,
        group_size: int = 128,
        scratch_holder: Optional[List[Optional[torch.Tensor]]] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = has_bias
        self.group_size = group_size
        self._scratch_holder = scratch_holder

        self.qweight: Optional[torch.Tensor] = None
        self.qzeros: Optional[torch.Tensor] = None
        self.scales: Optional[torch.Tensor] = None
        self.bias: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x.numel() // x.shape[-1]
        if m <= 4 and x.is_cuda and HAS_TRITON:
            return awq_gemv(
                x,
                self.qweight,
                self.qzeros,
                self.scales,
                self.bias,
                group_size=self.group_size,
            )
        return awq_linear_dequant(
            x,
            self.qweight,
            self.qzeros,
            self.scales,
            self.bias,
            group_size=self.group_size,
            scratch_holder=self._scratch_holder,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.has_bias}, group_size={self.group_size}, format=awq_gemm"
        )


class AWQLayerBinding:
    """Zero-copy binding for AutoAWQ quantized linears plus dense norms/biases."""

    __slots__ = ("_awq_entries", "_dense_binding")

    def __init__(
        self,
        awq_entries: List[
            Tuple[ElasticAWQLinear, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]
        ],
        dense_binding: DenseLayerBinding,
    ):
        self._awq_entries = awq_entries
        self._dense_binding = dense_binding

    def apply(self) -> None:
        for mod, qw_v, qz_v, sc_v, b_v in self._awq_entries:
            mod.qweight = qw_v
            mod.qzeros = qz_v
            mod.scales = sc_v
            mod.bias = b_v
        self._dense_binding.apply()


class AWQCodec(WeightCodec):
    """
    Zero-repack WeightCodec for pre-quantized AutoAWQ GEMM safetensors checkpoints
    (bits=4, version='gemm', zero_point=True). Streams qweight/qzeros/scales straight
    into 2 MiB-aligned slabs without requiring the external autoawq package.
    """

    format_name = "awq"

    def __init__(
        self,
        compute_dtype: torch.dtype = torch.float16,
        group_size: int = 128,
    ):
        super().__init__(compute_dtype=compute_dtype)
        self.group_size = int(group_size)

    @property
    def cache_tag(self) -> str:
        return f"awq_g{self.group_size}"

    @property
    def display_name(self) -> str:
        return f"awq(g{self.group_size})"

    def configure_from_model_config(self, config: Any) -> "AWQCodec":
        qcfg = getattr(config, "quantization_config", None)
        if isinstance(qcfg, dict):
            qmethod = str(qcfg.get("quant_method", "awq")).strip().lower()
            if qmethod != "awq":
                raise ValueError(f"AWQCodec cannot load quant_method={qmethod!r}")
            bits = int(qcfg.get("bits", 4))
            if bits != 4:
                raise NotImplementedError(f"AWQCodec only supports 4-bit weights (got bits={bits})")
            version = str(qcfg.get("version", "gemm")).strip().lower()
            if version != "gemm":
                raise NotImplementedError(f"AWQCodec only supports version='gemm' (got {version!r})")
            if not bool(qcfg.get("zero_point", True)):
                raise NotImplementedError("AWQCodec currently requires zero_point=True")
            if qcfg.get("group_size") is not None:
                self.group_size = int(qcfg["group_size"])
        return self

    def prepare_config_for_skeleton(self, config: Any) -> None:
        # Prevent transformers from checking for external autoawq during meta-skeleton build
        if hasattr(config, "quantization_config"):
            config.quantization_config = None

    def format_pack_banner(self, num_layers: int) -> str:
        return (
            f"[elastic-pin] Packing {num_layers} pre-quantized AWQ layers "
            f"({self.cache_tag}, zero-repack) into 2 MiB-aligned arena..."
        )

    def pack_layer(
        self,
        layer_idx: int,
        layer_prefix: str,
        layer_keys: List[str],
        get_raw_tensor: Callable[[str], torch.Tensor],
        writer: TensorWriter,
        pack_state: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        total_fp16 = pack_state.get("total_fp16_equiv_bytes", 0)
        q_count = pack_state.get("quantized_matrices", 0)

        tensors_meta: List[Dict[str, Any]] = []
        strip_prefix = f"{layer_prefix}.{layer_idx}."

        for full_name in layer_keys:
            t = get_raw_tensor(full_name)
            rel_name = full_name[len(strip_prefix):]

            if rel_name.endswith(".qweight"):
                linear_name = rel_name[:-len(".qweight")]
                in_f, n_pack = int(t.shape[0]), int(t.shape[1])
                out_f = n_pack * 8
                total_fp16 += in_f * out_f * 2
                q_count += 1

                t_off, nbytes = writer.write(t)
                tensors_meta.append({
                    "format": "awq_qweight",
                    "linear_name": linear_name,
                    "name": rel_name,
                    "offset": t_off,
                    "nbytes": nbytes,
                    "dtype": str(t.dtype).replace("torch.", ""),
                    "shape": list(t.shape),
                    "orig_shape": [in_f, out_f],
                    "group_size": self.group_size,
                })
            elif rel_name.endswith(".qzeros"):
                linear_name = rel_name[:-len(".qzeros")]
                t_off, nbytes = writer.write(t)
                tensors_meta.append({
                    "format": "awq_qzeros",
                    "linear_name": linear_name,
                    "name": rel_name,
                    "offset": t_off,
                    "nbytes": nbytes,
                    "dtype": str(t.dtype).replace("torch.", ""),
                    "shape": list(t.shape),
                    "group_size": self.group_size,
                })
            elif rel_name.endswith(".scales"):
                linear_name = rel_name[:-len(".scales")]
                if t.is_floating_point() and t.dtype != self.compute_dtype:
                    t = t.to(dtype=self.compute_dtype)
                t_off, nbytes = writer.write(t)
                tensors_meta.append({
                    "format": "awq_scales",
                    "linear_name": linear_name,
                    "name": rel_name,
                    "offset": t_off,
                    "nbytes": nbytes,
                    "dtype": str(t.dtype).replace("torch.", ""),
                    "shape": list(t.shape),
                    "group_size": self.group_size,
                })
            else:
                total_fp16 += t.numel() * 2
                if t.is_floating_point() and t.dtype != self.compute_dtype:
                    t = t.to(dtype=self.compute_dtype)
                t_off, nbytes = writer.write(t)
                tensors_meta.append({
                    "format": "dense",
                    "name": rel_name,
                    "offset": t_off,
                    "nbytes": nbytes,
                    "dtype": str(t.dtype).replace("torch.", ""),
                    "shape": list(t.shape),
                })
            del t

        pack_state["total_fp16_equiv_bytes"] = total_fp16
        pack_state["quantized_matrices"] = q_count
        return tensors_meta

    def finalize_pack(
        self,
        pack_state: Dict[str, Any],
        total_arena_bytes: int,
    ) -> Dict[str, Any]:
        total_fp16 = int(pack_state.get("total_fp16_equiv_bytes", 0))
        q_count = int(pack_state.get("quantized_matrices", 0))
        ratio = total_fp16 / max(total_arena_bytes, 1)
        return {
            "group_size": self.group_size,
            "compute_dtype": self.compute_name,
            "quantized_matrices": q_count,
            "fp16_equiv_bytes": total_fp16,
            "compression_ratio": round(ratio, 3),
        }

    def format_pack_summary(
        self,
        arena_path: Path,
        total_arena_bytes: int,
        manifest: Dict[str, Any],
    ) -> str:
        ratio = manifest.get("compression_ratio", 1.0)
        q_count = manifest.get("quantized_matrices", 0)
        return (
            f"[elastic-pin] AWQ arena ready: {arena_path} ({total_arena_bytes / (1024**3):.2f} GiB, "
            f"{ratio:.2f}x smaller than FP16, {q_count} pre-quantized matrices)"
        )

    def build_layer_bindings(
        self,
        layer_mod: nn.Module,
        layer_meta: Dict[str, Any],
        backing_buf: torch.Tensor,
        scratch_holder: List[Optional[torch.Tensor]],
    ) -> LayerBinding:
        by_linear: Dict[str, Dict[str, Dict[str, Any]]] = {}
        dense_by_name: Dict[str, Dict[str, Any]] = {}

        for tm in layer_meta["tensors"]:
            fmt = tm.get("format", "dense")
            if fmt == "awq_qweight":
                by_linear.setdefault(tm["linear_name"], {})["qweight"] = tm
            elif fmt == "awq_qzeros":
                by_linear.setdefault(tm["linear_name"], {})["qzeros"] = tm
            elif fmt == "awq_scales":
                by_linear.setdefault(tm["linear_name"], {})["scales"] = tm
            else:
                dense_by_name[tm["name"]] = tm

        awq_entries = []
        dense_entries = []
        consumed_biases = set()

        for lin_name, entry in by_linear.items():
            qw_tm = entry["qweight"]
            qz_tm = entry["qzeros"]
            sc_tm = entry["scales"]
            in_f, out_f = qw_tm["orig_shape"]
            gsize = int(qw_tm.get("group_size", self.group_size))

            bias_name = f"{lin_name}.bias"
            has_bias = bias_name in dense_by_name
            if has_bias:
                consumed_biases.add(bias_name)

            parent, attr = resolve_submodule(layer_mod, lin_name)
            mod = getattr(parent, attr)
            if not isinstance(mod, ElasticAWQLinear):
                mod = ElasticAWQLinear(
                    in_features=in_f,
                    out_features=out_f,
                    has_bias=has_bias,
                    group_size=gsize,
                    scratch_holder=scratch_holder,
                )
                setattr(parent, attr, mod)

            qw_v = (
                backing_buf[int(qw_tm["offset"]) : int(qw_tm["offset"]) + int(qw_tm["nbytes"])]
                .view(getattr(torch, qw_tm["dtype"]))
                .view(tuple(qw_tm["shape"]))
            )
            qz_v = (
                backing_buf[int(qz_tm["offset"]) : int(qz_tm["offset"]) + int(qz_tm["nbytes"])]
                .view(getattr(torch, qz_tm["dtype"]))
                .view(tuple(qz_tm["shape"]))
            )
            sc_v = (
                backing_buf[int(sc_tm["offset"]) : int(sc_tm["offset"]) + int(sc_tm["nbytes"])]
                .view(getattr(torch, sc_tm["dtype"]))
                .view(tuple(sc_tm["shape"]))
            )
            b_v = None
            if has_bias:
                btm = dense_by_name[bias_name]
                bdtype = getattr(torch, btm["dtype"])
                b_v = (
                    backing_buf[int(btm["offset"]) : int(btm["offset"]) + int(btm["nbytes"])]
                    .view(bdtype)
                    .view(tuple(btm["shape"]))
                )
            awq_entries.append((mod, qw_v, qz_v, sc_v, b_v))

        for dname, tm in dense_by_name.items():
            if dname in consumed_biases:
                continue
            parent, attr = resolve_submodule(layer_mod, dname)
            is_buf = attr in parent._buffers
            tdtype = getattr(torch, tm["dtype"])
            tshape = tuple(tm["shape"])
            v = (
                backing_buf[int(tm["offset"]) : int(tm["offset"]) + int(tm["nbytes"])]
                .view(tdtype)
                .view(tshape)
            )
            obj = v if is_buf else nn.Parameter(v, requires_grad=False)
            dense_entries.append((parent, attr, is_buf, obj))

        return AWQLayerBinding(awq_entries, DenseLayerBinding(dense_entries))


# ---------------------------------------------------------------------------
# Fused Top-K AutoAWQ MoE SwiGLU Triton Kernels (Coalesced PACK_N, Full & 3-Tier)
# ---------------------------------------------------------------------------
if HAS_TRITON:
    @triton.jit
    def _awq_moe_gate_up_silu_kernel(
        x_ptr,
        topk_idx_ptr,
        layer_i32_ptr,
        layer_f16_ptr,
        mid_ptr,
        K,
        I,
        num_slots,
        stride_exp_i32,
        stride_exp_f16,
        gu_qz_off_i32,
        gu_sc_off_f16,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)

        eidx = tl.load(topk_idx_ptr + pid_k).to(tl.int64)
        if eidx < 0 or eidx >= num_slots:
            return

        PACK_N: tl.constexpr = BLOCK_N // 8
        i_pack = I >> 3
        p_offs = pid_n * PACK_N + tl.arange(0, PACK_N)
        p_mask = p_offs < i_pack
        j = tl.arange(0, 8)
        shifts = ((j & 1) * 16) + ((j >> 1) * 4)
        n_offs_2d = p_offs[:, None] * 8 + j[None, :]

        stride_qwk_gu = i_pack * 2
        stride_qzk_gu = i_pack * 2
        stride_sk_gu = I * 2

        base_i32 = layer_i32_ptr + eidx * stride_exp_i32
        base_f16 = layer_f16_ptr + eidx * stride_exp_f16
        gu_qw_base = base_i32
        gu_qz_base = base_i32 + gu_qz_off_i32
        gu_sc_base = base_f16 + gu_sc_off_f16

        g_acc = tl.zeros((PACK_N, 8), dtype=tl.float32)
        u_acc = tl.zeros((PACK_N, 8), dtype=tl.float32)

        num_groups = K // GROUP_SIZE
        for g_idx in range(0, num_groups):
            k_g = g_idx * GROUP_SIZE

            g_qz_p = tl.load(gu_qz_base + g_idx * stride_qzk_gu + p_offs, mask=p_mask, other=0)
            u_qz_p = tl.load(gu_qz_base + g_idx * stride_qzk_gu + (p_offs + i_pack), mask=p_mask, other=0)
            g_z = ((g_qz_p[:, None] >> shifts[None, :]) & 0xF).to(tl.float32)
            u_z = ((u_qz_p[:, None] >> shifts[None, :]) & 0xF).to(tl.float32)
            g_sc = tl.load(gu_sc_base + g_idx * stride_sk_gu + n_offs_2d, mask=p_mask[:, None], other=0.0).to(tl.float32)
            u_sc = tl.load(gu_sc_base + g_idx * stride_sk_gu + (n_offs_2d + I), mask=p_mask[:, None], other=0.0).to(tl.float32)

            g_grp_dot = tl.zeros((PACK_N, 8), dtype=tl.float32)
            u_grp_dot = tl.zeros((PACK_N, 8), dtype=tl.float32)
            x_grp_sum = 0.0

            for sub in range(0, GROUP_SIZE, BLOCK_K):
                k_offs = k_g + sub + tl.arange(0, BLOCK_K)
                k_mask = k_offs < K
                x_k = tl.load(x_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                x_grp_sum += tl.sum(x_k, axis=0)

                g_qwp = tl.load(
                    gu_qw_base + k_offs[:, None] * stride_qwk_gu + p_offs[None, :],
                    mask=k_mask[:, None] & p_mask[None, :],
                    other=0,
                )
                g_q = ((g_qwp[:, :, None] >> shifts[None, None, :]) & 0xF).to(tl.float32)
                g_grp_dot += tl.sum(g_q * x_k[:, None, None], axis=0)

                u_qwp = tl.load(
                    gu_qw_base + k_offs[:, None] * stride_qwk_gu + (p_offs + i_pack)[None, :],
                    mask=k_mask[:, None] & p_mask[None, :],
                    other=0,
                )
                u_q = ((u_qwp[:, :, None] >> shifts[None, None, :]) & 0xF).to(tl.float32)
                u_grp_dot += tl.sum(u_q * x_k[:, None, None], axis=0)

            g_acc += (g_grp_dot - g_z * x_grp_sum) * g_sc
            u_acc += (u_grp_dot - u_z * x_grp_sum) * u_sc

        silu_g = g_acc * tl.sigmoid(g_acc)
        out_val = (silu_g * u_acc).to(tl.float16)
        tl.store(mid_ptr + pid_k * I + n_offs_2d, out_val, mask=p_mask[:, None])

    @triton.jit
    def _awq_moe_down_accum_kernel(
        mid_ptr,
        topk_idx_ptr,
        topk_w_ptr,
        layer_i32_ptr,
        layer_f16_ptr,
        out_ptr,
        top_k,
        H,
        I,
        num_slots,
        stride_exp_i32,
        stride_exp_f16,
        dn_qw_off_i32,
        dn_qz_off_i32,
        dn_sc_off_f16,
        ACCUM: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        PACK_N: tl.constexpr = BLOCK_N // 8
        h_pack = H >> 3
        p_offs = pid_n * PACK_N + tl.arange(0, PACK_N)
        p_mask = p_offs < h_pack
        j = tl.arange(0, 8)
        shifts = ((j & 1) * 16) + ((j >> 1) * 4)
        n_offs_2d = p_offs[:, None] * 8 + j[None, :]

        stride_qwk_dn = h_pack
        stride_qzk_dn = h_pack
        stride_sk_dn = H
        num_groups = I // GROUP_SIZE

        out_acc = tl.zeros((PACK_N, 8), dtype=tl.float32)
        for kk in range(0, top_k):
            eidx = tl.load(topk_idx_ptr + kk).to(tl.int64)
            if eidx >= 0 and eidx < num_slots:
                w_k = tl.load(topk_w_ptr + kk).to(tl.float32)
                base_i32 = layer_i32_ptr + eidx * stride_exp_i32
                base_f16 = layer_f16_ptr + eidx * stride_exp_f16
                dn_qw_base = base_i32 + dn_qw_off_i32
                dn_qz_base = base_i32 + dn_qz_off_i32
                dn_sc_base = base_f16 + dn_sc_off_f16
                mid_row = mid_ptr + kk * I

                exp_acc = tl.zeros((PACK_N, 8), dtype=tl.float32)
                for g_idx in range(0, num_groups):
                    k_g = g_idx * GROUP_SIZE
                    qz_p = tl.load(dn_qz_base + g_idx * stride_qzk_dn + p_offs, mask=p_mask, other=0)
                    z = ((qz_p[:, None] >> shifts[None, :]) & 0xF).to(tl.float32)
                    sc = tl.load(dn_sc_base + g_idx * stride_sk_dn + n_offs_2d, mask=p_mask[:, None], other=0.0).to(tl.float32)

                    grp_dot = tl.zeros((PACK_N, 8), dtype=tl.float32)
                    x_grp_sum = 0.0
                    for sub in range(0, GROUP_SIZE, BLOCK_K):
                        k_offs = k_g + sub + tl.arange(0, BLOCK_K)
                        k_mask = k_offs < I
                        x_k = tl.load(mid_row + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                        x_grp_sum += tl.sum(x_k, axis=0)

                        qwp = tl.load(
                            dn_qw_base + k_offs[:, None] * stride_qwk_dn + p_offs[None, :],
                            mask=k_mask[:, None] & p_mask[None, :],
                            other=0,
                        )
                        q = ((qwp[:, :, None] >> shifts[None, None, :]) & 0xF).to(tl.float32)
                        grp_dot += tl.sum(q * x_k[:, None, None], axis=0)

                    exp_acc += (grp_dot - z * x_grp_sum) * sc

                out_acc += w_k * exp_acc

        if ACCUM:
            prev = tl.load(out_ptr + n_offs_2d, mask=p_mask[:, None], other=0.0).to(tl.float32)
            out_acc += prev
        tl.store(out_ptr + n_offs_2d, out_acc.to(tl.float16), mask=p_mask[:, None])


def _pick_awq_block_k(group_size: int, preferred: int) -> int:
    bk = preferred
    while bk > 16 and (group_size % bk != 0 or bk > group_size):
        bk //= 2
    if group_size % bk != 0:
        bk = 16 if (group_size % 16 == 0) else 8
    assert group_size % bk == 0, f"group_size={group_size} must be divisible by block_k={bk}"
    return bk


def awq_moe_fused_swiglu(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    layer_buf_i32: torch.Tensor,
    layer_buf_f16: torch.Tensor,
    *,
    num_experts: int,
    hidden_dim: int,
    inter_dim: int,
    group_size: int,
    gu_qz_off_i32: int,
    gu_sc_off_f16: int,
    dn_qw_off_i32: int,
    dn_qz_off_i32: int,
    dn_sc_off_f16: int,
    mid_holder: Optional[List[Optional[torch.Tensor]]] = None,
    out: Optional[torch.Tensor] = None,
    accum: bool = False,
    num_slots: Optional[int] = None,
    gu_block_n: int = 128,
    gu_block_k: int = 64,
    gu_warps: int = 4,
    dn_block_n: int = 32,
    dn_block_k: int = 128,
    dn_warps: int = 4,
) -> torch.Tensor:
    """Zero-D2H-sync 2-kernel fused Top-K AutoAWQ GEMM MoE SwiGLU for single-token decode (M == 1)."""
    orig_shape = x.shape
    x_1d = x.reshape(-1)
    if x_1d.dtype != torch.float16 or not x_1d.is_contiguous():
        x_1d = x_1d.to(torch.float16).contiguous()
    if not topk_idx.is_contiguous():
        topk_idx = topk_idx.contiguous()
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    top_k = topk_idx.numel()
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
    stride_exp_i32 = layer_buf_i32.stride(0)
    stride_exp_f16 = layer_buf_f16.stride(0)

    if not (HAS_TRITON and x_1d.is_cuda):
        acc = y.to(torch.float32) if accum else torch.zeros((hidden_dim,), dtype=torch.float32, device=x_1d.device)
        gu_n_pack = (2 * inter_dim) // 8
        dn_n_pack = hidden_dim // 8
        num_g_gu = hidden_dim // group_size
        num_g_dn = inter_dim // group_size
        for kk in range(top_k):
            eidx = int(topk_idx[kk].item())
            if 0 <= eidx < slot_limit:
                wk = float(topk_weights[kk].item())
                bi = eidx * stride_exp_i32
                bf = eidx * stride_exp_f16
                gu_qw = layer_buf_i32.view(-1)[bi : bi + hidden_dim * gu_n_pack].view(hidden_dim, gu_n_pack)
                gu_qz = layer_buf_i32.view(-1)[bi + gu_qz_off_i32 : bi + gu_qz_off_i32 + num_g_gu * gu_n_pack].view(num_g_gu, gu_n_pack)
                gu_sc = layer_buf_f16.view(-1)[bf + gu_sc_off_f16 : bf + gu_sc_off_f16 + num_g_gu * (2 * inter_dim)].view(num_g_gu, 2 * inter_dim)
                dn_qw = layer_buf_i32.view(-1)[bi + dn_qw_off_i32 : bi + dn_qw_off_i32 + inter_dim * dn_n_pack].view(inter_dim, dn_n_pack)
                dn_qz = layer_buf_i32.view(-1)[bi + dn_qz_off_i32 : bi + dn_qz_off_i32 + num_g_dn * dn_n_pack].view(num_g_dn, dn_n_pack)
                dn_sc = layer_buf_f16.view(-1)[bf + dn_sc_off_f16 : bf + dn_sc_off_f16 + num_g_dn * hidden_dim].view(num_g_dn, hidden_dim)
                gu_w = dequantize_awq_ref(gu_qw, gu_qz, gu_sc, group_size=group_size, out_dtype=torch.float32)
                dn_w = dequantize_awq_ref(dn_qw, dn_qz, dn_sc, group_size=group_size, out_dtype=torch.float32)
                gate, up = torch.matmul(x_1d.to(torch.float32), gu_w).chunk(2, dim=-1)
                h = torch.nn.functional.silu(gate) * up
                acc.add_(torch.matmul(h, dn_w), alpha=wk)
        y.copy_(acc.to(torch.float16))
        return y.view(*orig_shape[:-1], hidden_dim) if out is None else out

    needed_mid = top_k * inter_dim
    if mid_holder is not None:
        mid_raw = mid_holder[0]
        if mid_raw is None or mid_raw.device != x_1d.device or mid_raw.numel() < needed_mid:
            mid_raw = torch.empty((needed_mid,), dtype=torch.float16, device=x_1d.device)
            mid_holder[0] = mid_raw
        mid = mid_raw[:needed_mid].view(top_k, inter_dim)
    else:
        mid = torch.empty((top_k, inter_dim), dtype=torch.float16, device=x_1d.device)

    arch = detect_arch_profile(x_1d.device.index or 0)
    n_stages = arch.awq_gemv.num_stages
    bk_gu = _pick_awq_block_k(group_size, gu_block_k)
    bk_dn = _pick_awq_block_k(group_size, dn_block_k)

    _awq_moe_gate_up_silu_kernel[(triton.cdiv(inter_dim, gu_block_n), top_k)](
        x_1d,
        topk_idx,
        layer_buf_i32,
        layer_buf_f16,
        mid,
        hidden_dim,
        inter_dim,
        slot_limit,
        stride_exp_i32,
        stride_exp_f16,
        gu_qz_off_i32,
        gu_sc_off_f16,
        GROUP_SIZE=group_size,
        BLOCK_K=bk_gu,
        BLOCK_N=gu_block_n,
        num_warps=gu_warps,
        num_stages=n_stages,
    )
    _awq_moe_down_accum_kernel[(triton.cdiv(hidden_dim, dn_block_n),)](
        mid,
        topk_idx,
        topk_weights,
        layer_buf_i32,
        layer_buf_f16,
        y,
        top_k,
        hidden_dim,
        inter_dim,
        slot_limit,
        stride_exp_i32,
        stride_exp_f16,
        dn_qw_off_i32,
        dn_qz_off_i32,
        dn_sc_off_f16,
        ACCUM=accum,
        GROUP_SIZE=group_size,
        BLOCK_K=bk_dn,
        BLOCK_N=dn_block_n,
        num_warps=dn_warps,
        num_stages=n_stages,
    )
    return y.view(*orig_shape[:-1], hidden_dim) if out is None else out
