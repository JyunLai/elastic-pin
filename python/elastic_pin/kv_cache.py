"""Elastic KV Cache backed by ANONYMOUS_PERSISTENT SlabPool (MADV_PAGEOUT).

HuggingFace transformers-compatible Cache enabling 16K-32K+ contexts on
6 GiB GPUs with bounded GPU workspace, incremental token-major D2H appends,
and double-buffered asynchronous H2D prefetching.
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from ._native import ElasticPinPool, PoolStats

_KV_CUDA_CHECKED = False
_EP_KV_INT8_PACK_F16 = None
_EP_KV_INT8_UNPACK_F16 = None
_EP_KV_INT8_FLASH_DECODE_F16 = None
_EP_KV_INT4_PACK_F16 = None
_EP_KV_INT4_UNPACK_F16 = None
_EP_KV_INT4_FLASH_DECODE_F16 = None
_EP_KV_PAGE_MINMAX_UPDATE_F16: Optional[Any] = None
_EP_KV_QUEST_SCORE_PAGES_I8: Optional[Any] = None
_EP_KV_INT4_SPARSE_FLASH_DECODE_F16: Optional[Any] = None
_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _current_cuda_stream_ptr(device: torch.device) -> int:
    if _GET_RAW_STREAM is not None:
        return int(_GET_RAW_STREAM(device.index if device.index is not None else 0))
    return int(torch.cuda.current_stream(device).cuda_stream)


def _load_kv_cuda_kernels() -> bool:
    global _KV_CUDA_CHECKED, _EP_KV_INT8_PACK_F16, _EP_KV_INT8_UNPACK_F16, _EP_KV_INT8_FLASH_DECODE_F16
    global _EP_KV_INT4_PACK_F16, _EP_KV_INT4_UNPACK_F16, _EP_KV_INT4_FLASH_DECODE_F16, _EP_KV_PAGE_MINMAX_UPDATE_F16, _EP_KV_QUEST_SCORE_PAGES_I8, _EP_KV_INT4_SPARSE_FLASH_DECODE_F16
    if _KV_CUDA_CHECKED:
        return _EP_KV_INT8_PACK_F16 is not None
    _KV_CUDA_CHECKED = True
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
        fn_pack = lib.ep_kv_int8_pack_f16
        fn_pack.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
        ]
        fn_pack.restype = ctypes.c_int

        fn_unpack = lib.ep_kv_int8_unpack_f16
        fn_unpack.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        fn_unpack.restype = ctypes.c_int

        fn_flash = getattr(lib, "ep_kv_int8_flash_decode_f16", None)
        if fn_flash is not None:
            fn_flash.argtypes = [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
            ]
            fn_flash.restype = ctypes.c_int

        fn_pack4 = getattr(lib, "ep_kv_int4_pack_f16", None)
        if fn_pack4 is not None:
            fn_pack4.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
            ]
            fn_pack4.restype = ctypes.c_int

        fn_unpack4 = getattr(lib, "ep_kv_int4_unpack_f16", None)
        if fn_unpack4 is not None:
            fn_unpack4.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int64, ctypes.c_int64,
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            fn_unpack4.restype = ctypes.c_int

        fn_flash4 = getattr(lib, "ep_kv_int4_flash_decode_f16", None)
        if fn_flash4 is not None:
            fn_flash4.argtypes = [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
            ]
            fn_flash4.restype = ctypes.c_int

        _EP_KV_INT8_PACK_F16 = fn_pack
        _EP_KV_INT8_UNPACK_F16 = fn_unpack
        _EP_KV_INT8_FLASH_DECODE_F16 = fn_flash
        fn_mm = getattr(lib, "ep_kv_page_minmax_update_f16", None)
        if fn_mm is not None:
            fn_mm.argtypes = [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ]
            fn_mm.restype = ctypes.c_int

        fn_qsc = getattr(lib, "ep_kv_quest_score_pages_i8", None)
        if fn_qsc is not None:
            fn_qsc.argtypes = [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ]
            fn_qsc.restype = ctypes.c_int

        fn_sp4 = getattr(lib, "ep_kv_int4_sparse_flash_decode_f16", None)
        if fn_sp4 is not None:
            fn_sp4.argtypes = [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
            ]
            fn_sp4.restype = ctypes.c_int

        _EP_KV_INT4_PACK_F16 = fn_pack4
        _EP_KV_INT4_UNPACK_F16 = fn_unpack4
        _EP_KV_INT4_FLASH_DECODE_F16 = fn_flash4
        _EP_KV_PAGE_MINMAX_UPDATE_F16 = fn_mm
        _EP_KV_QUEST_SCORE_PAGES_I8 = fn_qsc
        _EP_KV_INT4_SPARSE_FLASH_DECODE_F16 = fn_sp4
        return True
    except Exception:
        _EP_KV_INT8_PACK_F16 = None
        _EP_KV_INT8_UNPACK_F16 = None
        _EP_KV_INT8_FLASH_DECODE_F16 = None
        _EP_KV_INT4_PACK_F16 = None
        _EP_KV_INT4_UNPACK_F16 = None
        _EP_KV_INT4_FLASH_DECODE_F16 = None
        _EP_KV_PAGE_MINMAX_UPDATE_F16 = None
        _EP_KV_QUEST_SCORE_PAGES_I8 = None
        _EP_KV_INT4_SPARSE_FLASH_DECODE_F16 = None
        return False


def has_native_kv_cuda_kernels() -> bool:
    return _load_kv_cuda_kernels()


def _pack_kv_int8(
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    dst_u8: torch.Tensor,
    scales_off_bytes: int,
    token_bytes: int,
) -> None:
    """Pack [B, H, N, D] K,V into token-major INT8 records [N, token_bytes] uint8."""
    bsz, n_heads, seq_len, head_dim = (
        int(key_states.shape[0]),
        int(key_states.shape[1]),
        int(key_states.shape[2]),
        int(key_states.shape[3]),
    )
    if seq_len <= 0:
        return
    if key_states.stride(3) != 1:
        key_states = key_states.contiguous()
    if value_states.stride(3) != 1:
        value_states = value_states.contiguous()

    if (
        key_states.is_cuda
        and key_states.dtype == torch.float16
        and value_states.dtype == torch.float16
        and (head_dim & 3) == 0
        and (_EP_KV_INT8_PACK_F16 is not None or _load_kv_cuda_kernels())
    ):
        ks0 = 0 if bsz == 1 else int(key_states.stride(0))
        ks1 = 0 if n_heads == 1 else int(key_states.stride(1))
        ks2 = 0 if seq_len == 1 else int(key_states.stride(2))
        vs0 = 0 if bsz == 1 else int(value_states.stride(0))
        vs1 = 0 if n_heads == 1 else int(value_states.stride(1))
        vs2 = 0 if seq_len == 1 else int(value_states.stride(2))
        rc = _EP_KV_INT8_PACK_F16(
            key_states.data_ptr(),
            value_states.data_ptr(),
            ks0, ks1, ks2,
            vs0, vs1, vs2,
            dst_u8.data_ptr(),
            bsz, n_heads, seq_len, head_dim,
            int(scales_off_bytes),
            int(token_bytes),
            _current_cuda_stream_ptr(key_states.device),
        )
        if rc == 0:
            return

    # Exact bit-compatible PyTorch fallback (BF16 / non-multiple-of-4 head_dim / no CUDA lib)
    row_count = 2 * bsz * n_heads
    data_bytes = row_count * head_dim
    stacked = torch.stack((key_states, value_states), dim=0)  # [2, B, H, N, D]
    flat = stacked.permute(3, 0, 1, 2, 4).reshape(seq_len, row_count, head_dim).float()
    amax = flat.abs().amax(dim=-1, keepdim=True)
    scales_f16 = (amax * (1.0 / 127.0)).clamp(max=65504.0).to(torch.float16)
    tiny_mask = (amax > 0.0) & (scales_f16 == 0)
    if tiny_mask.any():
        scales_f16 = torch.where(tiny_mask, torch.full_like(scales_f16, 6.103515625e-5), scales_f16)
    s_f32 = scales_f16.float()
    inv_s = torch.where(s_f32 > 0.0, 1.0 / s_f32, torch.zeros_like(s_f32))
    q = (flat * inv_s).round().clamp(-127.0, 127.0).to(torch.int8).view(torch.uint8)
    dst_u8[:seq_len, :data_bytes].copy_(q.reshape(seq_len, data_bytes))
    sc_u8 = scales_f16.contiguous().view(torch.uint8).reshape(seq_len, row_count * 2)
    dst_u8[:seq_len, scales_off_bytes : scales_off_bytes + row_count * 2].copy_(sc_u8)


def _unpack_kv_int8(
    src_u8: torch.Tensor,
    dst_kv: torch.Tensor,
    batch_size: int,
    num_kv_heads: int,
    head_dim: int,
    scales_off_bytes: int,
    token_bytes: int,
    dst_offset: int = 0,
) -> None:
    """Unpack token-major INT8 [N, token_bytes] into dst_kv [2, B, H, cap, D] at dst_offset."""
    seq_len = int(src_u8.shape[0])
    if seq_len <= 0:
        return
    dst_seq_stride = int(dst_kv.shape[3])

    if (
        src_u8.is_cuda
        and dst_kv.is_cuda
        and dst_kv.dtype == torch.float16
        and dst_kv.is_contiguous()
        and (head_dim & 3) == 0
        and (_EP_KV_INT8_UNPACK_F16 is not None or _load_kv_cuda_kernels())
    ):
        rc = _EP_KV_INT8_UNPACK_F16(
            src_u8.data_ptr(),
            dst_kv.data_ptr(),
            int(batch_size),
            int(num_kv_heads),
            seq_len,
            int(head_dim),
            int(scales_off_bytes),
            int(token_bytes),
            dst_seq_stride,
            int(dst_offset),
            _current_cuda_stream_ptr(dst_kv.device),
        )
        if rc == 0:
            return

    row_count = 2 * batch_size * num_kv_heads
    data_bytes = row_count * head_dim
    q = src_u8[:seq_len, :data_bytes].view(torch.int8).reshape(seq_len, 2, batch_size, num_kv_heads, head_dim).float()
    sc = (
        src_u8[:seq_len, scales_off_bytes : scales_off_bytes + row_count * 2]
        .contiguous()
        .view(torch.float16)
        .reshape(seq_len, 2, batch_size, num_kv_heads, 1)
        .float()
    )
    deq = (q * sc).to(dst_kv.dtype).permute(1, 2, 3, 0, 4)
    dst_kv[:, :, :, dst_offset : dst_offset + seq_len, :].copy_(deq)





def _pack_kv_int4(
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    dst_u8: torch.Tensor,
    params_off_bytes: int,
    token_bytes: int,
    group_size: int = 64,
) -> None:
    """Pack [B, H, N, D] K,V into token-major asymmetric INT4 records [N, token_bytes] uint8."""
    bsz, n_heads, seq_len, head_dim = (
        int(key_states.shape[0]),
        int(key_states.shape[1]),
        int(key_states.shape[2]),
        int(key_states.shape[3]),
    )
    if seq_len <= 0:
        return

    if (
        key_states.is_cuda
        and value_states.is_cuda
        and dst_u8.is_cuda
        and key_states.dtype == torch.float16
        and value_states.dtype == torch.float16
        and group_size in (32, 64)
        and (head_dim % group_size) == 0
        and (_EP_KV_INT4_PACK_F16 is not None or _load_kv_cuda_kernels())
        and _EP_KV_INT4_PACK_F16 is not None
    ):
        k_src = key_states if (key_states.stride(3) == 1 and (key_states.stride(0) & 1) == 0 and (key_states.stride(1) & 1) == 0 and (key_states.stride(2) & 1) == 0) else key_states.contiguous()
        v_src = value_states if (value_states.stride(3) == 1 and (value_states.stride(0) & 1) == 0 and (value_states.stride(1) & 1) == 0 and (value_states.stride(2) & 1) == 0) else value_states.contiguous()
        rc = _EP_KV_INT4_PACK_F16(
            k_src.data_ptr(),
            v_src.data_ptr(),
            int(k_src.stride(0)),
            int(k_src.stride(1)),
            int(k_src.stride(2)),
            int(v_src.stride(0)),
            int(v_src.stride(1)),
            int(v_src.stride(2)),
            dst_u8.data_ptr(),
            bsz,
            n_heads,
            seq_len,
            head_dim,
            int(group_size),
            int(params_off_bytes),
            int(token_bytes),
            _current_cuda_stream_ptr(dst_u8.device),
        )
        if rc == 0:
            return

    # PyTorch fallback (CPU, bf16, or custom shapes)
    row_count = 2 * bsz * n_heads
    groups_per_row = head_dim // group_size
    data_bytes = row_count * (head_dim // 2)
    param_bytes = row_count * groups_per_row * 4

    kv = torch.stack((key_states, value_states), dim=0)  # [2, B, H, N, D]
    flat = kv.permute(3, 0, 1, 2, 4).reshape(seq_len, row_count, groups_per_row, group_size).float()
    gmin_h = flat.amin(dim=-1).to(torch.float16)
    gmin_f = gmin_h.float()
    gmax_f = flat.amax(dim=-1)
    rng = (gmax_f - gmin_f).clamp(min=0.0)
    s_raw = (rng / 15.0).clamp(max=65504.0)
    s_h = s_raw.to(torch.float16)
    tiny = (rng > 0.0) & (s_h == 0)
    if tiny.any():
        s_h = torch.where(tiny, torch.full_like(s_h, 6e-8), s_h)
    s_f = s_h.float()
    inv_s = torch.where(s_f > 0.0, 1.0 / s_f, torch.zeros_like(s_f))
    q = torch.round((flat - gmin_f.unsqueeze(-1)) * inv_s.unsqueeze(-1)).clamp(0.0, 15.0).to(torch.uint8)
    q_pairs = q.reshape(seq_len, row_count, head_dim // 2, 2)
    packed = (q_pairs[..., 0] | (q_pairs[..., 1] << 4)).reshape(seq_len, data_bytes)
    params_u8 = torch.stack((s_h, gmin_h), dim=-1).contiguous().view(torch.uint8).reshape(seq_len, param_bytes)

    dst_u8[:seq_len, :data_bytes].copy_(packed)
    dst_u8[:seq_len, params_off_bytes : params_off_bytes + param_bytes].copy_(params_u8)


def _unpack_kv_int4(
    src_u8: torch.Tensor,
    dst_kv: torch.Tensor,
    batch_size: int,
    num_kv_heads: int,
    head_dim: int,
    params_off_bytes: int,
    token_bytes: int,
    dst_offset: int = 0,
    group_size: int = 64,
) -> None:
    """Unpack token-major INT4 records [N, token_bytes] into dst_kv [2, B, H, S_cap, D]."""
    seq_len = int(src_u8.shape[0])
    if seq_len <= 0:
        return
    dst_seq_stride = int(dst_kv.shape[3])

    if (
        src_u8.is_cuda
        and dst_kv.is_cuda
        and dst_kv.dtype == torch.float16
        and dst_kv.is_contiguous()
        and group_size in (32, 64)
        and (head_dim % group_size) == 0
        and (_EP_KV_INT4_UNPACK_F16 is not None or _load_kv_cuda_kernels())
        and _EP_KV_INT4_UNPACK_F16 is not None
    ):
        rc = _EP_KV_INT4_UNPACK_F16(
            src_u8.data_ptr(),
            dst_kv.data_ptr(),
            batch_size,
            num_kv_heads,
            seq_len,
            head_dim,
            int(group_size),
            int(params_off_bytes),
            int(token_bytes),
            dst_seq_stride,
            int(dst_offset),
            _current_cuda_stream_ptr(dst_kv.device),
        )
        if rc == 0:
            return

    row_count = 2 * batch_size * num_kv_heads
    groups_per_row = head_dim // group_size
    data_bytes = row_count * (head_dim // 2)
    param_bytes = row_count * groups_per_row * 4

    packed = src_u8[:seq_len, :data_bytes].reshape(seq_len, 2, batch_size, num_kv_heads, head_dim // 2)
    q0 = (packed & 0x0F).float()
    q1 = ((packed >> 4) & 0x0F).float()
    q = torch.stack((q0, q1), dim=-1).reshape(seq_len, 2, batch_size, num_kv_heads, groups_per_row, group_size)
    params = (
        src_u8[:seq_len, params_off_bytes : params_off_bytes + param_bytes]
        .contiguous()
        .view(torch.float16)
        .reshape(seq_len, 2, batch_size, num_kv_heads, groups_per_row, 2)
        .float()
    )
    val = (q * params[..., 0:1] + params[..., 1:2]).reshape(seq_len, 2, batch_size, num_kv_heads, head_dim)
    dst_kv[:, :, :, dst_offset : dst_offset + seq_len, :].copy_(val.permute(1, 2, 3, 0, 4).to(dst_kv.dtype))


class _FusedInt8KVHandle:
    """Zero-unpack token-major INT8/INT4 KV reference passed from ElasticKVCache.update to elastic_int8 attention."""

    __slots__ = ("cache", "layer_idx", "kv_u8", "seq_len", "slot", "is_sparse_offload", "_consumed")

    def __init__(
        self,
        cache: "ElasticKVCache",
        layer_idx: int,
        kv_u8: torch.Tensor,
        seq_len: int,
        slot: Optional[int],
        is_sparse_offload: bool = False,
    ) -> None:
        self.cache = cache
        self.layer_idx = layer_idx
        self.kv_u8 = kv_u8
        self.seq_len = seq_len
        self.slot = slot
        self.is_sparse_offload = bool(is_sparse_offload)
        self._consumed = False

    def mark_consumed(self) -> None:
        if not self._consumed and self.slot is not None:
            self._consumed = True
            self.cache._record_raw_consume(self.slot)

    def materialize_fp16(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fallback materialization into FP16 [B, H, S, D] when fused decode cannot be used."""
        if self.is_sparse_offload:
            return self.cache.get_layer_kv(self.layer_idx)
        active = self.cache._ensure_active_kv(self.seq_len)
        self.cache._unpack_kv_quant(self.kv_u8[: self.seq_len], active, dst_offset=0)
        self.mark_consumed()
        return active[0, :, :, : self.seq_len, :], active[1, :, :, : self.seq_len, :]


_ELASTIC_ATTN_REGISTERED = False


def elastic_int8_attention_forward(
    module: Any,
    query: torch.Tensor,
    key: Any,
    value: Any,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """HuggingFace attention_interface using fused Split-K INT8 Flash-Decoding on single-token decode."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if isinstance(key, _FusedInt8KVHandle):
        handle = key
        if (
            query.is_cuda
            and query.dtype == torch.float16
            and query.ndim == 4
            and query.shape[2] == 1
            and attention_mask is None
            and dropout == 0.0
            and not getattr(module, "training", False)
            and not kwargs.get("output_attentions", False)
        ):
            if handle.is_sparse_offload:
                out = handle.cache._run_sparse_offload_decode(
                    query,
                    handle.layer_idx,
                    handle.kv_u8,
                    handle.seq_len,
                    float(scaling),
                )
            else:
                out = handle.cache._run_fused_int8_decode(
                    query,
                    handle.kv_u8,
                    handle.seq_len,
                    float(scaling),
                    slot=handle.slot,
                    layer_idx=handle.layer_idx,
                )
            if out is not None:
                handle._consumed = True
                return out, None
        # Fallback to standard SDPA if mask/training/bf16/output_attentions requires FP16 K,V
        key, value = handle.materialize_fp16()

    sdpa_fn = ALL_ATTENTION_FUNCTIONS["sdpa"]
    return sdpa_fn(
        module,
        query,
        key,
        value,
        attention_mask,
        scaling=scaling,
        dropout=dropout,
        **kwargs,
    )


def register_elastic_attention() -> str:
    """Register 'elastic_int8' in HuggingFace ALL_ATTENTION_FUNCTIONS and mask registry."""
    global _ELASTIC_ATTN_REGISTERED
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if not _ELASTIC_ATTN_REGISTERED or "elastic_int8" not in ALL_ATTENTION_FUNCTIONS:
        if hasattr(ALL_ATTENTION_FUNCTIONS, "register"):
            ALL_ATTENTION_FUNCTIONS.register("elastic_int8", elastic_int8_attention_forward)
        else:
            ALL_ATTENTION_FUNCTIONS["elastic_int8"] = elastic_int8_attention_forward
        try:
            from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

            if "sdpa" in ALL_MASK_ATTENTION_FUNCTIONS and "elastic_int8" not in ALL_MASK_ATTENTION_FUNCTIONS:
                if hasattr(ALL_MASK_ATTENTION_FUNCTIONS, "register"):
                    ALL_MASK_ATTENTION_FUNCTIONS.register("elastic_int8", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
                else:
                    ALL_MASK_ATTENTION_FUNCTIONS["elastic_int8"] = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]
        except Exception:
            pass
        _ELASTIC_ATTN_REGISTERED = True
    return "elastic_int8"


def enable_elastic_flash_decode(model: Any, kv_cache: Optional["ElasticKVCache"] = None) -> None:
    """Enable zero-unpack fused Split-K INT8 Flash-Decoding on a HuggingFace model (and optional ElasticKVCache)."""
    impl = register_elastic_attention()
    cfg = getattr(model, "config", None)
    if cfg is not None:
        cfg._attn_implementation = impl
    # Propagate to any sub-modules holding a separate config reference
    for mod in model.modules():
        mcfg = getattr(mod, "config", None)
        if mcfg is not None and hasattr(mcfg, "_attn_implementation"):
            mcfg._attn_implementation = impl
    if kv_cache is not None:
        kv_cache.fused_decode = True


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


class ElasticKVLayer(CacheLayerMixin):
    """Per-layer metadata & delegate for ElasticKVCache."""

    is_sliding = False
    is_croppable = True
    supports_early_init = True

    def __init__(self, parent: "ElasticKVCache", layer_idx: int) -> None:
        super().__init__()
        self._parent = parent
        self.layer_idx = int(layer_idx)
        self._seq_len = 0
        self.keys = None
        self.values = None
        self.is_initialized = False

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.dtype = key_states.dtype
        self.batch_size = int(key_states.shape[0])
        self.is_initialized = True

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        return self._parent._update_layer(self.layer_idx, key_states, value_states)

    def get_mask_sizes(self, query_length: int) -> Tuple[int, int]:
        return self._seq_len + int(query_length), 0

    def get_seq_length(self) -> int:
        return self._seq_len

    def get_max_length(self) -> int:
        return self._parent.max_seq_len

    def reset(self) -> None:
        self._seq_len = 0
        self.keys = None
        self.values = None
        self.is_initialized = False
        if hasattr(self, "batch_size"):
            delattr(self, "batch_size")

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError(
                f"Calling `crop` with a positive value ({tokens_to_remove}) is not supported. "
                "Pass a negative integer to remove trailing tokens."
            )
        if tokens_to_remove == 0 or not self.is_initialized:
            return
        self._parent._crop_layer(self.layer_idx, abs(int(tokens_to_remove)))

    def batch_repeat_interleave(self, repeats: int) -> None:
        if repeats != 1:
            raise NotImplementedError(
                "ElasticKVCache currently supports batch_repeat_interleave only for repeats=1."
            )

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self._seq_len > 0 and indices.numel() != getattr(self, "batch_size", 1):
            raise NotImplementedError(
                "ElasticKVCache does not support changing batch size mid-sequence."
            )

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if self._seq_len == 0 or getattr(self, "batch_size", 1) == 1:
            return
        self._parent._reorder_layer(self.layer_idx, beam_idx)


class ElasticKVCache(Cache):
    """HuggingFace-compatible KV Cache backed by ANONYMOUS_PERSISTENT ElasticPinPool.

    Storage layout per offloaded layer (2 MiB slab-aligned in host virtual memory):
        [max_seq_len, 2 (K/V), batch_size, num_kv_heads, head_dim]

    Because tokens are contiguous along dim 0:
      - Decode appends issue ONE tiny incremental D2H copy (e.g. 2 KiB for 1 token)
        instead of re-uploading the full layer history.
      - H2D prefetch issues ONE coalesced DMA copy of [0 : seq_len] into a
        double-buffered GPU staging slot while the previous layer computes attention.
      - Unused tail capacity up to `max_seq_len` is never faulted or pinned (`pre_pin_all=False`),
        and cold layers can be losslessly paged out via `MADV_PAGEOUT` under RAM pressure.
    """

    def __init__(
        self,
        num_layers: Optional[int] = None,
        *,
        config: Any = None,
        max_seq_len: int = 32768,
        resident_layers: int = 0,
        backend: str = "elastic_pin",
        kv_quant: str = "none",
        kv_group_size: int = 64,
        fused_decode: bool = False,
        gpu_chunk_tokens: int = 2048,
        lookahead: int = 1,
        eviction_policy: str = "cyclic_min",
        reclaim_wm_mb: float = -1.0,
        safe_wm_mb: float = -1.0,
        min_pinned_slabs: int = 16,
        enable_bg_daemon: bool = True,
        prepin_pace_burst: int = 2,
        prepin_pace_delay_us: int = 1000,
        sparse_decode: bool = False,
        kv_page_size: int = 32,
        sparse_top_k_pages: int = 128,
        sparse_sink_pages: int = 4,
        sparse_recent_pages: int = 16,
        sparse_min_seq_len: int = 2048,
        sparse_offload_fetch: bool = True,
    ) -> None:
        if backend not in ("elastic_pin", "cpu_pageable"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'elastic_pin' or 'cpu_pageable'")
        kv_quant = str(kv_quant).lower()
        if kv_quant not in ("none", "int8", "int4"):
            raise ValueError(f"Unsupported kv_quant={kv_quant!r}; expected 'none', 'int8', or 'int4'")
        kv_group_size = int(kv_group_size)
        if kv_quant == "int4" and kv_group_size not in (32, 64):
            raise ValueError(f"Unsupported kv_group_size={kv_group_size}; expected 32 or 64 for int4")
        if config is not None and num_layers is None:
            text_cfg = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
            num_layers = int(getattr(text_cfg, "num_hidden_layers"))
        if num_layers is None or num_layers <= 0:
            raise ValueError("Provide a positive `num_layers` or a HuggingFace model `config`.")

        self.num_layers = int(num_layers)
        self.max_seq_len = int(max_seq_len)
        self.resident_layers = max(0, min(int(resident_layers), self.num_layers))
        self.backend = backend
        self.kv_quant = kv_quant
        self.kv_group_size = kv_group_size
        self.fused_decode = bool(fused_decode)
        self.gpu_chunk_tokens = max(64, int(gpu_chunk_tokens))
        self.lookahead = max(0, int(lookahead))
        self._eviction_policy = eviction_policy
        self._reclaim_wm_mb = float(reclaim_wm_mb)
        self._safe_wm_mb = float(safe_wm_mb)
        self._min_pinned_slabs = int(min_pinned_slabs)
        self._enable_bg_daemon = bool(enable_bg_daemon)
        self._prepin_pace_burst = int(prepin_pace_burst)
        self._prepin_pace_delay_us = int(prepin_pace_delay_us)

        self.sparse_decode = bool(sparse_decode)
        self.kv_page_size = max(1, int(kv_page_size))
        self.sparse_top_k_pages = max(1, int(sparse_top_k_pages))
        self.sparse_sink_pages = max(0, int(sparse_sink_pages))
        self.sparse_recent_pages = max(0, int(sparse_recent_pages))
        self.sparse_min_seq_len = max(1, int(sparse_min_seq_len))
        self.sparse_offload_fetch = bool(sparse_offload_fetch)
        self._page_minmax_i8: Dict[int, torch.Tensor] = {}
        self._page_scales_f16: Dict[int, torch.Tensor] = {}
        self._page_cap_pages: int = 0
        self._quest_scores_f32: Optional[torch.Tensor] = None
        self._sparse_compact_buf: Optional[torch.Tensor] = None
        self._sparse_compact_use_ev: Optional[torch.cuda.Event] = None
        self.sparse_decode_calls: int = 0
        self.sparse_offload_fetches: int = 0
        self.sparse_offload_pages_fetched: int = 0
        self.sparse_offload_pages_total: int = 0

        self._offloaded_layer_ids: List[int] = list(range(self.resident_layers, self.num_layers))
        self._offload_pos_of: Dict[int, int] = {
            lidx: pos for pos, lidx in enumerate(self._offloaded_layer_ids)
        }
        # Permanent host backing index per originally-offloaded layer (preserved across promotions)
        self._host_pos_of: Dict[int, int] = dict(self._offload_pos_of)

        layers = [ElasticKVLayer(self, i) for i in range(self.num_layers)]
        # Disable HF's built-in naive CPU offloading; ElasticKVCache manages DMA directly.
        super().__init__(layers=layers, offloading=False, offload_only_non_sliding=False)

        # Lazily initialized on first update() once (B, H, D, dtype, device) are known
        self._allocated = False
        self._device: Optional[torch.device] = None
        self._dtype: Optional[torch.dtype] = None
        self._batch_size: int = 0
        self._num_kv_heads: int = 0
        self._head_dim: int = 0
        self._token_bytes: int = 0
        self._kv_scales_off_bytes: int = 0
        self._layer_stride_bytes: int = 0
        self._slab_size_bytes: int = 2 * 1024 * 1024

        # Resident GPU storage: layer_idx -> Tensor[2, B, H, cap, D]
        self._resident_bufs: Dict[int, torch.Tensor] = {}

        # Host storage: ElasticPinPool (ANONYMOUS_PERSISTENT) or pageable CPU Tensor
        self.pool: Optional[ElasticPinPool] = None
        self._pageable_host: Optional[torch.Tensor] = None
        self._h2d_stream: Optional[torch.cuda.Stream] = None
        self._d2h_stream: Optional[torch.cuda.Stream] = None

        # Double-buffered GPU staging slots for offloaded layers
        self._raw_slots: List[Optional[torch.Tensor]] = [None, None]
        self._d2h_slots: List[Optional[torch.Tensor]] = [None, None]
        self._active_kv: Optional[torch.Tensor] = None
        self._flash_ws: Optional[torch.Tensor] = None

        # Slot & per-layer GPU synchronization events
        self._h2d_done_events: List[Optional[torch.cuda.Event]] = [None, None]
        self._raw_consume_events: List[Optional[torch.cuda.Event]] = [None, None]
        self._d2h_done_events: List[Optional[torch.cuda.Event]] = [None, None]
        self._layer_d2h_events: Dict[int, torch.cuda.Event] = {}

        # Prefetch tracking: slot_idx -> (layer_idx, seq_len_in_slot)
        self._prefetched_in_slot: List[Optional[Tuple[int, int]]] = [None, None]

        # Telemetry counters
        self.h2d_bytes: int = 0
        self.d2h_bytes: int = 0
        self.prefetch_hits: int = 0
        self.prefetch_misses: int = 0
        self.fused_decode_calls: int = 0

    @classmethod
    def auto_configure(
        cls,
        model: Any,
        *,
        max_seq_len: int = 8192,
        kv_quant: str = "int8",
        kv_group_size: int = 64,
        fused_decode: bool = True,
        backend: str = "elastic_pin",
        batch_size: int = 1,
        headroom_mb: float = 220.0,
        gpu_chunk_tokens: Optional[int] = None,
        enable_bg_daemon: bool = True,
        device: Optional[torch.device] = None,
    ) -> "ElasticKVCache":
        """Auto-size resident_layers from live free VRAM and enable fused Flash-Decoding if requested."""
        cfg = getattr(model, "config", model)
        text_cfg = cfg.get_text_config(decoder=True) if hasattr(cfg, "get_text_config") else cfg
        num_layers = int(getattr(text_cfg, "num_hidden_layers"))
        num_q_heads = int(getattr(text_cfg, "num_attention_heads"))
        num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", num_q_heads))
        head_dim = int(getattr(text_cfg, "head_dim", getattr(text_cfg, "hidden_size") // num_q_heads))

        kv_quant_l = str(kv_quant).lower()
        if kv_quant_l == "int4":
            if int(kv_group_size) not in (32, 64) or (head_dim % int(kv_group_size)) != 0:
                raise ValueError(f"kv_group_size={kv_group_size} incompatible with head_dim={head_dim}")
            row_count = 2 * int(batch_size) * num_kv_heads
            groups_per_row = head_dim // int(kv_group_size)
            scales_off = _align_up(row_count * (head_dim // 2), 4)
            token_bytes = _align_up(scales_off + row_count * groups_per_row * 4, 16)
        elif kv_quant_l == "int8":
            row_count = 2 * int(batch_size) * num_kv_heads
            scales_off = _align_up(row_count * head_dim, 2)
            token_bytes = _align_up(scales_off + row_count * 2, 16)
        else:
            token_bytes = 2 * int(batch_size) * num_kv_heads * head_dim * 2  # FP16/BF16

        eff_chunk = int(gpu_chunk_tokens) if gpu_chunk_tokens is not None else min(max_seq_len, max(512, _align_up(max_seq_len, 128)))
        layer_bytes = max_seq_len * token_bytes
        # Estimate workspace needed during prefill & decode:
        # Quantized prefill allocates FP16 _active_kv until fused decode releases it.
        use_fused = bool(fused_decode and kv_quant_l in ("int8", "int4"))
        fp16_kv_layer_bytes = 2 * int(batch_size) * num_kv_heads * max_seq_len * head_dim * 2
        prefill_active_bytes = fp16_kv_layer_bytes if kv_quant_l in ("int8", "int4") else 0
        offload_ws_bytes = 2 * layer_bytes + fp16_kv_layer_bytes

        dev = device
        if dev is None:
            try:
                dev = next(model.parameters()).device
            except Exception:
                dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        resident_layers = 0
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            free_bytes, _ = torch.cuda.mem_get_info(dev)
            avail_bytes = max(0, free_bytes - int(headroom_mb * 1024 * 1024))
            # Check if ALL layers fit resident (accounting for INT8 prefill _active_kv)
            if num_layers * layer_bytes + prefill_active_bytes <= avail_bytes:
                resident_layers = num_layers
            else:
                rem_after_ws = max(0, avail_bytes - offload_ws_bytes)
                resident_layers = min(num_layers - 1, rem_after_ws // max(layer_bytes, 1))

        cache = cls(
            config=cfg,
            max_seq_len=max_seq_len,
            resident_layers=int(resident_layers),
            backend=backend,
            kv_quant=kv_quant_l,
            kv_group_size=int(kv_group_size),
            fused_decode=use_fused,
            gpu_chunk_tokens=eff_chunk,
            enable_bg_daemon=enable_bg_daemon,
        )
        if use_fused and hasattr(model, "modules"):
            enable_elastic_flash_decode(model, cache)
        return cache

    def _allocate_backing(self, key_states: torch.Tensor) -> None:
        if key_states.ndim != 4:
            raise ValueError(
                f"Expected 4D key_states [B, H, S, D], got shape {tuple(key_states.shape)}"
            )
        if not key_states.is_cuda:
            raise ValueError("ElasticKVCache requires CUDA key/value tensors.")

        self._device = key_states.device
        self._dtype = key_states.dtype
        self._batch_size = int(key_states.shape[0])
        self._num_kv_heads = int(key_states.shape[1])
        self._head_dim = int(key_states.shape[3])

        if self.kv_quant == "int4":
            if (self._head_dim % self.kv_group_size) != 0:
                raise ValueError(
                    f"ElasticKVCache kv_quant='int4' requires head_dim ({self._head_dim}) "
                    f"divisible by kv_group_size ({self.kv_group_size})"
                )
            row_count = 2 * self._batch_size * self._num_kv_heads
            groups_per_row = self._head_dim // self.kv_group_size
            data_bytes = row_count * (self._head_dim // 2)
            self._kv_scales_off_bytes = _align_up(data_bytes, 4)
            self._token_bytes = _align_up(self._kv_scales_off_bytes + row_count * groups_per_row * 4, 16)
        elif self.kv_quant == "int8":
            row_count = 2 * self._batch_size * self._num_kv_heads
            data_bytes = row_count * self._head_dim
            self._kv_scales_off_bytes = _align_up(data_bytes, 2)
            self._token_bytes = _align_up(self._kv_scales_off_bytes + row_count * 2, 16)
        else:
            elem_bytes = key_states.element_size()
            # 2 (K and V) * B * H * D * elem_bytes
            self._kv_scales_off_bytes = 0
            self._token_bytes = 2 * self._batch_size * self._num_kv_heads * self._head_dim * elem_bytes

        num_offloaded = len(self._offloaded_layer_ids)
        if num_offloaded > 0:
            if self.backend == "elastic_pin":
                raw_layer_bytes = self.max_seq_len * self._token_bytes
                self._layer_stride_bytes = _align_up(raw_layer_bytes, self._slab_size_bytes)
                slabs_per_layer = self._layer_stride_bytes // self._slab_size_bytes
                total_slabs = slabs_per_layer * num_offloaded
                device_id = self._device.index if self._device.index is not None else 0
                self.pool = ElasticPinPool.create_anonymous(
                    num_slabs=total_slabs,
                    persistent=True,
                    device_id=device_id,
                    reclaim_wm_mb=self._reclaim_wm_mb,
                    safe_wm_mb=self._safe_wm_mb,
                    min_pinned_slabs=min(self._min_pinned_slabs, total_slabs),
                    enable_bg_daemon=self._enable_bg_daemon,
                    pre_pin_all=False,
                    prepin_pace_burst=self._prepin_pace_burst,
                    prepin_pace_delay_us=self._prepin_pace_delay_us,
                    eviction_policy=self._eviction_policy,
                )
                self._slab_size_bytes = self.pool.slab_size_bytes
                self._h2d_stream = torch.cuda.ExternalStream(
                    self.pool.h2d_stream_ptr, device=self._device
                )
                self._d2h_stream = torch.cuda.ExternalStream(
                    self.pool.d2h_stream_ptr, device=self._device
                )
            else:
                self._layer_stride_bytes = self.max_seq_len * self._token_bytes
                if self._is_quantized:
                    self._pageable_host = torch.empty(
                        (num_offloaded, self.max_seq_len, self._token_bytes),
                        dtype=torch.uint8,
                        device="cpu",
                        pin_memory=False,
                    )
                else:
                    self._pageable_host = torch.empty(
                        (num_offloaded, self.max_seq_len, 2, self._batch_size, self._num_kv_heads, self._head_dim),
                        dtype=self._dtype,
                        device="cpu",
                        pin_memory=False,
                    )
                self._h2d_stream = torch.cuda.Stream(device=self._device)
                self._d2h_stream = torch.cuda.Stream(device=self._device)

        self._allocated = True

    @property
    def _is_quantized(self) -> bool:
        return self.kv_quant in ("int8", "int4")

    def _pack_kv_quant(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        dst_u8: torch.Tensor,
    ) -> None:
        if self.kv_quant == "int4":
            _pack_kv_int4(
                key_states,
                value_states,
                dst_u8,
                self._kv_scales_off_bytes,
                self._token_bytes,
                group_size=self.kv_group_size,
            )
        else:
            _pack_kv_int8(
                key_states,
                value_states,
                dst_u8,
                self._kv_scales_off_bytes,
                self._token_bytes,
            )

    def _unpack_kv_quant(
        self,
        src_u8: torch.Tensor,
        dst_kv: torch.Tensor,
        dst_offset: int = 0,
    ) -> None:
        if self.kv_quant == "int4":
            _unpack_kv_int4(
                src_u8,
                dst_kv,
                self._batch_size,
                self._num_kv_heads,
                self._head_dim,
                self._kv_scales_off_bytes,
                self._token_bytes,
                dst_offset=dst_offset,
                group_size=self.kv_group_size,
            )
        else:
            _unpack_kv_int8(
                src_u8,
                dst_kv,
                self._batch_size,
                self._num_kv_heads,
                self._head_dim,
                self._kv_scales_off_bytes,
                self._token_bytes,
                dst_offset=dst_offset,
            )

    def _layer_byte_offset(self, layer_idx: int) -> int:
        pos = self._host_pos_of[layer_idx]
        return pos * self._layer_stride_bytes

    def _ensure_resident_capacity(self, layer_idx: int, req_len: int) -> torch.Tensor:
        buf = self._resident_bufs.get(layer_idx)
        if self._is_quantized:
            if buf is not None and buf.shape[0] >= req_len:
                return buf
            new_cap = min(self.max_seq_len, _align_up(req_len, self.gpu_chunk_tokens))
            new_buf = torch.empty((new_cap, self._token_bytes), dtype=torch.uint8, device=self._device)
            if buf is not None:
                old_len = self.layers[layer_idx]._seq_len
                if old_len > 0:
                    new_buf[:old_len].copy_(buf[:old_len])
            self._resident_bufs[layer_idx] = new_buf
            return new_buf

        if buf is not None and buf.shape[3] >= req_len:
            return buf
        new_cap = min(self.max_seq_len, _align_up(req_len, self.gpu_chunk_tokens))
        new_buf = torch.empty(
            (2, self._batch_size, self._num_kv_heads, new_cap, self._head_dim),
            dtype=self._dtype,
            device=self._device,
        )
        if buf is not None:
            old_len = self.layers[layer_idx]._seq_len
            if old_len > 0:
                new_buf[:, :, :, :old_len, :].copy_(buf[:, :, :, :old_len, :])
        self._resident_bufs[layer_idx] = new_buf
        return new_buf

    def _ensure_active_kv(self, req_len: int) -> torch.Tensor:
        if self._active_kv is not None and self._active_kv.shape[3] >= req_len:
            return self._active_kv
        new_cap = min(self.max_seq_len, _align_up(req_len, self.gpu_chunk_tokens))
        # Drop old buffer before allocating new_cap to avoid 2x reallocation VRAM spikes
        self._active_kv = None
        self._flash_ws = None
        self._active_kv = torch.empty(
            (2, self._batch_size, self._num_kv_heads, new_cap, self._head_dim),
            dtype=self._dtype,
            device=self._device,
        )
        return self._active_kv

    def _ensure_raw_slot(self, slot: int, req_len: int) -> torch.Tensor:
        buf = self._raw_slots[slot]
        if buf is not None and buf.shape[0] >= req_len:
            return buf
        # Ensure neither H2D nor compute is still touching the old slot before reallocating
        if self._h2d_done_events[slot] is not None:
            self._h2d_done_events[slot].synchronize()
        if self._raw_consume_events[slot] is not None:
            self._raw_consume_events[slot].synchronize()
        new_cap = min(self.max_seq_len, _align_up(req_len, self.gpu_chunk_tokens))
        buf = None
        self._raw_slots[slot] = None
        if self._is_quantized:
            buf = torch.empty((new_cap, self._token_bytes), dtype=torch.uint8, device=self._device)
        else:
            buf = torch.empty(
                (new_cap, 2, self._batch_size, self._num_kv_heads, self._head_dim),
                dtype=self._dtype,
                device=self._device,
            )
        # Ensure h2d_stream waits for any prior compute_stream kernels that freed this
        # recycled CUDACachingAllocator block before issuing H2D DMA into it.
        alloc_ev = torch.cuda.Event()
        alloc_ev.record(torch.cuda.current_stream(self._device))
        self._h2d_stream.wait_event(alloc_ev)
        self._raw_slots[slot] = buf
        self._prefetched_in_slot[slot] = None
        return buf

    def _ensure_d2h_slot(self, slot: int, req_new_len: int) -> torch.Tensor:
        buf = self._d2h_slots[slot]
        if buf is not None and buf.shape[0] >= req_new_len:
            return buf
        if self._d2h_done_events[slot] is not None:
            self._d2h_done_events[slot].synchronize()
        new_cap = max(req_new_len, 64)
        buf = None
        self._d2h_slots[slot] = None
        if self._is_quantized:
            buf = torch.empty((new_cap, self._token_bytes), dtype=torch.uint8, device=self._device)
        else:
            buf = torch.empty(
                (new_cap, 2, self._batch_size, self._num_kv_heads, self._head_dim),
                dtype=self._dtype,
                device=self._device,
            )
        self._d2h_slots[slot] = buf
        return buf

    def _issue_h2d_layer(self, layer_idx: int, slot: int) -> None:
        seq_len = self.layers[layer_idx]._seq_len
        if seq_len <= 0:
            self._prefetched_in_slot[slot] = None
            return

        # Make sure compute finished reading previous contents of raw_slot[slot]
        if self._raw_consume_events[slot] is not None:
            self._h2d_stream.wait_event(self._raw_consume_events[slot])
        # Make sure this layer's latest D2H write completed before H2D reads it back
        d2h_ev = self._layer_d2h_events.get(layer_idx)
        if d2h_ev is not None:
            self._h2d_stream.wait_event(d2h_ev)

        req_raw = min(self.max_seq_len, seq_len + 1) if self._is_quantized else seq_len
        raw_buf = self._ensure_raw_slot(slot, req_raw)
        num_bytes = seq_len * self._token_bytes

        if self.backend == "elastic_pin":
            assert self.pool is not None
            byte_off = self._layer_byte_offset(layer_idx)
            self.pool.copy_to_device_async(
                byte_off,
                num_bytes,
                int(raw_buf.data_ptr()),
                int(self.pool.h2d_stream_ptr),
            )
        else:
            host_pos = self._host_pos_of[layer_idx]
            with torch.cuda.stream(self._h2d_stream):
                raw_buf[:seq_len].copy_(self._pageable_host[host_pos, :seq_len], non_blocking=False)

        self.h2d_bytes += num_bytes
        ev = torch.cuda.Event()
        ev.record(self._h2d_stream)
        self._h2d_done_events[slot] = ev
        self._prefetched_in_slot[slot] = (layer_idx, seq_len)

    def _schedule_prefetch_after(self, layer_idx: int) -> None:
        num_off = len(self._offloaded_layer_ids)
        if num_off <= 1:
            return
        pos = self._offload_pos_of[layer_idx]
        cur_slot = pos & 1
        next_pos = (pos + 1) % num_off
        next_layer = self._offloaded_layer_ids[next_pos]
        next_slot = next_pos & 1

        next_len = self.layers[next_layer]._seq_len
        # Never prefetch into cur_slot while layer_idx is still consuming it (occurs on
        # wrap-around when num_off is odd: pos=num_off-1 and next_pos=0 both map to slot 0).
        if (
            next_slot != cur_slot
            and next_len > 0
            and self._prefetched_in_slot[next_slot] != (next_layer, next_len)
        ):
            self._issue_h2d_layer(next_layer, next_slot)

        # Lookahead host slab pre-pinning (re-pins MADV_PAGEOUT slabs ahead of H2D)
        if self.backend == "elastic_pin" and self.pool is not None and self.lookahead > 0 and num_off > 2:
            for step in range(2, min(2 + self.lookahead, num_off)):
                la_layer = self._offloaded_layer_ids[(pos + step) % num_off]
                la_len = self.layers[la_layer]._seq_len
                if la_len > 0:
                    self.pool.prepin_range_async(
                        self._layer_byte_offset(la_layer),
                        la_len * self._token_bytes,
                    )

    def _can_use_fused_decode(self, new_len: int) -> bool:
        if (
            not self.fused_decode
            or not self._is_quantized
            or new_len != 1
            or self._dtype != torch.float16
            or (self._head_dim & 3) != 0
            or self._head_dim > 256
        ):
            return False
        if not _KV_CUDA_CHECKED:
            _load_kv_cuda_kernels()
        if self.kv_quant == "int4":
            return (
                _EP_KV_INT4_FLASH_DECODE_F16 is not None
                and self.kv_group_size in (32, 64)
                and (self._head_dim % self.kv_group_size) == 0
            )
        return _EP_KV_INT8_FLASH_DECODE_F16 is not None

    def _record_raw_consume(self, slot: int) -> None:
        consume_ev = torch.cuda.Event()
        consume_ev.record(torch.cuda.current_stream(self._device))
        self._raw_consume_events[slot] = consume_ev

    def _sparse_budget_pages(self, num_pages: int) -> int:
        forced = min(num_pages, self.sparse_sink_pages + self.sparse_recent_pages)
        return min(num_pages, max(forced, self.sparse_top_k_pages))

    def _will_use_sparse_offload(self, layer_idx: int) -> bool:
        if not (
            self.sparse_decode
            and self.sparse_offload_fetch
            and self.fused_decode
            and self.kv_quant == "int4"
            and layer_idx >= self.resident_layers
            and layer_idx in self._page_minmax_i8
        ):
            return False
        if not _KV_CUDA_CHECKED:
            _load_kv_cuda_kernels()
        if _EP_KV_QUEST_SCORE_PAGES_I8 is None or _EP_KV_INT4_FLASH_DECODE_F16 is None:
            return False
        old_len = self.layers[layer_idx]._seq_len
        if old_len < self.sparse_min_seq_len:
            return False
        num_pages = (old_len + self.kv_page_size - 1) // self.kv_page_size
        return self._sparse_budget_pages(num_pages) < num_pages

    def _ensure_page_index(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._page_cap_pages <= 0:
            self._page_cap_pages = (self.max_seq_len + self.kv_page_size - 1) // self.kv_page_size
        mm = self._page_minmax_i8.get(layer_idx)
        sc = self._page_scales_f16.get(layer_idx)
        if mm is None or sc is None:
            mm = torch.zeros(
                (self._page_cap_pages, self._batch_size, self._num_kv_heads, 2, self._head_dim),
                dtype=torch.int8,
                device=self._device,
            )
            sc = torch.zeros(
                (self._page_cap_pages, self._batch_size, self._num_kv_heads),
                dtype=torch.float16,
                device=self._device,
            )
            self._page_minmax_i8[layer_idx] = mm
            self._page_scales_f16[layer_idx] = sc
        return mm, sc

    def _update_page_index(self, layer_idx: int, key_states: torch.Tensor, old_len: int) -> None:
        if not self.sparse_decode or self.kv_quant != "int4":
            return
        if not _KV_CUDA_CHECKED:
            _load_kv_cuda_kernels()
        if _EP_KV_PAGE_MINMAX_UPDATE_F16 is None:
            return
        if not key_states.is_cuda or key_states.dtype != torch.float16:
            return
        if key_states.stride(3) != 1:
            key_states = key_states.contiguous()
        new_len = int(key_states.shape[2])
        if new_len <= 0:
            return
        mm, sc = self._ensure_page_index(layer_idx)
        rc = _EP_KV_PAGE_MINMAX_UPDATE_F16(
            key_states.data_ptr(),
            int(key_states.stride(0)),
            int(key_states.stride(1)),
            int(key_states.stride(2)),
            mm.data_ptr(),
            sc.data_ptr(),
            self._batch_size,
            self._num_kv_heads,
            self._head_dim,
            int(old_len),
            new_len,
            self.kv_page_size,
            self._page_cap_pages,
            _current_cuda_stream_ptr(self._device),
        )
        if rc != 0:
            raise RuntimeError(f"ep_kv_page_minmax_update_f16 failed with rc={rc} at layer={layer_idx}")

    def _clear_page_index(self) -> None:
        self._page_minmax_i8.clear()
        self._page_scales_f16.clear()
        self._page_cap_pages = 0
        self._quest_scores_f32 = None
        self._sparse_compact_buf = None
        self._sparse_compact_use_ev = None

    def enable_sparse_decode(
        self,
        *,
        page_size: Optional[int] = None,
        top_k_pages: Optional[int] = None,
        sink_pages: Optional[int] = None,
        recent_pages: Optional[int] = None,
        min_seq_len: Optional[int] = None,
        offload_fetch: Optional[bool] = None,
        chunk_tokens: int = 1024,
    ) -> int:
        """Enable Quest-style sparse INT4 decoding, building page indices for any existing KV."""
        if self.kv_quant != "int4":
            raise ValueError(f"Sparse Quest decode currently requires kv_quant='int4', got {self.kv_quant!r}")
        if not _KV_CUDA_CHECKED:
            _load_kv_cuda_kernels()
        if _EP_KV_PAGE_MINMAX_UPDATE_F16 is None or _EP_KV_QUEST_SCORE_PAGES_I8 is None or _EP_KV_INT4_SPARSE_FLASH_DECODE_F16 is None:
            raise RuntimeError("Native M3 sparse KV CUDA kernels are not loaded in libelasticpin_kernels.so")

        new_ps = self.kv_page_size if page_size is None else max(1, int(page_size))
        if new_ps != self.kv_page_size:
            self._clear_page_index()
            self.kv_page_size = new_ps
        if top_k_pages is not None:
            self.sparse_top_k_pages = max(1, int(top_k_pages))
        if sink_pages is not None:
            self.sparse_sink_pages = max(0, int(sink_pages))
        if recent_pages is not None:
            self.sparse_recent_pages = max(0, int(recent_pages))
        if min_seq_len is not None:
            self.sparse_min_seq_len = max(1, int(min_seq_len))
        if offload_fetch is not None:
            self.sparse_offload_fetch = bool(offload_fetch)
        self.sparse_decode = True

        if not self._allocated:
            return 0

        self.synchronize()
        self._page_cap_pages = (self.max_seq_len + self.kv_page_size - 1) // self.kv_page_size
        ctok = max(self.kv_page_size, _align_up(max(1, int(chunk_tokens)), self.kv_page_size))
        tmp_kv: Optional[torch.Tensor] = None
        tmp_u8: Optional[torch.Tensor] = None
        built_layers = 0
        for lidx in range(self.num_layers):
            seq_len = self.layers[lidx]._seq_len
            if seq_len <= 0 or lidx in self._page_minmax_i8:
                continue
            if tmp_kv is None:
                tmp_kv = torch.empty(
                    (2, self._batch_size, self._num_kv_heads, ctok, self._head_dim),
                    dtype=torch.float16,
                    device=self._device,
                )
            self._ensure_page_index(lidx)
            if lidx < self.resident_layers:
                buf = self._resident_bufs[lidx]
                for c0 in range(0, seq_len, ctok):
                    c1 = min(c0 + ctok, seq_len)
                    clen = c1 - c0
                    self._unpack_kv_quant(buf[c0:c1], tmp_kv[:, :, :, :clen, :], dst_offset=0)
                    self._update_page_index(lidx, tmp_kv[0, :, :, :clen, :], c0)
            else:
                if tmp_u8 is None:
                    tmp_u8 = torch.empty((ctok, self._token_bytes), dtype=torch.uint8, device=self._device)
                for c0 in range(0, seq_len, ctok):
                    c1 = min(c0 + ctok, seq_len)
                    clen = c1 - c0
                    if self.backend == "elastic_pin":
                        assert self.pool is not None
                        self.pool.copy_to_device_async(
                            self._layer_byte_offset(lidx) + c0 * self._token_bytes,
                            clen * self._token_bytes,
                            int(tmp_u8.data_ptr()),
                            int(self.pool.h2d_stream_ptr),
                        )
                        self._h2d_stream.synchronize()
                        self.pool.poll_events()
                    else:
                        host_pos = self._host_pos_of[lidx]
                        tmp_u8[:clen].copy_(self._pageable_host[host_pos, c0:c1])
                    self._unpack_kv_quant(tmp_u8[:clen], tmp_kv[:, :, :, :clen, :], dst_offset=0)
                    self._update_page_index(lidx, tmp_kv[0, :, :, :clen, :], c0)
            built_layers += 1
        del tmp_kv, tmp_u8
        # If all remaining offloaded layers will use sparse compact page fetch, free full-layer _raw_slots
        if (
            self._offloaded_layer_ids
            and self.sparse_offload_fetch
            and all(self._will_use_sparse_offload(l) for l in self._offloaded_layer_ids)
        ):
            self._prefetched_in_slot = [None, None]
            self._h2d_done_events = [None, None]
            self._raw_consume_events = [None, None]
            self._raw_slots = [None, None]
            torch.cuda.empty_cache()
        return built_layers

    def disable_sparse_decode(self, *, free_index: bool = False) -> None:
        self.sparse_decode = False
        if free_index:
            self._clear_page_index()

    def _run_sparse_offload_decode(
        self,
        query: torch.Tensor,
        layer_idx: int,
        new_tok_u8: torch.Tensor,
        total_len: int,
        softmax_scale: float,
    ) -> Optional[torch.Tensor]:
        if _EP_KV_QUEST_SCORE_PAGES_I8 is None or _EP_KV_INT4_FLASH_DECODE_F16 is None:
            return None
        mm = self._page_minmax_i8.get(layer_idx)
        sc = self._page_scales_f16.get(layer_idx)
        if mm is None or sc is None:
            return None
        old_len = total_len - 1
        if old_len <= 0:
            return None
        if query.stride(3) != 1:
            query = query.contiguous()
        bsz, n_q_heads, _, head_dim = (
            int(query.shape[0]),
            int(query.shape[1]),
            int(query.shape[2]),
            int(query.shape[3]),
        )
        if bsz != self._batch_size or head_dim != self._head_dim or (n_q_heads % self._num_kv_heads) != 0:
            return None

        page_size = self.kv_page_size
        num_pages = (old_len + page_size - 1) // page_size
        k_budget = self._sparse_budget_pages(num_pages)
        if k_budget >= num_pages:
            return None

        score_elems = bsz * self._num_kv_heads * num_pages
        if self._quest_scores_f32 is None or self._quest_scores_f32.numel() < score_elems:
            self._quest_scores_f32 = torch.empty(
                (max(score_elems, bsz * self._num_kv_heads * max(1, self._page_cap_pages)),),
                dtype=torch.float32,
                device=self._device,
            )
        q_sb = 0 if bsz == 1 else int(query.stride(0))
        q_sh = 0 if n_q_heads == 1 else int(query.stride(1))
        rc = _EP_KV_QUEST_SCORE_PAGES_I8(
            query.data_ptr(),
            q_sb,
            q_sh,
            mm.data_ptr(),
            sc.data_ptr(),
            self._quest_scores_f32.data_ptr(),
            bsz,
            n_q_heads,
            self._num_kv_heads,
            num_pages,
            head_dim,
            min(self.sparse_sink_pages, num_pages),
            min(self.sparse_recent_pages, num_pages),
            _current_cuda_stream_ptr(self._device),
        )
        if rc != 0:
            return None

        scores = self._quest_scores_f32[:score_elems].view(bsz, self._num_kv_heads, num_pages)
        valid_mask = scores < 1.0e20
        valid_f = valid_mask.float()
        cnt = valid_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean = scores.masked_fill(~valid_mask, 0.0).sum(dim=-1, keepdim=True) / cnt
        diff = (scores - mean).masked_fill(~valid_mask, 0.0)
        std = (diff.square().sum(dim=-1, keepdim=True) / cnt).sqrt().clamp(min=1.0e-5)
        z = ((scores - mean) / std).masked_fill(~valid_mask, 1.0e30)
        agg = z.amax(dim=(0, 1))
        top_idx = torch.topk(agg, k=k_budget, dim=-1, sorted=True).indices
        p_list = sorted(set(int(x) for x in top_idx.tolist()))

        runs: List[Tuple[int, int]] = []
        for pid in p_list:
            s_tok = pid * page_size
            if s_tok >= old_len:
                continue
            cnt_tok = min(s_tok + page_size, old_len) - s_tok
            if runs and runs[-1][0] + runs[-1][1] == s_tok:
                runs[-1] = (runs[-1][0], runs[-1][1] + cnt_tok)
            else:
                runs.append((s_tok, cnt_tok))
        if not runs:
            return None

        fetched_toks = sum(n for _, n in runs)
        needed_cap = fetched_toks + 1
        if self._sparse_compact_buf is None or self._sparse_compact_buf.shape[0] < needed_cap:
            alloc_cap = max(needed_cap, k_budget * page_size + 1, 256)
            self._sparse_compact_buf = torch.empty(
                (alloc_cap, self._token_bytes), dtype=torch.uint8, device=self._device
            )
            self._sparse_compact_use_ev = None
        compact_buf = self._sparse_compact_buf

        compute_stream = torch.cuda.current_stream(self._device)
        d2h_ev = self._layer_d2h_events.get(layer_idx)
        if d2h_ev is not None:
            self._h2d_stream.wait_event(d2h_ev)
        if self._sparse_compact_use_ev is not None:
            self._h2d_stream.wait_event(self._sparse_compact_use_ev)

        dst_tok = 0
        if self.backend == "elastic_pin":
            assert self.pool is not None
            layer_base = self._layer_byte_offset(layer_idx)
            h2d_ptr = int(self.pool.h2d_stream_ptr)
            for s_tok, n_tok in runs:
                self.pool.copy_to_device_async(
                    layer_base + s_tok * self._token_bytes,
                    n_tok * self._token_bytes,
                    int(compact_buf[dst_tok].data_ptr()),
                    h2d_ptr,
                )
                dst_tok += n_tok
        else:
            host_pos = self._host_pos_of[layer_idx]
            with torch.cuda.stream(self._h2d_stream):
                for s_tok, n_tok in runs:
                    compact_buf[dst_tok : dst_tok + n_tok].copy_(
                        self._pageable_host[host_pos, s_tok : s_tok + n_tok], non_blocking=False
                    )
                    dst_tok += n_tok

        gather_ev = torch.cuda.Event()
        gather_ev.record(self._h2d_stream)
        compute_stream.wait_event(gather_ev)

        # Append the freshly packed token right after the gathered history pages
        compact_buf[dst_tok : dst_tok + 1].copy_(new_tok_u8[:1])
        compact_len = dst_tok + 1

        max_splits = 64
        ws_elems = bsz * n_q_heads * max_splits * (head_dim + 2)
        if self._flash_ws is None or self._flash_ws.numel() < ws_elems:
            self._flash_ws = torch.empty((ws_elems,), dtype=torch.float32, device=self._device)
        out = torch.empty((bsz, n_q_heads, 1, head_dim), dtype=torch.float16, device=self._device)
        rc = _EP_KV_INT4_FLASH_DECODE_F16(
            query.data_ptr(),
            q_sb,
            q_sh,
            compact_buf.data_ptr(),
            out.data_ptr(),
            self._flash_ws.data_ptr(),
            bsz,
            n_q_heads,
            self._num_kv_heads,
            int(compact_len),
            head_dim,
            int(self.kv_group_size),
            int(self._kv_scales_off_bytes),
            int(self._token_bytes),
            float(softmax_scale),
            max_splits,
            _current_cuda_stream_ptr(self._device),
        )
        if rc != 0:
            return None

        use_ev = torch.cuda.Event()
        use_ev.record(compute_stream)
        self._sparse_compact_use_ev = use_ev

        self.h2d_bytes += fetched_toks * self._token_bytes
        self.fused_decode_calls += 1
        self.sparse_decode_calls += 1
        self.sparse_offload_fetches += 1
        self.sparse_offload_pages_fetched += len(p_list)
        self.sparse_offload_pages_total += num_pages
        return out.view(bsz, 1, n_q_heads, head_dim)

    def _run_fused_int8_decode(
        self,
        query: torch.Tensor,
        kv_u8: torch.Tensor,
        seq_len: int,
        softmax_scale: float,
        slot: Optional[int] = None,
        layer_idx: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        if not _KV_CUDA_CHECKED:
            _load_kv_cuda_kernels()
        if self.kv_quant == "int4":
            if _EP_KV_INT4_FLASH_DECODE_F16 is None:
                return None
        elif _EP_KV_INT8_FLASH_DECODE_F16 is None:
            return None
        if query.stride(3) != 1:
            query = query.contiguous()
        bsz, n_q_heads, _, head_dim = (
            int(query.shape[0]),
            int(query.shape[1]),
            int(query.shape[2]),
            int(query.shape[3]),
        )
        if bsz != self._batch_size or head_dim != self._head_dim or (n_q_heads % self._num_kv_heads) != 0:
            return None
        max_splits = 64
        ws_elems = bsz * n_q_heads * max_splits * (head_dim + 2)
        if self._flash_ws is None or self._flash_ws.numel() < ws_elems:
            self._flash_ws = torch.empty((ws_elems,), dtype=torch.float32, device=self._device)
        out = torch.empty((bsz, n_q_heads, 1, head_dim), dtype=torch.float16, device=self._device)
        q_sb = 0 if bsz == 1 else int(query.stride(0))
        q_sh = 0 if n_q_heads == 1 else int(query.stride(1))
        if self.kv_quant == "int4":
            used_sparse = False
            if (
                self.sparse_decode
                and layer_idx is not None
                and layer_idx in self._page_minmax_i8
                and _EP_KV_QUEST_SCORE_PAGES_I8 is not None
                and _EP_KV_INT4_SPARSE_FLASH_DECODE_F16 is not None
                and int(seq_len) >= self.sparse_min_seq_len
            ):
                page_size = self.kv_page_size
                num_pages = (int(seq_len) + page_size - 1) // page_size
                k_budget = self._sparse_budget_pages(num_pages)
                if k_budget < num_pages:
                    score_elems = bsz * self._num_kv_heads * num_pages
                    if self._quest_scores_f32 is None or self._quest_scores_f32.numel() < score_elems:
                        self._quest_scores_f32 = torch.empty(
                            (max(score_elems, bsz * self._num_kv_heads * max(1, self._page_cap_pages)),),
                            dtype=torch.float32,
                            device=self._device,
                        )
                    mm = self._page_minmax_i8[layer_idx]
                    sc = self._page_scales_f16[layer_idx]
                    stream_ptr = _current_cuda_stream_ptr(self._device)
                    rc_sc = _EP_KV_QUEST_SCORE_PAGES_I8(
                        query.data_ptr(),
                        q_sb,
                        q_sh,
                        mm.data_ptr(),
                        sc.data_ptr(),
                        self._quest_scores_f32.data_ptr(),
                        bsz,
                        n_q_heads,
                        self._num_kv_heads,
                        num_pages,
                        head_dim,
                        min(self.sparse_sink_pages, num_pages),
                        min(self.sparse_recent_pages, num_pages),
                        stream_ptr,
                    )
                    if rc_sc == 0:
                        scores = self._quest_scores_f32[:score_elems].view(bsz, self._num_kv_heads, num_pages)
                        page_indices = torch.topk(scores, k=k_budget, dim=-1, sorted=False).indices.contiguous()
                        rc = _EP_KV_INT4_SPARSE_FLASH_DECODE_F16(
                            query.data_ptr(),
                            q_sb,
                            q_sh,
                            kv_u8.data_ptr(),
                            page_indices.data_ptr(),
                            out.data_ptr(),
                            self._flash_ws.data_ptr(),
                            bsz,
                            n_q_heads,
                            self._num_kv_heads,
                            int(seq_len),
                            int(k_budget),
                            int(page_size),
                            head_dim,
                            int(self.kv_group_size),
                            int(self._kv_scales_off_bytes),
                            int(self._token_bytes),
                            float(softmax_scale),
                            max_splits,
                            stream_ptr,
                        )
                        if rc == 0:
                            used_sparse = True
                            self.sparse_decode_calls += 1
            if not used_sparse:
                rc = _EP_KV_INT4_FLASH_DECODE_F16(
                    query.data_ptr(),
                    q_sb,
                    q_sh,
                    kv_u8.data_ptr(),
                    out.data_ptr(),
                    self._flash_ws.data_ptr(),
                    bsz,
                    n_q_heads,
                    self._num_kv_heads,
                    int(seq_len),
                    head_dim,
                    int(self.kv_group_size),
                    int(self._kv_scales_off_bytes),
                    int(self._token_bytes),
                    float(softmax_scale),
                    max_splits,
                    _current_cuda_stream_ptr(self._device),
                )
        else:
            rc = _EP_KV_INT8_FLASH_DECODE_F16(
                query.data_ptr(),
                q_sb,
                q_sh,
                kv_u8.data_ptr(),
                out.data_ptr(),
                self._flash_ws.data_ptr(),
                bsz,
                n_q_heads,
                self._num_kv_heads,
                int(seq_len),
                head_dim,
                int(self._kv_scales_off_bytes),
                int(self._token_bytes),
                float(softmax_scale),
                max_splits,
                _current_cuda_stream_ptr(self._device),
            )
        if rc != 0:
            return None
        if slot is not None:
            self._record_raw_consume(slot)
        self.fused_decode_calls += 1
        # HF attention_interface returns [B, q_len=1, H_q, D] (zero-copy view for q_len=1)
        return out.view(bsz, 1, n_q_heads, head_dim)

    def _update_layer(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self._allocated:
            self._allocate_backing(key_states)

        if key_states.shape != value_states.shape:
            raise ValueError(
                f"key_states shape {tuple(key_states.shape)} != value_states shape {tuple(value_states.shape)}"
            )
        if (
            key_states.shape[0] != self._batch_size
            or key_states.shape[1] != self._num_kv_heads
            or key_states.shape[3] != self._head_dim
            or key_states.dtype != self._dtype
        ):
            raise ValueError(
                "ElasticKVCache received mismatched tensor shape/dtype after initialization: "
                f"expected (B={self._batch_size}, H={self._num_kv_heads}, *, D={self._head_dim}, {self._dtype}), "
                f"got {tuple(key_states.shape)} {key_states.dtype}"
            )

        layer = self.layers[layer_idx]
        old_len = layer._seq_len
        new_len = int(key_states.shape[2])
        total_len = old_len + new_len
        if total_len > self.max_seq_len:
            raise RuntimeError(
                f"ElasticKVCache capacity exceeded at layer {layer_idx}: "
                f"total_len={total_len} > max_seq_len={self.max_seq_len}"
            )

        use_fused = self._can_use_fused_decode(new_len)
        if use_fused and self._active_kv is not None:
            # Release prefill FP16 active_kv scratch once fused INT8 decode begins
            self._active_kv = None

        # Fast path: GPU-resident layer
        if layer_idx < self.resident_layers:
            buf = self._ensure_resident_capacity(layer_idx, total_len)
            if self._is_quantized:
                if use_fused:
                    self._pack_kv_quant(key_states, value_states, buf[old_len:total_len])
                    self._update_page_index(layer_idx, key_states, old_len)
                    layer._seq_len = total_len
                    if (
                        layer_idx == self.resident_layers - 1
                        and self._offloaded_layer_ids
                        and self.layers[self._offloaded_layer_ids[0]]._seq_len > 0
                        and not self._will_use_sparse_offload(self._offloaded_layer_ids[0])
                    ):
                        first_off = self._offloaded_layer_ids[0]
                        if self._prefetched_in_slot[0] != (first_off, self.layers[first_off]._seq_len):
                            self._issue_h2d_layer(first_off, 0)
                    return _FusedInt8KVHandle(self, layer_idx, buf[:total_len], total_len, slot=None), None

                active = self._ensure_active_kv(total_len)
                if old_len > 0:
                    self._unpack_kv_quant(buf[:old_len], active, dst_offset=0)
                active[0, :, :, old_len:total_len, :].copy_(key_states)
                active[1, :, :, old_len:total_len, :].copy_(value_states)
                self._pack_kv_quant(key_states, value_states, buf[old_len:total_len])
                self._update_page_index(layer_idx, key_states, old_len)
                layer._seq_len = total_len
                k_out = active[0, :, :, :total_len, :]
                v_out = active[1, :, :, :total_len, :]
            else:
                buf[0, :, :, old_len:total_len, :].copy_(key_states)
                buf[1, :, :, old_len:total_len, :].copy_(value_states)
                layer._seq_len = total_len
                k_out = buf[0, :, :, :total_len, :]
                v_out = buf[1, :, :, :total_len, :]
            # If the last resident layer finishes, kick off H2D for the first offloaded layer
            if (
                layer_idx == self.resident_layers - 1
                and self._offloaded_layer_ids
                and self.layers[self._offloaded_layer_ids[0]]._seq_len > 0
            ):
                first_off = self._offloaded_layer_ids[0]
                if self._prefetched_in_slot[0] != (first_off, self.layers[first_off]._seq_len):
                    self._issue_h2d_layer(first_off, 0)
            return k_out, v_out

        # Offloaded layer path (ANONYMOUS_PERSISTENT SlabPool or cpu_pageable)
        pos = self._offload_pos_of[layer_idx]
        slot = pos & 1
        compute_stream = torch.cuda.current_stream(self._device)

        # 0. Sparse offloaded page-fetch path: skip full-layer H2D prefetch completely!
        if use_fused and self._will_use_sparse_offload(layer_idx):
            self._prefetched_in_slot[slot] = None
            if self._d2h_done_events[slot] is not None:
                compute_stream.wait_event(self._d2h_done_events[slot])
            d2h_buf = self._ensure_d2h_slot(slot, 1)
            self._pack_kv_quant(key_states, value_states, d2h_buf[:1])
            self._update_page_index(layer_idx, key_states, old_len)
            pack_ev = torch.cuda.Event()
            pack_ev.record(compute_stream)
            self._d2h_stream.wait_event(pack_ev)
            d2h_bytes = self._token_bytes
            if self.backend == "elastic_pin":
                assert self.pool is not None
                dst_byte_off = self._layer_byte_offset(layer_idx) + old_len * self._token_bytes
                self.pool.copy_from_device_async(
                    dst_byte_off,
                    d2h_bytes,
                    int(d2h_buf.data_ptr()),
                    int(self.pool.d2h_stream_ptr),
                )
            else:
                host_pos = self._host_pos_of[layer_idx]
                with torch.cuda.stream(self._d2h_stream):
                    self._pageable_host[host_pos, old_len:total_len].copy_(d2h_buf[:1], non_blocking=False)
            self.d2h_bytes += d2h_bytes
            done_ev = torch.cuda.Event()
            done_ev.record(self._d2h_stream)
            self._d2h_done_events[slot] = done_ev
            self._layer_d2h_events[layer_idx] = done_ev
            layer._seq_len = total_len
            num_off = len(self._offloaded_layer_ids)
            if num_off > 1:
                next_lidx = self._offloaded_layer_ids[(pos + 1) % num_off]
                if not self._will_use_sparse_offload(next_lidx):
                    self._schedule_prefetch_after(layer_idx)
            return _FusedInt8KVHandle(
                self, layer_idx, d2h_buf[:1], total_len, slot=None, is_sparse_offload=True
            ), None

        # 1. Obtain previous history [0 : old_len] into raw_slots[slot]
        if old_len > 0:
            if self._prefetched_in_slot[slot] == (layer_idx, old_len):
                self.prefetch_hits += 1
            else:
                self.prefetch_misses += 1
                self._issue_h2d_layer(layer_idx, slot)
            assert self._h2d_done_events[slot] is not None
            compute_stream.wait_event(self._h2d_done_events[slot])
            # Consume prefetch tag so stale state is never reused
            self._prefetched_in_slot[slot] = None

        # 2a. Zero-unpack fused INT8 decode path for offloaded layers
        if use_fused:
            if old_len > 0:
                raw_buf = self._raw_slots[slot]
                assert raw_buf is not None
                if raw_buf.shape[0] < total_len:
                    # Fallback safety if raw_buf lacked +1 headroom
                    new_cap = min(self.max_seq_len, _align_up(total_len, self.gpu_chunk_tokens))
                    grown = torch.empty((new_cap, self._token_bytes), dtype=torch.uint8, device=self._device)
                    grown[:old_len].copy_(raw_buf[:old_len])
                    self._raw_slots[slot] = grown
                    raw_buf = grown
            else:
                raw_buf = self._ensure_raw_slot(slot, total_len)

            # Pack the 1 appended token directly into raw_buf[old_len:total_len]
            self._pack_kv_quant(key_states, value_states, raw_buf[old_len:total_len])
            self._update_page_index(layer_idx, key_states, old_len)

            # Schedule incremental D2H write for ONLY the 1 appended token via d2h_buf
            if self._d2h_done_events[slot] is not None:
                compute_stream.wait_event(self._d2h_done_events[slot])
            d2h_buf = self._ensure_d2h_slot(slot, 1)
            d2h_buf[:1].copy_(raw_buf[old_len:total_len])
            pack_ev = torch.cuda.Event()
            pack_ev.record(compute_stream)

            self._d2h_stream.wait_event(pack_ev)
            d2h_bytes = self._token_bytes
            if self.backend == "elastic_pin":
                assert self.pool is not None
                dst_byte_off = self._layer_byte_offset(layer_idx) + old_len * self._token_bytes
                self.pool.copy_from_device_async(
                    dst_byte_off,
                    d2h_bytes,
                    int(d2h_buf.data_ptr()),
                    int(self.pool.d2h_stream_ptr),
                )
            else:
                host_pos = self._host_pos_of[layer_idx]
                with torch.cuda.stream(self._d2h_stream):
                    self._pageable_host[host_pos, old_len:total_len].copy_(d2h_buf[:1], non_blocking=False)
            self.d2h_bytes += d2h_bytes
            done_ev = torch.cuda.Event()
            done_ev.record(self._d2h_stream)
            self._d2h_done_events[slot] = done_ev
            self._layer_d2h_events[layer_idx] = done_ev

            layer._seq_len = total_len
            # Prefetch next layer into opposite slot (1 - slot) unless it uses sparse page fetch
            num_off = len(self._offloaded_layer_ids)
            if num_off > 1 and not self._will_use_sparse_offload(self._offloaded_layer_ids[(pos + 1) % num_off]):
                self._schedule_prefetch_after(layer_idx)
            return _FusedInt8KVHandle(self, layer_idx, raw_buf[:total_len], total_len, slot=slot), None

        # 2. Assemble contiguous [B, H, total_len, D] in active_kv on compute_stream
        active = self._ensure_active_kv(total_len)
        if old_len > 0:
            raw_buf = self._raw_slots[slot]
            assert raw_buf is not None
            if self._is_quantized:
                self._unpack_kv_quant(raw_buf[:old_len], active, dst_offset=0)
            else:
                # raw_buf[:old_len] is [old_len, 2, B, H, D] -> permute to [2, B, H, old_len, D]
                active[:, :, :, :old_len, :].copy_(raw_buf[:old_len].permute(1, 2, 3, 0, 4))
            consume_ev = torch.cuda.Event()
            consume_ev.record(compute_stream)
            self._raw_consume_events[slot] = consume_ev

        active[0, :, :, old_len:total_len, :].copy_(key_states)
        active[1, :, :, old_len:total_len, :].copy_(value_states)

        # 3. Schedule incremental D2H write for ONLY the new_len appended tokens
        if new_len > 0:
            if self._d2h_done_events[slot] is not None:
                compute_stream.wait_event(self._d2h_done_events[slot])
            d2h_buf = self._ensure_d2h_slot(slot, new_len)
            if self._is_quantized:
                self._pack_kv_quant(key_states, value_states, d2h_buf[:new_len])
                self._update_page_index(layer_idx, key_states, old_len)
            else:
                # Pack [B, H, new_len, D] -> [new_len, 2, B, H, D]
                d2h_buf[:new_len, 0].copy_(key_states.permute(2, 0, 1, 3))
                d2h_buf[:new_len, 1].copy_(value_states.permute(2, 0, 1, 3))
            pack_ev = torch.cuda.Event()
            pack_ev.record(compute_stream)

            self._d2h_stream.wait_event(pack_ev)
            d2h_bytes = new_len * self._token_bytes
            if self.backend == "elastic_pin":
                assert self.pool is not None
                dst_byte_off = self._layer_byte_offset(layer_idx) + old_len * self._token_bytes
                self.pool.copy_from_device_async(
                    dst_byte_off,
                    d2h_bytes,
                    int(d2h_buf.data_ptr()),
                    int(self.pool.d2h_stream_ptr),
                )
            else:
                host_pos = self._host_pos_of[layer_idx]
                with torch.cuda.stream(self._d2h_stream):
                    self._pageable_host[host_pos, old_len:total_len].copy_(
                        d2h_buf[:new_len], non_blocking=False
                    )
            self.d2h_bytes += d2h_bytes
            done_ev = torch.cuda.Event()
            done_ev.record(self._d2h_stream)
            self._d2h_done_events[slot] = done_ev
            self._layer_d2h_events[layer_idx] = done_ev

        layer._seq_len = total_len

        # 4. Overlap H2D prefetch for next layer & slab pre-pinning while current attention runs
        num_off = len(self._offloaded_layer_ids)
        if num_off > 1 and not self._will_use_sparse_offload(self._offloaded_layer_ids[(pos + 1) % num_off]):
            self._schedule_prefetch_after(layer_idx)

        k_out = active[0, :, :, :total_len, :]
        v_out = active[1, :, :, :total_len, :]
        return k_out, v_out

    def _crop_layer(self, layer_idx: int, num_remove: int) -> None:
        self.synchronize()
        layer = self.layers[layer_idx]
        layer._seq_len = max(0, layer._seq_len - num_remove)
        # Invalidate any stale prefetched length for this layer
        for slot in (0, 1):
            if self._prefetched_in_slot[slot] is not None and self._prefetched_in_slot[slot][0] == layer_idx:
                self._prefetched_in_slot[slot] = None

    def _reorder_layer(self, layer_idx: int, beam_idx: torch.LongTensor) -> None:
        self.synchronize()
        layer = self.layers[layer_idx]
        seq_len = layer._seq_len
        if seq_len <= 0:
            return
        if layer_idx < self.resident_layers:
            buf = self._resident_bufs[layer_idx]
            idx = beam_idx.to(self._device)
            if self._is_quantized:
                k, v = self.get_layer_kv(layer_idx)
                k = k.index_select(0, idx)
                v = v.index_select(0, idx)
                self._pack_kv_quant(k, v, buf[:seq_len])
            else:
                buf[:, :, :, :seq_len, :] = buf[:, :, :, :seq_len, :].index_select(1, idx)
            return

        # Reorder offloaded layer via GPU roundtrip
        k, v = self.get_layer_kv(layer_idx)
        idx = beam_idx.to(self._device)
        k = k.index_select(0, idx)
        v = v.index_select(0, idx)
        if self._is_quantized:
            packed = torch.empty((seq_len, self._token_bytes), dtype=torch.uint8, device=self._device)
            self._pack_kv_quant(k, v, packed)
        else:
            packed = torch.empty(
                (seq_len, 2, self._batch_size, self._num_kv_heads, self._head_dim),
                dtype=self._dtype,
                device=self._device,
            )
            packed[:, 0].copy_(k.permute(2, 0, 1, 3))
            packed[:, 1].copy_(v.permute(2, 0, 1, 3))
        torch.cuda.current_stream(self._device).synchronize()
        if self.backend == "elastic_pin":
            assert self.pool is not None
            self.pool.copy_from_device_async(
                self._layer_byte_offset(layer_idx),
                seq_len * self._token_bytes,
                int(packed.data_ptr()),
                int(self.pool.d2h_stream_ptr),
            )
            self._d2h_stream.synchronize()
        else:
            host_pos = self._host_pos_of[layer_idx]
            self._pageable_host[host_pos, :seq_len].copy_(packed.cpu())
        for slot in (0, 1):
            if self._prefetched_in_slot[slot] is not None and self._prefetched_in_slot[slot][0] == layer_idx:
                self._prefetched_in_slot[slot] = None

    def get_layer_kv(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Materialize a standalone copy of (K, V) [B, H, S, D] on GPU for inspection/testing."""
        self.synchronize()
        layer = self.layers[layer_idx]
        seq_len = layer._seq_len
        if not self._allocated or seq_len == 0:
            empty = torch.empty(0, device=self._device or "cpu")
            return empty, empty
        if layer_idx < self.resident_layers:
            buf = self._resident_bufs[layer_idx]
            if self._is_quantized:
                out_kv = torch.empty(
                    (2, self._batch_size, self._num_kv_heads, seq_len, self._head_dim),
                    dtype=self._dtype,
                    device=self._device,
                )
                self._unpack_kv_quant(buf[:seq_len], out_kv, dst_offset=0)
                return out_kv[0], out_kv[1]
            return (
                buf[0, :, :, :seq_len, :].clone(),
                buf[1, :, :, :seq_len, :].clone(),
            )
        if self._is_quantized:
            tmp = torch.empty((seq_len, self._token_bytes), dtype=torch.uint8, device=self._device)
        else:
            tmp = torch.empty(
                (seq_len, 2, self._batch_size, self._num_kv_heads, self._head_dim),
                dtype=self._dtype,
                device=self._device,
            )
        alloc_ev = torch.cuda.Event()
        alloc_ev.record(torch.cuda.current_stream(self._device))
        self._h2d_stream.wait_event(alloc_ev)
        if self.backend == "elastic_pin":
            assert self.pool is not None
            self.pool.copy_to_device_async(
                self._layer_byte_offset(layer_idx),
                seq_len * self._token_bytes,
                int(tmp.data_ptr()),
                int(self.pool.h2d_stream_ptr),
            )
            self._h2d_stream.synchronize()
            self.pool.poll_events()
        else:
            host_pos = self._host_pos_of[layer_idx]
            tmp.copy_(self._pageable_host[host_pos, :seq_len])
        if self._is_quantized:
            out_kv = torch.empty(
                (2, self._batch_size, self._num_kv_heads, seq_len, self._head_dim),
                dtype=self._dtype,
                device=self._device,
            )
            self._unpack_kv_quant(tmp, out_kv, dst_offset=0)
            return out_kv[0], out_kv[1]
        return (
            tmp[:, 0].permute(1, 2, 0, 3).contiguous(),
            tmp[:, 1].permute(1, 2, 0, 3).contiguous(),
        )

    def release_prefill_scratch(
        self,
        *,
        model: Any = None,
        moe_cache: Any = None,
        empty_cache: bool = True,
    ) -> None:
        """Free prefill-only FP16 KV active scratch, oversized D2H buffers, and NF4/AWQ scratch."""
        self.synchronize()
        self._active_kv = None
        # Shrink oversized prefill D2H staging buffers so decode allocates tiny 64-tok buffers
        for slot in (0, 1):
            b = self._d2h_slots[slot]
            if b is not None and b.shape[0] > 64:
                self._d2h_slots[slot] = None
                self._d2h_done_events[slot] = None
        if moe_cache is not None and hasattr(moe_cache, "release_prefill_scratch"):
            moe_cache.release_prefill_scratch()
        if model is not None and hasattr(model, "modules"):
            for mod in model.modules():
                sh = getattr(mod, "_scratch_holder", None)
                if isinstance(sh, list) and len(sh) > 0:
                    sh[0] = None
        if empty_cache and self._device is not None and self._device.type == "cuda":
            torch.cuda.empty_cache()

    def promote_resident_layers(
        self,
        *,
        max_layers: Optional[int] = None,
        headroom_mb: float = 160.0,
        target_capacity: Optional[int] = None,
        model: Any = None,
        moe_cache: Any = None,
        reclaim_promoted_host: bool = True,
    ) -> int:
        """Dynamically promote offloaded KV layers into GPU-resident slots after prefill.

        Reclaims prefill scratch and allocator fragmentation first. If all remaining offloaded
        layers fit once double-buffered H2D staging slots are also freed, releases those slots
        first so the cache can achieve 100% full GPU residency with zero workspace overhead.

        Returns the number of layers promoted in this call.
        """
        if not self._allocated or not self._offloaded_layer_ids:
            return 0
        if self._device is None or self._device.type != "cuda":
            return 0

        self.release_prefill_scratch(model=model, moe_cache=moe_cache, empty_cache=True)

        rem_ids = list(self._offloaded_layer_ids)
        rem_count = len(rem_ids)
        cap = self.max_seq_len if target_capacity is None else min(self.max_seq_len, max(1, int(target_capacity)))
        max_seq_now = max((self.layers[l]. _seq_len for l in rem_ids), default=0)
        cap = max(cap, max_seq_now)
        layer_bytes = cap * self._token_bytes

        # Invalidate any pending prefetch state before modifying resident/offloaded split
        self._prefetched_in_slot = [None, None]
        self._h2d_done_events = [None, None]
        self._raw_consume_events = [None, None]
        self._d2h_done_events = [None, None]
        self._layer_d2h_events.clear()

        # Calculate live free VRAM + reclaimable offloaded staging workspace if promoting ALL layers
        torch.cuda.synchronize(self._device)
        free_bytes, _ = torch.cuda.mem_get_info(self._device)
        headroom_bytes = int(max(0.0, float(headroom_mb)) * 1024 * 1024)
        avail_bytes = max(0, free_bytes - headroom_bytes)

        ws_reclaim_bytes = 0
        for b in self._raw_slots:
            if b is not None:
                ws_reclaim_bytes += b.numel() * b.element_size()
        for b in self._d2h_slots:
            if b is not None:
                ws_reclaim_bytes += b.numel() * b.element_size()

        want_all = (max_layers is None or int(max_layers) >= rem_count)
        promote_all = False
        if want_all and self._is_quantized and (avail_bytes + ws_reclaim_bytes) >= rem_count * layer_bytes:
            promote_all = True
            target_promote = rem_count
            # Release offloaded staging buffers first to unlock full-residency VRAM!
            self._raw_slots = [None, None]
            self._d2h_slots = [None, None]
            torch.cuda.empty_cache()
        else:
            fit_count = avail_bytes // max(layer_bytes, 1)
            if max_layers is not None:
                target_promote = min(rem_count, max(0, int(max_layers)), fit_count)
            else:
                target_promote = min(rem_count, fit_count)
            # If promoting all remaining layers (non-quantized or already fits), allow full promotion
            if target_promote == rem_count:
                promote_all = True

        if target_promote <= 0:
            return 0

        promoted = 0
        for lidx in rem_ids[:target_promote]:
            seq_len = self.layers[lidx]._seq_len
            try:
                if self._is_quantized:
                    buf = torch.empty((cap, self._token_bytes), dtype=torch.uint8, device=self._device)
                    if seq_len > 0:
                        alloc_ev = torch.cuda.Event()
                        alloc_ev.record(torch.cuda.current_stream(self._device))
                        self._h2d_stream.wait_event(alloc_ev)
                        if self.backend == "elastic_pin":
                            assert self.pool is not None
                            self.pool.copy_to_device_async(
                                self._layer_byte_offset(lidx),
                                seq_len * self._token_bytes,
                                int(buf.data_ptr()),
                                int(self.pool.h2d_stream_ptr),
                            )
                            self._h2d_stream.synchronize()
                            self.pool.poll_events()
                        else:
                            host_pos = self._host_pos_of[lidx]
                            buf[:seq_len].copy_(self._pageable_host[host_pos, :seq_len])
                else:
                    buf = torch.empty(
                        (2, self._batch_size, self._num_kv_heads, cap, self._head_dim),
                        dtype=self._dtype,
                        device=self._device,
                    )
                    if seq_len > 0:
                        k_tmp, v_tmp = self.get_layer_kv(lidx)
                        buf[0, :, :, :seq_len, :].copy_(k_tmp)
                        buf[1, :, :, :seq_len, :].copy_(v_tmp)
                        del k_tmp, v_tmp
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                break

            self._resident_bufs[lidx] = buf
            self.resident_layers += 1
            promoted += 1

        self._offloaded_layer_ids = list(range(self.resident_layers, self.num_layers))
        self._offload_pos_of = {
            lidx: pos for pos, lidx in enumerate(self._offloaded_layer_ids)
        }

        if not self._offloaded_layer_ids:
            self._raw_slots = [None, None]
            self._d2h_slots = [None, None]
            self._sparse_compact_buf = None
            self._sparse_compact_use_ev = None
            if reclaim_promoted_host and self.pool is not None:
                self.pool.reclaim_now(self.pool.num_slabs)
            torch.cuda.empty_cache()
        elif promote_all and self._offloaded_layer_ids:
            # Stopped early due to OOM after releasing staging slots; _ensure_raw_slot will lazily rebuild
            torch.cuda.empty_cache()

        return promoted

    def synchronize(self) -> None:
        """Wait for all pending H2D and D2H KV transfers to complete."""
        if not self._allocated:
            return
        if self._h2d_stream is not None:
            self._h2d_stream.synchronize()
        if self._d2h_stream is not None:
            self._d2h_stream.synchronize()
        if self.pool is not None:
            self.pool.poll_events()

    def reclaim_now(self, max_slabs: Optional[int] = None) -> int:
        """Synchronize DMA and trigger lossless MADV_PAGEOUT reclaim on host slabs."""
        self.synchronize()
        if self.pool is None:
            return 0
        count = self.pool.num_slabs if max_slabs is None else int(max_slabs)
        return self.pool.reclaim_now(count)

    def reset(self) -> None:
        """Reset sequence lengths to 0 while keeping allocated backing pool/buffers."""
        self.synchronize()
        for layer in self.layers:
            layer.reset()
        self._prefetched_in_slot = [None, None]
        self._h2d_done_events = [None, None]
        self._raw_consume_events = [None, None]
        self._d2h_done_events = [None, None]
        self._layer_d2h_events.clear()

    def gpu_workspace_bytes(self) -> int:
        total = 0
        for b in self._resident_bufs.values():
            total += b.numel() * b.element_size()
        if self._active_kv is not None:
            total += self._active_kv.numel() * self._active_kv.element_size()
        if self._flash_ws is not None:
            total += self._flash_ws.numel() * self._flash_ws.element_size()
        for b in self._raw_slots:
            if b is not None:
                total += b.numel() * b.element_size()
        for b in self._d2h_slots:
            if b is not None:
                total += b.numel() * b.element_size()
        for b in self._page_minmax_i8.values():
            total += b.numel() * b.element_size()
        for b in self._page_scales_f16.values():
            total += b.numel() * b.element_size()
        if self._quest_scores_f32 is not None:
            total += self._quest_scores_f32.numel() * self._quest_scores_f32.element_size()
        if self._sparse_compact_buf is not None:
            total += self._sparse_compact_buf.numel() * self._sparse_compact_buf.element_size()
        return total

    def pool_stats(self) -> Optional[PoolStats]:
        if self.pool is None:
            return None
        self.pool.poll_events()
        return self.pool.stats()

    def stats(self) -> Dict[str, Any]:
        seq_len = self.get_seq_length(0) if self.num_layers > 0 else 0
        active_kv_bytes = sum(l._seq_len * self._token_bytes for l in self.layers) if self._allocated else 0
        cap_kv_bytes = (
            self.num_layers * self.max_seq_len * self._token_bytes if self._allocated else 0
        )
        total_pref = self.prefetch_hits + self.prefetch_misses
        out: Dict[str, Any] = {
            "backend": self.backend,
            "kv_quant": self.kv_quant,
            "kv_group_size": self.kv_group_size if self.kv_quant == "int4" else None,
            "fused_decode": self.fused_decode,
            "fused_decode_calls": self.fused_decode_calls,
            "sparse_decode": self.sparse_decode,
            "sparse_decode_calls": self.sparse_decode_calls,
            "sparse_offload_fetches": self.sparse_offload_fetches,
            "sparse_offload_avg_pages_ratio": (
                (self.sparse_offload_pages_fetched / self.sparse_offload_pages_total)
                if self.sparse_offload_pages_total > 0
                else 0.0
            ),
            "kv_page_size": self.kv_page_size,
            "sparse_top_k_pages": self.sparse_top_k_pages,
            "num_layers": self.num_layers,
            "resident_layers": self.resident_layers,
            "offloaded_layers": len(self._offloaded_layer_ids),
            "seq_len": seq_len,
            "max_seq_len": self.max_seq_len,
            "kv_active_mb": active_kv_bytes / (1024.0 ** 2),
            "kv_capacity_mb": cap_kv_bytes / (1024.0 ** 2),
            "gpu_workspace_mb": self.gpu_workspace_bytes() / (1024.0 ** 2),
            "h2d_mb": self.h2d_bytes / (1024.0 ** 2),
            "d2h_mb": self.d2h_bytes / (1024.0 ** 2),
            "prefetch_hits": self.prefetch_hits,
            "prefetch_misses": self.prefetch_misses,
            "prefetch_hit_rate_pct": (100.0 * self.prefetch_hits / total_pref) if total_pref > 0 else 0.0,
        }
        st = self.pool_stats()
        if st is not None:
            out["pool"] = {
                "cache_hits": st.cache_hits,
                "demand_pins": st.demand_pins,
                "bg_prepins": st.bg_prepins,
                "bg_swap_prepins": st.bg_swap_prepins,
                "bg_reclaims": st.bg_reclaims,
                "dma_leases": st.dma_leases,
                "pinned_slabs": st.pinned_slabs,
                "pinned_mb": st.pinned_slabs * (self._slab_size_bytes / (1024.0 ** 2)),
                "reclaimed_slabs": st.reclaimed_slabs,
                "total_slabs": self.pool.num_slabs if self.pool else 0,
            }
        return out

    def close(self) -> None:
        self.synchronize()
        self._resident_bufs.clear()
        self._raw_slots = [None, None]
        self._d2h_slots = [None, None]
        self._active_kv = None
        self._pageable_host = None
        self._clear_page_index()
        if self.pool is not None:
            self.pool.close()
            self.pool = None
        self._allocated = False

    def __enter__(self) -> "ElasticKVCache":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def prefill_chunked(
    model: Any,
    input_ids: torch.Tensor,
    cache: Any,
    *,
    chunk_size: int = 512,
    attention_mask: Optional[torch.Tensor] = None,
) -> Any:
    """Memory-bounded chunked prefill that skips lm_head on intermediate chunks.

    Avoids materializing full-sequence [B, S, vocab_size] logits (which alone exceeds
    590 MiB at S=2048 on Qwen's 152K vocabulary) and passes `logits_to_keep=1` on the
    final chunk so only the next-token logits are computed.
    """
    seq_len = int(input_ids.shape[1])
    if seq_len <= 0:
        raise ValueError("input_ids must be non-empty")
    eff_chunk = max(1, int(chunk_size))
    base_model = getattr(model, "model", None)

    if seq_len <= eff_chunk:
        kwargs: Dict[str, Any] = {"input_ids": input_ids, "cache": cache, "use_cache": True, "logits_to_keep": 1}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        return model(**kwargs)

    out = None
    for start in range(0, seq_len, eff_chunk):
        end = min(start + eff_chunk, seq_len)
        chunk_ids = input_ids[:, start:end]
        mask_slice = attention_mask[:, :end] if attention_mask is not None else None
        if end < seq_len and base_model is not None:
            kw_mid: Dict[str, Any] = {"input_ids": chunk_ids, "cache": cache, "use_cache": True}
            if mask_slice is not None:
                kw_mid["attention_mask"] = mask_slice
            _ = base_model(**kw_mid)
        else:
            kw_last: Dict[str, Any] = {
                "input_ids": chunk_ids,
                "cache": cache,
                "use_cache": True,
                "logits_to_keep": 1,
            }
            if mask_slice is not None:
                kw_last["attention_mask"] = mask_slice
            out = model(**kw_last)
    if isinstance(cache, ElasticKVCache) and cache.fused_decode:
        cache.release_prefill_scratch(model=model, empty_cache=True)
    return out


def rebalance_moe_kv(
    moe_cache: Any,
    kv_cache: "ElasticKVCache",
    *,
    model: Any = None,
    min_moe_slots: int = 256,
    headroom_mb: float = 180.0,
    target_kv_resident: Optional[int] = None,
    preserve_hot_experts: bool = True,
) -> Dict[str, Any]:
    """Dynamically rebalance VRAM between MoE Tier-1 expert slots and ElasticKVCache after prefill.

    At long contexts (16K-32K+), each offloaded KV layer consumes tens of MiB/token of PCIe
    bandwidth while cold LFU MoE slots contribute negligible hit rate. Borrowing cold MoE
    slots to promote KV layers into GPU residency delivers >10x PCIe bandwidth ROI and can
    achieve 100% resident INT4 KV on 6 GiB GPUs.
    """
    import time

    t0 = time.perf_counter()
    before_res = int(kv_cache.resident_layers)
    before_slots = int(moe_cache.num_vram_slots)

    if not kv_cache._allocated or not kv_cache._offloaded_layer_ids:
        return {
            "before_resident": before_res,
            "after_resident": before_res,
            "promoted_layers": 0,
            "before_moe_slots": before_slots,
            "after_moe_slots": before_slots,
            "borrowed_moe_slots": 0,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # Step 1: Defragment & free all prefill-only scratch buffers first
    kv_cache.release_prefill_scratch(model=model, moe_cache=moe_cache, empty_cache=True)

    dev = kv_cache._device
    if dev is None or dev.type != "cuda":
        return {
            "before_resident": before_res,
            "after_resident": before_res,
            "promoted_layers": 0,
            "before_moe_slots": before_slots,
            "after_moe_slots": before_slots,
            "borrowed_moe_slots": 0,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    rem_layers = len(kv_cache._offloaded_layer_ids)
    desired_promote = rem_layers if target_kv_resident is None else max(0, min(rem_layers, int(target_kv_resident) - before_res))
    if desired_promote <= 0:
        return {
            "before_resident": before_res,
            "after_resident": before_res,
            "promoted_layers": 0,
            "before_moe_slots": before_slots,
            "after_moe_slots": before_slots,
            "borrowed_moe_slots": 0,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    layer_bytes = kv_cache.max_seq_len * kv_cache._token_bytes
    ws_reclaim_bytes = 0
    for b in kv_cache._raw_slots:
        if b is not None:
            ws_reclaim_bytes += b.numel() * b.element_size()
    for b in kv_cache._d2h_slots:
        if b is not None:
            ws_reclaim_bytes += b.numel() * b.element_size()

    torch.cuda.synchronize(dev)
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    headroom_bytes = int(max(0.0, float(headroom_mb)) * 1024 * 1024)
    avail_bytes = max(0, free_bytes - headroom_bytes)

    raw_expert_bytes = int(moe_cache.manifest.raw_expert_bytes)
    floor_slots = max(16, min(before_slots, int(min_moe_slots)))
    max_borrow_slots = max(0, before_slots - floor_slots)
    max_borrow_bytes = max_borrow_slots * raw_expert_bytes

    # Determine integer number of KV layers achievable (and exact MoE slots needed, zero waste)
    want_full = (desired_promote == rem_layers) and kv_cache._is_quantized
    full_net_bytes = max(0, rem_layers * layer_bytes - ws_reclaim_bytes)
    # Small 16 MiB alignment buffer so CUDA allocator rounding never falls 1 layer short
    align_pad = 16 * 1024 * 1024

    slots_to_borrow = 0
    plan_promote = desired_promote
    if want_full and (avail_bytes + max_borrow_bytes) >= (full_net_bytes + align_pad):
        shortfall = max(0, full_net_bytes + align_pad - avail_bytes)
        slots_to_borrow = min(max_borrow_slots, (shortfall + raw_expert_bytes - 1) // raw_expert_bytes)
        plan_promote = rem_layers
    else:
        max_total_avail = avail_bytes + max_borrow_bytes
        plan_promote = min(desired_promote, max_total_avail // max(layer_bytes, 1))
        if plan_promote > 0:
            needed_bytes = plan_promote * layer_bytes + align_pad
            shortfall = max(0, needed_bytes - avail_bytes)
            slots_to_borrow = min(max_borrow_slots, (shortfall + raw_expert_bytes - 1) // raw_expert_bytes)

    if slots_to_borrow > 0:
        moe_cache.resize_vram_slots(
            before_slots - slots_to_borrow,
            preserve_hot=preserve_hot_experts,
            empty_cache=True,
        )

    promoted = kv_cache.promote_resident_layers(
        max_layers=plan_promote,
        headroom_mb=headroom_mb,
        model=model,
        moe_cache=moe_cache,
    )

    return {
        "before_resident": before_res,
        "after_resident": int(kv_cache.resident_layers),
        "promoted_layers": int(promoted),
        "before_moe_slots": before_slots,
        "after_moe_slots": int(moe_cache.num_vram_slots),
        "borrowed_moe_slots": before_slots - int(moe_cache.num_vram_slots),
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }
