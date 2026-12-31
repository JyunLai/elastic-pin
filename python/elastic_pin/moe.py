"""3-Tier MoE Expert Slab Cache with LFU-Decay & Non-blocking Hybrid GPU/CPU Execution."""

from __future__ import annotations

import concurrent.futures
import ctypes
import glob
import hashlib
import heapq
import json
import time
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._native import ElasticPinPool, PoolStats, detect_hardware
from .calibrate import HardwareCalibration, MoEAutoPolicy, calibrate_hardware
from .dispatch import detect_arch_profile
from .quant4 import (
    ElasticNF4Linear,
    ElasticNF4SwiGLUMLP,
    has_native_nf4_cuda_kernels,
    nf4_moe_fused_swiglu_host,
    HAS_TRITON as HAS_NF4_TRITON,
    dequantize_nf4_ref,
    nf4_gemv,
    nf4_linear_dequant,
    nf4_moe_fused_swiglu,
    quantize_nf4_groupwise,
)
from .codecs.awq import (
    HAS_TRITON as HAS_AWQ_TRITON,
    ElasticAWQLinear,
    awq_gemv,
    awq_linear_dequant,
    awq_moe_fused_swiglu,
    dequantize_awq_ref,
)
from .moe_arch import (
    MoEArchSpec,
    detect_moe_arch,
    extract_expert_awq_tensors,
    extract_expert_dense_tensors,
    get_layer_mlp_module,
    is_expert_weight_key,
    remap_non_expert_key,
)


def _is_silu_fn(act_fn: Callable) -> bool:
    if act_fn is F.silu or isinstance(act_fn, nn.SiLU):
        return True
    return "silu" in type(act_fn).__name__.lower() or "silu" in getattr(act_fn, "__name__", "").lower()

SLAB_SIZE_BYTES = 2 * 1024 * 1024  # 2 MiB THP slab boundary


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _dtype_to_str(dtype: torch.dtype) -> str:
    mapping = {
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
        torch.float32: "float32",
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported MoE expert dtype: {dtype}")
    return mapping[dtype]


def _str_to_dtype(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported MoE expert dtype string: {name}")
    return mapping[name]


@dataclass(frozen=True)
class ExpertRecord:
    layer_idx: int
    expert_idx: int
    byte_offset: int
    raw_bytes: int
    aligned_bytes: int
    gate_up_bytes: int
    down_bytes: int


@dataclass
class MoEManifest:
    num_layers: int
    num_experts: int
    hidden_dim: int
    intermediate_dim: int
    dtype: str
    slab_align_bytes: int
    gate_up_bytes: int
    down_bytes: int
    raw_expert_bytes: int
    aligned_expert_bytes: int
    total_file_bytes: int
    quant: str = "none"  # "none" | "nf4" | "awq"
    group_size: int = 64
    gate_up_scales_bytes: int = 0
    down_scales_bytes: int = 0
    gate_up_zeros_bytes: int = 0
    down_zeros_bytes: int = 0
    model_type: str = ""
    moe_layer_indices: Optional[Tuple[int, ...]] = None

    def expert_offset(self, layer_idx: int, expert_idx: int) -> int:
        linear_idx = layer_idx * self.num_experts + expert_idx
        return linear_idx * self.aligned_expert_bytes

    def to_dict(self) -> dict:
        if self.quant == "awq" or self.moe_layer_indices is not None:
            fmt = "elastic_pin_moe_v3"
        elif self.quant != "none":
            fmt = "elastic_pin_moe_v2"
        else:
            fmt = "elastic_pin_moe_v1"
        d = {
            "format": fmt,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "hidden_dim": self.hidden_dim,
            "intermediate_dim": self.intermediate_dim,
            "dtype": self.dtype,
            "quant": self.quant,
            "group_size": self.group_size,
            "slab_align_bytes": self.slab_align_bytes,
            "gate_up_bytes": self.gate_up_bytes,
            "gate_up_zeros_bytes": self.gate_up_zeros_bytes,
            "gate_up_scales_bytes": self.gate_up_scales_bytes,
            "down_bytes": self.down_bytes,
            "down_zeros_bytes": self.down_zeros_bytes,
            "down_scales_bytes": self.down_scales_bytes,
            "raw_expert_bytes": self.raw_expert_bytes,
            "aligned_expert_bytes": self.aligned_expert_bytes,
            "total_file_bytes": self.total_file_bytes,
        }
        if self.model_type:
            d["model_type"] = self.model_type
        if self.moe_layer_indices is not None:
            d["moe_layer_indices"] = list(self.moe_layer_indices)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "MoEManifest":
        mli = d.get("moe_layer_indices", None)
        return cls(
            num_layers=int(d["num_layers"]),
            num_experts=int(d["num_experts"]),
            hidden_dim=int(d["hidden_dim"]),
            intermediate_dim=int(d["intermediate_dim"]),
            dtype=str(d["dtype"]),
            slab_align_bytes=int(d["slab_align_bytes"]),
            gate_up_bytes=int(d["gate_up_bytes"]),
            down_bytes=int(d["down_bytes"]),
            raw_expert_bytes=int(d["raw_expert_bytes"]),
            aligned_expert_bytes=int(d["aligned_expert_bytes"]),
            total_file_bytes=int(d["total_file_bytes"]),
            quant=str(d.get("quant", "none")),
            group_size=int(d.get("group_size", 64)),
            gate_up_scales_bytes=int(d.get("gate_up_scales_bytes", 0)),
            down_scales_bytes=int(d.get("down_scales_bytes", 0)),
            gate_up_zeros_bytes=int(d.get("gate_up_zeros_bytes", 0)),
            down_zeros_bytes=int(d.get("down_zeros_bytes", 0)),
            model_type=str(d.get("model_type", "")),
            moe_layer_indices=tuple(int(x) for x in mli) if mli is not None else None,
        )


@dataclass
class MoECacheStats:
    tier1_vram_hits: int = 0
    tier2_pinned_dma_hits: int = 0
    tier2_blocking_dma_fallbacks: int = 0
    tier3_cpu_fallbacks: int = 0
    vram_evictions: int = 0
    total_expert_calls: int = 0
    vram_slots_used: int = 0
    vram_slots_total: int = 0
    pool_stats: Optional[PoolStats] = None

    @property
    def tier1_hit_rate(self) -> float:
        return self.tier1_vram_hits / self.total_expert_calls if self.total_expert_calls else 0.0

    @property
    def nonblocking_rate(self) -> float:
        nonblocking = self.tier1_vram_hits + self.tier2_pinned_dma_hits + self.tier3_cpu_fallbacks
        return nonblocking / self.total_expert_calls if self.total_expert_calls else 0.0


def _build_manifest(
    *,
    num_layers: int,
    num_experts: int,
    hidden_dim: int,
    intermediate_dim: int,
    dtype: torch.dtype,
    quant: str = "none",
    group_size: int = 64,
    slab_align_bytes: int = SLAB_SIZE_BYTES,
    model_type: str = "",
    moe_layer_indices: Optional[Sequence[int]] = None,
) -> MoEManifest:
    quant_mode = quant.lower()
    if quant_mode not in ("none", "nf4", "awq"):
        raise ValueError(f"Unsupported MoE quant mode: {quant!r} (expected 'none', 'nf4', or 'awq')")

    gate_up_zeros_bytes = 0
    down_zeros_bytes = 0
    if quant_mode == "nf4":
        if hidden_dim % group_size != 0 or intermediate_dim % group_size != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} and intermediate_dim={intermediate_dim} must be divisible by group_size={group_size}"
            )
        gate_up_bytes = 2 * intermediate_dim * (hidden_dim // 2)  # uint8 packed 4-bit
        gate_up_scales_bytes = 2 * intermediate_dim * (hidden_dim // group_size) * 2  # fp16 scales
        down_bytes = hidden_dim * (intermediate_dim // 2)
        down_scales_bytes = hidden_dim * (intermediate_dim // group_size) * 2
        raw_bytes = gate_up_bytes + gate_up_scales_bytes + down_bytes + down_scales_bytes
    elif quant_mode == "awq":
        if hidden_dim % group_size != 0 or intermediate_dim % group_size != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} and intermediate_dim={intermediate_dim} must be divisible by AWQ group_size={group_size}"
            )
        if hidden_dim % 8 != 0 or intermediate_dim % 8 != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} and intermediate_dim={intermediate_dim} must be divisible by 8 for AWQ"
            )
        # AutoAWQ GEMM: gate_up merged along N=[2*I], K=H; down has K=I, N=H
        gate_up_bytes = hidden_dim * ((2 * intermediate_dim) // 8) * 4  # int32 qweight
        gate_up_zeros_bytes = (hidden_dim // group_size) * ((2 * intermediate_dim) // 8) * 4  # int32 qzeros
        gate_up_scales_bytes = (hidden_dim // group_size) * (2 * intermediate_dim) * 2  # fp16 scales
        down_bytes = intermediate_dim * (hidden_dim // 8) * 4  # int32 qweight
        down_zeros_bytes = (intermediate_dim // group_size) * (hidden_dim // 8) * 4  # int32 qzeros
        down_scales_bytes = (intermediate_dim // group_size) * hidden_dim * 2  # fp16 scales
        raw_bytes = (
            gate_up_bytes + gate_up_zeros_bytes + gate_up_scales_bytes
            + down_bytes + down_zeros_bytes + down_scales_bytes
        )
    else:
        elem_size = torch.empty((), dtype=dtype).element_size()
        gate_up_bytes = 2 * intermediate_dim * hidden_dim * elem_size
        gate_up_scales_bytes = 0
        down_bytes = hidden_dim * intermediate_dim * elem_size
        down_scales_bytes = 0
        raw_bytes = gate_up_bytes + down_bytes

    aligned_bytes = _align_up(raw_bytes, slab_align_bytes)
    total_bytes = num_layers * num_experts * aligned_bytes
    return MoEManifest(
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        dtype=_dtype_to_str(dtype),
        slab_align_bytes=slab_align_bytes,
        gate_up_bytes=gate_up_bytes,
        down_bytes=down_bytes,
        raw_expert_bytes=raw_bytes,
        aligned_expert_bytes=aligned_bytes,
        total_file_bytes=total_bytes,
        quant=quant_mode,
        group_size=group_size,
        gate_up_scales_bytes=gate_up_scales_bytes,
        down_scales_bytes=down_scales_bytes,
        gate_up_zeros_bytes=gate_up_zeros_bytes,
        down_zeros_bytes=down_zeros_bytes,
        model_type=model_type,
        moe_layer_indices=tuple(int(x) for x in moe_layer_indices) if moe_layer_indices is not None else None,
    )


def _write_expert_blob(
    f,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    aligned_bytes: int,
    *,
    quant: str = "none",
    group_size: int = 64,
    quant_device: Optional[torch.device] = None,
) -> None:
    if quant == "nf4":
        qdev = quant_device if quant_device is not None else gate_up.device
        gu_q, gu_s = quantize_nf4_groupwise(gate_up.to(device=qdev), group_size=group_size)
        dn_q, dn_s = quantize_nf4_groupwise(down.to(device=qdev), group_size=group_size)
        chunks = [
            gu_q.cpu().contiguous().view(torch.uint8).numpy().tobytes(),
            gu_s.cpu().contiguous().view(torch.uint8).numpy().tobytes(),
            dn_q.cpu().contiguous().view(torch.uint8).numpy().tobytes(),
            dn_s.cpu().contiguous().view(torch.uint8).numpy().tobytes(),
        ]
        written = 0
        for c in chunks:
            f.write(c)
            written += len(c)
        pad = aligned_bytes - written
        if pad > 0:
            f.write(b"\x00" * pad)
        return

    gu_bytes = gate_up.detach().to(device="cpu").contiguous().view(torch.uint8).numpy().tobytes()
    dn_bytes = down.detach().to(device="cpu").contiguous().view(torch.uint8).numpy().tobytes()
    f.write(gu_bytes)
    f.write(dn_bytes)
    pad = aligned_bytes - (len(gu_bytes) + len(dn_bytes))
    if pad > 0:
        f.write(b"\x00" * pad)


def _write_awq_expert_blob(
    f,
    gu_qw: torch.Tensor,
    gu_qz: torch.Tensor,
    gu_sc: torch.Tensor,
    dn_qw: torch.Tensor,
    dn_qz: torch.Tensor,
    dn_sc: torch.Tensor,
    aligned_bytes: int,
) -> None:
    chunks = [
        gu_qw.detach().to(device="cpu", dtype=torch.int32).contiguous().view(torch.uint8).numpy().tobytes(),
        gu_qz.detach().to(device="cpu", dtype=torch.int32).contiguous().view(torch.uint8).numpy().tobytes(),
        gu_sc.detach().to(device="cpu", dtype=torch.float16).contiguous().view(torch.uint8).numpy().tobytes(),
        dn_qw.detach().to(device="cpu", dtype=torch.int32).contiguous().view(torch.uint8).numpy().tobytes(),
        dn_qz.detach().to(device="cpu", dtype=torch.int32).contiguous().view(torch.uint8).numpy().tobytes(),
        dn_sc.detach().to(device="cpu", dtype=torch.float16).contiguous().view(torch.uint8).numpy().tobytes(),
    ]
    written = 0
    for c in chunks:
        f.write(c)
        written += len(c)
    pad = aligned_bytes - written
    if pad > 0:
        f.write(b"\x00" * pad)


def pack_moe_experts_from_tensors(
    expert_iter: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
    *,
    num_layers: int,
    num_experts: int,
    hidden_dim: int,
    intermediate_dim: int,
    dtype: torch.dtype,
    out_path: str | Path,
    quant: str = "none",
    group_size: int = 64,
    quant_device: Optional[str | torch.device] = None,
    slab_align_bytes: int = SLAB_SIZE_BYTES,
) -> Tuple[Path, MoEManifest]:
    """Pack (layer_idx, expert_idx, gate_up_proj, down_proj) into a 2 MiB slab-aligned .epmoe file."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    manifest = _build_manifest(
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        dtype=dtype,
        quant=quant,
        group_size=group_size,
        slab_align_bytes=slab_align_bytes,
    )
    qdev = (
        torch.device(quant_device)
        if quant_device is not None
        else (torch.device("cuda:0") if (manifest.quant == "nf4" and torch.cuda.is_available()) else torch.device("cpu"))
    )

    tmp_file = out_file.with_suffix(out_file.suffix + ".tmp")
    with open(tmp_file, "wb") as f:
        f.truncate(manifest.total_file_bytes)
        for layer_idx, expert_idx, gate_up, down in expert_iter:
            assert gate_up.shape == (2 * intermediate_dim, hidden_dim), f"Bad gate_up shape: {gate_up.shape}"
            assert down.shape == (hidden_dim, intermediate_dim), f"Bad down shape: {down.shape}"
            gu = gate_up.detach() if manifest.quant == "nf4" else gate_up.detach().to(device="cpu", dtype=dtype).contiguous()
            dn = down.detach() if manifest.quant == "nf4" else down.detach().to(device="cpu", dtype=dtype).contiguous()
            f.seek(manifest.expert_offset(layer_idx, expert_idx))
            _write_expert_blob(
                f, gu, dn, manifest.aligned_expert_bytes,
                quant=manifest.quant, group_size=manifest.group_size, quant_device=qdev,
            )
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp_file, out_file)
    manifest_path = out_file.with_suffix(out_file.suffix + ".json")
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    return out_file, manifest


def pack_olmoe_from_safetensors(
    snapshot_dir: str | Path,
    out_path: str | Path,
    *,
    dtype: torch.dtype = torch.float16,
    quant: str = "none",
    group_size: int = 64,
    quant_device: Optional[str | torch.device] = None,
    force_repack: bool = False,
) -> Tuple[Path, MoEManifest]:
    """Stream-pack OLMoE experts directly from HF safetensors shards without loading full model into RAM."""
    from safetensors import safe_open

    snap = Path(snapshot_dir)
    out_file = Path(out_path)
    manifest_path = out_file.with_suffix(out_file.suffix + ".json")
    quant_mode = quant.lower()

    if not force_repack and out_file.exists() and manifest_path.exists():
        manifest = MoEManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
        if (
            manifest.dtype == _dtype_to_str(dtype)
            and manifest.quant == quant_mode
            and manifest.group_size == group_size
            and out_file.stat().st_size == manifest.total_file_bytes
        ):
            return out_file, manifest

    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_hidden_layers"])
    num_experts = int(cfg.get("num_experts", cfg.get("num_local_experts")))
    hidden_dim = int(cfg["hidden_size"])
    intermediate_dim = int(cfg["intermediate_size"])

    idx_path = snap / "model.safetensors.index.json"
    if idx_path.exists():
        weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = snap / "model.safetensors"
        with safe_open(str(single), framework="pt", device="cpu") as sf:
            weight_map = {k: "model.safetensors" for k in sf.keys()}

    manifest = _build_manifest(
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        dtype=dtype,
        quant=quant_mode,
        group_size=group_size,
        slab_align_bytes=SLAB_SIZE_BYTES,
    )
    qdev = (
        torch.device(quant_device)
        if quant_device is not None
        else (torch.device("cuda:0") if (quant_mode == "nf4" and torch.cuda.is_available()) else torch.device("cpu"))
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_suffix(out_file.suffix + ".tmp")

    # Keep shard handles open lazily (mmap-backed, minimal RAM)
    handles: Dict[str, object] = {}
    try:
        def get_tensor(key: str) -> torch.Tensor:
            shard = weight_map[key]
            if shard not in handles:
                handles[shard] = safe_open(str(snap / shard), framework="pt", device="cpu")
            return handles[shard].get_tensor(key)

        with open(tmp_file, "wb") as f:
            f.truncate(manifest.total_file_bytes)
            for layer_idx in range(num_layers):
                for expert_idx in range(num_experts):
                    prefix = f"model.layers.{layer_idx}.mlp.experts.{expert_idx}"
                    if quant_mode == "nf4":
                        gate = get_tensor(f"{prefix}.gate_proj.weight").to(device=qdev, dtype=torch.float16)
                        up = get_tensor(f"{prefix}.up_proj.weight").to(device=qdev, dtype=torch.float16)
                        down = get_tensor(f"{prefix}.down_proj.weight").to(device=qdev, dtype=torch.float16)
                        gate_up = torch.cat([gate, up], dim=0).contiguous()
                    else:
                        gate = get_tensor(f"{prefix}.gate_proj.weight").to(dtype=dtype)
                        up = get_tensor(f"{prefix}.up_proj.weight").to(dtype=dtype)
                        down = get_tensor(f"{prefix}.down_proj.weight").to(dtype=dtype)
                        gate_up = torch.cat([gate, up], dim=0).contiguous()
                    f.seek(manifest.expert_offset(layer_idx, expert_idx))
                    _write_expert_blob(
                        f, gate_up, down, manifest.aligned_expert_bytes,
                        quant=quant_mode, group_size=group_size, quant_device=qdev,
                    )
            f.flush()
            os.fsync(f.fileno())
    finally:
        handles.clear()
        if qdev.type == "cuda":
            torch.cuda.empty_cache()

    os.replace(tmp_file, out_file)
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    return out_file, manifest


def pack_moe_from_safetensors(
    snapshot_dir: str | Path,
    out_path: str | Path,
    *,
    dtype: torch.dtype = torch.float16,
    quant: str = "auto",
    group_size: Optional[int] = None,
    quant_device: Optional[str | torch.device] = None,
    slab_align_bytes: int = 4096,
    force_repack: bool = False,
) -> Tuple[Path, MoEManifest, MoEArchSpec]:
    """Architecture-agnostic stream-packer for HF MoE checkpoints (OLMoE, Qwen2/3-MoE, Mixtral).

    Supports FP16/BF16, on-the-fly NF4 quantization, and zero-repack AutoAWQ GEMM streaming,
    with tight 4 KiB default alignment to avoid 2 MiB padding bloat on large MoEs.
    """
    from safetensors import safe_open

    snap = Path(snapshot_dir)
    out_file = Path(out_path)
    manifest_path = out_file.with_suffix(out_file.suffix + ".json")

    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    idx_path = snap / "model.safetensors.index.json"
    if idx_path.exists():
        weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = snap / "model.safetensors"
        with safe_open(str(single), framework="pt", device="cpu") as sf:
            weight_map = {k: "model.safetensors" for k in sf.keys()}
    weight_keys = set(weight_map.keys())
    spec = detect_moe_arch(cfg, weight_keys=weight_keys)

    q_req = quant.lower()
    if q_req == "auto":
        quant_mode = "awq" if spec.is_awq_checkpoint else "none"
    else:
        quant_mode = q_req

    if spec.is_awq_checkpoint and quant_mode != "awq":
        raise ValueError(
            f"Checkpoint is pre-quantized AutoAWQ; cannot pack with quant={quant!r} (use 'auto' or 'awq')"
        )
    if (not spec.is_awq_checkpoint) and quant_mode == "awq":
        raise ValueError(
            "quant='awq' requires a pre-quantized AutoAWQ GEMM checkpoint (quantization_config.quant_method == 'awq')"
        )

    eff_gs = (
        int(group_size)
        if group_size is not None
        else (spec.awq_group_size if quant_mode == "awq" else 64)
    )

    if not force_repack and out_file.exists() and manifest_path.exists():
        manifest = MoEManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
        if (
            manifest.dtype == _dtype_to_str(dtype)
            and manifest.quant == quant_mode
            and manifest.group_size == eff_gs
            and manifest.slab_align_bytes == slab_align_bytes
            and manifest.num_layers == spec.num_moe_layers
            and manifest.num_experts == spec.num_experts
            and out_file.stat().st_size == manifest.total_file_bytes
        ):
            return out_file, manifest, spec

    manifest = _build_manifest(
        num_layers=spec.num_moe_layers,
        num_experts=spec.num_experts,
        hidden_dim=spec.hidden_dim,
        intermediate_dim=spec.moe_intermediate_size,
        dtype=dtype,
        quant=quant_mode,
        group_size=eff_gs,
        slab_align_bytes=slab_align_bytes,
        model_type=spec.model_type,
        moe_layer_indices=spec.moe_layer_indices,
    )
    qdev = (
        torch.device(quant_device)
        if quant_device is not None
        else (torch.device("cuda:0") if (quant_mode == "nf4" and torch.cuda.is_available()) else torch.device("cpu"))
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_suffix(out_file.suffix + ".tmp")

    handles: Dict[str, object] = {}
    fused_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    try:
        def get_tensor(key: str) -> torch.Tensor:
            shard = weight_map[key]
            if shard not in handles:
                handles[shard] = safe_open(str(snap / shard), framework="pt", device="cpu")
            return handles[shard].get_tensor(key)

        with open(tmp_file, "wb") as f:
            f.truncate(manifest.total_file_bytes)
            for moe_lidx, model_lidx in enumerate(spec.moe_layer_indices):
                for expert_idx in range(spec.num_experts):
                    f.seek(manifest.expert_offset(moe_lidx, expert_idx))
                    if quant_mode == "awq":
                        gu_qw, gu_qz, gu_sc, dn_qw, dn_qz, dn_sc = extract_expert_awq_tensors(
                            get_tensor, weight_keys, model_lidx, expert_idx
                        )
                        _write_awq_expert_blob(
                            f, gu_qw, gu_qz, gu_sc, dn_qw, dn_qz, dn_sc, manifest.aligned_expert_bytes
                        )
                    elif quant_mode == "nf4":
                        gate_up, down = extract_expert_dense_tensors(
                            get_tensor,
                            weight_keys,
                            model_lidx,
                            expert_idx,
                            dtype=torch.float16,
                            device=qdev,
                            fused_cache=fused_cache,
                        )
                        _write_expert_blob(
                            f, gate_up, down, manifest.aligned_expert_bytes,
                            quant="nf4", group_size=eff_gs, quant_device=qdev,
                        )
                    else:
                        gate_up, down = extract_expert_dense_tensors(
                            get_tensor,
                            weight_keys,
                            model_lidx,
                            expert_idx,
                            dtype=dtype,
                            device=torch.device("cpu"),
                            fused_cache=fused_cache,
                        )
                        _write_expert_blob(
                            f, gate_up, down, manifest.aligned_expert_bytes,
                            quant="none", group_size=eff_gs, quant_device=torch.device("cpu"),
                        )
            f.flush()
            os.fsync(f.fileno())
    finally:
        fused_cache.clear()
        handles.clear()
        if qdev.type == "cuda":
            torch.cuda.empty_cache()

    os.replace(tmp_file, out_file)
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    return out_file, manifest, spec


@dataclass
class _VramSlot:
    slot_id: int
    raw_u8: torch.Tensor
    gate_up_view: torch.Tensor
    down_view: torch.Tensor
    ready_event: torch.cuda.Event
    last_use_event: torch.cuda.Event
    gate_up_scales_view: Optional[torch.Tensor] = None
    down_scales_view: Optional[torch.Tensor] = None
    gate_up_zeros_view: Optional[torch.Tensor] = None
    down_zeros_view: Optional[torch.Tensor] = None
    expert_key: Optional[Tuple[int, int]] = None


class MoEExpertSlabCache:
    """Global 3-Tier MoE Expert Cache (Tier-1 VRAM LFU-Decay, Tier-2 Pinned DMA, Tier-3 CPU)."""

    def __init__(
        self,
        bin_path: str | Path,
        manifest: MoEManifest,
        *,
        device: str | torch.device = "cuda:0",
        num_vram_slots: int = 128,
        eviction_policy: str = "lfu_decay",
        reclaim_wm_mb: float = -1.0,
        safe_wm_mb: float = -1.0,
        min_pinned_slabs: int = 32,
        enable_bg_daemon: bool = True,
        prepin_pace_burst: int = 6,
        prepin_pace_delay_us: int = 200,
        enable_cpu_fallback: bool = True,
        cpu_fallback_max_tokens: int = 4,
        cpu_coexec_cap: int = 0,
        dynamic_coexec: bool = False,
        prepin_min_freq: int = 2,
        cpu_compute_dtype: Optional[torch.dtype] = None,
        cpu_workers: int = 1,
        lfu_decay_interval: Optional[int] = None,
        dma_ref_ms: Optional[float] = None,
        gpu_ref_ms: Optional[float] = None,
        cpu_ref_ms: Optional[float] = None,
    ):
        self.bin_path = Path(bin_path)
        self.manifest = manifest
        self.device = torch.device(device)
        self.device_id = self.device.index if self.device.index is not None else 0
        self.weight_dtype = _str_to_dtype(manifest.dtype)
        self.enable_cpu_fallback = bool(enable_cpu_fallback)
        self.cpu_fallback_max_tokens = int(cpu_fallback_max_tokens)
        self.cpu_coexec_cap = max(0, int(cpu_coexec_cap))
        self.dynamic_coexec = bool(dynamic_coexec)
        self._active_cpu_coexec_cap = self.cpu_coexec_cap
        self.prepin_min_freq = max(1, int(prepin_min_freq))
        self._dma_ref_ms = dma_ref_ms
        self._gpu_ref_ms = gpu_ref_ms if gpu_ref_ms is not None else 0.08
        self._cpu_ref_ms = cpu_ref_ms
        self._ema_cpu_exp_ms: Optional[float] = None
        self._coexec_probe_steps = 0
        # Default CPU fallback compute to native weight dtype (oneDNN/F16C AVX2 runs FP16 GEMV in ~0.22-0.53 ms)
        self.cpu_compute_dtype = cpu_compute_dtype if cpu_compute_dtype is not None else self.weight_dtype
        self.eviction_policy = eviction_policy.lower()
        self.arch = detect_arch_profile(self.device_id)

        self.quant_mode = manifest.quant.lower()
        self.group_size = int(manifest.group_size)
        self._nf4_scratch_holder: List[Optional[torch.Tensor]] = [None]
        self._awq_scratch_holder: List[Optional[torch.Tensor]] = [None]
        total_experts = manifest.num_layers * manifest.num_experts
        self.num_vram_slots = min(max(1, int(num_vram_slots)), total_experts)
        if self.num_vram_slots >= total_experts:
            # All experts fit in VRAM: zero scratch slots needed
            self.num_scratch_slots = 0
            self.num_cache_slots = total_experts
        else:
            self.num_scratch_slots = 4 if self.num_vram_slots >= 32 else (2 if self.num_vram_slots >= 12 else 0)
            self.num_cache_slots = self.num_vram_slots - self.num_scratch_slots
        self.lfu_decay_interval = (
            int(lfu_decay_interval)
            if lfu_decay_interval is not None
            else max(self.num_cache_slots * 16, 1024)
        )

        # Tier-2: C++ ElasticPinPool over the slab-aligned .epmoe file
        self.pool = ElasticPinPool(
            file_path=str(self.bin_path),
            device_id=self.device_id,
            reclaim_wm_mb=reclaim_wm_mb,
            safe_wm_mb=safe_wm_mb,
            min_pinned_slabs=min_pinned_slabs,
            enable_bg_daemon=enable_bg_daemon,
            prepin_pace_burst=prepin_pace_burst,
            prepin_pace_delay_us=prepin_pace_delay_us,
            eviction_policy=eviction_policy,
        )
        self.h2d_stream = torch.cuda.ExternalStream(self.pool.h2d_stream_ptr, device=self.device)

        # Tier-1: Contiguous pre-allocated VRAM Slot Buffer (zero-copy views for FP16, NF4, or AWQ)
        self._vram_buffer: Optional[torch.Tensor] = None
        self._vram_f16_view: Optional[torch.Tensor] = None
        self._vram_i32_view: Optional[torch.Tensor] = None
        self._slots: List[_VramSlot] = []
        self._key_to_slot: Dict[Tuple[int, int], int] = {}
        self._free_slots: List[int] = []
        self._scratch_slots: List[_VramSlot] = []
        self._scratch_cursor = 0
        self._init_vram_pool(self.num_vram_slots)
        self._lfu_freq: Dict[Tuple[int, int], int] = {}
        self._lfu_seq: Dict[Tuple[int, int], int] = {}
        self._victim_heap: List[Tuple[int, int, Tuple[int, int]]] = []
        self._d2h_idx_pin: Optional[torch.Tensor] = None
        self._d2h_wt_pin: Optional[torch.Tensor] = None
        self._access_seq = 0
        self._decay_counter = 0

        # Tier-3: Zero-copy shared host views over ElasticPinPool's aligned_base_ (eliminates DONTNEED page faults!)
        self._host_base_ptr = self.pool.host_base_ptr
        self._cpu_views: Dict[Tuple[int, int], Tuple] = {}
        self._is_fully_preloaded = False
        self._is_contiguous_vram = False
        self._layer_vram_views: List[torch.Tensor] = []
        self._layer_vram_f16_views: List[torch.Tensor] = []
        self._layer_vram_i32_views: List[torch.Tensor] = []
        self._fused_mid_holder: List[Optional[torch.Tensor]] = [None]
        self._fused_out_buf: Optional[torch.Tensor] = None
        self._slot_stage_cap: List[int] = [0, 0]
        self._slot_idx_cpu: List[Optional[torch.Tensor]] = [None, None]
        self._slot_wt_cpu: List[Optional[torch.Tensor]] = [None, None]
        self._slot_idx_gpu: List[Optional[torch.Tensor]] = [None, None]
        self._slot_wt_gpu: List[Optional[torch.Tensor]] = [None, None]
        self._enable_fused_3tier = True
        self._enable_shared_expert_overlap: bool = True
        self._warm_target_slabs = 0
        self._cpu_executor = (
            concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(cpu_workers)))
            if self.enable_cpu_fallback
            else None
        )

        # Stats
        self._stat_tier1_hits = 0
        self._stat_tier2_fast_hits = 0
        self._stat_tier2_blocking = 0
        self._stat_tier3_cpu = 0
        self._stat_vram_evictions = 0
        self._stat_total_calls = 0
        self._closed = False

    def _rebuild_victim_heap(self) -> None:
        use_lru = self.eviction_policy == "lru"
        lfu_f = self._lfu_freq
        lfu_s = self._lfu_seq
        if use_lru:
            heap = [(0, lfu_s.get(k, 0), k) for k in self._key_to_slot]
        else:
            heap = [(lfu_f.get(k, 0), lfu_s.get(k, 0), k) for k in self._key_to_slot]
        heapq.heapify(heap)
        self._victim_heap = heap

    def _admit_slot_key(self, key: Tuple[int, int], slot_id: int) -> None:
        self._key_to_slot[key] = slot_id
        rf = 0 if self.eviction_policy == "lru" else self._lfu_freq.get(key, 0)
        heapq.heappush(self._victim_heap, (rf, self._lfu_seq.get(key, 0), key))

    def _pop_best_victim(self, protected_keys: set) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
        """O(log S) exact victim selection via lazy min-heap (ranks only increase between decays)."""
        k2s = self._key_to_slot
        if not k2s:
            return None, None
        heap = self._victim_heap
        if len(heap) > 4 * max(len(k2s), 64):
            self._rebuild_victim_heap()
            heap = self._victim_heap
        use_lru = self.eviction_policy == "lru"
        lfu_f = self._lfu_freq
        lfu_s = self._lfu_seq
        skipped = []
        victim_key = None
        victim_rank = None
        while heap:
            rf, rs, k = heapq.heappop(heap)
            if k not in k2s:
                continue
            cur_f = 0 if use_lru else lfu_f.get(k, 0)
            cur_s = lfu_s.get(k, 0)
            if rf != cur_f or rs != cur_s:
                heapq.heappush(heap, (cur_f, cur_s, k))
                continue
            if k in protected_keys:
                skipped.append((cur_f, cur_s, k))
                continue
            victim_key = k
            victim_rank = (cur_f, cur_s)
            break
        for item in skipped:
            heapq.heappush(heap, item)
        return victim_key, victim_rank

    def _touch_lfu(self, key: Tuple[int, int], weight: int = 1) -> None:
        self._access_seq += 1
        self._lfu_freq[key] = self._lfu_freq.get(key, 0) + weight
        self._lfu_seq[key] = self._access_seq
        self._decay_counter += 1
        if self._decay_counter >= self.lfu_decay_interval:
            self._decay_counter = 0
            for k in list(self._lfu_freq.keys()):
                nv = self._lfu_freq[k] >> 1
                if nv == 0 and k not in self._key_to_slot:
                    del self._lfu_freq[k]
                else:
                    self._lfu_freq[k] = nv
            if self._key_to_slot and self.eviction_policy != "lru":
                self._rebuild_victim_heap()

    def _next_scratch_slot(self, used_scratch_ids: Optional[set] = None) -> Optional[_VramSlot]:
        n = len(self._scratch_slots)
        if n == 0:
            return None
        for _ in range(n):
            slot = self._scratch_slots[self._scratch_cursor % n]
            self._scratch_cursor += 1
            if used_scratch_ids is None or slot.slot_id not in used_scratch_ids:
                return slot
        return None

    def _alloc_or_evict_slot(
        self,
        protected_keys: set,
        incoming_key: Optional[Tuple[int, int]] = None,
        allow_scratch: bool = True,
        used_scratch_ids: Optional[set] = None,
    ) -> Tuple[Optional[_VramSlot], bool]:
        """Return (slot, should_admit_to_cache). Uses scratch slot when incoming freq < victim freq."""
        if self._free_slots:
            sid = self._free_slots.pop()
            return self._slots[sid], True

        use_lru = self.eviction_policy == "lru"
        victim_key, victim_rank = self._pop_best_victim(protected_keys)

        if victim_key is None:
            if allow_scratch:
                sc = self._next_scratch_slot(used_scratch_ids)
                if sc is not None:
                    return sc, False
            return None, False

        # Frequency-gated LFU admission: never let a cold expert evict a hotter VRAM resident!
        if not use_lru and allow_scratch and self._scratch_slots and incoming_key is not None:
            inc_freq = self._lfu_freq.get(incoming_key, 1)
            vic_freq = victim_rank[0]
            if inc_freq < vic_freq:
                heapq.heappush(self._victim_heap, (victim_rank[0], victim_rank[1], victim_key))
                sc = self._next_scratch_slot(used_scratch_ids)
                return sc, False

        sid = self._key_to_slot.pop(victim_key)
        slot = self._slots[sid]
        slot.expert_key = None
        self._stat_vram_evictions += 1
        return slot, True

    def _get_cpu_expert_views(self, layer_idx: int, expert_idx: int):
        key = (layer_idx, expert_idx)
        cached = self._cpu_views.get(key)
        if cached is not None:
            return cached[0]

        off = self.manifest.expert_offset(layer_idx, expert_idx)
        base = self._host_base_ptr + off
        if self.quant_mode == "nf4":
            gu_nb = self.manifest.gate_up_bytes
            gu_s_nb = self.manifest.gate_up_scales_bytes
            dn_nb = self.manifest.down_bytes
            dn_s_nb = self.manifest.down_scales_bytes
            b0 = (ctypes.c_uint8 * gu_nb).from_address(base)
            b1 = (ctypes.c_uint8 * gu_s_nb).from_address(base + gu_nb)
            b2 = (ctypes.c_uint8 * dn_nb).from_address(base + gu_nb + gu_s_nb)
            b3 = (ctypes.c_uint8 * dn_s_nb).from_address(base + gu_nb + gu_s_nb + dn_nb)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                gu_q = torch.frombuffer(b0, dtype=torch.uint8, count=gu_nb).view(
                    2 * self.manifest.intermediate_dim, self.manifest.hidden_dim // 2
                )
                gu_s = torch.frombuffer(b1, dtype=torch.float16, count=gu_s_nb // 2).view(
                    2 * self.manifest.intermediate_dim, self.manifest.hidden_dim // self.group_size
                )
                dn_q = torch.frombuffer(b2, dtype=torch.uint8, count=dn_nb).view(
                    self.manifest.hidden_dim, self.manifest.intermediate_dim // 2
                )
                dn_s = torch.frombuffer(b3, dtype=torch.float16, count=dn_s_nb // 2).view(
                    self.manifest.hidden_dim, self.manifest.intermediate_dim // self.group_size
                )
            tensors = (gu_q, gu_s, dn_q, dn_s)
            self._cpu_views[key] = (tensors, (b0, b1, b2, b3))
            return tensors
        if self.quant_mode == "awq":
            gu_nb = self.manifest.gate_up_bytes
            gu_z_nb = self.manifest.gate_up_zeros_bytes
            gu_s_nb = self.manifest.gate_up_scales_bytes
            dn_nb = self.manifest.down_bytes
            dn_z_nb = self.manifest.down_zeros_bytes
            dn_s_nb = self.manifest.down_scales_bytes
            p0 = base
            p1 = p0 + gu_nb
            p2 = p1 + gu_z_nb
            p3 = p2 + gu_s_nb
            p4 = p3 + dn_nb
            p5 = p4 + dn_z_nb
            b0 = (ctypes.c_uint8 * gu_nb).from_address(p0)
            b1 = (ctypes.c_uint8 * gu_z_nb).from_address(p1)
            b2 = (ctypes.c_uint8 * gu_s_nb).from_address(p2)
            b3 = (ctypes.c_uint8 * dn_nb).from_address(p3)
            b4 = (ctypes.c_uint8 * dn_z_nb).from_address(p4)
            b5 = (ctypes.c_uint8 * dn_s_nb).from_address(p5)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                gu_qw = torch.frombuffer(b0, dtype=torch.int32, count=gu_nb // 4).view(
                    self.manifest.hidden_dim, (2 * self.manifest.intermediate_dim) // 8
                )
                gu_qz = torch.frombuffer(b1, dtype=torch.int32, count=gu_z_nb // 4).view(
                    self.manifest.hidden_dim // self.group_size, (2 * self.manifest.intermediate_dim) // 8
                )
                gu_sc = torch.frombuffer(b2, dtype=torch.float16, count=gu_s_nb // 2).view(
                    self.manifest.hidden_dim // self.group_size, 2 * self.manifest.intermediate_dim
                )
                dn_qw = torch.frombuffer(b3, dtype=torch.int32, count=dn_nb // 4).view(
                    self.manifest.intermediate_dim, self.manifest.hidden_dim // 8
                )
                dn_qz = torch.frombuffer(b4, dtype=torch.int32, count=dn_z_nb // 4).view(
                    self.manifest.intermediate_dim // self.group_size, self.manifest.hidden_dim // 8
                )
                dn_sc = torch.frombuffer(b5, dtype=torch.float16, count=dn_s_nb // 2).view(
                    self.manifest.intermediate_dim // self.group_size, self.manifest.hidden_dim
                )
            tensors = (gu_qw, gu_qz, gu_sc, dn_qw, dn_qz, dn_sc)
            self._cpu_views[key] = (tensors, (b0, b1, b2, b3, b4, b5))
            return tensors

        gu_addr = base
        dn_addr = gu_addr + self.manifest.gate_up_bytes
        gu_elems = 2 * self.manifest.intermediate_dim * self.manifest.hidden_dim
        dn_elems = self.manifest.hidden_dim * self.manifest.intermediate_dim
        gu_buf = (ctypes.c_uint8 * self.manifest.gate_up_bytes).from_address(gu_addr)
        dn_buf = (ctypes.c_uint8 * self.manifest.down_bytes).from_address(dn_addr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            gu = torch.frombuffer(
                gu_buf, dtype=self.weight_dtype, count=gu_elems
            ).view(2 * self.manifest.intermediate_dim, self.manifest.hidden_dim)
            dn = torch.frombuffer(
                dn_buf, dtype=self.weight_dtype, count=dn_elems
            ).view(self.manifest.hidden_dim, self.manifest.intermediate_dim)
        tensors = (gu, dn)
        self._cpu_views[key] = (tensors, (gu_buf, dn_buf))
        return tensors

    def _compute_expert_gpu(
        self,
        x: torch.Tensor,
        slot: _VramSlot,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if self.quant_mode == "nf4":
            x_in = x if x.dtype == torch.float16 else x.to(torch.float16)
            if x_in.shape[0] == 1:
                gate, up = nf4_gemv(
                    x_in, slot.gate_up_view, slot.gate_up_scales_view, None, self.group_size
                ).chunk(2, dim=-1)
                hidden = act_fn(gate) * up
                return nf4_gemv(
                    hidden, slot.down_view, slot.down_scales_view, None, self.group_size
                )
            gate, up = nf4_linear_dequant(
                x_in,
                slot.gate_up_view,
                slot.gate_up_scales_view,
                None,
                self.group_size,
                self._nf4_scratch_holder,
            ).chunk(2, dim=-1)
            hidden = act_fn(gate) * up
            return nf4_linear_dequant(
                hidden,
                slot.down_view,
                slot.down_scales_view,
                None,
                self.group_size,
                self._nf4_scratch_holder,
            )

        if self.quant_mode == "awq":
            x_in = x if x.dtype == torch.float16 else x.to(torch.float16)
            if x_in.shape[0] <= 4 and x_in.is_cuda and HAS_AWQ_TRITON:
                gate, up = awq_gemv(
                    x_in,
                    slot.gate_up_view,
                    slot.gate_up_zeros_view,
                    slot.gate_up_scales_view,
                    None,
                    group_size=self.group_size,
                ).chunk(2, dim=-1)
                hidden = act_fn(gate) * up
                return awq_gemv(
                    hidden,
                    slot.down_view,
                    slot.down_zeros_view,
                    slot.down_scales_view,
                    None,
                    group_size=self.group_size,
                )
            gate, up = awq_linear_dequant(
                x_in,
                slot.gate_up_view,
                slot.gate_up_zeros_view,
                slot.gate_up_scales_view,
                None,
                group_size=self.group_size,
                scratch_holder=self._awq_scratch_holder,
            ).chunk(2, dim=-1)
            hidden = act_fn(gate) * up
            return awq_linear_dequant(
                hidden,
                slot.down_view,
                slot.down_zeros_view,
                slot.down_scales_view,
                None,
                group_size=self.group_size,
                scratch_holder=self._awq_scratch_holder,
            )

        w_gu = slot.gate_up_view
        w_dn = slot.down_view
        x_in = x if x.dtype == w_gu.dtype else x.to(w_gu.dtype)
        gate, up = F.linear(x_in, w_gu).chunk(2, dim=-1)
        hidden = act_fn(gate) * up
        return F.linear(hidden, w_dn)

    def _compute_expert_cpu(
        self,
        x_cpu: torch.Tensor,
        layer_idx: int,
        expert_idx: int,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        return_acquired: bool = False,
    ):
        off = self.manifest.expert_offset(layer_idx, expert_idx)
        raw_nbytes = self.manifest.raw_expert_bytes
        acquired, _ = self.pool.try_acquire_host_range(off, raw_nbytes, prepin_on_miss=False)
        try:
            cdtype = self.cpu_compute_dtype
            x_c = x_cpu if x_cpu.dtype == cdtype else x_cpu.to(cdtype)
            if self.quant_mode == "awq":
                gu_qw, gu_qz, gu_sc, dn_qw, dn_qz, dn_sc = self._get_cpu_expert_views(layer_idx, expert_idx)
                gu_w = dequantize_awq_ref(gu_qw, gu_qz, gu_sc, group_size=self.group_size, out_dtype=cdtype)
                dn_w = dequantize_awq_ref(dn_qw, dn_qz, dn_sc, group_size=self.group_size, out_dtype=cdtype)
                gate, up = torch.matmul(x_c, gu_w).chunk(2, dim=-1)
                hidden = act_fn(gate) * up
                out = torch.matmul(hidden, dn_w)
            else:
                if self.quant_mode == "nf4":
                    gu_q, gu_s, dn_q, dn_s = self._get_cpu_expert_views(layer_idx, expert_idx)
                    gu_c = dequantize_nf4_ref(gu_q, gu_s, self.group_size, cdtype)
                    dn_c = dequantize_nf4_ref(dn_q, dn_s, self.group_size, cdtype)
                else:
                    w_gu, w_dn = self._get_cpu_expert_views(layer_idx, expert_idx)
                    gu_c = w_gu if w_gu.dtype == cdtype else w_gu.to(cdtype)
                    dn_c = w_dn if w_dn.dtype == cdtype else w_dn.to(cdtype)
                gate, up = F.linear(x_c, gu_c).chunk(2, dim=-1)
                hidden = act_fn(gate) * up
                out = F.linear(hidden, dn_c)
            return (out, acquired) if return_acquired else out
        finally:
            if acquired:
                self.pool.release_host_range(off, raw_nbytes)

    def _init_vram_pool(self, num_slots: int) -> None:
        manifest = self.manifest
        total_experts = manifest.num_layers * manifest.num_experts
        self.num_vram_slots = min(max(1, int(num_slots)), total_experts)
        if self.num_vram_slots >= total_experts:
            self.num_scratch_slots = 0
            self.num_cache_slots = total_experts
        else:
            self.num_scratch_slots = 4 if self.num_vram_slots >= 32 else (2 if self.num_vram_slots >= 12 else 0)
            self.num_cache_slots = self.num_vram_slots - self.num_scratch_slots

        gu_nbytes = manifest.gate_up_bytes
        gu_z_nbytes = manifest.gate_up_zeros_bytes
        gu_s_nbytes = manifest.gate_up_scales_bytes
        dn_nbytes = manifest.down_bytes
        dn_z_nbytes = manifest.down_zeros_bytes
        dn_s_nbytes = manifest.down_scales_bytes
        raw_nbytes = manifest.raw_expert_bytes

        self._vram_buffer = torch.empty(
            (self.num_vram_slots, raw_nbytes), dtype=torch.uint8, device=self.device
        )
        self._vram_f16_view = (
            self._vram_buffer.view(torch.float16)
            if (self.quant_mode in ("nf4", "awq") and raw_nbytes % 2 == 0)
            else None
        )
        self._vram_i32_view = (
            self._vram_buffer.view(torch.int32)
            if (self.quant_mode == "awq" and raw_nbytes % 4 == 0)
            else None
        )
        self._slots = []
        for sid in range(self.num_vram_slots):
            row = self._vram_buffer[sid]
            gu_z_view = None
            dn_z_view = None
            if self.quant_mode == "nf4":
                p0 = 0
                p1 = p0 + gu_nbytes
                p2 = p1 + gu_s_nbytes
                p3 = p2 + dn_nbytes
                p4 = p3 + dn_s_nbytes
                gu_view = row[p0:p1].view(2 * manifest.intermediate_dim, manifest.hidden_dim // 2)
                gu_s_view = row[p1:p2].view(torch.float16).view(
                    2 * manifest.intermediate_dim, manifest.hidden_dim // self.group_size
                )
                dn_view = row[p2:p3].view(manifest.hidden_dim, manifest.intermediate_dim // 2)
                dn_s_view = row[p3:p4].view(torch.float16).view(
                    manifest.hidden_dim, manifest.intermediate_dim // self.group_size
                )
            elif self.quant_mode == "awq":
                p0 = 0
                p1 = p0 + gu_nbytes
                p2 = p1 + gu_z_nbytes
                p3 = p2 + gu_s_nbytes
                p4 = p3 + dn_nbytes
                p5 = p4 + dn_z_nbytes
                p6 = p5 + dn_s_nbytes
                gu_view = row[p0:p1].view(torch.int32).view(
                    manifest.hidden_dim, (2 * manifest.intermediate_dim) // 8
                )
                gu_z_view = row[p1:p2].view(torch.int32).view(
                    manifest.hidden_dim // self.group_size, (2 * manifest.intermediate_dim) // 8
                )
                gu_s_view = row[p2:p3].view(torch.float16).view(
                    manifest.hidden_dim // self.group_size, 2 * manifest.intermediate_dim
                )
                dn_view = row[p3:p4].view(torch.int32).view(
                    manifest.intermediate_dim, manifest.hidden_dim // 8
                )
                dn_z_view = row[p4:p5].view(torch.int32).view(
                    manifest.intermediate_dim // self.group_size, manifest.hidden_dim // 8
                )
                dn_s_view = row[p5:p6].view(torch.float16).view(
                    manifest.intermediate_dim // self.group_size, manifest.hidden_dim
                )
            else:
                gu_view = row[:gu_nbytes].view(self.weight_dtype).view(
                    2 * manifest.intermediate_dim, manifest.hidden_dim
                )
                dn_view = row[gu_nbytes : gu_nbytes + dn_nbytes].view(self.weight_dtype).view(
                    manifest.hidden_dim, manifest.intermediate_dim
                )
                gu_s_view = None
                dn_s_view = None
            self._slots.append(
                _VramSlot(
                    slot_id=sid,
                    raw_u8=row,
                    gate_up_view=gu_view,
                    down_view=dn_view,
                    gate_up_scales_view=gu_s_view,
                    down_scales_view=dn_s_view,
                    gate_up_zeros_view=gu_z_view,
                    down_zeros_view=dn_z_view,
                    ready_event=torch.cuda.Event(),
                    last_use_event=torch.cuda.Event(),
                )
            )

        self._key_to_slot = {}
        self._free_slots = list(range(self.num_cache_slots - 1, -1, -1))
        self._scratch_slots = self._slots[self.num_cache_slots :]
        self._scratch_cursor = 0
        self._victim_heap = []

    def release_prefill_scratch(self) -> None:
        """Free prefill-only dequantization scratch tensors to reclaim VRAM for decode."""
        self._nf4_scratch_holder[0] = None
        self._awq_scratch_holder[0] = None

    def resize_vram_slots(
        self,
        new_num_slots: int,
        *,
        preserve_hot: bool = True,
        empty_cache: bool = True,
    ) -> int:
        """Dynamically resize Tier-1 MoE VRAM slot pool, reloading top LFU hot experts from Tier-2.

        Releases the old contiguous buffer before allocating the new one (zero 2x peak VRAM),
        keeping all native fused MoE kernels intact while lending cold expert slots to KV cache.
        """
        total_experts = self.manifest.num_layers * self.manifest.num_experts
        target_slots = min(max(1, int(new_num_slots)), total_experts)
        if target_slots == self.num_vram_slots:
            return self.num_vram_slots

        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self.pool.poll_events()

        # Select hottest currently cached experts to preserve in the resized pool
        hot_keys: List[Tuple[int, int]] = []
        if preserve_hot and self._key_to_slot:
            hot_keys = sorted(
                self._key_to_slot.keys(),
                key=lambda k: (self._lfu_freq.get(k, 0), self._lfu_seq.get(k, 0)),
                reverse=True,
            )

        # Free old VRAM buffer & views BEFORE reallocating (prevents 2x peak & defragments allocator)
        self.release_prefill_scratch()
        self._is_fully_preloaded = False
        self._layer_vram_views.clear()
        self._layer_vram_f16_views.clear()
        self._layer_vram_i32_views.clear()
        self._key_to_slot.clear()
        self._victim_heap.clear()
        self._free_slots.clear()
        self._scratch_slots.clear()
        self._slots.clear()
        self._vram_f16_view = None
        self._vram_i32_view = None
        self._vram_buffer = None
        if empty_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._init_vram_pool(target_slots)

        if target_slots >= total_experts:
            self.preload_all_vram()
            return self.num_vram_slots

        if hot_keys and self.num_cache_slots > 0:
            keep = hot_keys[: self.num_cache_slots]
            raw_nbytes = self.manifest.raw_expert_bytes
            h2d_ptr = self.pool.h2d_stream_ptr
            alloc_ev = torch.cuda.Event()
            alloc_ev.record(torch.cuda.current_stream(self.device))
            self.h2d_stream.wait_event(alloc_ev)
            for key in keep:
                lidx, eidx = key
                sid = self._free_slots.pop()
                slot = self._slots[sid]
                off = self.manifest.expert_offset(lidx, eidx)
                copied = self.pool.try_copy_to_device_if_pinned(
                    off, raw_nbytes, slot.raw_u8.data_ptr(), cuda_stream_ptr=h2d_ptr, prepin_on_miss=False
                )
                if not copied:
                    self.pool.copy_to_device_async(
                        off, raw_nbytes, slot.raw_u8.data_ptr(), cuda_stream_ptr=h2d_ptr
                    )
                slot.expert_key = key
                slot.ready_event.record(self.h2d_stream)
                self._admit_slot_key(key, sid)
            self.h2d_stream.synchronize()
            self.pool.poll_events()

        return self.num_vram_slots

    def preload_all_vram(self) -> int:
        """Stream all experts into Tier-1 VRAM when num_cache_slots covers the full model."""
        total = self.manifest.num_layers * self.manifest.num_experts
        if self.num_cache_slots < total:
            return 0
        raw_nbytes = self.manifest.raw_expert_bytes
        h2d_ptr = self.pool.h2d_stream_ptr
        loaded = 0
        contiguous = True
        n_exp = self.manifest.num_experts
        for layer_idx in range(self.manifest.num_layers):
            for expert_idx in range(n_exp):
                key = (layer_idx, expert_idx)
                sid = self._key_to_slot.get(key)
                if sid is None:
                    sid = self._free_slots.pop()
                    slot = self._slots[sid]
                    off = self.manifest.expert_offset(layer_idx, expert_idx)
                    self.pool.copy_to_device_async(
                        off, raw_nbytes, slot.raw_u8.data_ptr(), cuda_stream_ptr=h2d_ptr
                    )
                    slot.expert_key = key
                    self._admit_slot_key(key, sid)
                    loaded += 1
                if sid != layer_idx * n_exp + expert_idx:
                    contiguous = False
        torch.cuda.synchronize(self.device)
        self.pool.poll_events()
        # Reclaim unneeded pinned host slabs once all experts live permanently in VRAM
        if hasattr(self.pool, "reclaim_now"):
            self.pool.reclaim_now(self.manifest.total_file_bytes // SLAB_SIZE_BYTES + 1)
        self._is_fully_preloaded = True
        self._is_contiguous_vram = contiguous and (raw_nbytes % 2 == 0)
        if self._is_contiguous_vram:
            self._layer_vram_views = [
                self._vram_buffer[l * n_exp : (l + 1) * n_exp]
                for l in range(self.manifest.num_layers)
            ]
            self._layer_vram_f16_views = [v.view(torch.float16) for v in self._layer_vram_views]
            if self.quant_mode == "awq" and raw_nbytes % 4 == 0:
                self._layer_vram_i32_views = [v.view(torch.int32) for v in self._layer_vram_views]
        return loaded

    def warm_tier2_async(self, max_ram_fraction: float = 0.50) -> int:
        """Gently enqueue background Tier-2 pre-pinning when .epmoe fits comfortably in free Host RAM."""
        if self._is_fully_preloaded:
            return 0
        hw = detect_hardware(self.device_id)
        avail_bytes = int(hw.host_ram_avail_mb * 1024 * 1024)
        budget_bytes = int(avail_bytes * max_ram_fraction)
        if self.manifest.total_file_bytes > budget_bytes:
            return 0
        raw_nbytes = self.manifest.raw_expert_bytes
        queued = 0
        unique_slabs = set()
        for layer_idx in range(self.manifest.num_layers):
            for expert_idx in range(self.manifest.num_experts):
                off = self.manifest.expert_offset(layer_idx, expert_idx)
                first_s = off // SLAB_SIZE_BYTES
                last_s = (off + raw_nbytes - 1) // SLAB_SIZE_BYTES
                for s in range(first_s, last_s + 1):
                    unique_slabs.add(s)
                self.pool.prepin_range_async(off, raw_nbytes)
                queued += 1
        self._warm_target_slabs = len(unique_slabs)
        return queued

    def wait_tier2_warm(self, timeout_s: float = 30.0, stall_s: float = 0.5) -> bool:
        """Wait for background Tier-2 pre-pinning to finish (stops early if reclaiming or stalled)."""
        if self._is_fully_preloaded or self._warm_target_slabs <= 0:
            return True
        st0 = self.pool.stats()
        reclaims0 = st0.bg_reclaims
        last_pinned = st0.pinned_slabs
        t_start = time.perf_counter()
        t_last = t_start
        while (time.perf_counter() - t_start) < timeout_s:
            st = self.pool.stats()
            if st.pinned_slabs >= self._warm_target_slabs:
                return True
            if st.bg_reclaims > reclaims0:
                return False
            if st.pinned_slabs > last_pinned:
                last_pinned = st.pinned_slabs
                t_last = time.perf_counter()
            elif (time.perf_counter() - t_last) >= stall_s:
                return st.pinned_slabs >= self._warm_target_slabs
            time.sleep(0.01)
        return self.pool.stats().pinned_slabs >= self._warm_target_slabs

    def _min_victim_freq(self, protected_keys: set) -> Optional[int]:
        """Minimum LFU frequency among evictable Tier-1 residents (None if free slots exist or LRU)."""
        if self.eviction_policy == "lru" or not self._scratch_slots or self._free_slots:
            return None
        vk, vr = self._pop_best_victim(protected_keys)
        if vk is None:
            return None
        heapq.heappush(self._victim_heap, (vr[0], vr[1], vk))
        return vr[0]

    def _solve_layer_coexec_count(
        self,
        n_t1: int,
        n_gpu_dma: int,
        n_cpu_forced: int,
        n_eligible: int,
    ) -> int:
        """Compute optimal CPU offload count for this layer by minimizing makespan = max(T_gpu, T_cpu)."""
        if n_eligible <= 0:
            return 0
        if not self.dynamic_coexec:
            return min(n_eligible, self._active_cpu_coexec_cap)

        t_dma = self._dma_ref_ms
        if t_dma is None or t_dma <= 0.0:
            return min(n_eligible, self._active_cpu_coexec_cap)

        t_gpu = self._gpu_ref_ms
        if self._ema_cpu_exp_ms is not None:
            t_cpu = self._ema_cpu_exp_ms
        elif self._cpu_ref_ms is not None:
            t_cpu = self._cpu_ref_ms * 1.35
        else:
            t_cpu = t_dma * 0.75

        gpu_base = 0.15 + n_t1 * t_gpu
        cpu_base = 0.15

        def makespan(c_extra: int) -> float:
            tot_gpu_dma = n_gpu_dma + (n_eligible - c_extra)
            tot_cpu = n_cpu_forced + c_extra
            gpu_t = gpu_base + tot_gpu_dma * (t_dma + t_gpu)
            cpu_t = (cpu_base + tot_cpu * t_cpu) if tot_cpu > 0 else 0.0
            return max(gpu_t, cpu_t)

        best_c = 0
        best_mk = makespan(0)
        # Require slight >=3% margin when waking CPU thread from idle (n_cpu_forced == 0)
        wake_margin = 0.97 if n_cpu_forced == 0 else 0.995
        for c in range(1, n_eligible + 1):
            mk = makespan(c)
            if mk < best_mk * (wake_margin if best_c == 0 else 0.995):
                best_mk = mk
                best_c = c

        # Self-healing probe if transient CPU spike pushed live EWMA too high and stalled coexec at 0
        if best_c == 0 and self._ema_cpu_exp_ms is not None and self._cpu_ref_ms is not None:
            self._coexec_probe_steps += 1
            if self._coexec_probe_steps >= 128:
                self._coexec_probe_steps = 0
                self._ema_cpu_exp_ms = 0.5 * self._ema_cpu_exp_ms + 0.5 * (self._cpu_ref_ms * 1.35)
                best_c = 1
        elif best_c > 0:
            self._coexec_probe_steps = 0

        self._active_cpu_coexec_cap = best_c
        return best_c

    def prepin_experts_async(self, layer_idx: int, expert_indices: Sequence[int]) -> None:
        raw_nbytes = self.manifest.raw_expert_bytes
        for eidx in expert_indices:
            off = self.manifest.expert_offset(layer_idx, int(eidx))
            self.pool.prepin_range_async(off, raw_nbytes)

    def _stage_slot_pair(
        self, phase: int, entries: List[Tuple[int, float, _VramSlot]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = len(entries)
        if self._slot_stage_cap[phase] < n:
            new_cap = max(32, n)
            self._slot_idx_cpu[phase] = torch.empty((new_cap,), dtype=torch.int64, pin_memory=True)
            self._slot_wt_cpu[phase] = torch.empty((new_cap,), dtype=torch.float16, pin_memory=True)
            self._slot_idx_gpu[phase] = torch.empty((new_cap,), dtype=torch.int64, device=self.device)
            self._slot_wt_gpu[phase] = torch.empty((new_cap,), dtype=torch.float16, device=self.device)
            self._slot_stage_cap[phase] = new_cap
        idx_cpu = self._slot_idx_cpu[phase]
        wt_cpu = self._slot_wt_cpu[phase]
        idx_np = idx_cpu.numpy()
        wt_np = wt_cpu.numpy()
        for i, (_, wv, slot) in enumerate(entries):
            idx_np[i] = slot.slot_id
            wt_np[i] = wv
        idx_gpu = self._slot_idx_gpu[phase][:n]
        wt_gpu = self._slot_wt_gpu[phase][:n]
        idx_gpu.copy_(idx_cpu[:n], non_blocking=True)
        wt_gpu.copy_(wt_cpu[:n], non_blocking=True)
        return idx_gpu, wt_gpu

    def _forward_decode_single_token(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        overlap_fn: Optional[Callable[[], torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Zero-allocation decode fast path (num_tokens == 1) with LFU admission & scratch streaming."""
        if (
            self._is_fully_preloaded
            and self._is_contiguous_vram
            and self.quant_mode == "nf4"
            and HAS_NF4_TRITON
            and hidden_states.is_cuda
            and _is_silu_fn(act_fn)
            and ((self.group_size // 2) & ((self.group_size // 2) - 1)) == 0
        ):
            top_k = top_k_index.shape[-1]
            if top_k == 0:
                if overlap_fn is not None:
                    s_out = overlap_fn()
                    return s_out if s_out.dtype == hidden_states.dtype else s_out.to(hidden_states.dtype)
                return torch.zeros_like(hidden_states)
            self._stat_total_calls += top_k
            self._stat_tier1_hits += top_k
            gu_nb = self.manifest.gate_up_bytes
            gu_s_nb = self.manifest.gate_up_scales_bytes
            dn_nb = self.manifest.down_bytes
            out = nf4_moe_fused_swiglu(
                hidden_states,
                top_k_index[0],
                top_k_weights[0],
                self._layer_vram_views[layer_idx],
                self._layer_vram_f16_views[layer_idx],
                num_experts=self.manifest.num_experts,
                hidden_dim=self.manifest.hidden_dim,
                inter_dim=self.manifest.intermediate_dim,
                group_size=self.group_size,
                gu_sc_off_f16=gu_nb // 2,
                dn_qw_off_b=gu_nb + gu_s_nb,
                dn_sc_off_f16=(gu_nb + gu_s_nb + dn_nb) // 2,
                mid_holder=self._fused_mid_holder,
            )
            if overlap_fn is not None:
                s_out = overlap_fn()
                out = out + (s_out if s_out.dtype == out.dtype else s_out.to(out.dtype))
            return out if out.dtype == hidden_states.dtype else out.to(hidden_states.dtype)

        if (
            self._is_fully_preloaded
            and self._is_contiguous_vram
            and self.quant_mode == "awq"
            and bool(self._layer_vram_i32_views)
            and HAS_AWQ_TRITON
            and hidden_states.is_cuda
            and _is_silu_fn(act_fn)
            and (self.group_size % 16 == 0)
            and (self.manifest.gate_up_bytes % 4 == 0)
            and (self.manifest.gate_up_zeros_bytes % 4 == 0)
            and (self.manifest.gate_up_scales_bytes % 4 == 0)
            and (self.manifest.down_bytes % 4 == 0)
            and (self.manifest.down_zeros_bytes % 4 == 0)
        ):
            top_k = top_k_index.shape[-1]
            if top_k == 0:
                if overlap_fn is not None:
                    s_out = overlap_fn()
                    return s_out if s_out.dtype == hidden_states.dtype else s_out.to(hidden_states.dtype)
                return torch.zeros_like(hidden_states)
            self._stat_total_calls += top_k
            self._stat_tier1_hits += top_k
            gu_nb = self.manifest.gate_up_bytes
            gu_z_nb = self.manifest.gate_up_zeros_bytes
            gu_s_nb = self.manifest.gate_up_scales_bytes
            dn_nb = self.manifest.down_bytes
            dn_z_nb = self.manifest.down_zeros_bytes
            out = awq_moe_fused_swiglu(
                hidden_states,
                top_k_index[0],
                top_k_weights[0],
                self._layer_vram_i32_views[layer_idx],
                self._layer_vram_f16_views[layer_idx],
                num_experts=self.manifest.num_experts,
                hidden_dim=self.manifest.hidden_dim,
                inter_dim=self.manifest.intermediate_dim,
                group_size=self.group_size,
                gu_qz_off_i32=gu_nb // 4,
                gu_sc_off_f16=(gu_nb + gu_z_nb) // 2,
                dn_qw_off_i32=(gu_nb + gu_z_nb + gu_s_nb) // 4,
                dn_qz_off_i32=(gu_nb + gu_z_nb + gu_s_nb + dn_nb) // 4,
                dn_sc_off_f16=(gu_nb + gu_z_nb + gu_s_nb + dn_nb + dn_z_nb) // 2,
                mid_holder=self._fused_mid_holder,
            )
            if overlap_fn is not None:
                s_out = overlap_fn()
                out = out + (s_out if s_out.dtype == out.dtype else s_out.to(out.dtype))
            return out if out.dtype == hidden_states.dtype else out.to(hidden_states.dtype)

        shared_out: Optional[torch.Tensor] = None
        overlap_ran = False

        can_fuse_nf4_3tier = (
            self._enable_fused_3tier
            and self.quant_mode == "nf4"
            and self._vram_f16_view is not None
            and (HAS_NF4_TRITON or has_native_nf4_cuda_kernels())
            and hidden_states.is_cuda
            and _is_silu_fn(act_fn)
            and ((self.group_size // 2) & ((self.group_size // 2) - 1)) == 0
            and (self.manifest.gate_up_bytes % 2 == 0)
            and ((self.manifest.gate_up_bytes + self.manifest.gate_up_scales_bytes + self.manifest.down_bytes) % 2 == 0)
        )
        can_fuse_awq_3tier = (
            self._enable_fused_3tier
            and self.quant_mode == "awq"
            and self._vram_i32_view is not None
            and self._vram_f16_view is not None
            and HAS_AWQ_TRITON
            and hidden_states.is_cuda
            and _is_silu_fn(act_fn)
            and (self.group_size % 16 == 0)
            and (self.manifest.gate_up_bytes % 4 == 0)
            and (self.manifest.gate_up_zeros_bytes % 4 == 0)
            and (self.manifest.gate_up_scales_bytes % 4 == 0)
            and (self.manifest.down_bytes % 4 == 0)
            and (self.manifest.down_zeros_bytes % 4 == 0)
        )
        can_fuse_3tier = can_fuse_nf4_3tier or can_fuse_awq_3tier
        final_hidden_states = torch.empty_like(hidden_states) if can_fuse_3tier else torch.zeros_like(hidden_states)
        compute_stream = torch.cuda.current_stream(self.device)

        # Coalesced tiny pinned D2H: single sync, zero GPU cast/alloc
        tk_idx = top_k_index[0].detach()
        tk_wt = top_k_weights[0].detach()
        if (
            self._d2h_idx_pin is None
            or self._d2h_idx_pin.shape != tk_idx.shape
            or self._d2h_idx_pin.dtype != tk_idx.dtype
        ):
            self._d2h_idx_pin = torch.empty(tk_idx.shape, dtype=tk_idx.dtype, pin_memory=True)
        if (
            self._d2h_wt_pin is None
            or self._d2h_wt_pin.shape != tk_wt.shape
            or self._d2h_wt_pin.dtype != tk_wt.dtype
        ):
            self._d2h_wt_pin = torch.empty(tk_wt.shape, dtype=tk_wt.dtype, pin_memory=True)
        self._d2h_idx_pin.copy_(tk_idx, non_blocking=True)
        self._d2h_wt_pin.copy_(tk_wt, non_blocking=False)
        idx_list = self._d2h_idx_pin.tolist()
        wt_list = self._d2h_wt_pin.tolist()

        active: List[Tuple[int, float]] = []
        seen = {}
        for eidx, wv in zip(idx_list, wt_list):
            if 0 <= eidx < self.manifest.num_experts:
                if eidx in seen:
                    pos = seen[eidx]
                    active[pos] = (eidx, active[pos][1] + wv)
                else:
                    seen[eidx] = len(active)
                    active.append((eidx, wv))

        if not active:
            if can_fuse_3tier:
                final_hidden_states.zero_()
            return final_hidden_states

        self._stat_total_calls += len(active)
        for eidx, _ in active:
            self._touch_lfu((layer_idx, eidx), 1)

        tier1_hits: List[Tuple[int, float, _VramSlot]] = []
        misses: List[Tuple[int, float]] = []
        protected_keys = set()

        for eidx, wv in active:
            key = (layer_idx, eidx)
            sid = self._key_to_slot.get(key)
            if sid is not None:
                tier1_hits.append((eidx, wv, self._slots[sid]))
                protected_keys.add(key)
                self._stat_tier1_hits += 1
            else:
                misses.append((eidx, wv))

        use_nonblocking_cpu = self.enable_cpu_fallback and self.cpu_fallback_max_tokens >= 1
        tier2_dma_ready: List[Tuple[int, float, _VramSlot]] = []
        tier3_cpu_jobs: List[Tuple[int, float]] = []
        deferred_blocking: List[Tuple[int, float]] = []
        used_scratch_ids: set = set()
        deferred_prepin: List[int] = []

        raw_nbytes = self.manifest.raw_expert_bytes
        h2d_ptr = self.pool.h2d_stream_ptr

        if use_nonblocking_cpu:
            # L3 periodic recovery probe for static cap mode
            if (not self.dynamic_coexec) and self.cpu_coexec_cap > 0 and self._active_cpu_coexec_cap == 0:
                self._coexec_probe_steps += 1
                if self._coexec_probe_steps >= 128:
                    self._coexec_probe_steps = 0
                    self._active_cpu_coexec_cap = 1

            # Two-stage per-layer makespan split:
            # Stage 1: Partition misses into VRAM-admitted vs scratch-eligible (non-admitted)
            min_vf = self._min_victim_freq(protected_keys)
            admit_misses: List[Tuple[int, float]] = []
            non_admit_misses: List[Tuple[int, float]] = []
            for eidx, wv in misses:
                key = (layer_idx, eidx)
                if min_vf is not None and self._lfu_freq.get(key, 1) < min_vf:
                    non_admit_misses.append((eidx, wv))
                else:
                    admit_misses.append((eidx, wv))

            # Schedule admitted misses first so we know exact forced CPU fallbacks & GPU DMA queue depth
            for eidx, wv in admit_misses:
                key = (layer_idx, eidx)
                off = self.manifest.expert_offset(layer_idx, eidx)
                slot, admit = self._alloc_or_evict_slot(
                    protected_keys, incoming_key=key, allow_scratch=True, used_scratch_ids=used_scratch_ids
                )
                if slot is None:
                    if self._lfu_freq.get(key, 0) >= self.prepin_min_freq:
                        deferred_prepin.append(off)
                    tier3_cpu_jobs.append((eidx, wv))
                    self._stat_tier3_cpu += 1
                    continue
                self.h2d_stream.wait_event(slot.last_use_event)
                copied = self.pool.try_copy_to_device_if_pinned(
                    off, raw_nbytes, slot.raw_u8.data_ptr(), cuda_stream_ptr=h2d_ptr, prepin_on_miss=False
                )
                if copied:
                    slot.ready_event.record(self.h2d_stream)
                    if admit:
                        slot.expert_key = key
                        self._admit_slot_key(key, slot.slot_id)
                        protected_keys.add(key)
                    else:
                        used_scratch_ids.add(slot.slot_id)
                    tier2_dma_ready.append((eidx, wv, slot))
                    self._stat_tier2_fast_hits += 1
                else:
                    if admit:
                        self._free_slots.append(slot.slot_id)
                    tier3_cpu_jobs.append((eidx, wv))
                    self._stat_tier3_cpu += 1
                    if self._lfu_freq.get(key, 0) >= self.prepin_min_freq:
                        deferred_prepin.append(off)

            # Stage 2: Solve exact per-layer makespan split over non-admitted misses
            cpu_coexec_budget = self._solve_layer_coexec_count(
                n_t1=len(tier1_hits),
                n_gpu_dma=len(tier2_dma_ready),
                n_cpu_forced=len(tier3_cpu_jobs),
                n_eligible=len(non_admit_misses),
            )
            for eidx, wv in non_admit_misses:
                key = (layer_idx, eidx)
                off = self.manifest.expert_offset(layer_idx, eidx)
                if cpu_coexec_budget > 0:
                    cpu_coexec_budget -= 1
                    tier3_cpu_jobs.append((eidx, wv))
                    self._stat_tier3_cpu += 1
                    if self._lfu_freq.get(key, 0) >= self.prepin_min_freq:
                        deferred_prepin.append(off)
                    continue

                slot, admit = self._alloc_or_evict_slot(
                    protected_keys, incoming_key=key, allow_scratch=True, used_scratch_ids=used_scratch_ids
                )
                if slot is None:
                    if self._lfu_freq.get(key, 0) >= self.prepin_min_freq:
                        deferred_prepin.append(off)
                    tier3_cpu_jobs.append((eidx, wv))
                    self._stat_tier3_cpu += 1
                    continue
                self.h2d_stream.wait_event(slot.last_use_event)
                copied = self.pool.try_copy_to_device_if_pinned(
                    off, raw_nbytes, slot.raw_u8.data_ptr(), cuda_stream_ptr=h2d_ptr, prepin_on_miss=False
                )
                if copied:
                    slot.ready_event.record(self.h2d_stream)
                    if admit:
                        slot.expert_key = key
                        self._admit_slot_key(key, slot.slot_id)
                        protected_keys.add(key)
                    else:
                        used_scratch_ids.add(slot.slot_id)
                    tier2_dma_ready.append((eidx, wv, slot))
                    self._stat_tier2_fast_hits += 1
                else:
                    if admit:
                        self._free_slots.append(slot.slot_id)
                    tier3_cpu_jobs.append((eidx, wv))
                    self._stat_tier3_cpu += 1
                    if self._lfu_freq.get(key, 0) >= self.prepin_min_freq:
                        deferred_prepin.append(off)
        else:
            # GPU-Only Tier-2 path: attempt non-blocking pinned DMA fast-path FIRST before blocking demand_pin
            for eidx, wv in misses:
                key = (layer_idx, eidx)
                off = self.manifest.expert_offset(layer_idx, eidx)
                slot, admit = self._alloc_or_evict_slot(
                    protected_keys, incoming_key=key, allow_scratch=True, used_scratch_ids=used_scratch_ids
                )
                if slot is None:
                    deferred_blocking.append((eidx, wv))
                    continue

                self.h2d_stream.wait_event(slot.last_use_event)
                copied = self.pool.try_copy_to_device_if_pinned(
                    off, raw_nbytes, slot.raw_u8.data_ptr(), cuda_stream_ptr=h2d_ptr, prepin_on_miss=False
                )
                if copied:
                    self._stat_tier2_fast_hits += 1
                else:
                    self.pool.copy_to_device_async(
                        off, raw_nbytes, slot.raw_u8.data_ptr(), cuda_stream_ptr=h2d_ptr
                    )
                    self._stat_tier2_blocking += 1
                slot.ready_event.record(self.h2d_stream)
                if admit:
                    slot.expert_key = key
                    self._admit_slot_key(key, slot.slot_id)
                    protected_keys.add(key)
                else:
                    used_scratch_ids.add(slot.slot_id)
                tier2_dma_ready.append((eidx, wv, slot))

        # Launch Tier-3 CPU batch asynchronously BEFORE GPU kernels (overlaps with Tier-1 & Tier-2!)
        cpu_future = None
        if tier3_cpu_jobs and self._cpu_executor is not None:
            x_cpu = hidden_states.detach().to("cpu", non_blocking=False)

            def _run_cpu_batch(x_in, jobs):
                t_c0 = time.perf_counter()
                acc = None
                all_pinned = True
                for eidx, wv in jobs:
                    y, acq = self._compute_expert_cpu(
                        x_in, layer_idx, eidx, act_fn, return_acquired=True
                    )
                    if not acq:
                        all_pinned = False
                    if acc is None:
                        acc = y * wv
                    else:
                        acc.add_(y, alpha=wv)
                per_exp_ms = (time.perf_counter() - t_c0) * 1000.0 / len(jobs)
                return acc, per_exp_ms, all_pinned

            cpu_future = self._cpu_executor.submit(_run_cpu_batch, x_cpu, tier3_cpu_jobs)

        out_initialized = not can_fuse_3tier
        if can_fuse_3tier:
            gu_nb = self.manifest.gate_up_bytes
            gu_s_nb = self.manifest.gate_up_scales_bytes
            dn_nb = self.manifest.down_bytes
            use_direct_out = (
                final_hidden_states.dtype == torch.float16
                and final_hidden_states.is_contiguous()
                and final_hidden_states.numel() == self.manifest.hidden_dim
            )
            if use_direct_out:
                fused_out = final_hidden_states
            else:
                if (
                    self._fused_out_buf is None
                    or self._fused_out_buf.device != self.device
                    or self._fused_out_buf.numel() != self.manifest.hidden_dim
                ):
                    self._fused_out_buf = torch.empty(
                        (1, self.manifest.hidden_dim), dtype=torch.float16, device=self.device
                    )
                fused_out = self._fused_out_buf

            if can_fuse_awq_3tier:
                gu_z_nb = self.manifest.gate_up_zeros_bytes
                dn_z_nb = self.manifest.down_zeros_bytes
                awq_common = dict(
                    num_experts=self.manifest.num_experts,
                    num_slots=self.num_vram_slots,
                    hidden_dim=self.manifest.hidden_dim,
                    inter_dim=self.manifest.intermediate_dim,
                    group_size=self.group_size,
                    gu_qz_off_i32=gu_nb // 4,
                    gu_sc_off_f16=(gu_nb + gu_z_nb) // 2,
                    dn_qw_off_i32=(gu_nb + gu_z_nb + gu_s_nb) // 4,
                    dn_qz_off_i32=(gu_nb + gu_z_nb + gu_s_nb + dn_nb) // 4,
                    dn_sc_off_f16=(gu_nb + gu_z_nb + gu_s_nb + dn_nb + dn_z_nb) // 2,
                    mid_holder=self._fused_mid_holder,
                )
            else:
                nf4_common = dict(
                    num_experts=self.manifest.num_experts,
                    num_slots=self.num_vram_slots,
                    hidden_dim=self.manifest.hidden_dim,
                    inter_dim=self.manifest.intermediate_dim,
                    group_size=self.group_size,
                    gu_sc_off_f16=gu_nb // 2,
                    dn_qw_off_b=gu_nb + gu_s_nb,
                    dn_sc_off_f16=(gu_nb + gu_s_nb + dn_nb) // 2,
                    mid_holder=self._fused_mid_holder,
                )

            # Phase 1: launch all Tier-1 hits in 2 kernels (overlaps with Tier-2 H2D DMA & Tier-3 CPU)
            if tier1_hits:
                if can_fuse_awq_3tier:
                    s_idx, s_wt = self._stage_slot_pair(0, tier1_hits)
                    awq_moe_fused_swiglu(
                        hidden_states,
                        s_idx,
                        s_wt,
                        self._vram_i32_view,
                        self._vram_f16_view,
                        out=fused_out,
                        accum=False,
                        **awq_common,
                    )
                else:
                    ran_cuda = nf4_moe_fused_swiglu_host(
                        hidden_states,
                        [slot.slot_id for _, _, slot in tier1_hits],
                        [wv for _, wv, _ in tier1_hits],
                        self._vram_buffer,
                        num_slots=self.num_vram_slots,
                        hidden_dim=self.manifest.hidden_dim,
                        inter_dim=self.manifest.intermediate_dim,
                        group_size=self.group_size,
                        gu_sc_off_b=gu_nb,
                        dn_qw_off_b=gu_nb + gu_s_nb,
                        dn_sc_off_b=gu_nb + gu_s_nb + dn_nb,
                        mid_holder=self._fused_mid_holder,
                        out=fused_out,
                        accum=False,
                    )
                    if not ran_cuda:
                        s_idx, s_wt = self._stage_slot_pair(0, tier1_hits)
                        nf4_moe_fused_swiglu(
                            hidden_states,
                            s_idx,
                            s_wt,
                            self._vram_buffer,
                            self._vram_f16_view,
                            out=fused_out,
                            accum=False,
                            **nf4_common,
                        )
                for _, _, slot in tier1_hits:
                    slot.last_use_event.record(compute_stream)
                out_initialized = True

            # Overlap shared_expert on compute_stream while Tier-2 H2D DMA & Tier-3 CPU run in parallel
            if overlap_fn is not None and not overlap_ran:
                shared_out = overlap_fn()
                overlap_ran = True

            # Phase 2: wait for Tier-2 DMA slots, then accumulate all ready misses in 2 kernels
            if tier2_dma_ready:
                for _, _, slot in tier2_dma_ready:
                    compute_stream.wait_event(slot.ready_event)
                if can_fuse_awq_3tier:
                    s_idx, s_wt = self._stage_slot_pair(1, tier2_dma_ready)
                    awq_moe_fused_swiglu(
                        hidden_states,
                        s_idx,
                        s_wt,
                        self._vram_i32_view,
                        self._vram_f16_view,
                        out=fused_out,
                        accum=out_initialized,
                        **awq_common,
                    )
                else:
                    ran_cuda = nf4_moe_fused_swiglu_host(
                        hidden_states,
                        [slot.slot_id for _, _, slot in tier2_dma_ready],
                        [wv for _, wv, _ in tier2_dma_ready],
                        self._vram_buffer,
                        num_slots=self.num_vram_slots,
                        hidden_dim=self.manifest.hidden_dim,
                        inter_dim=self.manifest.intermediate_dim,
                        group_size=self.group_size,
                        gu_sc_off_b=gu_nb,
                        dn_qw_off_b=gu_nb + gu_s_nb,
                        dn_sc_off_b=gu_nb + gu_s_nb + dn_nb,
                        mid_holder=self._fused_mid_holder,
                        out=fused_out,
                        accum=out_initialized,
                    )
                    if not ran_cuda:
                        s_idx, s_wt = self._stage_slot_pair(1, tier2_dma_ready)
                        nf4_moe_fused_swiglu(
                            hidden_states,
                            s_idx,
                            s_wt,
                            self._vram_buffer,
                            self._vram_f16_view,
                            out=fused_out,
                            accum=out_initialized,
                            **nf4_common,
                        )
                for _, _, slot in tier2_dma_ready:
                    slot.last_use_event.record(compute_stream)
                out_initialized = True

            if out_initialized and not use_direct_out:
                final_hidden_states.copy_(fused_out.view_as(final_hidden_states).to(final_hidden_states.dtype))
        else:
            # Tier-1 GPU hits (zero tensor allocation!)
            for _, wv, slot in tier1_hits:
                out = self._compute_expert_gpu(hidden_states, slot, act_fn)
                slot.last_use_event.record(compute_stream)
                final_hidden_states.add_(out.to(final_hidden_states.dtype), alpha=wv)

            if overlap_fn is not None and not overlap_ran:
                shared_out = overlap_fn()
                overlap_ran = True

            # Tier-2 DMA hits
            for _, wv, slot in tier2_dma_ready:
                compute_stream.wait_event(slot.ready_event)
                out = self._compute_expert_gpu(hidden_states, slot, act_fn)
                slot.last_use_event.record(compute_stream)
                final_hidden_states.add_(out.to(final_hidden_states.dtype), alpha=wv)

        if not out_initialized and (deferred_blocking or cpu_future is not None):
            final_hidden_states.zero_()
            out_initialized = True

        # Deferred blocking fallback (only when num_vram_slots < top_k and CPU fallback disabled)
        if deferred_blocking:
            empty_prot: set = set()
            for eidx, wv in deferred_blocking:
                key = (layer_idx, eidx)
                off = self.manifest.expert_offset(layer_idx, eidx)
                slot, admit = self._alloc_or_evict_slot(empty_prot, incoming_key=key, allow_scratch=True)
                assert slot is not None
                self.h2d_stream.wait_event(slot.last_use_event)
                copied = self.pool.try_copy_to_device_if_pinned(
                    off, raw_nbytes, slot.raw_u8.data_ptr(), cuda_stream_ptr=h2d_ptr, prepin_on_miss=False
                )
                if copied:
                    self._stat_tier2_fast_hits += 1
                else:
                    self.pool.copy_to_device_async(
                        off, raw_nbytes, slot.raw_u8.data_ptr(), cuda_stream_ptr=h2d_ptr
                    )
                    self._stat_tier2_blocking += 1
                slot.ready_event.record(self.h2d_stream)
                if admit:
                    slot.expert_key = key
                    self._admit_slot_key(key, slot.slot_id)
                compute_stream.wait_event(slot.ready_event)
                out = self._compute_expert_gpu(hidden_states, slot, act_fn)
                slot.last_use_event.record(compute_stream)
                final_hidden_states.add_(out.to(final_hidden_states.dtype), alpha=wv)

        # Single merged H2D transfer for all Tier-3 CPU experts in this layer
        if cpu_future is not None:
            cpu_acc, per_exp_ms, all_pinned = cpu_future.result()
            if cpu_acc is not None:
                final_hidden_states.add_(
                    cpu_acc.to(device=self.device, dtype=final_hidden_states.dtype, non_blocking=False)
                )
            # L3 EWMA feedback: only sample fully-pinned DRAM runs so cold page faults don't throttle coexec
            if all_pinned:
                if self._ema_cpu_exp_ms is None:
                    self._ema_cpu_exp_ms = per_exp_ms
                else:
                    self._ema_cpu_exp_ms = 0.85 * self._ema_cpu_exp_ms + 0.15 * per_exp_ms
                if (not self.dynamic_coexec) and self.cpu_coexec_cap > 0 and self._dma_ref_ms is not None:
                    if self._ema_cpu_exp_ms > 1.35 * self._dma_ref_ms:
                        self._active_cpu_coexec_cap = max(0, self._active_cpu_coexec_cap - 1)
                    elif self._ema_cpu_exp_ms < 0.85 * self._dma_ref_ms and self._active_cpu_coexec_cap < self.cpu_coexec_cap:
                        self._active_cpu_coexec_cap += 1

        # Enqueue deferred pre-pins AFTER CPU finishes reading (eliminates mmap_lock contention!)
        for off in deferred_prepin:
            self.pool.prepin_range_async(off, raw_nbytes)

        if overlap_fn is not None and not overlap_ran:
            shared_out = overlap_fn()
            overlap_ran = True
        if shared_out is not None:
            s_cast = shared_out if shared_out.dtype == final_hidden_states.dtype else shared_out.to(final_hidden_states.dtype)
            if not out_initialized:
                final_hidden_states.copy_(s_cast)
                out_initialized = True
            else:
                final_hidden_states.add_(s_cast)
        if not out_initialized:
            final_hidden_states.zero_()
        self.pool.poll_events()
        return final_hidden_states

    def forward_layer_experts(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        overlap_fn: Optional[Callable[[], torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Execute all routed experts for one layer across Tier-1 VRAM, Tier-2 Pinned DMA, and Tier-3 CPU."""
        num_tokens = hidden_states.shape[0]
        if num_tokens == 1:
            return self._forward_decode_single_token(
                layer_idx, hidden_states, top_k_index, top_k_weights, act_fn, overlap_fn=overlap_fn
            )

        final_hidden_states = torch.zeros_like(hidden_states)
        compute_stream = torch.cuda.current_stream(self.device)

        idx_cpu = top_k_index.detach().to("cpu", non_blocking=False).tolist()
        expert_routes: Dict[int, Tuple[List[int], List[int]]] = {}
        for tok_i, row in enumerate(idx_cpu):
            for k_pos, eidx in enumerate(row):
                if 0 <= eidx < self.manifest.num_experts:
                    pair = expert_routes.get(eidx)
                    if pair is None:
                        expert_routes[eidx] = ([tok_i], [k_pos])
                    else:
                        pair[0].append(tok_i)
                        pair[1].append(k_pos)

        if not expert_routes:
            if overlap_fn is not None:
                s_out = overlap_fn()
                final_hidden_states.add_(s_out if s_out.dtype == final_hidden_states.dtype else s_out.to(final_hidden_states.dtype))
            return final_hidden_states

        active_experts = list(expert_routes.keys())
        self._stat_total_calls += len(active_experts)
        for eidx in active_experts:
            # Weight LFU by number of routed tokens in batch so prefill primes VRAM with truly hot experts
            self._touch_lfu((layer_idx, eidx), len(expert_routes[eidx][0]))

        tier1_hits: List[Tuple[int, _VramSlot]] = []
        misses: List[int] = []
        protected_keys = set()

        for eidx in active_experts:
            key = (layer_idx, eidx)
            sid = self._key_to_slot.get(key)
            if sid is not None:
                tier1_hits.append((eidx, self._slots[sid]))
                protected_keys.add(key)
                self._stat_tier1_hits += 1
            else:
                misses.append(eidx)

        use_nonblocking_cpu = (
            self.enable_cpu_fallback and num_tokens <= self.cpu_fallback_max_tokens
        )
        tier2_dma_ready: List[Tuple[int, _VramSlot]] = []
        tier3_cpu_jobs: List[int] = []
        deferred_blocking: List[int] = []
        used_scratch_ids: set = set()

        raw_nbytes = self.manifest.raw_expert_bytes
        h2d_ptr = self.pool.h2d_stream_ptr

        for eidx in misses:
            key = (layer_idx, eidx)
            off = self.manifest.expert_offset(layer_idx, eidx)
            slot, admit = self._alloc_or_evict_slot(
                protected_keys, incoming_key=key, allow_scratch=True, used_scratch_ids=used_scratch_ids
            )

            if slot is None:
                if use_nonblocking_cpu:
                    self.pool.prepin_range_async(off, raw_nbytes)
                    tier3_cpu_jobs.append(eidx)
                    self._stat_tier3_cpu += 1
                else:
                    deferred_blocking.append(eidx)
                continue

            self.h2d_stream.wait_event(slot.last_use_event)

            if use_nonblocking_cpu:
                copied = self.pool.try_copy_to_device_if_pinned(
                    off,
                    raw_nbytes,
                    slot.raw_u8.data_ptr(),
                    cuda_stream_ptr=h2d_ptr,
                    prepin_on_miss=True,
                )
                if copied:
                    slot.ready_event.record(self.h2d_stream)
                    if admit:
                        slot.expert_key = key
                        self._admit_slot_key(key, slot.slot_id)
                        protected_keys.add(key)
                    else:
                        used_scratch_ids.add(slot.slot_id)
                    tier2_dma_ready.append((eidx, slot))
                    self._stat_tier2_fast_hits += 1
                else:
                    if admit:
                        self._free_slots.append(slot.slot_id)
                    tier3_cpu_jobs.append(eidx)
                    self._stat_tier3_cpu += 1
            else:
                copied = self.pool.try_copy_to_device_if_pinned(
                    off, raw_nbytes, slot.raw_u8.data_ptr(), cuda_stream_ptr=h2d_ptr, prepin_on_miss=False
                )
                if copied:
                    self._stat_tier2_fast_hits += 1
                else:
                    self.pool.copy_to_device_async(
                        off, raw_nbytes, slot.raw_u8.data_ptr(), cuda_stream_ptr=h2d_ptr
                    )
                    self._stat_tier2_blocking += 1
                slot.ready_event.record(self.h2d_stream)
                if admit:
                    slot.expert_key = key
                    self._admit_slot_key(key, slot.slot_id)
                    protected_keys.add(key)
                else:
                    used_scratch_ids.add(slot.slot_id)
                tier2_dma_ready.append((eidx, slot))

        cpu_futures: List[Tuple[int, List[int], List[int], concurrent.futures.Future]] = []
        if tier3_cpu_jobs and self._cpu_executor is not None:
            hidden_cpu = hidden_states.detach().to("cpu", non_blocking=False)
            for eidx in tier3_cpu_jobs:
                tok_list, kpos_list = expert_routes[eidx]
                x_sub_cpu = hidden_cpu[tok_list]
                fut = self._cpu_executor.submit(
                    self._compute_expert_cpu, x_sub_cpu, layer_idx, eidx, act_fn
                )
                cpu_futures.append((eidx, tok_list, kpos_list, fut))

        for eidx, slot in tier1_hits:
            tok_list, kpos_list = expert_routes[eidx]
            tok_t = torch.tensor(tok_list, dtype=torch.long, device=self.device)
            kpos_t = torch.tensor(kpos_list, dtype=torch.long, device=self.device)
            out = self._compute_expert_gpu(hidden_states[tok_t], slot, act_fn)
            slot.last_use_event.record(compute_stream)
            w = top_k_weights[tok_t, kpos_t].unsqueeze(-1)
            final_hidden_states.index_add_(0, tok_t, (out * w).to(final_hidden_states.dtype))

        for eidx, slot in tier2_dma_ready:
            tok_list, kpos_list = expert_routes[eidx]
            tok_t = torch.tensor(tok_list, dtype=torch.long, device=self.device)
            kpos_t = torch.tensor(kpos_list, dtype=torch.long, device=self.device)
            compute_stream.wait_event(slot.ready_event)
            out = self._compute_expert_gpu(hidden_states[tok_t], slot, act_fn)
            slot.last_use_event.record(compute_stream)
            w = top_k_weights[tok_t, kpos_t].unsqueeze(-1)
            final_hidden_states.index_add_(0, tok_t, (out * w).to(final_hidden_states.dtype))

        if deferred_blocking:
            # Wave-pipeline across distinct scratch/evicted slots so H2D overlaps compute without aliasing
            wave_cap = max(1, len(self._scratch_slots))
            idx_pos = 0
            while idx_pos < len(deferred_blocking):
                wave_ready: List[Tuple[int, _VramSlot]] = []
                wave_prot: set = set()
                wave_scratch: set = set()
                while idx_pos < len(deferred_blocking) and len(wave_ready) < wave_cap:
                    eidx = deferred_blocking[idx_pos]
                    key = (layer_idx, eidx)
                    slot, admit = self._alloc_or_evict_slot(
                        wave_prot, incoming_key=key, allow_scratch=True, used_scratch_ids=wave_scratch
                    )
                    if slot is None:
                        if not wave_ready:
                            slot, admit = self._alloc_or_evict_slot(wave_prot, incoming_key=key, allow_scratch=True)
                        else:
                            break
                    assert slot is not None
                    idx_pos += 1
                    off = self.manifest.expert_offset(layer_idx, eidx)
                    self.h2d_stream.wait_event(slot.last_use_event)
                    copied = self.pool.try_copy_to_device_if_pinned(
                        off, raw_nbytes, slot.raw_u8.data_ptr(), cuda_stream_ptr=h2d_ptr, prepin_on_miss=False
                    )
                    if copied:
                        self._stat_tier2_fast_hits += 1
                    else:
                        self.pool.copy_to_device_async(
                            off, raw_nbytes, slot.raw_u8.data_ptr(), cuda_stream_ptr=h2d_ptr
                        )
                        self._stat_tier2_blocking += 1
                    slot.ready_event.record(self.h2d_stream)
                    if admit:
                        slot.expert_key = key
                        self._admit_slot_key(key, slot.slot_id)
                        wave_prot.add(key)
                    else:
                        wave_scratch.add(slot.slot_id)
                    wave_ready.append((eidx, slot))

                for eidx, slot in wave_ready:
                    tok_list, kpos_list = expert_routes[eidx]
                    tok_t = torch.tensor(tok_list, dtype=torch.long, device=self.device)
                    kpos_t = torch.tensor(kpos_list, dtype=torch.long, device=self.device)
                    compute_stream.wait_event(slot.ready_event)
                    out = self._compute_expert_gpu(hidden_states[tok_t], slot, act_fn)
                    slot.last_use_event.record(compute_stream)
                    w = top_k_weights[tok_t, kpos_t].unsqueeze(-1)
                    final_hidden_states.index_add_(0, tok_t, (out * w).to(final_hidden_states.dtype))

        for eidx, tok_list, kpos_list, fut in cpu_futures:
            out_cpu = fut.result()
            tok_t = torch.tensor(tok_list, dtype=torch.long, device=self.device)
            kpos_t = torch.tensor(kpos_list, dtype=torch.long, device=self.device)
            out_gpu = out_cpu.to(device=self.device, dtype=final_hidden_states.dtype, non_blocking=False)
            w = top_k_weights[tok_t, kpos_t].unsqueeze(-1)
            final_hidden_states.index_add_(0, tok_t, (out_gpu * w).to(final_hidden_states.dtype))

        if overlap_fn is not None:
            s_out = overlap_fn()
            final_hidden_states.add_(s_out if s_out.dtype == final_hidden_states.dtype else s_out.to(final_hidden_states.dtype))
        self.pool.poll_events()
        return final_hidden_states

    def stats(self) -> MoECacheStats:
        return MoECacheStats(
            tier1_vram_hits=self._stat_tier1_hits,
            tier2_pinned_dma_hits=self._stat_tier2_fast_hits,
            tier2_blocking_dma_fallbacks=self._stat_tier2_blocking,
            tier3_cpu_fallbacks=self._stat_tier3_cpu,
            vram_evictions=self._stat_vram_evictions,
            total_expert_calls=self._stat_total_calls,
            vram_slots_used=len(self._key_to_slot),
            vram_slots_total=self.num_vram_slots,
            pool_stats=self.pool.stats(),
        )

    def reset_stats(self) -> None:
        self._stat_tier1_hits = 0
        self._stat_tier2_fast_hits = 0
        self._stat_tier2_blocking = 0
        self._stat_tier3_cpu = 0
        self._stat_vram_evictions = 0
        self._stat_total_calls = 0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._cpu_executor is not None:
            self._cpu_executor.shutdown(wait=True)
            self._cpu_executor = None
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self._cpu_views.clear()
        if hasattr(self, "_key_to_slot"):
            self._key_to_slot.clear()
            self._victim_heap.clear()
        if hasattr(self, "_free_slots"):
            self._free_slots.clear()
        if hasattr(self, "_scratch_slots"):
            self._scratch_slots.clear()
        if hasattr(self, "_slots"):
            self._slots.clear()
        if hasattr(self, "_layer_vram_f16_views"):
            self._layer_vram_f16_views.clear()
        if hasattr(self, "_layer_vram_i32_views"):
            self._layer_vram_i32_views.clear()
        if hasattr(self, "_vram_i32_view"):
            self._vram_i32_view = None
        if hasattr(self, "_layer_vram_views"):
            self._layer_vram_views.clear()
        if hasattr(self, "_fused_mid_holder"):
            self._fused_mid_holder[0] = None
        if hasattr(self, "_fused_out_buf"):
            self._fused_out_buf = None
        if hasattr(self, "_slot_idx_cpu"):
            self._slot_idx_cpu = [None, None]
            self._slot_wt_cpu = [None, None]
            self._slot_idx_gpu = [None, None]
            self._slot_wt_gpu = [None, None]
            self._slot_stage_cap = [0, 0]
        if hasattr(self, "_vram_f16_view"):
            self._vram_f16_view = None
        if hasattr(self, "_nf4_scratch_holder"):
            self._nf4_scratch_holder[0] = None
        if hasattr(self, "_vram_buffer"):
            self._vram_buffer = None
        if getattr(self, "pool", None) is not None:
            self.pool.close()

    def __enter__(self) -> "MoEExpertSlabCache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class ElasticMoEExperts(nn.Module):
    """Drop-in replacement for Transformers 5.x 3D Experts (e.g., OlmoeExperts)."""

    def __init__(
        self,
        layer_idx: int,
        cache: MoEExpertSlabCache,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
    ):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.cache = cache
        self.act_fn = act_fn
        self.num_experts = cache.manifest.num_experts
        self.hidden_dim = cache.manifest.hidden_dim
        self.intermediate_dim = cache.manifest.intermediate_dim

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        overlap_fn: Optional[Callable[[], torch.Tensor]] = None,
    ) -> torch.Tensor:
        return self.cache.forward_layer_experts(
            self.layer_idx, hidden_states, top_k_index, top_k_weights, self.act_fn, overlap_fn=overlap_fn
        )


def _attach_shared_expert_dma_overlap(
    mlp_mod: nn.Module,
    elastic_experts: ElasticMoEExperts,
) -> bool:
    """Reorder shared_expert inside sparse MoE blocks so it overlaps with Tier-2 H2D DMA.

    Standard Qwen2-MoE runs `shared_expert(x)` before `gate(x)` and `experts(...)`, serializing
    dense FP16 compute with PCIe transfers. Running the tiny router gate first enqueues Tier-2
    H2D DMA immediately, then computes `shared_expert` concurrently on compute_stream.
    """
    shared_mod = getattr(mlp_mod, "shared_expert", None)
    if shared_mod is None:
        shared_mod = getattr(mlp_mod, "shared_experts", None)
    gate_mod = getattr(mlp_mod, "gate", None)
    if shared_mod is None or gate_mod is None or not hasattr(gate_mod, "top_k"):
        return False

    shared_gate = getattr(mlp_mod, "shared_expert_gate", None)
    orig_forward = mlp_mod.forward

    def _overlapped_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            not getattr(elastic_experts.cache, "_enable_shared_expert_overlap", True)
            or hidden_states.ndim != 3
        ):
            return orig_forward(hidden_states)
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        gate_out = gate_mod(hidden_states_reshaped)
        if not (isinstance(gate_out, tuple) and len(gate_out) == 3):
            return orig_forward(hidden_states)
        _, routing_weights, selected_experts = gate_out

        def _compute_shared() -> torch.Tensor:
            s_out = shared_mod(hidden_states_reshaped)
            if shared_gate is not None:
                s_out = torch.sigmoid(shared_gate(hidden_states_reshaped)) * s_out
            return s_out

        out = elastic_experts(
            hidden_states_reshaped,
            selected_experts,
            routing_weights,
            overlap_fn=_compute_shared,
        )
        return out.reshape(batch_size, sequence_length, hidden_dim)

    mlp_mod.forward = _overlapped_forward
    mlp_mod._elastic_shared_overlap = True
    return True


def load_elastic_olmoe(
    model_id_or_dir: str,
    *,
    device: str = "cuda:0",
    dtype: Optional[torch.dtype] = None,
    quant: str = "none",
    group_size: int = 64,
    num_vram_slots: Optional[int] = None,
    vram_budget_mb: Optional[float] = None,
    preload_if_fits: bool = True,
    warm_tier2_if_fits: bool = True,
    eviction_policy: str = "lfu_decay",
    reclaim_wm_mb: float = -1.0,
    safe_wm_mb: float = -1.0,
    min_pinned_slabs: int = 48,
    auto_calibrate: bool = True,
    enable_cpu_fallback: Optional[bool] = None,
    cpu_fallback_max_tokens: Optional[int] = None,
    cpu_coexec_cap: Optional[int] = None,
    dynamic_coexec: Optional[bool] = None,
    prepin_min_freq: Optional[int] = None,
    cpu_compute_dtype: Optional[torch.dtype] = None,
    cpu_workers: int = 1,
    cache_dir: Optional[str | Path] = None,
    local_files_only: bool = True,
) -> Tuple[nn.Module, MoEExpertSlabCache]:
    """Load an OLMoE CausalLM with 0 full-RAM copy: non-experts on GPU, experts in 3-tier Slab Cache."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.activations import ACT2FN

    dev = torch.device(device)
    dev_id = dev.index if dev.index is not None else 0
    arch = detect_arch_profile(dev_id)
    if dtype is None:
        dtype = arch.torch_preferred_dtype()

    if Path(model_id_or_dir).is_dir():
        snap_dir = Path(model_id_or_dir)
    else:
        try:
            snap_dir = Path(
                snapshot_download(
                    model_id_or_dir,
                    local_files_only=local_files_only,
                    allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"],
                )
            )
        except Exception:
            if local_files_only:
                from huggingface_hub import hf_hub_download
                snap_dir = Path(
                    hf_hub_download(model_id_or_dir, "config.json", local_files_only=True)
                ).parent
            else:
                raise

    # 1. Stream-pack experts into slab-aligned .epmoe cache file
    quant_mode = quant.lower()
    cdir = Path(cache_dir) if cache_dir is not None else (Path.home() / ".cache" / "elastic_pin" / "moe")
    if quant_mode == "none":
        q_tag = _dtype_to_str(dtype)
        key_hash = hashlib.sha256(f"{snap_dir.resolve()}:{_dtype_to_str(dtype)}".encode()).hexdigest()[:12]
    else:
        q_tag = f"{quant_mode}_g{group_size}"
        key_hash = hashlib.sha256(f"{snap_dir.resolve()}:{_dtype_to_str(dtype)}:{q_tag}".encode()).hexdigest()[:12]
    epmoe_path = cdir / f"olmoe_{q_tag}_{key_hash}.epmoe"
    bin_path, manifest = pack_olmoe_from_safetensors(
        snap_dir, epmoe_path, dtype=dtype, quant=quant_mode, group_size=group_size, quant_device=dev
    )

    # 2. Construct skeleton on meta device and materialize ONLY non-expert parameters on GPU
    config = AutoConfig.from_pretrained(str(snap_dir), local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    model.eval()

    # Load non-expert weights directly from safetensors shards onto GPU
    idx_path = snap_dir / "model.safetensors.index.json"
    if idx_path.exists():
        weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        with safe_open(str(snap_dir / "model.safetensors"), framework="pt", device="cpu") as sf:
            weight_map = {k: "model.safetensors" for k in sf.keys()}

    non_expert_keys = [k for k in weight_map if ".mlp.experts." not in k]
    by_shard: Dict[str, List[str]] = {}
    for k in non_expert_keys:
        by_shard.setdefault(weight_map[k], []).append(k)

    # Populate non-expert parameters directly on target device
    state_dict_non_expert: Dict[str, torch.Tensor] = {}
    for shard, keys in by_shard.items():
        with safe_open(str(snap_dir / shard), framework="pt", device="cpu") as sf:
            for k in keys:
                state_dict_non_expert[k] = sf.get_tensor(k).to(device=dev, dtype=dtype)

    # Replace meta buffers (e.g. rotary_emb inv_freq) & non-expert params
    for name, mod in model.named_modules():
        for bname, buf in list(mod.named_buffers(recurse=False)):
            if buf.is_meta:
                full_key = f"{name}.{bname}" if name else bname
                if full_key in state_dict_non_expert:
                    mod.register_buffer(bname, state_dict_non_expert[full_key], persistent=True)

    # Re-initialize rotary embeddings on target device cleanly
    if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
        rot = model.model.rotary_emb
        rot_cls = type(rot)
        try:
            model.model.rotary_emb = rot_cls(config=config, device=dev)
        except TypeError:
            model.model.rotary_emb = rot_cls(config=config).to(dev)

    # Auto-size Tier-1 VRAM slot count from free VRAM if not explicitly given
    if num_vram_slots is None:
        torch.cuda.synchronize(dev)
        free_bytes, _ = torch.cuda.mem_get_info(dev)
        if vram_budget_mb is not None:
            budget_bytes = int(vram_budget_mb * 1024 * 1024)
        else:
            # Reserve ~1.1 GiB for KV cache, activations & CUDA allocator headroom
            budget_bytes = max(0, free_bytes - int(1150 * 1024 * 1024))
        num_vram_slots = max(16, budget_bytes // manifest.raw_expert_bytes)
        num_vram_slots = min(num_vram_slots, manifest.num_layers * manifest.num_experts)

    auto_pol: Optional[MoEAutoPolicy] = None
    if auto_calibrate:
        calib = calibrate_hardware(dev_id)
        auto_pol = calib.recommend_moe_policy(
            expert_raw_bytes=manifest.raw_expert_bytes,
            top_k=int(getattr(config, "num_experts_per_tok", 8)),
            num_layers=manifest.num_layers,
            num_experts=manifest.num_experts,
            num_vram_slots=num_vram_slots,
            quant=manifest.quant,
        )

    eff_cpu_fb = enable_cpu_fallback if enable_cpu_fallback is not None else (auto_pol.enable_cpu_fallback if auto_pol else True)
    eff_max_toks = cpu_fallback_max_tokens if cpu_fallback_max_tokens is not None else (auto_pol.cpu_fallback_max_tokens if auto_pol else 4)
    eff_coexec = cpu_coexec_cap if cpu_coexec_cap is not None else (auto_pol.cpu_coexec_cap if auto_pol else 0)
    if dynamic_coexec is not None:
        eff_dynamic = bool(dynamic_coexec)
    elif cpu_coexec_cap is not None:
        # Respect explicit static cap overrides in benchmarks/user calls
        eff_dynamic = False
    else:
        eff_dynamic = bool(auto_pol.dynamic_coexec) if auto_pol else False
    eff_prepin_f = prepin_min_freq if prepin_min_freq is not None else (auto_pol.prepin_min_freq if auto_pol else 2)
    eff_cpu_dtype = cpu_compute_dtype if cpu_compute_dtype is not None else (auto_pol.torch_cpu_dtype() if auto_pol else None)
    eff_burst = auto_pol.prepin_pace_burst if auto_pol else 6
    eff_delay = auto_pol.prepin_pace_delay_us if auto_pol else 200
    eff_dma_ref = auto_pol.est_t_dma_ms if auto_pol else None
    eff_gpu_ref = auto_pol.est_t_gpu_1tok_ms if auto_pol else None
    eff_cpu_ref = auto_pol.est_t_cpu_1tok_ms if auto_pol else None

    cache = MoEExpertSlabCache(
        bin_path,
        manifest,
        device=dev,
        num_vram_slots=num_vram_slots,
        eviction_policy=eviction_policy,
        reclaim_wm_mb=reclaim_wm_mb,
        safe_wm_mb=safe_wm_mb,
        min_pinned_slabs=min_pinned_slabs,
        prepin_pace_burst=eff_burst,
        prepin_pace_delay_us=eff_delay,
        enable_cpu_fallback=eff_cpu_fb,
        cpu_fallback_max_tokens=eff_max_toks,
        cpu_coexec_cap=eff_coexec,
        dynamic_coexec=eff_dynamic,
        prepin_min_freq=eff_prepin_f,
        cpu_compute_dtype=eff_cpu_dtype,
        cpu_workers=cpu_workers,
        dma_ref_ms=eff_dma_ref,
        gpu_ref_ms=eff_gpu_ref,
        cpu_ref_ms=eff_cpu_ref,
    )
    cache.auto_policy = auto_pol

    # Materialize non-expert parameters and swap each layer's experts with ElasticMoEExperts
    act_fn = ACT2FN[config.hidden_act]
    for layer_idx, layer in enumerate(model.model.layers):
        layer.mlp.experts = ElasticMoEExperts(layer_idx, cache, act_fn)

    # Assign loaded non-expert parameters directly onto modules
    for full_key, tensor in state_dict_non_expert.items():
        parts = full_key.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], nn.Parameter(tensor, requires_grad=False))

    if getattr(config, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        model.tie_weights()

    # Sanity check: zero remaining meta parameters
    meta_left = [n for n, p in model.named_parameters() if p.is_meta]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta parameters remain: {meta_left[:5]}")

    if preload_if_fits and cache.num_cache_slots >= manifest.num_layers * manifest.num_experts:
        cache.preload_all_vram()
    elif warm_tier2_if_fits:
        cache.warm_tier2_async()

    return model, cache



def _should_quantize_non_expert(mapped_prefix: str, mode: str) -> bool:
    """Return True if a non-expert Linear module prefix should be NF4-quantized."""
    if mode == "none":
        return False
    segs = mapped_prefix.split(".")
    leaf = segs[-1]
    # Always preserve embeddings, LM head, router gates, shared_expert_gate, and norms in FP16/BF16
    if (
        "lm_head" in segs
        or "embed_tokens" in segs
        or leaf in ("gate", "shared_expert_gate", "router")
        or "norm" in leaf
    ):
        return False
    in_shared = ("shared_expert" in segs) or ("shared_experts" in segs)
    if mode == "shared":
        return in_shared
    in_attn = "self_attn" in segs
    if mode == "shared_attn":
        return in_shared or in_attn
    if mode == "all":
        return in_shared or in_attn or ("mlp" in segs)
    raise ValueError(
        f"Unsupported quant_non_experts={mode!r}; expected 'none', 'shared', 'shared_attn', 'all', or 'auto'"
    )


def load_elastic_moe(
    model_id_or_dir: str | Path,
    *,
    device: str = "cuda:0",
    dtype: Optional[torch.dtype] = None,
    quant: str = "auto",
    group_size: Optional[int] = None,
    quant_non_experts: str = "none",
    non_expert_group_size: Optional[int] = None,
    slab_align_bytes: int = 4096,
    num_vram_slots: Optional[int] = None,
    vram_budget_mb: Optional[float] = None,
    kv_reserve_mb: Optional[float] = None,
    preload_if_fits: bool = True,
    warm_tier2_if_fits: bool = True,
    eviction_policy: str = "lfu_decay",
    reclaim_wm_mb: float = -1.0,
    safe_wm_mb: float = -1.0,
    min_pinned_slabs: int = 48,
    auto_calibrate: bool = True,
    enable_cpu_fallback: Optional[bool] = None,
    cpu_fallback_max_tokens: Optional[int] = None,
    cpu_coexec_cap: Optional[int] = None,
    dynamic_coexec: Optional[bool] = None,
    prepin_min_freq: Optional[int] = None,
    cpu_compute_dtype: Optional[torch.dtype] = None,
    cpu_workers: int = 1,
    cache_dir: Optional[str | Path] = None,
    local_files_only: bool = True,
    force_repack: bool = False,
) -> Tuple[nn.Module, MoEExpertSlabCache]:
    """Architecture-agnostic elastic MoE loader (OLMoE, Qwen2-MoE w/ Shared Experts, Qwen3-MoE, Mixtral).

    - Zero full-RAM model copy: non-expert layers (embeddings, attention, routers, shared experts,
      and dense MLP layers) stream directly onto GPU (including native ElasticAWQLinear binding for
      pre-quantized AutoAWQ checkpoints), while routed experts stream via 3-tier MoEExpertSlabCache.
    - Tight 4 KiB default packing avoids 2 MiB padding bloat on 15B-30B MoE checkpoints.
    """
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.activations import ACT2FN

    dev = torch.device(device)
    dev_id = dev.index if dev.index is not None else 0
    arch = detect_arch_profile(dev_id)
    if dtype is None:
        dtype = arch.torch_preferred_dtype()

    if Path(model_id_or_dir).is_dir():
        snap_dir = Path(model_id_or_dir)
    else:
        try:
            snap_dir = Path(
                snapshot_download(
                    str(model_id_or_dir),
                    local_files_only=local_files_only,
                    allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt", "*.jinja"],
                )
            )
        except Exception:
            if local_files_only:
                from huggingface_hub import hf_hub_download
                snap_dir = Path(
                    hf_hub_download(str(model_id_or_dir), "config.json", local_files_only=True)
                ).parent
            else:
                raise

    # 1. Inspect config & stream-pack routed experts into compact .epmoe arena
    raw_cfg = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
    idx_path = snap_dir / "model.safetensors.index.json"
    if idx_path.exists():
        weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        with safe_open(str(snap_dir / "model.safetensors"), framework="pt", device="cpu") as sf:
            weight_map = {k: "model.safetensors" for k in sf.keys()}
    spec_preview = detect_moe_arch(raw_cfg, weight_keys=weight_map.keys())

    q_req = quant.lower()
    eff_quant = ("awq" if spec_preview.is_awq_checkpoint else "none") if q_req == "auto" else q_req
    eff_gs = (
        int(group_size)
        if group_size is not None
        else (spec_preview.awq_group_size if eff_quant == "awq" else 64)
    )
    if eff_quant == "awq":
        # AutoAWQ Triton kernels compute in FP16
        dtype = torch.float16

    cdir = Path(cache_dir) if cache_dir is not None else (Path.home() / ".cache" / "elastic_pin" / "moe")
    mtype_tag = spec_preview.model_type or "moe"
    q_tag = _dtype_to_str(dtype) if eff_quant == "none" else f"{eff_quant}_g{eff_gs}"
    key_hash = hashlib.sha256(
        f"{snap_dir.resolve()}:{mtype_tag}:{_dtype_to_str(dtype)}:{q_tag}:a{slab_align_bytes}".encode()
    ).hexdigest()[:12]
    epmoe_path = cdir / f"{mtype_tag}_{q_tag}_{key_hash}.epmoe"

    bin_path, manifest, spec = pack_moe_from_safetensors(
        snap_dir,
        epmoe_path,
        dtype=dtype,
        quant=eff_quant,
        group_size=eff_gs,
        quant_device=dev,
        slab_align_bytes=slab_align_bytes,
        force_repack=force_repack,
    )

    # 2. Construct skeleton on meta device (strip quantization_config so autoawq is never required)
    config = AutoConfig.from_pretrained(str(snap_dir), local_files_only=True)
    if hasattr(config, "quantization_config"):
        try:
            delattr(config, "quantization_config")
        except Exception:
            config.quantization_config = None
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    model.eval()

    # 3. Partition non-expert keys into native AWQ, optional NF4-quantized, and standard tensors
    non_expert_keys = [k for k in weight_map if not is_expert_weight_key(k, spec)]
    awq_prefixes: set[str] = set()
    for k in non_expert_keys:
        if k.endswith(".qweight"):
            awq_prefixes.add(k[: -len(".qweight")])

    ne_mode = (quant_non_experts or "none").lower()
    if ne_mode not in ("none", "shared", "shared_attn", "all", "auto"):
        raise ValueError(
            f"Unsupported quant_non_experts={quant_non_experts!r}; "
            "expected 'none', 'shared', 'shared_attn', 'all', or 'auto'"
        )
    ne_gs = int(non_expert_group_size) if non_expert_group_size is not None else (
        eff_gs if eff_quant == "nf4" and eff_gs > 0 else 64
    )

    if ne_mode == "auto":
        if eff_quant == "awq" or awq_prefixes:
            ne_mode = "none"
        else:
            free_now, total_now = torch.cuda.mem_get_info(dev)
            reserve_est = min(int(1150 * 1024 * 1024), max(int(512 * 1024 * 1024), int(total_now * 0.10)))
            routed_total = manifest.num_layers * manifest.num_experts * manifest.raw_expert_bytes
            # If routed experts alone exceed available VRAM minus headroom, compress shared+attn to maximize T1 slots
            ne_mode = "shared_attn" if routed_total > max(0, free_now - reserve_est) else "none"

    nf4_cache_path: Optional[Path] = None
    nf4_cached_tensors: Dict[str, torch.Tensor] = {}
    if ne_mode != "none":
        ne_hash = hashlib.sha256(
            f"{snap_dir.resolve()}:{mtype_tag}:{ne_mode}:g{ne_gs}:{_dtype_to_str(dtype)}".encode()
        ).hexdigest()[:12]
        nf4_cache_path = cdir / f"{mtype_tag}_nonexp_{ne_mode}_g{ne_gs}_{ne_hash}.epnonexp.safetensors"
        if nf4_cache_path.exists() and not force_repack:
            with safe_open(str(nf4_cache_path), framework="pt", device=str(dev)) as cf:
                for ck in cf.keys():
                    nf4_cached_tensors[ck] = cf.get_tensor(ck).contiguous()

    by_shard: Dict[str, List[str]] = {}
    for k in non_expert_keys:
        by_shard.setdefault(weight_map[k], []).append(k)

    awq_tensors: Dict[str, Dict[str, torch.Tensor]] = {}
    nf4_tensors: Dict[str, Dict[str, torch.Tensor]] = {}
    dense_non_expert: Dict[str, torch.Tensor] = {}
    nf4_to_save: Dict[str, torch.Tensor] = {}

    for shard, keys in by_shard.items():
        with safe_open(str(snap_dir / shard), framework="pt", device="cpu") as sf:
            for k in keys:
                # Check if key belongs to an AWQ quantized non-expert linear module
                matched_awq = None
                if "." in k:
                    cand_pref, leaf = k.rsplit(".", 1)
                    if cand_pref in awq_prefixes and leaf in ("qweight", "qzeros", "scales", "bias"):
                        matched_awq = (cand_pref, leaf)
                if matched_awq is not None:
                    pref, leaf = matched_awq
                    t_raw = sf.get_tensor(k)
                    if leaf in ("qweight", "qzeros"):
                        t_dev = t_raw.to(device=dev, dtype=torch.int32).contiguous()
                    else:
                        t_dev = t_raw.to(device=dev, dtype=torch.float16).contiguous()
                    awq_tensors.setdefault(pref, {})[leaf] = t_dev
                    continue

                mapped_k = remap_non_expert_key(k, model)
                if ne_mode != "none" and mapped_k.endswith(".weight"):
                    mapped_pref = mapped_k[: -len(".weight")]
                    if _should_quantize_non_expert(mapped_pref, ne_mode):
                        ck_qw = f"{mapped_pref}.qweight"
                        ck_sc = f"{mapped_pref}.scales"
                        if ck_qw in nf4_cached_tensors and ck_sc in nf4_cached_tensors:
                            nf4_tensors[mapped_pref] = {
                                "qweight": nf4_cached_tensors[ck_qw],
                                "scales": nf4_cached_tensors[ck_sc],
                            }
                            continue
                        t_raw = sf.get_tensor(k)
                        if (
                            t_raw.ndim == 2
                            and t_raw.is_floating_point()
                            and int(t_raw.shape[0]) >= 64
                            and int(t_raw.shape[1]) % ne_gs == 0
                        ):
                            t_gpu = t_raw.to(device=dev, dtype=dtype)
                            qw, sc = quantize_nf4_groupwise(t_gpu, group_size=ne_gs)
                            del t_gpu
                            nf4_tensors[mapped_pref] = {"qweight": qw, "scales": sc}
                            if nf4_cache_path is not None:
                                nf4_to_save[ck_qw] = qw.cpu()
                                nf4_to_save[ck_sc] = sc.cpu()
                            continue
                        # Fallback to standard FP16/BF16 if shape is not eligible
                        t_dev = t_raw.to(device=dev, dtype=dtype) if t_raw.is_floating_point() else t_raw.to(device=dev)
                        dense_non_expert[mapped_k] = t_dev
                        continue

                t_raw = sf.get_tensor(k)
                if t_raw.is_floating_point():
                    t_dev = t_raw.to(device=dev, dtype=dtype)
                else:
                    t_dev = t_raw.to(device=dev)
                dense_non_expert[mapped_k] = t_dev

    if nf4_to_save and nf4_cache_path is not None:
        from safetensors.torch import save_file as _st_save_file
        nf4_cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_ne = nf4_cache_path.with_suffix(".safetensors.tmp")
        _st_save_file(nf4_to_save, str(tmp_ne))
        os.replace(tmp_ne, nf4_cache_path)
        nf4_to_save.clear()
    nf4_cached_tensors.clear()

    # Re-initialize rotary embeddings cleanly on target device
    if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
        rot = model.model.rotary_emb
        rot_cls = type(rot)
        try:
            model.model.rotary_emb = rot_cls(config=config, device=dev)
        except TypeError:
            model.model.rotary_emb = rot_cls(config=config).to(dev)

    # Bind non-expert AWQ layers (e.g. Qwen3-30B-A3B-AWQ self_attn projections & shared experts)
    non_expert_awq_scratch: List[Optional[torch.Tensor]] = [None]
    for pref, parts_dict in awq_tensors.items():
        mapped_pref = remap_non_expert_key(pref, model)
        seg = mapped_pref.split(".")
        parent = model
        for p in seg[:-1]:
            parent = getattr(parent, p)
        qw = parts_dict["qweight"]
        qz = parts_dict["qzeros"]
        sc = parts_dict["scales"]
        bs = parts_dict.get("bias", None)
        awq_mod = ElasticAWQLinear(
            in_features=int(qw.shape[0]),
            out_features=int(qw.shape[1] * 8),
            has_bias=(bs is not None),
            group_size=spec.awq_group_size,
            scratch_holder=non_expert_awq_scratch,
        )
        awq_mod.qweight = qw
        awq_mod.qzeros = qz
        awq_mod.scales = sc
        awq_mod.bias = bs
        setattr(parent, seg[-1], awq_mod)

    # Bind NF4-quantized non-expert layers (shared_expert / self_attn / dense mlp)
    non_expert_nf4_scratch: List[Optional[torch.Tensor]] = [None]
    for mapped_pref, parts_dict in nf4_tensors.items():
        seg = mapped_pref.split(".")
        parent = model
        for p in seg[:-1]:
            parent = getattr(parent, p)
        qw = parts_dict["qweight"]
        sc = parts_dict["scales"]
        bs = dense_non_expert.pop(f"{mapped_pref}.bias", None)
        nf4_mod = ElasticNF4Linear(
            in_features=int(qw.shape[1] * 2),
            out_features=int(qw.shape[0]),
            has_bias=(bs is not None),
            group_size=ne_gs,
            scratch_holder=non_expert_nf4_scratch,
        )
        nf4_mod.qweight = qw
        nf4_mod.scales = sc
        nf4_mod.bias = bs
        setattr(parent, seg[-1], nf4_mod)

    # Assign standard non-expert parameters & buffers directly onto GPU modules
    for full_key, tensor in dense_non_expert.items():
        seg = full_key.split(".")
        parent = model
        for p in seg[:-1]:
            parent = getattr(parent, p)
        leaf = seg[-1]
        if leaf in parent._buffers:
            parent.register_buffer(leaf, tensor, persistent=True)
        else:
            setattr(parent, leaf, nn.Parameter(tensor, requires_grad=False))

    if nf4_tensors:
        # Fuse NF4 shared_expert (gate+up+SiLU -> single CUDA launch) when using SiLU activation
        shared_mid_holder: List[Optional[torch.Tensor]] = [None]
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            for layer in model.model.layers:
                mlp = getattr(layer, "mlp", None)
                se = getattr(mlp, "shared_expert", None) if mlp is not None else None
                if (
                    se is not None
                    and isinstance(getattr(se, "gate_proj", None), ElasticNF4Linear)
                    and isinstance(getattr(se, "up_proj", None), ElasticNF4Linear)
                    and isinstance(getattr(se, "down_proj", None), ElasticNF4Linear)
                    and (
                        isinstance(getattr(se, "act_fn", None), nn.SiLU)
                        or type(getattr(se, "act_fn", None)).__name__ in ("SiLUActivation", "SiLU")
                    )
                ):
                    mlp.shared_expert = ElasticNF4SwiGLUMLP(se, shared_mid_holder)
        # Return temporary quantization scratch blocks to CUDA before auto-sizing Tier-1 VRAM slots
        torch.cuda.empty_cache()

    if getattr(config, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        model.tie_weights()

    # 4. Auto-size Tier-1 VRAM slot count from remaining free VRAM after non-experts are resident
    if num_vram_slots is None:
        torch.cuda.synchronize(dev)
        free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
        if vram_budget_mb is not None:
            budget_bytes = int(vram_budget_mb * 1024 * 1024)
        else:
            if kv_reserve_mb is not None:
                reserve_bytes = max(0, int(kv_reserve_mb * 1024 * 1024))
            else:
                # Scale KV/activation headroom by GPU size (~614 MiB on 6 GiB, capped at 1150 MiB on >=12 GiB)
                reserve_bytes = min(int(1150 * 1024 * 1024), max(int(512 * 1024 * 1024), int(total_bytes * 0.10)))
            budget_bytes = max(0, free_bytes - reserve_bytes)
        num_vram_slots = max(16, budget_bytes // manifest.raw_expert_bytes)
        num_vram_slots = min(num_vram_slots, manifest.num_layers * manifest.num_experts)

    auto_pol: Optional[MoEAutoPolicy] = None
    if auto_calibrate:
        calib = calibrate_hardware(dev_id)
        auto_pol = calib.recommend_moe_policy(
            expert_raw_bytes=manifest.raw_expert_bytes,
            top_k=spec.num_experts_per_tok,
            num_layers=manifest.num_layers,
            num_experts=manifest.num_experts,
            num_vram_slots=num_vram_slots,
            quant=manifest.quant,
        )

    eff_cpu_fb = enable_cpu_fallback if enable_cpu_fallback is not None else (auto_pol.enable_cpu_fallback if auto_pol else True)
    eff_max_toks = cpu_fallback_max_tokens if cpu_fallback_max_tokens is not None else (auto_pol.cpu_fallback_max_tokens if auto_pol else 4)
    eff_coexec = cpu_coexec_cap if cpu_coexec_cap is not None else (auto_pol.cpu_coexec_cap if auto_pol else 0)
    if dynamic_coexec is not None:
        eff_dynamic = bool(dynamic_coexec)
    elif cpu_coexec_cap is not None:
        eff_dynamic = False
    else:
        eff_dynamic = bool(auto_pol.dynamic_coexec) if auto_pol else False
    eff_prepin_f = prepin_min_freq if prepin_min_freq is not None else (auto_pol.prepin_min_freq if auto_pol else 2)
    eff_cpu_dtype = cpu_compute_dtype if cpu_compute_dtype is not None else (auto_pol.torch_cpu_dtype() if auto_pol else None)
    eff_burst = auto_pol.prepin_pace_burst if auto_pol else 6
    eff_delay = auto_pol.prepin_pace_delay_us if auto_pol else 200
    eff_dma_ref = auto_pol.est_t_dma_ms if auto_pol else None
    eff_gpu_ref = auto_pol.est_t_gpu_1tok_ms if auto_pol else None
    eff_cpu_ref = auto_pol.est_t_cpu_1tok_ms if auto_pol else None

    cache = MoEExpertSlabCache(
        bin_path,
        manifest,
        device=dev,
        num_vram_slots=num_vram_slots,
        eviction_policy=eviction_policy,
        reclaim_wm_mb=reclaim_wm_mb,
        safe_wm_mb=safe_wm_mb,
        min_pinned_slabs=min_pinned_slabs,
        prepin_pace_burst=eff_burst,
        prepin_pace_delay_us=eff_delay,
        enable_cpu_fallback=eff_cpu_fb,
        cpu_fallback_max_tokens=eff_max_toks,
        cpu_coexec_cap=eff_coexec,
        dynamic_coexec=eff_dynamic,
        prepin_min_freq=eff_prepin_f,
        cpu_compute_dtype=eff_cpu_dtype,
        cpu_workers=cpu_workers,
        dma_ref_ms=eff_dma_ref,
        gpu_ref_ms=eff_gpu_ref,
        cpu_ref_ms=eff_cpu_ref,
    )
    cache.auto_policy = auto_pol
    cache.arch_spec = spec

    # 5. Swap routed experts on every MoE layer (preserving shared_expert, router gate, and dense layers)
    default_act_fn = ACT2FN[getattr(config, "hidden_act", "silu")]
    for moe_lidx, model_lidx in enumerate(spec.moe_layer_indices):
        layer = model.model.layers[model_lidx]
        mlp_mod = get_layer_mlp_module(layer, spec)
        if mlp_mod is None or not hasattr(mlp_mod, spec.experts_attr):
            raise RuntimeError(
                f"Layer {model_lidx} expected MoE module with .{spec.experts_attr}, found {type(mlp_mod).__name__}"
            )
        orig_experts = getattr(mlp_mod, spec.experts_attr)
        act_fn = getattr(orig_experts, "act_fn", default_act_fn)
        elastic_experts = ElasticMoEExperts(moe_lidx, cache, act_fn)
        setattr(mlp_mod, spec.experts_attr, elastic_experts)
        if spec.has_shared_expert:
            _attach_shared_expert_dma_overlap(mlp_mod, elastic_experts)

    # Sanity check: zero remaining meta parameters
    meta_left = [n for n, p in model.named_parameters() if p.is_meta]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta parameters remain: {meta_left[:5]}")

    if preload_if_fits and cache.num_cache_slots >= manifest.num_layers * manifest.num_experts:
        cache.preload_all_vram()
    elif warm_tier2_if_fits:
        cache.warm_tier2_async()

    return model, cache
