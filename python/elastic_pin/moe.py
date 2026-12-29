"""3-Tier MoE Expert Slab Cache with LFU-Decay & Non-blocking Hybrid GPU/CPU Execution."""

from __future__ import annotations

import concurrent.futures
import ctypes
import glob
import hashlib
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
    HAS_TRITON as HAS_NF4_TRITON,
    dequantize_nf4_ref,
    nf4_gemv,
    nf4_linear_dequant,
    nf4_moe_fused_swiglu,
    quantize_nf4_groupwise,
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
    quant: str = "none"  # "none" | "nf4"
    group_size: int = 64
    gate_up_scales_bytes: int = 0
    down_scales_bytes: int = 0

    def expert_offset(self, layer_idx: int, expert_idx: int) -> int:
        linear_idx = layer_idx * self.num_experts + expert_idx
        return linear_idx * self.aligned_expert_bytes

    def to_dict(self) -> dict:
        return {
            "format": "elastic_pin_moe_v2" if self.quant != "none" else "elastic_pin_moe_v1",
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "hidden_dim": self.hidden_dim,
            "intermediate_dim": self.intermediate_dim,
            "dtype": self.dtype,
            "quant": self.quant,
            "group_size": self.group_size,
            "slab_align_bytes": self.slab_align_bytes,
            "gate_up_bytes": self.gate_up_bytes,
            "gate_up_scales_bytes": self.gate_up_scales_bytes,
            "down_bytes": self.down_bytes,
            "down_scales_bytes": self.down_scales_bytes,
            "raw_expert_bytes": self.raw_expert_bytes,
            "aligned_expert_bytes": self.aligned_expert_bytes,
            "total_file_bytes": self.total_file_bytes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MoEManifest":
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
) -> MoEManifest:
    quant_mode = quant.lower()
    if quant_mode not in ("none", "nf4"):
        raise ValueError(f"Unsupported MoE quant mode: {quant!r} (expected 'none' or 'nf4')")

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

        # Tier-1: Contiguous pre-allocated VRAM Slot Buffer (zero-copy views for FP16 or NF4)
        gu_nbytes = manifest.gate_up_bytes
        gu_s_nbytes = manifest.gate_up_scales_bytes
        dn_nbytes = manifest.down_bytes
        dn_s_nbytes = manifest.down_scales_bytes
        raw_nbytes = manifest.raw_expert_bytes
        self._vram_buffer = torch.empty(
            (self.num_vram_slots, raw_nbytes), dtype=torch.uint8, device=self.device
        )
        self._vram_f16_view: Optional[torch.Tensor] = (
            self._vram_buffer.view(torch.float16)
            if (self.quant_mode == "nf4" and raw_nbytes % 2 == 0)
            else None
        )
        self._slots: List[_VramSlot] = []
        for sid in range(self.num_vram_slots):
            row = self._vram_buffer[sid]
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
                    ready_event=torch.cuda.Event(),
                    last_use_event=torch.cuda.Event(),
                )
            )

        self._key_to_slot: Dict[Tuple[int, int], int] = {}
        self._free_slots: List[int] = list(range(self.num_cache_slots - 1, -1, -1))
        self._scratch_slots: List[_VramSlot] = self._slots[self.num_cache_slots :]
        self._scratch_cursor = 0
        self._lfu_freq: Dict[Tuple[int, int], int] = {}
        self._lfu_seq: Dict[Tuple[int, int], int] = {}
        self._access_seq = 0
        self._decay_counter = 0

        # Tier-3: Zero-copy shared host views over ElasticPinPool's aligned_base_ (eliminates DONTNEED page faults!)
        self._host_base_ptr = self.pool.host_base_ptr
        self._cpu_views: Dict[Tuple[int, int], Tuple] = {}
        self._is_fully_preloaded = False
        self._is_contiguous_vram = False
        self._layer_vram_views: List[torch.Tensor] = []
        self._layer_vram_f16_views: List[torch.Tensor] = []
        self._fused_mid_holder: List[Optional[torch.Tensor]] = [None]
        self._fused_out_buf: Optional[torch.Tensor] = None
        self._slot_stage_cap: List[int] = [0, 0]
        self._slot_idx_cpu: List[Optional[torch.Tensor]] = [None, None]
        self._slot_wt_cpu: List[Optional[torch.Tensor]] = [None, None]
        self._slot_idx_gpu: List[Optional[torch.Tensor]] = [None, None]
        self._slot_wt_gpu: List[Optional[torch.Tensor]] = [None, None]
        self._enable_fused_3tier = True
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

    def _next_scratch_slot(self) -> Optional[_VramSlot]:
        if not self._scratch_slots:
            return None
        slot = self._scratch_slots[self._scratch_cursor % len(self._scratch_slots)]
        self._scratch_cursor += 1
        return slot

    def _alloc_or_evict_slot(
        self,
        protected_keys: set,
        incoming_key: Optional[Tuple[int, int]] = None,
        allow_scratch: bool = True,
    ) -> Tuple[Optional[_VramSlot], bool]:
        """Return (slot, should_admit_to_cache). Uses scratch slot when incoming freq < victim freq."""
        if self._free_slots:
            sid = self._free_slots.pop()
            return self._slots[sid], True

        victim_key = None
        victim_rank = None
        use_lru = self.eviction_policy == "lru"
        for k in self._key_to_slot:
            if k in protected_keys:
                continue
            rank = (0, self._lfu_seq.get(k, 0)) if use_lru else (self._lfu_freq.get(k, 0), self._lfu_seq.get(k, 0))
            if victim_rank is None or rank < victim_rank:
                victim_rank = rank
                victim_key = k

        if victim_key is None:
            if allow_scratch:
                sc = self._next_scratch_slot()
                if sc is not None:
                    return sc, False
            return None, False

        # Frequency-gated LFU admission: never let a cold expert evict a hotter VRAM resident!
        if not use_lru and allow_scratch and self._scratch_slots and incoming_key is not None:
            inc_freq = self._lfu_freq.get(incoming_key, 1)
            vic_freq = victim_rank[0]
            if inc_freq < vic_freq:
                return self._next_scratch_slot(), False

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
                    self._key_to_slot[key] = sid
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
        min_f: Optional[int] = None
        for k in self._key_to_slot:
            if k in protected_keys:
                continue
            f = self._lfu_freq.get(k, 0)
            if min_f is None or f < min_f:
                min_f = f
        return min_f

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
            return out if out.dtype == hidden_states.dtype else out.to(hidden_states.dtype)

        can_fuse_3tier = (
            self._enable_fused_3tier
            and self.quant_mode == "nf4"
            and self._vram_f16_view is not None
            and HAS_NF4_TRITON
            and hidden_states.is_cuda
            and _is_silu_fn(act_fn)
            and ((self.group_size // 2) & ((self.group_size // 2) - 1)) == 0
            and (self.manifest.gate_up_bytes % 2 == 0)
            and ((self.manifest.gate_up_bytes + self.manifest.gate_up_scales_bytes + self.manifest.down_bytes) % 2 == 0)
        )
        final_hidden_states = torch.empty_like(hidden_states) if can_fuse_3tier else torch.zeros_like(hidden_states)
        compute_stream = torch.cuda.current_stream(self.device)

        # Tiny D2H: 8 ints + 8 floats (~96 bytes total)
        idx_list = top_k_index[0].detach().to("cpu", non_blocking=False).tolist()
        wt_list = top_k_weights[0].detach().to(device="cpu", dtype=torch.float32, non_blocking=False).tolist()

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
                slot, admit = self._alloc_or_evict_slot(protected_keys, incoming_key=key, allow_scratch=True)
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
                        self._key_to_slot[key] = slot.slot_id
                        protected_keys.add(key)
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

                slot, admit = self._alloc_or_evict_slot(protected_keys, incoming_key=key, allow_scratch=True)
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
                        self._key_to_slot[key] = slot.slot_id
                        protected_keys.add(key)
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
                slot, admit = self._alloc_or_evict_slot(protected_keys, incoming_key=key, allow_scratch=True)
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
                    self._key_to_slot[key] = slot.slot_id
                    protected_keys.add(key)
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

            fused_common = dict(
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
                s_idx, s_wt = self._stage_slot_pair(0, tier1_hits)
                nf4_moe_fused_swiglu(
                    hidden_states,
                    s_idx,
                    s_wt,
                    self._vram_buffer,
                    self._vram_f16_view,
                    out=fused_out,
                    accum=False,
                    **fused_common,
                )
                for _, _, slot in tier1_hits:
                    slot.last_use_event.record(compute_stream)
                out_initialized = True

            # Phase 2: wait for Tier-2 DMA slots, then accumulate all ready misses in 2 kernels
            if tier2_dma_ready:
                for _, _, slot in tier2_dma_ready:
                    compute_stream.wait_event(slot.ready_event)
                s_idx, s_wt = self._stage_slot_pair(1, tier2_dma_ready)
                nf4_moe_fused_swiglu(
                    hidden_states,
                    s_idx,
                    s_wt,
                    self._vram_buffer,
                    self._vram_f16_view,
                    out=fused_out,
                    accum=out_initialized,
                    **fused_common,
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
                    self._key_to_slot[key] = slot.slot_id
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
    ) -> torch.Tensor:
        """Execute all routed experts for one layer across Tier-1 VRAM, Tier-2 Pinned DMA, and Tier-3 CPU."""
        num_tokens = hidden_states.shape[0]
        if num_tokens == 1:
            return self._forward_decode_single_token(
                layer_idx, hidden_states, top_k_index, top_k_weights, act_fn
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

        raw_nbytes = self.manifest.raw_expert_bytes
        h2d_ptr = self.pool.h2d_stream_ptr

        for eidx in misses:
            key = (layer_idx, eidx)
            off = self.manifest.expert_offset(layer_idx, eidx)
            slot, admit = self._alloc_or_evict_slot(protected_keys, incoming_key=key, allow_scratch=True)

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
                        self._key_to_slot[key] = slot.slot_id
                        protected_keys.add(key)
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
                    self._key_to_slot[key] = slot.slot_id
                    protected_keys.add(key)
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
            empty_prot: set = set()
            for eidx in deferred_blocking:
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
                    self._key_to_slot[key] = slot.slot_id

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
        if hasattr(self, "_free_slots"):
            self._free_slots.clear()
        if hasattr(self, "_scratch_slots"):
            self._scratch_slots.clear()
        if hasattr(self, "_slots"):
            self._slots.clear()
        if hasattr(self, "_layer_vram_f16_views"):
            self._layer_vram_f16_views.clear()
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
    ) -> torch.Tensor:
        return self.cache.forward_layer_experts(
            self.layer_idx, hidden_states, top_k_index, top_k_weights, self.act_fn
        )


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
