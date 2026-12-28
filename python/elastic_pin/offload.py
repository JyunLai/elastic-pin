"""Generic nn.Module offloading with size-aware partitioning and trace-driven double buffering."""

import gc
import mmap
import os
import time
import uuid
import warnings
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn

from ._native import ElasticPinPool, HardwareInfo, PoolStats, detect_hardware
from .codecs.base import DenseLayerBinding, resolve_submodule
from .engine import _malloc_trim, get_host_ram_telemetry
from .packer import SLAB_ALIGN, TENSOR_ALIGN, _align_up, _write_tensor_aligned

_NON_CALLABLE_CONTAINERS = (
    nn.ModuleList,
    nn.ModuleDict,
    nn.ParameterList,
    nn.ParameterDict,
)


def _parse_dtype(dtype: Optional[Union[str, torch.dtype]]) -> Optional[torch.dtype]:
    if dtype is None:
        return None
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).strip().lower()
    mapping = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    return mapping[key]


def _target_tensor_dtype(t: torch.Tensor, target_dtype: Optional[torch.dtype]) -> torch.dtype:
    if target_dtype is not None and t.is_floating_point():
        return target_dtype
    return t.dtype


def _tensor_nbytes(t: torch.Tensor, target_dtype: Optional[torch.dtype]) -> int:
    dt = _target_tensor_dtype(t, target_dtype)
    elem_size = torch.empty((), dtype=dt).element_size()
    return t.numel() * elem_size


def _collect_direct_tensors(mod: nn.Module) -> List[Tuple[str, torch.Tensor, bool]]:
    """Return direct (attr_name, live_param_or_buf, is_buffer) entries on a single module."""
    out: List[Tuple[str, torch.Tensor, bool]] = []
    for name, p in mod._parameters.items():
        if p is not None and p.numel() > 0:
            out.append((name, p, False))
    for name, b in mod._buffers.items():
        if b is not None and b.numel() > 0:
            out.append((name, b, True))
    return out


def _estimate_aligned_block_bytes(
    mod: nn.Module,
    target_dtype: Optional[torch.dtype],
) -> int:
    rel = 0
    for _, sub in mod.named_modules():
        for _, t, _ in _collect_direct_tensors(sub):
            rel = _align_up(rel, TENSOR_ALIGN) + _tensor_nbytes(t, target_dtype)
    return rel


@dataclass
class BlockSpec:
    block_idx: int
    name: str
    module: nn.Module
    estimated_bytes: int


def partition_module(
    root: nn.Module,
    *,
    min_block_mb: float = 4.0,
    max_block_mb: float = 128.0,
    target_dtype: Optional[torch.dtype] = None,
) -> List[BlockSpec]:
    """
    Partition an arbitrary nn.Module into disjoint, callable offload blocks sized
    between min_block_mb and max_block_mb (atomic leaves exceeding max_block_mb
    are still selected). Non-callable containers (ModuleList/ModuleDict) are always
    traversed into children, and subtrees referencing shared/tied tensors stay resident.
    """
    min_bytes = max(1, int(min_block_mb * 1024 * 1024))
    max_bytes = max(min_bytes, int(max_block_mb * 1024 * 1024))

    # 1. Detect shared tensors (tied weights) and duplicate module references
    tensor_ref_counts: Dict[int, int] = {}
    mod_ref_counts: Dict[int, int] = {}

    def _scan(mod: nn.Module) -> None:
        mid = id(mod)
        mod_ref_counts[mid] = mod_ref_counts.get(mid, 0) + 1
        if mod_ref_counts[mid] > 1:
            return
        for _, t, _ in _collect_direct_tensors(mod):
            tid = id(t)
            tensor_ref_counts[tid] = tensor_ref_counts.get(tid, 0) + 1
        for child in mod.children():
            _scan(child)

    _scan(root)
    shared_tensor_ids: Set[int] = {tid for tid, cnt in tensor_ref_counts.items() if cnt > 1}
    shared_mod_ids: Set[int] = {mid for mid, cnt in mod_ref_counts.items() if cnt > 1}

    # 2. Compute per-subtree total bytes & shared-reference flags
    subtree_bytes: Dict[int, int] = {}
    subtree_has_shared: Dict[int, bool] = {}

    def _measure(mod: nn.Module) -> Tuple[int, bool]:
        mid = id(mod)
        if mid in subtree_bytes:
            return subtree_bytes[mid], subtree_has_shared[mid]
        total = 0
        has_shared = mid in shared_mod_ids
        for _, t, _ in _collect_direct_tensors(mod):
            total += _tensor_nbytes(t, target_dtype)
            if id(t) in shared_tensor_ids:
                has_shared = True
        for child in mod.children():
            cb, cs = _measure(child)
            total += cb
            has_shared = has_shared or cs
        subtree_bytes[mid] = total
        subtree_has_shared[mid] = has_shared
        return total, has_shared

    _measure(root)

    # 3. Recursively select disjoint callable offload blocks
    selected: List[BlockSpec] = []

    def _visit(name: str, mod: nn.Module, is_root: bool) -> int:
        children = list(mod.named_children())
        size_b = subtree_bytes[id(mod)]
        has_shared = subtree_has_shared[id(mod)]

        if size_b < min_bytes:
            return 0

        is_container = isinstance(mod, _NON_CALLABLE_CONTAINERS)

        # Always recurse into root or non-callable containers (ModuleList/ModuleDict)
        if is_root or is_container:
            if not children:
                return 0
            count = 0
            for cname, child in children:
                child_path = f"{name}.{cname}" if name else cname
                count += _visit(child_path, child, is_root=False)
            return count

        # If this module fits within max_bytes and has no shared weights, take it whole
        if size_b <= max_bytes and not has_shared:
            est = _estimate_aligned_block_bytes(mod, target_dtype)
            selected.append(BlockSpec(len(selected), name, mod, est))
            return 1

        # Otherwise split into children if possible
        if children:
            count = 0
            for cname, child in children:
                child_path = f"{name}.{cname}" if name else cname
                count += _visit(child_path, child, is_root=False)
            # Fallback: if all children were below min_bytes, select this parent instead
            if count == 0 and not has_shared:
                est = _estimate_aligned_block_bytes(mod, target_dtype)
                selected.append(BlockSpec(len(selected), name, mod, est))
                return 1
            return count

        # Atomic leaf larger than max_bytes: offload as a single block unless shared
        if not has_shared:
            est = _estimate_aligned_block_bytes(mod, target_dtype)
            selected.append(BlockSpec(len(selected), name, mod, est))
            return 1
        return 0

    _visit("", root, is_root=True)
    return selected


def _unlink_silent(path_str: Optional[str]) -> None:
    if path_str:
        try:
            os.unlink(path_str)
        except OSError:
            pass


class ElasticOffloadHandle:
    """
    Runtime controller for generic nn.Module elastic offloading.
    Manages the 2 MiB-aligned arena, double-buffered GPU slots, trace-driven
    prefetch scheduler, and clean teardown via close() or context manager.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        device: Union[int, str, torch.device] = "cuda:0",
        dtype: Optional[Union[str, torch.dtype]] = None,
        max_block_mb: float = 128.0,
        min_block_mb: float = 4.0,
        resident_blocks: Union[str, int] = "auto",
        vram_headroom_mb: float = 1400.0,
        backend: str = "elastic_pin",
        enable_bg_daemon: bool = True,
        eviction_policy: str = "cyclic_min",
        lookahead_blocks: int = 2,
        cache_dir: Optional[Union[str, Path]] = None,
        verbose: bool = True,
    ):
        if backend not in ("elastic_pin", "pageable"):
            raise ValueError("backend must be 'elastic_pin' or 'pageable'")

        t0 = time.perf_counter()
        self.model = model
        self.device = torch.device(device if isinstance(device, (str, torch.device)) else f"cuda:{device}")
        if self.device.type != "cuda":
            raise ValueError(f"ElasticOffloadHandle requires a CUDA device, got {self.device}")
        self.device_id = self.device.index if self.device.index is not None else torch.cuda.current_device()
        torch.cuda.set_device(self.device_id)

        self.hw: HardwareInfo = detect_hardware(self.device_id)
        self.target_dtype = _parse_dtype(dtype)
        self.backend = backend
        self.eviction_policy = eviction_policy
        self.lookahead_blocks = max(1, int(lookahead_blocks))
        self._closed = False

        # Lifecycle resources initialized upfront for safe close() on partial init failure
        self.pool: Optional[ElasticPinPool] = None
        self._pageable_file = None
        self._pageable_mmap = None
        self._ext_h2d_stream = None
        self._hooks: List[Any] = []
        self._arena_path: Optional[Path] = None
        self._ephemeral_finalizer = None
        self._slot_bufs: List[torch.Tensor] = []
        self._ev_h2d_done: List[torch.cuda.Event] = []
        self._ev_compute_done: List[torch.cuda.Event] = []
        self._slot_owner: List[int] = [-1, -1]
        self._slot_used: List[bool] = [False, False]
        self._active_slot_stack: List[int] = []
        self._bindings: Dict[int, List[DenseLayerBinding]] = {}
        self._blocks_meta: List[Dict[str, Any]] = []

        # Trace-driven prefetch scheduler state
        self._predicted_trace: List[int] = []
        self._current_trace: List[int] = []
        self._cursor: int = 0
        self._next_slot: int = 0
        self.trace_hits: int = 0
        self.trace_misses: int = 0

        # 1. Partition model into disjoint callable blocks
        self.blocks: List[BlockSpec] = partition_module(
            model,
            min_block_mb=min_block_mb,
            max_block_mb=max_block_mb,
            target_dtype=self.target_dtype,
        )

        # Identify all submodules belonging to selected candidate blocks
        block_member_ids: Set[int] = set()
        for blk in self.blocks:
            for sub in blk.module.modules():
                block_member_ids.add(id(sub))

        # 2. Move always-resident (non-block) tensors to GPU first, preserving weight tying
        moved_map: Dict[int, Tuple[torch.Tensor, Any]] = {}
        for _, mod in model.named_modules():
            if id(mod) in block_member_ids:
                continue
            for attr, t, is_buf in _collect_direct_tensors(mod):
                tid = id(t)
                if tid in moved_map:
                    gpu_obj = moved_map[tid][1]
                else:
                    dt = _target_tensor_dtype(t, self.target_dtype)
                    gpu_t = t.detach().to(device=self.device, dtype=dt, non_blocking=False)
                    gpu_obj = gpu_t if is_buf else nn.Parameter(gpu_t, requires_grad=False)
                    moved_map[tid] = (t, gpu_obj)
                if is_buf:
                    mod._buffers[attr] = gpu_obj
                else:
                    mod._parameters[attr] = gpu_obj
        moved_map.clear()

        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

        # 3. Decide resident vs offloaded blocks using size-aware VRAM budgeting
        self.resident_block_ids: List[int] = []
        self.offloaded_block_ids: List[int] = []

        if self.blocks:
            if resident_blocks == "auto":
                free_b, _ = torch.cuda.mem_get_info(self.device)
                free_mb = free_b / (1024.0 * 1024.0)
                max_blk_mb = max(b.estimated_bytes for b in self.blocks) / (1024.0 * 1024.0)
                # First check if all blocks fit with headroom without needing double buffers
                total_blk_mb = sum(b.estimated_bytes for b in self.blocks) / (1024.0 * 1024.0)
                if total_blk_mb <= max(0.0, free_mb - vram_headroom_mb):
                    self.resident_block_ids = [b.block_idx for b in self.blocks]
                else:
                    usable_mb = max(0.0, free_mb - 2.0 * max_blk_mb - vram_headroom_mb)
                    cum_mb = 0.0
                    for blk in self.blocks:
                        b_mb = blk.estimated_bytes / (1024.0 * 1024.0)
                        if cum_mb + b_mb <= usable_mb:
                            self.resident_block_ids.append(blk.block_idx)
                            cum_mb += b_mb
                        else:
                            self.offloaded_block_ids.append(blk.block_idx)
            else:
                n_res = min(len(self.blocks), max(0, int(resident_blocks)))
                self.resident_block_ids = [b.block_idx for b in self.blocks[:n_res]]
                self.offloaded_block_ids = [b.block_idx for b in self.blocks[n_res:]]

        # Move resident blocks onto GPU
        for bid in self.resident_block_ids:
            blk = self.blocks[bid]
            for _, sub in blk.module.named_modules():
                for attr, t, is_buf in _collect_direct_tensors(sub):
                    dt = _target_tensor_dtype(t, self.target_dtype)
                    gpu_t = t.detach().to(device=self.device, dtype=dt, non_blocking=False)
                    if is_buf:
                        sub._buffers[attr] = gpu_t
                    else:
                        sub._parameters[attr] = nn.Parameter(gpu_t, requires_grad=False)

        # 4. Pack offloaded blocks into a 2 MiB-aligned disk-backed arena & free CPU RAM
        self.total_arena_bytes = 0
        self.max_block_bytes = 0

        if self.offloaded_block_ids:
            is_ephemeral = cache_dir is None
            arena_dir = Path(cache_dir) if cache_dir is not None else (Path.home() / ".cache" / "elastic_pin" / "ephemeral")
            arena_dir.mkdir(parents=True, exist_ok=True)
            self._arena_path = arena_dir / f"module_arena_{os.getpid()}_{uuid.uuid4().hex[:10]}.bin"
            if is_ephemeral:
                self._ephemeral_finalizer = weakref.finalize(self, _unlink_silent, str(self._arena_path))

            cur_file_off = 0
            with open(self._arena_path, "wb") as f:
                for bid in self.offloaded_block_ids:
                    blk = self.blocks[bid]
                    aligned_start = _align_up(cur_file_off, SLAB_ALIGN)
                    if aligned_start > cur_file_off:
                        f.write(b"\x00" * (aligned_start - cur_file_off))
                        cur_file_off = aligned_start

                    block_start = cur_file_off
                    layer_rel = 0
                    tensors_meta = []

                    for rel_mod_name, sub in blk.module.named_modules():
                        for attr, t, is_buf in _collect_direct_tensors(sub):
                            dt = _target_tensor_dtype(t, self.target_dtype)
                            t_cpu = t.detach().to(device="cpu", dtype=dt).contiguous()
                            t_off, nbytes, layer_rel, cur_file_off = _write_tensor_aligned(
                                f, t_cpu, layer_rel, cur_file_off
                            )
                            full_rel = f"{rel_mod_name}.{attr}" if rel_mod_name else attr
                            tensors_meta.append({
                                "name": full_rel,
                                "offset": t_off,
                                "nbytes": nbytes,
                                "dtype": str(t_cpu.dtype).replace("torch.", ""),
                                "shape": list(t_cpu.shape),
                                "is_buf": is_buf,
                            })
                            # Release original CPU storage immediately as we pack
                            empty_placeholder = torch.empty(0, dtype=dt, device="cpu")
                            if is_buf:
                                sub._buffers[attr] = empty_placeholder
                            else:
                                sub._parameters[attr] = nn.Parameter(empty_placeholder, requires_grad=False)
                            del t_cpu

                    self._blocks_meta.append({
                        "block_idx": bid,
                        "name": blk.name,
                        "file_offset": block_start,
                        "nbytes": layer_rel,
                        "tensors": tensors_meta,
                    })

                final_len = _align_up(cur_file_off, 4096)
                if final_len > cur_file_off:
                    f.write(b"\x00" * (final_len - cur_file_off))
                self.total_arena_bytes = final_len

            self._meta_by_bid: Dict[int, Dict[str, Any]] = {
                m["block_idx"]: m for m in self._blocks_meta
            }
            self.max_block_bytes = max(m["nbytes"] for m in self._blocks_meta)

            # Reclaim freed CPU heap back to OS before allocating GPU slots & slab pool
            ram_pre = get_host_ram_telemetry()
            gc.collect()
            _malloc_trim()
            ram_post = get_host_ram_telemetry()
            self._trim_reclaimed_mb = max(0.0, ram_pre["rss_mb"] - ram_post["rss_mb"])

            # 5. Allocate fixed GPU double-buffer slots & pre-build zero-copy views
            self._slot_bufs = [
                torch.empty(self.max_block_bytes, dtype=torch.uint8, device=self.device)
                for _ in range(2)
            ]
            self._ev_h2d_done = [torch.cuda.Event(enable_timing=False) for _ in range(2)]
            self._ev_compute_done = [torch.cuda.Event(enable_timing=False) for _ in range(2)]

            for m in self._blocks_meta:
                bid = m["block_idx"]
                bmod = self.blocks[bid].module
                slot_bindings: List[DenseLayerBinding] = []
                for s in range(2):
                    entries = []
                    buf = self._slot_bufs[s]
                    for tm in m["tensors"]:
                        parent, attr = resolve_submodule(bmod, tm["name"])
                        is_buf = bool(tm["is_buf"])
                        tdtype = getattr(torch, tm["dtype"])
                        tshape = tuple(tm["shape"])
                        off = int(tm["offset"])
                        nb = int(tm["nbytes"])
                        v = buf[off : off + nb].view(tdtype).view(tshape)
                        obj = v if is_buf else nn.Parameter(v, requires_grad=False)
                        entries.append((parent, attr, is_buf, obj))
                    slot_bindings.append(DenseLayerBinding(entries))
                self._bindings[bid] = slot_bindings

            # 6. Initialize streaming backend
            if self.backend == "elastic_pin":
                total_slabs = max(1, (self.total_arena_bytes + SLAB_ALIGN - 1) // SLAB_ALIGN)
                slabs_per_blk = max(1, (self.max_block_bytes + SLAB_ALIGN - 1) // SLAB_ALIGN)
                self.pool = ElasticPinPool(
                    file_path=str(self._arena_path),
                    device_id=self.device_id,
                    min_pinned_slabs=min(64, slabs_per_blk * 2, total_slabs),
                    enable_bg_daemon=enable_bg_daemon,
                    prepin_pace_burst=0,
                    prepin_pace_delay_us=0,
                    eviction_policy=self.eviction_policy,
                )
                self._ext_h2d_stream = torch.cuda.ExternalStream(self.pool.h2d_stream_ptr)
                for bid in self.offloaded_block_ids[: self.lookahead_blocks]:
                    bm = self._meta_by_bid[bid]
                    self.pool.prepin_range_async(bm["file_offset"], bm["nbytes"])
            else:
                self._pageable_file = open(self._arena_path, "rb")
                self._pageable_mmap = mmap.mmap(
                    self._pageable_file.fileno(), 0, access=mmap.ACCESS_READ
                )

            self._install_hooks()
        else:
            self._meta_by_bid = {}
            self._trim_reclaimed_mb = 0.0

        torch.cuda.synchronize(self.device)
        self.setup_seconds = time.perf_counter() - t0
        if verbose:
            alloc_mb = torch.cuda.memory_allocated(self.device) / (1024.0 * 1024.0)
            ram_now = get_host_ram_telemetry()
            print(
                f"[elastic-pin] Offload ready on {self.hw.gpu_name} | backend={self.backend} | "
                f"blocks={len(self.resident_block_ids)} resident + {len(self.offloaded_block_ids)} streamed "
                f"(max_blk={self.max_block_bytes / (1024**2):.1f} MiB, arena={self.total_arena_bytes / (1024**3):.2f} GiB) | "
                f"VRAM={alloc_mb:.0f}/{self.hw.vram_total_mb:.0f} MiB | "
                f"HostRSS={ram_now['rss_mb']:.0f} MiB (trimmed {self._trim_reclaimed_mb:.0f} MiB) | "
                f"setup={self.setup_seconds:.2f}s"
            )

    def _copy_block_to_slot(self, bid: int, slot: int) -> None:
        bm = self._meta_by_bid[bid]
        off = int(bm["file_offset"])
        nb = int(bm["nbytes"])
        if self.backend == "elastic_pin":
            if self._slot_used[slot]:
                self._ext_h2d_stream.wait_event(self._ev_compute_done[slot])
            self.pool.copy_to_device_async(
                byte_offset=off,
                num_bytes=nb,
                dst_gpu_ptr=self._slot_bufs[slot].data_ptr(),
                cuda_stream_ptr=self.pool.h2d_stream_ptr,
            )
            self._ev_h2d_done[slot].record(self._ext_h2d_stream)
            self._slot_owner[slot] = bid
            self._slot_used[slot] = False
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                cpu_slice = torch.frombuffer(self._pageable_mmap, dtype=torch.uint8, count=nb, offset=off)
            self._slot_bufs[slot][:nb].copy_(cpu_slice, non_blocking=False)
            self._slot_owner[slot] = bid

    def _pick_free_slot(self) -> int:
        active = set(self._active_slot_stack)
        cand = self._next_slot
        if cand in active:
            cand = 1 - cand
        self._next_slot = 1 - cand
        return cand

    def _install_hooks(self) -> None:
        def _root_pre_hook(_mod, _args):
            self._current_trace.clear()
            self._active_slot_stack.clear()
            self._cursor = 0
            if self.backend == "elastic_pin" and self._predicted_trace:
                first_bid = self._predicted_trace[0]
                if first_bid not in self._slot_owner:
                    self._copy_block_to_slot(first_bid, 0)
                    self._next_slot = 1
                n_pred = len(self._predicted_trace)
                for k in range(1, min(n_pred, self.lookahead_blocks + 1)):
                    bm = self._meta_by_bid[self._predicted_trace[k]]
                    self.pool.prepin_range_async(bm["file_offset"], bm["nbytes"])

        def _root_post_hook(_mod, _args, _out):
            if self._current_trace:
                self._predicted_trace = list(self._current_trace)

        self._hooks.append(self.model.register_forward_pre_hook(_root_pre_hook))
        self._hooks.append(self.model.register_forward_hook(_root_post_hook))

        for bid in self.offloaded_block_ids:
            bmod = self.blocks[bid].module

            def _make_pre(block_id: int):
                def _pre(_mod, _args):
                    self._current_trace.append(block_id)

                    # 1. Locate block in GPU double-buffer slots or perform on-demand copy
                    if self._slot_owner[0] == block_id:
                        slot = 0
                        hit = True
                    elif self._slot_owner[1] == block_id:
                        slot = 1
                        hit = True
                    else:
                        slot = self._pick_free_slot()
                        self._copy_block_to_slot(block_id, slot)
                        hit = False

                    if self._predicted_trace:
                        if hit:
                            self.trace_hits += 1
                        else:
                            self.trace_misses += 1

                    if self.backend == "elastic_pin":
                        cur_stream = torch.cuda.current_stream(self.device)
                        cur_stream.wait_event(self._ev_h2d_done[slot])

                    self._bindings[block_id][slot].apply()
                    self._active_slot_stack.append(slot)

                    # 2. Advance trace cursor & overlap next block's H2D + lookahead pre-pin
                    if self.backend == "elastic_pin" and self._predicted_trace:
                        pred = self._predicted_trace
                        n_pred = len(pred)
                        if self._cursor < n_pred and pred[self._cursor] == block_id:
                            self._cursor += 1
                        else:
                            # Resynchronize cursor after a dynamic branch deviation
                            for idx in range(self._cursor + 1, n_pred):
                                if pred[idx] == block_id:
                                    self._cursor = idx + 1
                                    break

                        if self._cursor < n_pred:
                            next_bid = pred[self._cursor]
                            other_slot = 1 - slot
                            if (
                                next_bid != block_id
                                and self._slot_owner[other_slot] != next_bid
                                and other_slot not in self._active_slot_stack
                            ):
                                self._copy_block_to_slot(next_bid, other_slot)

                            look_idx = (self._cursor + self.lookahead_blocks - 1) % n_pred
                            bm = self._meta_by_bid[pred[look_idx]]
                            self.pool.prepin_range_async(bm["file_offset"], bm["nbytes"])

                return _pre

            def _make_post():
                def _post(_mod, _args, _out):
                    if self._active_slot_stack:
                        slot = self._active_slot_stack.pop()
                        if self.backend == "elastic_pin":
                            cur_stream = torch.cuda.current_stream(self.device)
                            self._ev_compute_done[slot].record(cur_stream)
                            self._slot_used[slot] = True

                return _post

            self._hooks.append(bmod.register_forward_pre_hook(_make_pre(bid)))
            self._hooks.append(bmod.register_forward_hook(_make_post()))

    def pool_stats(self) -> Optional[PoolStats]:
        if self.pool is None:
            return None
        self.pool.poll_events()
        return self.pool.stats()

    def stats(self) -> Dict[str, Any]:
        total_trace_ops = self.trace_hits + self.trace_misses
        info: Dict[str, Any] = {
            "backend": self.backend,
            "num_total_blocks": len(self.blocks),
            "num_resident_blocks": len(self.resident_block_ids),
            "num_offloaded_blocks": len(self.offloaded_block_ids),
            "arena_bytes": self.total_arena_bytes,
            "max_block_bytes": self.max_block_bytes,
            "trace_len": len(self._predicted_trace),
            "trace_hits": self.trace_hits,
            "trace_misses": self.trace_misses,
            "trace_hit_rate_pct": (100.0 * self.trace_hits / total_trace_ops) if total_trace_ops > 0 else 0.0,
            "host_ram": get_host_ram_telemetry(),
        }
        st = self.pool_stats()
        if st is not None:
            info["pool"] = {
                "cache_hits": st.cache_hits,
                "demand_pins": st.demand_pins,
                "bg_prepins": st.bg_prepins,
                "bg_reclaims": st.bg_reclaims,
                "dma_leases": st.dma_leases,
                "pinned_mb": st.pinned_slabs * 2.0,
            }
        return info

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._bindings.clear()
        self._slot_bufs.clear()
        if self.pool is not None:
            self.pool.close()
            self.pool = None
        if self._pageable_mmap is not None:
            self._pageable_mmap.close()
            self._pageable_mmap = None
        if self._pageable_file is not None:
            self._pageable_file.close()
            self._pageable_file = None
        if self._ephemeral_finalizer is not None:
            self._ephemeral_finalizer()
            self._ephemeral_finalizer = None

    def __enter__(self) -> "ElasticOffloadHandle":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self):
        self.close()


def offload(
    model: nn.Module,
    *,
    device: Union[int, str, torch.device] = "cuda:0",
    dtype: Optional[Union[str, torch.dtype]] = None,
    max_block_mb: float = 128.0,
    min_block_mb: float = 4.0,
    resident_blocks: Union[str, int] = "auto",
    vram_headroom_mb: float = 1400.0,
    backend: str = "elastic_pin",
    enable_bg_daemon: bool = True,
    eviction_policy: str = "cyclic_min",
    lookahead_blocks: int = 2,
    cache_dir: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> ElasticOffloadHandle:
    """
    Attach libelasticpin's disk-backed elastic slab streaming to any PyTorch nn.Module
    (e.g. SDXL UNet, ViT, ConvNeXt, custom DAGs).
    """
    return ElasticOffloadHandle(
        model=model,
        device=device,
        dtype=dtype,
        max_block_mb=max_block_mb,
        min_block_mb=min_block_mb,
        resident_blocks=resident_blocks,
        vram_headroom_mb=vram_headroom_mb,
        backend=backend,
        enable_bg_daemon=enable_bg_daemon,
        eviction_policy=eviction_policy,
        lookahead_blocks=lookahead_blocks,
        cache_dir=cache_dir,
        verbose=verbose,
    )
