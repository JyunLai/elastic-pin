"""Elastic KV Cache backed by ANONYMOUS_PERSISTENT SlabPool (MADV_PAGEOUT).

HuggingFace transformers-compatible Cache enabling 16K-32K+ contexts on
6 GiB GPUs with bounded GPU workspace, incremental token-major D2H appends,
and double-buffered asynchronous H2D prefetching.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from ._native import ElasticPinPool, PoolStats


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
        gpu_chunk_tokens: int = 2048,
        lookahead: int = 1,
        eviction_policy: str = "cyclic_min",
        reclaim_wm_mb: float = -1.0,
        safe_wm_mb: float = -1.0,
        min_pinned_slabs: int = 16,
        enable_bg_daemon: bool = True,
        prepin_pace_burst: int = 2,
        prepin_pace_delay_us: int = 1000,
    ) -> None:
        if backend not in ("elastic_pin", "cpu_pageable"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'elastic_pin' or 'cpu_pageable'")
        if config is not None and num_layers is None:
            text_cfg = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
            num_layers = int(getattr(text_cfg, "num_hidden_layers"))
        if num_layers is None or num_layers <= 0:
            raise ValueError("Provide a positive `num_layers` or a HuggingFace model `config`.")

        self.num_layers = int(num_layers)
        self.max_seq_len = int(max_seq_len)
        self.resident_layers = max(0, min(int(resident_layers), self.num_layers))
        self.backend = backend
        self.gpu_chunk_tokens = max(64, int(gpu_chunk_tokens))
        self.lookahead = max(0, int(lookahead))
        self._eviction_policy = eviction_policy
        self._reclaim_wm_mb = float(reclaim_wm_mb)
        self._safe_wm_mb = float(safe_wm_mb)
        self._min_pinned_slabs = int(min_pinned_slabs)
        self._enable_bg_daemon = bool(enable_bg_daemon)
        self._prepin_pace_burst = int(prepin_pace_burst)
        self._prepin_pace_delay_us = int(prepin_pace_delay_us)

        self._offloaded_layer_ids: List[int] = list(range(self.resident_layers, self.num_layers))
        self._offload_pos_of: Dict[int, int] = {
            lidx: pos for pos, lidx in enumerate(self._offloaded_layer_ids)
        }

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

        elem_bytes = key_states.element_size()
        # 2 (K and V) * B * H * D * elem_bytes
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
                self._pageable_host = torch.empty(
                    (num_offloaded, self.max_seq_len, 2, self._batch_size, self._num_kv_heads, self._head_dim),
                    dtype=self._dtype,
                    device="cpu",
                    pin_memory=False,
                )
                self._h2d_stream = torch.cuda.Stream(device=self._device)
                self._d2h_stream = torch.cuda.Stream(device=self._device)

        self._allocated = True

    def _layer_byte_offset(self, layer_idx: int) -> int:
        pos = self._offload_pos_of[layer_idx]
        return pos * self._layer_stride_bytes

    def _ensure_resident_capacity(self, layer_idx: int, req_len: int) -> torch.Tensor:
        buf = self._resident_bufs.get(layer_idx)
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

        raw_buf = self._ensure_raw_slot(slot, seq_len)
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
            pos = self._offload_pos_of[layer_idx]
            with torch.cuda.stream(self._h2d_stream):
                raw_buf[:seq_len].copy_(self._pageable_host[pos, :seq_len], non_blocking=False)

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
        next_pos = (pos + 1) % num_off
        next_layer = self._offloaded_layer_ids[next_pos]
        next_slot = next_pos & 1

        next_len = self.layers[next_layer]._seq_len
        if next_len > 0 and self._prefetched_in_slot[next_slot] != (next_layer, next_len):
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

        # Fast path: GPU-resident layer
        if layer_idx < self.resident_layers:
            buf = self._ensure_resident_capacity(layer_idx, total_len)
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

        # 2. Assemble contiguous [B, H, total_len, D] in active_kv on compute_stream
        active = self._ensure_active_kv(total_len)
        if old_len > 0:
            raw_buf = self._raw_slots[slot]
            assert raw_buf is not None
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
                with torch.cuda.stream(self._d2h_stream):
                    self._pageable_host[pos, old_len:total_len].copy_(
                        d2h_buf[:new_len], non_blocking=False
                    )
            self.d2h_bytes += d2h_bytes
            done_ev = torch.cuda.Event()
            done_ev.record(self._d2h_stream)
            self._d2h_done_events[slot] = done_ev
            self._layer_d2h_events[layer_idx] = done_ev

        layer._seq_len = total_len

        # 4. Overlap H2D prefetch for next layer & slab pre-pinning while current attention runs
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
            buf[:, :, :, :seq_len, :] = buf[:, :, :, :seq_len, :].index_select(1, idx)
            return

        # Reorder offloaded layer via GPU roundtrip
        k, v = self.get_layer_kv(layer_idx)
        idx = beam_idx.to(self._device)
        k = k.index_select(0, idx)
        v = v.index_select(0, idx)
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
            pos = self._offload_pos_of[layer_idx]
            self._pageable_host[pos, :seq_len].copy_(packed.cpu())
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
            return (
                buf[0, :, :, :seq_len, :].clone(),
                buf[1, :, :, :seq_len, :].clone(),
            )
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
            pos = self._offload_pos_of[layer_idx]
            tmp.copy_(self._pageable_host[pos, :seq_len])
        return (
            tmp[:, 0].permute(1, 2, 0, 3).contiguous(),
            tmp[:, 1].permute(1, 2, 0, 3).contiguous(),
        )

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
        for b in self._raw_slots:
            if b is not None:
                total += b.numel() * b.element_size()
        for b in self._d2h_slots:
            if b is not None:
                total += b.numel() * b.element_size()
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
