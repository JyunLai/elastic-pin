import ctypes
import gc
import mmap
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache
from .kv_cache import ElasticKVCache, enable_elastic_flash_decode

from ._native import ElasticPinPool, HardwareInfo, PoolStats, detect_hardware
from .codecs import LayerBinding, WeightCodec, resolve_codec, resolve_submodule
from .packer import find_safetensors_weight_map, pack_layers_arena


def _malloc_trim() -> bool:
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim.argtypes = [ctypes.c_size_t]
        libc.malloc_trim.restype = ctypes.c_int
        return bool(libc.malloc_trim(0))
    except Exception:
        return False


def get_host_ram_telemetry() -> Dict[str, float]:
    rss_mb = 0.0
    swap_mb = 0.0
    avail_mb = 0.0
    cached_mb = 0.0
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_mb = int(line.split()[1]) / 1024.0
                elif line.startswith("VmSwap:"):
                    swap_mb = int(line.split()[1]) / 1024.0
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail_mb = int(line.split()[1]) / 1024.0
                elif line.startswith("Cached:"):
                    cached_mb = int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return {
        "rss_mb": rss_mb,
        "swap_mb": swap_mb,
        "mem_avail_mb": avail_mb,
        "cached_mb": cached_mb,
    }


def _find_decoder_layers(model: nn.Module) -> Tuple[str, nn.ModuleList]:
    candidates = [
        ("model.layers", lambda m: getattr(getattr(m, "model", None), "layers", None)),
        ("model.decoder.layers", lambda m: getattr(getattr(getattr(m, "model", None), "decoder", None), "layers", None)),
        ("transformer.h", lambda m: getattr(getattr(m, "transformer", None), "h", None)),
        ("gpt_neox.layers", lambda m: getattr(getattr(m, "gpt_neox", None), "layers", None)),
    ]
    for prefix, getter in candidates:
        layers = getter(model)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return prefix, layers
    raise RuntimeError("Could not locate decoder ModuleList on this model architecture.")


_resolve_submodule = resolve_submodule


def _set_tensor_on_module(mod: nn.Module, attr: str, tensor: torch.Tensor) -> None:
    if attr in mod._parameters:
        mod._parameters[attr] = nn.Parameter(tensor, requires_grad=False)
    elif attr in mod._buffers:
        mod._buffers[attr] = tensor
    else:
        setattr(mod, attr, nn.Parameter(tensor, requires_grad=False))


def _materialize_non_persistent_buffers(model: nn.Module, device: torch.device) -> None:
    """Re-initializes meta non-persistent buffers such as RotaryEmbedding inv_freq."""
    for name, mod in list(model.named_modules()):
        has_meta_buf = any(
            b is not None and b.is_meta for b in mod._buffers.values()
        )
        if not has_meta_buf:
            continue
        # Rotary embeddings in transformers (Qwen2, Llama, Mistral, Gemma, Phi3)
        if hasattr(mod, "inv_freq"):
            try:
                rebuilt = type(mod)(config=model.config).to(device)
                parent, attr = _resolve_submodule(model, name)
                setattr(parent, attr, rebuilt)
                continue
            except Exception:
                pass
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.is_meta:
                mod._buffers[bname] = torch.zeros(buf.shape, dtype=buf.dtype, device=device)


class ElasticModelEngine:
    """
    Double-buffered GPU layer streaming engine backed by libelasticpin's
    FILE_BACKED_READONLY 2 MiB THP Slab Pool with hardware event synchronization,
    lookahead background pre-pinning, and pluggable WeightCodec formats.
    """

    def __init__(
        self,
        model_id: str,
        device_id: int = 0,
        dtype: str = "auto",
        backend: str = "elastic_pin",       # "elastic_pin" | "pageable"
        resident_layers: str = "auto",      # "auto" or integer >= 0
        vram_headroom_mb: float = 1400.0,
        cache_dir: Optional[str] = None,
        enable_bg_daemon: bool = True,
        eviction_policy: str = "cyclic_min",
        codec: Optional[WeightCodec] = None,
    ):
        if backend not in ("elastic_pin", "pageable"):
            raise ValueError("backend must be 'elastic_pin' or 'pageable'")

        self.model_id = model_id
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}")
        self.backend = backend
        self.eviction_policy = eviction_policy
        self.enable_bg_daemon = enable_bg_daemon
        torch.cuda.set_device(self.device_id)

        self.hw: HardwareInfo = detect_hardware(device_id)

        # Fail fast on unknown explicit dtype before triggering snapshot download
        eager_codec: Optional[WeightCodec] = codec
        if eager_codec is None and dtype.strip().lower() != "auto":
            eager_codec = resolve_codec(
                dtype=dtype,
                supports_bf16=self.hw.supports_bf16,
                device_id=device_id,
            )

        self.cache_dir = Path(cache_dir or (Path.home() / ".cache" / "elastic_pin"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # 1. Download snapshot (weights + config + tokenizer)
        t0 = time.perf_counter()
        self.snapshot_dir = Path(
            snapshot_download(
                repo_id=model_id,
                allow_patterns=[
                    "*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt", "*.tiktoken"
                ],
            )
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.snapshot_dir))
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 2. Resolve codec against model config & instantiate meta skeleton
        config = AutoConfig.from_pretrained(str(self.snapshot_dir))
        quant_cfg = getattr(config, "quantization_config", None)
        if eager_codec is None:
            self.codec: WeightCodec = resolve_codec(
                dtype=dtype,
                supports_bf16=self.hw.supports_bf16,
                device_id=device_id,
                quant_config=quant_cfg,
            )
        else:
            self.codec = eager_codec
        self.codec = self.codec.configure_from_model_config(config)
        self.target_dtype = self.codec.compute_dtype
        self._display_dtype = self.codec.display_name
        self.codec.prepare_config_for_skeleton(config)

        with torch.device("meta"):
            self.model = AutoModelForCausalLM.from_config(config)
        self.model.eval()

        self.layer_prefix, self.layers = _find_decoder_layers(self.model)
        self.num_layers = len(self.layers)

        # 3. Pack all decoder layers into 2 MiB-aligned binary arena via WeightCodec
        self.arena_path, self.manifest = pack_layers_arena(
            snapshot_dir=self.snapshot_dir,
            layer_prefix=self.layer_prefix,
            num_layers=self.num_layers,
            cache_dir=self.cache_dir,
            codec=self.codec,
        )

        # 4. Load non-layer resident tensors (embeddings, norm, lm_head) directly to GPU
        weight_map = find_safetensors_weight_map(self.snapshot_dir)
        prefix_dot = f"{self.layer_prefix}."
        open_shards = {}

        def _load_tensor_to_gpu(full_name: str) -> torch.Tensor:
            shard = weight_map[full_name]
            if shard not in open_shards:
                open_shards[shard] = safe_open(str(shard), framework="pt", device="cpu")
            t = open_shards[shard].get_tensor(full_name)
            if t.is_floating_point() and t.dtype != self.target_dtype:
                t = t.to(dtype=self.target_dtype)
            return t.to(device=self.device, non_blocking=False)

        for full_name in sorted(weight_map.keys()):
            if full_name.startswith(prefix_dot):
                continue
            parent, attr = _resolve_submodule(self.model, full_name)
            _set_tensor_on_module(parent, attr, _load_tensor_to_gpu(full_name))

        # Re-tie weights (e.g., lm_head <-> embed_tokens) and materialize rotary buffers
        self.model.tie_weights()
        _materialize_non_persistent_buffers(self.model, self.device)
        torch.cuda.synchronize(self.device)

        # 5. Compute how many layers stay resident in VRAM vs streamed via libelasticpin
        max_layer_bytes = int(self.manifest["max_layer_bytes"])
        free_b, total_b = torch.cuda.mem_get_info(self.device)
        free_mb = free_b / (1024.0 * 1024.0)
        layer_mb = max_layer_bytes / (1024.0 * 1024.0)
        double_buf_mb = 2.0 * layer_mb

        if resident_layers == "auto":
            usable_for_resident_mb = max(0.0, free_mb - double_buf_mb - vram_headroom_mb)
            n_res = int(usable_for_resident_mb // max(layer_mb, 1.0))
            self.num_resident_layers = min(self.num_layers, max(0, n_res))
        else:
            self.num_resident_layers = min(self.num_layers, max(0, int(resident_layers)))

        self.offloaded_layer_ids: List[int] = list(
            range(self.num_resident_layers, self.num_layers)
        )

        self._dequant_scratch_holder: List[Optional[torch.Tensor]] = [None]
        self._resident_layer_bufs: List[torch.Tensor] = []

        # Load resident layers directly from the packed arena into GPU VRAM (format-agnostic)
        if self.num_resident_layers > 0:
            with open(self.arena_path, "rb") as af:
                for lidx in range(self.num_resident_layers):
                    lmeta = self.manifest["layers"][lidx]
                    nb = int(lmeta["nbytes"])
                    af.seek(int(lmeta["file_offset"]))
                    raw = af.read(nb)
                    gpu_buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(
                        device=self.device, non_blocking=False
                    )
                    self._resident_layer_bufs.append(gpu_buf)
                    binding = self.codec.build_layer_bindings(
                        self.layers[lidx], lmeta, gpu_buf, self._dequant_scratch_holder
                    )
                    binding.apply()

        open_shards.clear()
        torch.cuda.synchronize(self.device)
        ram_pre_trim = get_host_ram_telemetry()
        gc.collect()
        _malloc_trim()
        ram_post_trim = get_host_ram_telemetry()
        self._trim_reclaimed_mb = max(0.0, ram_pre_trim["rss_mb"] - ram_post_trim["rss_mb"])

        # 6. Set up streaming backend & double-buffered GPU slots
        self.pool: Optional[ElasticPinPool] = None
        self._pageable_file = None
        self._pageable_mmap = None
        self._ext_h2d_stream = None
        self._hooks = []
        self._slot_bufs: List[torch.Tensor] = []
        self._ev_h2d_done: List[torch.cuda.Event] = []
        self._ev_compute_done: List[torch.cuda.Event] = []
        self._slot_used: List[bool] = [False, False]
        self._prebuilt_bindings: Dict[int, List[LayerBinding]] = {}

        if self.offloaded_layer_ids:
            self._slot_bufs = [
                torch.empty(max_layer_bytes, dtype=torch.uint8, device=self.device)
                for _ in range(2)
            ]
            self._ev_h2d_done = [torch.cuda.Event(enable_timing=False) for _ in range(2)]
            self._ev_compute_done = [torch.cuda.Event(enable_timing=False) for _ in range(2)]

            # Pre-create zero-copy parameter views into both fixed GPU double-buffer slots
            for lidx in self.offloaded_layer_ids:
                lmeta = self.manifest["layers"][lidx]
                layer_mod = self.layers[lidx]
                self._prebuilt_bindings[lidx] = [
                    self.codec.build_layer_bindings(
                        layer_mod, lmeta, self._slot_bufs[s], self._dequant_scratch_holder
                    )
                    for s in range(2)
                ]

            if self.backend == "elastic_pin":
                slabs_per_layer = max(1, (max_layer_bytes + 2 * 1024 * 1024 - 1) // (2 * 1024 * 1024))
                self.pool = ElasticPinPool(
                    file_path=str(self.arena_path),
                    device_id=device_id,
                    min_pinned_slabs=min(64, slabs_per_layer * 2),
                    enable_bg_daemon=enable_bg_daemon,
                    prepin_pace_burst=0,
                    prepin_pace_delay_us=0,
                    eviction_policy=self.eviction_policy,
                )
                self._ext_h2d_stream = torch.cuda.ExternalStream(self.pool.h2d_stream_ptr)
                self._lookahead_layers = 2
                for lidx in self.offloaded_layer_ids[: self._lookahead_layers]:
                    lm = self.manifest["layers"][lidx]
                    self.pool.prepin_range_async(lm["file_offset"], lm["nbytes"])
            else:
                self._pageable_file = open(self.arena_path, "rb")
                self._pageable_mmap = mmap.mmap(
                    self._pageable_file.fileno(), 0, access=mmap.ACCESS_READ
                )

            self._install_hooks()

        self.load_seconds = time.perf_counter() - t0
        alloc_mb = torch.cuda.memory_allocated(self.device) / (1024.0 * 1024.0)
        ram_now = get_host_ram_telemetry()
        print(
            f"[elastic-pin] Ready on {self.hw.gpu_name} (SM {self.hw.compute_major}.{self.hw.compute_minor}) | "
            f"backend={self.backend} | dtype={self._display_dtype} | "
            f"layers={self.num_resident_layers} resident + {len(self.offloaded_layer_ids)} streamed | "
            f"VRAM={alloc_mb:.0f}/{self.hw.vram_total_mb:.0f} MiB | "
            f"HostRSS={ram_now['rss_mb']:.0f} MiB (trimmed {self._trim_reclaimed_mb:.0f} MiB) | "
            f"MemAvail={ram_now['mem_avail_mb']:.0f} MiB | load={self.load_seconds:.1f}s"
        )

    @property
    def is_quant4(self) -> bool:
        """Backwards-compatible indicator for 4-bit NF4 streaming."""
        return self.codec.format_name == "nf4"

    def _copy_layer_to_slot(self, lidx: int, slot: int) -> None:
        lm = self.manifest["layers"][lidx]
        off = int(lm["file_offset"])
        nb = int(lm["nbytes"])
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
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                cpu_slice = torch.frombuffer(self._pageable_mmap, dtype=torch.uint8, count=nb, offset=off)
            self._slot_bufs[slot][:nb].copy_(cpu_slice, non_blocking=False)

    def _bind_layer_slot(self, lidx: int, slot: int) -> None:
        self._prebuilt_bindings[lidx][slot].apply()

    def _install_hooks(self) -> None:
        off_ids = self.offloaded_layer_ids
        n_off = len(off_ids)

        lookahead = getattr(self, "_lookahead_layers", 2)

        def _model_pre_hook(_mod, _args):
            if self.backend == "elastic_pin":
                self._copy_layer_to_slot(off_ids[0], 0)
                for look_k in range(1, min(n_off, lookahead + 1)):
                    lm = self.manifest["layers"][off_ids[look_k]]
                    self.pool.prepin_range_async(lm["file_offset"], lm["nbytes"])

        self._hooks.append(self.model.register_forward_pre_hook(_model_pre_hook))

        for k, lidx in enumerate(off_ids):
            slot = k % 2
            next_k = k + 1
            look_k = k + lookahead

            def _make_pre(k_idx=k, layer_id=lidx, cur_slot=slot, nk=next_k, lk=look_k):
                def _pre(_mod, _args):
                    if self.backend == "elastic_pin":
                        cur_stream = torch.cuda.current_stream(self.device)
                        cur_stream.wait_event(self._ev_h2d_done[cur_slot])
                        self._bind_layer_slot(layer_id, cur_slot)
                        if nk < n_off:
                            self._copy_layer_to_slot(off_ids[nk], nk % 2)
                        target_lk = lk if lk < n_off else (lk - n_off)
                        if target_lk < n_off:
                            lm = self.manifest["layers"][off_ids[target_lk]]
                            self.pool.prepin_range_async(lm["file_offset"], lm["nbytes"])
                    else:
                        self._copy_layer_to_slot(layer_id, cur_slot)
                        self._bind_layer_slot(layer_id, cur_slot)
                return _pre

            def _make_post(cur_slot=slot):
                def _post(_mod, _args, _out):
                    if self.backend == "elastic_pin":
                        cur_stream = torch.cuda.current_stream(self.device)
                        self._ev_compute_done[cur_slot].record(cur_stream)
                        self._slot_used[cur_slot] = True
                return _post

            self._hooks.append(self.layers[lidx].register_forward_pre_hook(_make_pre()))
            self._hooks.append(self.layers[lidx].register_forward_hook(_make_post()))

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        chat_template: bool = True,
        kv_cache: object = "gpu",
        kv_max_seq_len: Optional[int] = None,
        kv_resident_layers: int = 0,
        kv_quant: str = "none",
        kv_fused_decode: bool = True,
        kv_gpu_chunk_tokens: int = 2048,
        kv_reclaim_wm_mb: float = -1.0,
        kv_safe_wm_mb: float = -1.0,
        prefill_chunk_size: int = 1024,
    ) -> Dict:
        if chat_template and hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            messages = [{"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = prompt

        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]
        prompt_tokens = int(input_ids.shape[1])

        owns_kv = False
        cache_obj = None
        if isinstance(kv_cache, ElasticKVCache):
            cache_obj = kv_cache
        elif kv_cache in ("elastic_pin", "cpu_pageable"):
            req_max = kv_max_seq_len or max(4096, ((prompt_tokens + max_new_tokens + 1023) // 1024) * 1024)
            use_fused = bool(kv_fused_decode and str(kv_quant).lower() == "int8")
            cache_obj = ElasticKVCache(
                config=self.model.config,
                max_seq_len=req_max,
                resident_layers=kv_resident_layers,
                backend=kv_cache,
                kv_quant=kv_quant,
                fused_decode=use_fused,
                gpu_chunk_tokens=kv_gpu_chunk_tokens,
                reclaim_wm_mb=kv_reclaim_wm_mb,
                safe_wm_mb=kv_safe_wm_mb,
                enable_bg_daemon=self.enable_bg_daemon,
            )
            if use_fused:
                enable_elastic_flash_decode(self.model, cache_obj)
            owns_kv = True
        elif kv_cache == "gpu":
            cache_obj = DynamicCache(config=self.model.config)
        else:
            raise ValueError(
                f"Unsupported kv_cache={kv_cache!r}; expected 'gpu', 'elastic_pin', 'cpu_pageable', or ElasticKVCache"
            )

        st_before = self.pool.stats() if self.pool else None
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        kv_stats_snap = None
        host_ram_active = None
        try:
            # Chunked prefill [0 : prompt_tokens - 1] bounds activation & lm_head VRAM on 16K-32K prompts
            if prefill_chunk_size > 0 and prompt_tokens > prefill_chunk_size:
                prefill_end = prompt_tokens - 1
                n_chunks = (prefill_end + prefill_chunk_size - 1) // prefill_chunk_size
                for chunk_idx, start in enumerate(range(0, prefill_end, prefill_chunk_size), 1):
                    end = min(start + prefill_chunk_size, prefill_end)
                    chunk_ids = input_ids[:, start:end]
                    cache_pos = torch.arange(start, end, device=self.device)
                    _ = self.model(
                        input_ids=chunk_ids,
                        cache_position=cache_pos,
                        cache=cache_obj,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    if n_chunks >= 4 and (chunk_idx == 1 or chunk_idx % 4 == 0 or chunk_idx == n_chunks):
                        peak_mb = torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2)
                        print(
                            f"    [prefill] chunk {chunk_idx:2d}/{n_chunks} ({end:5d}/{prefill_end} tok) | "
                            f"elapsed={time.perf_counter() - t0:6.1f}s | peak_vram={peak_mb:6.1f} MiB",
                            flush=True,
                        )
            torch.cuda.synchronize(self.device)
            t_prefill_end = time.perf_counter()

            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                cache=cache_obj,
                pad_token_id=self.tokenizer.pad_token_id,
            )

            torch.cuda.synchronize(self.device)
            t_end = time.perf_counter()
            if isinstance(cache_obj, ElasticKVCache):
                cache_obj.synchronize()
                kv_stats_snap = cache_obj.stats()
            host_ram_active = get_host_ram_telemetry()
        finally:
            if owns_kv and isinstance(cache_obj, ElasticKVCache):
                cache_obj.close()

        elapsed = t_end - t0
        prefill_sec = t_prefill_end - t0
        decode_sec = max(t_end - t_prefill_end, 1e-6)
        if self.pool:
            self.pool.poll_events()
        st_after = self.pool.stats() if self.pool else None

        gen_ids = out_ids[0][prompt_tokens:]
        gen_tokens = int(gen_ids.shape[0])
        response = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        result = {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": gen_tokens,
            "elapsed_sec": elapsed,
            "prefill_sec": prefill_sec,
            "decode_sec": decode_sec,
            "tokens_per_sec": gen_tokens / max(elapsed, 1e-6),
            "decode_tokens_per_sec": gen_tokens / decode_sec,
            "peak_vram_mb": torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0),
        }
        if kv_stats_snap is not None:
            result["kv_cache_stats"] = kv_stats_snap
        result["host_ram"] = get_host_ram_telemetry()
        if host_ram_active is not None:
            result["host_ram_active"] = host_ram_active
        if st_before and st_after:
            result["pool_delta"] = {
                "cache_hits": st_after.cache_hits - st_before.cache_hits,
                "demand_pins": st_after.demand_pins - st_before.demand_pins,
                "bg_prepins": st_after.bg_prepins - st_before.bg_prepins,
                "bg_swap_prepins": st_after.bg_swap_prepins - st_before.bg_swap_prepins,
                "bg_fadvise_slabs": st_after.bg_fadvise_slabs - st_before.bg_fadvise_slabs,
                "bg_reclaims": st_after.bg_reclaims - st_before.bg_reclaims,
                "dma_leases": st_after.dma_leases - st_before.dma_leases,
                "pinned_mb": st_after.pinned_slabs * 2.0,
            }
        return result

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        if self.pool:
            self.pool.close()
            self.pool = None
        if self._pageable_mmap:
            self._pageable_mmap.close()
            self._pageable_mmap = None
        if self._pageable_file:
            self._pageable_file.close()
            self._pageable_file = None

    def __del__(self):
        self.close()


def load_elastic_model(model_id: str, **kwargs) -> ElasticModelEngine:
    return ElasticModelEngine(model_id=model_id, **kwargs)
