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
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from ._native import ElasticPinPool, HardwareInfo, PoolStats, detect_hardware
from .packer import find_safetensors_weight_map, pack_layers_arena, pack_layers_arena_nf4
from .quant4 import ElasticNF4Linear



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


def _resolve_submodule(root: nn.Module, dotted_name: str) -> Tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    return cur, parts[-1]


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
    FILE_BACKED_READONLY 2 MiB THP Slab Pool with hardware event synchronization
    and lookahead background pre-pinning.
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
    ):
        if backend not in ("elastic_pin", "pageable"):
            raise ValueError("backend must be 'elastic_pin' or 'pageable'")

        self.model_id = model_id
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}")
        self.backend = backend
        self.eviction_policy = eviction_policy
        torch.cuda.set_device(self.device_id)

        self.hw: HardwareInfo = detect_hardware(device_id)

        self.is_quant4 = False
        self.quant_group_size = 64
        if dtype == "auto":
            self.target_dtype = torch.bfloat16 if self.hw.supports_bf16 else torch.float16
        elif dtype in ("fp16", "float16"):
            self.target_dtype = torch.float16
        elif dtype in ("bf16", "bfloat16"):
            self.target_dtype = torch.bfloat16
        elif dtype in ("nf4", "int4", "4bit"):
            self.is_quant4 = True
            self.target_dtype = torch.bfloat16 if self.hw.supports_bf16 else torch.float16
        else:
            raise ValueError(f"Unsupported dtype: {dtype}")
        self._display_dtype = f"nf4(g{self.quant_group_size})" if self.is_quant4 else str(self.target_dtype).replace("torch.", "")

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

        # 2. Instantiate skeleton on meta device (zero RAM/VRAM allocation)
        config = AutoConfig.from_pretrained(str(self.snapshot_dir))
        with torch.device("meta"):
            self.model = AutoModelForCausalLM.from_config(config)
        self.model.eval()

        self.layer_prefix, self.layers = _find_decoder_layers(self.model)
        self.num_layers = len(self.layers)

        # 3. Pack all decoder layers into 2 MiB-aligned binary arena (cached on disk)
        if self.is_quant4:
            self.arena_path, self.manifest = pack_layers_arena_nf4(
                snapshot_dir=self.snapshot_dir,
                layer_prefix=self.layer_prefix,
                num_layers=self.num_layers,
                compute_dtype=self.target_dtype,
                cache_dir=self.cache_dir,
                group_size=self.quant_group_size,
                quant_device=f"cuda:{device_id}",
            )
        else:
            self.arena_path, self.manifest = pack_layers_arena(
                snapshot_dir=self.snapshot_dir,
                layer_prefix=self.layer_prefix,
                num_layers=self.num_layers,
                target_dtype=self.target_dtype,
                cache_dir=self.cache_dir,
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

        self._dequant_scratch_holder = [None]
        self._resident_nf4_bufs: List[torch.Tensor] = []

        # Helper to replace quantized nn.Linear submodules with ElasticNF4Linear & return binding specs
        def _build_nf4_layer_bindings(layer_mod, lmeta, backing_buf):
            by_linear = {}
            dense_by_name = {}
            for tm in lmeta["tensors"]:
                fmt = tm.get("format", "dense")
                if fmt == "nf4_qweight":
                    by_linear.setdefault(tm["linear_name"], {})["qweight"] = tm
                elif fmt == "nf4_scales":
                    by_linear.setdefault(tm["linear_name"], {})["scales"] = tm
                else:
                    dense_by_name[tm["name"]] = tm

            nf4_bindings = []
            dense_bindings = []
            consumed_biases = set()

            for lin_name, entry in by_linear.items():
                qw_tm = entry["qweight"]
                sc_tm = entry["scales"]
                out_f, in_f = qw_tm["orig_shape"]
                bias_name = f"{lin_name}.bias"
                has_bias = bias_name in dense_by_name
                if has_bias:
                    consumed_biases.add(bias_name)

                parent, attr = _resolve_submodule(layer_mod, lin_name)
                mod = getattr(parent, attr)
                if not isinstance(mod, ElasticNF4Linear):
                    mod = ElasticNF4Linear(
                        in_features=in_f,
                        out_features=out_f,
                        has_bias=has_bias,
                        group_size=int(qw_tm["group_size"]),
                        scratch_holder=self._dequant_scratch_holder,
                    )
                    setattr(parent, attr, mod)

                qw_v = backing_buf[int(qw_tm["offset"]) : int(qw_tm["offset"]) + int(qw_tm["nbytes"])].view(torch.uint8).view(tuple(qw_tm["shape"]))
                sc_v = backing_buf[int(sc_tm["offset"]) : int(sc_tm["offset"]) + int(sc_tm["nbytes"])].view(torch.float16).view(tuple(sc_tm["shape"]))
                b_v = None
                if has_bias:
                    btm = dense_by_name[bias_name]
                    bdtype = getattr(torch, btm["dtype"])
                    b_v = backing_buf[int(btm["offset"]) : int(btm["offset"]) + int(btm["nbytes"])].view(bdtype).view(tuple(btm["shape"]))
                nf4_bindings.append((mod, qw_v, sc_v, b_v))

            for dname, tm in dense_by_name.items():
                if dname in consumed_biases:
                    continue
                parent, attr = _resolve_submodule(layer_mod, dname)
                is_buf = attr in parent._buffers
                tdtype = getattr(torch, tm["dtype"])
                tshape = tuple(tm["shape"])
                v = backing_buf[int(tm["offset"]) : int(tm["offset"]) + int(tm["nbytes"])].view(tdtype).view(tshape)
                obj = v if is_buf else nn.Parameter(v, requires_grad=False)
                dense_bindings.append((parent, attr, is_buf, obj))

            return nf4_bindings, dense_bindings

        self._build_nf4_layer_bindings = _build_nf4_layer_bindings

        # Load resident layers directly into GPU VRAM
        if self.is_quant4 and self.num_resident_layers > 0:
            with open(self.arena_path, "rb") as af:
                for lidx in range(self.num_resident_layers):
                    lmeta = self.manifest["layers"][lidx]
                    nb = int(lmeta["nbytes"])
                    af.seek(int(lmeta["file_offset"]))
                    raw = af.read(nb)
                    gpu_buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device=self.device, non_blocking=False)
                    self._resident_nf4_bufs.append(gpu_buf)
                    nf4_b, dense_b = _build_nf4_layer_bindings(self.layers[lidx], lmeta, gpu_buf)
                    for mod, qw_v, sc_v, b_v in nf4_b:
                        mod.qweight = qw_v
                        mod.scales = sc_v
                        mod.bias = b_v
                    for parent, attr, is_buf, obj in dense_b:
                        if is_buf:
                            parent._buffers[attr] = obj
                        else:
                            parent._parameters[attr] = obj
        else:
            for lidx in range(self.num_resident_layers):
                lmeta = self.manifest["layers"][lidx]
                for tm in lmeta["tensors"]:
                    full_name = f"{self.layer_prefix}.{lidx}.{tm['name']}"
                    parent, attr = _resolve_submodule(self.layers[lidx], tm["name"])
                    _set_tensor_on_module(parent, attr, _load_tensor_to_gpu(full_name))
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
        self._prebuilt_views: Dict[int, List[List[Tuple[nn.Module, str, bool, object]]]] = {}
        self._prebuilt_nf4_views: Dict[int, List[List[Tuple]]] = {}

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
                if self.is_quant4:
                    nf4_slots = []
                    dense_slots = []
                    for s in range(2):
                        nf4_b, dense_b = self._build_nf4_layer_bindings(
                            layer_mod, lmeta, self._slot_bufs[s]
                        )
                        nf4_slots.append(nf4_b)
                        dense_slots.append(dense_b)
                    self._prebuilt_nf4_views[lidx] = nf4_slots
                    self._prebuilt_views[lidx] = dense_slots
                else:
                    slot_lists = [[], []]
                    for tm in lmeta["tensors"]:
                        parent, attr = _resolve_submodule(layer_mod, tm["name"])
                        is_buf = attr in parent._buffers
                        tdtype = getattr(torch, tm["dtype"])
                        tshape = tuple(tm["shape"])
                        off = int(tm["offset"])
                        nb = int(tm["nbytes"])
                        for s in range(2):
                            v = self._slot_bufs[s][off : off + nb].view(tdtype).view(tshape)
                            obj = v if is_buf else nn.Parameter(v, requires_grad=False)
                            slot_lists[s].append((parent, attr, is_buf, obj))
                    self._prebuilt_views[lidx] = slot_lists

            if self.backend == "elastic_pin":
                # Keep at least ~3 layers worth of slabs protected as hot floor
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
                # Warm lookahead for the first 3 offloaded layers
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
            # Pageable baseline: synchronous staging copy from OS file mmap
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                cpu_slice = torch.frombuffer(self._pageable_mmap, dtype=torch.uint8, count=nb, offset=off)
            self._slot_bufs[slot][:nb].copy_(cpu_slice, non_blocking=False)

    def _bind_layer_slot(self, lidx: int, slot: int) -> None:
        if self.is_quant4:
            for mod, qw_v, sc_v, b_v in self._prebuilt_nf4_views[lidx][slot]:
                mod.qweight = qw_v
                mod.scales = sc_v
                mod.bias = b_v
        for parent, attr, is_buf, obj in self._prebuilt_views[lidx][slot]:
            if is_buf:
                parent._buffers[attr] = obj
            else:
                parent._parameters[attr] = obj

    def _install_hooks(self) -> None:
        off_ids = self.offloaded_layer_ids
        n_off = len(off_ids)

        lookahead = getattr(self, "_lookahead_layers", 2)

        # Top-level pre-hook: prefetch the first offloaded layer before resident layers finish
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
                        # Overlap: DMA next layer while GPU computes current layer
                        if nk < n_off:
                            self._copy_layer_to_slot(off_ids[nk], nk % 2)
                        # Lookahead: background thread pre-pins 2 layers ahead (wrapping to layer 0)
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
    ) -> Dict:
        if chat_template and hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            messages = [{"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = prompt

        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        st_before = self.pool.stats() if self.pool else None
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0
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
            "tokens_per_sec": gen_tokens / max(elapsed, 1e-6),
            "peak_vram_mb": torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0),
        }
        result["host_ram"] = get_host_ram_telemetry()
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
