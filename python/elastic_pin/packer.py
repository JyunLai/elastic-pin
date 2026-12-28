import ctypes
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from safetensors import safe_open

from .codecs import DenseCodec, NF4Codec, WeightCodec

SLAB_ALIGN = 2 * 1024 * 1024  # 2 MiB THP slab boundary
TENSOR_ALIGN = 256            # 256-byte GPU Tensor Core alignment


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def find_safetensors_weight_map(snapshot_dir: Path) -> Dict[str, Path]:
    index_file = snapshot_dir / "model.safetensors.index.json"
    if index_file.exists():
        data = json.loads(index_file.read_text())
        return {k: snapshot_dir / v for k, v in data["weight_map"].items()}

    single = snapshot_dir / "model.safetensors"
    if single.exists():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}

    shards = sorted(snapshot_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {snapshot_dir}")
    wmap: Dict[str, Path] = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                wmap[k] = shard
    return wmap


def _write_tensor_aligned(f, t: torch.Tensor, layer_rel: int, cur_file_off: int) -> Tuple[int, int, int, int]:
    """Write a contiguous CPU tensor at 256-byte alignment; return (t_off, nbytes, layer_rel, cur_file_off)."""
    t = t.contiguous()
    t_off = _align_up(layer_rel, TENSOR_ALIGN)
    if t_off > layer_rel:
        pad = t_off - layer_rel
        f.write(b"\x00" * pad)
        layer_rel += pad
        cur_file_off += pad

    nbytes = t.numel() * t.element_size()
    mv = memoryview((ctypes.c_uint8 * nbytes).from_address(t.data_ptr()))
    f.write(mv)
    del mv
    return t_off, nbytes, layer_rel + nbytes, cur_file_off + nbytes


class _LayerArenaWriter:
    """Stateful writer handed to WeightCodec.pack_layer for a single 2 MiB-aligned layer."""

    __slots__ = ("_file", "layer_rel", "cur_file_off")

    def __init__(self, file_obj, cur_file_off: int):
        self._file = file_obj
        self.layer_rel = 0
        self.cur_file_off = cur_file_off

    def write(self, tensor: torch.Tensor) -> Tuple[int, int]:
        t_off, nbytes, self.layer_rel, self.cur_file_off = _write_tensor_aligned(
            self._file, tensor, self.layer_rel, self.cur_file_off
        )
        return t_off, nbytes


def _group_layer_keys(weight_map: Dict[str, Path], layer_prefix: str, num_layers: int) -> List[List[str]]:
    layer_keys: List[List[str]] = [[] for _ in range(num_layers)]
    prefix_dot = f"{layer_prefix}."
    for name in sorted(weight_map.keys()):
        if name.startswith(prefix_dot):
            rest = name[len(prefix_dot):]
            idx_str = rest.split(".", 1)[0]
            if idx_str.isdigit():
                idx = int(idx_str)
                if 0 <= idx < num_layers:
                    layer_keys[idx].append(name)
    return layer_keys


def pack_layers_arena(
    snapshot_dir: Path,
    layer_prefix: str,
    num_layers: int,
    target_dtype: Optional[torch.dtype] = None,
    cache_dir: Optional[Path] = None,
    *,
    codec: Optional[WeightCodec] = None,
) -> Tuple[Path, Dict]:
    """
    Streams all decoder layer tensors shard-by-shard through a WeightCodec into a
    single 2 MiB-aligned read-only binary arena file. Peak host RAM stays under
    ~1 layer even when packing a 15+ GB 7B/14B model on a 16 GB RAM host.
    """
    if codec is None:
        if target_dtype is None:
            raise ValueError("Either codec or target_dtype must be provided.")
        codec = DenseCodec(compute_dtype=target_dtype)
    if cache_dir is None:
        raise ValueError("cache_dir must be provided.")

    tag = codec.cache_tag
    key = hashlib.sha256(
        codec.cache_key_payload(snapshot_dir, layer_prefix, num_layers).encode()
    ).hexdigest()[:16]
    arena_dir = cache_dir / key
    arena_dir.mkdir(parents=True, exist_ok=True)
    arena_path = arena_dir / f"layers_{tag}.bin"
    manifest_path = arena_dir / f"manifest_{tag}.json"

    if arena_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("complete") and manifest.get("num_layers") == num_layers:
            return arena_path, manifest

    weight_map = find_safetensors_weight_map(snapshot_dir)
    layer_keys = _group_layer_keys(weight_map, layer_prefix, num_layers)
    handles: Dict[Path, Any] = {}

    def get_raw_tensor(name: str) -> torch.Tensor:
        shard = weight_map[name]
        if shard not in handles:
            handles[shard] = safe_open(str(shard), framework="pt", device="cpu")
        return handles[shard].get_tensor(name)

    tmp_arena = arena_path.with_suffix(".bin.tmp")
    layers_meta = []
    pack_state: Dict[str, Any] = {}
    cur_file_off = 0

    print(codec.format_pack_banner(num_layers))
    with open(tmp_arena, "wb") as f:
        for lidx in range(num_layers):
            aligned_start = _align_up(cur_file_off, SLAB_ALIGN)
            if aligned_start > cur_file_off:
                f.write(b"\x00" * (aligned_start - cur_file_off))
                cur_file_off = aligned_start

            layer_start = cur_file_off
            writer = _LayerArenaWriter(f, cur_file_off)
            tensors_meta = codec.pack_layer(
                layer_idx=lidx,
                layer_prefix=layer_prefix,
                layer_keys=layer_keys[lidx],
                get_raw_tensor=get_raw_tensor,
                writer=writer,
                pack_state=pack_state,
            )
            cur_file_off = writer.cur_file_off

            layers_meta.append({
                "layer_idx": lidx,
                "file_offset": layer_start,
                "nbytes": writer.layer_rel,
                "tensors": tensors_meta,
            })

        final_len = _align_up(cur_file_off, 4096)
        if final_len > cur_file_off:
            f.write(b"\x00" * (final_len - cur_file_off))

    handles.clear()
    extra_manifest = codec.finalize_pack(pack_state, final_len)

    os.replace(tmp_arena, arena_path)
    manifest: Dict[str, Any] = {
        "complete": True,
        "format": codec.format_name,
        "layer_prefix": layer_prefix,
        "num_layers": num_layers,
        "dtype": tag,
        "max_layer_bytes": max((m["nbytes"] for m in layers_meta), default=0),
        "total_arena_bytes": final_len,
        "layers": layers_meta,
    }
    manifest.update(extra_manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(codec.format_pack_summary(arena_path, final_len, manifest))
    return arena_path, manifest


def pack_layers_arena_nf4(
    snapshot_dir: Path,
    layer_prefix: str,
    num_layers: int,
    compute_dtype: torch.dtype,
    cache_dir: Path,
    group_size: int = 64,
    quant_device: str = "cuda:0",
) -> Tuple[Path, Dict]:
    """Backwards-compatible wrapper delegating NF4 arena packing to NF4Codec."""
    codec = NF4Codec(
        compute_dtype=compute_dtype,
        group_size=group_size,
        quant_device=quant_device,
    )
    return pack_layers_arena(
        snapshot_dir=snapshot_dir,
        layer_prefix=layer_prefix,
        num_layers=num_layers,
        cache_dir=cache_dir,
        codec=codec,
    )
