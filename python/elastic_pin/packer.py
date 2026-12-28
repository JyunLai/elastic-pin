import ctypes
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open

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


def pack_layers_arena(
    snapshot_dir: Path,
    layer_prefix: str,
    num_layers: int,
    target_dtype: torch.dtype,
    cache_dir: Path,
) -> Tuple[Path, Dict]:
    """
    Streams all decoder layer tensors shard-by-shard into a single 2 MiB-aligned
    read-only binary arena file. Peak host RAM stays under ~1 layer (~200-500 MiB)
    even when packing a 15+ GB 7B/14B model on a 16 GB RAM host.
    """
    dtype_name = str(target_dtype).replace("torch.", "")
    key = hashlib.sha256(
        f"{snapshot_dir.resolve()}|{layer_prefix}|{num_layers}|{dtype_name}|v1".encode()
    ).hexdigest()[:16]
    arena_dir = cache_dir / key
    arena_dir.mkdir(parents=True, exist_ok=True)
    arena_path = arena_dir / f"layers_{dtype_name}.bin"
    manifest_path = arena_dir / f"manifest_{dtype_name}.json"

    if arena_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("complete") and manifest.get("num_layers") == num_layers:
            return arena_path, manifest

    weight_map = find_safetensors_weight_map(snapshot_dir)

    # Group safetensors keys per decoder layer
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

    # Cache open safetensors handles (mmap'd lazily by safetensors)
    handles = {}
    def get_tensor(name: str) -> torch.Tensor:
        shard = weight_map[name]
        if shard not in handles:
            handles[shard] = safe_open(str(shard), framework="pt", device="cpu")
        t = handles[shard].get_tensor(name)
        if t.is_floating_point() and t.dtype != target_dtype:
            t = t.to(dtype=target_dtype)
        return t.contiguous()

    tmp_arena = arena_path.with_suffix(".bin.tmp")
    layers_meta = []
    cur_file_off = 0

    print(f"[elastic-pin] Packing {num_layers} layers ({dtype_name}) into 2 MiB-aligned arena...")
    with open(tmp_arena, "wb") as f:
        for lidx in range(num_layers):
            # Align each layer start to a 2 MiB slab boundary
            aligned_start = _align_up(cur_file_off, SLAB_ALIGN)
            if aligned_start > cur_file_off:
                f.write(b"\x00" * (aligned_start - cur_file_off))
                cur_file_off = aligned_start

            layer_start = cur_file_off
            layer_rel = 0
            tensors_meta = []

            for full_name in layer_keys[lidx]:
                t = get_tensor(full_name)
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

                rel_name = full_name[len(f"{layer_prefix}.{lidx}."):]
                tensors_meta.append({
                    "name": rel_name,
                    "offset": t_off,
                    "nbytes": nbytes,
                    "dtype": str(t.dtype).replace("torch.", ""),
                    "shape": list(t.shape),
                })
                layer_rel += nbytes
                cur_file_off += nbytes
                del t

            layers_meta.append({
                "layer_idx": lidx,
                "file_offset": layer_start,
                "nbytes": layer_rel,
                "tensors": tensors_meta,
            })

        # Pad tail to 4 KiB page boundary
        final_len = _align_up(cur_file_off, 4096)
        if final_len > cur_file_off:
            f.write(b"\x00" * (final_len - cur_file_off))

    os.replace(tmp_arena, arena_path)
    manifest = {
        "complete": True,
        "layer_prefix": layer_prefix,
        "num_layers": num_layers,
        "dtype": dtype_name,
        "max_layer_bytes": max((m["nbytes"] for m in layers_meta), default=0),
        "total_arena_bytes": final_len,
        "layers": layers_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[elastic-pin] Arena ready: {arena_path} ({final_len / (1024**3):.2f} GiB)")
    return arena_path, manifest
