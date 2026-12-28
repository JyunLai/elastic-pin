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
    layer_keys = _group_layer_keys(weight_map, layer_prefix, num_layers)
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
            aligned_start = _align_up(cur_file_off, SLAB_ALIGN)
            if aligned_start > cur_file_off:
                f.write(b"\x00" * (aligned_start - cur_file_off))
                cur_file_off = aligned_start

            layer_start = cur_file_off
            layer_rel = 0
            tensors_meta = []

            for full_name in layer_keys[lidx]:
                t = get_tensor(full_name)
                t_off, nbytes, layer_rel, cur_file_off = _write_tensor_aligned(
                    f, t, layer_rel, cur_file_off
                )
                rel_name = full_name[len(f"{layer_prefix}.{lidx}."):]
                tensors_meta.append({
                    "name": rel_name,
                    "offset": t_off,
                    "nbytes": nbytes,
                    "dtype": str(t.dtype).replace("torch.", ""),
                    "shape": list(t.shape),
                })
                del t

            layers_meta.append({
                "layer_idx": lidx,
                "file_offset": layer_start,
                "nbytes": layer_rel,
                "tensors": tensors_meta,
            })

        final_len = _align_up(cur_file_off, 4096)
        if final_len > cur_file_off:
            f.write(b"\x00" * (final_len - cur_file_off))

    os.replace(tmp_arena, arena_path)
    manifest = {
        "complete": True,
        "format": "dense",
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


def pack_layers_arena_nf4(
    snapshot_dir: Path,
    layer_prefix: str,
    num_layers: int,
    compute_dtype: torch.dtype,
    cache_dir: Path,
    group_size: int = 64,
    quant_device: str = "cuda:0",
) -> Tuple[Path, Dict]:
    """
    Packs all eligible 2D Linear weights in each decoder layer into group-wise NF4
    (uint8 packed nibbles + FP16 scales) inside a single 2 MiB-aligned binary arena.
    1D norms/biases remain in compute_dtype (FP16/BF16).
    """
    from .quant4 import quantize_nf4_groupwise

    tag = f"nf4_g{group_size}"
    compute_name = str(compute_dtype).replace("torch.", "")
    key = hashlib.sha256(
        f"{snapshot_dir.resolve()}|{layer_prefix}|{num_layers}|{tag}|{compute_name}|v1".encode()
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
    handles = {}
    qdev = torch.device(quant_device if torch.cuda.is_available() else "cpu")

    def get_raw_tensor(name: str) -> torch.Tensor:
        shard = weight_map[name]
        if shard not in handles:
            handles[shard] = safe_open(str(shard), framework="pt", device="cpu")
        return handles[shard].get_tensor(name)

    tmp_arena = arena_path.with_suffix(".bin.tmp")
    layers_meta = []
    cur_file_off = 0
    total_fp16_equiv_bytes = 0
    quantized_matrices = 0

    print(
        f"[elastic-pin] Packing {num_layers} layers ({tag}, compute={compute_name}, "
        f"quant_device={qdev}) into 2 MiB-aligned arena..."
    )
    with open(tmp_arena, "wb") as f:
        for lidx in range(num_layers):
            aligned_start = _align_up(cur_file_off, SLAB_ALIGN)
            if aligned_start > cur_file_off:
                f.write(b"\x00" * (aligned_start - cur_file_off))
                cur_file_off = aligned_start

            layer_start = cur_file_off
            layer_rel = 0
            tensors_meta = []

            for full_name in layer_keys[lidx]:
                t = get_raw_tensor(full_name)
                rel_name = full_name[len(f"{layer_prefix}.{lidx}."):]
                total_fp16_equiv_bytes += t.numel() * 2

                should_quant = (
                    rel_name.endswith(".weight")
                    and t.ndim == 2
                    and t.is_floating_point()
                    and t.numel() >= 4096
                    and (t.shape[1] % group_size == 0)
                )

                if should_quant:
                    t_dev = t.to(device=qdev, dtype=torch.float16) if t.dtype != torch.float16 else t.to(device=qdev)
                    qw_dev, sc_dev = quantize_nf4_groupwise(t_dev, group_size=group_size)
                    qw_cpu = qw_dev.cpu().contiguous()
                    sc_cpu = sc_dev.cpu().contiguous()
                    del t_dev, qw_dev, sc_dev, t

                    linear_name = rel_name[:-len(".weight")]
                    out_f, k_bytes = qw_cpu.shape
                    in_f = k_bytes * 2

                    qw_off, qw_nb, layer_rel, cur_file_off = _write_tensor_aligned(
                        f, qw_cpu, layer_rel, cur_file_off
                    )
                    tensors_meta.append({
                        "format": "nf4_qweight",
                        "linear_name": linear_name,
                        "name": rel_name,
                        "offset": qw_off,
                        "nbytes": qw_nb,
                        "dtype": "uint8",
                        "shape": list(qw_cpu.shape),
                        "orig_shape": [out_f, in_f],
                        "group_size": group_size,
                    })

                    sc_off, sc_nb, layer_rel, cur_file_off = _write_tensor_aligned(
                        f, sc_cpu, layer_rel, cur_file_off
                    )
                    tensors_meta.append({
                        "format": "nf4_scales",
                        "linear_name": linear_name,
                        "name": f"{linear_name}.__nf4_scales__",
                        "offset": sc_off,
                        "nbytes": sc_nb,
                        "dtype": "float16",
                        "shape": list(sc_cpu.shape),
                        "group_size": group_size,
                    })
                    del qw_cpu, sc_cpu
                    quantized_matrices += 1
                else:
                    if t.is_floating_point() and t.dtype != compute_dtype:
                        t = t.to(dtype=compute_dtype)
                    t_off, nbytes, layer_rel, cur_file_off = _write_tensor_aligned(
                        f, t, layer_rel, cur_file_off
                    )
                    tensors_meta.append({
                        "format": "dense",
                        "name": rel_name,
                        "offset": t_off,
                        "nbytes": nbytes,
                        "dtype": str(t.dtype).replace("torch.", ""),
                        "shape": list(t.shape),
                    })
                    del t

            layers_meta.append({
                "layer_idx": lidx,
                "file_offset": layer_start,
                "nbytes": layer_rel,
                "tensors": tensors_meta,
            })

        final_len = _align_up(cur_file_off, 4096)
        if final_len > cur_file_off:
            f.write(b"\x00" * (final_len - cur_file_off))

    if qdev.type == "cuda":
        torch.cuda.empty_cache()

    os.replace(tmp_arena, arena_path)
    ratio = total_fp16_equiv_bytes / max(final_len, 1)
    manifest = {
        "complete": True,
        "format": "nf4",
        "group_size": group_size,
        "compute_dtype": compute_name,
        "layer_prefix": layer_prefix,
        "num_layers": num_layers,
        "dtype": tag,
        "quantized_matrices": quantized_matrices,
        "fp16_equiv_bytes": total_fp16_equiv_bytes,
        "compression_ratio": round(ratio, 3),
        "max_layer_bytes": max((m["nbytes"] for m in layers_meta), default=0),
        "total_arena_bytes": final_len,
        "layers": layers_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"[elastic-pin] NF4 arena ready: {arena_path} ({final_len / (1024**3):.2f} GiB, "
        f"{ratio:.2f}x smaller than FP16, {quantized_matrices} matrices quantized)"
    )
    return arena_path, manifest
