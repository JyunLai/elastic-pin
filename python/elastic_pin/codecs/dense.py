"""Dense FP16 / BF16 WeightCodec."""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn

from .base import DenseLayerBinding, LayerBinding, TensorWriter, WeightCodec, resolve_submodule


class DenseCodec(WeightCodec):
    """Uncompressed dense floating-point codec (FP16 / BF16)."""

    format_name = "dense"

    def __init__(self, compute_dtype: torch.dtype):
        super().__init__(compute_dtype=compute_dtype)

    @property
    def cache_tag(self) -> str:
        return self.compute_name

    def cache_key_payload(self, snapshot_dir: Path, layer_prefix: str, num_layers: int) -> str:
        # Preserve exact v0.3–v0.5 cache key format so existing FP16/BF16 arenas are reused.
        return f"{snapshot_dir.resolve()}|{layer_prefix}|{num_layers}|{self.compute_name}|v1"

    def pack_layer(
        self,
        layer_idx: int,
        layer_prefix: str,
        layer_keys: List[str],
        get_raw_tensor: Callable[[str], torch.Tensor],
        writer: TensorWriter,
        pack_state: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        tensors_meta: List[Dict[str, Any]] = []
        strip_prefix = f"{layer_prefix}.{layer_idx}."
        for full_name in layer_keys:
            t = get_raw_tensor(full_name)
            if t.is_floating_point() and t.dtype != self.compute_dtype:
                t = t.to(dtype=self.compute_dtype)
            t_off, nbytes = writer.write(t)
            rel_name = full_name[len(strip_prefix):]
            tensors_meta.append({
                "name": rel_name,
                "offset": t_off,
                "nbytes": nbytes,
                "dtype": str(t.dtype).replace("torch.", ""),
                "shape": list(t.shape),
            })
            del t
        return tensors_meta

    def build_layer_bindings(
        self,
        layer_mod: nn.Module,
        layer_meta: Dict[str, Any],
        backing_buf: torch.Tensor,
        scratch_holder: List[Optional[torch.Tensor]],
    ) -> LayerBinding:
        entries = []
        for tm in layer_meta["tensors"]:
            parent, attr = resolve_submodule(layer_mod, tm["name"])
            is_buf = attr in parent._buffers
            tdtype = getattr(torch, tm["dtype"])
            tshape = tuple(tm["shape"])
            off = int(tm["offset"])
            nb = int(tm["nbytes"])
            v = backing_buf[off : off + nb].view(tdtype).view(tshape)
            obj = v if is_buf else nn.Parameter(v, requires_grad=False)
            entries.append((parent, attr, is_buf, obj))
        return DenseLayerBinding(entries)
