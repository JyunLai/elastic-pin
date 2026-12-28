"""Abstract WeightCodec plugin interface and zero-copy LayerBinding protocol."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import torch
import torch.nn as nn


def resolve_submodule(root: nn.Module, dotted_name: str) -> Tuple[nn.Module, str]:
    """Resolve a dotted attribute path on root into (parent_module, leaf_attr)."""
    parts = dotted_name.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    return cur, parts[-1]


class TensorWriter(Protocol):
    """Streaming writer passed to WeightCodec.pack_layer for 256B-aligned writes."""

    def write(self, tensor: torch.Tensor) -> Tuple[int, int]:
        """Write contiguous CPU tensor and return (layer_relative_offset, nbytes)."""
        ...


class LayerBinding(Protocol):
    """Pre-built zero-copy view binding for a single layer & GPU buffer slot."""

    def apply(self) -> None:
        """Bind pre-allocated GPU tensor views to layer submodules with zero alloc."""
        ...


class DenseLayerBinding:
    """Binds plain FP16/BF16/INT parameters and buffers onto nn.Module attributes."""

    __slots__ = ("_entries",)

    def __init__(self, entries: List[Tuple[nn.Module, str, bool, Any]]):
        self._entries = entries

    def apply(self) -> None:
        for parent, attr, is_buf, obj in self._entries:
            if is_buf:
                parent._buffers[attr] = obj
            else:
                parent._parameters[attr] = obj


class WeightCodec(ABC):
    """
    Plugin interface decoupling weight storage/quantization format from
    libelasticpin's 2 MiB slab pool and streaming scheduler.
    """

    format_name: str = "unknown"

    def __init__(self, compute_dtype: torch.dtype):
        self.compute_dtype = compute_dtype

    @property
    def compute_name(self) -> str:
        return str(self.compute_dtype).replace("torch.", "")

    @property
    @abstractmethod
    def cache_tag(self) -> str:
        """Short tag used in arena/manifest filenames (e.g. 'float16', 'nf4_g64')."""

    @property
    def display_name(self) -> str:
        return self.cache_tag

    def cache_key_payload(self, snapshot_dir: Path, layer_prefix: str, num_layers: int) -> str:
        """Deterministic string hashed to locate the on-disk 2 MiB-aligned arena."""
        return (
            f"{snapshot_dir.resolve()}|{layer_prefix}|{num_layers}|"
            f"{self.cache_tag}|{self.compute_name}|v1"
        )

    def configure_from_model_config(self, config: Any) -> "WeightCodec":
        """Optional hook to refine codec parameters (e.g. group_size) from config.json."""
        return self

    def prepare_config_for_skeleton(self, config: Any) -> None:
        """Optional hook to adjust HF config before meta-device skeleton instantiation."""
        return None

    def format_pack_banner(self, num_layers: int) -> str:
        return f"[elastic-pin] Packing {num_layers} layers ({self.cache_tag}) into 2 MiB-aligned arena..."

    @abstractmethod
    def pack_layer(
        self,
        layer_idx: int,
        layer_prefix: str,
        layer_keys: List[str],
        get_raw_tensor: Callable[[str], torch.Tensor],
        writer: TensorWriter,
        pack_state: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Pack one layer's safetensors into the arena via writer and return metadata."""

    def finalize_pack(
        self,
        pack_state: Dict[str, Any],
        total_arena_bytes: int,
    ) -> Dict[str, Any]:
        """Optional cleanup after packing; returns extra top-level manifest fields."""
        return {}

    def format_pack_summary(
        self,
        arena_path: Path,
        total_arena_bytes: int,
        manifest: Dict[str, Any],
    ) -> str:
        return f"[elastic-pin] Arena ready: {arena_path} ({total_arena_bytes / (1024**3):.2f} GiB)"

    @abstractmethod
    def build_layer_bindings(
        self,
        layer_mod: nn.Module,
        layer_meta: Dict[str, Any],
        backing_buf: torch.Tensor,
        scratch_holder: List[Optional[torch.Tensor]],
    ) -> LayerBinding:
        """
        Optionally replace submodules (e.g. nn.Linear -> quantized linear) and return
        a reusable zero-copy LayerBinding pointing into backing_buf.
        """
