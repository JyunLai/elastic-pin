"""Codec registry and automatic codec resolution for libelasticpin."""

from typing import Any, Callable, Dict, Optional

import torch

from .awq import AWQCodec, AWQLayerBinding, ElasticAWQLinear
from .base import DenseLayerBinding, LayerBinding, TensorWriter, WeightCodec, resolve_submodule
from .dense import DenseCodec
from .nf4 import NF4Codec, NF4LayerBinding

CodecFactory = Callable[..., WeightCodec]

_CODEC_REGISTRY: Dict[str, CodecFactory] = {}


def register_codec(name: str, factory: Optional[CodecFactory] = None):
    """Register a WeightCodec factory under one canonical name (supports decorator usage)."""
    key = name.strip().lower()

    def _decorator(fn: CodecFactory) -> CodecFactory:
        _CODEC_REGISTRY[key] = fn
        return fn

    if factory is not None:
        return _decorator(factory)
    return _decorator


def list_codecs() -> list[str]:
    return sorted(_CODEC_REGISTRY.keys())


def _default_compute_dtype(supports_bf16: bool) -> torch.dtype:
    return torch.bfloat16 if supports_bf16 else torch.float16


def _register_builtins() -> None:
    register_codec(
        "fp16",
        lambda *, compute_dtype=None, **_: DenseCodec(compute_dtype=torch.float16),
    )
    register_codec(
        "float16",
        lambda *, compute_dtype=None, **_: DenseCodec(compute_dtype=torch.float16),
    )
    register_codec(
        "bf16",
        lambda *, compute_dtype=None, **_: DenseCodec(compute_dtype=torch.bfloat16),
    )
    register_codec(
        "bfloat16",
        lambda *, compute_dtype=None, **_: DenseCodec(compute_dtype=torch.bfloat16),
    )
    for alias in ("nf4", "int4", "4bit"):
        register_codec(
            alias,
            lambda *, compute_dtype, device_id=0, group_size=64, **_: NF4Codec(
                compute_dtype=compute_dtype,
                group_size=group_size,
                quant_device=f"cuda:{device_id}",
            ),
        )
    for alias in ("awq", "awq_gemm"):
        register_codec(
            alias,
            lambda *, compute_dtype=None, quant_config=None, group_size=128, **_: AWQCodec(
                compute_dtype=torch.float16,
                group_size=int((quant_config or {}).get("group_size", group_size)),
            ),
        )


_register_builtins()


def resolve_codec(
    dtype: str = "auto",
    *,
    supports_bf16: bool = False,
    device_id: int = 0,
    quant_config: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> WeightCodec:
    """Resolve a dtype/codec selector string and optional model quant_config into a WeightCodec."""
    key = dtype.strip().lower()
    compute_dtype = _default_compute_dtype(supports_bf16)

    if key == "auto":
        if isinstance(quant_config, dict):
            qmethod = str(quant_config.get("quant_method", "")).strip().lower()
            if qmethod and qmethod in _CODEC_REGISTRY:
                return _CODEC_REGISTRY[qmethod](
                    compute_dtype=compute_dtype,
                    device_id=device_id,
                    quant_config=quant_config,
                    **kwargs,
                )
        return DenseCodec(compute_dtype=compute_dtype)

    factory = _CODEC_REGISTRY.get(key)
    if factory is None:
        raise ValueError(
            f"Unsupported dtype/codec: {dtype!r}. Registered codecs: {list_codecs()}"
        )
    return factory(
        compute_dtype=compute_dtype,
        device_id=device_id,
        quant_config=quant_config,
        **kwargs,
    )


__all__ = [
    "AWQCodec",
    "AWQLayerBinding",
    "DenseCodec",
    "DenseLayerBinding",
    "ElasticAWQLinear",
    "LayerBinding",
    "NF4Codec",
    "NF4LayerBinding",
    "TensorWriter",
    "WeightCodec",
    "list_codecs",
    "register_codec",
    "resolve_codec",
    "resolve_submodule",
]
