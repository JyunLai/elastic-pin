"""Unit tests for the pluggable WeightCodec interface, registry, and arena packing."""

import hashlib
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from elastic_pin.codecs import (
    DenseCodec,
    NF4Codec,
    WeightCodec,
    register_codec,
    resolve_codec,
)
from elastic_pin.packer import pack_layers_arena


def _make_tiny_layer_model():
    class TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(128, 64, bias=True)
            self.norm = nn.LayerNorm(64)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([TinyLayer(), TinyLayer()])

    return TinyModel().eval()


def _save_tiny_snapshot(tmp_path: Path, model: nn.Module) -> Path:
    snap = tmp_path / "snap"
    snap.mkdir(parents=True, exist_ok=True)
    sd = {f"model.{k}": v.detach().to(torch.float16).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(snap / "model.safetensors"))
    return snap


def test_cache_key_backwards_compatibility(tmp_path: Path):
    snap = tmp_path / "dummy"
    snap.mkdir()

    dense = DenseCodec(torch.float16)
    expected_dense = f"{snap.resolve()}|model.layers|28|float16|v1"
    assert dense.cache_key_payload(snap, "model.layers", 28) == expected_dense

    nf4 = NF4Codec(torch.float16, group_size=64)
    expected_nf4 = f"{snap.resolve()}|model.layers|28|nf4_g64|float16|v1"
    assert nf4.cache_key_payload(snap, "model.layers", 28) == expected_nf4


def test_codec_registry_and_auto_resolution():
    c_fp16 = resolve_codec("fp16", supports_bf16=True)
    assert isinstance(c_fp16, DenseCodec) and c_fp16.compute_dtype == torch.float16

    c_auto_bf16 = resolve_codec("auto", supports_bf16=True)
    assert isinstance(c_auto_bf16, DenseCodec) and c_auto_bf16.compute_dtype == torch.bfloat16

    c_nf4 = resolve_codec("nf4", supports_bf16=False, device_id=0)
    assert isinstance(c_nf4, NF4Codec) and c_nf4.group_size == 64

    with pytest.raises(ValueError):
        resolve_codec("nonexistent_codec_xyz")

    # Verify external plugin registration & auto-detection from quant_config
    class DummyPluginCodec(DenseCodec):
        format_name = "dummy_q"

    register_codec("dummy_q", lambda *, compute_dtype, **_: DummyPluginCodec(compute_dtype))
    c_plugin = resolve_codec("auto", quant_config={"quant_method": "dummy_q"})
    assert isinstance(c_plugin, DummyPluginCodec)


def test_dense_codec_pack_and_bind_roundtrip(tmp_path: Path):
    model = _make_tiny_layer_model()
    snap = _save_tiny_snapshot(tmp_path, model)
    cache_dir = tmp_path / "cache"

    codec = DenseCodec(torch.float16)
    arena_path, manifest = pack_layers_arena(
        snapshot_dir=snap,
        layer_prefix="model.layers",
        num_layers=2,
        cache_dir=cache_dir,
        codec=codec,
    )
    assert arena_path.exists()
    assert manifest["format"] == "dense"
    assert manifest["num_layers"] == 2

    # Bind layer 0 from packed arena into a fresh meta-style model on CPU
    fresh = _make_tiny_layer_model()
    lmeta = manifest["layers"][0]
    with open(arena_path, "rb") as f:
        f.seek(int(lmeta["file_offset"]))
        raw = f.read(int(lmeta["nbytes"]))
    buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    binding = codec.build_layer_bindings(fresh.layers[0], lmeta, buf, [None])
    binding.apply()

    torch.testing.assert_close(fresh.layers[0].proj.weight.data, model.layers[0].proj.weight.data.to(torch.float16))
    torch.testing.assert_close(fresh.layers[0].norm.bias.data, model.layers[0].norm.bias.data.to(torch.float16))


def test_nf4_codec_pack_and_bind_cpu(tmp_path: Path):
    model = _make_tiny_layer_model()
    snap = _save_tiny_snapshot(tmp_path, model)
    cache_dir = tmp_path / "cache"

    codec = NF4Codec(torch.float16, group_size=64, quant_device="cpu")
    arena_path, manifest = pack_layers_arena(
        snapshot_dir=snap,
        layer_prefix="model.layers",
        num_layers=2,
        cache_dir=cache_dir,
        codec=codec,
    )
    assert arena_path.exists()
    assert manifest["format"] == "nf4"
    assert manifest["quantized_matrices"] == 2

    fresh = _make_tiny_layer_model()
    lmeta = manifest["layers"][0]
    with open(arena_path, "rb") as f:
        f.seek(int(lmeta["file_offset"]))
        raw = f.read(int(lmeta["nbytes"]))
    buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    binding = codec.build_layer_bindings(fresh.layers[0], lmeta, buf, [None])
    binding.apply()

    assert fresh.layers[0].proj.__class__.__name__ == "ElasticNF4Linear"
    assert fresh.layers[0].proj.qweight.shape == (64, 64)
    assert fresh.layers[0].proj.scales.shape == (64, 2)
