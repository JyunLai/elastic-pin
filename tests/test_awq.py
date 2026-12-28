"""Unit tests for zero-dependency AutoAWQ GEMM codec and Triton W4A16 kernels."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from elastic_pin.codecs import AWQCodec, ElasticAWQLinear, resolve_codec
from elastic_pin.codecs.awq import (
    AWQ_ORDER,
    HAS_TRITON,
    awq_dequant_into,
    awq_gemv,
    awq_linear_dequant,
    dequantize_awq_ref,
    pack_awq_gemm_ref,
)
from elastic_pin.packer import pack_layers_arena


def test_awq_interleaved_bit_packing_exact():
    """Verify exact AutoAWQ GEMM bit-order [0, 2, 4, 6, 1, 3, 5, 7] unpack roundtrip."""
    # Construct known 4-bit integers [0..15] across 8 columns, zero=3, scale=0.5
    vals = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.int32)
    zeros = torch.tensor([[3, 3, 3, 3, 3, 3, 3, 3]], dtype=torch.int32)
    scales = torch.full((1, 8), 0.5, dtype=torch.float16)

    qweight = torch.zeros((1, 1), dtype=torch.int32)
    qzeros = torch.zeros((1, 1), dtype=torch.int32)
    for nibble_idx, col_idx in enumerate(AWQ_ORDER):
        qweight[0, 0] |= vals[0, col_idx] << (nibble_idx * 4)
        qzeros[0, 0] |= zeros[0, col_idx] << (nibble_idx * 4)

    w = dequantize_awq_ref(qweight, qzeros, scales, group_size=1, out_dtype=torch.float16)
    expected = ((vals - zeros).float() * 0.5).to(torch.float16)
    torch.testing.assert_close(w, expected, atol=0.0, rtol=0.0)


def test_awq_cpu_quant_dequant_accuracy():
    torch.manual_seed(42)
    w = torch.randn(256, 128, dtype=torch.float16) * 0.05
    qw, qz, sc = pack_awq_gemm_ref(w, group_size=128)
    assert qw.shape == (256, 16) and qw.dtype == torch.int32
    assert qz.shape == (2, 16) and qz.dtype == torch.int32
    assert sc.shape == (2, 128) and sc.dtype == torch.float16

    w_hat = dequantize_awq_ref(qw, qz, sc, group_size=128, out_dtype=torch.float16)
    rel_err = (w_hat.float() - w.float()).norm() / w.float().norm()
    assert rel_err < 0.12, f"Unexpectedly high AWQ 4-bit quantization error: {rel_err:.4f}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
@pytest.mark.parametrize(
    "in_features,out_features,has_bias",
    [
        (3584, 512, True),
        (3584, 3584, False),
        (3584, 18944, False),
    ],
)
def test_awq_triton_dequant_gemv_and_prefill_parity(in_features, out_features, has_bias):
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    w = torch.randn(in_features, out_features, dtype=torch.float16, device=device) * 0.02
    bias = torch.randn(out_features, dtype=torch.float16, device=device) * 0.05 if has_bias else None

    qw, qz, sc = pack_awq_gemm_ref(w, group_size=128)
    w_ref = dequantize_awq_ref(qw, qz, sc, group_size=128, out_dtype=torch.float16)

    # 1. Exact Triton dequantization parity
    w_triton = torch.empty((in_features, out_features), dtype=torch.float16, device=device)
    awq_dequant_into(qw, qz, sc, w_triton, group_size=128)
    torch.testing.assert_close(w_triton, w_ref, atol=0.0, rtol=0.0)

    # 2. Decode GEMV parity (M = 1 and M = 3)
    for M in (1, 3):
        x = torch.randn(1, M, in_features, dtype=torch.float16, device=device)
        y_ref = torch.matmul(x, w_ref) + (bias if bias is not None else 0)
        y_gemv = awq_gemv(x, qw, qz, sc, bias=bias, group_size=128)
        torch.testing.assert_close(y_gemv, y_ref, atol=1e-2, rtol=1e-2)

    # 3. Prefill scratch-buffer matmul parity (M = 16)
    scratch = [None]
    x_pre = torch.randn(1, 16, in_features, dtype=torch.float16, device=device)
    y_ref_pre = torch.matmul(x_pre, w_ref) + (bias if bias is not None else 0)
    y_pre = awq_linear_dequant(x_pre, qw, qz, sc, bias=bias, group_size=128, scratch_holder=scratch)
    torch.testing.assert_close(y_pre, y_ref_pre, atol=1e-2, rtol=1e-2)
    assert scratch[0] is not None and scratch[0].numel() >= in_features * out_features


def test_awq_codec_auto_resolve_pack_and_bind(tmp_path: Path):
    qcfg = {
        "bits": 4,
        "group_size": 128,
        "modules_to_not_convert": None,
        "quant_method": "awq",
        "version": "gemm",
        "zero_point": True,
    }
    codec = resolve_codec("auto", supports_bf16=True, quant_config=qcfg)
    assert isinstance(codec, AWQCodec)
    assert codec.group_size == 128
    assert codec.compute_dtype == torch.float16

    cfg_obj = SimpleNamespace(quantization_config=dict(qcfg))
    codec.configure_from_model_config(cfg_obj)
    codec.prepare_config_for_skeleton(cfg_obj)
    assert cfg_obj.quantization_config is None

    # Build a synthetic 2-layer AWQ safetensors snapshot & pack via pack_layers_arena
    torch.manual_seed(7)
    w0 = torch.randn(256, 64, dtype=torch.float16) * 0.04
    b0 = torch.randn(64, dtype=torch.float16) * 0.02
    qw0, qz0, sc0 = pack_awq_gemm_ref(w0, group_size=128)
    ln_w = torch.ones(64, dtype=torch.float16)

    snap = tmp_path / "awq_snap"
    snap.mkdir()
    tensors = {}
    for lidx in range(2):
        p = f"model.layers.{lidx}"
        tensors[f"{p}.proj.qweight"] = qw0.clone()
        tensors[f"{p}.proj.qzeros"] = qz0.clone()
        tensors[f"{p}.proj.scales"] = sc0.clone()
        tensors[f"{p}.proj.bias"] = b0.clone()
        tensors[f"{p}.norm.weight"] = ln_w.clone()
    save_file(tensors, str(snap / "model.safetensors"))

    arena_path, manifest = pack_layers_arena(
        snapshot_dir=snap,
        layer_prefix="model.layers",
        num_layers=2,
        cache_dir=tmp_path / "cache",
        codec=codec,
    )
    assert arena_path.exists()
    assert manifest["format"] == "awq"
    assert manifest["quantized_matrices"] == 2
    payload_bytes = sum(m["nbytes"] for m in manifest["layers"])
    assert manifest["fp16_equiv_bytes"] / payload_bytes > 3.0

    class TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(256, 64, bias=True)
            self.norm = nn.LayerNorm(64, elementwise_affine=True)

    layer = TinyLayer().eval()
    lmeta = manifest["layers"][0]
    with open(arena_path, "rb") as f:
        f.seek(int(lmeta["file_offset"]))
        raw = f.read(int(lmeta["nbytes"]))

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(dev)
    scratch = [None]
    binding = codec.build_layer_bindings(layer, lmeta, buf, scratch)
    binding.apply()

    assert isinstance(layer.proj, ElasticAWQLinear)
    x = torch.randn(1, 1, 256, dtype=torch.float16, device=dev)
    y = layer.proj(x)
    w_ref = dequantize_awq_ref(qw0.to(dev), qz0.to(dev), sc0.to(dev), group_size=128)
    y_ref = torch.matmul(x, w_ref) + b0.to(dev)
    torch.testing.assert_close(y, y_ref, atol=1e-2, rtol=1e-2)
