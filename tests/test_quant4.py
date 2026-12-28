"""Unit tests for NF4 quantization, Triton SM 7.5 kernels, and ElasticNF4Linear."""

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from elastic_pin.quant4 import (
    HAS_TRITON,
    ElasticNF4Linear,
    dequantize_nf4_ref,
    nf4_dequant_into,
    nf4_gemv,
    quantize_nf4_groupwise,
)


def test_nf4_cpu_roundtrip_accuracy():
    torch.manual_seed(42)
    w = torch.randn((128, 256), dtype=torch.float16) * 0.02
    qw, sc = quantize_nf4_groupwise(w, group_size=64)

    assert qw.dtype == torch.uint8 and qw.shape == (128, 128)
    assert sc.dtype == torch.float16 and sc.shape == (128, 4)

    w_hat = dequantize_nf4_ref(qw, sc, group_size=64, out_dtype=torch.float16)
    rel_l2 = (w.float() - w_hat.float()).norm() / w.float().norm()
    cos = F.cosine_similarity(w.float().flatten(), w_hat.float().flatten(), dim=0)

    assert rel_l2 < 0.14, f"Unexpectedly high NF4 error: {rel_l2:.4f}"
    assert cos > 0.99, f"Unexpectedly low cosine similarity: {cos:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(not HAS_TRITON, reason="Triton required")
@pytest.mark.parametrize("out_f,in_f,has_bias", [(512, 3584, True), (3584, 3584, False)])
def test_nf4_triton_dequant_and_gemv_parity(out_f, in_f, has_bias):
    torch.manual_seed(7)
    w = torch.randn((out_f, in_f), dtype=torch.float16, device="cuda") * 0.02
    bias = (torch.randn((out_f,), dtype=torch.float16, device="cuda") * 0.05) if has_bias else None

    qw, sc = quantize_nf4_groupwise(w, group_size=64)
    w_ref = dequantize_nf4_ref(qw, sc, group_size=64, out_dtype=torch.float16)

    # 1. Triton dequant kernel must match PyTorch reference exactly
    w_tri = torch.empty_like(w_ref)
    nf4_dequant_into(qw, sc, w_tri, group_size=64)
    max_dq_diff = (w_tri.float() - w_ref.float()).abs().max().item()
    assert max_dq_diff == 0.0, f"Dequant mismatch: max_diff={max_dq_diff}"

    # 2. Decode GEMV (M=1) parity
    x1 = torch.randn((1, 1, in_f), dtype=torch.float16, device="cuda")
    y_gemv = nf4_gemv(x1, qw, sc, bias, group_size=64)
    y_ref = F.linear(x1, w_ref, bias)
    max_gemv_diff = (y_gemv.float() - y_ref.float()).abs().max().item()
    assert y_gemv.shape == y_ref.shape
    assert max_gemv_diff < 2e-2, f"GEMV mismatch: max_diff={max_gemv_diff}"

    # 3. ElasticNF4Linear prefill (M=16) & decode (M=1) paths
    mod = ElasticNF4Linear(in_f, out_f, has_bias=has_bias, group_size=64)
    mod.qweight = qw
    mod.scales = sc
    mod.bias = bias
    x16 = torch.randn((1, 16, in_f), dtype=torch.float16, device="cuda")
    y_prefill = mod(x16)
    y_prefill_ref = F.linear(x16, w_ref, bias)
    assert torch.allclose(y_prefill, y_prefill_ref, atol=1e-2, rtol=1e-2)
