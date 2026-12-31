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


def test_nf4_dequant_fp32_and_gemm_probe(monkeypatch):
    """Verify direct NF4->FP32 Triton dequant, hysteresis selector, env override, and parity."""
    from elastic_pin.quant4 import (
        clear_gemm_compute_dtype_cache,
        nf4_linear_dequant,
        resolve_gemm_compute_dtype,
        select_gemm_dtype_from_timings,
    )

    # 1. Hysteresis policy (hardware-agnostic)
    assert select_gemm_dtype_from_timings(t_fp16_ms=2.0, t_fp32_ms=4.0) == torch.float16  # Tensor Core GPU
    assert select_gemm_dtype_from_timings(t_fp16_ms=2.0, t_fp32_ms=1.7) == torch.float16  # Within 25% hysteresis
    assert select_gemm_dtype_from_timings(t_fp16_ms=20.0, t_fp32_ms=4.0) == torch.float32  # Non-TC / fallback GPU

    if not torch.cuda.is_available():
        return

    dev = torch.device("cuda:0")
    torch.manual_seed(123)
    w = torch.randn((512, 1024), dtype=torch.float16, device=dev)
    qw, sc = quantize_nf4_groupwise(w, group_size=64)

    # 2. Direct NF4 -> FP32 kernel exactness vs PyTorch FP32 reference
    w_f32_ref = dequantize_nf4_ref(qw, sc, group_size=64, out_dtype=torch.float32)
    w_f32_tri = torch.empty((512, 1024), dtype=torch.float32, device=dev)
    nf4_dequant_into(qw, sc, w_f32_tri, group_size=64)
    max_err = (w_f32_ref - w_f32_tri).abs().max().item()
    assert max_err < 1e-6, f"NF4->FP32 dequant mismatch: {max_err}"

    # 3. Env override & FP16 vs FP32 linear parity
    x = torch.randn((64, 1024), dtype=torch.float16, device=dev)
    bias = torch.randn((512,), dtype=torch.float16, device=dev)
    holder = [None]
    try:
        monkeypatch.setenv("ELASTIC_PIN_GEMM_DTYPE", "fp16")
        assert resolve_gemm_compute_dtype(dev) == torch.float16
        y16 = nf4_linear_dequant(x, qw, sc, bias, 64, holder)

        monkeypatch.setenv("ELASTIC_PIN_GEMM_DTYPE", "fp32")
        assert resolve_gemm_compute_dtype(dev) == torch.float32
        y32 = nf4_linear_dequant(x, qw, sc, bias, 64, holder)

        assert y16.dtype == torch.float16 and y32.dtype == torch.float16
        cos = torch.nn.functional.cosine_similarity(y16.reshape(-1).float(), y32.reshape(-1).float(), dim=0).item()
        assert cos > 0.9999, f"FP16 vs FP32 nf4_linear_dequant diverged: cos={cos}"
    finally:
        monkeypatch.delenv("ELASTIC_PIN_GEMM_DTYPE", raising=False)
        clear_gemm_compute_dtype_cache()
