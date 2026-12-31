import time
import torch

from elastic_pin.calibrate import (
    CALIB_SCHEMA_VERSION,
    HardwareCalibration,
    calibrate_hardware,
    hardware_fingerprint,
)


def _make_calib(**overrides) -> HardwareCalibration:
    base = dict(
        schema_version=CALIB_SCHEMA_VERSION,
        fingerprint="test_fp",
        gpu_name="Synthetic GPU",
        compute_capability="7.5",
        arch_tier="sm75",
        host_register_readonly_supported=False,
        cpu_model="Synthetic CPU",
        cpu_threads=12,
        torch_threads=6,
        shared_host_pool_supported=True,
        pcie_h2d_gbps=12.0,
        t_dma_per_mb_ms=1.04 / 12.0,
        t_pin_per_slab_ms=1.25,
        best_cpu_dtype="float16",
        t_cpu_fp16_per_mb_ms=0.50 / 12.0,
        t_cpu_fp32_per_mb_ms=1.10 / 12.0,
        t_cpu_1tok_per_mb_ms=0.50 / 12.0,
        t_cpu_4tok_per_mb_ms=1.40 / 12.0,
        t_gpu_1tok_per_mb_ms=0.08 / 12.0,
        calibrated_at_unix=time.time(),
    )
    base.update(overrides)
    return HardwareCalibration(**base)


def test_cost_model_adapts_across_hardware_archetypes():
    expert_12mb = 12 * 1024 * 1024

    # 1. PCIe 3.0 + fast DDR4 AVX2 CPU (e.g., GTX 1660 Ti + i5-10400): enables fallback AND co-execution
    mid = _make_calib()
    pol_mid = mid.recommend_moe_policy(
        expert_raw_bytes=expert_12mb, top_k=8, num_layers=16, num_experts=64, num_vram_slots=280
    )
    assert pol_mid.enable_cpu_fallback is True
    assert pol_mid.cpu_fallback_max_tokens >= 4
    assert pol_mid.cpu_coexec_cap >= 1
    assert pol_mid.prepin_min_freq == 2

    # 2. PCIe 5.0 H100 (50 GB/s DMA) + slower relative CPU: disables co-execution (GPU DMA wins!)
    hpc = _make_calib(
        pcie_h2d_gbps=50.0,
        t_dma_per_mb_ms=0.25 / 12.0,
        t_pin_per_slab_ms=0.20,
        cpu_threads=32,
        t_cpu_1tok_per_mb_ms=0.60 / 12.0,
        t_cpu_4tok_per_mb_ms=1.80 / 12.0,
    )
    pol_hpc = hpc.recommend_moe_policy(
        expert_raw_bytes=expert_12mb, top_k=8, num_layers=16, num_experts=64, num_vram_slots=280
    )
    assert pol_hpc.cpu_coexec_cap == 0
    assert pol_hpc.prepin_min_freq == 1

    # 3. PCIe 3.0 x4 eGPU (3.0 GB/s) + fast 32-core DDR5: aggressively offloads non-admitted misses to CPU
    egpu = _make_calib(
        pcie_h2d_gbps=3.0,
        t_dma_per_mb_ms=4.0 / 12.0,
        t_pin_per_slab_ms=1.5,
        t_cpu_1tok_per_mb_ms=0.35 / 12.0,
        t_cpu_4tok_per_mb_ms=0.95 / 12.0,
    )
    pol_egpu = egpu.recommend_moe_policy(
        expert_raw_bytes=expert_12mb, top_k=8, num_layers=16, num_experts=64, num_vram_slots=160
    )
    assert pol_egpu.cpu_coexec_cap >= pol_mid.cpu_coexec_cap

    # 4. Without shared host pointer (DONTNEED conflict risk): must force coexec_cap = 0
    no_shared = _make_calib(shared_host_pool_supported=False)
    pol_ns = no_shared.recommend_moe_policy(
        expert_raw_bytes=expert_12mb, top_k=8, num_layers=16, num_experts=64, num_vram_slots=280
    )
    assert pol_ns.cpu_coexec_cap == 0


def test_live_calibrate_and_disk_cache(tmp_path):
    fp = hardware_fingerprint(0)
    assert len(fp) == 12

    c1 = calibrate_hardware(0, force=True, cache_dir=tmp_path)
    assert c1.fingerprint == fp
    assert c1.t_cpu_1tok_per_mb_ms > 0
    if torch.cuda.is_available():
        assert c1.pcie_h2d_gbps > 1.0
        assert c1.shared_host_pool_supported is True

    # Second call must load instantaneously from disk cache
    t0 = time.perf_counter()
    c2 = calibrate_hardware(0, force=False, cache_dir=tmp_path)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert c2.calibrated_at_unix == c1.calibrated_at_unix
    assert dt_ms < 50.0


def test_cost_model_nf4_prefers_gpu_dma():
    # NF4 3.19 MiB expert: DMA=0.27ms, Pin=0.50ms vs CPU NF4 dequant ~28ms -> disable CPU fallback & coexec
    mid = _make_calib(t_cpu_nf4_1tok_per_mb_ms=9.0, t_pin_per_slab_ms=0.25)
    pol_nf4 = mid.recommend_moe_policy(
        expert_raw_bytes=3342336, top_k=8, num_layers=16, num_experts=64, num_vram_slots=300, quant="nf4"
    )
    assert pol_nf4.enable_cpu_fallback is False
    assert pol_nf4.cpu_coexec_cap == 0


def test_calibrate_populates_and_preserves_gemm_dtype(tmp_path):
    """Ensure CUDA calibration records real GEMM TFLOPS and self-heals legacy 0.0 profiles."""
    import json
    import torch
    from elastic_pin.calibrate import calibrate_hardware, hardware_fingerprint
    from elastic_pin.quant4 import clear_gemm_compute_dtype_cache, resolve_gemm_compute_dtype

    if not torch.cuda.is_available():
        return

    clear_gemm_compute_dtype_cache()
    c1 = calibrate_hardware(0, force=True, cache_dir=tmp_path)
    assert c1.gpu_fp16_tflops > 0.0 and c1.gpu_fp32_tflops > 0.0
    expected_dt = torch.float32 if c1.preferred_gemm_dtype == "float32" else torch.float16
    assert resolve_gemm_compute_dtype(torch.device("cuda:0")) == expected_dt

    # Simulate legacy profile on disk with missing/zero GEMM TFLOPS & default float16
    fp = hardware_fingerprint(0)
    prof_path = tmp_path / f"hw_profile_{fp}.json"
    d = json.loads(prof_path.read_text(encoding="utf-8"))
    d["preferred_gemm_dtype"] = "float16"
    d["gpu_fp16_tflops"] = 0.0
    d["gpu_fp32_tflops"] = 0.0
    prof_path.write_text(json.dumps(d), encoding="utf-8")

    clear_gemm_compute_dtype_cache()
    c2 = calibrate_hardware(0, force=False, cache_dir=tmp_path)
    assert c2.gpu_fp16_tflops > 0.0 and c2.gpu_fp32_tflops > 0.0
    assert c2.preferred_gemm_dtype == c1.preferred_gemm_dtype
    assert resolve_gemm_compute_dtype(torch.device("cuda:0")) == expected_dt
