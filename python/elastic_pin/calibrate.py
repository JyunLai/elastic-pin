"""L2 Hardware Micro-Calibrator: probes PCIe DMA, pin latency, CPU/GPU throughput & caches profile."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from ._native import ElasticPinPool, detect_hardware
from .quant4 import (
    dequantize_nf4_ref,
    probe_gemm_compute_dtype,
    quantize_nf4_groupwise,
    set_gemm_compute_dtype,
)
from .dispatch import detect_arch_profile

CALIB_SCHEMA_VERSION = "elastic_pin_hw_calib_v2"
SLAB_SIZE_BYTES = 2 * 1024 * 1024


def _read_cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown_cpu"


def hardware_fingerprint(device_id: int = 0) -> str:
    """Stable hash of GPU + CPU + RAM + torch thread count for disk profile caching."""
    cpu_model = _read_cpu_model()
    torch_threads = torch.get_num_threads()
    if torch.cuda.is_available():
        hw = detect_hardware(device_id)
        payload = {
            "schema": CALIB_SCHEMA_VERSION,
            "gpu": hw.gpu_name,
            "sm": f"{hw.compute_major}.{hw.compute_minor}",
            "ro_reg": hw.host_register_readonly_supported,
            "async_engines": hw.async_engine_count,
            "vram_bucket": int(round(hw.vram_total_mb / 128.0)),
            "ram_bucket": int(round(hw.host_ram_total_mb / 512.0)),
            "cpu": cpu_model,
            "cpu_threads": hw.cpu_threads,
            "torch_threads": torch_threads,
            "torch_version": torch.__version__,
            "cuda_version": str(torch.version.cuda),
        }
    else:
        payload = {
            "schema": CALIB_SCHEMA_VERSION,
            "gpu": "cpu_only",
            "cpu": cpu_model,
            "torch_threads": torch_threads,
        }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


@dataclass(frozen=True)
class MoEAutoPolicy:
    enable_cpu_fallback: bool
    cpu_fallback_max_tokens: int
    cpu_coexec_cap: int
    cpu_compute_dtype: str  # "float16" | "float32"
    prepin_min_freq: int
    prepin_pace_burst: int
    prepin_pace_delay_us: int
    est_t_dma_ms: float
    est_t_pin_ms: float
    est_t_cpu_1tok_ms: float
    reason: str
    est_t_gpu_1tok_ms: float = 0.08
    dynamic_coexec: bool = False

    def torch_cpu_dtype(self) -> torch.dtype:
        return torch.float16 if self.cpu_compute_dtype == "float16" else torch.float32


@dataclass(frozen=True)
class HardwareCalibration:
    schema_version: str
    fingerprint: str
    gpu_name: str
    compute_capability: str
    arch_tier: str
    host_register_readonly_supported: bool
    cpu_model: str
    cpu_threads: int
    torch_threads: int
    shared_host_pool_supported: bool
    pcie_h2d_gbps: float
    t_dma_per_mb_ms: float
    t_pin_per_slab_ms: float
    best_cpu_dtype: str
    t_cpu_fp16_per_mb_ms: float
    t_cpu_fp32_per_mb_ms: float
    t_cpu_1tok_per_mb_ms: float
    t_cpu_4tok_per_mb_ms: float
    t_gpu_1tok_per_mb_ms: float
    calibrated_at_unix: float
    t_cpu_nf4_1tok_per_mb_ms: float = 9.0
    preferred_gemm_dtype: str = "float16"
    gpu_fp16_tflops: float = 0.0
    gpu_fp32_tflops: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "HardwareCalibration":
        return cls(**d)

    def recommend_moe_policy(
        self,
        *,
        expert_raw_bytes: int,
        top_k: int,
        num_layers: int,
        num_experts: int,
        num_vram_slots: int,
        quant: str = "none",
    ) -> MoEAutoPolicy:
        """Analytical cost model turning probed physical constants into optimal MoE settings."""
        quant_mode = quant.lower()
        expert_mb = max(0.25, expert_raw_bytes / (1024.0 * 1024.0))
        expert_slabs = max(1, int(math.ceil(expert_raw_bytes / float(SLAB_SIZE_BYTES))))

        t_dma = expert_mb * self.t_dma_per_mb_ms
        t_pin = expert_slabs * self.t_pin_per_slab_ms
        if quant_mode in ("nf4", "awq"):
            # NF4 expert on CPU pays dequant + GEMV; scale by raw quantized MB
            t_cpu_1 = expert_mb * self.t_cpu_nf4_1tok_per_mb_ms
            t_cpu_4 = t_cpu_1 * 1.15
            t_gpu_1 = max(0.05, expert_mb * self.t_gpu_1tok_per_mb_ms * 2.0)
        else:
            t_cpu_1 = expert_mb * self.t_cpu_1tok_per_mb_ms
            t_cpu_4 = expert_mb * self.t_cpu_4tok_per_mb_ms
            t_gpu_1 = expert_mb * self.t_gpu_1tok_per_mb_ms

        # Linear interpolation of CPU expert time vs token batch size B
        slope = max(0.0, (t_cpu_4 - t_cpu_1) / 3.0)

        def est_cpu_ms(b: int) -> float:
            return t_cpu_1 + max(0, b - 1) * slope

        # 1. Cold-miss Tier-3 CPU fallback threshold: T_cpu(B) < 0.85 * (T_pin + T_dma)
        cold_gpu_cost = t_pin + t_dma
        max_toks = 0
        for b in range(1, 17):
            if est_cpu_ms(b) < 0.85 * cold_gpu_cost:
                max_toks = b
            else:
                break
        enable_cpu_fb = max_toks >= 1

        # 2. Heterogeneous Co-Execution (offload non-admitted pinned misses to CPU in parallel with GPU DMA)
        # Requires shared host pointer (no DONTNEED cold page faults) + CPU faster than PCIe DMA (with DRAM contention factor)
        cpu_coexec_cap = 0
        effective_cpu_concurrent = t_cpu_1 * 1.35  # Account for concurrent PCIe DMA + CPU DRAM bandwidth sharing
        if enable_cpu_fb and self.shared_host_pool_supported and effective_cpu_concurrent < 0.90 * t_dma:
            total_experts = max(1, num_layers * num_experts)
            # Skewed MoE routing concentrates ~2.0x above uniform slot ratio
            est_hit_rate = min(0.80, max(0.10, (num_vram_slots / float(total_experts)) * 2.0))
            est_t1_hits = top_k * est_hit_rate
            est_misses = max(1, int(round(top_k - est_t1_hits)))

            # Minimize makespan = max(GPU_time(m - c), CPU_time(c))
            # Assume ~1 miss/layer is admitted to VRAM (must go GPU), rest can be split
            max_offloadable = max(0, est_misses - 1)
            gpu_base = 0.25 + est_t1_hits * t_gpu_1
            cpu_base = 0.15  # Thread wakeup + tiny D2H/H2D hidden vector
            best_c = 0
            best_ms = gpu_base + est_misses * (t_dma + t_gpu_1)
            for c in range(1, max_offloadable + 1):
                gpu_t = gpu_base + (est_misses - c) * (t_dma + t_gpu_1)
                cpu_t = cpu_base + c * effective_cpu_concurrent
                mk = max(gpu_t, cpu_t)
                if mk < best_ms * 0.96:  # Require >=4% net win to avoid thread overhead
                    best_ms = mk
                    best_c = c
            cpu_coexec_cap = best_c

        # 3. Background pre-pin pacing: avoid mmap_lock contention when pin latency is high or cores are limited
        if self.t_pin_per_slab_ms > 0.6 or self.cpu_threads <= 12:
            prepin_min_freq = 2
            prepin_pace_burst = max(2, expert_slabs)
            prepin_pace_delay_us = 250
        else:
            prepin_min_freq = 1
            prepin_pace_burst = max(6, expert_slabs * 2)
            prepin_pace_delay_us = 50

        reason = (
            f"quant={quant_mode} PCIe={self.pcie_h2d_gbps:.1f}GB/s (T_dma={t_dma:.2f}ms, T_pin={t_pin:.2f}ms) vs "
            f"CPU[{self.best_cpu_dtype}]={t_cpu_1:.2f}ms -> "
            f"fallback={enable_cpu_fb}(max_tok={max_toks}), coexec_cap={cpu_coexec_cap}, "
            f"prepin_f>={prepin_min_freq}"
        )
        return MoEAutoPolicy(
            enable_cpu_fallback=enable_cpu_fb,
            cpu_fallback_max_tokens=max_toks,
            cpu_coexec_cap=cpu_coexec_cap,
            cpu_compute_dtype=self.best_cpu_dtype,
            prepin_min_freq=prepin_min_freq,
            prepin_pace_burst=prepin_pace_burst,
            prepin_pace_delay_us=prepin_pace_delay_us,
            est_t_dma_ms=t_dma,
            est_t_pin_ms=t_pin,
            est_t_cpu_1tok_ms=t_cpu_1,
            reason=reason,
            est_t_gpu_1tok_ms=t_gpu_1,
            dynamic_coexec=(cpu_coexec_cap > 0),
        )


def _probe_cpu_swiglu(dtype: torch.dtype, batch: int, hidden: int = 2048, inter: int = 1024, iters: int = 8) -> float:
    """Rotate across a ~96 MiB working set (> typical L3 cache) to measure real DRAM GEMV speed."""
    n_ring = 8 if dtype == torch.float16 else 4  # 8*12 MiB = 96 MiB (fp16) | 4*24 MiB = 96 MiB (fp32)
    x = torch.randn(batch, hidden, dtype=dtype)
    w_gu0 = torch.randn(2 * inter, hidden, dtype=dtype)
    w_dn0 = torch.randn(hidden, inter, dtype=dtype)
    gu_ring = [w_gu0.clone() for _ in range(n_ring)]
    dn_ring = [w_dn0.clone() for _ in range(n_ring)]
    # Warmup (prime threadpool & physical pages)
    for i in range(n_ring):
        g, u = F.linear(x, gu_ring[i]).chunk(2, dim=-1)
        _ = F.linear(F.silu(g) * u, dn_ring[i])
    run_iters = max(iters, n_ring)
    t0 = time.perf_counter()
    for i in range(run_iters):
        idx = i % n_ring
        g, u = F.linear(x, gu_ring[idx]).chunk(2, dim=-1)
        _ = F.linear(F.silu(g) * u, dn_ring[idx])
    return (time.perf_counter() - t0) * 1000.0 / run_iters


def _probe_cpu_nf4_swiglu(hidden: int = 1024, inter: int = 512, group_size: int = 64, iters: int = 3) -> float:
    """Return avg ms per MiB of packed NF4 weights for CPU dequant + GEMV."""
    w_gu = torch.randn(2 * inter, hidden, dtype=torch.float16) * 0.05
    w_dn = torch.randn(hidden, inter, dtype=torch.float16) * 0.05
    gu_q, gu_s = quantize_nf4_groupwise(w_gu, group_size=group_size)
    dn_q, dn_s = quantize_nf4_groupwise(w_dn, group_size=group_size)
    raw_mb = (gu_q.nbytes + gu_s.nbytes + dn_q.nbytes + dn_s.nbytes) / (1024.0 * 1024.0)
    x = torch.randn(1, hidden, dtype=torch.float16)
    # Warmup
    wg = dequantize_nf4_ref(gu_q, gu_s, group_size, torch.float16)
    wd = dequantize_nf4_ref(dn_q, dn_s, group_size, torch.float16)
    g, u = F.linear(x, wg).chunk(2, dim=-1)
    _ = F.linear(F.silu(g) * u, wd)
    t0 = time.perf_counter()
    for _ in range(iters):
        wg = dequantize_nf4_ref(gu_q, gu_s, group_size, torch.float16)
        wd = dequantize_nf4_ref(dn_q, dn_s, group_size, torch.float16)
        g, u = F.linear(x, wg).chunk(2, dim=-1)
        _ = F.linear(F.silu(g) * u, wd)
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    return ms / max(raw_mb, 1e-6)


def calibrate_hardware(
    device_id: int = 0,
    *,
    force: bool = False,
    cache_dir: Optional[str | Path] = None,
) -> HardwareCalibration:
    """Run (~200 ms) L2 hardware micro-calibration or load cached profile from disk."""
    fp = hardware_fingerprint(device_id)
    cdir = Path(cache_dir) if cache_dir is not None else (Path.home() / ".cache" / "elastic_pin")
    profile_path = cdir / f"hw_profile_{fp}.json"

    if not force and profile_path.exists():
        try:
            data = json.loads(profile_path.read_text(encoding="utf-8"))
            if data.get("schema_version") == CALIB_SCHEMA_VERSION and data.get("fingerprint") == fp:
                calib = HardwareCalibration.from_dict(data)
                if torch.cuda.is_available():
                    if calib.gpu_fp16_tflops > 0.0 or calib.gpu_fp32_tflops > 0.0:
                        set_gemm_compute_dtype(
                            torch.float32 if calib.preferred_gemm_dtype == "float32" else torch.float16,
                            device_id,
                        )
                    else:
                        # Legacy/unprobed profile: self-heal via cached or fresh GEMM probe
                        gemm_dt, fp16_tf, fp32_tf = probe_gemm_compute_dtype(device_id, cache_dir=cdir)
                        gemm_dt_str = "float32" if gemm_dt == torch.float32 else "float16"
                        data["preferred_gemm_dtype"] = gemm_dt_str
                        data["gpu_fp16_tflops"] = fp16_tf
                        data["gpu_fp32_tflops"] = fp32_tf
                        calib = HardwareCalibration.from_dict(data)
                        try:
                            tmp_path = profile_path.with_suffix(".json.tmp")
                            tmp_path.write_text(json.dumps(calib.to_dict(), indent=2), encoding="utf-8")
                            os.replace(tmp_path, profile_path)
                        except OSError:
                            pass
                return calib
        except Exception:
            pass

    cpu_model = _read_cpu_model()
    torch_threads = torch.get_num_threads()
    arch = detect_arch_profile(device_id)

    # Probe CPU FP16 vs FP32 (96 MiB DRAM ring) and NF4 CPU dequant+GEMV
    ref_mb = 12.0
    cpu_nf4_per_mb = _probe_cpu_nf4_swiglu()
    cpu_fp16_ms = _probe_cpu_swiglu(torch.float16, batch=1, iters=6)
    cpu_fp32_ms = _probe_cpu_swiglu(torch.float32, batch=1, iters=4)
    if cpu_fp16_ms <= cpu_fp32_ms:
        best_cpu_dtype = "float16"
        t_cpu_1_ms = cpu_fp16_ms
        t_cpu_4_ms = _probe_cpu_swiglu(torch.float16, batch=4, iters=4)
    else:
        best_cpu_dtype = "float32"
        t_cpu_1_ms = cpu_fp32_ms
        t_cpu_4_ms = _probe_cpu_swiglu(torch.float32, batch=4, iters=4)

    if not torch.cuda.is_available():
        calib = HardwareCalibration(
            schema_version=CALIB_SCHEMA_VERSION,
            fingerprint=fp,
            gpu_name="CPU",
            compute_capability="cpu",
            arch_tier="cpu",
            host_register_readonly_supported=False,
            cpu_model=cpu_model,
            cpu_threads=os.cpu_count() or 1,
            torch_threads=torch_threads,
            shared_host_pool_supported=False,
            pcie_h2d_gbps=0.0,
            t_dma_per_mb_ms=1e6,
            t_pin_per_slab_ms=1e6,
            best_cpu_dtype=best_cpu_dtype,
            t_cpu_fp16_per_mb_ms=cpu_fp16_ms / ref_mb,
            t_cpu_fp32_per_mb_ms=cpu_fp32_ms / ref_mb,
            t_cpu_1tok_per_mb_ms=t_cpu_1_ms / ref_mb,
            t_cpu_4tok_per_mb_ms=t_cpu_4_ms / ref_mb,
            t_gpu_1tok_per_mb_ms=1e6,
            t_cpu_nf4_1tok_per_mb_ms=cpu_nf4_per_mb,
            calibrated_at_unix=time.time(),
        )
    else:
        hw = detect_hardware(device_id)
        dev = torch.device(f"cuda:{device_id}")
        probe_slabs = 6  # 12 MiB
        probe_bytes = probe_slabs * SLAB_SIZE_BYTES
        probe_mb = probe_bytes / (1024.0 * 1024.0)

        with ElasticPinPool.create_anonymous(
            num_slabs=probe_slabs * 2,
            persistent=False,
            device_id=device_id,
            reclaim_wm_mb=0.0,
            safe_wm_mb=0.0,
            min_pinned_slabs=0,
            enable_bg_daemon=False,
            pre_pin_all=False,
            eviction_policy="lfu_decay",
        ) as pool:
            shared_ok = pool.host_base_ptr != 0
            dst = torch.empty(probe_bytes, dtype=torch.uint8, device=dev)

            # Warm & pin slabs 0..5, then measure pure pinned PCIe H2D DMA
            pool.copy_to_device_async(0, probe_bytes, dst.data_ptr(), 0)
            torch.cuda.synchronize(dev)
            pool.poll_events()

            dma_iters = 8
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(dma_iters):
                pool.copy_to_device_async(0, probe_bytes, dst.data_ptr(), 0)
            torch.cuda.synchronize(dev)
            t_dma_ms = (time.perf_counter() - t0) * 1000.0 / dma_iters
            pcie_gbps = (probe_bytes / (t_dma_ms * 1e6)) if t_dma_ms > 0 else 0.0

            # Measure cold demand pin + DMA on slabs 6..11
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            pool.copy_to_device_async(probe_bytes, probe_bytes, dst.data_ptr(), 0)
            torch.cuda.synchronize(dev)
            t_cold_ms = (time.perf_counter() - t0) * 1000.0
            t_pin_per_slab_ms = max(0.05, (t_cold_ms - t_dma_ms) / float(probe_slabs))

            del dst

        # Measure GPU 1-token SwiGLU expert compute
        gpu_dtype = arch.torch_preferred_dtype()
        x_g = torch.randn(1, 2048, dtype=gpu_dtype, device=dev)
        gu_g = torch.randn(2048, 2048, dtype=gpu_dtype, device=dev)
        dn_g = torch.randn(2048, 1024, dtype=gpu_dtype, device=dev)
        for _ in range(5):
            g, u = F.linear(x_g, gu_g).chunk(2, dim=-1)
            _ = F.linear(F.silu(g) * u, dn_g)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        gpu_iters = 30
        for _ in range(gpu_iters):
            g, u = F.linear(x_g, gu_g).chunk(2, dim=-1)
            _ = F.linear(F.silu(g) * u, dn_g)
        torch.cuda.synchronize(dev)
        t_gpu_1_ms = (time.perf_counter() - t0) * 1000.0 / gpu_iters
        del x_g, gu_g, dn_g

        gemm_dt, fp16_tf, fp32_tf = probe_gemm_compute_dtype(device_id, force=force, cache_dir=cdir)
        gemm_dt_str = "float32" if gemm_dt == torch.float32 else "float16"

        calib = HardwareCalibration(
            schema_version=CALIB_SCHEMA_VERSION,
            fingerprint=fp,
            gpu_name=hw.gpu_name,
            compute_capability=f"{hw.compute_major}.{hw.compute_minor}",
            arch_tier=arch.tier,
            host_register_readonly_supported=hw.host_register_readonly_supported,
            cpu_model=cpu_model,
            cpu_threads=hw.cpu_threads,
            torch_threads=torch_threads,
            shared_host_pool_supported=shared_ok,
            pcie_h2d_gbps=pcie_gbps,
            t_dma_per_mb_ms=t_dma_ms / probe_mb,
            t_pin_per_slab_ms=t_pin_per_slab_ms,
            best_cpu_dtype=best_cpu_dtype,
            t_cpu_fp16_per_mb_ms=cpu_fp16_ms / ref_mb,
            t_cpu_fp32_per_mb_ms=cpu_fp32_ms / ref_mb,
            t_cpu_1tok_per_mb_ms=t_cpu_1_ms / ref_mb,
            t_cpu_4tok_per_mb_ms=t_cpu_4_ms / ref_mb,
            t_gpu_1tok_per_mb_ms=t_gpu_1_ms / ref_mb,
            t_cpu_nf4_1tok_per_mb_ms=cpu_nf4_per_mb,
            preferred_gemm_dtype=gemm_dt_str,
            gpu_fp16_tflops=fp16_tf,
            gpu_fp32_tflops=fp32_tf,
            calibrated_at_unix=time.time(),
        )

    cdir.mkdir(parents=True, exist_ok=True)
    tmp_path = profile_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(calib.to_dict(), indent=2), encoding="utf-8")
    os.replace(tmp_path, profile_path)
    return calib
