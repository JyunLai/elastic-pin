import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from elastic_pin.moe import (
    ElasticMoEExperts,
    MoEExpertSlabCache,
    pack_moe_experts_from_tensors,
)


def _reference_moe_forward(
    gate_up_all: torch.Tensor,
    down_all: torch.Tensor,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    act_fn=F.silu,
) -> torch.Tensor:
    out = torch.zeros_like(hidden_states)
    num_experts = gate_up_all.shape[0]
    for tok in range(hidden_states.shape[0]):
        x = hidden_states[tok : tok + 1]
        for k in range(top_k_index.shape[1]):
            eidx = int(top_k_index[tok, k].item())
            if 0 <= eidx < num_experts:
                g, u = F.linear(x, gate_up_all[eidx]).chunk(2, dim=-1)
                h = act_fn(g) * u
                y = F.linear(h, down_all[eidx]) * top_k_weights[tok, k]
                out[tok : tok + 1] += y.to(out.dtype)
    return out


def _build_synthetic_moe(tmp_path: Path, num_layers=2, num_experts=8, hidden=128, inter=64, dtype=torch.float16):
    torch.manual_seed(42)
    gu_layers = []
    dn_layers = []
    entries = []
    for l in range(num_layers):
        gu = torch.randn(num_experts, 2 * inter, hidden, dtype=dtype) * 0.1
        dn = torch.randn(num_experts, hidden, inter, dtype=dtype) * 0.1
        gu_layers.append(gu)
        dn_layers.append(dn)
        for e in range(num_experts):
            entries.append((l, e, gu[e], dn[e]))

    bin_path, manifest = pack_moe_experts_from_tensors(
        entries,
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_dim=hidden,
        intermediate_dim=inter,
        dtype=dtype,
        out_path=tmp_path / "synth.epmoe",
    )
    return bin_path, manifest, gu_layers, dn_layers


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_three_tier_parity_and_nonblocking_progression(tmp_path):
    """Verify cold Tier-3 CPU fallback -> bg prepin -> Tier-2 fast DMA -> Tier-1 VRAM hit, all bit-close."""
    bin_path, manifest, gu_layers, dn_layers = _build_synthetic_moe(
        tmp_path, num_layers=2, num_experts=8, hidden=128, inter=64, dtype=torch.float16
    )

    with MoEExpertSlabCache(
        bin_path,
        manifest,
        device="cuda:0",
        num_vram_slots=6,
        eviction_policy="lfu_decay",
        reclaim_wm_mb=0.0,
        safe_wm_mb=0.0,
        min_pinned_slabs=0,
        enable_bg_daemon=True,
        prepin_pace_delay_us=0,
        prepin_min_freq=1,
        enable_cpu_fallback=True,
        cpu_fallback_max_tokens=4,
    ) as cache:
        layer0 = ElasticMoEExperts(0, cache, F.silu)
        x = torch.randn(1, 128, dtype=torch.float16, device="cuda:0")
        idx = torch.tensor([[0, 2, 5, 7]], dtype=torch.long, device="cuda:0")
        wts = torch.tensor([[0.4, 0.3, 0.2, 0.1]], dtype=torch.float16, device="cuda:0")

        ref = _reference_moe_forward(
            gu_layers[0].cuda(), dn_layers[0].cuda(), x, idx, wts, F.silu
        )

        # Call 1 (completely cold): all 4 experts must take Tier-3 CPU fallback with ZERO demand_pins!
        out1 = layer0(x, idx, wts)
        torch.cuda.synchronize()
        err1 = (out1 - ref).abs().max().item()
        st1 = cache.stats()
        assert err1 < 5e-3, f"Tier-3 CPU fallback parity error too high: {err1}"
        assert st1.tier3_cpu_fallbacks == 4
        assert st1.tier1_vram_hits == 0
        assert st1.pool_stats.demand_pins == 0

        # Wait for background prepin triggered by prepin_on_miss=True to pin those 4 experts
        for _ in range(300):
            if cache.pool.stats().pinned_slabs >= 4:
                break
            time.sleep(0.005)
        assert cache.pool.stats().pinned_slabs >= 4

        # Call 2 (RAM pinned, VRAM cold): all 4 experts must hit Tier-2 non-blocking Pinned DMA & promote to VRAM!
        out2 = layer0(x, idx, wts)
        torch.cuda.synchronize()
        err2 = (out2 - ref).abs().max().item()
        st2 = cache.stats()
        assert err2 < 5e-3, f"Tier-2 DMA parity error too high: {err2}"
        assert st2.tier2_pinned_dma_hits == 4
        assert st2.pool_stats.demand_pins == 0

        # Call 3 (VRAM hot): all 4 experts must hit Tier-1 VRAM directly!
        out3 = layer0(x, idx, wts)
        torch.cuda.synchronize()
        err3 = (out3 - ref).abs().max().item()
        st3 = cache.stats()
        assert err3 < 5e-3, f"Tier-1 VRAM parity error too high: {err3}"
        assert st3.tier1_vram_hits == 4
        assert st3.nonblocking_rate == 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_mixed_tier_execution_and_prefill_oversubscription(tmp_path):
    """Verify simultaneous Tier-1 + Tier-2 + Tier-3 in one forward AND prefill with num_vram_slots < active_experts."""
    bin_path, manifest, gu_layers, dn_layers = _build_synthetic_moe(
        tmp_path, num_layers=1, num_experts=8, hidden=128, inter=64, dtype=torch.float16
    )

    # Tiny VRAM slot pool (only 3 slots for 8 experts!)
    with MoEExpertSlabCache(
        bin_path,
        manifest,
        device="cuda:0",
        num_vram_slots=3,
        eviction_policy="lfu_decay",
        reclaim_wm_mb=0.0,
        safe_wm_mb=0.0,
        min_pinned_slabs=0,
        enable_bg_daemon=True,
        prepin_pace_delay_us=0,
        prepin_min_freq=1,
        enable_cpu_fallback=True,
        cpu_fallback_max_tokens=4,
    ) as cache:
        layer0 = ElasticMoEExperts(0, cache, F.silu)

        # Pre-pin expert 1 (Tier-2 ready), promote expert 0 to VRAM (Tier-1 ready), leave expert 2 cold (Tier-3)
        cache.prepin_experts_async(0, [0, 1])
        for _ in range(300):
            if cache.pool.stats().pinned_slabs >= 2:
                break
            time.sleep(0.005)

        x1 = torch.randn(1, 128, dtype=torch.float16, device="cuda:0")
        _ = layer0(
            x1,
            torch.tensor([[0]], dtype=torch.long, device="cuda:0"),
            torch.tensor([[1.0]], dtype=torch.float16, device="cuda:0"),
        )
        torch.cuda.synchronize()
        cache.reset_stats()

        # Single forward touching: expert 0 (Tier-1), expert 1 (Tier-2), expert 2 (Tier-3)
        idx_mix = torch.tensor([[0, 1, 2]], dtype=torch.long, device="cuda:0")
        wts_mix = torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float16, device="cuda:0")
        ref_mix = _reference_moe_forward(gu_layers[0].cuda(), dn_layers[0].cuda(), x1, idx_mix, wts_mix)
        out_mix = layer0(x1, idx_mix, wts_mix)
        torch.cuda.synchronize()
        assert (out_mix - ref_mix).abs().max().item() < 5e-3
        st_mix = cache.stats()
        assert st_mix.tier1_vram_hits == 1
        assert st_mix.tier2_pinned_dma_hits == 1
        assert st_mix.tier3_cpu_fallbacks == 1

        # Prefill (16 tokens > cpu_fallback_max_tokens=4) touching ALL 8 experts with only 3 VRAM slots!
        x_pre = torch.randn(16, 128, dtype=torch.float16, device="cuda:0")
        idx_pre = torch.arange(16 * 2, device="cuda:0").view(16, 2) % 8
        wts_pre = torch.full((16, 2), 0.5, dtype=torch.float16, device="cuda:0")
        ref_pre = _reference_moe_forward(gu_layers[0].cuda(), dn_layers[0].cuda(), x_pre, idx_pre, wts_pre)
        out_pre = layer0(x_pre, idx_pre, wts_pre)
        torch.cuda.synchronize()
        assert (out_pre - ref_pre).abs().max().item() < 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_vram_lfu_decay_protects_hot_experts(tmp_path):
    """Verify Tier-1 VRAM LFU-Decay keeps hot experts resident despite cold scan pollution."""
    bin_path, manifest, _, _ = _build_synthetic_moe(
        tmp_path, num_layers=1, num_experts=10, hidden=64, inter=32, dtype=torch.float16
    )

    with MoEExpertSlabCache(
        bin_path,
        manifest,
        device="cuda:0",
        num_vram_slots=4,
        eviction_policy="lfu_decay",
        reclaim_wm_mb=0.0,
        safe_wm_mb=0.0,
        enable_bg_daemon=False,
        enable_cpu_fallback=False,
        lfu_decay_interval=128,
    ) as cache:
        layer0 = ElasticMoEExperts(0, cache, F.silu)
        x = torch.randn(1, 64, dtype=torch.float16, device="cuda:0")
        w = torch.tensor([[1.0, 1.0]], dtype=torch.float16, device="cuda:0")

        # Build high frequency for hot pair {0, 1}
        hot_idx = torch.tensor([[0, 1]], dtype=torch.long, device="cuda:0")
        for _ in range(8):
            _ = layer0(x, hot_idx, w)

        cache.reset_stats()
        # Pollute with cold experts {2..9}, interleaved with hot {0, 1}
        for c in range(2, 10):
            _ = layer0(x, torch.tensor([[c, (c + 1) % 8 + 2]], dtype=torch.long, device="cuda:0"), w)
            _ = layer0(x, hot_idx, w)
        torch.cuda.synchronize()

        st = cache.stats()
        # Hot pair {0, 1} should stay resident in Tier-1 VRAM across all 8 rounds (>= 16 hits)
        assert st.tier1_vram_hits >= 16, f"Expected hot pair to stay resident, got {st.tier1_vram_hits} hits"
        assert (0, 0) in cache._key_to_slot and (0, 1) in cache._key_to_slot


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_nf4_three_tier_and_full_preload(tmp_path):
    """Verify NF4 4-bit packing, Triton GEMV decode, prefill dequant, CPU fallback, and full-VRAM preload."""
    torch.manual_seed(123)
    num_layers, num_experts, hidden, inter = 2, 6, 128, 128
    gu_layers, dn_layers, entries = [], [], []
    for l in range(num_layers):
        gu = torch.randn(num_experts, 2 * inter, hidden, dtype=torch.float16) * 0.08
        dn = torch.randn(num_experts, hidden, inter, dtype=torch.float16) * 0.08
        gu_layers.append(gu)
        dn_layers.append(dn)
        for e in range(num_experts):
            entries.append((l, e, gu[e], dn[e]))

    bin_path, manifest = pack_moe_experts_from_tensors(
        entries,
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_dim=hidden,
        intermediate_dim=inter,
        dtype=torch.float16,
        quant="nf4",
        group_size=64,
        out_path=tmp_path / "synth_nf4.epmoe",
    )
    assert manifest.quant == "nf4"
    assert manifest.raw_expert_bytes < (2 * inter * hidden + hidden * inter) * 2 // 3

    # Case A: Constrained VRAM (4 slots for 12 experts) testing Tier-3 CPU NF4 -> Tier-2 DMA -> Tier-1 Triton GEMV
    with MoEExpertSlabCache(
        bin_path,
        manifest,
        device="cuda:0",
        num_vram_slots=4,
        eviction_policy="lfu_decay",
        reclaim_wm_mb=0.0,
        safe_wm_mb=0.0,
        min_pinned_slabs=0,
        enable_bg_daemon=True,
        prepin_pace_delay_us=0,
        prepin_min_freq=1,
        enable_cpu_fallback=True,
        cpu_fallback_max_tokens=2,
    ) as cache:
        layer0 = ElasticMoEExperts(0, cache, F.silu)
        x1 = torch.randn(1, hidden, dtype=torch.float16, device="cuda:0")
        idx = torch.tensor([[0, 3]], dtype=torch.long, device="cuda:0")
        wts = torch.tensor([[0.6, 0.4]], dtype=torch.float16, device="cuda:0")
        ref1 = _reference_moe_forward(gu_layers[0].cuda(), dn_layers[0].cuda(), x1, idx, wts, F.silu)

        out_cpu = layer0(x1, idx, wts)
        torch.cuda.synchronize()
        cos_cpu = F.cosine_similarity(out_cpu.float().flatten(), ref1.float().flatten(), dim=0).item()
        assert cos_cpu > 0.96, f"NF4 Tier-3 CPU cosine too low: {cos_cpu}"
        assert cache.stats().tier3_cpu_fallbacks == 2

        for _ in range(300):
            if cache.pool.stats().pinned_slabs >= 2:
                break
            time.sleep(0.005)

        out_t2 = layer0(x1, idx, wts)
        out_t1 = layer0(x1, idx, wts)
        torch.cuda.synchronize()
        cos_gpu = F.cosine_similarity(out_t1.float().flatten(), ref1.float().flatten(), dim=0).item()
        assert cos_gpu > 0.96, f"NF4 Tier-1 GPU Triton cosine too low: {cos_gpu}"
        assert (out_t1 - out_t2).abs().max().item() < 1e-3
        assert (out_t1 - out_cpu).abs().max().item() < 2e-2

        # Prefill (M=8 > cpu_fallback_max_tokens=2) exercises nf4_linear_dequant + cuBLAS
        x8 = torch.randn(8, hidden, dtype=torch.float16, device="cuda:0")
        idx8 = torch.arange(16, device="cuda:0").view(8, 2) % num_experts
        wts8 = torch.full((8, 2), 0.5, dtype=torch.float16, device="cuda:0")
        ref8 = _reference_moe_forward(gu_layers[0].cuda(), dn_layers[0].cuda(), x8, idx8, wts8, F.silu)
        out8 = layer0(x8, idx8, wts8)
        torch.cuda.synchronize()
        cos_pre = F.cosine_similarity(out8.float().flatten(), ref8.float().flatten(), dim=0).item()
        assert cos_pre > 0.96, f"NF4 Prefill cosine too low: {cos_pre}"

    # Case B: Full-VRAM preload (12 slots for 12 experts -> zero scratch, 100% T1 hits on first call)
    with MoEExpertSlabCache(
        bin_path,
        manifest,
        device="cuda:0",
        num_vram_slots=12,
        reclaim_wm_mb=0.0,
        safe_wm_mb=0.0,
        enable_bg_daemon=False,
        enable_cpu_fallback=False,
    ) as cache:
        assert cache.num_scratch_slots == 0
        loaded = cache.preload_all_vram()
        assert loaded == 12
        layer1 = ElasticMoEExperts(1, cache, F.silu)
        x1 = torch.randn(1, hidden, dtype=torch.float16, device="cuda:0")
        idx = torch.tensor([[1, 4, 5]], dtype=torch.long, device="cuda:0")
        wts = torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float16, device="cuda:0")
        ref = _reference_moe_forward(gu_layers[1].cuda(), dn_layers[1].cuda(), x1, idx, wts, F.silu)
        out = layer1(x1, idx, wts)
        torch.cuda.synchronize()
        st = cache.stats()
        assert st.tier1_vram_hits == 3 and st.tier2_blocking_dma_fallbacks == 0
        assert F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item() > 0.96


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_dynamic_makespan_and_gpu_only_t2_fast(tmp_path):
    """Verify per-layer dynamic makespan solver adapts to miss count & live CPU EMA, and GPU-only uses T2f."""
    torch.manual_seed(77)
    num_layers, num_experts, hidden, inter = 1, 8, 128, 128
    gu = torch.randn(num_experts, 2 * inter, hidden, dtype=torch.float16) * 0.08
    dn = torch.randn(num_experts, hidden, inter, dtype=torch.float16) * 0.08
    entries = [(0, e, gu[e], dn[e]) for e in range(num_experts)]
    bin_path, manifest = pack_moe_experts_from_tensors(
        entries,
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_dim=hidden,
        intermediate_dim=inter,
        dtype=torch.float16,
        quant="nf4",
        group_size=64,
        out_path=tmp_path / "dyn_test.epmoe",
    )

    # 1. Analytical check on per-layer makespan solver (varying eligible misses & live CPU slowdown)
    with MoEExpertSlabCache(
        bin_path,
        manifest,
        device="cuda:0",
        num_vram_slots=4,
        enable_bg_daemon=False,
        enable_cpu_fallback=True,
        dynamic_coexec=True,
        dma_ref_ms=1.0,
        gpu_ref_ms=0.07,
        cpu_ref_ms=0.50,
    ) as cache:
        c_small = cache._solve_layer_coexec_count(n_t1=6, n_gpu_dma=1, n_cpu_forced=0, n_eligible=1)
        c_large = cache._solve_layer_coexec_count(n_t1=2, n_gpu_dma=1, n_cpu_forced=0, n_eligible=5)
        assert c_large > c_small >= 1, f"Expected dynamic scaling with miss count: small={c_small}, large={c_large}"

        # Moderate CPU slowdown (3.0 ms): still hides 1 expert inside 5.64 ms GPU queue (scales down from c_large -> 1)
        cache._ema_cpu_exp_ms = 3.0
        c_moderate = cache._solve_layer_coexec_count(n_t1=2, n_gpu_dma=1, n_cpu_forced=0, n_eligible=5)
        assert 0 < c_moderate < c_large, f"Expected moderate throttle: c_moderate={c_moderate}, c_large={c_large}"

        # Severe CPU overload (8.0 ms > entire 6.71 ms GPU DMA queue) -> drops completely to 0
        cache._ema_cpu_exp_ms = 8.0
        c_overloaded = cache._solve_layer_coexec_count(n_t1=2, n_gpu_dma=1, n_cpu_forced=0, n_eligible=5)
        assert c_overloaded == 0, f"Expected severe CPU overload to drop coexec to 0, got {c_overloaded}"

    # 2. GPU-only mode must count already-pinned Tier-2 experts as fast hits (T2f), not blocking (T2b)
    with MoEExpertSlabCache(
        bin_path,
        manifest,
        device="cuda:0",
        num_vram_slots=2,
        enable_bg_daemon=True,
        prepin_pace_delay_us=0,
        enable_cpu_fallback=False,
    ) as cache:
        queued = cache.warm_tier2_async(max_ram_fraction=0.90)
        assert queued == num_experts
        for _ in range(300):
            if cache.pool.stats().pinned_slabs >= num_experts:
                break
            time.sleep(0.005)
        layer0 = ElasticMoEExperts(0, cache, F.silu)
        x1 = torch.randn(1, hidden, dtype=torch.float16, device="cuda:0")
        idx = torch.tensor([[0, 1, 2, 3]], dtype=torch.long, device="cuda:0")
        wts = torch.full((1, 4), 0.25, dtype=torch.float16, device="cuda:0")
        _ = layer0(x1, idx, wts)
        torch.cuda.synchronize()
        st = cache.stats()
        assert st.tier2_pinned_dma_hits == 4 and st.tier2_blocking_dma_fallbacks == 0, (
            f"Expected all 4 pre-warmed GPU-only misses to hit T2f, got {st}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_nf4_fused_topk_parity_and_duplicates(tmp_path):
    """Verify zero-D2H-sync fused 2-kernel Top-K NF4 matches per-expert nf4_gemv (incl. duplicate indices)."""
    torch.manual_seed(2026)
    num_layers, num_experts, hidden, inter = 2, 16, 256, 256
    gu_all, dn_all, entries = [], [], []
    for l in range(num_layers):
        gu = torch.randn(num_experts, 2 * inter, hidden, dtype=torch.float16) * 0.06
        dn = torch.randn(num_experts, hidden, inter, dtype=torch.float16) * 0.06
        gu_all.append(gu)
        dn_all.append(dn)
        for e in range(num_experts):
            entries.append((l, e, gu[e], dn[e]))

    bin_path, manifest = pack_moe_experts_from_tensors(
        entries,
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_dim=hidden,
        intermediate_dim=inter,
        dtype=torch.float16,
        quant="nf4",
        group_size=64,
        out_path=tmp_path / "fused_nf4.epmoe",
    )

    with MoEExpertSlabCache(
        bin_path,
        manifest,
        device="cuda:0",
        num_vram_slots=num_layers * num_experts,
        enable_bg_daemon=False,
        enable_cpu_fallback=False,
    ) as cache:
        loaded = cache.preload_all_vram()
        assert loaded == num_layers * num_experts
        assert cache._is_contiguous_vram

        layer0 = ElasticMoEExperts(0, cache, F.silu)
        x1 = torch.randn(1, hidden, dtype=torch.float16, device="cuda:0")
        idx_dup = torch.tensor([[0, 3, 7, 3, 12, 15, 1, 7]], dtype=torch.long, device="cuda:0")
        wts = torch.tensor([[0.15, 0.12, 0.10, 0.08, 0.20, 0.15, 0.10, 0.10]], dtype=torch.float16, device="cuda:0")

        out_fused = layer0(x1, idx_dup, wts)
        torch.cuda.synchronize()
        st = cache.stats()
        assert st.tier1_vram_hits == 8 and st.tier2_blocking_dma_fallbacks == 0

        # Compare against non-fused per-expert nf4_gemv path
        cache._is_contiguous_vram = False
        out_unfused = layer0(x1, idx_dup, wts)
        torch.cuda.synchronize()
        max_diff = (out_fused - out_unfused).abs().max().item()
        cos = F.cosine_similarity(out_fused.float().flatten(), out_unfused.float().flatten(), dim=0).item()
        assert cos > 0.9999 and max_diff < 5e-3, f"Fused vs unfused mismatch: cos={cos}, max_diff={max_diff}"

        # Also check against FP16 reference
        ref = _reference_moe_forward(gu_all[0].cuda(), dn_all[0].cuda(), x1, idx_dup, wts, F.silu)
        cos_ref = F.cosine_similarity(out_fused.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos_ref > 0.97, f"Fused NF4 vs FP16 ref cosine too low: {cos_ref}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_nf4_slot_indirection_split_phase_accum(tmp_path):
    """Verify split-phase slot-indirection + in-place accum matches full fused execution across arbitrary slot IDs."""
    from elastic_pin.quant4 import nf4_moe_fused_swiglu

    torch.manual_seed(303)
    num_layers, num_experts, hidden, inter = 2, 8, 256, 256
    entries = []
    for l in range(num_layers):
        for e in range(num_experts):
            gu = torch.randn(2 * inter, hidden, dtype=torch.float16) * 0.06
            dn = torch.randn(hidden, inter, dtype=torch.float16) * 0.06
            entries.append((l, e, gu, dn))

    bin_path, manifest = pack_moe_experts_from_tensors(
        entries,
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_dim=hidden,
        intermediate_dim=inter,
        dtype=torch.float16,
        quant="nf4",
        group_size=64,
        out_path=tmp_path / "split_nf4.epmoe",
    )

    with MoEExpertSlabCache(
        bin_path,
        manifest,
        device="cuda:0",
        num_vram_slots=num_layers * num_experts,
        enable_bg_daemon=False,
        enable_cpu_fallback=False,
    ) as cache:
        cache.preload_all_vram()
        buf_u8 = cache._vram_buffer
        buf_f16 = buf_u8.view(torch.float16)
        gu_nb = manifest.gate_up_bytes
        gu_s_nb = manifest.gate_up_scales_bytes
        dn_nb = manifest.down_bytes
        kwargs = dict(
            num_experts=num_experts,
            num_slots=cache.num_cache_slots,
            hidden_dim=hidden,
            inter_dim=inter,
            group_size=64,
            gu_sc_off_f16=gu_nb // 2,
            dn_qw_off_b=gu_nb + gu_s_nb,
            dn_sc_off_f16=(gu_nb + gu_s_nb + dn_nb) // 2,
        )

        x = torch.randn(1, hidden, dtype=torch.float16, device="cuda:0")
        # Mix experts from both layers to verify global slot_id indexing + -1 skip sentinel
        slots_all = torch.tensor([13, 2, 10, 5, 15, 0], dtype=torch.long, device="cuda:0")
        wts_all = torch.tensor([0.2, 0.15, 0.18, 0.12, 0.25, 0.10], dtype=torch.float16, device="cuda:0")
        mid_h = [None]

        ref = nf4_moe_fused_swiglu(x, slots_all, wts_all, buf_u8, buf_f16, mid_holder=mid_h, **kwargs)

        # Phase 1: T1 subset (with a -1 skipped slot) writes into pre-allocated out
        out = torch.empty((1, hidden), dtype=torch.float16, device="cuda:0")
        s1 = torch.tensor([13, -1, 10, 5], dtype=torch.long, device="cuda:0")
        w1 = torch.tensor([0.2, 0.99, 0.18, 0.12], dtype=torch.float16, device="cuda:0")
        nf4_moe_fused_swiglu(x, s1, w1, buf_u8, buf_f16, mid_holder=mid_h, out=out, accum=False, **kwargs)

        # Phase 2: T2 subset accumulates directly in-place
        s2 = torch.tensor([2, 15, 0], dtype=torch.long, device="cuda:0")
        w2 = torch.tensor([0.15, 0.25, 0.10], dtype=torch.float16, device="cuda:0")
        nf4_moe_fused_swiglu(x, s2, w2, buf_u8, buf_f16, mid_holder=mid_h, out=out, accum=True, **kwargs)

        torch.cuda.synchronize()
        max_diff = (out - ref).abs().max().item()
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9999 and max_diff < 5e-3, f"Split-phase mismatch: cos={cos}, max_diff={max_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_nf4_three_tier_fused_matches_unfused(tmp_path):
    """Verify 3-tier split-phase fused slot-indirection matches unfused per-expert NF4 across mixed T1/T2 hits."""
    torch.manual_seed(404)
    num_layers, num_experts, hidden, inter = 2, 8, 256, 256
    entries = []
    for l in range(num_layers):
        for e in range(num_experts):
            gu = torch.randn(2 * inter, hidden, dtype=torch.float16) * 0.06
            dn = torch.randn(hidden, inter, dtype=torch.float16) * 0.06
            entries.append((l, e, gu, dn))

    bin_path, manifest = pack_moe_experts_from_tensors(
        entries,
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_dim=hidden,
        intermediate_dim=inter,
        dtype=torch.float16,
        quant="nf4",
        group_size=64,
        out_path=tmp_path / "three_tier_fused.epmoe",
    )

    x1 = torch.randn(1, hidden, dtype=torch.float16, device="cuda:0")
    idx_seed = torch.tensor([[0, 1]], dtype=torch.long, device="cuda:0")
    wts_seed = torch.tensor([[0.6, 0.4]], dtype=torch.float16, device="cuda:0")
    idx_mix = torch.tensor([[0, 3, 1, 5, 6]], dtype=torch.long, device="cuda:0")
    wts_mix = torch.tensor([[0.20, 0.25, 0.15, 0.18, 0.22]], dtype=torch.float16, device="cuda:0")

    def _run(use_fused: bool):
        with MoEExpertSlabCache(
            bin_path,
            manifest,
            device="cuda:0",
            num_vram_slots=6,
            enable_bg_daemon=True,
            prepin_pace_delay_us=0,
            enable_cpu_fallback=False,
        ) as cache:
            cache._enable_fused_3tier = use_fused
            cache.warm_tier2_async(max_ram_fraction=0.90)
            assert cache.wait_tier2_warm(timeout_s=5.0)
            layer0 = ElasticMoEExperts(0, cache, F.silu)
            _ = layer0(x1, idx_seed, wts_seed)
            torch.cuda.synchronize()
            cache.reset_stats()
            out = layer0(x1, idx_mix, wts_mix)
            torch.cuda.synchronize()
            return out, cache.stats()

    out_fused, st_fused = _run(True)
    out_unfused, st_unfused = _run(False)

    assert st_fused.tier1_vram_hits == 2 and st_fused.tier2_pinned_dma_hits == 3
    assert st_fused.tier2_blocking_dma_fallbacks == 0
    assert st_unfused.tier1_vram_hits == 2 and st_unfused.tier2_pinned_dma_hits == 3

    max_diff = (out_fused - out_unfused).abs().max().item()
    cos = F.cosine_similarity(out_fused.float().flatten(), out_unfused.float().flatten(), dim=0).item()
    assert cos > 0.9999 and max_diff < 5e-3, f"3-tier fused mismatch: cos={cos}, max_diff={max_diff}"
