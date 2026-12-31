"""End-to-end tests for generic MoE architectures:
- Qwen2Moe (Shared Experts + shared_expert_gate + hybrid dense/sparse layers)
- Mixtral (legacy block_sparse_moe.experts.{e}.w{1,2,3} safetensors layout)
- Qwen3Moe AutoAWQ GEMM (zero-repack 3-tier VRAM/Pinned/CPU + AWQ self_attn)
- Tight 4 KiB expert packing (no 2 MiB padding bloat)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
transformers = pytest.importorskip("transformers")

from elastic_pin.codecs.awq import dequantize_awq_ref, pack_awq_gemm_ref
from elastic_pin.moe import load_elastic_moe
from elastic_pin.moe_arch import detect_moe_arch


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")


def _init_model_weights(model: torch.nn.Module, seed: int = 1234) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.fill_(1.0)
            elif "bias" in name:
                p.zero_()
            else:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.04)


def _pack_linear_awq(weight_out_in: torch.Tensor, group_size: int = 128):
    """Pack an [out_features, in_features] weight into AutoAWQ GEMM (qweight, qzeros, scales) + exact dequant."""
    # Check pack_awq_gemm_ref orientation against dequantize_awq_ref
    out_f, in_f = weight_out_in.shape
    w_f16 = weight_out_in.to(torch.float16).contiguous()
    try:
        qw, qz, sc = pack_awq_gemm_ref(w_f16.T.contiguous(), group_size=group_size)
        if qw.shape != (in_f, out_f // 8):
            qw, qz, sc = pack_awq_gemm_ref(w_f16, group_size=group_size)
    except Exception:
        qw, qz, sc = pack_awq_gemm_ref(w_f16, group_size=group_size)
    assert qw.shape == (in_f, out_f // 8), f"Unexpected AWQ qweight shape {qw.shape} vs {(in_f, out_f // 8)}"
    w_deq_kn = dequantize_awq_ref(qw, qz, sc, group_size=group_size, out_dtype=torch.float16)
    return qw.contiguous(), qz.contiguous(), sc.contiguous(), w_deq_kn.T.contiguous()


def test_detect_moe_arch_all_families():
    spec_olmoe = detect_moe_arch({
        "model_type": "olmoe",
        "num_hidden_layers": 16,
        "hidden_size": 2048,
        "intermediate_size": 1024,
        "num_experts": 64,
        "num_experts_per_tok": 8,
    })
    assert spec_olmoe.num_moe_layers == 16
    assert not spec_olmoe.has_shared_expert
    assert spec_olmoe.moe_intermediate_size == 1024

    spec_q2 = detect_moe_arch({
        "model_type": "qwen2_moe",
        "num_hidden_layers": 4,
        "hidden_size": 2048,
        "intermediate_size": 5632,
        "moe_intermediate_size": 1408,
        "shared_expert_intermediate_size": 5632,
        "num_experts": 60,
        "num_experts_per_tok": 4,
        "decoder_sparse_step": 2,
        "mlp_only_layers": [1],
    })
    # Layers 0..3 with step=2 -> {1, 3}, minus mlp_only_layers {1} -> (3,)
    assert spec_q2.moe_layer_indices == (3,)
    assert spec_q2.has_shared_expert is True
    assert spec_q2.shared_expert_intermediate_size == 5632

    spec_q3 = detect_moe_arch({
        "model_type": "qwen3_moe",
        "num_hidden_layers": 48,
        "hidden_size": 2048,
        "moe_intermediate_size": 768,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "version": "gemm"},
    })
    assert spec_q3.is_awq_checkpoint is True
    assert spec_q3.awq_group_size == 128
    assert spec_q3.num_moe_layers == 48

    spec_mix = detect_moe_arch(
        {
            "model_type": "mixtral",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
        },
        weight_keys=["model.layers.0.block_sparse_moe.experts.0.w1.weight"],
    )
    assert spec_mix.num_experts == 8
    assert spec_mix.mlp_attr == "block_sparse_moe"


def test_qwen2_moe_shared_experts_hybrid_layers_and_tight_pack(tmp_path: Path):
    """Verify Qwen2Moe with Shared Experts + shared_expert_gate + hybrid dense/sparse layers (FP16 & NF4)."""
    _require_cuda()
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    cfg = Qwen2MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=6,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[0],  # Layer 0 = dense MLP, Layers 1 & 2 = Sparse MoE + Shared Expert
        tie_word_embeddings=False,
    )
    ref_model = Qwen2MoeForCausalLM(cfg).eval()
    _init_model_weights(ref_model, seed=101)
    ref_model = ref_model.to(device="cuda:0", dtype=torch.float16)

    # Save checkpoint in realistic per-expert HF safetensors layout
    snap_dir = tmp_path / "qwen2_moe_ckpt"
    snap_dir.mkdir()
    cfg.save_pretrained(snap_dir)
    sd_out = {}
    for k, v in ref_model.state_dict().items():
        t_cpu = v.detach().to(device="cpu", dtype=torch.float16).contiguous()
        if k.endswith(".mlp.experts.gate_up_proj"):
            pref = k[: -len(".gate_up_proj")]
            for e in range(cfg.num_experts):
                g, u = t_cpu[e].chunk(2, dim=0)
                sd_out[f"{pref}.{e}.gate_proj.weight"] = g.contiguous()
                sd_out[f"{pref}.{e}.up_proj.weight"] = u.contiguous()
        elif k.endswith(".mlp.experts.down_proj"):
            pref = k[: -len(".down_proj")]
            for e in range(cfg.num_experts):
                sd_out[f"{pref}.{e}.down_proj.weight"] = t_cpu[e].contiguous()
        else:
            sd_out[k] = t_cpu
    safetensors_torch.save_file(sd_out, str(snap_dir / "model.safetensors"))

    inp = torch.tensor([[1, 7, 19, 42, 5]], device="cuda:0", dtype=torch.long)
    with torch.no_grad():
        ref_prefill = ref_model(input_ids=inp).logits
        ref_decode = ref_model(input_ids=inp[:, -1:]).logits

    # 1. FP16 tight-packed (4 KiB alignment) + partial 3-tier cache (4 slots < 12 total experts)
    em, cache = load_elastic_moe(
        snap_dir,
        quant="none",
        dtype=torch.float16,
        slab_align_bytes=4096,
        num_vram_slots=4,
        preload_if_fits=False,
        warm_tier2_if_fits=False,
        auto_calibrate=False,
        enable_cpu_fallback=True,
        cache_dir=tmp_path / "cache",
    )
    try:
        assert cache.manifest.num_layers == 2  # Only layers 1 & 2 are MoE
        assert cache.manifest.moe_layer_indices == (1, 2)
        assert cache.manifest.slab_align_bytes == 4096
        assert cache.manifest.total_file_bytes < 2 * 1024 * 1024  # Tight packing (no 2 MiB bloat!)
        with torch.no_grad():
            got_prefill = em(input_ids=inp).logits
            got_decode = em(input_ids=inp[:, -1:]).logits
        assert (got_prefill - ref_prefill).abs().max().item() < 5e-3
        assert (got_decode - ref_decode).abs().max().item() < 5e-3
    finally:
        cache.close()

    # 2. NF4 full-resident (with fused Top-K SwiGLU + Shared Experts)
    em_nf4, cache_nf4 = load_elastic_moe(
        snap_dir,
        quant="nf4",
        group_size=64,
        dtype=torch.float16,
        slab_align_bytes=4096,
        num_vram_slots=12,
        preload_if_fits=True,
        auto_calibrate=False,
        cache_dir=tmp_path / "cache",
    )
    try:
        with torch.no_grad():
            got_nf4_dec = em_nf4(input_ids=inp[:, -1:]).logits
        # Quantization error bounded tightly
        cos = torch.nn.functional.cosine_similarity(
            got_nf4_dec.flatten().float(), ref_decode.flatten().float(), dim=0
        ).item()
        assert cos > 0.99, f"NF4 Qwen2Moe cosine similarity too low: {cos}"
    finally:
        cache_nf4.close()


def test_mixtral_legacy_w123_checkpoint_parity(tmp_path: Path):
    """Verify Mixtral loading from legacy block_sparse_moe.experts.{e}.{w1,w2,w3}.weight layout."""
    _require_cuda()
    from transformers import MixtralConfig, MixtralForCausalLM

    cfg = MixtralConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        tie_word_embeddings=False,
    )
    ref_model = MixtralForCausalLM(cfg).eval()
    _init_model_weights(ref_model, seed=202)
    ref_model = ref_model.to(device="cuda:0", dtype=torch.float16)

    snap_dir = tmp_path / "mixtral_legacy_ckpt"
    snap_dir.mkdir()
    cfg.save_pretrained(snap_dir)
    sd_out = {}
    for k, v in ref_model.state_dict().items():
        t_cpu = v.detach().to(device="cpu", dtype=torch.float16).contiguous()
        if k.endswith(".mlp.experts.gate_up_proj"):
            layer_prefix = k.split(".mlp.experts.")[0]
            for e in range(cfg.num_local_experts):
                w1, w3 = t_cpu[e].chunk(2, dim=0)
                sd_out[f"{layer_prefix}.block_sparse_moe.experts.{e}.w1.weight"] = w1.contiguous()
                sd_out[f"{layer_prefix}.block_sparse_moe.experts.{e}.w3.weight"] = w3.contiguous()
        elif k.endswith(".mlp.experts.down_proj"):
            layer_prefix = k.split(".mlp.experts.")[0]
            for e in range(cfg.num_local_experts):
                sd_out[f"{layer_prefix}.block_sparse_moe.experts.{e}.w2.weight"] = t_cpu[e].contiguous()
        elif ".mlp.gate." in k:
            sd_out[k.replace(".mlp.gate.", ".block_sparse_moe.gate.")] = t_cpu
        else:
            sd_out[k] = t_cpu
    safetensors_torch.save_file(sd_out, str(snap_dir / "model.safetensors"))

    inp = torch.tensor([[3, 11, 29, 64]], device="cuda:0", dtype=torch.long)
    with torch.no_grad():
        ref_logits = ref_model(input_ids=inp).logits

    em, cache = load_elastic_moe(
        snap_dir,
        quant="none",
        dtype=torch.float16,
        slab_align_bytes=4096,
        num_vram_slots=8,
        preload_if_fits=True,
        auto_calibrate=False,
        cache_dir=tmp_path / "cache",
    )
    try:
        with torch.no_grad():
            got_logits = em(input_ids=inp).logits
        assert (got_logits - ref_logits).abs().max().item() < 5e-3
    finally:
        cache.close()


def test_qwen3_moe_awq_zero_repack_full_and_three_tier_parity(tmp_path: Path):
    """Verify Qwen3Moe AutoAWQ GEMM (AWQ self_attn + AWQ routed experts) in Full VRAM & 3-Tier CPU/DMA modes."""
    _require_cuda()
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    gs = 128
    cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=6,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        norm_topk_prob=True,
        tie_word_embeddings=False,
    )
    ref_model = Qwen3MoeForCausalLM(cfg).eval()
    _init_model_weights(ref_model, seed=303)

    # Quantize self_attn.{q,k,v,o}_proj and all routed experts into AutoAWQ GEMM,
    # and assign their exact dequantized FP16 weights back onto ref_model for tight parity testing.
    snap_dir = tmp_path / "qwen3_moe_awq_ckpt"
    snap_dir.mkdir()
    cfg_dict = cfg.to_dict()
    cfg_dict["quantization_config"] = {
        "bits": 4,
        "group_size": gs,
        "modules_to_not_convert": ["mlp.gate", "lm_head"],
        "quant_method": "awq",
        "version": "gemm",
        "zero_point": True,
    }
    (snap_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    sd_out = {}
    with torch.no_grad():
        for k, v in list(ref_model.state_dict().items()):
            if k.endswith(".mlp.experts.gate_up_proj"):
                pref = k[: -len(".gate_up_proj")]
                deq_list = []
                for e in range(cfg.num_experts):
                    g, u = v[e].chunk(2, dim=0)
                    g_qw, g_qz, g_sc, g_deq = _pack_linear_awq(g, group_size=gs)
                    u_qw, u_qz, u_sc, u_deq = _pack_linear_awq(u, group_size=gs)
                    sd_out[f"{pref}.{e}.gate_proj.qweight"] = g_qw
                    sd_out[f"{pref}.{e}.gate_proj.qzeros"] = g_qz
                    sd_out[f"{pref}.{e}.gate_proj.scales"] = g_sc
                    sd_out[f"{pref}.{e}.up_proj.qweight"] = u_qw
                    sd_out[f"{pref}.{e}.up_proj.qzeros"] = u_qz
                    sd_out[f"{pref}.{e}.up_proj.scales"] = u_sc
                    deq_list.append(torch.cat([g_deq, u_deq], dim=0))
                v.copy_(torch.stack(deq_list, dim=0).to(v.dtype))
            elif k.endswith(".mlp.experts.down_proj"):
                pref = k[: -len(".down_proj")]
                deq_list = []
                for e in range(cfg.num_experts):
                    d_qw, d_qz, d_sc, d_deq = _pack_linear_awq(v[e], group_size=gs)
                    sd_out[f"{pref}.{e}.down_proj.qweight"] = d_qw
                    sd_out[f"{pref}.{e}.down_proj.qzeros"] = d_qz
                    sd_out[f"{pref}.{e}.down_proj.scales"] = d_sc
                    deq_list.append(d_deq)
                v.copy_(torch.stack(deq_list, dim=0).to(v.dtype))
            elif ".self_attn." in k and k.endswith("_proj.weight"):
                pref = k[: -len(".weight")]
                qw, qz, sc, w_deq = _pack_linear_awq(v, group_size=gs)
                sd_out[f"{pref}.qweight"] = qw
                sd_out[f"{pref}.qzeros"] = qz
                sd_out[f"{pref}.scales"] = sc
                v.copy_(w_deq.to(v.dtype))
            else:
                sd_out[k] = v.detach().to(device="cpu", dtype=torch.float16).contiguous()

    safetensors_torch.save_file(sd_out, str(snap_dir / "model.safetensors"))
    ref_model = ref_model.to(device="cuda:0", dtype=torch.float16)

    inp_prefill = torch.tensor([[2, 9, 15, 31, 44, 7]], device="cuda:0", dtype=torch.long)
    inp_decode = torch.tensor([[19]], device="cuda:0", dtype=torch.long)
    with torch.no_grad():
        ref_pre = ref_model(input_ids=inp_prefill).logits
        ref_dec = ref_model(input_ids=inp_decode).logits

    # 1. Full-resident AWQ (quant="auto" auto-detects AWQ, binds AWQ self_attn + AWQ experts)
    em_full, cache_full = load_elastic_moe(
        snap_dir,
        quant="auto",
        slab_align_bytes=4096,
        num_vram_slots=12,
        preload_if_fits=True,
        auto_calibrate=False,
        cache_dir=tmp_path / "cache",
    )
    try:
        assert cache_full.manifest.quant == "awq"
        assert cache_full.manifest.group_size == gs
        with torch.no_grad():
            got_pre = em_full(input_ids=inp_prefill).logits
            got_dec = em_full(input_ids=inp_decode).logits
        assert (got_pre - ref_pre).abs().max().item() < 1e-2
        assert (got_dec - ref_dec).abs().max().item() < 1e-2
    finally:
        cache_full.close()

    # 2. Tight 3-tier AWQ (only 3 VRAM slots for 12 experts, exercising Tier-1, Tier-2 DMA, and Tier-3 CPU AWQ!)
    em_3t, cache_3t = load_elastic_moe(
        snap_dir,
        quant="auto",
        slab_align_bytes=4096,
        num_vram_slots=3,
        preload_if_fits=False,
        warm_tier2_if_fits=False,
        auto_calibrate=False,
        enable_cpu_fallback=True,
        cpu_fallback_max_tokens=4,
        cache_dir=tmp_path / "cache",
    )
    try:
        with torch.no_grad():
            got_3t_pre = em_3t(input_ids=inp_prefill).logits
            got_3t_dec = em_3t(input_ids=inp_decode).logits
            # Second decode warms Tier-1 / Tier-2
            got_3t_dec2 = em_3t(input_ids=inp_decode).logits
        assert (got_3t_pre - ref_pre).abs().max().item() < 1e-2
        assert (got_3t_dec - ref_dec).abs().max().item() < 1e-2
        assert (got_3t_dec2 - ref_dec).abs().max().item() < 1e-2
        st = cache_3t.stats()
        assert st.total_expert_calls > 0
        assert (st.tier3_cpu_fallbacks + st.tier2_pinned_dma_hits + st.tier2_blocking_dma_fallbacks) > 0
    finally:
        cache_3t.close()


def _build_synthetic_awq_layer_arena(num_experts: int, h: int, inter: int, gs: int, seed: int = 7):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    gu_n = (h * (2 * inter) // 8) * 4
    gu_z = ((h // gs) * (2 * inter) // 8) * 4
    gu_s = ((h // gs) * (2 * inter)) * 2
    dn_n = (inter * h // 8) * 4
    dn_z = ((inter // gs) * h // 8) * 4
    dn_s = ((inter // gs) * h) * 2
    raw = gu_n + gu_z + gu_s + dn_n + dn_z + dn_s

    arena = torch.empty((num_experts, raw), dtype=torch.uint8, device="cuda:0")
    refs = []
    for e in range(num_experts):
        wg = torch.randn((inter, h), generator=gen, dtype=torch.float32) * 0.05
        wu = torch.randn((inter, h), generator=gen, dtype=torch.float32) * 0.05
        wd = torch.randn((h, inter), generator=gen, dtype=torch.float32) * 0.05
        g_qw, g_qz, g_sc, g_deq = _pack_linear_awq(wg, group_size=gs)
        u_qw, u_qz, u_sc, u_deq = _pack_linear_awq(wu, group_size=gs)
        d_qw, d_qz, d_sc, d_deq = _pack_linear_awq(wd, group_size=gs)

        gu_qw = torch.cat([g_qw, u_qw], dim=1).contiguous()
        gu_qz = torch.cat([g_qz, u_qz], dim=1).contiguous()
        gu_sc = torch.cat([g_sc, u_sc], dim=1).contiguous()
        blob = torch.cat([
            gu_qw.view(-1).view(torch.uint8),
            gu_qz.view(-1).view(torch.uint8),
            gu_sc.view(-1).view(torch.uint8),
            d_qw.view(-1).view(torch.uint8),
            d_qz.view(-1).view(torch.uint8),
            d_sc.view(-1).view(torch.uint8),
        ]).to(device="cuda:0")
        arena[e].copy_(blob)
        refs.append((torch.cat([g_deq, u_deq], dim=0).cuda(), d_deq.cuda()))

    offs = dict(
        gu_qz_off_i32=gu_n // 4,
        gu_sc_off_f16=(gu_n + gu_z) // 2,
        dn_qw_off_i32=(gu_n + gu_z + gu_s) // 4,
        dn_qz_off_i32=(gu_n + gu_z + gu_s + dn_n) // 4,
        dn_sc_off_f16=(gu_n + gu_z + gu_s + dn_n + dn_z) // 2,
    )
    return arena, refs, offs


def test_awq_moe_fused_swiglu_parity_duplicates_and_accum():
    """Verify awq_moe_fused_swiglu on Qwen3-30B-A3B geometry (H=2048, I=768, Top-8, g128), duplicates, sentinel, and accum."""
    _require_cuda()
    from elastic_pin.codecs.awq import awq_moe_fused_swiglu

    h, inter, gs, n_exp = 2048, 768, 128, 10
    arena, refs, offs = _build_synthetic_awq_layer_arena(n_exp, h, inter, gs, seed=42)
    arena_i32 = arena.view(torch.int32)
    arena_f16 = arena.view(torch.float16)

    x = torch.randn((1, h), dtype=torch.float16, device="cuda:0") * 0.5
    # Includes duplicate expert (3) and invalid sentinel (-1)
    idx_list = [1, 3, 7, 3, 0, -1, 9, 2]
    wt_list = [0.20, 0.15, 0.10, 0.12, 0.18, 0.05, 0.11, 0.09]
    topk_idx = torch.tensor(idx_list, dtype=torch.int64, device="cuda:0")
    topk_wt = torch.tensor(wt_list, dtype=torch.float32, device="cuda:0")

    ref_out = torch.zeros((1, h), dtype=torch.float32, device="cuda:0")
    for eidx, wk in zip(idx_list, wt_list):
        if 0 <= eidx < n_exp:
            gu_w, dn_w = refs[eidx]
            g, u = torch.nn.functional.linear(x.float(), gu_w.float()).chunk(2, dim=-1)
            mid = torch.nn.functional.silu(g) * u
            ref_out.add_(torch.nn.functional.linear(mid, dn_w.float()), alpha=wk)

    mid_holder = [None]
    got = awq_moe_fused_swiglu(
        x,
        topk_idx,
        topk_wt,
        arena_i32,
        arena_f16,
        num_experts=n_exp,
        hidden_dim=h,
        inter_dim=inter,
        group_size=gs,
        mid_holder=mid_holder,
        **offs,
    )
    max_err = (got.float() - ref_out).abs().max().item()
    assert max_err < 5e-3, f"Fused AWQ MoE parity error too high: {max_err}"

    # Split-phase accum=False + accum=True must match single-shot launch
    out_split = torch.empty((1, h), dtype=torch.float16, device="cuda:0")
    awq_moe_fused_swiglu(
        x, topk_idx[:4], topk_wt[:4], arena_i32, arena_f16,
        num_experts=n_exp, hidden_dim=h, inter_dim=inter, group_size=gs,
        mid_holder=mid_holder, out=out_split, accum=False, **offs,
    )
    awq_moe_fused_swiglu(
        x, topk_idx[4:], topk_wt[4:], arena_i32, arena_f16,
        num_experts=n_exp, hidden_dim=h, inter_dim=inter, group_size=gs,
        mid_holder=mid_holder, out=out_split, accum=True, **offs,
    )
    split_err = (out_split.float() - ref_out).abs().max().item()
    assert split_err < 5e-3, f"Split-phase AWQ MoE accum error too high: {split_err}"


def test_awq_moe_three_tier_fused_matches_unfused_and_cuda_graph(tmp_path: Path):
    """Verify 3-tier fused AWQ matches unfused AWQ AND full-resident AWQ runs inside CUDAGraphDecoder."""
    _require_cuda()
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    from elastic_pin import CUDAGraphDecoder

    gs = 128
    cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=6,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        norm_topk_prob=True,
        tie_word_embeddings=False,
    )
    ref_model = Qwen3MoeForCausalLM(cfg).eval()
    _init_model_weights(ref_model, seed=909)
    snap_dir = tmp_path / "qwen3_awq_graph"
    snap_dir.mkdir()
    cfg_dict = cfg.to_dict()
    cfg_dict["quantization_config"] = {
        "bits": 4, "group_size": gs, "modules_to_not_convert": ["mlp.gate", "lm_head"],
        "quant_method": "awq", "version": "gemm", "zero_point": True,
    }
    (snap_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    sd_out = {}
    with torch.no_grad():
        for k, v in ref_model.state_dict().items():
            if k.endswith(".mlp.experts.gate_up_proj"):
                pref = k[: -len(".gate_up_proj")]
                for e in range(cfg.num_experts):
                    g, u = v[e].chunk(2, dim=0)
                    gq, gz, gsc, _ = _pack_linear_awq(g, group_size=gs)
                    uq, uz, usc, _ = _pack_linear_awq(u, group_size=gs)
                    sd_out[f"{pref}.{e}.gate_proj.qweight"] = gq
                    sd_out[f"{pref}.{e}.gate_proj.qzeros"] = gz
                    sd_out[f"{pref}.{e}.gate_proj.scales"] = gsc
                    sd_out[f"{pref}.{e}.up_proj.qweight"] = uq
                    sd_out[f"{pref}.{e}.up_proj.qzeros"] = uz
                    sd_out[f"{pref}.{e}.up_proj.scales"] = usc
            elif k.endswith(".mlp.experts.down_proj"):
                pref = k[: -len(".down_proj")]
                for e in range(cfg.num_experts):
                    dq, dz, dsc, _ = _pack_linear_awq(v[e], group_size=gs)
                    sd_out[f"{pref}.{e}.down_proj.qweight"] = dq
                    sd_out[f"{pref}.{e}.down_proj.qzeros"] = dz
                    sd_out[f"{pref}.{e}.down_proj.scales"] = dsc
            elif ".self_attn." in k and k.endswith("_proj.weight"):
                pref = k[: -len(".weight")]
                qw, qz, sc, _ = _pack_linear_awq(v, group_size=gs)
                sd_out[f"{pref}.qweight"] = qw
                sd_out[f"{pref}.qzeros"] = qz
                sd_out[f"{pref}.scales"] = sc
            else:
                sd_out[k] = v.detach().to(device="cpu", dtype=torch.float16).contiguous()
    safetensors_torch.save_file(sd_out, str(snap_dir / "model.safetensors"))

    prompt = torch.tensor([[4, 12, 23, 35]], device="cuda:0", dtype=torch.long)

    # Full-resident AWQ with CUDAGraphDecoder (proves zero D2H sync inside fused AWQ kernel!)
    m_full, c_full = load_elastic_moe(
        snap_dir, quant="auto", slab_align_bytes=4096, num_vram_slots=12,
        preload_if_fits=True, auto_calibrate=False, cache_dir=tmp_path / "cache",
    )
    try:
        assert len(c_full._layer_vram_i32_views) == 2
        with torch.no_grad():
            eager_toks = []
            cur = prompt
            for _ in range(8):
                nxt = m_full(input_ids=cur).logits[:, -1:].argmax(dim=-1)
                eager_toks.append(int(nxt.item()))
                cur = torch.cat([cur, nxt], dim=1)
        with CUDAGraphDecoder(m_full, max_cache_len=64, moe_cache=c_full) as dec:
            res = dec.generate(prompt, max_new_tokens=8)
            assert list(res.token_ids) == eager_toks, f"CUDA Graph mismatch: {res.token_ids} vs {eager_toks}"
    finally:
        c_full.close()

    # 3-tier fused vs unfused single-token logits parity
    m_3t, c_3t = load_elastic_moe(
        snap_dir, quant="auto", slab_align_bytes=4096, num_vram_slots=4,
        preload_if_fits=False, warm_tier2_if_fits=False, auto_calibrate=False,
        enable_cpu_fallback=True, cache_dir=tmp_path / "cache",
    )
    try:
        tok1 = torch.tensor([[17]], device="cuda:0", dtype=torch.long)
        with torch.no_grad():
            c_3t._enable_fused_3tier = True
            l_fused = m_3t(input_ids=tok1).logits
            c_3t._enable_fused_3tier = False
            l_unfused = m_3t(input_ids=tok1).logits
        err = (l_fused - l_unfused).abs().max().item()
        assert err < 1e-2, f"3-tier fused vs unfused AWQ mismatch: {err}"
    finally:
        c_3t.close()


def test_qwen2_moe_shared_expert_dma_overlap_parity(tmp_path: Path):
    """Verify Qwen2-MoE attaches shared_expert x Tier-2 DMA overlap with exact prefill & decode parity."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from safetensors import torch as st_torch
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    cfg = Qwen2MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=6,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        norm_topk_prob=True,
        tie_word_embeddings=False,
    )
    torch.manual_seed(314)
    ref = Qwen2MoeForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, param in ref.named_parameters():
            if param.ndim >= 2:
                param.uniform_(-0.08, 0.08)
            elif "norm" in name:
                param.fill_(1.0)
            else:
                param.zero_()

    snap_dir = tmp_path / "qwen2_overlap"
    snap_dir.mkdir()
    (snap_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    sd_out = {k: v.detach().to(device="cpu", dtype=torch.float16).contiguous() for k, v in ref.state_dict().items()}
    st_torch.save_file(sd_out, str(snap_dir / "model.safetensors"))

    model, cache = load_elastic_moe(
        snap_dir, quant="nf4", group_size=64, slab_align_bytes=4096,
        num_vram_slots=4, preload_if_fits=False, warm_tier2_if_fits=False,
        auto_calibrate=False, enable_cpu_fallback=False, cache_dir=tmp_path / "cache",
    )
    try:
        assert all(getattr(l.mlp, "_elastic_shared_overlap", False) for l in model.model.layers)
        with torch.no_grad():
            inp_pf = torch.tensor([[3, 9, 15, 27]], device="cuda:0", dtype=torch.long)
            cache._enable_shared_expert_overlap = True
            l_pf_on = model(input_ids=inp_pf, use_cache=False).logits.float()
            cache._enable_shared_expert_overlap = False
            l_pf_off = model(input_ids=inp_pf, use_cache=False).logits.float()
            assert (l_pf_on - l_pf_off).abs().max().item() < 5e-3

            inp_dec = torch.tensor([[42]], device="cuda:0", dtype=torch.long)
            cache._enable_shared_expert_overlap = True
            l_dec_on = model(input_ids=inp_dec, use_cache=False).logits.float()
            cache._enable_shared_expert_overlap = False
            l_dec_off = model(input_ids=inp_dec, use_cache=False).logits.float()
            assert (l_dec_on - l_dec_off).abs().max().item() < 5e-3
    finally:
        cache.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen2_moe_quant_non_experts_modes_and_cache(tmp_path: Path):
    """Verify quant_non_experts=('shared', 'shared_attn') binds ElasticNF4Linear,
    preserves FP16 gates/lm_head/embeddings, keeps overlap parity, and reloads .epnonexp cache.
    """
    from safetensors import torch as st_torch
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM
    from elastic_pin.moe import load_elastic_moe
    from elastic_pin.quant4 import ElasticNF4Linear

    cfg = Qwen2MoeConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        norm_topk_prob=True,
        tie_word_embeddings=False,
    )
    torch.manual_seed(404)
    ref = Qwen2MoeForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, param in ref.named_parameters():
            if param.ndim >= 2:
                param.uniform_(-0.08, 0.08)
            elif "norm" in name:
                param.fill_(1.0)
            else:
                param.uniform_(-0.02, 0.02)

    ckpt_dir = tmp_path / "qwen2_moe_ne_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    sd_out = {k: v.detach().to(device="cpu", dtype=torch.float16).contiguous() for k, v in ref.state_dict().items()}
    st_torch.save_file(sd_out, str(ckpt_dir / "model.safetensors"))

    cache_dir = tmp_path / "ep_cache"
    x_ids = torch.tensor([[1, 5, 11, 23]], device="cuda:0", dtype=torch.long)

    # Reference FP16 non-experts
    m_fp16, c_fp16 = load_elastic_moe(
        ckpt_dir,
        quant="nf4",
        group_size=64,
        quant_non_experts="none",
        num_vram_slots=8,
        cache_dir=cache_dir,
        auto_calibrate=False,
        enable_cpu_fallback=False,
    )
    try:
        with torch.no_grad():
            logits_ref = m_fp16(input_ids=x_ids, use_cache=False).logits.float()
    finally:
        c_fp16.close()

    # Mode 1: shared only
    m_sh, c_sh = load_elastic_moe(
        ckpt_dir,
        quant="nf4",
        group_size=64,
        quant_non_experts="shared",
        num_vram_slots=8,
        cache_dir=cache_dir,
        auto_calibrate=False,
        enable_cpu_fallback=False,
    )
    try:
        mlp0 = m_sh.model.layers[0].mlp
        attn0 = m_sh.model.layers[0].self_attn
        assert isinstance(mlp0.shared_expert.gate_proj, ElasticNF4Linear)
        assert isinstance(mlp0.shared_expert.up_proj, ElasticNF4Linear)
        assert isinstance(mlp0.shared_expert.down_proj, ElasticNF4Linear)
        assert not isinstance(mlp0.shared_expert_gate, ElasticNF4Linear)
        assert not isinstance(mlp0.gate, ElasticNF4Linear)
        assert not isinstance(attn0.q_proj, ElasticNF4Linear)
        assert not isinstance(m_sh.lm_head, ElasticNF4Linear)
    finally:
        c_sh.close()

    # Mode 2: shared_attn (cold quantize -> writes .epnonexp.safetensors)
    m_sa, c_sa = load_elastic_moe(
        ckpt_dir,
        quant="nf4",
        group_size=64,
        quant_non_experts="shared_attn",
        num_vram_slots=8,
        cache_dir=cache_dir,
        auto_calibrate=False,
        enable_cpu_fallback=False,
    )
    try:
        mlp0 = m_sa.model.layers[0].mlp
        attn0 = m_sa.model.layers[0].self_attn
        assert isinstance(mlp0.shared_expert.gate_proj, ElasticNF4Linear)
        assert isinstance(attn0.q_proj, ElasticNF4Linear)
        assert isinstance(attn0.k_proj, ElasticNF4Linear)
        assert isinstance(attn0.v_proj, ElasticNF4Linear)
        assert isinstance(attn0.o_proj, ElasticNF4Linear)
        assert attn0.q_proj.bias is not None
        assert not isinstance(mlp0.shared_expert_gate, ElasticNF4Linear)
        assert not isinstance(m_sa.lm_head, ElasticNF4Linear)

        # Verify prefill (M>1) + decode (M=1) + Overlap OFF/ON bit-exact parity
        t1 = torch.tensor([[7]], device="cuda:0", dtype=torch.long)
        with torch.no_grad():
            logits_sa_prefill = m_sa(input_ids=x_ids, use_cache=False).logits.float()
            c_sa._enable_shared_expert_overlap = False
            l_off = m_sa(input_ids=t1, use_cache=False).logits.float()
            c_sa._enable_shared_expert_overlap = True
            l_on = m_sa(input_ids=t1, use_cache=False).logits.float()
        cos = torch.nn.functional.cosine_similarity(
            logits_ref.reshape(-1), logits_sa_prefill.reshape(-1), dim=0
        ).item()
        assert cos > 0.98, f"Expected high cosine similarity vs FP16 non-experts, got {cos}"
        assert (l_off - l_on).abs().max().item() == 0.0
    finally:
        c_sa.close()

    # Verify .epnonexp cache file created & warm reload matches identically
    ne_files = list(cache_dir.glob("*_nonexp_shared_attn_*.epnonexp.safetensors"))
    assert len(ne_files) == 1

    m_sa2, c_sa2 = load_elastic_moe(
        ckpt_dir,
        quant="nf4",
        group_size=64,
        quant_non_experts="shared_attn",
        num_vram_slots=8,
        cache_dir=cache_dir,
        auto_calibrate=False,
        enable_cpu_fallback=False,
    )
    try:
        with torch.no_grad():
            logits_sa2 = m_sa2(input_ids=x_ids, use_cache=False).logits.float()
        assert (logits_sa_prefill - logits_sa2).abs().max().item() == 0.0
    finally:
        c_sa2.close()
