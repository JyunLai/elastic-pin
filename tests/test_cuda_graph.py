"""Unit tests for StaticCache + CUDA Graph single-token decoding."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import OlmoeConfig, OlmoeForCausalLM

from elastic_pin import CUDAGraphDecoder
from elastic_pin.moe import (
    ElasticMoEExperts,
    MoEExpertSlabCache,
    pack_moe_experts_from_tensors,
)


def _build_tiny_nf4_olmoe(tmp_path: Path, *, num_vram_slots: int):
    torch.manual_seed(777)
    cfg = OlmoeConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=256,
    )
    model = OlmoeForCausalLM(cfg).to(device="cuda:0", dtype=torch.float16).eval()

    entries = []
    for l_idx, layer in enumerate(model.model.layers):
        mlp = layer.mlp
        gu = mlp.experts.gate_up_proj.detach().cpu()
        dn = mlp.experts.down_proj.detach().cpu()
        for e_idx in range(cfg.num_experts):
            entries.append((l_idx, e_idx, gu[e_idx], dn[e_idx]))

    bin_path, manifest = pack_moe_experts_from_tensors(
        entries,
        num_layers=cfg.num_hidden_layers,
        num_experts=cfg.num_experts,
        hidden_dim=cfg.hidden_size,
        intermediate_dim=cfg.intermediate_size,
        dtype=torch.float16,
        quant="nf4",
        group_size=64,
        out_path=tmp_path / f"tiny_cg_{num_vram_slots}.epmoe",
    )
    cache = MoEExpertSlabCache(
        bin_path,
        manifest,
        device="cuda:0",
        num_vram_slots=num_vram_slots,
        enable_bg_daemon=False,
        enable_cpu_fallback=False,
    )
    if num_vram_slots >= cfg.num_hidden_layers * cfg.num_experts:
        cache.preload_all_vram()
    for l_idx, layer in enumerate(model.model.layers):
        layer.mlp.experts = ElasticMoEExperts(l_idx, cache, F.silu)
    return model, cache


def _eager_greedy(model, input_ids: torch.Tensor, max_new_tokens: int):
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=True)
        kv = out.past_key_values
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        ids = [int(nxt.item())]
        last_logits = out.logits[:, -1, :].clone()
        for _ in range(max_new_tokens - 1):
            out = model(input_ids=nxt, cache=kv, use_cache=True)
            kv = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            ids.append(int(nxt.item()))
            last_logits = out.logits[:, -1, :].clone()
    return ids, last_logits


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_decoder_exact_parity_and_multi_prompt_reuse(tmp_path):
    """Single captured CUDA graph must match eager DynamicCache across multiple prompts of varying lengths."""
    model, cache = _build_tiny_nf4_olmoe(tmp_path, num_vram_slots=16)
    try:
        prompt_a = torch.tensor([[1, 17, 42, 99, 5, 128, 7]], dtype=torch.long, device="cuda:0")
        prompt_b = torch.tensor([[3, 88, 12, 200, 44, 61, 9, 15, 73, 19, 250, 2, 31]], dtype=torch.long, device="cuda:0")

        ref_a, ref_logits_a = _eager_greedy(model, prompt_a, max_new_tokens=20)
        ref_b, ref_logits_b = _eager_greedy(model, prompt_b, max_new_tokens=24)

        with CUDAGraphDecoder(model, max_cache_len=64, moe_cache=cache) as decoder:
            cache.reset_stats()
            res_a = decoder.generate(prompt_a, max_new_tokens=20, sync_per_step=True)
            logits_a = decoder._g_logits[:, -1, :].clone()
            assert res_a.token_ids == ref_a
            assert (logits_a - ref_logits_a).abs().max().item() < 1e-2

            # Reuse same captured graph on a longer prompt without re-capturing
            res_b = decoder.generate(prompt_b, max_new_tokens=24, sync_per_step=False)
            logits_b = decoder._g_logits[:, -1, :].clone()
            assert res_b.token_ids == ref_b
            assert (logits_b - ref_logits_b).abs().max().item() < 1e-2

            # Verify telemetry accounted all graph replays as Tier-1 VRAM hits
            st = cache.stats()
            assert st.tier1_hit_rate == 1.0
            assert decoder.total_replays == (20 - 1) + (24 - 1)

            # Verify temperature + top_p sampling path works cleanly
            res_s = decoder.generate(prompt_a, max_new_tokens=8, temperature=0.8, top_p=0.9)
            assert len(res_s.token_ids) == 8
    finally:
        cache.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_decoder_rejects_partial_three_tier_cache(tmp_path):
    """CUDA Graph capture must reject non-fully-preloaded 3-tier caches with a clear error."""
    model, cache = _build_tiny_nf4_olmoe(tmp_path, num_vram_slots=8)
    try:
        with pytest.raises(ValueError, match="fully preloaded"):
            CUDAGraphDecoder(model, max_cache_len=64, moe_cache=cache)
    finally:
        cache.close()
