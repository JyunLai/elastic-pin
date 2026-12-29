"""Unit & integration tests for v0.8.0 ElasticKVCache and ANONYMOUS_PERSISTENT D2H/H2D."""

import pytest
import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM

from elastic_pin import ElasticKVCache, ElasticPinPool


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for ElasticKVCache tests")


def test_anonymous_persistent_d2h_madv_pageout_h2d_lossless():
    """Verify ANONYMOUS_PERSISTENT pool preserves arbitrary binary data across forced MADV_PAGEOUT."""
    _require_cuda()
    device = torch.device("cuda:0")
    pool = ElasticPinPool.create_anonymous(
        num_slabs=4,  # 8 MiB
        persistent=True,
        device_id=0,
        min_pinned_slabs=0,
        enable_bg_daemon=False,
        pre_pin_all=False,
    )
    try:
        # Cross-slab 5 MiB payload spanning slabs 0..2
        n_elems = (5 * 1024 * 1024) // 4
        src = torch.randint(0, 100000, (n_elems,), dtype=torch.int32, device=device)
        dst = torch.zeros_like(src)

        d2h = torch.cuda.ExternalStream(pool.d2h_stream_ptr, device=device)
        h2d = torch.cuda.ExternalStream(pool.h2d_stream_ptr, device=device)

        torch.cuda.synchronize(device)
        # Write D2H across slab boundaries starting at a non-zero offset (256 KiB)
        offset = 256 * 1024
        pool.copy_from_device_async(offset, src.numel() * 4, int(src.data_ptr()), int(pool.d2h_stream_ptr))
        d2h.synchronize()
        pool.poll_events()

        # Force full lossless reclaim via MADV_PAGEOUT
        reclaimed = pool.reclaim_now(pool.num_slabs)
        assert reclaimed >= 3, f"Expected >= 3 reclaimed slabs, got {reclaimed}"
        assert pool.stats().pinned_slabs == 0

        # Read back via H2D after MADV_PAGEOUT -> must be bit-exact
        pool.copy_to_device_async(offset, dst.numel() * 4, int(dst.data_ptr()), int(pool.h2d_stream_ptr))
        h2d.synchronize()
        pool.poll_events()

        assert torch.equal(src, dst), "Data corrupted after ANONYMOUS_PERSISTENT MADV_PAGEOUT reclaim!"
    finally:
        pool.close()


@pytest.mark.parametrize("backend", ["elastic_pin", "cpu_pageable"])
@pytest.mark.parametrize("resident_layers", [0, 2])
def test_elastic_kv_cache_parity_prefill_decode_crop_and_reclaim(backend, resident_layers):
    """Verify bit-exact parity vs DynamicCache across chunked prefill, decode, MADV_PAGEOUT, and crop."""
    _require_cuda()
    device = torch.device("cuda:0")
    torch.manual_seed(123)

    num_layers = 4
    B, H, D = 1, 4, 64

    ref = DynamicCache()
    kv = ElasticKVCache(
        num_layers=num_layers,
        max_seq_len=1024,
        resident_layers=resident_layers,
        backend=backend,
        gpu_chunk_tokens=128,
        min_pinned_slabs=0,
        enable_bg_daemon=False,
    )

    try:
        # 1. Chunked prefill (2 chunks of 96 tokens) + 6 decode steps
        step_lengths = [96, 96, 1, 1, 1, 1, 1, 1]
        for step_idx, slen in enumerate(step_lengths):
            # Trigger MADV_PAGEOUT mid-generation on elastic_pin to test lossless reload
            if backend == "elastic_pin" and step_idx == 4:
                reclaimed = kv.reclaim_now()
                assert reclaimed > 0

            for lidx in range(num_layers):
                k_new = torch.randn(B, H, slen, D, dtype=torch.float16, device=device)
                v_new = torch.randn(B, H, slen, D, dtype=torch.float16, device=device)
                rk, rv = ref.update(k_new, v_new, lidx)
                ek, ev = kv.update(k_new, v_new, lidx)
                assert ek.shape == rk.shape and ev.shape == rv.shape
                assert torch.equal(ek, rk), f"Key mismatch at step={step_idx} layer={lidx}"
                assert torch.equal(ev, rv), f"Val mismatch at step={step_idx} layer={lidx}"

        assert kv.get_seq_length() == sum(step_lengths)
        assert kv.get_mask_sizes(1, 0) == (sum(step_lengths) + 1, 0)

        # 2. Verify prefetch hit rate on decode steps
        st = kv.stats()
        assert st["prefetch_hits"] > 0

        # 3. Crop 10 trailing tokens and continue decoding 2 more tokens
        ref.crop(-10)
        kv.crop(-10)
        assert kv.get_seq_length() == ref.get_seq_length()

        for _ in range(2):
            for lidx in range(num_layers):
                k_new = torch.randn(B, H, 1, D, dtype=torch.float16, device=device)
                v_new = torch.randn(B, H, 1, D, dtype=torch.float16, device=device)
                rk, rv = ref.update(k_new, v_new, lidx)
                ek, ev = kv.update(k_new, v_new, lidx)
                assert torch.equal(ek, rk)
                assert torch.equal(ev, rv)

        # 4. Verify persistent materialized copy matches reference
        for lidx in range(num_layers):
            mk, mv = kv.get_layer_kv(lidx)
            assert torch.equal(mk, ref.layers[lidx].keys)
            assert torch.equal(mv, ref.layers[lidx].values)
    finally:
        kv.close()


def test_qwen2_generate_integration_with_elastic_kv_cache():
    """Verify real HuggingFace Qwen2ForCausalLM.generate(..., cache=ElasticKVCache) matches DynamicCache."""
    _require_cuda()
    device = torch.device("cuda:0")
    torch.manual_seed(7)

    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = Qwen2ForCausalLM(cfg).to(device=device, dtype=torch.float16).eval()

    input_ids = torch.randint(1, 250, (1, 32), device=device)
    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():
        ref_cache = DynamicCache(config=cfg)
        ref_out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=12,
            do_sample=False,
            use_cache=True,
            cache=ref_cache,
            pad_token_id=0,
            eos_token_id=None,
        )

        with ElasticKVCache(
            config=cfg,
            max_seq_len=256,
            resident_layers=0,
            gpu_chunk_tokens=64,
            enable_bg_daemon=False,
        ) as elastic_cache:
            ep_out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=12,
                do_sample=False,
                use_cache=True,
                cache=elastic_cache,
                pad_token_id=0,
                eos_token_id=None,
            )
            st = elastic_cache.stats()

    assert torch.equal(ref_out, ep_out), f"Generated token mismatch:\nref={ref_out}\nep ={ep_out}"
    assert st["seq_len"] == 32 + 12 - 1  # KV updated for prompt + 11 decode steps before final token
    assert st["prefetch_hits"] > 0
    assert st["d2h_mb"] > 0.0 and st["h2d_mb"] > 0.0


def test_long_context_16k_vram_cap_and_incremental_d2h():
    """Simulate Qwen2.5-7B geometry (28 layers, 4 KV heads, D=128) at 16K context and verify bounded VRAM."""
    _require_cuda()
    device = torch.device("cuda:0")
    num_layers = 28
    B, H, D = 1, 4, 128
    seq_len = 16384

    with ElasticKVCache(
        num_layers=num_layers,
        max_seq_len=32768,
        resident_layers=0,
        gpu_chunk_tokens=2048,
        min_pinned_slabs=16,
        enable_bg_daemon=False,
    ) as kv:
        # 8 chunks of 2048 tokens = 16,384 tokens across 28 layers (896 MiB total active KV!)
        chunk_k = torch.zeros(B, H, 2048, D, dtype=torch.float16, device=device)
        chunk_v = torch.zeros(B, H, 2048, D, dtype=torch.float16, device=device)
        for c in range(seq_len // 2048):
            chunk_k.fill_(float(c + 1))
            chunk_v.fill_(float(-(c + 1)))
            for lidx in range(num_layers):
                ek, ev = kv.update(chunk_k, chunk_v, lidx)
                assert ek.shape == (B, H, (c + 1) * 2048, D)

        st_prefill = kv.stats()
        d2h_before_decode = st_prefill["d2h_mb"]

        # 2 decode steps: each layer should only D2H 2 KiB per token (56 KiB total/step, NOT 896 MiB!)
        tok_k = torch.ones(B, H, 1, D, dtype=torch.float16, device=device)
        tok_v = torch.ones(B, H, 1, D, dtype=torch.float16, device=device)
        for _ in range(2):
            for lidx in range(num_layers):
                ek, ev = kv.update(tok_k, tok_v, lidx)
                assert ek.shape[2] >= seq_len + 1

        st = kv.stats()
        d2h_decode_delta_mb = st["d2h_mb"] - d2h_before_decode

        # Active KV is ~896 MiB, yet GPU workspace stays bounded at 3 * 32 MiB = 96 MiB (+ tiny D2H slots)
        assert st["kv_active_mb"] > 890.0
        assert st["gpu_workspace_mb"] < 120.0, f"GPU workspace too large: {st['gpu_workspace_mb']:.1f} MiB"
        # 2 decode steps * 28 layers * 2 KiB = 0.11 MiB (orders of magnitude smaller than 2 * 896 MiB)
        assert d2h_decode_delta_mb < 1.0, f"Incremental D2H failed: delta={d2h_decode_delta_mb:.2f} MiB"
        assert st["prefetch_hit_rate_pct"] > 90.0


def test_cuda_allocator_cross_stream_reuse_barrier():
    """Regression test: heavy compute_stream churn freeing buffers recycled into raw_slots must not corrupt H2D."""
    _require_cuda()
    device = torch.device("cuda:0")
    torch.manual_seed(99)

    num_layers = 6
    B, H, D = 1, 4, 128
    chunks = [256, 256, 256, 1, 1]  # forces initial raw_slot alloc AND 512 -> 1024 growth

    ref = DynamicCache()
    with ElasticKVCache(
        num_layers=num_layers,
        max_seq_len=1024,
        resident_layers=0,
        backend="elastic_pin",
        gpu_chunk_tokens=512,
        enable_bg_daemon=False,
    ) as kv:
        for slen in chunks:
            for lidx in range(num_layers):
                # Heavy compute-stream kernel writing to a temporary tensor that gets freed right before update()
                junk = torch.randn(4096, 256, dtype=torch.float16, device=device)
                junk = junk @ junk.t()[:256, :256]
                del junk

                k = torch.randn(B, H, slen, D, dtype=torch.float16, device=device)
                v = torch.randn(B, H, slen, D, dtype=torch.float16, device=device)
                rk, rv = ref.update(k, v, lidx)
                ek, ev = kv.update(k, v, lidx)
                assert torch.equal(ek, rk), f"Allocator race corrupted K at layer={lidx} total={rk.shape[2]}"
                assert torch.equal(ev, rv), f"Allocator race corrupted V at layer={lidx} total={rk.shape[2]}"


def test_reorder_cache_batch2_and_reset_reuse():
    """Verify beam-search reorder_cache with B=2, mixed resident/offloaded layers, and reset() reuse."""
    _require_cuda()
    device = torch.device("cuda:0")
    torch.manual_seed(2026)

    ref = DynamicCache()
    with ElasticKVCache(
        num_layers=4,
        max_seq_len=512,
        resident_layers=1,
        gpu_chunk_tokens=128,
        enable_bg_daemon=False,
    ) as kv:
        for lidx in range(4):
            k = torch.randn(2, 4, 64, 64, dtype=torch.float16, device=device)
            v = torch.randn(2, 4, 64, 64, dtype=torch.float16, device=device)
            ref.update(k, v, lidx)
            kv.update(k, v, lidx)

        beam_idx = torch.tensor([1, 0], dtype=torch.long, device=device)
        ref.reorder_cache(beam_idx)
        kv.reorder_cache(beam_idx)

        for lidx in range(4):
            k = torch.randn(2, 4, 1, 64, dtype=torch.float16, device=device)
            v = torch.randn(2, 4, 1, 64, dtype=torch.float16, device=device)
            rk, rv = ref.update(k, v, lidx)
            ek, ev = kv.update(k, v, lidx)
            assert torch.equal(ek, rk) and torch.equal(ev, rv), f"reorder mismatch at layer {lidx}"

        kv.reset()
        assert kv.get_seq_length() == 0
        k2 = torch.randn(2, 4, 8, 64, dtype=torch.float16, device=device)
        v2 = torch.randn(2, 4, 8, 64, dtype=torch.float16, device=device)
        ek2, ev2 = kv.update(k2, v2, 0)
        assert ek2.shape[2] == 8 and torch.equal(ek2, k2) and torch.equal(ev2, v2)


def test_qwen2_chunked_prefill_with_resident_layers():
    """Verify chunked prefill + model.generate() parity when combining resident and offloaded KV layers."""
    _require_cuda()
    device = torch.device("cuda:0")
    torch.manual_seed(17)

    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = Qwen2ForCausalLM(cfg).to(device=device, dtype=torch.float16).eval()
    input_ids = torch.randint(1, 250, (1, 96), device=device)
    attn_mask = torch.ones_like(input_ids)

    with torch.inference_mode():
        ref_out = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=10,
            do_sample=False,
            use_cache=True,
            cache=DynamicCache(config=cfg),
            pad_token_id=0,
            eos_token_id=None,
        )

        with ElasticKVCache(
            config=cfg,
            max_seq_len=256,
            resident_layers=2,
            gpu_chunk_tokens=64,
            enable_bg_daemon=False,
        ) as kv:
            prefill_end = input_ids.shape[1] - 1
            for start in range(0, prefill_end, 32):
                end = min(start + 32, prefill_end)
                model(
                    input_ids=input_ids[:, start:end],
                    cache_position=torch.arange(start, end, device=device),
                    cache=kv,
                    use_cache=True,
                    logits_to_keep=1,
                )
            ep_out = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=10,
                do_sample=False,
                use_cache=True,
                cache=kv,
                pad_token_id=0,
                eos_token_id=None,
            )
            st = kv.stats()

    assert torch.equal(ref_out, ep_out), "Chunked prefill + resident_layers parity mismatch"
    assert st["resident_layers"] == 2 and st["offloaded_layers"] == 2
