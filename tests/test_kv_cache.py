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


@pytest.mark.parametrize("resident_layers", [0, 2, 4])
@pytest.mark.parametrize("backend", ["elastic_pin", "cpu_pageable"])
def test_elastic_kv_cache_int8_resident_hybrid_offload_and_crop_reorder(resident_layers, backend):
    """Verify INT8 KV quantization across all-offload, hybrid, and all-resident modes + crop/reorder."""
    _require_cuda()
    from elastic_pin.kv_cache import ElasticKVCache, has_native_kv_cuda_kernels

    assert has_native_kv_cuda_kernels()
    device = torch.device("cuda:0")
    torch.manual_seed(123)
    num_layers, bsz, n_kv, head_dim = 4, 2, 4, 64

    cache = ElasticKVCache(
        num_layers=num_layers,
        max_seq_len=256,
        resident_layers=resident_layers,
        backend=backend,
        kv_quant="int8",
        gpu_chunk_tokens=64,
        enable_bg_daemon=False,
    )
    try:
        # Prefill 37 tokens + 5 incremental decode tokens
        k_hist = [[] for _ in range(num_layers)]
        v_hist = [[] for _ in range(num_layers)]
        for step_len in (37, 1, 1, 1, 1, 1):
            for lidx in range(num_layers):
                k = torch.randn((bsz, n_kv, step_len, head_dim), dtype=torch.float16, device=device)
                v = torch.randn((bsz, n_kv, step_len, head_dim), dtype=torch.float16, device=device)
                k_hist[lidx].append(k)
                v_hist[lidx].append(v)
                k_out, v_out = cache.update(k, v, lidx)
                k_ref = torch.cat(k_hist[lidx], dim=2)
                v_ref = torch.cat(v_hist[lidx], dim=2)
                assert k_out.shape == k_ref.shape
                cos_k = torch.nn.functional.cosine_similarity(
                    k_out.reshape(-1, head_dim).float(), k_ref.reshape(-1, head_dim).float(), dim=-1
                ).min().item()
                cos_v = torch.nn.functional.cosine_similarity(
                    v_out.reshape(-1, head_dim).float(), v_ref.reshape(-1, head_dim).float(), dim=-1
                ).min().item()
                assert cos_k > 0.998, f"layer={lidx} step={step_len} cos_k={cos_k}"
                assert cos_v > 0.998, f"layer={lidx} step={step_len} cos_v={cos_v}"

        st = cache.stats()
        assert st["kv_quant"] == "int8"
        assert st["seq_len"] == 42

        # Crop 5 trailing tokens and verify length
        cache.crop(-5)
        assert cache.get_seq_length(0) == 37

        # Reorder batch [1, 0] and verify get_layer_kv matches swapped reference
        beam_idx = torch.tensor([1, 0], dtype=torch.long, device=device)
        cache.reorder_cache(beam_idx)
        for lidx in range(num_layers):
            k_got, v_got = cache.get_layer_kv(lidx)
            k_ref = torch.cat(k_hist[lidx], dim=2)[:, :, :37, :].index_select(0, beam_idx)
            v_ref = torch.cat(v_hist[lidx], dim=2)[:, :, :37, :].index_select(0, beam_idx)
            assert torch.nn.functional.cosine_similarity(
                k_got.reshape(-1, head_dim).float(), k_ref.reshape(-1, head_dim).float(), dim=-1
            ).min().item() > 0.998
            assert torch.nn.functional.cosine_similarity(
                v_got.reshape(-1, head_dim).float(), v_ref.reshape(-1, head_dim).float(), dim=-1
            ).min().item() > 0.998
    finally:
        cache.close()


def test_prefill_chunked_matches_full_prefill_with_int8_kv():
    """Verify prefill_chunked(model, ...) matches single-pass forward logits on Qwen2."""
    _require_cuda()
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.cache_utils import DynamicCache
    from elastic_pin.kv_cache import ElasticKVCache, prefill_chunked

    device = torch.device("cuda:0")
    torch.manual_seed(9)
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

    with torch.inference_mode():
        ref_out = model(input_ids=input_ids, cache=DynamicCache(config=cfg), use_cache=True, logits_to_keep=1)
        kv_int8 = ElasticKVCache(config=cfg, max_seq_len=256, resident_layers=2, kv_quant="int8", gpu_chunk_tokens=64, enable_bg_daemon=False)
        try:
            chk_out = prefill_chunked(model, input_ids, kv_int8, chunk_size=32)
            assert kv_int8.get_seq_length(0) == 96
            assert chk_out.logits.shape == (1, 1, 256)
            cos = torch.nn.functional.cosine_similarity(
                ref_out.logits.reshape(-1).float(), chk_out.logits.reshape(-1).float(), dim=0
            ).item()
            assert cos > 0.999, f"Chunked INT8 logits cosine similarity too low: {cos}"
        finally:
            kv_int8.close()


@pytest.mark.parametrize("resident_layers", [0, 2, 4])
def test_fused_int8_flash_decode_qwen2_generate_all_modes(resident_layers):
    """Verify fused Split-K INT8 Flash-Decoding matches DynamicCache in Qwen2ForCausalLM.generate."""
    _require_cuda()
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.cache_utils import DynamicCache
    from elastic_pin.kv_cache import ElasticKVCache, enable_elastic_flash_decode, prefill_chunked

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        max_position_embeddings=512,
    )
    model = Qwen2ForCausalLM(cfg).to(device=device, dtype=torch.float16).eval()
    input_ids = torch.randint(1, 250, (1, 80), device=device)

    with torch.inference_mode():
        # Reference FP16 DynamicCache greedy 12 tokens
        ref_cache = DynamicCache(config=cfg)
        ref_out = model(input_ids=input_ids, cache=ref_cache, use_cache=True, logits_to_keep=1)
        ref_toks = [int(ref_out.logits[:, -1, :].argmax(dim=-1).item())]
        ref_logits = [ref_out.logits[:, -1, :].float()]
        for _ in range(11):
            nt = torch.tensor([[ref_toks[-1]]], device=device)
            ref_out = model(input_ids=nt, cache=ref_cache, use_cache=True, logits_to_keep=1)
            ref_toks.append(int(ref_out.logits[:, -1, :].argmax(dim=-1).item()))
            ref_logits.append(ref_out.logits[:, -1, :].float())

        # Fused INT8 Flash-Decoding path
        kv = ElasticKVCache(
            config=cfg,
            max_seq_len=256,
            resident_layers=resident_layers,
            kv_quant="int8",
            fused_decode=True,
            gpu_chunk_tokens=64,
            enable_bg_daemon=False,
        )
        enable_elastic_flash_decode(model, kv)
        try:
            out = prefill_chunked(model, input_ids, kv, chunk_size=32)
            got_toks = [int(out.logits[:, -1, :].argmax(dim=-1).item())]
            got_logits = [out.logits[:, -1, :].float()]
            for _ in range(11):
                nt = torch.tensor([[got_toks[-1]]], device=device)
                out = model(input_ids=nt, cache=kv, use_cache=True, logits_to_keep=1)
                got_toks.append(int(out.logits[:, -1, :].argmax(dim=-1).item()))
                got_logits.append(out.logits[:, -1, :].float())

            # Prove fused kernel actually executed on every decode step (11 steps * 4 layers = 44 calls)
            assert kv.fused_decode_calls == 11 * 4, f"Expected 44 fused calls, got {kv.fused_decode_calls}"
            # Verify active_kv was freed once fused decode began
            assert kv._active_kv is None
            # Verify logits closely track FP16 reference
            cos_step0 = torch.nn.functional.cosine_similarity(ref_logits[0].reshape(-1), got_logits[0].reshape(-1), dim=0).item()
            cos_last = torch.nn.functional.cosine_similarity(ref_logits[-1].reshape(-1), got_logits[-1].reshape(-1), dim=0).item()
            assert cos_step0 > 0.999
            assert cos_last > 0.995
            assert got_toks == ref_toks, f"Greedy mismatch: got={got_toks} vs ref={ref_toks}"
        finally:
            kv.close()


def test_elastic_kv_auto_configure():
    """Verify ElasticKVCache.auto_configure sizes resident_layers cleanly and enables fused decode."""
    _require_cuda()
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from elastic_pin.kv_cache import ElasticKVCache

    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        max_position_embeddings=512,
    )
    model = Qwen2ForCausalLM(cfg).to(device="cuda:0", dtype=torch.float16).eval()
    kv = ElasticKVCache.auto_configure(
        model, max_seq_len=256, kv_quant="int8", fused_decode=True, enable_bg_daemon=False
    )
    try:
        assert kv.kv_quant == "int8"
        assert kv.fused_decode is True
        assert kv.resident_layers == 4
        assert model.config._attn_implementation == "elastic_int8"
    finally:
        kv.close()


def test_elastic_kv_int8_fused_odd_offloaded_layers():
    """Regression test: odd offloaded layer count must not clobber last layer's slot on wrap-around."""
    _require_cuda()
    import torch.nn.functional as F
    from elastic_pin.kv_cache import ElasticKVCache, _FusedInt8KVHandle, _unpack_kv_int8

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    # 4 layers with resident_layers=1 -> 3 offloaded layers (odd!): layer 3 (pos=2, slot=0) wraps to layer 1 (pos=0, slot=0)
    num_layers, res_layers = 4, 1
    B, H, D = 1, 8, 128
    prefill_len = 512
    scale = D ** -0.5

    kv = ElasticKVCache(
        num_layers=num_layers,
        max_seq_len=prefill_len + 16,
        resident_layers=res_layers,
        kv_quant="int8",
        fused_decode=True,
        gpu_chunk_tokens=prefill_len + 16,
        enable_bg_daemon=False,
    )
    try:
        # Prefill all 4 layers with distinct distributions per layer
        for l in range(num_layers):
            k = torch.randn((B, H, prefill_len, D), dtype=torch.float16, device=device) + float(l + 1) * 0.5
            v = torch.randn((B, H, prefill_len, D), dtype=torch.float16, device=device) - float(l + 1) * 0.5
            kv.update(k, v, l)

        # Decode 3 tokens and verify EVERY layer (especially last layer 3) matches unpacked SDPA
        for _ in range(3):
            for l in range(num_layers):
                q = torch.randn((B, H, 1, D), dtype=torch.float16, device=device)
                k1 = torch.randn((B, H, 1, D), dtype=torch.float16, device=device) + float(l + 1) * 0.5
                v1 = torch.randn((B, H, 1, D), dtype=torch.float16, device=device) - float(l + 1) * 0.5
                handle, _ = kv.update(k1, v1, l)
                assert isinstance(handle, _FusedInt8KVHandle)
                out_fused = handle.cache._run_fused_int8_decode(q, handle.kv_u8, handle.seq_len, scale, slot=None)
                tmp = torch.empty((2, B, H, handle.seq_len, D), dtype=torch.float16, device=device)
                _unpack_kv_int8(
                    handle.kv_u8[:handle.seq_len], tmp, B, H, D,
                    handle.cache._kv_scales_off_bytes, handle.cache._token_bytes, dst_offset=0,
                )
                out_ref = F.scaled_dot_product_attention(q, tmp[0], tmp[1], scale=scale).transpose(1, 2)
                handle.mark_consumed()
                handle._consumed = True
                max_diff = (out_fused.float() - out_ref.float()).abs().max().item()
                assert max_diff < 5e-3, f"Layer {l} slot clobbered! max_diff={max_diff:.5f}"
    finally:
        kv.close()


@pytest.mark.parametrize("group_size", [64, 32])
@pytest.mark.parametrize("resident_layers", [0, 2, 4])
def test_int4_kv_cache_fused_decode_and_roundtrip(group_size: int, resident_layers: int):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from elastic_pin.kv_cache import ElasticKVCache, _FusedInt8KVHandle, elastic_int8_attention_forward

    torch.manual_seed(123)
    B, Hq, Hkv, D = 1, 8, 4, 128
    n_layers = 4
    prefill_len = 256
    decode_steps = 4
    scale = 1.0 / (D ** 0.5)

    class _DummyMod:
        training = False

    kv = ElasticKVCache(
        num_layers=n_layers,
        max_seq_len=512,
        resident_layers=resident_layers,
        kv_quant="int4",
        kv_group_size=group_size,
        fused_decode=True,
        gpu_chunk_tokens=128,
        enable_bg_daemon=False,
    )
    try:
        for chunk in range(2):
            for l in range(n_layers):
                k = torch.randn((B, Hkv, 128, D), dtype=torch.float16, device="cuda")
                v = torch.randn((B, Hkv, 128, D), dtype=torch.float16, device="cuda")
                k_out, v_out = kv.update(k, v, l)
                assert k_out.shape == (B, Hkv, (chunk + 1) * 128, D)
                assert v_out.shape == k_out.shape

        for step in range(decode_steps):
            for l in range(n_layers):
                q = torch.randn((B, Hq, 1, D), dtype=torch.float16, device="cuda")
                k1 = torch.randn((B, Hkv, 1, D), dtype=torch.float16, device="cuda")
                v1 = torch.randn((B, Hkv, 1, D), dtype=torch.float16, device="cuda")
                handle, v_none = kv.update(k1, v1, l)
                assert isinstance(handle, _FusedInt8KVHandle)
                assert v_none is None
                out, _ = elastic_int8_attention_forward(_DummyMod(), q, handle, None, None, scaling=scale)
                assert out.shape == (B, 1, Hq, D)

                k_all, v_all = kv.get_layer_kv(l)
                assert k_all.shape == (B, Hkv, prefill_len + step + 1, D)
                k_rep = k_all.repeat_interleave(Hq // Hkv, dim=1)
                v_rep = v_all.repeat_interleave(Hq // Hkv, dim=1)
                ref = torch.nn.functional.scaled_dot_product_attention(q, k_rep, v_rep, scale=scale)
                ref = ref.transpose(1, 2)
                max_diff = float((out - ref).abs().max())
                assert max_diff < 5e-3, f"INT4 fused mismatch at L{l} step {step}: {max_diff}"

        st = kv.stats()
        assert st["kv_quant"] == "int4"
        assert st["kv_group_size"] == group_size
        assert st["fused_decode_calls"] == n_layers * decode_steps
        assert kv._token_bytes < 2 * B * Hkv * D
    finally:
        kv.close()


def test_int4_auto_configure_sizing():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from types import SimpleNamespace
    from elastic_pin.kv_cache import ElasticKVCache

    cfg = SimpleNamespace(num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=16, hidden_size=2048)
    model = SimpleNamespace(config=cfg)
    kv4 = ElasticKVCache.auto_configure(
        model, max_seq_len=32768, kv_quant="int4", kv_group_size=64, fused_decode=True, headroom_mb=150.0, enable_bg_daemon=False
    )
    kv8 = ElasticKVCache.auto_configure(
        model, max_seq_len=32768, kv_quant="int8", fused_decode=True, headroom_mb=150.0, enable_bg_daemon=False
    )
    try:
        assert kv4.kv_quant == "int4"
        assert kv4.fused_decode is True
        assert kv4.resident_layers >= kv8.resident_layers
    finally:
        kv4.close()
        kv8.close()


@pytest.mark.parametrize("kv_quant", ["int4", "int8", "none"])
@pytest.mark.parametrize("backend", ["elastic_pin", "cpu_pageable"])
def test_promote_resident_layers_partial_and_full(kv_quant: str, backend: str):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from elastic_pin.kv_cache import ElasticKVCache, _FusedInt8KVHandle, elastic_int8_attention_forward

    torch.manual_seed(77)
    B, Hq, Hkv, D = 1, 8, 4, 128
    n_layers = 6
    scale = 1.0 / (D ** 0.5)

    class _DummyMod:
        training = False

    kv = ElasticKVCache(
        num_layers=n_layers,
        max_seq_len=384,
        resident_layers=1,
        backend=backend,
        kv_quant=kv_quant,
        kv_group_size=64,
        fused_decode=(kv_quant in ("int4", "int8")),
        gpu_chunk_tokens=128,
        enable_bg_daemon=False,
    )
    try:
        # Prefill 256 tokens across 6 layers (1 resident, 5 offloaded)
        ref_kv = []
        for l in range(n_layers):
            k = torch.randn((B, Hkv, 256, D), dtype=torch.float16, device="cuda")
            v = torch.randn((B, Hkv, 256, D), dtype=torch.float16, device="cuda")
            kv.update(k, v, l)
            ref_kv.append(kv.get_layer_kv(l))

        # Partial promotion: 1 -> 3 resident (3 remain offloaded, host offsets must remain valid!)
        p1 = kv.promote_resident_layers(max_layers=2, headroom_mb=50.0)
        assert p1 == 2
        assert kv.resident_layers == 3
        assert kv._offloaded_layer_ids == [3, 4, 5]

        # Decode 1 step across mixed resident + offloaded layers & verify exact match
        for l in range(n_layers):
            k0, v0 = kv.get_layer_kv(l)
            assert torch.equal(k0, ref_kv[l][0])
            assert torch.equal(v0, ref_kv[l][1])

            q = torch.randn((B, Hq, 1, D), dtype=torch.float16, device="cuda")
            k1 = torch.randn((B, Hkv, 1, D), dtype=torch.float16, device="cuda")
            v1 = torch.randn((B, Hkv, 1, D), dtype=torch.float16, device="cuda")
            res_k, res_v = kv.update(k1, v1, l)
            if isinstance(res_k, _FusedInt8KVHandle):
                out, _ = elastic_int8_attention_forward(_DummyMod(), q, res_k, None, None, scaling=scale)
                k_all, v_all = kv.get_layer_kv(l)
                ref = torch.nn.functional.scaled_dot_product_attention(
                    q, k_all.repeat_interleave(Hq // Hkv, dim=1), v_all.repeat_interleave(Hq // Hkv, dim=1), scale=scale
                ).transpose(1, 2)
                assert float((out - ref).abs().max()) < 5e-3
            else:
                assert res_k.shape == (B, Hkv, 257, D)

        # Full promotion: 3 -> 6 resident (0 offloaded, raw_slots freed)
        p2 = kv.promote_resident_layers(headroom_mb=50.0)
        assert p2 == 3
        assert kv.resident_layers == n_layers
        assert kv._offloaded_layer_ids == []
        assert kv._raw_slots == [None, None]

        # Decode another step with 100% resident layers
        for l in range(n_layers):
            q = torch.randn((B, Hq, 1, D), dtype=torch.float16, device="cuda")
            k1 = torch.randn((B, Hkv, 1, D), dtype=torch.float16, device="cuda")
            v1 = torch.randn((B, Hkv, 1, D), dtype=torch.float16, device="cuda")
            res_k, res_v = kv.update(k1, v1, l)
            if isinstance(res_k, _FusedInt8KVHandle):
                out, _ = elastic_int8_attention_forward(_DummyMod(), q, res_k, None, None, scaling=scale)
                assert out.shape == (B, 1, Hq, D)
            assert kv.layers[l]._seq_len == 258
    finally:
        kv.close()


def test_moe_resize_vram_slots_and_rebalance(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from elastic_pin import ElasticKVCache, MoEExpertSlabCache, pack_moe_experts_from_tensors, rebalance_moe_kv

    torch.manual_seed(99)
    L, E, H, I = 2, 16, 256, 512
    expert_iter = [
        (
            l,
            e,
            torch.randn((2 * I, H), dtype=torch.float16),
            torch.randn((H, I), dtype=torch.float16),
        )
        for l in range(L)
        for e in range(E)
    ]
    bin_path, manifest = pack_moe_experts_from_tensors(
        expert_iter,
        num_layers=L,
        num_experts=E,
        hidden_dim=H,
        intermediate_dim=I,
        dtype=torch.float16,
        out_path=tmp_path / "tiny_moe.epmoe",
        quant="nf4",
        group_size=64,
        slab_align_bytes=4096,
    )
    moe = MoEExpertSlabCache(bin_path, manifest, num_vram_slots=24, enable_bg_daemon=False, enable_cpu_fallback=False)
    kv = ElasticKVCache(num_layers=4, max_seq_len=256, resident_layers=0, kv_quant="int4", fused_decode=True, enable_bg_daemon=False)
    try:
        # Touch a few experts so LFU frequencies are populated
        x = torch.randn((1, H), dtype=torch.float16, device="cuda")
        top_idx = torch.tensor([[0, 1, 2, 3]], dtype=torch.long, device="cuda")
        top_wt = torch.tensor([[0.25, 0.25, 0.25, 0.25]], dtype=torch.float16, device="cuda")
        for _ in range(5):
            y_before = moe.forward_layer_experts(layer_idx=0, hidden_states=x, top_k_index=top_idx, top_k_weights=top_wt, act_fn=torch.nn.functional.silu)
        hot_key = (0, 0)
        assert hot_key in moe._key_to_slot

        # Shrink MoE slots 24 -> 12 and verify hot experts stay cached & outputs match identically
        new_n = moe.resize_vram_slots(12, preserve_hot=True)
        assert new_n == 12
        assert moe.num_vram_slots == 12
        assert hot_key in moe._key_to_slot
        y_after = moe.forward_layer_experts(layer_idx=0, hidden_states=x, top_k_index=top_idx, top_k_weights=top_wt, act_fn=torch.nn.functional.silu)
        assert float((y_before - y_after).abs().max()) < 1e-3

        # Test rebalance_moe_kv coordination
        for l in range(4):
            kv.update(
                torch.randn((1, 4, 128, 128), dtype=torch.float16, device="cuda"),
                torch.randn((1, 4, 128, 128), dtype=torch.float16, device="cuda"),
                l,
            )
        info = rebalance_moe_kv(moe, kv, min_moe_slots=8, headroom_mb=50.0)
        assert info["after_resident"] == 4
        assert info["promoted_layers"] == 4
    finally:
        kv.close()
        moe.close()


def test_m3_resident_sparse_and_needle_recall():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from elastic_pin.kv_cache import ElasticKVCache, _FusedInt8KVHandle, elastic_int8_attention_forward

    torch.manual_seed(123)
    B, Hq, Hkv, S, D = 1, 8, 4, 1024, 128
    scale = 1.0 / (D ** 0.5)

    class _DummyMod:
        training = False

    kv = ElasticKVCache(
        num_layers=2,
        max_seq_len=1280,
        resident_layers=2,
        kv_quant="int4",
        kv_group_size=64,
        fused_decode=True,
        sparse_decode=True,
        kv_page_size=32,
        sparse_top_k_pages=8,
        sparse_sink_pages=1,
        sparse_recent_pages=2,
        sparse_min_seq_len=256,
        enable_bg_daemon=False,
    )
    try:
        k = torch.randn((B, Hkv, S, D), dtype=torch.float16, device="cuda") * 0.2
        v = torch.randn((B, Hkv, S, D), dtype=torch.float16, device="cuda") * 0.1
        # Plant a strong needle key+value far outside sink (0..31) and recent (960..1023)
        needle_pos = 420
        needle_dir = torch.nn.functional.normalize(torch.randn((D,), dtype=torch.float16, device="cuda"), dim=0)
        needle_val = torch.randn((D,), dtype=torch.float16, device="cuda") * 5.0
        k[0, 1, needle_pos] = needle_dir * 8.0
        v[0, 1, needle_pos] = needle_val

        for l in range(2):
            kv.update(k, v, l)

        # Decode query aligned with planted needle on KV head 1 (Q heads 2, 3)
        q = torch.randn((B, Hq, 1, D), dtype=torch.float16, device="cuda") * 0.1
        q[0, 2, 0] = needle_dir * 4.0
        k1 = torch.randn((B, Hkv, 1, D), dtype=torch.float16, device="cuda") * 0.2
        v1 = torch.randn((B, Hkv, 1, D), dtype=torch.float16, device="cuda") * 0.1
        h0, _ = kv.update(k1, v1, 0)
        assert isinstance(h0, _FusedInt8KVHandle) and not h0.is_sparse_offload
        out_sp, _ = elastic_int8_attention_forward(_DummyMod(), q, h0, None, None, scaling=scale)
        assert kv.sparse_decode_calls == 1

        # Compare against exact dense INT4 reference on the planted head
        k_all, v_all = kv.get_layer_kv(0)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q,
            k_all.repeat_interleave(Hq // Hkv, dim=1),
            v_all.repeat_interleave(Hq // Hkv, dim=1),
            scale=scale,
        ).transpose(1, 2)
        cos = torch.nn.functional.cosine_similarity(out_sp[0, 0, 2].float().unsqueeze(0), ref[0, 0, 2].float().unsqueeze(0)).item()
        assert cos > 0.999, f"Needle retrieval cosine too low: {cos}"

        # With top_k_pages >= num_pages (33), sparse path falls back cleanly to dense exact
        kv.sparse_top_k_pages = 64
        prev_sp = kv.sparse_decode_calls
        out_all, _ = elastic_int8_attention_forward(_DummyMod(), q, h0, None, None, scaling=scale)
        assert kv.sparse_decode_calls == prev_sp
        assert float((out_all - ref).abs().max()) < 5e-3
    finally:
        kv.close()


@pytest.mark.parametrize("backend", ["elastic_pin", "cpu_pageable"])
def test_m3_offloaded_sparse_page_fetch_and_dynamic_enable(backend: str):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from elastic_pin.kv_cache import ElasticKVCache, _FusedInt8KVHandle, elastic_int8_attention_forward

    torch.manual_seed(321)
    B, Hq, Hkv, S, D = 1, 8, 4, 1024, 128
    scale = 1.0 / (D ** 0.5)

    class _DummyMod:
        training = False

    # Start dense (sparse_decode=False), then dynamically enable post-prefill
    kv = ElasticKVCache(
        num_layers=3,
        max_seq_len=1280,
        resident_layers=1,
        backend=backend,
        kv_quant="int4",
        kv_group_size=64,
        fused_decode=True,
        enable_bg_daemon=False,
    )
    try:
        k = torch.randn((B, Hkv, S, D), dtype=torch.float16, device="cuda") * 0.2
        v = torch.randn((B, Hkv, S, D), dtype=torch.float16, device="cuda") * 0.1
        needle_pos = 515
        needle_dir = torch.nn.functional.normalize(torch.randn((D,), dtype=torch.float16, device="cuda"), dim=0)
        needle_val = torch.randn((D,), dtype=torch.float16, device="cuda") * 6.0
        k[0, 3, needle_pos] = needle_dir * 8.0
        v[0, 3, needle_pos] = needle_val

        for l in range(3):
            kv.update(k, v, l)

        built = kv.enable_sparse_decode(
            page_size=32, top_k_pages=8, sink_pages=1, recent_pages=2, min_seq_len=256, offload_fetch=True
        )
        assert built == 3

        kv.h2d_bytes = 0
        q = torch.randn((B, Hq, 1, D), dtype=torch.float16, device="cuda") * 0.1
        q[0, 6, 0] = needle_dir * 4.0
        for l in range(3):
            k1 = torch.randn((B, Hkv, 1, D), dtype=torch.float16, device="cuda") * 0.2
            v1 = torch.randn((B, Hkv, 1, D), dtype=torch.float16, device="cuda") * 0.1
            h, _ = kv.update(k1, v1, l)
            assert isinstance(h, _FusedInt8KVHandle)
            if l >= 1:
                assert h.is_sparse_offload
            out_sp, _ = elastic_int8_attention_forward(_DummyMod(), q, h, None, None, scaling=scale)
            k_all, v_all = kv.get_layer_kv(l)
            ref = torch.nn.functional.scaled_dot_product_attention(
                q,
                k_all.repeat_interleave(Hq // Hkv, dim=1),
                v_all.repeat_interleave(Hq // Hkv, dim=1),
                scale=scale,
            ).transpose(1, 2)
            cos = torch.nn.functional.cosine_similarity(out_sp[0, 0, 6].float().unsqueeze(0), ref[0, 0, 6].float().unsqueeze(0)).item()
            assert cos > 0.998, f"layer={l} backend={backend} needle cosine too low: {cos}"

        st = kv.stats()
        assert st["sparse_offload_fetches"] == 2
        # Fetched 8/32 = 25% of pages per offloaded layer!
        assert st["sparse_offload_avg_pages_ratio"] <= 0.30
        assert kv.h2d_bytes < 2 * S * kv._token_bytes * 0.35
    finally:
        kv.close()
