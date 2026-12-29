"""MoE Benchmark Suite: OLMoE-1B-7B-0125-Instruct (FP16 3-Tier vs NF4 1 GB 3-Tier vs NF4 Full-Resident Eager & CUDA Graph)."""

import gc
import time
import warnings
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from elastic_pin import CUDAGraphDecoder
from elastic_pin.calibrate import calibrate_hardware
from elastic_pin.moe import load_elastic_olmoe

warnings.filterwarnings("ignore", category=FutureWarning)

MODEL_ID = "allenai/OLMoE-1B-7B-0125-Instruct"
PROMPT = (
    "Explain why Mixture-of-Experts models are efficient for LLM inference, "
    "and compare how token routing affects GPU memory bandwidth and cache locality:\n"
)
DECODE_WARMUP = 16
DECODE_MEASURE = 64


def run_config(
    name: str,
    snap_dir: str,
    tok,
    *,
    wait_warm: bool = False,
    fused_3tier: bool = True,
    use_cuda_graph: bool = False,
    **load_kwargs,
):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model, cache = load_elastic_olmoe(
        snap_dir,
        device="cuda:0",
        dtype=torch.float16,
        auto_calibrate=True,
        local_files_only=True,
        **load_kwargs,
    )
    cache._enable_fused_3tier = fused_3tier
    extra_note = ""
    if wait_warm and not cache._is_fully_preloaded:
        tw0 = time.perf_counter()
        ok = cache.wait_tier2_warm(timeout_s=30.0)
        extra_note = f" [warm={'ok' if ok else 'partial'}:{time.perf_counter() - tw0:.2f}s]"

    n_slots = cache.num_vram_slots
    inputs = tok(PROMPT, return_tensors="pt").to("cuda:0")

    if use_cuda_graph:
        tc0 = time.perf_counter()
        decoder = CUDAGraphDecoder(model, max_cache_len=256, moe_cache=cache)
        cap_ms = (time.perf_counter() - tc0) * 1000.0
        extra_note = f" [capture={cap_ms:.0f}ms]"

        # Warmup prefill + short decode
        _ = decoder.generate(inputs["input_ids"], max_new_tokens=DECODE_WARMUP + 1, sync_per_step=True)

        # Steady-state measured run (1 prefill + DECODE_MEASURE graph replays)
        cache.reset_stats()
        demand_before = cache.pool.stats().demand_pins
        res = decoder.generate(inputs["input_ids"], max_new_tokens=DECODE_MEASURE + 1, sync_per_step=True)
        ttft_ms = res.ttft_ms
        tok_s = res.tok_per_s
        ms_tok = res.decode_ms / DECODE_MEASURE
        gen_ids = res.token_ids[1:]
        decoder.close()
    else:
        # Warm Triton JIT once so TTFT reflects steady-state prefill (not JIT compile)
        if load_kwargs.get("quant", "none") == "nf4":
            with torch.no_grad():
                _ = model(input_ids=inputs["input_ids"][:, :2], use_cache=False)
            torch.cuda.synchronize()

        # 1. Prefill (TTFT)
        cache.reset_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(**inputs, use_cache=True)
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        kv = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)

        # 2. Warmup decode
        with torch.no_grad():
            for _ in range(DECODE_WARMUP):
                out = model(input_ids=next_tok, cache=kv, use_cache=True)
                kv = out.past_key_values
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()

        # 3. Steady-state measured decode
        cache.reset_stats()
        demand_before = cache.pool.stats().demand_pins
        torch.cuda.synchronize()
        t_dec = time.perf_counter()
        gen_ids = []
        with torch.no_grad():
            for _ in range(DECODE_MEASURE):
                out = model(input_ids=next_tok, cache=kv, use_cache=True)
                kv = out.past_key_values
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                gen_ids.append(next_tok.item())
        torch.cuda.synchronize()
        dec_s = time.perf_counter() - t_dec
        tok_s = DECODE_MEASURE / dec_s
        ms_tok = dec_s * 1000.0 / DECODE_MEASURE
        del kv, out

    st = cache.stats()
    demand_delta = st.pool_stats.demand_pins - demand_before
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    sample_txt = tok.decode(gen_ids[:24], skip_special_tokens=True).replace("\n", " ")

    print(
        f"| {name:36s} | slots={n_slots:4d} | {tok_s:6.2f} tok/s ({ms_tok:5.2f} ms) | "
        f"T1={st.tier1_hit_rate*100:5.1f}% | T2f={st.tier2_pinned_dma_hits:4d} | "
        f"T2b={st.tier2_blocking_dma_fallbacks:4d} | T3c={st.tier3_cpu_fallbacks:4d} | "
        f"evict={st.vram_evictions:4d} | d_pins={demand_delta:3d} | "
        f"TTFT={ttft_ms:6.1f}ms | VRAM={peak_mb:4.0f} MiB |{extra_note}"
    )
    print(f"  sample: {sample_txt!r}")

    cache.close()
    del cache, model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    calib = calibrate_hardware(0)
    snap_dir = str(Path(hf_hub_download(MODEL_ID, "config.json", local_files_only=True)).parent)
    tok = AutoTokenizer.from_pretrained(snap_dir, local_files_only=True)
    print("=" * 174)
    print(
        f"OLMoE-1B-7B-0125-Instruct on {calib.gpu_name} | "
        f"PCIe={calib.pcie_h2d_gbps:.1f} GB/s | CPU[{calib.best_cpu_dtype}]={calib.t_cpu_1tok_per_mb_ms*12:.2f} ms/12MiB | "
        f"Decode={DECODE_MEASURE} toks (after {DECODE_WARMUP} warmup)"
    )
    print("=" * 174)
    configs = [
        ("FP16 LFU Dynamic Makespan (Auto)", dict(quant="none", eviction_policy="lfu_decay")),
        ("NF4 1GB 3-Tier (Unfused Warm T2)", dict(quant="nf4", group_size=64, vram_budget_mb=1024.0, preload_if_fits=False, warm_tier2_if_fits=True, eviction_policy="lfu_decay", wait_warm=True, fused_3tier=False)),
        ("NF4 1GB 3-Tier (Fused Warm T2)", dict(quant="nf4", group_size=64, vram_budget_mb=1024.0, preload_if_fits=False, warm_tier2_if_fits=True, eviction_policy="lfu_decay", wait_warm=True, fused_3tier=True)),
        ("NF4 6GB Full-Resident (Eager Fused)", dict(quant="nf4", group_size=64, preload_if_fits=True, eviction_policy="lfu_decay")),
        ("NF4 6GB Full-Resident (CUDA Graph)", dict(quant="nf4", group_size=64, preload_if_fits=True, eviction_policy="lfu_decay", use_cuda_graph=True)),
    ]
    for name, kw in configs:
        run_config(name, snap_dir, tok, **kw)
    print("=" * 174)


if __name__ == "__main__":
    main()
