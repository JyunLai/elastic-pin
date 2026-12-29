#!/usr/bin/env python3
"""Long-context (4K-32K) ElasticKVCache benchmark on Qwen2.5-7B-Instruct-AWQ (6 GiB VRAM)."""

import argparse
import csv
import gc
import time
from pathlib import Path

import torch

from elastic_pin import ElasticKVCache, load_elastic_model
from elastic_pin.engine import _malloc_trim, get_host_ram_telemetry

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
NEEDLE_CODE = "COBALT-7914-ZEPHYR"

CSV_FIELDS = [
    "kv_mode",
    "target_ctx",
    "prompt_tokens",
    "gen_tokens",
    "status",
    "needle_pass",
    "prefill_sec",
    "decode_sec",
    "total_sec",
    "decode_tok_s",
    "prefill_tok_s",
    "peak_vram_mb",
    "kv_active_mb",
    "kv_gpu_workspace_mb",
    "kv_h2d_mb",
    "kv_d2h_mb",
    "kv_prefetch_hit_pct",
    "kv_pinned_mb",
    "kv_reclaimed_slabs",
    "host_rss_mb",
    "host_rss_active_mb",
    "mem_avail_mb",
]


def build_needle_prompt(tokenizer, target_tokens: int) -> str:
    """Build a deterministic Needle-in-a-Haystack prompt of ~target_tokens."""
    header = (
        "You are analyzing a long system telemetry archive. Read carefully and answer the final question "
        "using ONLY the exact verification code found in the archive.\n\n"
    )
    needle = (
        f"\n[CRITICAL ARCHIVE ENTRY #4042] The verified launch authorization code for Sector 9 is "
        f"{NEEDLE_CODE}. Remember this exact code.\n\n"
    )
    question = (
        "\n\nQuestion: What is the exact verified launch authorization code for Sector 9 mentioned in the archive? "
        "Reply with the code and a short confirmation sentence."
    )
    filler_para = (
        "System log heartbeat: thermal sensors nominal across compute racks 01 through 16; "
        "storage pool scrubbing completed without parity errors; PCIe link speed negotiated at Gen3 x16; "
        "scheduler latency within nominal 99th-percentile bounds; background telemetry flushed to ring buffer.\n"
    )

    base_ids = tokenizer.encode(header + needle + question, add_special_tokens=False)
    para_ids = tokenizer.encode(filler_para, add_special_tokens=False)
    rem = max(0, target_tokens - len(base_ids) - 32)
    n_paras = max(1, rem // max(len(para_ids), 1))
    before = n_paras // 2
    after = n_paras - before

    return header + (filler_para * before) + needle + (filler_para * after) + question


def run_single(args: argparse.Namespace) -> dict:
    engine = load_elastic_model(
        args.model,
        dtype=args.dtype,
        backend="elastic_pin",
        resident_layers=args.resident_layers,
        vram_headroom_mb=args.vram_headroom_mb,
        enable_bg_daemon=True,
    )
    try:
        prompt = build_needle_prompt(engine.tokenizer, args.context_len)
        torch.cuda.synchronize(engine.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(engine.device)

        row = {
            "kv_mode": args.kv_mode,
            "target_ctx": args.context_len,
            "prompt_tokens": 0,
            "gen_tokens": 0,
            "status": "OK",
            "needle_pass": False,
            "prefill_sec": 0.0,
            "decode_sec": 0.0,
            "total_sec": 0.0,
            "decode_tok_s": 0.0,
            "prefill_tok_s": 0.0,
            "peak_vram_mb": 0.0,
            "kv_active_mb": 0.0,
            "kv_gpu_workspace_mb": 0.0,
            "kv_h2d_mb": 0.0,
            "kv_d2h_mb": 0.0,
            "kv_prefetch_hit_pct": 0.0,
            "kv_pinned_mb": 0.0,
            "kv_reclaimed_slabs": 0,
            "host_rss_mb": 0.0,
            "host_rss_active_mb": 0.0,
            "mem_avail_mb": 0.0,
        }

        try:
            res = engine.generate(
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                chat_template=True,
                kv_cache=args.kv_mode,
                kv_max_seq_len=max(args.context_len + args.max_new_tokens + 512, 4096),
                kv_resident_layers=args.kv_resident_layers,
                kv_gpu_chunk_tokens=args.kv_gpu_chunk_tokens,
                prefill_chunk_size=args.prefill_chunk_size,
            )
            kv_st = res.get("kv_cache_stats", {})
            kv_pool = kv_st.get("pool", {})
            ram = res.get("host_ram", get_host_ram_telemetry())
            ram_act = res.get("host_ram_active", ram)
            needle_ok = NEEDLE_CODE in res["response"]

            # Estimate active KV bytes for GPU DynamicCache mode as well (28L * 2 * 4H * 128D * 2B = 56 KiB/tok)
            if kv_st:
                kv_active_mb = float(kv_st.get("kv_active_mb", 0.0))
                kv_ws_mb = float(kv_st.get("gpu_workspace_mb", 0.0))
            else:
                cfg = engine.model.config
                n_l = int(cfg.num_hidden_layers)
                n_kv = int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads))
                h_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
                total_tok = res["prompt_tokens"] + res["generated_tokens"]
                kv_active_mb = (n_l * 2 * n_kv * h_dim * 2 * total_tok) / (1024.0 ** 2)
                kv_ws_mb = kv_active_mb

            row.update({
                "prompt_tokens": res["prompt_tokens"],
                "gen_tokens": res["generated_tokens"],
                "status": "OK",
                "needle_pass": needle_ok,
                "prefill_sec": round(res["prefill_sec"], 2),
                "decode_sec": round(res["decode_sec"], 2),
                "total_sec": round(res["elapsed_sec"], 2),
                "decode_tok_s": round(res["decode_tokens_per_sec"], 2),
                "prefill_tok_s": round(res["prompt_tokens"] / max(res["prefill_sec"], 1e-6), 1),
                "peak_vram_mb": round(res["peak_vram_mb"], 1),
                "kv_active_mb": round(kv_active_mb, 1),
                "kv_gpu_workspace_mb": round(kv_ws_mb, 1),
                "kv_h2d_mb": round(float(kv_st.get("h2d_mb", 0.0)), 1),
                "kv_d2h_mb": round(float(kv_st.get("d2h_mb", 0.0)), 1),
                "kv_prefetch_hit_pct": round(float(kv_st.get("prefetch_hit_rate_pct", 0.0)), 2),
                "kv_pinned_mb": round(float(kv_pool.get("pinned_mb", 0.0)), 1),
                "kv_reclaimed_slabs": int(kv_pool.get("reclaimed_slabs", 0)),
                "host_rss_mb": round(float(ram.get("rss_mb", 0.0)), 1),
                "host_rss_active_mb": round(float(ram_act.get("rss_mb", 0.0)), 1),
                "mem_avail_mb": round(float(ram.get("mem_avail_mb", 0.0)), 1),
            })
            snippet = res["response"].replace("\n", " ")[:120]
            print(
                f"[V0.8 KV] mode={row['kv_mode']:<12} | ctx={row['prompt_tokens']:5d} (+{row['gen_tokens']:2d}) | "
                f"OK | needle={'PASS' if needle_ok else 'FAIL'} | "
                f"prefill={row['prefill_sec']:5.1f}s ({row['prefill_tok_s']:5.1f} tok/s) | "
                f"decode={row['decode_tok_s']:5.2f} tok/s | "
                f"VRAM={row['peak_vram_mb']:6.1f} MiB (KV_act={row['kv_active_mb']:.0f}, KV_gpu={row['kv_gpu_workspace_mb']:.0f}) | "
                f"pref_hit={row['kv_prefetch_hit_pct']:.1f}% | RSS={row['host_rss_mb']:.0f} MiB | "
                f"reply={snippet!r}",
                flush=True,
            )
        except torch.OutOfMemoryError as e:
            ram = get_host_ram_telemetry()
            row["status"] = "OOM"
            row["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(engine.device) / (1024.0 ** 2), 1)
            row["host_rss_mb"] = round(float(ram.get("rss_mb", 0.0)), 1)
            row["mem_avail_mb"] = round(float(ram.get("mem_avail_mb", 0.0)), 1)
            print(
                f"[V0.8 KV] mode={row['kv_mode']:<12} | target={args.context_len:5d} | "
                f"OOM (peak_vram={row['peak_vram_mb']:.1f} MiB) | {str(e).splitlines()[0]}",
                flush=True,
            )
            torch.cuda.empty_cache()

        if args.csv is not None:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            write_header = (not args.append) or (not args.csv.exists())
            with args.csv.open("a" if args.append else "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                if write_header:
                    w.writeheader()
                w.writerow(row)
        return row
    finally:
        engine.close()
        gc.collect()
        _malloc_trim()
        torch.cuda.empty_cache()




def run_force_pageout(args: argparse.Namespace) -> None:
    """Reproducible real-LLM MADV_PAGEOUT lossless reclaim check."""
    engine = load_elastic_model(
        args.model,
        dtype=args.dtype,
        backend="elastic_pin",
        resident_layers=args.resident_layers,
        vram_headroom_mb=args.vram_headroom_mb,
        enable_bg_daemon=True,
    )
    try:
        prompt = build_needle_prompt(engine.tokenizer, args.context_len)
        text = engine.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        input_ids = engine.tokenizer(text, return_tensors="pt")["input_ids"].to(engine.device)
        prompt_tokens = int(input_ids.shape[1])

        with ElasticKVCache(
            config=engine.model.config,
            max_seq_len=max(args.context_len + args.max_new_tokens + 512, 4096),
            resident_layers=args.kv_resident_layers,
            backend="elastic_pin",
            gpu_chunk_tokens=args.kv_gpu_chunk_tokens,
            min_pinned_slabs=0,
            enable_bg_daemon=False,
        ) as kv:
            with torch.inference_mode():
                for start in range(0, prompt_tokens - 1, args.prefill_chunk_size):
                    end = min(start + args.prefill_chunk_size, prompt_tokens - 1)
                    engine.model(
                        input_ids=input_ids[:, start:end],
                        cache_position=torch.arange(start, end, device=engine.device),
                        cache=kv,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                rss_before = get_host_ram_telemetry()["rss_mb"]
                pinned_before = kv.pool_stats().pinned_slabs

                reclaimed = kv.reclaim_now()
                rss_after_reclaim = get_host_ram_telemetry()["rss_mb"]
                pinned_after_reclaim = kv.pool_stats().pinned_slabs

                out_ids = engine.model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    cache=kv,
                    pad_token_id=engine.tokenizer.pad_token_id,
                )
                st = kv.stats()
                rss_post_decode = get_host_ram_telemetry()["rss_mb"]

        reply = engine.tokenizer.decode(out_ids[0][prompt_tokens:], skip_special_tokens=True)
        ok = NEEDLE_CODE in reply
        print(
            f"[V0.8 MADV_PAGEOUT] ctx={prompt_tokens} | needle={'PASS' if ok else 'FAIL'} | "
            f"reclaimed={reclaimed}/{pinned_before} slabs (after={pinned_after_reclaim}) | "
            f"RSS: {rss_before:.0f} -> {rss_after_reclaim:.0f} ({rss_after_reclaim - rss_before:+.0f} MiB) -> {rss_post_decode:.0f} MiB | "
            f"demand_pins={st['pool']['demand_pins']} | reply={reply.replace(chr(10), ' ')[:100]!r}",
            flush=True,
        )
    finally:
        engine.close()
        gc.collect()
        _malloc_trim()
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dtype", default="awq")
    ap.add_argument("--kv-mode", choices=["gpu", "cpu_pageable", "elastic_pin"], required=True)
    ap.add_argument("--context-len", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--resident-layers", default="auto")
    ap.add_argument("--vram-headroom-mb", type=float, default=1400.0)
    ap.add_argument("--kv-resident-layers", type=int, default=0)
    ap.add_argument("--kv-gpu-chunk-tokens", type=int, default=2048)
    ap.add_argument("--prefill-chunk-size", type=int, default=1024)
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--append", action="store_true")
    ap.add_argument(
        "--force-pageout",
        action="store_true",
        help="Prefill ElasticKVCache, force full MADV_PAGEOUT reclaim_now(), then decode to verify lossless reload.",
    )
    args = ap.parse_args()
    if args.force_pageout:
        run_force_pageout(args)
    else:
        run_single(args)


if __name__ == "__main__":
    main()
