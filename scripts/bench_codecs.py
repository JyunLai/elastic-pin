#!/usr/bin/env python3
"""Unified multi-codec benchmark (Dense FP16 / NF4 / AWQ) for libelasticpin v0.6.0."""

import argparse
import csv
import gc
import hashlib
from pathlib import Path

import torch

from elastic_pin.engine import ElasticModelEngine

DEFAULT_PROMPT = (
    "Explain how PCIe pinned memory reduces CPU-to-GPU transfer overhead in 3 bullet points."
)

CSV_FIELDS = [
    "model",
    "codec",
    "display_dtype",
    "config",
    "backend",
    "policy",
    "resident_layers",
    "streamed_layers",
    "arena_gib",
    "compression_ratio",
    "load_sec",
    "generated_tokens",
    "elapsed_sec",
    "tokens_per_sec",
    "streamed_gb",
    "eff_h2d_gbps",
    "peak_vram_mb",
    "hit_rate_pct",
    "cache_hits",
    "demand_pins",
    "bg_reclaims",
    "bg_fadvise_slabs",
    "dma_leases",
    "pinned_mb",
    "mem_avail_mb",
    "sha8",
]


def run_one(
    model: str,
    dtype: str,
    resident_layers: str,
    warmup_tokens: int,
    max_tokens: int,
    prompt: str,
    show_text: bool,
) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    eng = ElasticModelEngine(
        model_id=model,
        dtype=dtype,
        resident_layers=resident_layers,
    )
    if warmup_tokens > 0:
        _ = eng.generate(prompt, max_new_tokens=warmup_tokens)
        torch.cuda.reset_peak_memory_stats()

    res = eng.generate(prompt, max_new_tokens=max_tokens)
    sha8 = hashlib.sha256(res["response"].encode("utf-8")).hexdigest()[:8]

    arena_gib = eng.manifest["total_arena_bytes"] / (1024.0 ** 3)
    cr = float(eng.manifest.get("compression_ratio", 1.0))
    streamed_per_pass = sum(
        int(eng.manifest["layers"][lidx]["nbytes"]) for lidx in eng.offloaded_layer_ids
    )
    streamed_gb = (streamed_per_pass * res["generated_tokens"]) / 1e9
    eff_gbps = streamed_gb / max(res["elapsed_sec"], 1e-6)

    pd = res.get("pool_delta", {})
    hits = int(pd.get("cache_hits", 0))
    dpins = int(pd.get("demand_pins", 0))
    hit_rate = (100.0 * hits / max(hits + dpins, 1)) if (hits + dpins) > 0 else 100.0

    row = {
        "model": model,
        "codec": eng.codec.format_name,
        "display_dtype": eng.codec.display_name,
        "config": str(resident_layers),
        "backend": eng.backend,
        "policy": eng.eviction_policy,
        "resident_layers": eng.num_resident_layers,
        "streamed_layers": len(eng.offloaded_layer_ids),
        "arena_gib": round(arena_gib, 3),
        "compression_ratio": round(cr, 3),
        "load_sec": round(eng.load_seconds, 2),
        "generated_tokens": res["generated_tokens"],
        "elapsed_sec": round(res["elapsed_sec"], 3),
        "tokens_per_sec": round(res["tokens_per_sec"], 3),
        "streamed_gb": round(streamed_gb, 2),
        "eff_h2d_gbps": round(eff_gbps, 2),
        "peak_vram_mb": round(res["peak_vram_mb"], 1),
        "hit_rate_pct": round(hit_rate, 2),
        "cache_hits": hits,
        "demand_pins": dpins,
        "bg_reclaims": int(pd.get("bg_reclaims", 0)),
        "bg_fadvise_slabs": int(pd.get("bg_fadvise_slabs", 0)),
        "dma_leases": int(pd.get("dma_leases", 0)),
        "pinned_mb": round(float(pd.get("pinned_mb", 0.0)), 1),
        "mem_avail_mb": round(float(res["host_ram"]["mem_avail_mb"]), 1),
        "sha8": sha8,
    }

    short_model = model.split("/")[-1]
    print(
        f"[V0.6 BENCH] {short_model} | codec={row['display_dtype']:<10} | cfg={row['config']:<4} | "
        f"{row['resident_layers']}R+{row['streamed_layers']}S | arena={row['arena_gib']:.2f} GiB ({row['compression_ratio']:.2f}x) | "
        f"load={row['load_sec']:.1f}s | time={row['elapsed_sec']:.2f}s | speed={row['tokens_per_sec']:.2f} tok/s | "
        f"H2D={row['eff_h2d_gbps']:.2f} GB/s | VRAM={row['peak_vram_mb']:.0f} MiB | hit={row['hit_rate_pct']:.2f}% | sha={sha8}"
    )
    if show_text:
        print(f"             [text] {res['response'][:160]!r}")

    eng.close()
    del eng
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--resident-layers", default="auto")
    ap.add_argument("--warmup-tokens", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--show-text", action="store_true")
    args = ap.parse_args()

    row = run_one(
        model=args.model,
        dtype=args.dtype,
        resident_layers=args.resident_layers,
        warmup_tokens=args.warmup_tokens,
        max_tokens=args.max_tokens,
        prompt=args.prompt,
        show_text=args.show_text,
    )

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        write_header = (not args.append) or (not args.csv.exists())
        mode = "a" if args.append else "w"
        with args.csv.open(mode, newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_header:
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    main()
