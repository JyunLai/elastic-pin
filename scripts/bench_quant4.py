#!/usr/bin/env python3
"""Phase 3 (v0.5.0): NF4 4-bit streaming vs FP16 benchmark (7B & 14B)."""

import argparse
import csv
import hashlib
from pathlib import Path

import torch
from elastic_pin import ElasticModelEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark libelasticpin NF4 / FP16 offloading")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dtype", type=str, default="nf4", choices=["nf4", "fp16", "auto"])
    parser.add_argument("--resident-layers", type=str, default="auto")
    parser.add_argument("--backend", type=str, default="elastic_pin", choices=["elastic_pin", "pageable"])
    parser.add_argument("--policy", type=str, default="cyclic_min", choices=["lru", "mru", "cyclic_min"])
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--warmup-tokens", type=int, default=2)
    parser.add_argument("--prompt", type=str, default="Explain in 3 concise bullet points why PCIe pinned memory speeds up GPU LLM offloading.")
    parser.add_argument("--csv", type=str, default="results/v050_quant4_bench.csv")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--show-text", action="store_true")
    args = parser.parse_args()

    engine = ElasticModelEngine(
        model_id=args.model,
        dtype=args.dtype,
        backend=args.backend,
        resident_layers=args.resident_layers,
        eviction_policy=args.policy,
    )

    try:
        if args.warmup_tokens > 0:
            engine.generate(args.prompt, max_new_tokens=args.warmup_tokens)

        torch.cuda.reset_peak_memory_stats(engine.device)
        res = engine.generate(args.prompt, max_new_tokens=args.max_tokens)
        peak_vram_mb = torch.cuda.max_memory_allocated(engine.device) / (1024.0 * 1024.0)

        streamed_bytes_per_pass = sum(
            int(engine.manifest["layers"][i]["nbytes"]) for i in engine.offloaded_layer_ids
        )
        total_streamed_gb = (streamed_bytes_per_pass * res["generated_tokens"]) / 1e9
        eff_h2d_gbps = total_streamed_gb / max(res["elapsed_sec"], 1e-6)
        out_hash = hashlib.sha256(res["response"].encode("utf-8")).hexdigest()[:8]

        d = res.get("pool_delta", {})
        hits = d.get("cache_hits", 0)
        dpins = d.get("demand_pins", 0)
        hit_rate = (hits / max(hits + dpins, 1)) * 100.0 if (hits + dpins) > 0 else 100.0
        comp_ratio = engine.manifest.get("compression_ratio", 1.0)
        arena_gib = engine.manifest["total_arena_bytes"] / (1024.0 ** 3)

        row = {
            "model": args.model,
            "dtype": args.dtype,
            "config": args.resident_layers,
            "backend": args.backend,
            "policy": args.policy,
            "resident_layers": engine.num_resident_layers,
            "streamed_layers": len(engine.offloaded_layer_ids),
            "arena_gib": round(arena_gib, 3),
            "compression_ratio": round(comp_ratio, 3),
            "generated_tokens": res["generated_tokens"],
            "elapsed_sec": round(res["elapsed_sec"], 3),
            "tokens_per_sec": round(res["tokens_per_sec"], 3),
            "streamed_gb": round(total_streamed_gb, 2),
            "eff_h2d_gbps": round(eff_h2d_gbps, 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "hit_rate_pct": round(hit_rate, 2),
            "cache_hits": hits,
            "demand_pins": dpins,
            "bg_reclaims": d.get("bg_reclaims", 0),
            "bg_fadvise_slabs": d.get("bg_fadvise_slabs", 0),
            "dma_leases": d.get("dma_leases", 0),
            "pinned_mb": round(d.get("pinned_mb", 0.0), 1),
            "mem_avail_mb": round(res["host_ram"]["mem_avail_mb"], 1),
            "sha8": out_hash,
        }

        print(
            f"[V0.5 BENCH] {args.model.split('/')[-1]} | dtype={args.dtype:<4} | cfg={args.resident_layers:<4} | "
            f"{row['resident_layers']}R+{row['streamed_layers']}S | arena={arena_gib:.2f} GiB ({comp_ratio:.2f}x) | "
            f"time={row['elapsed_sec']:.2f}s | speed={row['tokens_per_sec']:.2f} tok/s | "
            f"streamed={row['streamed_gb']:.1f} GB ({row['eff_h2d_gbps']:.2f} GB/s) | "
            f"peak_VRAM={peak_vram_mb:.0f} MiB | sha={out_hash}"
        )
        print(
            f"             [pool] hit_rate={hit_rate:.2f}% | hits={hits} | dpins={dpins} | "
            f"reclaims={row['bg_reclaims']} | fadv={row['bg_fadvise_slabs']} | "
            f"pinned={row['pinned_mb']:.0f} MiB | MemAvail={row['mem_avail_mb']:.0f} MiB"
        )
        if args.show_text:
            preview = res["response"].replace("\n", " ")[:220]
            print(f"             [text] {preview}...")

        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = (not args.append) or (not csv_path.exists())
        with csv_path.open("a" if args.append else "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                w.writeheader()
            w.writerow(row)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
