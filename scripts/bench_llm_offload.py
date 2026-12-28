#!/usr/bin/env python3
import argparse
import csv
import hashlib
from pathlib import Path

import torch
from elastic_pin import ElasticModelEngine


def main():
    parser = argparse.ArgumentParser(description="Benchmark real HuggingFace LLM offloading with libelasticpin")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--backend", choices=["elastic_pin", "pageable"], required=True)
    parser.add_argument("--policy", choices=["lru", "mru", "cyclic_min"], default="cyclic_min",
                        help="Slab eviction policy under host RAM pressure")
    parser.add_argument("--resident-layers", type=str, default="auto")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--warmup-tokens", type=int, default=2)
    parser.add_argument("--prompt", type=str,
                        default="Explain in 3 concise bullet points why PCIe pinned memory speeds up GPU LLM offloading.")
    parser.add_argument("--csv", type=str, default="results/m4_llm_offload.csv")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    engine = ElasticModelEngine(
        model_id=args.model,
        backend=args.backend,
        resident_layers=args.resident_layers,
        eviction_policy=args.policy,
    )
    try:
        if args.warmup_tokens > 0:
            engine.generate(args.prompt, max_new_tokens=args.warmup_tokens)

        torch.cuda.reset_peak_memory_stats(engine.device)
        res = engine.generate(args.prompt, max_new_tokens=args.max_tokens)

        all_layers_bytes = sum(int(lm["nbytes"]) for lm in engine.manifest["layers"])
        prefix_dot = f"{engine.layer_prefix}."
        non_layer_bytes = sum(
            p.numel() * p.element_size()
            for name, p in engine.model.named_parameters()
            if not name.startswith(prefix_dot)
        )
        model_fp16_mb = (all_layers_bytes + non_layer_bytes) / (1024.0 * 1024.0)

        streamed_bytes_per_pass = sum(
            int(engine.manifest["layers"][i]["nbytes"]) for i in engine.offloaded_layer_ids
        )
        total_streamed_gb = (streamed_bytes_per_pass * res["generated_tokens"]) / 1e9
        eff_h2d_gbps = total_streamed_gb / max(res["elapsed_sec"], 1e-6)
        out_hash = hashlib.sha256(res["response"].encode("utf-8")).hexdigest()[:8]

        d = res.get("pool_delta", {})
        cache_hits = d.get("cache_hits", 0)
        demand_pins = d.get("demand_pins", 0)
        bg_prepins = d.get("bg_prepins", 0)
        bg_swap_prepins = d.get("bg_swap_prepins", 0)
        bg_fadvise_slabs = d.get("bg_fadvise_slabs", 0)
        bg_reclaims = d.get("bg_reclaims", 0)
        dma_leases = d.get("dma_leases", 0)
        pinned_mb = d.get("pinned_mb", 0.0)
        hit_rate = (cache_hits / max(cache_hits + demand_pins, 1)) * 100.0 if args.backend == "elastic_pin" else 0.0

        print(
            f"[M4 LLM] cfg={args.resident_layers:<4} | backend={args.backend:<11} | "
            f"layers={engine.num_resident_layers:2d}R+{len(engine.offloaded_layer_ids):2d}S | "
            f"time={res['elapsed_sec']:6.2f}s | speed={res['tokens_per_sec']:5.2f} tok/s | "
            f"streamed={total_streamed_gb:6.1f} GB ({eff_h2d_gbps:4.2f} GB/s eff) | "
            f"peak_VRAM={res['peak_vram_mb']:4.0f} MiB | sha256={out_hash}"
        )
        if args.backend == "elastic_pin":
            print(
                f"         [pool] hit_rate={hit_rate:.2f}% | cache_hits={cache_hits} | "
                f"demand_pins={demand_pins} | bg_prepins={bg_prepins} (swap={bg_swap_prepins}, fadv={bg_fadvise_slabs}) | "
                f"bg_reclaims={bg_reclaims} | dma_leases={dma_leases} | pinned_now={pinned_mb:.0f} MiB | "
                f"RSS={res['host_ram']['rss_mb']:.0f} MiB | MemAvail={res['host_ram']['mem_avail_mb']:.0f} MiB"
            )

        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_hdr = (not args.append) or (not csv_path.exists())
        mode = "a" if args.append else "w"
        with open(csv_path, mode, newline="") as f:
            w = csv.writer(f)
            if write_hdr:
                w.writerow([
                    "model", "gpu_name", "vram_total_mb", "model_fp16_mb", "config", "backend",
                    "resident_layers", "streamed_layers", "streamed_mb_per_tok",
                    "generated_tokens", "elapsed_sec", "tokens_per_sec",
                    "eff_h2d_gbps", "peak_vram_mb", "output_sha8",
                    "cache_hits", "demand_pins", "bg_prepins", "bg_swap_prepins",
                    "bg_fadvise_slabs", "bg_reclaims", "dma_leases",
                ])
            w.writerow([
                args.model, engine.hw.gpu_name, f"{engine.hw.vram_total_mb:.0f}",
                f"{model_fp16_mb:.1f}", args.resident_layers, args.backend,
                engine.num_resident_layers, len(engine.offloaded_layer_ids),
                f"{streamed_bytes_per_pass / (1024**2):.1f}",
                res["generated_tokens"], f"{res['elapsed_sec']:.3f}",
                f"{res['tokens_per_sec']:.3f}", f"{eff_h2d_gbps:.3f}",
                f"{res['peak_vram_mb']:.1f}", out_hash,
                cache_hits, demand_pins, bg_prepins, bg_swap_prepins,
                bg_fadvise_slabs, bg_reclaims, dma_leases,
            ])
    finally:
        engine.close()


if __name__ == "__main__":
    main()
