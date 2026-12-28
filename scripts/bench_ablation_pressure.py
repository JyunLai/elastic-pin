#!/usr/bin/env python3
"""Phase 1 (v0.3.3): Controlled equal-watermark ablation of pressure prepin modes.

Forces an identical low host RAM cache budget (via high reclaim/safe watermarks)
across isolated subprocesses to compare:
  1. disabled      (freeze background worker under pressure)
  2. fadv_willneed (v0.3.2 default: zero-lock coalesced POSIX_FADV_WILLNEED)
  3. swap_inplace  (v0.3.1: 1-for-1 zero-net-RAM background swap pre-pin)

Records throughput, hit rate, demand_pins, bg_swap_prepins, bg_fadvise_slabs,
bg_reclaims, psi_wakeups, VmRSS, VmSwap, MemAvailable, and output sha256.
"""

import argparse
import contextlib
import csv
import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Tuple


def read_proc_status_mb() -> Tuple[float, float]:
    rss_mb = swap_mb = 0.0
    with open("/proc/self/status", "r") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss_mb = int(line.split()[1]) / 1024.0
            elif line.startswith("VmSwap:"):
                swap_mb = int(line.split()[1]) / 1024.0
    return rss_mb, swap_mb


def find_pool(engine):
    for attr in ("pool", "_pool", "slab_pool", "_slab_pool", "weight_pool"):
        obj = getattr(engine, attr, None)
        if obj is not None and hasattr(obj, "set_pressure_prepin_mode"):
            return obj
    for obj in vars(engine).values():
        if obj is not None and hasattr(obj, "set_pressure_prepin_mode"):
            return obj
    raise RuntimeError("Could not locate ElasticPinPool instance on ElasticModelEngine")


@contextlib.contextmanager
def override_pool_watermarks(reclaim_wm_mb: float, safe_wm_mb: float):
    """Temporarily inject fixed watermarks into native pool construction without patching engine.py."""
    import elastic_pin._native as _nat

    pool_cls = None
    for obj in vars(_nat).values():
        if isinstance(obj, type) and hasattr(obj, "set_pressure_prepin_mode"):
            pool_cls = obj
            break
    if pool_cls is None:
        raise RuntimeError("Could not locate native pool wrapper class in elastic_pin._native")

    # Find constructor or classmethod accepting reclaim/safe watermark params
    patched_attr = None
    orig_fn = None

    def _has_wm_params(fn) -> bool:
        try:
            names = [p.lower() for p in inspect.signature(fn).parameters.keys()]
        except (TypeError, ValueError):
            return False
        has_r = any("reclaim" in n and ("wm" in n or "watermark" in n) for n in names)
        has_s = any("safe" in n and ("wm" in n or "watermark" in n) for n in names)
        return has_r and has_s

    if _has_wm_params(pool_cls.__init__):
        patched_attr = "__init__"
        orig_fn = pool_cls.__init__
        sig = inspect.signature(orig_fn)

        def _wrapped(self, *args, **kwargs):
            bound = sig.bind(self, *args, **kwargs)
            bound.apply_defaults()
            for k in list(bound.arguments.keys()):
                lk = k.lower()
                if "reclaim" in lk and ("wm" in lk or "watermark" in lk):
                    bound.arguments[k] = float(reclaim_wm_mb)
                elif "safe" in lk and ("wm" in lk or "watermark" in lk):
                    bound.arguments[k] = float(safe_wm_mb)
            return orig_fn(*bound.args, **bound.kwargs)

        pool_cls.__init__ = _wrapped
    else:
        for attr_name, raw_obj in list(pool_cls.__dict__.items()):
            if isinstance(raw_obj, classmethod) and _has_wm_params(raw_obj.__func__):
                patched_attr = attr_name
                orig_fn = raw_obj
                fn = raw_obj.__func__
                sig = inspect.signature(fn)

                def _wrapped_cm(cls, *args, _fn=fn, _sig=sig, **kwargs):
                    bound = _sig.bind(cls, *args, **kwargs)
                    bound.apply_defaults()
                    for k in list(bound.arguments.keys()):
                        lk = k.lower()
                        if "reclaim" in lk and ("wm" in lk or "watermark" in lk):
                            bound.arguments[k] = float(reclaim_wm_mb)
                        elif "safe" in lk and ("wm" in lk or "watermark" in lk):
                            bound.arguments[k] = float(safe_wm_mb)
                    return _fn(*bound.args, **bound.kwargs)

                setattr(pool_cls, attr_name, classmethod(_wrapped_cm))
                break

    if patched_attr is None:
        raise RuntimeError(
            f"Could not find watermark arguments on {pool_cls.__name__}.__init__ or classmethods"
        )

    try:
        yield
    finally:
        setattr(pool_cls, patched_attr, orig_fn)


def run_single_mode(args) -> dict:
    import torch
    from elastic_pin import ElasticModelEngine

    with override_pool_watermarks(args.reclaim_wm_mb, args.safe_wm_mb):
        engine = ElasticModelEngine(
            model_id=args.model,
            backend="elastic_pin",
            resident_layers=args.resident_layers,
            eviction_policy=args.policy,
        )

    try:
        pool = find_pool(engine)
        pool.set_pressure_prepin_mode(args.single_mode)

        if args.warmup_tokens > 0:
            engine.generate(args.prompt, max_new_tokens=args.warmup_tokens)

        st_before = pool.stats()
        psi_before = getattr(st_before, "psi_wakeups", 0)
        rss_before, swap_before = read_proc_status_mb()

        torch.cuda.reset_peak_memory_stats(engine.device)
        res = engine.generate(args.prompt, max_new_tokens=args.max_tokens)

        st_after = pool.stats()
        psi_delta = getattr(st_after, "psi_wakeups", 0) - psi_before
        rss_after, swap_after = read_proc_status_mb()

        streamed_bytes_per_pass = sum(
            int(engine.manifest["layers"][i]["nbytes"]) for i in engine.offloaded_layer_ids
        )
        total_streamed_gb = (streamed_bytes_per_pass * res["generated_tokens"]) / 1e9
        eff_h2d_gbps = total_streamed_gb / max(res["elapsed_sec"], 1e-6)
        out_hash = hashlib.sha256(res["response"].encode("utf-8")).hexdigest()[:8]

        d = res.get("pool_delta", {})
        hits = d.get("cache_hits", 0)
        dpins = d.get("demand_pins", 0)
        bg_prepins = d.get("bg_prepins", 0)
        bg_swap = d.get("bg_swap_prepins", 0)
        bg_fadv = d.get("bg_fadvise_slabs", 0)
        bg_reclaims = d.get("bg_reclaims", 0)
        dma_leases = d.get("dma_leases", 0)
        pinned_mb = d.get("pinned_mb", 0.0)
        hit_rate = (hits / max(hits + dpins, 1)) * 100.0

        row = {
            "model": args.model,
            "config": args.resident_layers,
            "policy": args.policy,
            "pressure_mode": args.single_mode,
            "reclaim_wm_mb": args.reclaim_wm_mb,
            "safe_wm_mb": args.safe_wm_mb,
            "generated_tokens": res["generated_tokens"],
            "elapsed_sec": round(res["elapsed_sec"], 3),
            "tokens_per_sec": round(res["tokens_per_sec"], 3),
            "eff_h2d_gbps": round(eff_h2d_gbps, 3),
            "hit_rate_pct": round(hit_rate, 2),
            "cache_hits": hits,
            "demand_pins": dpins,
            "bg_prepins": bg_prepins,
            "bg_swap_prepins": bg_swap,
            "bg_fadvise_slabs": bg_fadv,
            "bg_reclaims": bg_reclaims,
            "psi_wakeups": psi_delta,
            "dma_leases": dma_leases,
            "pinned_now_mb": round(pinned_mb, 1),
            "vm_rss_mb": round(rss_after, 1),
            "vm_swap_mb": round(swap_after, 1),
            "vm_swap_delta_mb": round(swap_after - swap_before, 1),
            "mem_avail_mb": round(res["host_ram"]["mem_avail_mb"], 1),
            "output_sha8": out_hash,
        }

        print(
            f"[Ablation] mode={args.single_mode:<13} | time={row['elapsed_sec']:6.2f}s | "
            f"speed={row['tokens_per_sec']:5.2f} tok/s ({row['eff_h2d_gbps']:4.2f} GB/s) | "
            f"hit={row['hit_rate_pct']:5.2f}% | dpins={dpins:6d} | swap={bg_swap:6d} | "
            f"fadv={bg_fadv:6d} | reclaims={bg_reclaims:6d} | psi={psi_delta:4d} | "
            f"pinned={pinned_mb:5.0f} MiB | VmSwap={swap_after:4.0f} MiB | "
            f"MemAvail={row['mem_avail_mb']:4.0f} MiB | sha={out_hash}",
            flush=True,
        )
        return row
    finally:
        engine.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Equal-watermark ablation of pressure prepin modes")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--resident-layers", type=str, default="0",
                        help="Default '0' (all 28 layers streamed) for maximum sustained pressure")
    parser.add_argument("--policy", choices=["lru", "mru", "cyclic_min"], default="cyclic_min")
    parser.add_argument("--modes", nargs="+",
                        default=["disabled", "fadv_willneed", "swap_inplace"],
                        choices=["disabled", "fadv_willneed", "swap_inplace"])
    parser.add_argument("--reclaim-wm-mb", type=float, default=6200.0,
                        help="Forced high reclaim watermark (caps pinned cache to ~7.5-8 GiB on 16 GiB host)")
    parser.add_argument("--safe-wm-mb", type=float, default=6700.0)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--warmup-tokens", type=int, default=2)
    parser.add_argument("--prompt", type=str,
                        default="Explain in 3 concise bullet points why PCIe pinned memory speeds up GPU LLM offloading.")
    parser.add_argument("--csv", type=str, default="results/v033_ablation_pressure.csv")

    # Internal child mode
    parser.add_argument("--single-mode", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--result-json", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.single_mode is not None:
        row = run_single_mode(args)
        if args.result_json:
            Path(args.result_json).write_text(json.dumps(row))
        return

    # Parent orchestrator: run each mode in a clean subprocess for zero state bleed
    print(
        f"=== Controlled Equal-Watermark Pressure Ablation ===\n"
        f"Model={args.model} | cfg={args.resident_layers} | policy={args.policy} | "
        f"Watermarks: reclaim<{args.reclaim_wm_mb:.0f} / safe>{args.safe_wm_mb:.0f} MiB | "
        f"Modes={args.modes}\n",
        flush=True,
    )

    rows = []
    tmp_json = Path("/tmp/ep_ablation_single_result.json")
    for mode in args.modes:
        if tmp_json.exists():
            tmp_json.unlink()
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--model", args.model,
            "--resident-layers", args.resident_layers,
            "--policy", args.policy,
            "--reclaim-wm-mb", str(args.reclaim_wm_mb),
            "--safe-wm-mb", str(args.safe_wm_mb),
            "--max-tokens", str(args.max_tokens),
            "--warmup-tokens", str(args.warmup_tokens),
            "--prompt", args.prompt,
            "--single-mode", mode,
            "--result-json", str(tmp_json),
        ]
        subprocess.run(cmd, check=True)
        rows.append(json.loads(tmp_json.read_text()))

    if tmp_json.exists():
        tmp_json.unlink()

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n================ EQUAL-WATERMARK ABLATION TABLE ================")
    print(f"{'Mode':<14} {'Time':>7} {'tok/s':>7} {'Hit%':>7} {'dPins':>7} {'Swap':>7} "
          f"{'FADV':>7} {'PSI':>6} {'Pinned':>8} {'VmSwap':>7} {'SHA8':>9}")
    print("-" * 95)
    for r in rows:
        print(
            f"{r['pressure_mode']:<14} {r['elapsed_sec']:6.2f}s {r['tokens_per_sec']:7.2f} "
            f"{r['hit_rate_pct']:6.2f}% {r['demand_pins']:7d} {r['bg_swap_prepins']:7d} "
            f"{r['bg_fadvise_slabs']:7d} {r['psi_wakeups']:6d} {r['pinned_now_mb']:6.0f}MB "
            f"{r['vm_swap_mb']:5.0f}MB {r['output_sha8']:>9}"
        )
    print(f"Saved CSV: {csv_path}")
    print("================================================================\n")


if __name__ == "__main__":
    main()
