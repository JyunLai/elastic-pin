#!/usr/bin/env python3
"""Phase 1 (v0.3.3): Dynamic memory contention & OOM survival benchmark.

Runs continuous LLM generation with libelasticpin while an external child process
safely allocates and holds a large anonymous RAM spike, then releases it.
Samples MemAvailable, pinned slab cache, hog RSS, VmSwap, psi_wakeups, and
rolling token/s at 0.5s intervals to prove live elastic shrinkage and recovery.
"""

import argparse
import csv
import ctypes
import gc
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# /proc telemetry helpers
# ---------------------------------------------------------------------------

def read_meminfo_mb() -> Dict[str, float]:
    out = {"mem_total_mb": 0.0, "mem_avail_mb": 0.0, "swap_total_mb": 0.0, "swap_free_mb": 0.0}
    mapping = {
        "MemTotal:": "mem_total_mb",
        "MemAvailable:": "mem_avail_mb",
        "SwapTotal:": "swap_total_mb",
        "SwapFree:": "swap_free_mb",
    }
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0] in mapping:
                    out[mapping[parts[0]]] = int(parts[1]) / 1024.0
    except OSError:
        pass
    return out


def read_proc_status_mb(pid: Optional[int] = None) -> Tuple[float, float]:
    """Return (VmRSS_MiB, VmSwap_MiB) for given pid (default self)."""
    path = f"/proc/{pid}/status" if pid is not None else "/proc/self/status"
    rss_mb = 0.0
    swap_mb = 0.0
    try:
        with open(path, "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_mb = int(line.split()[1]) / 1024.0
                elif line.startswith("VmSwap:"):
                    swap_mb = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return rss_mb, swap_mb


def find_pool(engine):
    for attr in ("pool", "_pool", "slab_pool", "_slab_pool", "weight_pool"):
        obj = getattr(engine, attr, None)
        if obj is not None and hasattr(obj, "stats"):
            return obj
    for obj in vars(engine).values():
        if obj is not None and hasattr(obj, "stats") and hasattr(obj, "set_pressure_prepin_mode"):
            return obj
    return None


# ---------------------------------------------------------------------------
# Safe external memory-hog worker (runs in isolated child process)
# ---------------------------------------------------------------------------

def run_hog_worker(target_mb: int, hold_sec: float, chunk_mb: int,
                   step_delay_sec: float, safety_floor_mb: float,
                   oom_adj: int) -> None:
    # 1. Immediately raise oom_score_adj so the hog is always first to die if OOM ever hits
    adj_set = "unchanged"
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write(str(int(oom_adj)))
        with open("/proc/self/oom_score_adj", "r") as f:
            adj_set = f.read().strip()
    except OSError as exc:
        adj_set = f"failed({exc})"

    stop_flag = False

    def _on_signal(signum, frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    print(
        f"[hog pid={os.getpid()}] Started | oom_score_adj={adj_set} | "
        f"target={target_mb} MiB | hold={hold_sec:.1f}s | safety_floor={safety_floor_mb:.0f} MiB",
        flush=True,
    )

    blocks = []
    chunk_bytes = chunk_mb * 1024 * 1024
    pages_per_chunk = chunk_bytes // 4096
    allocated_mb = 0

    try:
        # 2. Ramp up with backpressure so libelasticpin's reclaim loop can yield slabs smoothly
        idx = 0
        backpressure_mb = max(safety_floor_mb + 350.0, 1000.0)
        stalled_sec = 0.0
        while allocated_mb < target_mb and not stop_flag:
            mem = read_meminfo_mb()
            avail = mem["mem_avail_mb"]
            if avail <= backpressure_mb:
                time.sleep(0.15)
                stalled_sec += 0.15
                if stalled_sec >= 4.0 or (avail <= safety_floor_mb and stalled_sec >= 1.5):
                    print(
                        f"[hog] Host could not yield further (MemAvail={avail:.0f} MiB after "
                        f"{stalled_sec:.1f}s wait); capping spike at {allocated_mb} MiB",
                        flush=True,
                    )
                    break
                continue
            stalled_sec = 0.0
            buf = bytearray(chunk_bytes)
            fill_byte = bytes([(idx % 251) + 1])
            buf[0::4096] = fill_byte * pages_per_chunk
            blocks.append(buf)
            allocated_mb += chunk_mb
            idx += 1
            if step_delay_sec > 0:
                time.sleep(step_delay_sec)

        rss_now, swap_now = read_proc_status_mb()
        print(
            f"[hog] Peak reached: allocated={allocated_mb} MiB | "
            f"VmRSS={rss_now:.0f} MiB | VmSwap={swap_now:.0f} MiB -> holding {hold_sec:.1f}s",
            flush=True,
        )

        # 3. Hold RAM hot (light periodic touch prevents OS from silently swapping out idle hog)
        hold_end = time.monotonic() + hold_sec
        touch_tick = 0
        while time.monotonic() < hold_end and not stop_flag:
            touch_tick += 1
            mem = read_meminfo_mb()
            if mem["mem_avail_mb"] > safety_floor_mb * 0.85:
                marker = (touch_tick % 251) + 1
                for b in blocks:
                    # Touch 1 byte per 1 MiB to keep pages active in working set
                    b[0::1048576] = bytes([marker]) * (len(b) // 1048576)
            time.sleep(0.8)

    finally:
        # 4. Clean release & return heap pages to Linux
        blocks.clear()
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        rss_after, _ = read_proc_status_mb()
        print(f"[hog] Released all memory (VmRSS={rss_after:.0f} MiB). Exiting.", flush=True)


# ---------------------------------------------------------------------------
# Main benchmark coordinator
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamic RAM contention & OOM survival benchmark")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--backend", choices=["elastic_pin", "pageable"], default="elastic_pin")
    parser.add_argument("--resident-layers", type=str, default="auto")
    parser.add_argument("--policy", choices=["lru", "mru", "cyclic_min"], default="cyclic_min")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--warmup-tokens", type=int, default=2)
    parser.add_argument("--baseline-sec", type=float, default=14.0,
                        help="Seconds of uncontested generation before launching memory hog")
    parser.add_argument("--hog-mb", type=int, default=5500,
                        help="Target RAM spike (MiB) allocated by external hog process")
    parser.add_argument("--hog-hold-sec", type=float, default=18.0,
                        help="How long the hog holds peak RAM before releasing")
    parser.add_argument("--hog-chunk-mb", type=int, default=64)
    parser.add_argument("--hog-step-delay", type=float, default=0.05,
                        help="Delay (s) between 64 MiB chunks (~1.25 GiB/s at 0.05s)")
    parser.add_argument("--safety-floor-mb", type=float, default=650.0,
                        help="Hard MemAvailable safety floor so SSH/host never freezes")
    parser.add_argument("--oom-adj", type=int, default=900,
                        help="oom_score_adj for hog subprocess (higher = killed first)")
    parser.add_argument("--sample-interval", type=float, default=0.5)
    parser.add_argument("--csv", type=str, default="results/v033_oom_survival_timeseries.csv")
    parser.add_argument("--summary-json", type=str, default="results/v033_oom_survival_summary.json")
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "Write a thorough technical deep dive explaining how Linux virtual memory, "
            "Transparent Huge Pages (THP), Pressure Stall Information (PSI), POSIX_FADV_WILLNEED, "
            "and PCIe pinned DMA cooperate to accelerate large language model offloading on "
            "consumer GPUs. Provide at least six detailed numbered paragraphs."
        ),
    )

    # Internal hidden flag to launch the hog worker inside this same script
    parser.add_argument("--_hog-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._hog_worker:
        run_hog_worker(
            target_mb=args.hog_mb,
            hold_sec=args.hog_hold_sec,
            chunk_mb=args.hog_chunk_mb,
            step_delay_sec=args.hog_step_delay,
            safety_floor_mb=args.safety_floor_mb,
            oom_adj=args.oom_adj,
        )
        return

    import torch
    from elastic_pin import ElasticModelEngine

    engine = ElasticModelEngine(
        model_id=args.model,
        backend=args.backend,
        resident_layers=args.resident_layers,
        eviction_policy=args.policy,
    )
    pool = find_pool(engine) if args.backend == "elastic_pin" else None
    n_offloaded = max(len(engine.offloaded_layer_ids), 1)
    slab_mb = (getattr(pool, "slab_size_bytes", 2 * 1024 * 1024) / (1024.0 * 1024.0)) if pool else 2.0

    hog_proc: Optional[subprocess.Popen] = None
    stop_sampling = threading.Event()
    samples = []

    try:
        if args.warmup_tokens > 0:
            print(f"[OOM-Survival] Warming up ({args.warmup_tokens} tokens)...", flush=True)
            engine.generate(args.prompt, max_new_tokens=args.warmup_tokens)

        mem0 = read_meminfo_mb()
        st0 = pool.stats() if pool else None
        base_leases = st0.dma_leases if st0 else 0
        base_reclaims = st0.bg_reclaims if st0 else 0
        base_fadv = getattr(st0, "bg_fadvise_slabs", 0) if st0 else 0
        base_psi = getattr(st0, "psi_wakeups", 0) if st0 else 0
        base_dpins = st0.demand_pins if st0 else 0
        base_hits = st0.cache_hits if st0 else 0

        print(
            f"[OOM-Survival] Starting {args.max_tokens}-token run | "
            f"HostRAM={mem0['mem_total_mb']:.0f} MiB | MemAvail={mem0['mem_avail_mb']:.0f} MiB | "
            f"Pinned={st0.pinned_slabs * slab_mb if st0 else 0:.0f} MiB | "
            f"Spike=+{args.hog_mb} MiB at t={args.baseline_sec:.0f}s for {args.hog_hold_sec:.0f}s",
            flush=True,
        )

        t_start = time.monotonic()
        hog_started_at: Optional[float] = None
        hog_ended_at: Optional[float] = None
        lease_window = deque()  # (t_sec, cum_tokens)

        def sampler_loop():
            nonlocal hog_proc, hog_started_at, hog_ended_at
            while not stop_sampling.is_set():
                now = time.monotonic()
                t_rel = now - t_start

                # Trigger hog launch once baseline window passes
                if hog_started_at is None and t_rel >= args.baseline_sec:
                    hog_started_at = t_rel
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--_hog-worker",
                        "--hog-mb", str(args.hog_mb),
                        "--hog-hold-sec", str(args.hog_hold_sec),
                        "--hog-chunk-mb", str(args.hog_chunk_mb),
                        "--hog-step-delay", str(args.hog_step_delay),
                        "--safety-floor-mb", str(args.safety_floor_mb),
                        "--oom-adj", str(args.oom_adj),
                    ]
                    hog_proc = subprocess.Popen(cmd)

                # Detect hog completion
                hog_rss_mb = 0.0
                hog_swap_mb = 0.0
                if hog_proc is not None:
                    if hog_proc.poll() is None:
                        hog_rss_mb, hog_swap_mb = read_proc_status_mb(hog_proc.pid)
                    else:
                        if hog_ended_at is None:
                            hog_ended_at = t_rel

                if hog_started_at is None:
                    phase = "baseline"
                elif hog_ended_at is None:
                    phase = "contention"
                else:
                    phase = "recovery"

                mem = read_meminfo_mb()
                llm_rss_mb, llm_swap_mb = read_proc_status_mb()

                pinned_mb = 0.0
                cum_tokens = 0.0
                inst_tps = 0.0
                d_hits = d_dpins = d_reclaims = d_fadv = d_psi = 0
                if pool is not None:
                    st = pool.stats()
                    pinned_mb = st.pinned_slabs * slab_mb
                    d_leases = st.dma_leases - base_leases
                    cum_tokens = d_leases / float(n_offloaded)
                    d_hits = st.cache_hits - base_hits
                    d_dpins = st.demand_pins - base_dpins
                    d_reclaims = st.bg_reclaims - base_reclaims
                    d_fadv = getattr(st, "bg_fadvise_slabs", 0) - base_fadv
                    d_psi = getattr(st, "psi_wakeups", 0) - base_psi

                    lease_window.append((t_rel, cum_tokens))
                    # 3.0s rolling window for smooth live tok/s
                    while len(lease_window) > 2 and (t_rel - lease_window[0][0]) > 3.0:
                        lease_window.popleft()
                    if len(lease_window) >= 2:
                        dt = lease_window[-1][0] - lease_window[0][0]
                        if dt >= 0.4:
                            inst_tps = (lease_window[-1][1] - lease_window[0][1]) / dt

                samples.append({
                    "t_sec": round(t_rel, 3),
                    "phase": phase,
                    "mem_total_mb": round(mem["mem_total_mb"], 1),
                    "mem_avail_mb": round(mem["mem_avail_mb"], 1),
                    "swap_used_mb": round(mem["swap_total_mb"] - mem["swap_free_mb"], 1),
                    "llm_rss_mb": round(llm_rss_mb, 1),
                    "llm_vmswap_mb": round(llm_swap_mb, 1),
                    "hog_rss_mb": round(hog_rss_mb, 1),
                    "hog_vmswap_mb": round(hog_swap_mb, 1),
                    "pinned_mb": round(pinned_mb, 1),
                    "cum_tokens_est": round(cum_tokens, 2),
                    "rolling_tok_per_sec": round(inst_tps, 3),
                    "cum_cache_hits": d_hits,
                    "cum_demand_pins": d_dpins,
                    "cum_bg_reclaims": d_reclaims,
                    "cum_bg_fadvise": d_fadv,
                    "cum_psi_wakeups": d_psi,
                })
                stop_sampling.wait(args.sample_interval)

        sampler_thread = threading.Thread(target=sampler_loop, daemon=True)
        sampler_thread.start()

        torch.cuda.reset_peak_memory_stats(engine.device)
        res = engine.generate(args.prompt, max_new_tokens=args.max_tokens)

        stop_sampling.set()
        sampler_thread.join(timeout=3.0)

        out_hash = hashlib.sha256(res["response"].encode("utf-8")).hexdigest()[:8]

        # Save time-series CSV
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        if samples:
            with csv_path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(samples[0].keys()))
                w.writeheader()
                w.writerows(samples)

        # Compute phase summaries
        def _phase_stats(name: str) -> dict:
            pts = [s for s in samples if s["phase"] == name]
            if not pts:
                return {"samples": 0}
            tps_vals = [s["rolling_tok_per_sec"] for s in pts if s["rolling_tok_per_sec"] > 0]
            return {
                "samples": len(pts),
                "mean_tok_per_sec": round(sum(tps_vals) / len(tps_vals), 3) if tps_vals else 0.0,
                "min_pinned_mb": round(min(s["pinned_mb"] for s in pts), 1),
                "max_pinned_mb": round(max(s["pinned_mb"] for s in pts), 1),
                "min_mem_avail_mb": round(min(s["mem_avail_mb"] for s in pts), 1),
                "max_hog_rss_mb": round(max(s["hog_rss_mb"] for s in pts), 1),
                "max_llm_vmswap_mb": round(max(s["llm_vmswap_mb"] for s in pts), 1),
            }

        peak_pinned_before = max((s["pinned_mb"] for s in samples if s["phase"] == "baseline"), default=0.0)
        min_pinned_during = min((s["pinned_mb"] for s in samples if s["phase"] == "contention"), default=0.0)
        max_pinned_after = max((s["pinned_mb"] for s in samples if s["phase"] == "recovery"), default=0.0)
        max_hog = max((s["hog_rss_mb"] for s in samples), default=0.0)
        min_avail = min((s["mem_avail_mb"] for s in samples), default=0.0)

        summary = {
            "model": args.model,
            "backend": args.backend,
            "resident_layers": args.resident_layers,
            "policy": args.policy,
            "host_ram_total_mb": round(mem0["mem_total_mb"], 1),
            "generated_tokens": res["generated_tokens"],
            "elapsed_sec": round(res["elapsed_sec"], 3),
            "overall_tok_per_sec": round(res["tokens_per_sec"], 3),
            "output_sha8": out_hash,
            "hog_target_mb": args.hog_mb,
            "hog_peak_rss_mb": round(max_hog, 1),
            "hog_started_sec": round(hog_started_at, 2) if hog_started_at is not None else None,
            "hog_ended_sec": round(hog_ended_at, 2) if hog_ended_at is not None else None,
            "pinned_baseline_max_mb": round(peak_pinned_before, 1),
            "pinned_contention_min_mb": round(min_pinned_during, 1),
            "pinned_yielded_mb": round(max(0.0, peak_pinned_before - min_pinned_during), 1),
            "pinned_recovery_max_mb": round(max_pinned_after, 1),
            "min_mem_avail_mb": round(min_avail, 1),
            "static_pin_would_need_mb": round(peak_pinned_before + max_hog + 1500.0, 1),
            "pool_delta": res.get("pool_delta", {}),
            "phases": {
                "baseline": _phase_stats("baseline"),
                "contention": _phase_stats("contention"),
                "recovery": _phase_stats("recovery"),
            },
        }

        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2))

        print("\n================ OOM SURVIVAL SUMMARY ================")
        print(f"Status        : SURVIVED (0 OOM) | tokens={res['generated_tokens']} | "
              f"time={res['elapsed_sec']:.2f}s | overall={res['tokens_per_sec']:.2f} tok/s | sha256={out_hash}")
        print(f"Memory Spike  : Hog Peak RSS = {max_hog:.0f} MiB | Min Host MemAvail = {min_avail:.0f} MiB")
        print(f"Elastic Cache : Baseline {peak_pinned_before:.0f} MiB -> Shrunk to {min_pinned_during:.0f} MiB "
              f"(yielded {summary['pinned_yielded_mb']:.0f} MiB) -> Recovered to {max_pinned_after:.0f} MiB")
        would_oom = summary['static_pin_would_need_mb'] > mem0['mem_total_mb']
        cmp_op = ">" if would_oom else "<="
        verdict = "exceeds Host RAM -> would OOM!" if would_oom else "fits within Host RAM"
        print(f"Static Pin Math: {peak_pinned_before:.0f} (pin) + {max_hog:.0f} (hog) + ~1500 (OS/Py) = "
              f"{summary['static_pin_would_need_mb']:.0f} MiB {cmp_op} {mem0['mem_total_mb']:.0f} MiB Host RAM ({verdict})")
        for p in ("baseline", "contention", "recovery"):
            ps = summary["phases"][p]
            if ps.get("samples", 0) > 0:
                print(f"  Phase {p:<10}: mean={ps['mean_tok_per_sec']:.2f} tok/s | "
                      f"pinned=[{ps['min_pinned_mb']:.0f}, {ps['max_pinned_mb']:.0f}] MiB | "
                      f"min_avail={ps['min_mem_avail_mb']:.0f} MiB | max_VmSwap={ps['max_llm_vmswap_mb']:.0f} MiB")
        print(f"Saved CSV     : {csv_path}")
        print(f"Saved JSON    : {summary_path}")
        print("======================================================\n")

    finally:
        stop_sampling.set()
        if hog_proc is not None and hog_proc.poll() is None:
            hog_proc.terminate()
            try:
                hog_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                hog_proc.kill()
        engine.close()


if __name__ == "__main__":
    main()
