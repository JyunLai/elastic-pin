#!/usr/bin/env python3
"""Generate Phase 1 (v0.3.3) charts: OOM survival time-series & equal-watermark ablation."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "docs" / "assets"


def plot_oom_survival() -> None:
    csv_path = RESULTS / "v033_oom_survival_timeseries.csv"
    summary_path = RESULTS / "v033_oom_survival_summary.json"
    if not csv_path.exists():
        print(f"[SKIP] {csv_path} not found yet.")
        return

    with csv_path.open("r") as f:
        rows = list(csv.DictReader(f))
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    t = np.array([float(r["t_sec"]) for r in rows])
    pinned = np.array([float(r["pinned_mb"]) / 1024.0 for r in rows])
    hog = np.array([float(r["hog_rss_mb"]) / 1024.0 for r in rows])
    avail = np.array([float(r["mem_avail_mb"]) / 1024.0 for r in rows])
    tps = np.array([float(r["rolling_tok_per_sec"]) for r in rows])
    reclaims = np.array([int(r["cum_bg_reclaims"]) for r in rows])
    host_ram_gb = float(rows[0]["mem_total_mb"]) / 1024.0

    t_spike_s = summary.get("hog_started_sec")
    t_spike_e = summary.get("hog_ended_sec")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 7.2), dpi=180, sharex=True,
                                   gridspec_kw={"height_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # Shade memory contention window
    if t_spike_s is not None:
        end_x = t_spike_e if t_spike_e is not None else t[-1]
        for ax in (ax1, ax2):
            ax.axvspan(t_spike_s, end_x, color="#fee2e2", alpha=0.45, zorder=0)

    # --- Top Panel: Dynamic Host Memory Elasticity ---
    ax1.plot(t, pinned, color="#2563eb", lw=2.3, label="libelasticpin Pinned Cache (GiB)", zorder=3)
    ax1.fill_between(t, 0, pinned, color="#2563eb", alpha=0.08, zorder=2)
    ax1.plot(t, hog, color="#dc2626", lw=2.2, label="External Memory Hog RSS (GiB)", zorder=3)
    ax1.plot(t, avail, color="#0d9488", lw=2.0, ls="-.", label="Host MemAvailable (GiB)", zorder=3)

    # Watermark reference line (8% calibrated = ~1.24 GiB on 16 GiB host)
    wm_gb = max(1024.0, min(2048.0, float(rows[0]["mem_total_mb"]) * 0.08)) / 1024.0
    ax1.axhline(wm_gb, color="#f59e0b", ls=":", lw=1.5,
                label=f"Reclaim Watermark ({wm_gb:.2f} GiB)", zorder=2)

    if summary:
        yielded_gb = summary.get("pinned_yielded_mb", 0.0) / 1024.0
        static_gb = summary.get("static_pin_would_need_mb", 0.0) / 1024.0
        ax1.text(
            0.015, 0.94,
            f"Zero OOM | Yielded {yielded_gb:.2f} GiB under spike | "
            f"Static Pin would demand ~{static_gb:.1f} GiB > {host_ram_gb:.1f} GiB Host RAM",
            transform=ax1.transAxes, fontsize=8.8, fontweight="bold", color="#991b1b",
            va="top", bbox=dict(boxstyle="round,pad=0.35", fc="#fff1f2", ec="#fda4af"),
        )

    ax1.set_ylabel("Host Memory (GiB)", fontsize=10, color="#1e293b")
    ax1.set_ylim(0, max(pinned.max(), hog.max(), avail.max()) * 1.25)
    ax1.grid(True, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#e2e8f0")

    # --- Bottom Panel: Live Rolling Throughput & Cumulative Reclaims ---
    ax2.plot(t, tps, color="#1d4ed8", lw=2.2, label="Rolling Generation Speed (tok/s, 3s window)", zorder=3)
    ax2.fill_between(t, 0, tps, color="#3b82f6", alpha=0.10, zorder=2)
    ax2.set_ylabel("Speed (tok/s)", fontsize=10, color="#1e3a8a")
    ax2.set_xlabel("Elapsed Inference Time (seconds)", fontsize=10, color="#1e293b")
    ax2.set_ylim(0, max(tps.max(), 1.0) * 1.32)
    ax2.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(t, reclaims, color="#ea580c", lw=1.8, ls="--", label="Cumulative bg_reclaims (slabs)", zorder=3)
    ax2_r.set_ylabel("Cumulative Reclaimed Slabs", fontsize=9.5, color="#c2410c")
    ax2_r.spines["top"].set_visible(False)

    # Combined legend for bottom panel
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#e2e8f0")

    if t_spike_s is not None:
        end_x = t_spike_e if t_spike_e is not None else t[-1]
        mid_x = 0.5 * (t_spike_s + end_x)
        ax2.text(mid_x, ax2.get_ylim()[1] * 0.90, "External RAM Contention",
                 ha="center", va="top", fontsize=9, fontweight="bold", color="#b91c1c")

    fig.suptitle(
        "libelasticpin v0.3.3 | Live OOM Survival & Automatic Recovery under External RAM Spike (Qwen2.5-7B)",
        fontsize=12.5, fontweight="bold", color="#0f172a", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    ASSETS.mkdir(parents=True, exist_ok=True)
    out = ASSETS / "v033_oom_survival.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[OK] Saved {out.relative_to(ROOT)}")


def plot_ablation() -> None:
    csv_path = RESULTS / "v033_ablation_pressure.csv"
    if not csv_path.exists():
        print(f"[SKIP] {csv_path} not found yet.")
        return

    with csv_path.open("r") as f:
        rows = list(csv.DictReader(f))

    modes = [r["pressure_mode"] for r in rows]
    labels = [
        {"disabled": "DISABLED\n(Freeze Worker)",
         "fadv_willneed": "FADV_WILLNEED\n(Zero-Lock Default)",
         "swap_inplace": "SWAP_INPLACE\n(1-for-1 Swap)"}.get(m, m)
        for m in modes
    ]
    tps = [float(r["tokens_per_sec"]) for r in rows]
    secs = [float(r["elapsed_sec"]) for r in rows]
    dpins = [int(r["demand_pins"]) for r in rows]
    swaps = [int(r["bg_swap_prepins"]) for r in rows]
    fadvs = [int(r["bg_fadvise_slabs"]) for r in rows]
    pinned = [float(r["pinned_now_mb"]) / 1024.0 for r in rows]
    wm_r = float(rows[0]["reclaim_wm_mb"])
    wm_s = float(rows[0]["safe_wm_mb"])

    x = np.arange(len(modes))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=180)
    fig.patch.set_facecolor("white")

    colors = ["#64748b", "#16a34a", "#f59e0b"][:len(modes)]
    bars = ax1.bar(x, tps, width=0.52, color=colors, zorder=3)
    for bar, v, s, p in zip(bars, tps, secs, pinned):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.015,
                 f"{v:.2f} tok/s\n({s:.1f}s | {p:.1f} GiB pin)",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a")
    ax1.set_title("A. Throughput at Equal RAM Cap", fontsize=11, fontweight="bold", color="#0f172a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Tokens / sec (higher is better)", fontsize=9.5)
    ax1.set_ylim(0, max(tps) * 1.32)
    ax1.grid(axis="y", linestyle="--", color="#e2e8f0", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    w = 0.25
    b1 = ax2.bar(x - w, dpins, width=w, color="#dc2626", label="demand_pins (sync)", zorder=3)
    b2 = ax2.bar(x, swaps, width=w, color="#f59e0b", label="bg_swap_prepins (lock churn)", zorder=3)
    b3 = ax2.bar(x + w, fadvs, width=w, color="#16a34a", label="bg_fadvise_slabs (zero-lock)", zorder=3)
    for grp, col in ((b1, "#991b1b"), (b2, "#b45309"), (b3, "#15803d")):
        for bar in grp:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, h + max(dpins + fadvs + swaps) * 0.02,
                         f"{h/1000:.1f}k" if h >= 1000 else f"{int(h)}",
                         ha="center", va="bottom", fontsize=8, fontweight="bold", color=col)
    ax2.set_title("B. Sync Misses vs Background Activity", fontsize=11, fontweight="bold", color="#0f172a")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("2 MiB Slabs", fontsize=9.5)
    ax2.set_ylim(0, max(dpins + swaps + fadvs) * 1.25)
    ax2.grid(axis="y", linestyle="--", color="#e2e8f0", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.2)

    fig.suptitle(
        f"libelasticpin v0.3.3 | Equal-Watermark Pressure Ablation (reclaim < {wm_r:.0f} / safe > {wm_s:.0f} MiB, Qwen2.5-7B cfg={rows[0]['config']})",
        fontsize=11.8, fontweight="bold", color="#0f172a", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    ASSETS.mkdir(parents=True, exist_ok=True)
    out = ASSETS / "v033_pressure_ablation.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[OK] Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    plot_oom_survival()
    plot_ablation()
