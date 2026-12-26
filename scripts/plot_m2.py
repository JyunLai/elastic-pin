#!/usr/bin/env python3
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
OUT_DIR = os.path.join(RESULTS_DIR, "plots")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})

STYLES = {
    "static_pinned": ("Static Pinned (cudaHostAlloc)", "#dc2626", "-",  1.8),
    "pageable":      ("Pageable (malloc)",             "#64748b", "--", 1.7),
    "reclaimable":   ("M1 Sync Reclaim Prototype",     "#d97706", "-.", 1.9),
    "elastic_pin":   ("M2 libelasticpin (Async PSI)",  "#2563eb", "-",  2.4),
}


def plot_m2_timeline():
    path = os.path.join(RESULTS_DIR, "m2_pressure_timeline.csv")
    if not os.path.exists(path):
        print(f"[skip] {path} not found")
        return
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return

    fig, axes = plt.subplots(3, 1, figsize=(10.8, 9.0), sharex=True)
    target_gb = float(rows[0]["neighbor_target_mb"]) / 1024.0

    for ax in axes:
        ax.axvspan(4.0, 16.0, color="#fee2e2", alpha=0.40, zorder=0)

    axes[0].text(10.0, 0.96, "Competing Neighbor Surge (4s - 16s)",
                 transform=axes[0].get_xaxis_transform(), ha="center", va="top",
                 fontsize=9, color="#991b1b", fontweight="bold")

    for mode in ["static_pinned", "pageable", "reclaimable", "elastic_pin"]:
        sub = [r for r in rows if r["mode"] == mode]
        if not sub:
            continue
        label, color, ls, lw = STYLES[mode]
        t = [float(r["time_s"]) for r in sub]
        mem_gb = [float(r["mem_avail_mb"]) / 1024.0 for r in sub]
        nb_gb = [float(r["neighbor_alloc_mb"]) / 1024.0 for r in sub]
        h2d = [float(r["h2d_gbps"]) for r in sub]

        axes[0].plot(t, mem_gb, label=label, color=color, linestyle=ls, linewidth=lw)
        axes[1].plot(t, nb_gb, label=label, color=color, linestyle=ls, linewidth=lw)
        axes[2].plot(t, h2d, label=label, color=color, linestyle=ls, linewidth=lw)

    axes[1].axhline(target_gb, color="#0f766e", linestyle=":", linewidth=1.6,
                    label=f"Neighbor Target ({target_gb:.1f} GiB)")

    axes[0].set_ylabel("MemAvailable (GiB)")
    axes[0].set_title("System Available Memory During Contention")
    axes[0].legend(loc="lower left", fontsize=8.5, frameon=True)

    axes[1].set_ylabel("Neighbor Alloc (GiB)")
    axes[1].set_title("Competing Neighbor Memory Obtained (Coexistence)")
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)

    axes[2].set_ylabel("PCIe H2D (GB/s)")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_title("Live Hot-Set PCIe H2D Throughput (Stall Elimination)")
    axes[2].legend(loc="lower left", fontsize=8.5, frameon=True)

    fig.suptitle("Milestone 2: Async libelasticpin vs. Sync Prototype & Baselines",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "05_m2_pressure_timeline.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out}")


def plot_m2_jitter():
    t_path = os.path.join(RESULTS_DIR, "m2_pressure_timeline.csv")
    s_path = os.path.join(RESULTS_DIR, "m2_pressure_summary.csv")
    if not os.path.exists(t_path) or not os.path.exists(s_path):
        print("[skip] M2 CSVs not found for jitter plot")
        return

    t_rows = list(csv.DictReader(open(t_path)))
    s_rows = {r["mode"]: r for r in csv.DictReader(open(s_path))}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    ax1.axvspan(4.0, 16.0, color="#fee2e2", alpha=0.40, zorder=0)
    for mode in ["static_pinned", "reclaimable", "elastic_pin"]:
        sub = [r for r in t_rows if r["mode"] == mode]
        if not sub:
            continue
        label, color, ls, lw = STYLES[mode]
        t = [float(r["time_s"]) for r in sub]
        max_ms = [float(r["max_batch_ms"]) for r in sub]
        ax1.plot(t, max_ms, label=label, color=color, linestyle=ls, linewidth=lw)

    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("Peak 64 MiB DMA Batch Latency (ms)")
    ax1.set_title("Critical-Path DMA Stall Spikes Over Time")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    modes = ["static_pinned", "pageable", "reclaimable", "elastic_pin"]
    short_labels = ["Static\nPinned", "Pageable\n(malloc)", "M1 Sync\nReclaim", "M2 Async\nlibelasticpin"]
    p50 = [float(s_rows[m]["batch_p50_ms"]) for m in modes if m in s_rows]
    p99 = [float(s_rows[m]["batch_p99_ms"]) for m in modes if m in s_rows]
    mx = [float(s_rows[m]["batch_max_ms"]) for m in modes if m in s_rows]

    x = list(range(len(p50)))
    w = 0.25
    ax2.bar([i - w for i in x], p50, w, label="P50", color="#16a34a", edgecolor="white")
    ax2.bar(x, p99, w, label="P99", color="#2563eb", edgecolor="white")
    ax2.bar([i + w for i in x], mx, w, label="Max", color="#dc2626", edgecolor="white")

    for i in x:
        ax2.text(i, p99[i] + 0.3, f"{p99[i]:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1d4ed8")
        ax2.text(i + w, mx[i] + 0.3, f"{mx[i]:.1f}", ha="center", va="bottom", fontsize=8, color="#b91c1c")

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels[:len(x)])
    ax2.set_ylabel("64 MiB DMA Batch Latency (ms)")
    ax2.set_ylim(0, max(mx) * 1.2)
    ax2.set_title("Batch DMA Tail Latency Summary (Lower = Better)")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle("Milestone 2: Eliminating Synchronous Reclamation Stalls", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "06_m2_stall_jitter.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out}")


if __name__ == "__main__":
    plot_m2_timeline()
    plot_m2_jitter()
