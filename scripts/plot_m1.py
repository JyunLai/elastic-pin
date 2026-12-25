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

C_BLUE = "#2563eb"
C_RED = "#dc2626"
C_GREEN = "#16a34a"
C_AMBER = "#d97706"
C_SLATE = "#475569"


def plot_bandwidth():
    path = os.path.join(RESULTS_DIR, "bandwidth.csv")
    if not os.path.exists(path):
        print(f"[skip] {path} not found")
        return
    rows = list(csv.DictReader(open(path)))
    if len(rows) < 2:
        return

    labels = ["H2D\n(Load Weights)", "D2H\n(Offload KV)", "Simultaneous\nBiDir Sum"]
    pageable = [float(rows[0]["h2d_gbps"]), float(rows[0]["d2h_gbps"]), float(rows[0]["bidir_gbps"])]
    pinned = [float(rows[1]["h2d_gbps"]), float(rows[1]["d2h_gbps"]), float(rows[1]["bidir_gbps"])]

    x = [0, 1, 2]
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    b1 = ax.bar([i - w / 2 for i in x], pageable, w, label="Pageable (malloc)", color=C_SLATE, edgecolor="white")
    b2 = ax.bar([i + w / 2 for i in x], pinned, w, label="Pinned (cudaHostAlloc)", color=C_BLUE, edgecolor="white")

    ax.axhline(15.75, color=C_AMBER, linestyle=":", linewidth=1.4, label="PCIe 3.0 x16 UniDir Theory (15.75 GB/s)")

    for i in range(3):
        ax.text(x[i] - w / 2, pageable[i] + 0.35, f"{pageable[i]:.2f}", ha="center", va="bottom", fontsize=9, color=C_SLATE)
        ratio = pinned[i] / pageable[i] if pageable[i] > 0 else 0
        ax.text(x[i] + w / 2, pinned[i] + 0.35, f"{pinned[i]:.2f}\n({ratio:.2f}x)",
                ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_BLUE)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Throughput (GB/s)")
    ax.set_ylim(0, max(pinned) * 1.25)
    ax.set_title("PCIe 3.0 x16 Transfer Bandwidth: Pageable vs. Pinned (GTX 1660 Ti)")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "01_bandwidth_comparison.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out}")


def plot_register_sweep():
    path = os.path.join(RESULTS_DIR, "register_sweep.csv")
    if not os.path.exists(path):
        print(f"[skip] {path} not found")
        return
    rows = list(csv.DictReader(open(path)))
    chunks = [r["chunk_label"] for r in rows]
    reg_p50 = [float(r["reg_p50_us"]) for r in rows]
    reg_p95 = [float(r["reg_p95_us"]) for r in rows]
    reg_p99 = [float(r["reg_p99_us"]) for r in rows]
    unreg_p50 = [float(r["unreg_p50_us"]) for r in rows]
    eff_gbps = [float(r["eff_gbps"]) for r in rows]

    pcie_ref = 12.57
    bw_path = os.path.join(RESULTS_DIR, "bandwidth.csv")
    if os.path.exists(bw_path):
        bw_rows = list(csv.DictReader(open(bw_path)))
        if len(bw_rows) >= 2:
            pcie_ref = float(bw_rows[1]["h2d_gbps"])

    x = list(range(len(chunks)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    ax1.plot(x, reg_p50, marker="o", color=C_BLUE, linewidth=2, label="Register P50")
    ax1.plot(x, reg_p95, marker="s", color=C_AMBER, linestyle="--", linewidth=1.4, label="Register P95")
    ax1.plot(x, reg_p99, marker="^", color=C_RED, linestyle=":", linewidth=1.6, label="Register P99")
    ax1.plot(x, unreg_p50, marker="d", color=C_GREEN, linewidth=1.8, label="Unregister P50")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(chunks)
    ax1.set_ylabel("Latency (us, log scale)")
    ax1.set_title("cudaHostRegister / Unregister Latency")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    bars = ax2.bar(x, eff_gbps, color=[C_SLATE if v < pcie_ref else C_BLUE for v in eff_gbps], edgecolor="white")
    ax2.axhline(pcie_ref, color=C_RED, linestyle="--", linewidth=1.6, label=f"Measured H2D ({pcie_ref:.2f} GB/s)")
    for i, v in enumerate(eff_gbps):
        ax2.text(x[i], v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(chunks)
    ax2.set_ylabel("Effective Pinning Rate (GB/s)")
    ax2.set_ylim(0, max(eff_gbps) * 1.18)
    ax2.set_title("Effective Rate vs. PCIe H2D Bottleneck")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle("Why Naive Dynamic Pinning Fails Below 2 MB", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "02_register_latency_sweep.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out}")


def plot_hugepage_compare():
    path = os.path.join(RESULTS_DIR, "hugepage_compare.csv")
    if not os.path.exists(path):
        print(f"[skip] {path} not found")
        return
    rows = list(csv.DictReader(open(path)))
    by_key = {(r["chunk_label"], r["backing"]): r for r in rows}
    chunks = []
    for r in rows:
        if r["chunk_label"] not in chunks:
            chunks.append(r["chunk_label"])

    p50_4k = [float(by_key[(c, "4KB")]["reg_p50_us"]) for c in chunks]
    p99_4k = [float(by_key[(c, "4KB")]["reg_p99_us"]) for c in chunks]
    p50_thp = [float(by_key[(c, "THP_2MB")]["reg_p50_us"]) for c in chunks]
    p99_thp = [float(by_key[(c, "THP_2MB")]["reg_p99_us"]) for c in chunks]
    eff_4k = [float(by_key[(c, "4KB")]["eff_gbps"]) for c in chunks]
    eff_thp = [float(by_key[(c, "THP_2MB")]["eff_gbps"]) for c in chunks]
    thp_pre = [float(by_key[(c, "THP_2MB")]["thp_before_pct"]) for c in chunks]
    thp_post = [float(by_key[(c, "THP_2MB")]["thp_after_reg_pct"]) for c in chunks]

    x = list(range(len(chunks)))
    w = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8))

    err_4k = [[0.0] * len(chunks), [max(0.0, h - l) for h, l in zip(p99_4k, p50_4k)]]
    err_thp = [[0.0] * len(chunks), [max(0.0, h - l) for h, l in zip(p99_thp, p50_thp)]]

    ax1.bar([i - w / 2 for i in x], p50_4k, w, yerr=err_4k, capsize=3,
            color=C_SLATE, label="4KB (MADV_NOHUGEPAGE)", edgecolor="white")
    ax1.bar([i + w / 2 for i in x], p50_thp, w, yerr=err_thp, capsize=3,
            color=C_GREEN, label="2MB THP (MADV_HUGEPAGE)", edgecolor="white")
    for i in range(len(chunks)):
        speedup = p50_4k[i] / p50_thp[i] if p50_thp[i] > 0 else 0
        top = max(p99_4k[i], p99_thp[i])
        ax1.text(x[i], top * 1.04, f"{speedup:.2f}x", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color=C_GREEN if speedup > 1.05 else C_SLATE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(chunks)
    ax1.set_ylabel("cudaHostRegister Latency (us, bar=P50, cap=P99)")
    ax1.set_ylim(0, max(max(p99_4k), max(p99_thp)) * 1.2)
    ax1.set_title("Register Latency: 4KB vs. 2MB THP")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    ax2.bar([i - w / 2 for i in x], eff_4k, w, color=C_SLATE, label="4KB (MADV_NOHUGEPAGE)", edgecolor="white")
    ax2.bar([i + w / 2 for i in x], eff_thp, w, color=C_GREEN, label="2MB THP (MADV_HUGEPAGE)", edgecolor="white")
    for i in range(len(chunks)):
        ax2.text(x[i] + w / 2, eff_thp[i] + 0.8, f"THP\n{thp_pre[i]:.0f}%->{thp_post[i]:.0f}%",
                 ha="center", va="bottom", fontsize=7.5, color="#166534")

    ax2.set_xticks(x)
    ax2.set_xticklabels(chunks)
    ax2.set_ylabel("Effective Pinning Rate (GB/s)")
    ax2.set_ylim(0, max(max(eff_4k), max(eff_thp)) * 1.28)
    ax2.set_title("Effective Pinning Rate & THP Integrity")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle("Impact of MADV_HUGEPAGE on Dynamic CUDA Pinning", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "03_hugepage_comparison.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out}")


def plot_pressure_timeline():
    path = os.path.join(RESULTS_DIR, "pressure_timeline.csv")
    if not os.path.exists(path):
        print(f"[skip] {path} not found")
        return
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return

    styles = {
        "static_pinned": ("Static Pinned (cudaHostAlloc)", C_RED, "-"),
        "pageable": ("Pageable (malloc)", C_SLATE, "--"),
        "reclaimable": ("2MB Reclaimable Prototype", C_GREEN, "-"),
    }

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.6), sharex=True)
    target_gb = float(rows[0]["neighbor_target_mb"]) / 1024.0

    for ax in axes:
        ax.axvspan(4.0, 16.0, color="#fee2e2", alpha=0.45, zorder=0)

    axes[0].text(10.0, 0.96, "Competing Neighbor Surge (4s - 16s)",
                 transform=axes[0].get_xaxis_transform(), ha="center", va="top",
                 fontsize=9, color="#991b1b", fontweight="bold")

    for mode in ["static_pinned", "pageable", "reclaimable"]:
        sub = [r for r in rows if r["mode"] == mode]
        if not sub:
            continue
        label, color, ls = styles[mode]
        t = [float(r["time_s"]) for r in sub]
        mem_gb = [float(r["mem_avail_mb"]) / 1024.0 for r in sub]
        nb_gb = [float(r["neighbor_alloc_mb"]) / 1024.0 for r in sub]
        h2d = [float(r["h2d_gbps"]) for r in sub]

        axes[0].plot(t, mem_gb, label=label, color=color, linestyle=ls, linewidth=2)
        axes[1].plot(t, nb_gb, label=label, color=color, linestyle=ls, linewidth=2)
        axes[2].plot(t, h2d, label=label, color=color, linestyle=ls, linewidth=2)

        # Highlight OOM kill if it happened
        oom_pts = [(float(r["time_s"]), float(r["neighbor_alloc_mb"]) / 1024.0)
                   for r in sub if r["neighbor_state"] == "OOM_KILLED"]
        if oom_pts:
            ox, oy = oom_pts[0]
            axes[1].scatter([ox], [oy], color=C_RED, marker="X", s=120, zorder=5)
            axes[1].annotate("OOM KILLED", (ox, oy), xytext=(ox + 0.4, oy + 0.5),
                             fontsize=8.5, fontweight="bold", color=C_RED)

    axes[1].axhline(target_gb, color=C_AMBER, linestyle=":", linewidth=1.6,
                    label=f"Neighbor Target ({target_gb:.1f} GiB)")

    axes[0].set_ylabel("MemAvailable (GiB)")
    axes[0].set_title("System Available Memory During Contention")
    axes[0].legend(loc="lower left", fontsize=8.5, frameon=True)

    axes[1].set_ylabel("Neighbor Alloc (GiB)")
    axes[1].set_title("Competing Neighbor Memory Obtained (Higher = Better Coexistence)")
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)

    axes[2].set_ylabel("PCIe H2D (GB/s)")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_title("Live Hot-Set PCIe H2D Throughput")
    axes[2].legend(loc="lower left", fontsize=8.5, frameon=True)

    fig.suptitle("Memory Contention Timeline: Static Pinned vs. Pageable vs. 2MB Reclaimable",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "04_pressure_timeline.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out}")


if __name__ == "__main__":
    plot_bandwidth()
    plot_register_sweep()
    plot_hugepage_compare()
    plot_pressure_timeline()
