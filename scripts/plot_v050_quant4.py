#!/usr/bin/env python3
"""Generate v0.5.0 NF4 quantization & 14B overload comparison charts."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "docs" / "assets"

# v0.3.2 Qwen2.5-7B-Instruct FP16 reference baselines (GTX 1660 Ti 6 GiB / 15 GiB RAM)
V032_7B_FP16_0R_TPS = 0.81
V032_7B_FP16_AUTO_TPS = 0.97
HOST_RAM_GIB = 15.0


def load_rows(csv_path: Path) -> dict[tuple[str, str, str], dict]:
    rows = {}
    with csv_path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            model_short = "7B" if "7B" in r["model"] else ("14B" if "14B" in r["model"] else r["model"])
            key = (model_short, r["dtype"].strip().lower(), r["config"].strip().lower())
            rows[key] = r
    return rows


def plot_v050() -> None:
    csv_path = RESULTS / "v050_quant4_bench.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing benchmark CSV: {csv_path}")

    data = load_rows(csv_path)

    r_7b_nf4_0 = data[("7B", "nf4", "0")]
    r_7b_nf4_auto = data[("7B", "nf4", "auto")]
    r_14b_nf4_0 = data[("14B", "nf4", "0")]
    r_14b_nf4_auto = data[("14B", "nf4", "auto")]
    r_14b_fp16_0 = data[("14B", "fp16", "0")]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.titleweight": "bold",
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.6), dpi=200)
    fig.patch.set_facecolor("white")

    c_fp16 = "#94a3b8"      # slate-400
    c_nf4_0 = "#2563eb"     # blue-600
    c_nf4_auto = "#059669"  # emerald-600
    c_warn = "#dc2626"      # red-600
    c_amber = "#d97706"     # amber-600

    # ------------------------------------------------------------------
    # Panel A: Generation Throughput (tok/s)
    # ------------------------------------------------------------------
    ax = axes[0]
    models = ["Qwen2.5-7B\n(28 Layers)", "Qwen2.5-14B\n(48 Layers)"]
    x = np.arange(len(models))
    w = 0.25

    fp16_0_tps = [V032_7B_FP16_0R_TPS, float(r_14b_fp16_0["tokens_per_sec"])]
    nf4_0_tps = [float(r_7b_nf4_0["tokens_per_sec"]), float(r_14b_nf4_0["tokens_per_sec"])]
    nf4_auto_tps = [float(r_7b_nf4_auto["tokens_per_sec"]), float(r_14b_nf4_auto["tokens_per_sec"])]

    b1 = ax.bar(x - w, fp16_0_tps, width=w, color=c_fp16, edgecolor="#64748b", linewidth=0.8,
                label="FP16 (0R Full Stream)", zorder=3)
    b2 = ax.bar(x, nf4_0_tps, width=w, color=c_nf4_0, edgecolor="#1d4ed8", linewidth=0.8,
                label="NF4 g64 (0R Full Stream)", zorder=3)
    b3 = ax.bar(x + w, nf4_auto_tps, width=w, color=c_nf4_auto, edgecolor="#047857", linewidth=0.8,
                label="NF4 g64 (Auto Hybrid VRAM)", zorder=3)

    # Reference marker for 7B FP16 Auto Hybrid (v0.3.2)
    ax.hlines(V032_7B_FP16_AUTO_TPS, x[0] - 1.55 * w, x[0] - 0.45 * w,
              colors="#334155", linestyles="--", linewidth=1.4, zorder=4)
    ax.text(x[0] - w, V032_7B_FP16_AUTO_TPS + 0.14, f"FP16 Auto\n{V032_7B_FP16_AUTO_TPS:.2f}",
            ha="center", va="bottom", fontsize=7.8, color="#334155", fontweight="bold")

    # Value + speedup labels
    for rect, val in zip(b1, fp16_0_tps):
        lbl = f"{val:.3f}" if val < 0.2 else f"{val:.2f}"
        y_off = 0.12 if val < 0.2 else -0.02
        va = "bottom" if val < 0.2 else "top"
        col = "#334155" if val < 0.2 else "white"
        ax.text(rect.get_x() + rect.get_width() / 2, val + y_off, lbl,
                ha="center", va=va, fontsize=8.5, fontweight="bold", color=col)

    speedups_0 = [nf4_0_tps[0] / fp16_0_tps[0], nf4_0_tps[1] / fp16_0_tps[1]]
    for rect, val, sp in zip(b2, nf4_0_tps, speedups_0):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.12, f"{val:.2f}\n({sp:.1f}x)",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a")

    speedups_auto = [nf4_auto_tps[0] / V032_7B_FP16_AUTO_TPS, nf4_auto_tps[1] / fp16_0_tps[1]]
    auto_note = [f"{nf4_auto_tps[0]:.2f}\n({speedups_auto[0]:.1f}x vs Auto)",
                 f"{nf4_auto_tps[1]:.2f}\n({speedups_auto[1]:.1f}x vs FP16)"]
    for rect, val, txt in zip(b3, nf4_auto_tps, auto_note):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.12, txt,
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#065f46")

    ax.set_title("A. Decode Throughput (FP16 vs NF4)", fontsize=11.5, pad=10)
    ax.set_ylabel("Tokens / sec (higher is better)", fontsize=9.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.5)
    ax.set_ylim(0, max(nf4_auto_tps) * 1.24)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Arena Footprint vs 15 GiB Host RAM & PCIe 3.0 Saturation
    # ------------------------------------------------------------------
    ax = axes[1]
    arena_7b_nf4 = float(r_7b_nf4_0["arena_gib"])
    arena_7b_fp16 = arena_7b_nf4 * float(r_7b_nf4_0["compression_ratio"])
    arena_14b_nf4 = float(r_14b_nf4_0["arena_gib"])
    arena_14b_fp16 = float(r_14b_fp16_0["arena_gib"])

    x2 = np.arange(2)
    w2 = 0.32
    fp16_arenas = [arena_7b_fp16, arena_14b_fp16]
    nf4_arenas = [arena_7b_nf4, arena_14b_nf4]
    ratios = [float(r_7b_nf4_0["compression_ratio"]), float(r_14b_nf4_0["compression_ratio"])]
    bw_nf4 = [float(r_7b_nf4_0["eff_h2d_gbps"]), float(r_14b_nf4_0["eff_h2d_gbps"])]

    ba = ax.bar(x2 - w2 / 2, fp16_arenas, width=w2, color=c_fp16, edgecolor="#64748b", linewidth=0.8,
                label="FP16 Arena", zorder=3)
    bb = ax.bar(x2 + w2 / 2, nf4_arenas, width=w2, color=c_nf4_0, edgecolor="#1d4ed8", linewidth=0.8,
                label="NF4 g64 Arena", zorder=3)

    ax.axhline(HOST_RAM_GIB, color=c_warn, linestyle="--", linewidth=1.6, zorder=4,
               label=f"Usable Host RAM (~{HOST_RAM_GIB:.0f} GiB)")
    ax.text(0.02, HOST_RAM_GIB + 0.55, "RAM Overload Boundary (15 GiB)",
            fontsize=8.2, color=c_warn, fontweight="bold", ha="left")

    for rect, val in zip(ba, fp16_arenas):
        extra = "\n(1.64x RAM!)" if val > HOST_RAM_GIB else ""
        col = c_warn if val > HOST_RAM_GIB else "#334155"
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.45, f"{val:.2f} GiB{extra}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)

    for rect, val, cr, bw in zip(bb, nf4_arenas, ratios, bw_nf4):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.45,
                f"{val:.2f} GiB\n({cr:.2f}x smaller)\n{bw:.2f} GB/s H2D",
                ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#1e3a8a")

    ax.set_title("B. Arena Footprint & PCIe 3.0 Saturation", fontsize=11.5, pad=10)
    ax.set_ylabel("2 MiB-Aligned Arena Size (GiB)", fontsize=9.8)
    ax.set_xticks(x2)
    ax.set_xticklabels(models, fontsize=9.5)
    ax.set_ylim(0, arena_14b_fp16 * 1.22)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: 14B Cache Hit Rate & Zero-OOM Watermark Survival
    # ------------------------------------------------------------------
    ax = axes[2]
    cfgs = [
        "14B NF4\n0R+48S",
        "14B NF4\n7R+41S (Auto)",
        "14B FP16\n0R+48S (Overload)",
    ]
    hit_rates = [
        float(r_14b_nf4_0["hit_rate_pct"]),
        float(r_14b_nf4_auto["hit_rate_pct"]),
        float(r_14b_fp16_0["hit_rate_pct"]),
    ]
    pinned_gib = [
        float(r_14b_nf4_0["pinned_mb"]) / 1024.0,
        float(r_14b_nf4_auto["pinned_mb"]) / 1024.0,
        float(r_14b_fp16_0["pinned_mb"]) / 1024.0,
    ]
    avail_gib = [
        float(r_14b_nf4_0["mem_avail_mb"]) / 1024.0,
        float(r_14b_nf4_auto["mem_avail_mb"]) / 1024.0,
        float(r_14b_fp16_0["mem_avail_mb"]) / 1024.0,
    ]
    theory_cyclic = (pinned_gib[2] / arena_14b_fp16) * 100.0  # ~46.77%

    x3 = np.arange(len(cfgs))
    colors3 = [c_nf4_0, c_nf4_auto, c_amber]
    edges3 = ["#1d4ed8", "#047857", "#b45309"]
    bc = ax.bar(x3, hit_rates, width=0.52, color=colors3, edgecolor=edges3, linewidth=0.9, zorder=3)

    # Theoretical CYCLIC_MIN upper bound marker on the 14B FP16 overload bar
    ax.hlines(theory_cyclic, x3[2] - 0.34, x3[2] + 0.34,
              colors=c_warn, linestyles="--", linewidth=1.8, zorder=4,
              label=f"CYCLIC_MIN Bound ({theory_cyclic:.2f}%)")

    for i, (rect, hr, pin, av) in enumerate(zip(bc, hit_rates, pinned_gib, avail_gib)):
        top_txt = f"{hr:.2f}%"
        if i == 2:
            top_txt += f"\n(vs {theory_cyclic:.2f}% bound)"
        ax.text(rect.get_x() + rect.get_width() / 2, hr + 2.2, top_txt,
                ha="center", va="bottom", fontsize=8.6, fontweight="bold",
                color=("#92400e" if i == 2 else "#0f172a"))
        # Inside-bar telemetry box
        inside_txt = f"Pinned: {pin:.2f} GiB\nAvail: {av:.2f} GiB\n0 OOM"
        ax.text(rect.get_x() + rect.get_width() / 2, hr * 0.45, inside_txt,
                ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")

    ax.set_title("C. 14B Cache Hit Rate & OOM Survival", fontsize=11.5, pad=10)
    ax.set_ylabel("Pinned Slab Cache Hit Rate (%)", fontsize=9.8)
    ax.set_xticks(x3)
    ax.set_xticklabels(cfgs, fontsize=9.0)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "libelasticpin v0.5.0: NF4 (g64) Quantized Streaming & 24.66 GiB Overload Survival on GTX 1660 Ti (6 GiB VRAM / 15 GiB RAM)",
        fontsize=12.8, fontweight="bold", y=0.99, color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    ASSETS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_assets = ASSETS / "v050_quant4_comparison.png"
    out_results = RESULTS / "v050_quant4_comparison.png"
    fig.savefig(out_assets, dpi=200)
    fig.savefig(out_results, dpi=200)
    plt.close(fig)
    print(f"[OK] Saved:\n  - {out_assets}\n  - {out_results}")


if __name__ == "__main__":
    plot_v050()
