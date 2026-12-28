#!/usr/bin/env python3
"""Generate v0.6.0 WeightCodec comparison chart (FP16 vs NF4 g64 vs AWQ g128)."""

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
FP16_0R_TPS = 0.81
FP16_AUTO_TPS = 0.97
FP16_ARENA_GIB = 12.15
FP16_0R_PINNED_GIB = 12046.0 / 1024.0
FP16_AUTO_PINNED_GIB = 11532.0 / 1024.0
FP16_0R_HIT = 96.01
FP16_AUTO_HIT = 99.62


def load_rows(csv_path: Path) -> dict[tuple[str, str], dict]:
    rows = {}
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[(r["codec"].strip().lower(), r["config"].strip().lower())] = r
    return rows


def plot_v060() -> None:
    csv_path = RESULTS / "v060_codec_bench.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")
    data = load_rows(csv_path)

    r_nf4_0 = data[("nf4", "0")]
    r_nf4_auto = data[("nf4", "auto")]
    r_awq_0 = data[("awq", "0")]
    r_awq_auto = data[("awq", "auto")]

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

    c_fp16 = "#94a3b8"   # slate-400
    c_nf4 = "#2563eb"    # blue-600
    c_awq = "#059669"    # emerald-600
    c_slate = "#334155"

    # ------------------------------------------------------------------
    # Panel A: Decode Throughput (tok/s) — Full Stream vs Auto Hybrid
    # ------------------------------------------------------------------
    ax = axes[0]
    groups = ["0R + 28S\n(Full Streaming)", "Auto Hybrid\n(VRAM + Stream)"]
    x = np.arange(len(groups))
    w = 0.25

    v_fp16 = [FP16_0R_TPS, FP16_AUTO_TPS]
    v_nf4 = [float(r_nf4_0["tokens_per_sec"]), float(r_nf4_auto["tokens_per_sec"])]
    v_awq = [float(r_awq_0["tokens_per_sec"]), float(r_awq_auto["tokens_per_sec"])]

    b1 = ax.bar(x - w, v_fp16, width=w, color=c_fp16, edgecolor="#64748b", linewidth=0.8,
                label="FP16 DenseCodec (v0.3.2)", zorder=3)
    b2 = ax.bar(x, v_nf4, width=w, color=c_nf4, edgecolor="#1d4ed8", linewidth=0.8,
                label="NF4 g64 (on-the-fly)", zorder=3)
    b3 = ax.bar(x + w, v_awq, width=w, color=c_awq, edgecolor="#047857", linewidth=0.8,
                label="AWQ g128 (zero-repack)", zorder=3)

    for rect, val in zip(b1, v_fp16):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.10, f"{val:.2f}",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=c_slate)
    for rect, val, base in zip(b2, v_nf4, v_fp16):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.10, f"{val:.2f}\n({val/base:.2f}x)",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1e3a8a")
    for rect, val, base in zip(b3, v_awq, v_fp16):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.10, f"{val:.2f}\n({val/base:.2f}x)",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#065f46")

    ax.set_title("A. Qwen2.5-7B Decode Throughput", fontsize=11.5, pad=10)
    ax.set_ylabel("Tokens / sec (higher is better)", fontsize=9.8)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.5)
    ax.set_ylim(0, max(v_awq) * 1.25)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Arena Footprint & Auto-Packed Resident Layers on 6 GiB VRAM
    # ------------------------------------------------------------------
    ax = axes[1]
    codecs = ["FP16\n(DenseCodec)", "NF4 g64\n(NF4Codec)", "AWQ g128\n(AWQCodec)"]
    arenas = [FP16_ARENA_GIB, float(r_nf4_0["arena_gib"]), float(r_awq_0["arena_gib"])]
    ratios = [1.0, float(r_nf4_0["compression_ratio"]), float(r_awq_0["compression_ratio"])]
    splits = [
        "2R + 26S",
        f"{r_nf4_auto['resident_layers']}R + {r_nf4_auto['streamed_layers']}S",
        f"{r_awq_auto['resident_layers']}R + {r_awq_auto['streamed_layers']}S",
    ]
    colors_b = [c_fp16, c_nf4, c_awq]
    edges_b = ["#64748b", "#1d4ed8", "#047857"]

    x2 = np.arange(len(codecs))
    bb = ax.bar(x2, arenas, width=0.52, color=colors_b, edgecolor=edges_b, linewidth=0.9, zorder=3)
    for rect, val, cr, sp in zip(bb, arenas, ratios, splits):
        extra = f"\n({cr:.2f}x smaller)" if cr > 1.0 else "\n(baseline)"
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.30, f"{val:.2f} GiB{extra}\nauto: {sp}",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0f172a")

    ax.set_title("B. Arena Size & Auto VRAM Residency", fontsize=11.5, pad=10)
    ax.set_ylabel("2 MiB-Aligned Arena Size (GiB)", fontsize=9.8)
    ax.set_xticks(x2)
    ax.set_xticklabels(codecs, fontsize=9.5)
    ax.set_ylim(0, FP16_ARENA_GIB * 1.26)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel C: Pinned Host RAM Footprint & Cache Hit Rate
    # ------------------------------------------------------------------
    ax = axes[2]
    labels_c = ["FP16\n0R", "FP16\nauto", "NF4\n0R", "NF4\nauto", "AWQ\n0R", "AWQ\nauto"]
    pinned_gib = [
        FP16_0R_PINNED_GIB,
        FP16_AUTO_PINNED_GIB,
        float(r_nf4_0["pinned_mb"]) / 1024.0,
        float(r_nf4_auto["pinned_mb"]) / 1024.0,
        float(r_awq_0["pinned_mb"]) / 1024.0,
        float(r_awq_auto["pinned_mb"]) / 1024.0,
    ]
    hits = [
        FP16_0R_HIT,
        FP16_AUTO_HIT,
        float(r_nf4_0["hit_rate_pct"]),
        float(r_nf4_auto["hit_rate_pct"]),
        float(r_awq_0["hit_rate_pct"]),
        float(r_awq_auto["hit_rate_pct"]),
    ]
    colors_c = [c_fp16, c_fp16, c_nf4, c_nf4, c_awq, c_awq]
    edges_c = ["#64748b", "#64748b", "#1d4ed8", "#1d4ed8", "#047857", "#047857"]

    x3 = np.arange(len(labels_c))
    bc = ax.bar(x3, pinned_gib, width=0.60, color=colors_c, edgecolor=edges_c, linewidth=0.8, zorder=3)
    for rect, val, hr in zip(bc, pinned_gib, hits):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.25, f"{val:.2f} GiB\n{hr:.2f}% hit",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f172a")

    ax.set_title("C. Pinned Host RAM & Slab Hit Rate", fontsize=11.5, pad=10)
    ax.set_ylabel("Active Pinned Slab Pool (GiB)", fontsize=9.8)
    ax.set_xticks(x3)
    ax.set_xticklabels(labels_c, fontsize=8.8)
    ax.set_ylim(0, max(pinned_gib) * 1.24)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "libelasticpin v0.6.0: Pluggable WeightCodec Comparison (Dense FP16 vs NF4 g64 vs Zero-Repack AWQ g128) — Qwen2.5-7B on GTX 1660 Ti",
        fontsize=12.4, fontweight="bold", y=0.99, color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    ASSETS.mkdir(parents=True, exist_ok=True)
    out_path = ASSETS / "v060_codec_comparison.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    plot_v060()
