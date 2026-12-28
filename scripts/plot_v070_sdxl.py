#!/usr/bin/env python3
"""Generate v0.7.0 SDXL 1.0 FP16 generic nn.Module offload comparison chart."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "docs" / "assets"


def load_rows(csv_path: Path) -> dict[tuple[str, str], dict]:
    rows = {}
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[(r["mode"].strip(), r["resident_cfg"].strip())] = r
    return rows


def plot_v070() -> None:
    csv_path = RESULTS / "v070_sdxl_bench.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")
    data = load_rows(csv_path)

    order = [
        ("diffusers_seq", "-", "diffusers\nseq_offload"),
        ("pageable", "0", "pageable\n0R + 79S"),
        ("elastic_pin", "0", "elastic_pin\n0R + 79S"),
        ("elastic_pin", "auto", "elastic_pin\n56R + 23S (auto)"),
    ]
    rows = [data[(m, c)] for m, c, _ in order]
    labels = [lbl for _, _, lbl in order]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.titleweight": "bold",
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.7), dpi=200)
    fig.patch.set_facecolor("white")

    c_diff = "#94a3b8"   # slate-400
    c_page = "#f59e0b"   # amber-500
    c_ep0 = "#2563eb"    # blue-600
    c_epa = "#059669"    # emerald-600
    colors = [c_diff, c_page, c_ep0, c_epa]
    edges = ["#64748b", "#d97706", "#1d4ed8", "#047857"]

    # ------------------------------------------------------------------
    # Panel A: Unhidden Transfer/Hook Overhead per Step above Compute Floor
    # ------------------------------------------------------------------
    ax = axes[0]
    steady = [float(r["steady_s_per_it"]) for r in rows]
    floor = min(steady)
    overhead = [max(0.0, s - floor) for s in steady]
    x = np.arange(len(labels))

    bars = ax.bar(x, overhead, width=0.56, color=colors, edgecolor=edges, linewidth=0.9, zorder=3)
    for rect, s, ov, r in zip(bars, steady, overhead, rows):
        y_top = ov + 0.035
        note = "compute floor" if ov < 0.005 else f"+{ov:.2f} s/it"
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            y_top,
            f"{note}\n({s:.2f} s/it)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_title("A. Unhidden Offload Overhead (1024x1024)", fontsize=11.3, pad=10)
    ax.set_ylabel("Extra Latency Above Compute Floor (s / step)", fontsize=9.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0, max(overhead) * 1.32)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        0.5,
        0.92,
        "0R+79S hides 4.86 GiB/step PCIe DMA (+0.04 s/it vs auto)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.1,
        color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eff6ff", edgecolor="#bfdbfe"),
    )

    # ------------------------------------------------------------------
    # Panel B: Denoise Peak VRAM vs Host RSS (GiB)
    # ------------------------------------------------------------------
    ax = axes[1]
    vram_gib = [float(r["peak_vram_denoise_mb"]) / 1024.0 for r in rows]
    rss_gib = [float(r["host_rss_mb"]) / 1024.0 for r in rows]
    w = 0.36

    bv = ax.bar(x - w / 2, vram_gib, width=w, color="#2563eb", edgecolor="#1d4ed8", linewidth=0.8,
                label="Denoise Peak VRAM (GiB)", zorder=3)
    br = ax.bar(x + w / 2, rss_gib, width=w, color="#0d9488", edgecolor="#0f766e", linewidth=0.8,
                label="Host Process RSS (GiB)", zorder=3)

    for rect, val in zip(bv, vram_gib):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.14, f"{val:.2f}",
                ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#1e3a8a")
    for rect, val in zip(br, rss_gib):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.14, f"{val:.2f}",
                ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#115e59")

    ax.axhline(5.63, color="#ef4444", linestyle=":", linewidth=1.2, zorder=2, label="GTX 1660 Ti Usable VRAM (5.63 GiB)")
    ax.set_title("B. Denoise VRAM vs Host RAM Footprint", fontsize=11.3, pad=10)
    ax.set_ylabel("Memory Footprint (GiB)", fontsize=9.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0, max(rss_gib) * 1.24)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Generated SDXL 1024x1024 Output & Lossless Parity Callout
    # ------------------------------------------------------------------
    ax = axes[2]
    sample_img = RESULTS / "sdxl_elastic_pin_auto.png"
    r_auto = data[("elastic_pin", "auto")]
    r_zero = data[("elastic_pin", "0")]

    if sample_img.exists():
        img = Image.open(sample_img).convert("RGB")
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#94a3b8")
            sp.set_linewidth(1.0)
        ax.set_title("C. SDXL 1024x1024 Output (MAE = 0.00)", fontsize=11.3, pad=10)
        badge = (
            f"elastic_pin auto (56R+23S) | 282.4s E2E\n"
            f"Trace Hit: {float(r_auto['trace_hit_rate_pct']):.1f}%  |  "
            f"Pool Hit: {float(r_auto['steady_pool_hit_rate_pct']):.2f}% (0R: {float(r_zero['steady_pool_hit_rate_pct']):.2f}%)\n"
            f"Pixel MAE vs diffusers_seq: {float(r_auto['img_mae_vs_ref']):.2f} (bit-exact parity)"
        )
        ax.text(
            0.5,
            0.03,
            badge,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", alpha=0.82, edgecolor="#38bdf8"),
        )
    else:
        ax.text(0.5, 0.5, "Sample image missing", ha="center", va="center")
        ax.axis("off")

    fig.suptitle(
        "libelasticpin v0.7.0: Generic nn.Module Offloading on SDXL 1.0 FP16 UNet (4.78 GiB, 79 Blocks) — GTX 1660 Ti 6 GiB",
        fontsize=12.4,
        fontweight="bold",
        y=0.99,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    ASSETS.mkdir(parents=True, exist_ok=True)
    out_path = ASSETS / "v070_sdxl_offload.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    plot_v070()
