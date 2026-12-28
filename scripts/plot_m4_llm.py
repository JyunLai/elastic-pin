#!/usr/bin/env python3
import argparse
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
})


def plot_m4(csv_path: str, out_path: str):
    if not os.path.exists(csv_path):
        print(f"[skip] {csv_path} not found")
        return

    rows = list(csv.DictReader(open(csv_path)))
    by_key = {(r["config"], r["backend"]): r for r in rows}

    configs = [c for c in ["auto", "0"] if (c, "pageable") in by_key and (c, "elastic_pin") in by_key]
    if not configs:
        print(f"[skip] Incomplete rows in {csv_path}")
        return

    sample = rows[0]
    model_short = sample["model"].split("/")[-1]
    gpu_name = sample["gpu_name"].replace("NVIDIA GeForce ", "")
    vram_total = float(sample["vram_total_mb"])
    model_fp16_mb = float(sample["model_fp16_mb"]) if "model_fp16_mb" in sample and sample["model_fp16_mb"] else 6170.0
    model_fp16_gb = model_fp16_mb * (1024.0 * 1024.0) / 1e9

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # --- Left Panel: End-to-End Generation Throughput (tok/s) ---
    x = np.arange(len(configs))
    width = 0.34
    pag_tps = [float(by_key[(c, "pageable")]["tokens_per_sec"]) for c in configs]
    ep_tps = [float(by_key[(c, "elastic_pin")]["tokens_per_sec"]) for c in configs]

    xlabels = []
    for c in configs:
        r = by_key[(c, "elastic_pin")]
        res_l = int(r["resident_layers"])
        str_l = int(r["streamed_layers"])
        gib_tok = float(r["streamed_mb_per_tok"]) / 1024.0
        tag = "Hybrid Auto" if c == "auto" else "Full Streaming (0 Resident)"
        xlabels.append(f"{tag}\n({res_l}R + {str_l}S | {gib_tok:.2f} GiB/tok)")

    ax1.bar(x - width / 2, pag_tps, width, label="Pageable mmap Offload", color="#64748b", edgecolor="white")
    ax1.bar(x + width / 2, ep_tps, width, label="libelasticpin (2MB THP + Double-Buf)", color="#2563eb", edgecolor="white")

    ymax = max(pag_tps + ep_tps)
    for i in range(len(configs)):
        speedup = ep_tps[i] / max(pag_tps[i], 1e-6)
        ax1.text(x[i] - width / 2, pag_tps[i] + ymax * 0.025, f"{pag_tps[i]:.2f}\ntok/s",
                 ha="center", va="bottom", fontsize=9, color="#475569")
        ax1.text(x[i] + width / 2, ep_tps[i] + ymax * 0.025, f"{ep_tps[i]:.2f} tok/s\n({speedup:.2f}x faster)",
                 ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1d4ed8")

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylabel("Generation Speed (tokens / sec, Higher = Better)")
    ax1.set_ylim(0, ymax * 1.32)
    ax1.set_title("End-to-End Real LLM Generation Speed")
    ax1.legend(loc="upper right", fontsize=8.8, frameon=True)

    # --- Right Panel: VRAM Budget Compression vs Full Model Size ---
    bar_labels = ["Full FP16\nWeights"] + [
        "Hybrid Auto\nPeak VRAM" if c == "auto" else "Full Streaming\nPeak VRAM"
        for c in configs
    ]
    bar_vals = [model_fp16_mb] + [float(by_key[(c, "elastic_pin")]["peak_vram_mb"]) for c in configs]
    bar_colors = ["#dc2626", "#2563eb", "#16a34a"][:len(bar_vals)]

    bx = np.arange(len(bar_vals))
    ax2.bar(bx, bar_vals, width=0.5, color=bar_colors, edgecolor="white")
    ax2.axhline(vram_total, color="#b91c1c", linestyle="--", linewidth=1.6,
                label=f"{gpu_name} VRAM Limit ({vram_total:.0f} MiB)")

    for i, v in enumerate(bar_vals):
        if i == 0:
            ratio = v / max(vram_total, 1.0)
            lbl = f"{v:.0f} MiB\n({ratio:.1f}x VRAM, OOM)"
            col = "#b91c1c"
        else:
            pct = v / vram_total * 100.0
            lbl = f"{v:.0f} MiB\n({pct:.0f}% of VRAM)"
            col = bar_colors[i]
        ax2.text(i, v + max(bar_vals) * 0.025, lbl, ha="center", va="bottom",
                 fontsize=9, fontweight="bold" if i > 0 else "normal", color=col)

    ax2.set_xticks(bx)
    ax2.set_xticklabels(bar_labels)
    ax2.set_ylabel("GPU VRAM Usage (MiB)")
    ax2.set_ylim(0, max(bar_vals + [vram_total]) * 1.25)
    ax2.set_title(f"VRAM Footprint vs. {model_fp16_gb:.2f} GB FP16 Model")
    ax2.legend(loc="upper right", fontsize=8.8, frameon=True)

    fig.suptitle(f"Milestone 4: Real HuggingFace LLM Offloading ({model_short} FP16 on {gpu_name})",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/m4_llm_offload.csv")
    parser.add_argument("--out", default="results/plots/10_m4_llm_offload.png")
    args = parser.parse_args()
    plot_m4(args.csv, args.out)
