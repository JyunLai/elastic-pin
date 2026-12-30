"""Generate v0.9.1 Generic MoE (Qwen1.5-MoE) & Fused AWQ benchmark visualization."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IN_JSON = Path("results/v091_generic_moe_summary.json")
OUT_PATH = Path("docs/assets/v091_generic_moe.png")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

if not IN_JSON.exists():
    raise FileNotFoundError(f"Run benchmarks/bench_generic_moe.py first to generate {IN_JSON}")

data = json.loads(IN_JSON.read_text(encoding="utf-8"))
e2e = data["e2e_qwen15_moe"]
awq = data["awq_microbench"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=160)
fig.patch.set_facecolor("white")

# --- Left Panel: Qwen1.5-MoE-A2.7B-Chat Shared-Expert x Tier-2 DMA Overlap ---
runs = e2e["runs"]
r_labels = []
r_tps = []
r_ms = []
r_colors = []
for r in runs:
    tag = "Serial\n(Overlap OFF)" if not r["overlap_on"] else "DMA Overlap\n(Overlap ON)"
    r_labels.append(f"Round {r['round']}\n{tag}")
    r_tps.append(r["tok_s"])
    r_ms.append(r["ms_tok"])
    r_colors.append("#64748b" if not r["overlap_on"] else "#2563eb")

x1 = np.arange(len(r_labels))
bars1 = ax1.bar(x1, r_tps, color=r_colors, width=0.58, edgecolor="#1e293b", linewidth=0.8)
ax1.set_title(
    f"Qwen1.5-MoE-A2.7B-Chat (14.3B) on {e2e['gpu']} (6 GiB)\n"
    f"Default Auto ({e2e['vram_slots']}/{e2e['total_experts']} T1 Slots, Parity diff={e2e['parity_max_diff']:.1e})",
    fontsize=10.5,
    fontweight="bold",
    pad=10,
)
ax1.set_ylabel("Decode Throughput (tok/s)", fontsize=10, fontweight="bold")
ax1.set_xticks(x1)
ax1.set_xticklabels(r_labels, fontsize=8.8)
ax1.set_ylim(0, max(r_tps) * 1.28)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

for idx, (bar, tps, ms) in enumerate(zip(bars1, r_tps, r_ms)):
    delta_txt = ""
    if runs[idx]["overlap_on"] and idx > 0 and not runs[idx - 1]["overlap_on"]:
        saved = r_ms[idx - 1] - ms
        pct = (tps / r_tps[idx - 1] - 1.0) * 100.0
        delta_txt = f"\n(-{saved:.2f} ms, +{pct:.1f}%)"
    ax1.text(
        bar.get_x() + bar.get_width() / 2.0,
        tps + 0.5,
        f"{tps:.2f} tok/s\n({ms:.2f} ms){delta_txt}",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#0f172a",
    )

ax1.text(
    0.02,
    0.96,
    f"Standalone 24L shared_expert: {e2e['shared_expert_ms']:.2f} ms/tok ({e2e['shared_expert_mib']:.0f} MiB FP16)",
    transform=ax1.transAxes,
    ha="left",
    va="top",
    fontsize=8.0,
    color="#334155",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8),
)

# --- Right Panel: AWQ Kernel Bandwidth & Latency (Qwen3-30B-A3B Shape) ---
k_labels = [
    "Unfused\nDequant+MM\n(8 Experts)",
    "Unfused\nAWQ GEMV Loop\n(8 Experts)",
    "Fused AWQ\nMoE SwiGLU\n(2 Kernels)",
    "Coalesced\nDense GEMV\n(2048->4096)",
]
k_gbs = [
    awq["unfused_dequant_gb_s"],
    awq["unfused_gemv_gb_s"],
    awq["fused_moe_gb_s"],
    awq["dense_gemv_gb_s"],
]
k_ms = [
    awq["unfused_dequant_ms"],
    awq["unfused_gemv_ms"],
    awq["fused_moe_ms"],
    awq["dense_gemv_ms"],
]
k_colors = ["#94a3b8", "#60a5fa", "#059669", "#0ea5e9"]

x2 = np.arange(len(k_labels))
bars2 = ax2.bar(x2, k_gbs, color=k_colors, width=0.58, edgecolor="#1e293b", linewidth=0.8)
ax2.set_title(
    f"SM 7.5 AWQ Kernel Effective Bandwidth ({awq['shape']})\n"
    f"Fused SwiGLU: {awq['speedup_vs_dequant']:.2f}x vs Dequant, {awq['speedup_vs_gemv_loop']:.2f}x vs GEMV Loop",
    fontsize=10.5,
    fontweight="bold",
    pad=10,
)
ax2.set_ylabel("Effective Weight Bandwidth (GB/s)", fontsize=10, fontweight="bold")
ax2.set_xticks(x2)
ax2.set_xticklabels(k_labels, fontsize=8.5)
ax2.set_ylim(0, max(k_gbs) * 1.28)
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

for idx, (bar, gbs, ms) in enumerate(zip(bars2, k_gbs, k_ms)):
    unit = "ms" if idx == 3 else "ms/layer"
    fmt_ms = f"{ms:.4f}" if idx == 3 else f"{ms:.3f}"
    ax2.text(
        bar.get_x() + bar.get_width() / 2.0,
        gbs + 2.0,
        f"{gbs:.1f} GB/s\n({fmt_ms} {unit})",
        ha="center",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color="#0f172a",
    )

fig.suptitle(
    "Elastic-Pin v0.9.1 — Generic MoE Shared-Expert × DMA Overlap & Fused AWQ Kernels",
    fontsize=12.5,
    fontweight="bold",
    y=0.99,
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(OUT_PATH, dpi=160)
print(f"[OK] Saved {OUT_PATH}")
