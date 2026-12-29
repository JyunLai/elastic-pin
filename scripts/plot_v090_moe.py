"""Generate v0.9.0 OLMoE-1B-7B 3-Tier & CUDA Graph benchmark visualization."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_PATH = Path("docs/assets/v090_moe_slab_cache.png")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

labels = [
    "FP16 LRU\n3-Tier",
    "FP16 LFU\nGPU-Only",
    "FP16 LFU\nAuto Makespan",
    "NF4 1GB\n3-Tier Unfused",
    "NF4 1GB\n3-Tier Fused",
    "NF4 6GB\nFull Eager",
    "NF4 6GB\nCUDA Graph",
]
tok_s = [10.11, 11.97, 13.13, 20.81, 34.16, 50.78, 101.40]
vram_mb = [4424, 4400, 4424, 1964, 1964, 4204, 4226]
colors = ["#94a3b8", "#64748b", "#475569", "#60a5fa", "#2563eb", "#10b981", "#059669"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
fig.patch.set_facecolor("white")

x = np.arange(len(labels))
bars = ax1.bar(x, tok_s, color=colors, width=0.62, edgecolor="#1e293b", linewidth=0.7)
ax1.set_title("OLMoE-1B-7B Decode Throughput (GTX 1660 Ti 6 GiB)", fontsize=11.5, fontweight="bold", pad=10)
ax1.set_ylabel("Decode Speed (tok/s)", fontsize=10, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=8.3)
ax1.set_ylim(0, 118)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

for bar, v in zip(bars, tok_s):
    mult = v / tok_s[0]
    ax1.text(
        bar.get_x() + bar.get_width() / 2.0,
        v + 1.8,
        f"{v:.1f}\n({mult:.1f}x)",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#0f172a",
    )

ms_tok = [1000.0 / v for v in tok_s]
offsets = [
    (-540, -1.5),
    (-580, -3.5),
    (-640, -7.5),
    (85, 2.0),
    (85, -5.0),
    (-750, 2.5),
    (-800, -4.0),
]
for (vr, ms, lbl, c, (dx, dy)) in zip(vram_mb, ms_tok, labels, colors, offsets):
    ax2.scatter(vr, ms, s=150, color=c, edgecolor="#0f172a", linewidth=0.9, zorder=4)
    ax2.annotate(
        f"{lbl.replace(chr(10), ' ')}\n({ms:.1f} ms | {vr} MiB)",
        xy=(vr, ms),
        xytext=(vr + dx, ms + dy),
        fontsize=7.8,
        color="#0f172a",
        arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7),
    )

ax2.set_title("Decode Latency vs Peak VRAM (Lower-Left is Better)", fontsize=11.5, fontweight="bold", pad=10)
ax2.set_xlabel("Peak GPU VRAM (MiB)", fontsize=10, fontweight="bold")
ax2.set_ylabel("Per-Token Decode Latency (ms/tok)", fontsize=10, fontweight="bold")
ax2.set_xlim(1500, 4850)
ax2.set_ylim(0, 110)
ax2.grid(True, linestyle="--", alpha=0.35)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.suptitle(
    "libelasticpin v0.9.0 — 3-Tier MoE Slab Cache, Fused Top-K NF4 Triton & CUDA Graphs",
    fontsize=12.5,
    fontweight="bold",
    y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(OUT_PATH)
print(f"[OK] Saved {OUT_PATH}")
