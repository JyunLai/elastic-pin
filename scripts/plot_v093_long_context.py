"""Generate v0.9.3 Long-Context INT4, MoE-KV Rebalance & Quest Sparse chart."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IN_V093 = Path("results/v093_long_context.json")
IN_V092 = Path("results/v092_long_context_moe_summary.json")
OUT_PATH = Path("docs/assets/v093_long_context_sparse.png")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

data = json.loads(IN_V093.read_text(encoding="utf-8"))
gpu = data["env"].get("gpu_name", "GTX 1660 Ti")


def get_run(suite: str, label: str) -> dict:
    for r in data["suites"][suite]["runs"]:
        if r["label"] == label:
            return r
    raise KeyError(f"Missing {suite}/{label} in {IN_V093}")


v092_32k = 3.56
if IN_V092.exists():
    d92 = json.loads(IN_V092.read_text(encoding="utf-8"))
    for row in d92.get("niah_e2e", []):
        if row.get("context_label") == "32K":
            v092_32k = float(row["decode_tok_s"])
            break

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), dpi=160)
fig.patch.set_facecolor("white")

# Left Panel: 32K NIAH Decode Progression (v0.9.2 -> M1 -> M2 -> M3)
r_m1 = get_run("32k-m1-m2-m3", "m1-int4-dense")
r_m2a = get_run("32k-m1-m2-m3", "m2a-promote-only")
r_m2b = get_run("32k-m1-m2-m3", "m2b-rebalance-dense")
r_off64 = get_run("32k-offload", "m3-offload-sparse-k64")
r_sp128 = get_run("32k-m1-m2-m3", "m3-resident-sparse-k128")
r_sp64 = get_run("32k-m1-m2-m3", "m3-resident-sparse-k64")

labels1 = [
    "v0.9.2\nINT8\n(0/24)",
    "M1\nINT4\n(1/24)",
    "M2-A\nPromote\n(5/24)",
    "M2-B\nRebal.\n(24/24)",
    "M3 Off.\nK=64\n(5/24)",
    "M3 Res.\nK=128\n(24/24)",
    "M3 Res.\nK=64\n(24/24)",
]
vals1 = [
    v092_32k,
    r_m1["decode_tok_s"],
    r_m2a["decode_tok_s"],
    r_m2b["decode_tok_s"],
    r_off64["decode_tok_s"],
    r_sp128["decode_tok_s"],
    r_sp64["decode_tok_s"],
]
colors1 = ["#94a3b8", "#60a5fa", "#38bdf8", "#2563eb", "#0d9488", "#10b981", "#059669"]

x1 = np.arange(len(labels1))
bars1 = ax1.bar(x1, vals1, width=0.60, color=colors1, edgecolor="#0f172a", linewidth=0.8)
ax1.set_title(
    f"32K NIAH Decode Progression (All PASS, ctx=30,761)\n"
    f"Qwen1.5-MoE-A2.7B-Chat on {gpu} (6 GiB VRAM)",
    fontsize=10.4, fontweight="bold", pad=10,
)
ax1.set_ylabel("Decode Throughput (tok/s, higher is better)", fontsize=9.6, fontweight="bold")
ax1.set_xticks(x1)
ax1.set_xticklabels(labels1, fontsize=8.4)
ax1.set_ylim(0, max(vals1) * 1.26)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

for i, (bar, v) in enumerate(zip(bars1, vals1)):
    sp = v / v092_32k
    txt = f"{v:.2f}\n(base)" if i == 0 else f"{v:.2f}\n({sp:.2f}x)"
    ax1.text(
        bar.get_x() + bar.get_width() / 2.0, v + max(vals1) * 0.02,
        txt, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0f172a",
    )

# Right Panel: Offloaded & 64K Hybrid Sparse (Throughput vs KV PCIe H2D)
r_32d = get_run("32k-offload", "m2a-dense-offload")
r_32s = get_run("32k-offload", "m3-offload-sparse-k64")
r_64d = get_run("64k-hybrid", "64k-dense-baseline")
r_64s128 = get_run("64k-hybrid", "m3-64k-hybrid-sparse-k128")
r_64s64 = get_run("64k-hybrid", "m3-64k-hybrid-sparse-k64")

labels2 = [
    "32K Offload\nDense\n(5/24)",
    "32K Offload\nSparse K=64\n(5/24)",
    "64K Hybrid\nDense\n(14/24)",
    "64K Hybrid\nSparse K=128\n(14/24)",
    "64K Hybrid\nSparse K=64\n(14/24)",
]
tps2 = [
    r_32d["decode_tok_s"], r_32s["decode_tok_s"],
    r_64d["decode_tok_s"], r_64s128["decode_tok_s"], r_64s64["decode_tok_s"],
]
h2d2 = [
    r_32d["kv_h2d_mib_per_tok"], r_32s["kv_h2d_mib_per_tok"],
    r_64d["kv_h2d_mib_per_tok"], r_64s128["kv_h2d_mib_per_tok"], r_64s64["kv_h2d_mib_per_tok"],
]

x2 = np.arange(len(labels2))
w2 = 0.36
b_tps = ax2.bar(
    x2 - w2 / 2, tps2, width=w2, color="#10b981", edgecolor="#0f172a", linewidth=0.8,
    label="Decode Throughput (tok/s)",
)
ax2.set_ylabel("Decode Throughput (tok/s)", fontsize=9.6, fontweight="bold", color="#047857")
ax2.tick_params(axis="y", labelcolor="#047857")
ax2.set_ylim(0, max(tps2) * 1.32)
ax2.set_xticks(x2)
ax2.set_xticklabels(labels2, fontsize=8.4)
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.spines["top"].set_visible(False)

ax2_r = ax2.twinx()
b_h2d = ax2_r.bar(
    x2 + w2 / 2, h2d2, width=w2, color="#f59e0b", edgecolor="#0f172a", linewidth=0.8,
    label="KV PCIe H2D (MiB/tok)",
)
ax2_r.set_ylabel("KV PCIe Traffic (MiB/tok, lower is better)", fontsize=9.6, fontweight="bold", color="#b45309")
ax2_r.tick_params(axis="y", labelcolor="#b45309")
ax2_r.set_ylim(0, max(h2d2) * 1.32)
ax2_r.spines["top"].set_visible(False)

ax2.set_title(
    "Sparse Compact Page Fetch: 32K Zero-Borrow & 64K YaRN (retries=0)\n"
    "15x-30x KV PCIe Traffic Reduction -> 3.02x-3.44x Decode Speedup",
    fontsize=10.4, fontweight="bold", pad=10,
)

for bar, v in zip(b_tps, tps2):
    ax2.text(
        bar.get_x() + bar.get_width() / 2.0, v + max(tps2) * 0.02,
        f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#047857",
    )
for bar, v in zip(b_h2d, h2d2):
    ax2_r.text(
        bar.get_x() + bar.get_width() / 2.0, v + max(h2d2) * 0.02,
        f"{v:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#b45309",
    )

h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2_r.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.3, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

fig.tight_layout(pad=1.5)
fig.savefig(OUT_PATH, dpi=160)
print(f"[OK] Saved chart to {OUT_PATH}")
