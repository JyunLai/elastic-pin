"""Generate v0.9.2 Long-Context MoE (4K-32K NIAH) & Auto-Probed Prefill benchmark chart."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IN_JSON = Path("results/v092_long_context_moe_summary.json")
OUT_PATH = Path("docs/assets/v092_long_context_moe.png")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

if not IN_JSON.exists():
    raise FileNotFoundError(f"Run benchmarks/bench_long_context_moe.py first to generate {IN_JSON}")

data = json.loads(IN_JSON.read_text(encoding="utf-8"))
hw = data["hardware"]
probe = data["gemm_probe"]
deq = data["dequant_microbench"]
ablation = data["prefill_ablation_4k"]
niah = data["niah_e2e"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.7), dpi=160)
fig.patch.set_facecolor("white")

# ==============================================================================
# Left Panel: 4K Prefill Ablation (Legacy FP16 vs v0.9.2 Auto-Probed FP32)
# ==============================================================================
chunks = sorted({r["chunk_size"] for r in ablation})
fp16_ttft = [next(r["ttft_s"] for r in ablation if r["chunk_size"] == c and r["mode"] == "legacy_fp16") for c in chunks]
auto_ttft = [next(r["ttft_s"] for r in ablation if r["chunk_size"] == c and r["mode"] == "auto_probed") for c in chunks]
auto_tps = [next(r["prefill_tok_s"] for r in ablation if r["chunk_size"] == c and r["mode"] == "auto_probed") for c in chunks]

x1 = np.arange(len(chunks))
w = 0.36
b_fp16 = ax1.bar(
    x1 - w / 2, fp16_ttft, width=w, color="#94a3b8", edgecolor="#1e293b", linewidth=0.8,
    label=f"Legacy FP16 ({probe['fp16_tflops']:.2f} TFLOPS)",
)
b_auto = ax1.bar(
    x1 + w / 2, auto_ttft, width=w, color="#2563eb", edgecolor="#1e293b", linewidth=0.8,
    label=f"v0.9.2 Auto-Probed FP32 ({probe['fp32_tflops']:.2f} TFLOPS)",
)

ax1.set_title(
    f"4K Prefill Latency: Auto-Probed GEMM + Direct NF4->FP32\n"
    f"Qwen1.5-MoE-A2.7B-Chat on {hw['gpu']} (6 GiB, SM {hw['compute_capability']})",
    fontsize=10.5,
    fontweight="bold",
    pad=10,
)
ax1.set_ylabel("4K Prefill TTFT (seconds, lower is better)", fontsize=9.8, fontweight="bold")
ax1.set_xticks(x1)
ax1.set_xticklabels([f"chunk={c}" for c in chunks], fontsize=9.5)
ax1.set_ylim(0, max(fp16_ttft) * 1.25)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

for bar, val in zip(b_fp16, fp16_ttft):
    ax1.text(
        bar.get_x() + bar.get_width() / 2.0, val + max(fp16_ttft) * 0.018,
        f"{val:.1f}s", ha="center", va="bottom", fontsize=8.5, color="#334155", fontweight="bold",
    )

for bar, val, tps, base in zip(b_auto, auto_ttft, auto_tps, fp16_ttft):
    sp = base / max(val, 1e-6)
    ax1.text(
        bar.get_x() + bar.get_width() / 2.0, val + max(fp16_ttft) * 0.018,
        f"{val:.1f}s\n({sp:.2f}x)\n{tps:.0f} t/s",
        ha="center", va="bottom", fontsize=8.1, color="#1d4ed8", fontweight="bold",
    )

ax1.text(
    0.02, 0.72,
    f"Direct NF4->FP32 Triton:\n"
    f"{deq['direct_fp32_gbps']:.1f} GB/s ({deq['speedup']:.2f}x vs FP16+cast)",
    transform=ax1.transAxes,
    fontsize=8.2,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#eff6ff", edgecolor="#93c5fd"),
    color="#1e3a8a",
)

# ==============================================================================
# Right Panel: 4K / 16K / 32K Real-Model NIAH (Prefill & Fused INT8 Decode)
# ==============================================================================
ctx_labels = [
    f"{r['context_label']}\n({r['prompt_tokens']:,} tok)\nres={r['resident_layers']}/{r['total_layers']}"
    for r in niah
]
p_tps = [r["prefill_tok_s"] for r in niah]
d_tps = [r["decode_tok_s"] for r in niah]
peaks_gb = [r["peak_vram_mb"] / 1024.0 for r in niah]

x2 = np.arange(len(ctx_labels))
w2 = 0.38
bars_p = ax2.bar(
    x2 - w2 / 2, p_tps, width=w2, color="#0ea5e9", edgecolor="#0f172a", linewidth=0.8,
    label="Prefill Throughput (tok/s)",
)
ax2.set_ylabel("Prefill Throughput (tok/s)", fontsize=9.8, fontweight="bold", color="#0369a1")
ax2.tick_params(axis="y", labelcolor="#0369a1")
ax2.set_ylim(0, max(p_tps) * 1.34)
ax2.set_xticks(x2)
ax2.set_xticklabels(ctx_labels, fontsize=9.0)
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.spines["top"].set_visible(False)

ax2_r = ax2.twinx()
bars_d = ax2_r.bar(
    x2 + w2 / 2, d_tps, width=w2, color="#10b981", edgecolor="#0f172a", linewidth=0.8,
    label="Fused INT8 KV Decode (tok/s)",
)
ax2_r.set_ylabel("Decode Throughput (tok/s)", fontsize=9.8, fontweight="bold", color="#047857")
ax2_r.tick_params(axis="y", labelcolor="#047857")
ax2_r.set_ylim(0, max(d_tps) * 1.40)
ax2_r.spines["top"].set_visible(False)

ax2.set_title(
    f"4K / 16K / 32K NIAH Passkey Recall under 6 GiB VRAM\n"
    f"ElasticKVCache.auto_configure(kv_quant='int8', fused_decode=True)",
    fontsize=10.5,
    fontweight="bold",
    pad=10,
)

for bar, r in zip(bars_p, niah):
    ax2.text(
        bar.get_x() + bar.get_width() / 2.0, r["prefill_tok_s"] + max(p_tps) * 0.02,
        f"{r['prefill_tok_s']:.0f} t/s\n({r['ttft_s']:.1f}s)",
        ha="center", va="bottom", fontsize=8.2, color="#0369a1", fontweight="bold",
    )

for bar, r, pgb in zip(bars_d, niah, peaks_gb):
    status = "PASS" if r["pass"] else "FAIL"
    ax2_r.text(
        bar.get_x() + bar.get_width() / 2.0, r["decode_tok_s"] + max(d_tps) * 0.025,
        f"{r['decode_tok_s']:.2f} t/s\n{pgb:.2f} GiB\n[{status}]",
        ha="center", va="bottom", fontsize=8.1, color="#047857" if r["pass"] else "#dc2626", fontweight="bold",
    )

h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2_r.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.4, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

fig.tight_layout(pad=1.6)
fig.savefig(OUT_PATH, dpi=160)
print(f"[OK] Saved chart to {OUT_PATH}")
