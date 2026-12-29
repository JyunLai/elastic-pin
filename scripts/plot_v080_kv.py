#!/usr/bin/env python3
"""Generate the v0.8.0 ElasticKVCache benchmark dashboard chart."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = Path("results/v080_kv_bench.csv")
OUT_PATH = Path("docs/assets/v080_elastic_kv_cache.png")
USABLE_VRAM_MB = 5762.0

# Verified live run: bench_kv_cache.py --kv-mode elastic_pin --context-len 8192 --force-pageout
PAGEOUT_LABELS = ["Before\nreclaim_now()", "After MADV_PAGEOUT\n(224/224 slabs)", "Post-Decode\n(448 demand_pins)"]
PAGEOUT_RSS_MB = [3118.0, 2670.0, 3288.0]


def main() -> None:
    rows = list(csv.DictReader(CSV_PATH.open("r", encoding="utf-8")))

    def find(mode: str, ctx: int):
        for r in rows:
            if r["kv_mode"] == mode and int(r["target_ctx"]) == ctx:
                return r
        return None

    ctxs = [4096, 8192, 16384, 32768]
    ctx_labels = ["4K", "8K", "16K", "32K"]
    x = np.arange(len(ctxs))

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    C_GPU = "#5C6BC0"
    C_PAG = "#8D99AE"
    C_ELP = "#00A878"
    C_OOM = "#E63946"
    C_AMB = "#E09F3E"

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=160)
    (ax_vram, ax_ws), (ax_dec, ax_po) = axes
    fig.suptitle(
        "elastic-pin v0.8.0 — ElasticKVCache on GTX 1660 Ti (Qwen2.5-7B-Instruct-AWQ, 6 GiB VRAM)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.946,
        "Chunked Prefill (chunk=1024, ~0% overhead: 42.9 vs 42.9 tok/s @ 4K, 41.9 vs 42.0 @ 8K, 35.0 @ 32K)  |  "
        "Needle-in-a-Haystack: 8/8 Matrix PASS + 8K Forced MADV_PAGEOUT PASS",
        ha="center",
        fontsize=9.6,
        color="#444444",
    )

    def bar_positions(i: int, width: float = 0.26):
        has_pag = find("cpu_pageable", ctxs[i]) is not None
        if has_pag:
            return i - width, i, i + width
        return i - width * 0.52, None, i + width * 0.52

    w = 0.26

    # --- Panel A: Peak Allocated VRAM ---
    seen = {"gpu": False, "pag": False, "elp": False, "oom": False}
    for i, c in enumerate(ctxs):
        pg, pp, pe = bar_positions(i, w)
        r_gpu = find("gpu", c)
        if r_gpu["status"] == "OK":
            v = float(r_gpu["peak_vram_mb"])
            ax_vram.bar(pg, v, width=w, color=C_GPU, label="GPU DynamicCache" if not seen["gpu"] else None)
            ax_vram.text(pg, v + 75, f"{v:.0f}", ha="center", va="bottom", fontsize=8.1, color="#333333")
            seen["gpu"] = True
        else:
            oom_h = float(r_gpu["peak_vram_mb"])
            ax_vram.bar(
                pg, oom_h, width=w, color=C_OOM, alpha=0.20, edgecolor=C_OOM, hatch="//", linewidth=1.2,
                label="OOM (DynamicCache)" if not seen["oom"] else None,
            )
            ax_vram.text(pg, oom_h + 75, "OOM", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_OOM)
            seen["oom"] = True

        r_pag = find("cpu_pageable", c)
        if r_pag is not None and r_pag["status"] == "OK":
            vp = float(r_pag["peak_vram_mb"])
            ax_vram.bar(pp, vp, width=w, color=C_PAG, label="cpu_pageable" if not seen["pag"] else None)
            ax_vram.text(pp, vp + 75, f"{vp:.0f}", ha="center", va="bottom", fontsize=8.1, color="#444444")
            seen["pag"] = True

        ve = float(find("elastic_pin", c)["peak_vram_mb"])
        ax_vram.bar(pe, ve, width=w, color=C_ELP, label="ElasticKVCache (elastic_pin)" if not seen["elp"] else None)
        ax_vram.text(pe, ve + 75, f"{ve:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#006B4E")
        seen["elp"] = True

    ax_vram.axhline(USABLE_VRAM_MB, color=C_OOM, linestyle="--", linewidth=1.2, label=f"Usable VRAM ({USABLE_VRAM_MB:.0f} MiB)")
    ax_vram.set_xticks(x, ctx_labels)
    ax_vram.set_ylabel("Peak Allocated VRAM (MiB)")
    ax_vram.set_ylim(0, 7450)
    ax_vram.set_title("(A) Peak VRAM & 16K–32K OOM Survival")
    ax_vram.grid(axis="y", alpha=0.25)
    ax_vram.legend(loc="upper left", ncol=2, fontsize=8.0, frameon=True)

    # --- Panel B: Active KV vs Bounded GPU Workspace ---
    kv_act = [float(find("elastic_pin", c)["kv_active_mb"]) for c in ctxs]
    kv_ws = [float(find("elastic_pin", c)["kv_gpu_workspace_mb"]) for c in ctxs]
    w2 = 0.34
    ax_ws.bar(x - w2 / 2, kv_act, width=w2, color=C_GPU, alpha=0.88, label="Total Active KV (Full GPU Baseline)")
    ax_ws.bar(x + w2 / 2, kv_ws, width=w2, color=C_ELP, label="ElasticKVCache GPU Workspace")
    for i in range(len(ctxs)):
        ratio = kv_act[i] / kv_ws[i]
        ax_ws.text(x[i] - w2 / 2, kv_act[i] + 35, f"{kv_act[i]:.0f}", ha="center", va="bottom", fontsize=8.3, color="#333333")
        ax_ws.text(
            x[i] + w2 / 2, kv_ws[i] + 35, f"{kv_ws[i]:.0f}\n({ratio:.1f}x)",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#006B4E",
        )
    ax_ws.set_xticks(x, ctx_labels)
    ax_ws.set_ylabel("Memory Footprint (MiB)")
    ax_ws.set_ylim(0, 2280)
    ax_ws.set_title("(B) Active KV Size vs. Bounded GPU Workspace")
    ax_ws.grid(axis="y", alpha=0.25)
    ax_ws.legend(loc="upper left", fontsize=8.4, frameon=True)

    # --- Panel C: Decode Throughput ---
    seen_d = {"gpu": False, "pag": False, "elp": False}
    for i, c in enumerate(ctxs):
        pg, pp, pe = bar_positions(i, w)
        r_gpu = find("gpu", c)
        if r_gpu["status"] == "OK":
            dg = float(r_gpu["decode_tok_s"])
            ax_dec.bar(pg, dg, width=w, color=C_GPU, label="GPU DynamicCache" if not seen_d["gpu"] else None)
            ax_dec.text(pg, dg + 0.11, f"{dg:.2f}", ha="center", va="bottom", fontsize=8.2, color="#333333")
            seen_d["gpu"] = True
        else:
            ax_dec.text(pg, 0.22, "OOM", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_OOM, rotation=90)

        r_pag = find("cpu_pageable", c)
        if r_pag is not None and r_pag["status"] == "OK":
            dp = float(r_pag["decode_tok_s"])
            ax_dec.bar(pp, dp, width=w, color=C_PAG, label="cpu_pageable" if not seen_d["pag"] else None)
            ax_dec.text(pp, dp + 0.11, f"{dp:.2f}", ha="center", va="bottom", fontsize=8.2, color="#444444")
            seen_d["pag"] = True

        de = float(find("elastic_pin", c)["decode_tok_s"])
        ax_dec.bar(pe, de, width=w, color=C_ELP, label="ElasticKVCache (elastic_pin)" if not seen_d["elp"] else None)
        if r_pag is not None and r_pag["status"] == "OK":
            sp = de / float(r_pag["decode_tok_s"])
            lbl = f"{de:.2f}\n({sp:.2f}x)"
        else:
            lbl = f"{de:.2f}"
        ax_dec.text(pe, de + 0.11, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#006B4E")
        seen_d["elp"] = True

    ax_dec.set_xticks(x, ctx_labels)
    ax_dec.set_ylabel("Decode Throughput (tok/s)")
    ax_dec.set_ylim(0, 6.5)
    ax_dec.set_title("(C) Decode Throughput (100% Prefetch Hit Rate)")
    ax_dec.grid(axis="y", alpha=0.25)
    ax_dec.legend(loc="upper right", fontsize=8.3, frameon=True)

    # --- Panel D: Live 8K MADV_PAGEOUT Lossless Reclaim ---
    px = np.arange(len(PAGEOUT_LABELS))
    po_colors = [C_GPU, C_AMB, C_ELP]
    bars = ax_po.bar(px, PAGEOUT_RSS_MB, width=0.52, color=po_colors)
    annotations = [
        f"{PAGEOUT_RSS_MB[0]:.0f} MiB",
        f"{PAGEOUT_RSS_MB[1]:.0f} MiB\n(-448 MiB)",
        f"{PAGEOUT_RSS_MB[2]:.0f} MiB\n(Needle PASS)",
    ]
    for bar, txt, col in zip(bars, annotations, ["#333333", "#8A5A00", "#006B4E"]):
        ax_po.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 65,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=col,
        )
    ax_po.set_xticks(px, PAGEOUT_LABELS)
    ax_po.set_ylabel("Process Host RSS (MiB)")
    ax_po.set_ylim(0, 4150)
    ax_po.set_title("(D) 8K Live MADV_PAGEOUT Lossless Reclaim")
    ax_po.grid(axis="y", alpha=0.25)

    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.085, top=0.895, wspace=0.22, hspace=0.35)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
