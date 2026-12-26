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


def plot_m3():
    path = os.path.join(RESULTS_DIR, "m3_multi_model.csv")
    if not os.path.exists(path):
        print(f"[skip] {path} not found")
        return

    rows = list(csv.DictReader(open(path)))
    steady = {r["mode"]: r for r in rows if r["scenario"] == "steady"}
    cold = {int(r["lookahead"]): r for r in rows if r["scenario"] == "cold_switch"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Left panel: Steady-State 3-Way Pipeline (H2D + cuBLAS GEMM + D2H)
    order = ["pageable", "static_pinned", "elastic_pin"]
    labels = ["Pageable\n(malloc)", "Static Pinned\n(cudaHostAlloc)", "libelasticpin\n(2MB THP Pool)"]
    colors = ["#64748b", "#dc2626", "#2563eb"]
    layer_ms = [float(steady[m]["avg_layer_ms"]) for m in order if m in steady]
    eff_gbps = [float(steady[m]["eff_bidir_gbps"]) for m in order if m in steady]

    x = list(range(len(layer_ms)))
    bars = ax1.bar(x, layer_ms, width=0.52, color=colors[:len(x)], edgecolor="white")
    base_ms = layer_ms[0] if layer_ms else 1.0
    for i, (ms, gbps) in enumerate(zip(layer_ms, eff_gbps)):
        speedup = base_ms / ms if ms > 0 else 0
        txt = f"{ms:.2f} ms\n({gbps:.1f} GB/s)" if i == 0 else f"{ms:.2f} ms\n({speedup:.2f}x faster)"
        ax1.text(i, ms + max(layer_ms) * 0.03, txt, ha="center", va="bottom",
                 fontsize=9, fontweight="bold" if i == 2 else "normal",
                 color=colors[i])

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels[:len(x)])
    ax1.set_ylabel("Avg Time per 32 MiB Layer (ms, Lower = Better)")
    ax1.set_ylim(0, max(layer_ms) * 1.28)
    ax1.set_title("3-Way Pipeline: H2D Weights + GEMM + D2H KV")

    # Right panel: Cold-Start Model B Switch (Demand-Pin vs Background Lookahead)
    if 0 in cold and 1 in cold:
        ma = [float(cold[0]["model_a_ms"]), float(cold[1]["model_a_ms"])]
        mb = [float(cold[0]["model_b_ms"]), float(cold[1]["model_b_ms"])]
        dp = [int(cold[0]["demand_pins"]), int(cold[1]["demand_pins"])]
        bp = [int(cold[0]["bg_prepins"]), int(cold[1]["bg_prepins"])]

        cx = [0, 1]
        clabels = ["Cold Switch\n(Demand-Pin on Path)", "Cold Switch\n(Background prepin_async)"]
        ax2.bar(cx, ma, width=0.45, label="Model A Forward (24L)", color="#94a3b8", edgecolor="white")
        ax2.bar(cx, mb, width=0.45, bottom=ma, label="Model B Cold Switch (24L)", color=["#d97706", "#16a34a"], edgecolor="white")

        for i in cx:
            tot = ma[i] + mb[i]
            ax2.text(i, ma[i] / 2, f"A: {ma[i]:.1f} ms", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            ax2.text(i, ma[i] + mb[i] / 2, f"B: {mb[i]:.1f} ms", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            ax2.text(i, tot + max(ma[0]+mb[0], ma[1]+mb[1]) * 0.03,
                     f"Total: {tot:.1f} ms\ndemand_pins={dp[i]}, bg={bp[i]}",
                     ha="center", va="bottom", fontsize=8.5,
                     fontweight="bold" if i == 1 else "normal",
                     color="#15803d" if i == 1 else "#b45309")

        saved_pct = (1.0 - mb[1] / mb[0]) * 100.0 if mb[0] > 0 else 0.0
        ax2.set_xticks(cx)
        ax2.set_xticklabels(clabels)
        ax2.set_ylabel("End-to-End Switch Time (ms, Lower = Better)")
        ax2.set_ylim(0, max(ma[0] + mb[0], ma[1] + mb[1]) * 1.28)
        ax2.set_title(f"Reclaimed Model Switch Latency (-{saved_pct:.1f}% on Model B)")
        ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle("Milestone 3: Multi-Model Offloading Pipeline & Lookahead Pre-pinning",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "07_m3_multimodel_pipeline.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out}")


if __name__ == "__main__":
    plot_m3()
