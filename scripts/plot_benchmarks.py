#!/usr/bin/env python3
"""Generate README-ready benchmark figures from results/*.csv."""

import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "docs" / "assets"

# Verified Qwen2.5-7B-Instruct (32 tokens, sha256=d393f297, GTX 1660 Ti / 16 GiB RAM)
# Used only as fallback if an older version's standalone CSV is not present in results/.
FALLBACK_7B = {
    ("v0.2", "0"): {
        "elapsed_sec": 383.12, "tokens_per_sec": 0.08, "eff_h2d_gbps": 1.09,
        "hit_rate": 0.28, "demand_pins": 199239, "bg_prepins": 0,
        "bg_swap_prepins": 0, "bg_fadvise_slabs": 0, "source": "recorded",
    },
    ("v0.2", "auto"): {
        "elapsed_sec": 33.43, "tokens_per_sec": 0.96, "eff_h2d_gbps": 11.60,
        "hit_rate": 99.56, "demand_pins": 814, "bg_prepins": 0,
        "bg_swap_prepins": 0, "bg_fadvise_slabs": 0, "source": "recorded",
    },
    ("v0.3", "0"): {
        "elapsed_sec": 52.53, "tokens_per_sec": 0.61, "eff_h2d_gbps": 7.95,
        "hit_rate": 90.65, "demand_pins": 18688, "bg_prepins": 0,
        "bg_swap_prepins": 0, "bg_fadvise_slabs": 0, "source": "recorded",
    },
    ("v0.3", "auto"): {
        "elapsed_sec": 52.35, "tokens_per_sec": 0.61, "eff_h2d_gbps": 7.41,
        "hit_rate": 90.81, "demand_pins": 17056, "bg_prepins": 0,
        "bg_swap_prepins": 0, "bg_fadvise_slabs": 0, "source": "recorded",
    },
    ("v0.3.1", "0"): {
        "elapsed_sec": 71.68, "tokens_per_sec": 0.45, "eff_h2d_gbps": 5.83,
        "hit_rate": 90.75, "demand_pins": 18479, "bg_prepins": 16061,
        "bg_swap_prepins": 16061, "bg_fadvise_slabs": 0, "source": "recorded",
    },
    ("v0.3.1", "auto"): {
        "elapsed_sec": 51.29, "tokens_per_sec": 0.62, "eff_h2d_gbps": 7.56,
        "hit_rate": 94.91, "demand_pins": 9449, "bg_prepins": 9057,
        "bg_swap_prepins": 9057, "bg_fadvise_slabs": 0, "source": "recorded",
    },
    ("v0.3.2", "0"): {
        "elapsed_sec": 39.40, "tokens_per_sec": 0.81, "eff_h2d_gbps": 10.60,
        "hit_rate": 96.01, "demand_pins": 7968, "bg_prepins": 0,
        "bg_swap_prepins": 0, "bg_fadvise_slabs": 8463, "source": "recorded",
    },
    ("v0.3.2", "auto"): {
        "elapsed_sec": 33.15, "tokens_per_sec": 0.97, "eff_h2d_gbps": 11.70,
        "hit_rate": 99.62, "demand_pins": 696, "bg_prepins": 991,
        "bg_swap_prepins": 0, "bg_fadvise_slabs": 413, "source": "recorded",
    },
}


def safe_float(val, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def safe_int(val, default: int = 0) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def infer_version_from_name(filename: str) -> Optional[str]:
    low = filename.lower()
    if re.search(r"v0\.?3\.?2\b", low):
        return "v0.3.2"
    if re.search(r"v0\.?3\.?1\b", low):
        return "v0.3.1"
    if re.search(r"v0\.?3(\.?0)?\b", low):
        return "v0.3"
    if re.search(r"v0\.?2(\.?0)?\b", low):
        return "v0.2"
    return None


def load_all_csv_rows() -> List[Tuple[Path, Dict[str, str]]]:
    rows: List[Tuple[Path, Dict[str, str]]] = []
    if not RESULTS_DIR.exists():
        return rows
    for csv_path in sorted(RESULTS_DIR.glob("*.csv")):
        try:
            with csv_path.open("r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row and row.get("model"):
                        rows.append((csv_path, row))
        except Exception as exc:
            print(f"[WARN] Skipping {csv_path.name}: {exc}")
    return rows


def build_7b_dataset(all_rows: List[Tuple[Path, Dict[str, str]]]) -> Dict[Tuple[str, str], dict]:
    data = {k: dict(v) for k, v in FALLBACK_7B.items()}
    for csv_path, row in all_rows:
        if "7b" not in row.get("model", "").lower():
            continue
        if row.get("backend", "").strip() != "elastic_pin":
            continue
        ver = infer_version_from_name(csv_path.name)
        cfg = row.get("config", "").strip()
        if ver is None or cfg not in ("0", "auto"):
            continue
        hits = safe_int(row.get("cache_hits"))
        dpins = safe_int(row.get("demand_pins"))
        hit_rate = (hits / max(hits + dpins, 1)) * 100.0
        data[(ver, cfg)] = {
            "elapsed_sec": safe_float(row.get("elapsed_sec")),
            "tokens_per_sec": safe_float(row.get("tokens_per_sec")),
            "eff_h2d_gbps": safe_float(row.get("eff_h2d_gbps")),
            "hit_rate": hit_rate,
            "demand_pins": dpins,
            "bg_prepins": safe_int(row.get("bg_prepins")),
            "bg_swap_prepins": safe_int(row.get("bg_swap_prepins")),
            "bg_fadvise_slabs": safe_int(row.get("bg_fadvise_slabs")),
            "source": csv_path.name,
        }
    return data


def fmt_k(n: int) -> str:
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(n)


def plot_qwen7b_progression(data: Dict[Tuple[str, str], dict], out_path: Path) -> None:
    versions = ["v0.2", "v0.3", "v0.3.1", "v0.3.2"]
    x_labels = [
        "v0.2\n(LRU)",
        "v0.3\n(CYCLIC_MIN)",
        "v0.3.1\n(+SWAP)",
        "v0.3.2\n(8% WM+FADV)",
    ]
    x = np.arange(len(versions))
    w = 0.36

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    fig.patch.set_facecolor("white")

    c_cfg0 = "#2563eb"      # Blue: Full Streaming (0R+28S)
    c_auto = "#0d9488"      # Teal: Hybrid Auto (2R+26S)
    c_demand = "#dc2626"    # Red: Sync demand_pins
    c_swap = "#f59e0b"      # Amber: Contended bg_swap_prepins
    c_fadv = "#16a34a"      # Green: Zero-lock bg_fadvise_slabs

    # --- Panel A: Throughput (tok/s) & Latency ---
    ax = axes[0]
    tps_0 = [data[(v, "0")]["tokens_per_sec"] for v in versions]
    tps_a = [data[(v, "auto")]["tokens_per_sec"] for v in versions]
    sec_0 = [data[(v, "0")]["elapsed_sec"] for v in versions]
    sec_a = [data[(v, "auto")]["elapsed_sec"] for v in versions]

    b1 = ax.bar(x - w / 2, tps_0, width=w, color=c_cfg0, label="cfg=0 (0R+28S Full Stream)", zorder=3)
    b2 = ax.bar(x + w / 2, tps_a, width=w, color=c_auto, label="cfg=auto (2R+26S Hybrid)", zorder=3)

    for bar, tps, sec in zip(b1, tps_0, sec_0):
        ax.text(bar.get_x() + bar.get_width() / 2, tps + 0.025,
                f"{tps:.2f}\n({sec:.0f}s)", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color="#1e3a8a")
    for bar, tps, sec in zip(b2, tps_a, sec_a):
        ax.text(bar.get_x() + bar.get_width() / 2, tps + 0.025,
                f"{tps:.2f}\n({sec:.0f}s)", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color="#115e59")

    speedup_cfg0 = sec_0[0] / max(sec_0[-1], 1e-6)
    ax.annotate(
        f"{speedup_cfg0:.2f}x faster\nvs v0.2",
        xy=(x[-1] - w / 2, tps_0[-1]),
        xytext=(x[-1] - 1.35, 1.07),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.3),
        fontsize=8.5, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd"),
    )

    ax.set_title("A. Generation Throughput (tok/s)", fontsize=11, fontweight="bold", pad=10, color="#0f172a")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.5)
    ax.set_ylabel("Tokens / sec (higher is better)", fontsize=9, color="#334155")
    ax.set_ylim(0, 1.24)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", edgecolor="#e2e8f0")

    # --- Panel B: Slab Cache Hit Rate (%) ---
    ax = axes[1]
    hr_0 = [data[(v, "0")]["hit_rate"] for v in versions]
    hr_a = [data[(v, "auto")]["hit_rate"] for v in versions]

    b1 = ax.bar(x - w / 2, hr_0, width=w, color=c_cfg0, label="cfg=0 (0R+28S)", zorder=3)
    b2 = ax.bar(x + w / 2, hr_a, width=w, color=c_auto, label="cfg=auto (2R+26S)", zorder=3)

    for bar, hr in zip(b1, hr_0):
        ax.text(bar.get_x() + bar.get_width() / 2, hr + 1.5,
                f"{hr:.1f}%", ha="center", va="bottom",
                fontsize=8, fontweight="bold", color="#1e3a8a")
    for bar, hr in zip(b2, hr_a):
        ax.text(bar.get_x() + bar.get_width() / 2, hr + 1.5,
                f"{hr:.1f}%", ha="center", va="bottom",
                fontsize=8, fontweight="bold", color="#115e59")

    ax.annotate(
        "LRU cyclic\nthrashing",
        xy=(x[0] - w / 2, 2.0),
        xytext=(x[0] - 0.35, 34),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
        fontsize=8.2, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fca5a5"),
    )

    ax.set_title("B. Pinned Slab Cache Hit Rate (%)", fontsize=11, fontweight="bold", pad=10, color="#0f172a")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.5)
    ax.set_ylabel("Hit Rate % (higher is better)", fontsize=9, color="#334155")
    ax.set_ylim(0, 114)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", edgecolor="#e2e8f0")

    # --- Panel C: cfg=0 Pinning Churn vs Zero-Lock FADV Readahead ---
    ax = axes[2]
    dp_0 = [data[(v, "0")]["demand_pins"] for v in versions]
    sw_0 = [data[(v, "0")]["bg_swap_prepins"] for v in versions]
    fa_0 = [data[(v, "0")]["bg_fadvise_slabs"] for v in versions]

    w3 = 0.25
    bars_d = ax.bar(x - w3, dp_0, width=w3, color=c_demand, label="demand_pins (sync stall)", zorder=3)
    bars_s = ax.bar(x, sw_0, width=w3, color=c_swap, label="bg_swap_prepins (lock churn)", zorder=3)
    bars_f = ax.bar(x + w3, fa_0, width=w3, color=c_fadv, label="bg_fadvise_slabs (zero-lock)", zorder=3)

    ax.set_yscale("log")
    ax.set_ylim(500, 600000)

    for bar, val in zip(bars_d, dp_0):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, fmt_k(val),
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#991b1b")
    for bar, val in zip(bars_s, sw_0):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, fmt_k(val),
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#b45309")
    for bar, val in zip(bars_f, fa_0):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, fmt_k(val),
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#15803d")

    ax.set_title("C. cfg=0 Pin Churn vs Zero-Lock Readahead", fontsize=11, fontweight="bold", pad=10, color="#0f172a")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.5)
    ax.set_ylabel("2 MiB Slabs (log scale)", fontsize=9, color="#334155")
    ax.grid(axis="y", which="major", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#e2e8f0")

    fig.suptitle(
        "libelasticpin v0.2 → v0.3.2 | Qwen2.5-7B-Instruct (FP16, 32 tokens) on GTX 1660 Ti (6 GB VRAM) + 16 GB Host RAM",
        fontsize=12.5, fontweight="bold", color="#0f172a", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[OK] Saved {out_path.relative_to(ROOT)}")


def plot_backend_comparison_if_available(
    all_rows: List[Tuple[Path, Dict[str, str]]], out_path: Path
) -> bool:
    """If results/*.csv has pageable vs elastic_pin pairs, generate a comparison chart."""
    grouped: Dict[Tuple[str, str], Dict[str, dict]] = {}
    for csv_path, row in all_rows:
        model_short = row.get("model", "").split("/")[-1]
        cfg = row.get("config", "").strip()
        backend = row.get("backend", "").strip()
        if backend not in ("pageable", "elastic_pin"):
            continue
        key = (model_short, cfg)
        entry = {
            "tps": safe_float(row.get("tokens_per_sec")),
            "bw": safe_float(row.get("eff_h2d_gbps")),
            "src": csv_path.name,
        }
        # Keep the fastest elastic_pin entry (e.g., latest v0.3.2) for each (model, cfg)
        prev = grouped.setdefault(key, {}).get(backend)
        if prev is None or entry["tps"] > prev["tps"]:
            grouped[key][backend] = entry

    pairs = [(k, v) for k, v in sorted(grouped.items()) if "pageable" in v and "elastic_pin" in v]
    if not pairs:
        print("[INFO] No pageable vs elastic_pin pairs found in results/*.csv; skipping backend_comparison.png")
        return False

    labels = [f"{m}\n(cfg={c})" for (m, c), _ in pairs]
    p_tps = [v["pageable"]["tps"] for _, v in pairs]
    e_tps = [v["elastic_pin"]["tps"] for _, v in pairs]
    p_bw = [v["pageable"]["bw"] for _, v in pairs]
    e_bw = [v["elastic_pin"]["bw"] for _, v in pairs]

    x = np.arange(len(pairs))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    fig.patch.set_facecolor("white")

    b1 = ax1.bar(x - w / 2, p_tps, width=w, color="#94a3b8", label="PyTorch Pageable", zorder=3)
    b2 = ax1.bar(x + w / 2, e_tps, width=w, color="#2563eb", label="libelasticpin (Best)", zorder=3)
    for bp, be, vp, ve in zip(b1, b2, p_tps, e_tps):
        ax1.text(bp.get_x() + bp.get_width() / 2, vp + 0.03, f"{vp:.2f}", ha="center", fontsize=8.5, color="#475569")
        gain = ve / max(vp, 1e-6)
        ax1.text(be.get_x() + be.get_width() / 2, ve + 0.03, f"{ve:.2f}\n({gain:.2f}x)",
                 ha="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")

    ax1.set_title("Generation Speed (tok/s)", fontsize=11, fontweight="bold", color="#0f172a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Tokens / sec", fontsize=9)
    ax1.set_ylim(0, max(e_tps + p_tps) * 1.28)
    ax1.grid(axis="y", linestyle="--", color="#e2e8f0", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.5)

    b1 = ax2.bar(x - w / 2, p_bw, width=w, color="#94a3b8", label="PyTorch Pageable", zorder=3)
    b2 = ax2.bar(x + w / 2, e_bw, width=w, color="#0d9488", label="libelasticpin (Best)", zorder=3)
    for bp, be, vp, ve in zip(b1, b2, p_bw, e_bw):
        ax2.text(bp.get_x() + bp.get_width() / 2, vp + 0.25, f"{vp:.1f}", ha="center", fontsize=8.5, color="#475569")
        ax2.text(be.get_x() + be.get_width() / 2, ve + 0.25, f"{ve:.1f} GB/s",
                 ha="center", fontsize=8.5, fontweight="bold", color="#115e59")

    ax2.set_title("Effective End-to-End H2D Bandwidth (GB/s)", fontsize=11, fontweight="bold", color="#0f172a")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("GB / s", fontsize=9)
    ax2.set_ylim(0, max(e_bw + p_bw) * 1.25)
    ax2.grid(axis="y", linestyle="--", color="#e2e8f0", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8.5)

    fig.suptitle("libelasticpin vs PyTorch Pageable Offloading (from results/*.csv)",
                 fontsize=12, fontweight="bold", color="#0f172a", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[OK] Saved {out_path.relative_to(ROOT)}")
    return True


def main() -> None:
    all_rows = load_all_csv_rows()
    print(f"[INFO] Loaded {len(all_rows)} rows from results/*.csv")

    data_7b = build_7b_dataset(all_rows)
    print("[INFO] Qwen2.5-7B dataset sources:")
    for key in sorted(data_7b.keys()):
        d = data_7b[key]
        print(f"       {key[0]:<6} cfg={key[1]:<4} -> {d['tokens_per_sec']:.2f} tok/s "
              f"({d['elapsed_sec']:.2f}s, hit={d['hit_rate']:.2f}%) [{d['source']}]")

    plot_qwen7b_progression(data_7b, ASSETS_DIR / "v032_qwen7b_progression.png")
    plot_backend_comparison_if_available(all_rows, ASSETS_DIR / "backend_comparison.png")


if __name__ == "__main__":
    main()
