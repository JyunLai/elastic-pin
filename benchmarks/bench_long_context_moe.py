"""v0.9.2 Long-Context (4K-32K) MoE + INT8 Fused KV + Auto-Probed Prefill Benchmark Suite.

1. Micro-benchmarks:
   - Hardware-agnostic GEMM compute dtype probe (FP16 vs FP32 TFLOPS).
   - Direct NF4 -> FP32 Triton dequantizer vs NF4 -> FP16 + .float() (5632 x 2048, g64).
2. 4K Prefill Ablation (Legacy FP16 vs v0.9.2 Auto-Probed GEMM across chunk sizes 512/1024/2048).
3. Real-Model 4K / 16K / 32K Needle-In-A-Haystack (NIAH) Verification with ElasticKVCache.auto_configure():
   - Measures auto resident KV layers, TTFT, prefill tok/s, fused INT8 decode tok/s,
     peak VRAM, and exact 6-digit passkey recall inside a single process on 6 GiB VRAM.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoTokenizer

from elastic_pin import ElasticKVCache, load_elastic_moe, prefill_chunked
from elastic_pin._native import detect_hardware
from elastic_pin.quant4 import (
    nf4_dequant_into,
    probe_gemm_compute_dtype,
    quantize_nf4_groupwise,
    resolve_gemm_compute_dtype,
    set_gemm_compute_dtype,
)

warnings.filterwarnings("ignore", category=FutureWarning)

DEFAULT_MODEL = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
FILLER_UNIT = (
    "The archival ledger records standard municipal weather observations, canal lock maintenance "
    "schedules, and routine quarterly supply inventories across the northern district. "
)


def resolve_model_path(model_arg: str) -> str:
    p = Path(model_arg)
    if p.exists():
        return str(p)
    if model_arg == DEFAULT_MODEL:
        snap_root = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen1.5-MoE-A2.7B-Chat/snapshots"
        if snap_root.exists():
            snaps = sorted(d for d in snap_root.iterdir() if d.is_dir())
            if snaps:
                return str(snaps[-1])
    return model_arg


def _extract_t1_pct(st: Any) -> float:
    for hit_attr, tot_attr in (
        ("tier1_vram_hits", "total_expert_calls"),
        ("tier1_hits", "total_lookups"),
        ("t1_hits", "total_calls"),
    ):
        if hasattr(st, hit_attr) and hasattr(st, tot_attr):
            tot = max(int(getattr(st, tot_attr)), 1)
            return round(100.0 * int(getattr(st, hit_attr)) / tot, 1)
    if hasattr(st, "tier1_hit_rate"):
        return round(100.0 * float(getattr(st, "tier1_hit_rate")), 1)
    return 0.0


def bench_dequant_micro(device: torch.device) -> Dict[str, Any]:
    """Compare Direct NF4->FP32 Triton kernel vs NF4->FP16 + .float()."""
    N, K = 5632, 2048
    w = torch.randn((N, K), dtype=torch.float16, device=device)
    qw, sc = quantize_nf4_groupwise(w, group_size=64)
    out16 = torch.empty((N, K), dtype=torch.float16, device=device)
    out32 = torch.empty((N, K), dtype=torch.float32, device=device)
    logical_bytes = qw.numel() + sc.numel() * 2 + out32.numel() * 4

    def _time_ms(fn, warmup: int = 10, iters: int = 60) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0 / iters

    fp16_cast_ms = _time_ms(lambda: nf4_dequant_into(qw, sc, out16, group_size=64).float())
    direct_fp32_ms = _time_ms(lambda: nf4_dequant_into(qw, sc, out32, group_size=64))
    del w, qw, sc, out16, out32
    torch.cuda.empty_cache()
    return {
        "shape": [N, K],
        "group_size": 64,
        "fp16_plus_cast_ms": round(fp16_cast_ms, 4),
        "fp16_plus_cast_gbps": round(logical_bytes / (fp16_cast_ms * 1e-3) / 1e9, 2),
        "direct_fp32_ms": round(direct_fp32_ms, 4),
        "direct_fp32_gbps": round(logical_bytes / (direct_fp32_ms * 1e-3) / 1e9, 2),
        "speedup": round(fp16_cast_ms / max(direct_fp32_ms, 1e-9), 3),
    }


def build_niah_prompt(tok, ctx_target: int, passkey: str, depth: float = 0.40) -> torch.Tensor:
    filler_ids = tok(FILLER_UNIT, add_special_tokens=False).input_ids
    needle = (
        f"\nIMPORTANT ARCHIVE NOTE: The secret verification passkey for the vault is {passkey}. "
        "Remember this exact 6-digit passkey.\n"
    )
    question = (
        "\nBased on the archive text above, what is the exact 6-digit secret verification passkey for the vault? "
        "Reply with ONLY the 6-digit number."
    )
    n_ids = tok(needle, add_special_tokens=False).input_ids
    q_ids = tok(question, add_special_tokens=False).input_ids
    budget = max(128, ctx_target - len(n_ids) - len(q_ids) - 32)
    b_len = int(budget * depth)
    a_len = budget - b_len
    user_msg = (
        tok.decode((filler_ids * ((b_len // len(filler_ids)) + 2))[:b_len])
        + needle
        + tok.decode((filler_ids * ((a_len // len(filler_ids)) + 2))[:a_len])
        + question
    )
    prompt_txt = tok.apply_chat_template(
        [{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True
    )
    return tok(prompt_txt, return_tensors="pt").input_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="v0.9.2 Long-Context MoE + INT8 KV Benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--kv-reserve-mb", type=float, default=720.0)
    parser.add_argument("--headroom-mb", type=float, default=150.0)
    parser.add_argument("--ablation-chunks", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--out-csv", default="results/v092_long_context_moe_bench.csv")
    parser.add_argument("--out-json", default="results/v092_long_context_moe_summary.json")
    parser.add_argument("--local-files-only", action="store_true", default=True)
    args = parser.parse_args()

    dev = torch.device("cuda:0")
    hw = detect_hardware(0)

    # 1. Micro-benchmarks before model load (clean VRAM)
    preferred_dt, fp16_tf, fp32_tf = probe_gemm_compute_dtype(0, force=True)
    deq_stats = bench_dequant_micro(dev)
    print(
        f"[Micro] GPU={hw.gpu_name} (SM {hw.compute_major}.{hw.compute_minor}, {hw.vram_total_mb:.0f} MiB) | "
        f"GEMM probe: FP16={fp16_tf:.2f} vs FP32={fp32_tf:.2f} TFLOPS -> preferred={preferred_dt}",
        flush=True,
    )
    print(
        f"[Micro] NF4->FP32 Triton: {deq_stats['direct_fp32_ms']:.3f} ms ({deq_stats['direct_fp32_gbps']:.1f} GB/s) "
        f"vs FP16+.float(): {deq_stats['fp16_plus_cast_ms']:.3f} ms ({deq_stats['fp16_plus_cast_gbps']:.1f} GB/s) "
        f"-> {deq_stats['speedup']:.2f}x",
        flush=True,
    )

    # 2. Load Qwen1.5-MoE-A2.7B-Chat with NF4 + shared_attn + KV reserve
    model_path = resolve_model_path(args.model)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=args.local_files_only)
    t_load = time.perf_counter()
    model, moe_cache = load_elastic_moe(
        model_path,
        quant="nf4",
        group_size=64,
        quant_non_experts="shared_attn",
        kv_reserve_mb=args.kv_reserve_mb,
        slab_align_bytes=4096,
        warm_tier2_if_fits=True,
        enable_cpu_fallback=False,
        local_files_only=args.local_files_only,
    )
    moe_cache.wait_tier2_warm(timeout_s=30.0)
    load_s = time.perf_counter() - t_load
    active_dt = resolve_gemm_compute_dtype(dev)
    vram_slots = int(getattr(moe_cache, "num_vram_slots", 0))
    print(
        f"[Load] {args.model} loaded in {load_s:.2f}s | T1 slots={vram_slots} | "
        f"active GEMM dtype={active_dt}",
        flush=True,
    )

    # Warm up Triton JIT & LFU routing frequencies with a 512-token pass
    filler_ids = tok(FILLER_UNIT, add_special_tokens=False).input_ids
    ids4k = torch.tensor([(filler_ids * 200)[:4096]], dtype=torch.long, device=dev)
    with torch.no_grad():
        kv_warm = ElasticKVCache(
            config=model.config, max_seq_len=576, resident_layers=0,
            kv_quant="int8", fused_decode=True, gpu_chunk_tokens=576, enable_bg_daemon=False,
        )
        _ = prefill_chunked(model, ids4k[:, :512], kv_warm, chunk_size=512)
        kv_warm.close()
    gc.collect()
    torch.cuda.empty_cache()

    # 3. 4K Prefill Ablation: Legacy FP16 vs v0.9.2 Auto-Probed GEMM
    ablation_rows: List[Dict[str, Any]] = []
    saved_env = os.environ.pop("ELASTIC_PIN_GEMM_DTYPE", None)
    try:
        if not args.skip_ablation:
            print("\n=== 4K Prefill Ablation (Legacy FP16 vs Auto-Probed, res=0/24) ===", flush=True)
            for cs in args.ablation_chunks:
                pair: Dict[str, Dict[str, Any]] = {}
                for mode_name, dt in (("legacy_fp16", torch.float16), ("auto_probed", preferred_dt)):
                    set_gemm_compute_dtype(dt, 0)
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    kv = ElasticKVCache(
                        config=model.config, max_seq_len=4160, resident_layers=0,
                        kv_quant="int8", fused_decode=True, gpu_chunk_tokens=4160, enable_bg_daemon=False,
                    )
                    moe_cache.reset_stats()
                    try:
                        with torch.no_grad():
                            torch.cuda.synchronize(dev)
                            t0 = time.perf_counter()
                            _ = prefill_chunked(model, ids4k, kv, chunk_size=cs)
                            torch.cuda.synchronize(dev)
                            el = time.perf_counter() - t0
                        peak_mb = torch.cuda.max_memory_allocated() / 1048576.0
                        st = moe_cache.stats()
                        rec = {
                            "chunk_size": cs,
                            "mode": mode_name,
                            "dtype": "float32" if dt == torch.float32 else "float16",
                            "ttft_s": round(el, 3),
                            "prefill_tok_s": round(4096.0 / el, 2),
                            "peak_vram_mb": round(peak_mb, 1),
                            "t1_hit_pct": _extract_t1_pct(st),
                        }
                        pair[mode_name] = rec
                        ablation_rows.append(rec)
                        print(
                            f"  chunk={cs:4d} [{mode_name:11s}]: TTFT={el:6.2f}s ({4096.0/el:6.1f} tok/s) | "
                            f"peak={peak_mb:6.1f} MiB | T1={rec['t1_hit_pct']:5.1f}%",
                            flush=True,
                        )
                    finally:
                        kv.close()
                sp = pair["legacy_fp16"]["ttft_s"] / max(pair["auto_probed"]["ttft_s"], 1e-6)
                print(f"    -> Speedup at chunk={cs}: {sp:.2f}x", flush=True)
    finally:
        set_gemm_compute_dtype(preferred_dt, 0)
        if saved_env is not None:
            os.environ["ELASTIC_PIN_GEMM_DTYPE"] = saved_env

    # 4. Real-Model 4K / 16K / 32K NIAH End-to-End Benchmark
    print("\n=== Real-Model 4K / 16K / 32K NIAH Verification (Auto-Probed + auto_configure) ===", flush=True)
    niah_specs: List[Tuple[str, int, str, int]] = [
        ("4K", 4096, "739418", 1024),
        ("16K", 16384, "941627", 1024),
        ("32K", 32000, "618394", 512),
    ]
    niah_rows: List[Dict[str, Any]] = []
    num_layers = int(model.config.num_hidden_layers)

    for label, ctx_target, passkey, cs in niah_specs:
        input_ids = build_niah_prompt(tok, ctx_target, passkey).to(dev)
        actual_len = int(input_ids.shape[1])
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        kv = ElasticKVCache.auto_configure(
            model,
            max_seq_len=actual_len + 64,
            kv_quant="int8",
            fused_decode=True,
            headroom_mb=args.headroom_mb,
        )
        try:
            with torch.no_grad():
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                out = prefill_chunked(model, input_ids, kv, chunk_size=cs)
                torch.cuda.synchronize(dev)
                ttft = time.perf_counter() - t0
                peak_mb = torch.cuda.max_memory_allocated() / 1048576.0

                gen = [int(out.logits[:, -1, :].argmax(dim=-1).item())]
                td0 = time.perf_counter()
                for _ in range(23):
                    if gen[-1] == tok.eos_token_id:
                        break
                    nt = torch.tensor([[gen[-1]]], device=dev)
                    out = model(input_ids=nt, cache=kv, use_cache=True, logits_to_keep=1)
                    gen.append(int(out.logits[:, -1, :].argmax(dim=-1).item()))
                torch.cuda.synchronize(dev)
                dec_s = max(time.perf_counter() - td0, 1e-6)
                dec_tokens = max(len(gen) - 1, 0)
                dec_tps = dec_tokens / dec_s
                ans = tok.decode(gen, skip_special_tokens=True).strip()
                ok = passkey in ans

            row = {
                "context_label": label,
                "prompt_tokens": actual_len,
                "chunk_size": cs,
                "resident_layers": int(kv.resident_layers),
                "total_layers": num_layers,
                "fused_decode_calls": int(kv.fused_decode_calls),
                "ttft_s": round(ttft, 2),
                "prefill_tok_s": round(actual_len / ttft, 2),
                "decode_tok_s": round(dec_tps, 2),
                "decode_tokens": dec_tokens,
                "peak_vram_mb": round(peak_mb, 1),
                "expected_passkey": passkey,
                "answer": ans,
                "pass": bool(ok),
            }
            niah_rows.append(row)
            print(
                f"  [NIAH {label:3s} ctx={actual_len:5d} cs={cs:4d}] res={row['resident_layers']:2d}/{num_layers} | "
                f"fused={row['fused_decode_calls']:3d} | TTFT={ttft:5.1f}s ({row['prefill_tok_s']:5.1f} tok/s) | "
                f"dec={dec_tps:5.2f} tok/s | peak={peak_mb:6.1f} MiB | got={ans!r} -> {'PASS' if ok else 'FAIL'}",
                flush=True,
            )
        finally:
            kv.close()
            del input_ids

    moe_cache.close()

    # 5. Save CSV & JSON outputs
    out_csv = Path(args.out_csv)
    out_json = Path(args.out_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    csv_fields = [
        "section", "label", "prompt_tokens", "chunk_size", "mode", "resident_layers",
        "ttft_s", "prefill_tok_s", "decode_tok_s", "peak_vram_mb", "pass",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in ablation_rows:
            w.writerow({
                "section": "4k_prefill_ablation",
                "label": f"4K_cs{r['chunk_size']}",
                "prompt_tokens": 4096,
                "chunk_size": r["chunk_size"],
                "mode": r["mode"],
                "resident_layers": 0,
                "ttft_s": r["ttft_s"],
                "prefill_tok_s": r["prefill_tok_s"],
                "decode_tok_s": "",
                "peak_vram_mb": r["peak_vram_mb"],
                "pass": True,
            })
        for r in niah_rows:
            w.writerow({
                "section": "niah_e2e",
                "label": r["context_label"],
                "prompt_tokens": r["prompt_tokens"],
                "chunk_size": r["chunk_size"],
                "mode": "auto_probed_int8_kv",
                "resident_layers": r["resident_layers"],
                "ttft_s": r["ttft_s"],
                "prefill_tok_s": r["prefill_tok_s"],
                "decode_tok_s": r["decode_tok_s"],
                "peak_vram_mb": r["peak_vram_mb"],
                "pass": r["pass"],
            })

    summary = {
        "version": "0.9.2",
        "model": args.model,
        "hardware": {
            "gpu": hw.gpu_name,
            "compute_capability": f"{hw.compute_major}.{hw.compute_minor}",
            "vram_total_mb": round(float(hw.vram_total_mb), 1),
            "host_ram_mb": round(float(hw.host_ram_total_mb), 1),
            "torch_version": torch.__version__,
            "cuda_version": str(torch.version.cuda),
        },
        "gemm_probe": {
            "preferred_dtype": "float32" if preferred_dt == torch.float32 else "float16",
            "fp16_tflops": round(fp16_tf, 3),
            "fp32_tflops": round(fp32_tf, 3),
        },
        "dequant_microbench": deq_stats,
        "load_time_s": round(load_s, 2),
        "vram_slots": vram_slots,
        "prefill_ablation_4k": ablation_rows,
        "niah_e2e": niah_rows,
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {out_csv} and {out_json}", flush=True)


if __name__ == "__main__":
    main()
