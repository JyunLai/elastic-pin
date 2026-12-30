"""v0.9.1 Generic MoE & Fused AWQ Benchmark Suite.

1. End-to-End 3-Tier NF4 Benchmark on Qwen/Qwen1.5-MoE-A2.7B-Chat (14.3B) at 6 GiB VRAM:
   - Measures .epmoe load / Tier-2 warm-up, standalone shared_expert latency, bit-exact parity,
     and apples-to-apples Shared-Expert x Tier-2 DMA Overlap (OFF vs ON, 2 rounds each).
2. SM 7.5+ AWQ Kernel Micro-Benchmark (Qwen3-30B-A3B shape: H=2048, I=768, top_k=8, g128):
   - Compares Unfused Dequant+MM, Unfused AWQ GEMV Loop, and Fused awq_moe_fused_swiglu,
     plus standalone coalesced awq_gemv (2048 -> 4096, g128).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from elastic_pin import load_elastic_moe
from elastic_pin.codecs.awq import (
    awq_gemv,
    awq_linear_dequant,
    awq_moe_fused_swiglu,
    pack_awq_gemm_ref,
)

warnings.filterwarnings("ignore", category=FutureWarning)

DEFAULT_MODEL = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
DEFAULT_PROMPT = "Explain how Mixture-of-Experts routing works in 2 concise sentences."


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


def _cuda_time_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return float(ev0.elapsed_time(ev1)) / float(iters)


def run_qwen15_moe_e2e(
    model_path: str,
    *,
    warmup_tokens: int = 8,
    decode_tokens: int = 48,
    rounds: int = 2,
    local_files_only: bool = True,
) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=local_files_only)
    prompt_txt = tok.apply_chat_template(
        [{"role": "user", "content": DEFAULT_PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok(prompt_txt, return_tensors="pt").input_ids.to("cuda:0")

    t_load0 = time.perf_counter()
    model, cache = load_elastic_moe(
        model_path,
        quant="nf4",
        group_size=64,
        slab_align_bytes=4096,
        warm_tier2_if_fits=True,
        enable_cpu_fallback=False,
        local_files_only=local_files_only,
    )
    load_s = time.perf_counter() - t_load0

    t_warm0 = time.perf_counter()
    cache.wait_tier2_warm(timeout_s=30.0)
    warm_s = time.perf_counter() - t_warm0

    free_b, total_b = torch.cuda.mem_get_info()
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    attached = sum(1 for l in model.model.layers if getattr(l.mlp, "_elastic_shared_overlap", False))

    # Measure standalone 24-layer shared_expert cost (FP16)
    hidden_dim = int(model.config.hidden_size)
    x_dummy = torch.randn((1, hidden_dim), device="cuda:0", dtype=torch.float16)
    shared_bytes = 0
    for layer in model.model.layers:
        for mod in (getattr(layer.mlp, "shared_expert", None), getattr(layer.mlp, "shared_expert_gate", None)):
            if mod is not None:
                for p in mod.parameters():
                    shared_bytes += p.numel() * p.element_size()

    def _run_all_shared():
        with torch.no_grad():
            for layer in model.model.layers:
                s = layer.mlp.shared_expert(x_dummy)
                sg = getattr(layer.mlp, "shared_expert_gate", None)
                if sg is not None:
                    s = torch.sigmoid(sg(x_dummy)) * s

    shared_ms = _cuda_time_ms(_run_all_shared, warmup=5, iters=30)
    shared_gb_s = (shared_bytes / 1e9) / (shared_ms / 1e3)

    # Bit-exact parity check (Overlap OFF vs ON on warm experts)
    t1 = torch.tensor([[151644]], device="cuda:0", dtype=torch.long)
    with torch.no_grad():
        _ = model(input_ids=t1, use_cache=False)
        cache._enable_shared_expert_overlap = False
        l_off = model(input_ids=t1, use_cache=False).logits.float()
        cache._enable_shared_expert_overlap = True
        l_on = model(input_ids=t1, use_cache=False).logits.float()
    parity_max_diff = float((l_off - l_on).abs().max().item())
    parity_top1 = bool(int(l_off.argmax()) == int(l_on.argmax()))

    # Stabilize LFU cache & pinned pool before A/B rounds
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        pkv, nt = out.past_key_values, out.logits[:, -1:, :].argmax(dim=-1)
        for _ in range(24):
            out = model(input_ids=nt, past_key_values=pkv, use_cache=True)
            pkv, nt = out.past_key_values, out.logits[:, -1:, :].argmax(dim=-1)

    runs: List[Dict[str, Any]] = []
    for r in range(1, rounds + 1):
        for mode_label, overlap_on in [("Serial (Overlap OFF)", False), ("DMA Overlap (ON)", True)]:
            cache._enable_shared_expert_overlap = overlap_on
            with torch.no_grad():
                out = model(input_ids=ids, use_cache=True)
                pkv, nt = out.past_key_values, out.logits[:, -1:, :].argmax(dim=-1)
                for _ in range(warmup_tokens):
                    out = model(input_ids=nt, past_key_values=pkv, use_cache=True)
                    pkv, nt = out.past_key_values, out.logits[:, -1:, :].argmax(dim=-1)
            cache.reset_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(decode_tokens):
                    out = model(input_ids=nt, past_key_values=pkv, use_cache=True)
                    pkv, nt = out.past_key_values, out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
            ms_tok = (time.perf_counter() - t0) * 1000.0 / float(decode_tokens)
            tok_s = 1000.0 / ms_tok
            st = cache.stats()
            t1_hit_pct = 100.0 * st.tier1_vram_hits / max(st.total_expert_calls, 1)
            row = {
                "round": r,
                "mode": mode_label,
                "overlap_on": overlap_on,
                "vram_slots": int(cache.num_vram_slots),
                "total_experts": int(cache.manifest.num_layers * cache.manifest.num_experts),
                "tok_s": round(tok_s, 2),
                "ms_tok": round(ms_tok, 2),
                "t1_hit_pct": round(t1_hit_pct, 1),
                "blk_fb": int(st.tier2_blocking_dma_fallbacks),
                "pinned_slabs": int(st.pool_stats.pinned_slabs),
                "bg_reclaims": int(st.pool_stats.bg_reclaims),
            }
            runs.append(row)
            print(
                f"  [R{r}] {mode_label:21s}: {tok_s:6.2f} tok/s ({ms_tok:5.2f} ms/tok) | "
                f"T1={t1_hit_pct:4.1f}% | blk_fb={st.tier2_blocking_dma_fallbacks}"
            )

    peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    res = {
        "model": DEFAULT_MODEL,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_mib": round(total_b / (1024.0 * 1024.0), 1),
        "gpu_free_after_load_mib": round(free_b / (1024.0 * 1024.0), 1),
        "peak_vram_mib": round(peak_vram_mb, 1),
        "load_s": round(load_s, 2),
        "warm_s": round(warm_s, 2),
        "vram_slots": int(cache.num_vram_slots),
        "total_experts": int(cache.manifest.num_layers * cache.manifest.num_experts),
        "overlap_layers_attached": int(attached),
        "shared_expert_mib": round(shared_bytes / (1024.0 * 1024.0), 1),
        "shared_expert_ms": round(shared_ms, 2),
        "shared_expert_gb_s": round(shared_gb_s, 1),
        "parity_max_diff": parity_max_diff,
        "parity_top1_match": parity_top1,
        "runs": runs,
    }

    cache.close()
    del model, cache
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_awq_kernel_microbench() -> Dict[str, Any]:
    """Benchmark AWQ MoE kernels (Qwen3-30B-A3B shape: H=2048, I=768, top_k=8, g128) & Dense GEMV."""
    gc.collect()
    torch.cuda.empty_cache()

    H, I, G = 2048, 768, 128
    num_experts, top_k = 16, 8
    torch.manual_seed(42)

    experts_packed = []
    for _ in range(num_experts):
        w_gu = (torch.randn((H, 2 * I), dtype=torch.float16) * 0.02)
        w_dn = (torch.randn((I, H), dtype=torch.float16) * 0.02)
        gu_qw, gu_qz, gu_sc = pack_awq_gemm_ref(w_gu, group_size=G)
        dn_qw, dn_qz, dn_sc = pack_awq_gemm_ref(w_dn, group_size=G)
        experts_packed.append((
            gu_qw.cuda().contiguous(), gu_qz.cuda().contiguous(), gu_sc.cuda().contiguous(),
            dn_qw.cuda().contiguous(), dn_qz.cuda().contiguous(), dn_sc.cuda().contiguous(),
        ))

    gu_qw0, gu_qz0, gu_sc0, dn_qw0, dn_qz0, dn_sc0 = experts_packed[0]
    gu_nb = gu_qw0.numel() * 4
    gu_z_nb = gu_qz0.numel() * 4
    gu_s_nb = gu_sc0.numel() * 2
    dn_nb = dn_qw0.numel() * 4
    dn_z_nb = dn_qz0.numel() * 4
    dn_s_nb = dn_sc0.numel() * 2
    expert_bytes = gu_nb + gu_z_nb + gu_s_nb + dn_nb + dn_z_nb + dn_s_nb

    layer_buf_u8 = torch.empty((num_experts, expert_bytes), device="cuda:0", dtype=torch.uint8)
    for e, (gu_qw, gu_qz, gu_sc, dn_qw, dn_qz, dn_sc) in enumerate(experts_packed):
        off = 0
        for t in (gu_qw, gu_qz, gu_sc, dn_qw, dn_qz, dn_sc):
            raw = t.view(torch.uint8).reshape(-1)
            layer_buf_u8[e, off : off + raw.numel()] = raw
            off += raw.numel()

    layer_buf_i32 = layer_buf_u8.view(torch.int32)
    layer_buf_f16 = layer_buf_u8.view(torch.float16)

    x = torch.randn((1, H), device="cuda:0", dtype=torch.float16)
    topk_list = [0, 2, 4, 6, 8, 10, 12, 14]
    topk_idx = torch.tensor(topk_list, device="cuda:0", dtype=torch.int32)
    topk_wt = torch.full((top_k,), 1.0 / top_k, device="cuda:0", dtype=torch.float32)
    mid_holder = [None]
    scratch_gu = [None]
    scratch_dn = [None]

    fused_kwargs = dict(
        num_experts=num_experts,
        hidden_dim=H,
        inter_dim=I,
        group_size=G,
        gu_qz_off_i32=gu_nb // 4,
        gu_sc_off_f16=(gu_nb + gu_z_nb) // 2,
        dn_qw_off_i32=(gu_nb + gu_z_nb + gu_s_nb) // 4,
        dn_qz_off_i32=(gu_nb + gu_z_nb + gu_s_nb + dn_nb) // 4,
        dn_sc_off_f16=(gu_nb + gu_z_nb + gu_s_nb + dn_nb + dn_z_nb) // 2,
        mid_holder=mid_holder,
    )

    def _run_unfused_dequant():
        acc = torch.zeros_like(x)
        w_scalar = 1.0 / top_k
        for e in topk_list:
            gu_qw, gu_qz, gu_sc, dn_qw, dn_qz, dn_sc = experts_packed[e]
            gu = awq_linear_dequant(x, gu_qw, gu_qz, gu_sc, group_size=G, scratch_holder=scratch_gu)
            mid = F.silu(gu[:, :I]) * gu[:, I:]
            dn = awq_linear_dequant(mid, dn_qw, dn_qz, dn_sc, group_size=G, scratch_holder=scratch_dn)
            acc.add_(dn, alpha=w_scalar)
        return acc

    def _run_unfused_gemv():
        acc = torch.zeros_like(x)
        w_scalar = 1.0 / top_k
        for e in topk_list:
            gu_qw, gu_qz, gu_sc, dn_qw, dn_qz, dn_sc = experts_packed[e]
            gu = awq_gemv(x, gu_qw, gu_qz, gu_sc, group_size=G)
            mid = F.silu(gu[:, :I]) * gu[:, I:]
            dn = awq_gemv(mid, dn_qw, dn_qz, dn_sc, group_size=G)
            acc.add_(dn, alpha=w_scalar)
        return acc

    def _run_fused():
        return awq_moe_fused_swiglu(x, topk_idx, topk_wt, layer_buf_i32, layer_buf_f16, **fused_kwargs)

    with torch.no_grad():
        ref_out = _run_unfused_gemv().float()
        fused_out = _run_fused().float()
    awq_parity_diff = float((ref_out - fused_out).abs().max().item())

    bytes_8exp = top_k * expert_bytes
    ms_dequant = _cuda_time_ms(_run_unfused_dequant, warmup=10, iters=50)
    ms_gemv_loop = _cuda_time_ms(_run_unfused_gemv, warmup=10, iters=50)
    ms_fused = _cuda_time_ms(_run_fused, warmup=20, iters=100)

    # Dense coalesced awq_gemv (2048 -> 4096, g128)
    w_dense = torch.randn((2048, 4096), dtype=torch.float16) * 0.02
    dqw, dqz, dsc = pack_awq_gemm_ref(w_dense, group_size=128)
    dqw, dqz, dsc = dqw.cuda().contiguous(), dqz.cuda().contiguous(), dsc.cuda().contiguous()
    dense_bytes = dqw.numel() * 4 + dqz.numel() * 4 + dsc.numel() * 2
    ms_dense_gemv = _cuda_time_ms(lambda: awq_gemv(x, dqw, dqz, dsc, group_size=128), warmup=20, iters=200)

    res = {
        "shape": f"H={H}, I={I}, top_k={top_k}, g{G}",
        "bytes_per_layer": int(bytes_8exp),
        "fused_parity_max_diff": round(awq_parity_diff, 6),
        "unfused_dequant_ms": round(ms_dequant, 3),
        "unfused_dequant_gb_s": round((bytes_8exp / 1e9) / (ms_dequant / 1e3), 1),
        "unfused_gemv_ms": round(ms_gemv_loop, 3),
        "unfused_gemv_gb_s": round((bytes_8exp / 1e9) / (ms_gemv_loop / 1e3), 1),
        "fused_moe_ms": round(ms_fused, 3),
        "fused_moe_gb_s": round((bytes_8exp / 1e9) / (ms_fused / 1e3), 1),
        "speedup_vs_dequant": round(ms_dequant / ms_fused, 2),
        "speedup_vs_gemv_loop": round(ms_gemv_loop / ms_fused, 2),
        "dense_gemv_shape": "2048->4096, g128",
        "dense_gemv_ms": round(ms_dense_gemv, 4),
        "dense_gemv_gb_s": round((dense_bytes / 1e9) / (ms_dense_gemv / 1e3), 1),
    }
    print("\n=== AWQ Kernel Micro-Benchmark (Qwen3-30B-A3B Shape) ===")
    print(f"  Unfused Dequant+MM  : {res['unfused_dequant_ms']:.3f} ms/layer ({res['unfused_dequant_gb_s']:.1f} GB/s)")
    print(f"  Unfused AWQ GEMV x8 : {res['unfused_gemv_ms']:.3f} ms/layer ({res['unfused_gemv_gb_s']:.1f} GB/s)")
    print(
        f"  Fused AWQ MoE SwiGLU: {res['fused_moe_ms']:.3f} ms/layer ({res['fused_moe_gb_s']:.1f} GB/s) | "
        f"{res['speedup_vs_dequant']:.2f}x vs Dequant, {res['speedup_vs_gemv_loop']:.2f}x vs GEMV loop | "
        f"max_diff={res['fused_parity_max_diff']}"
    )
    print(f"  Dense awq_gemv      : {res['dense_gemv_ms']:.4f} ms ({res['dense_gemv_gb_s']:.1f} GB/s)")

    del experts_packed, layer_buf_u8, layer_buf_i32, layer_buf_f16, dqw, dqz, dsc
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Elastic-Pin v0.9.1 Generic MoE & Fused AWQ Benchmark")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--warmup-tokens", type=int, default=8)
    ap.add_argument("--decode-tokens", type=int, default=48)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--skip-awq", action="store_true")
    ap.add_argument("--out-csv", default="results/v091_generic_moe_bench.csv")
    ap.add_argument("--out-json", default="results/v091_generic_moe_summary.json")
    args = ap.parse_args()

    summary: Dict[str, Any] = {}
    if not args.skip_e2e:
        model_path = resolve_model_path(args.model)
        print(f"=== E2E Generic MoE Benchmark: {model_path} ===")
        summary["e2e_qwen15_moe"] = run_qwen15_moe_e2e(
            model_path,
            warmup_tokens=args.warmup_tokens,
            decode_tokens=args.decode_tokens,
            rounds=args.rounds,
        )
    if not args.skip_awq:
        summary["awq_microbench"] = run_awq_kernel_microbench()

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "name", "metric_primary", "unit_primary", "metric_secondary", "unit_secondary", "extra"])
        if "e2e_qwen15_moe" in summary:
            e2e = summary["e2e_qwen15_moe"]
            w.writerow(["e2e", "shared_expert_standalone_24L", e2e["shared_expert_ms"], "ms/tok", e2e["shared_expert_gb_s"], "GB/s", f"{e2e['shared_expert_mib']} MiB"])
            for r in e2e["runs"]:
                w.writerow([
                    "e2e",
                    f"R{r['round']} {r['mode']}",
                    r["tok_s"],
                    "tok/s",
                    r["ms_tok"],
                    "ms/tok",
                    f"slots={r['vram_slots']}/{r['total_experts']};t1={r['t1_hit_pct']}%;blk_fb={r['blk_fb']}",
                ])
        if "awq_microbench" in summary:
            awq = summary["awq_microbench"]
            w.writerow(["awq", "unfused_dequant_mm_8exp", awq["unfused_dequant_ms"], "ms/layer", awq["unfused_dequant_gb_s"], "GB/s", awq["shape"]])
            w.writerow(["awq", "unfused_awq_gemv_8exp", awq["unfused_gemv_ms"], "ms/layer", awq["unfused_gemv_gb_s"], "GB/s", awq["shape"]])
            w.writerow(["awq", "fused_awq_moe_swiglu_8exp", awq["fused_moe_ms"], "ms/layer", awq["fused_moe_gb_s"], "GB/s", f"{awq['speedup_vs_dequant']}x vs dequant"])
            w.writerow(["awq", "dense_awq_gemv", awq["dense_gemv_ms"], "ms", awq["dense_gemv_gb_s"], "GB/s", awq["dense_gemv_shape"]])

    print(f"\n[OK] Wrote {out_csv} and {out_json}")


if __name__ == "__main__":
    main()
