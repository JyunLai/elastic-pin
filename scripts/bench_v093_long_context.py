#!/usr/bin/env python3
"""Reproducible v0.9.3 long-context benchmark (M1 INT4, M2 rebalance, M3 Quest sparse).

Suites (comma-separated via --suites):
  - 32k-int8:      Optional v0.9.2 INT8 fused Flash-Decode baseline.
  - 32k-m1-m2-m3:  Single 32K prefill -> M1 dense -> M2-A promote-only -> M2-B
                   full-resident rebalance -> M3 page index + resident sparse sweep.
  - 32k-offload:   Zero-MoE-borrow 32K dense offload vs M3 sparse compact page fetch.
  - 64k-hybrid:    64K YaRN 2x (zero alloc retries with expandable_segments) hybrid
                   sparse sweep vs same-residency 64K dense baseline (ignore_eos timing).

Example usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=python \
      python scripts/bench_v093_long_context.py \
      --suites 32k-m1-m2-m3,32k-offload,64k-hybrid \
      --output-json results/v093_long_context.json
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Must be configured before torch initializes the CUDA caching allocator.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if PYTHON_DIR.is_dir() and str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import torch
import transformers
from transformers import AutoTokenizer

from elastic_pin import ElasticKVCache, load_elastic_moe, prefill_chunked, rebalance_moe_kv

warnings.filterwarnings("ignore", category=FutureWarning)

DEFAULT_MODEL_DIR_NAME = "models--Qwen--Qwen1.5-MoE-A2.7B-Chat"
VALID_SUITES = ("32k-int8", "32k-m1-m2-m3", "32k-offload", "64k-hybrid")
DEFAULT_SUITES = "32k-m1-m2-m3,32k-offload,64k-hybrid"


def parse_int_list(raw: str) -> List[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Expected comma-separated positive integers, got {raw!r}")
    return vals


def parse_suites(raw: str) -> List[str]:
    if raw.strip().lower() == "all":
        return list(VALID_SUITES)
    suites = [s.strip().lower() for s in raw.split(",") if s.strip()]
    unknown = [s for s in suites if s not in VALID_SUITES]
    if unknown:
        raise ValueError(f"Unknown suite(s): {unknown}. Valid choices: {list(VALID_SUITES)} or 'all'")
    if not suites:
        raise ValueError("No suites selected.")
    return suites


def resolve_model_path(explicit: Optional[str], allow_download: bool) -> str:
    if explicit:
        return explicit
    snap_root = Path.home() / ".cache" / "huggingface" / "hub" / DEFAULT_MODEL_DIR_NAME / "snapshots"
    if snap_root.is_dir():
        snaps = sorted(d for d in snap_root.iterdir() if d.is_dir())
        if snaps:
            return str(snaps[-1])
    if allow_download:
        return "Qwen/Qwen1.5-MoE-A2.7B-Chat"
    raise FileNotFoundError(
        f"Local snapshot not found under {snap_root}. Pass --model-path or --allow-download."
    )


def get_git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def collect_env_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": get_git_commit(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "transformers": transformers.__version__,
        "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_total_mib"] = round(props.total_memory / 1048576.0, 1)
    return info


def cuda_mem_snapshot() -> Dict[str, Any]:
    ms = torch.cuda.memory_stats()
    alloc_mb = ms.get("allocated_bytes.all.current", 0) / 1048576.0
    res_mb = ms.get("reserved_bytes.all.current", 0) / 1048576.0
    return {
        "alloc_mb": round(alloc_mb, 1),
        "reserved_mb": round(res_mb, 1),
        "gap_mb": round(res_mb - alloc_mb, 1),
        "num_alloc_retries": int(ms.get("num_alloc_retries", 0)),
    }


def apply_yarn_rope_scaling(model: Any, factor: float = 2.0, orig_max_pos: int = 32768) -> Dict[str, Any]:
    """Enable YaRN RoPE scaling while preserving rope_theta across transformers 4.x/5.x."""
    cfg = model.config
    target_max = int(round(orig_max_pos * factor))

    old_rp = getattr(cfg, "rope_parameters", None)
    rope_theta = old_rp.get("rope_theta") if isinstance(old_rp, dict) else None
    if rope_theta is None:
        rope_theta = getattr(cfg, "rope_theta", None)
    if rope_theta is None:
        rope_theta = 1000000.0  # Qwen1.5-MoE default

    cfg.max_position_embeddings = target_max
    cfg.rope_theta = float(rope_theta)

    yarn_dict = {
        "rope_type": "yarn",
        "rope_theta": float(rope_theta),
        "factor": float(factor),
        "original_max_position_embeddings": int(orig_max_pos),
    }
    if hasattr(cfg, "rope_parameters"):
        rp = dict(old_rp) if isinstance(old_rp, dict) else {}
        rp.update(yarn_dict)
        cfg.rope_parameters = rp
    else:
        cfg.rope_scaling = dict(yarn_dict)

    base_model = getattr(model, "model", model)
    old_rot = getattr(base_model, "rotary_emb", None)
    if old_rot is None:
        raise RuntimeError("Could not locate base_model.rotary_emb for YaRN scaling.")
    dev = old_rot.inv_freq.device
    old_inv_freq = old_rot.inv_freq.detach().clone()

    rot_cls = type(old_rot)
    sig = inspect.signature(rot_cls.__init__)
    kwargs: Dict[str, Any] = {}
    if "config" in sig.parameters:
        kwargs["config"] = cfg
    if "device" in sig.parameters:
        kwargs["device"] = dev
    new_rot = rot_cls(**kwargs).to(dev)
    base_model.rotary_emb = new_rot

    for layer in getattr(base_model, "layers", []):
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "rotary_emb") and attn.rotary_emb is not None:
            attn.rotary_emb = new_rot

    inv_diff = float((new_rot.inv_freq.float() - old_inv_freq.float()).abs().max())
    attn_scale = float(getattr(new_rot, "attention_scaling", 1.0))
    rope_type = getattr(new_rot, "rope_type", None)
    if factor > 1.0 and (inv_diff <= 1e-6 or attn_scale <= 1.02):
        raise RuntimeError(
            f"YaRN RoPE failed to activate: rope_type={rope_type}, attn_scale={attn_scale}, inv_diff={inv_diff}"
        )

    info = {
        "rope_type": rope_type,
        "rope_theta": float(rope_theta),
        "factor": float(factor),
        "max_position_embeddings": target_max,
        "attention_scaling": round(attn_scale, 4),
        "inv_freq_max_diff": round(inv_diff, 6),
    }
    print(
        f"[YaRN Active] transformers={transformers.__version__} | rope_type={rope_type} | "
        f"rope_theta={rope_theta} | max_pos={target_max} | "
        f"attn_scale={attn_scale:.4f} | inv_freq_max_diff={inv_diff:.6f}",
        flush=True,
    )
    return info


def build_niah_prompt(tok: Any, ctx_target: int, passkey: str, depth: float) -> torch.Tensor:
    filler = (
        "The archival ledger records standard municipal weather observations, canal lock maintenance "
        "schedules, and routine quarterly supply inventories across the northern district. "
    )
    filler_ids = tok(filler, add_special_tokens=False).input_ids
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


def collect_eos_ids(tok: Any) -> Set[int]:
    eos_ids: Set[int] = set()
    raw_eos = tok.eos_token_id
    if isinstance(raw_eos, int):
        eos_ids.add(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        eos_ids.update(int(x) for x in raw_eos if x is not None)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)
    return eos_ids


def pick_next_token(logits_1d: torch.Tensor, eos_ids: Set[int], avoid_eos: bool) -> int:
    if not avoid_eos:
        return int(logits_1d.argmax(dim=-1).item())
    _, top_idx = torch.topk(logits_1d, k=min(8, int(logits_1d.numel())))
    for idx in top_idx.tolist():
        if idx not in eos_ids:
            return int(idx)
    return int(top_idx[0].item())


def drop_to_len(kv: ElasticKVCache, target_len: int) -> None:
    drop_n = kv.get_seq_length(0) - target_len
    if drop_n > 0:
        kv.crop(-drop_n)


def bench_decode(
    model: Any,
    kv: ElasticKVCache,
    moe_cache: Any,
    first_logits_1d: torch.Tensor,
    tok: Any,
    passkey: str,
    *,
    timed_steps: int = 20,
    ignore_eos_timing: bool = False,
) -> Dict[str, Any]:
    """Measure steady-state decode throughput while recording the natural (pre-EOS) answer."""
    eos_ids = collect_eos_ids(tok)
    natural_first = pick_next_token(first_logits_1d, eos_ids, avoid_eos=False)
    hit_eos = natural_first in eos_ids
    ans_ids: List[int] = [] if hit_eos else [natural_first]
    cur_tok = (
        pick_next_token(first_logits_1d, eos_ids, avoid_eos=True)
        if (hit_eos and ignore_eos_timing)
        else natural_first
    )

    # 1 warmup decode step
    steps_done = 0
    if not (hit_eos and not ignore_eos_timing):
        nt = torch.tensor([[cur_tok]], device="cuda:0")
        out = model(input_ids=nt, cache=kv, use_cache=True, logits_to_keep=1)
        logits = out.logits[0, -1, :]
        nat_tok = pick_next_token(logits, eos_ids, avoid_eos=False)
        if not hit_eos:
            if nat_tok in eos_ids:
                hit_eos = True
            else:
                ans_ids.append(nat_tok)
        cur_tok = (
            pick_next_token(logits, eos_ids, avoid_eos=True)
            if (hit_eos and ignore_eos_timing)
            else nat_tok
        )

    torch.cuda.synchronize()
    moe_cache.reset_stats()
    h2d_before = kv.h2d_bytes
    sp_before = getattr(kv, "sparse_decode_calls", 0)
    sp_off_before = getattr(kv, "sparse_offload_fetches", 0)
    pg_fetched_before = getattr(kv, "sparse_offload_pages_fetched", 0)
    pg_total_before = getattr(kv, "sparse_offload_pages_total", 0)

    t0 = time.perf_counter()
    for _ in range(timed_steps):
        if hit_eos and not ignore_eos_timing:
            break
        nt = torch.tensor([[cur_tok]], device="cuda:0")
        out = model(input_ids=nt, cache=kv, use_cache=True, logits_to_keep=1)
        logits = out.logits[0, -1, :]
        nat_tok = pick_next_token(logits, eos_ids, avoid_eos=False)
        if not hit_eos:
            if nat_tok in eos_ids:
                hit_eos = True
            else:
                ans_ids.append(nat_tok)
        cur_tok = (
            pick_next_token(logits, eos_ids, avoid_eos=True)
            if (hit_eos and ignore_eos_timing)
            else nat_tok
        )
        steps_done += 1
    torch.cuda.synchronize()

    dt = max(time.perf_counter() - t0, 1e-6)
    ans = tok.decode(ans_ids, skip_special_tokens=True).strip()
    pg_total_delta = getattr(kv, "sparse_offload_pages_total", 0) - pg_total_before
    pg_fetched_delta = getattr(kv, "sparse_offload_pages_fetched", 0) - pg_fetched_before
    mem = cuda_mem_snapshot()
    kv_st = kv.stats()
    moe_st = moe_cache.stats()

    return {
        "decode_tok_s": round(steps_done / dt, 2) if steps_done > 0 else 0.0,
        "decode_ms_per_tok": round((dt * 1000.0) / steps_done, 1) if steps_done > 0 else 0.0,
        "timed_steps": steps_done,
        "natural_tokens": len(ans_ids),
        "resident_layers": kv.resident_layers,
        "num_layers": kv.num_layers,
        "moe_slots": moe_cache.num_vram_slots,
        "moe_t1_hit_pct": round(moe_st.tier1_hit_rate * 100.0, 1),
        "kv_h2d_mib_per_tok": round((kv.h2d_bytes - h2d_before) / max(steps_done, 1) / 1048576.0, 1),
        "gpu_ws_mb": round(float(kv_st.get("gpu_workspace_mb", 0.0)), 1),
        "sparse_decode_calls": getattr(kv, "sparse_decode_calls", 0) - sp_before,
        "sparse_offload_fetches": getattr(kv, "sparse_offload_fetches", 0) - sp_off_before,
        "sparse_offload_pages_ratio_pct": (
            round(100.0 * pg_fetched_delta / pg_total_delta, 1) if pg_total_delta > 0 else None
        ),
        "answer": ans,
        "niah_pass": passkey in ans,
        **mem,
    }


def load_model_and_cache(
    model_path: str,
    *,
    kv_reserve_mb: float,
    local_files_only: bool,
) -> Tuple[Any, Any]:
    model, moe_cache = load_elastic_moe(
        model_path,
        quant="nf4",
        group_size=64,
        quant_non_experts="shared_attn",
        kv_reserve_mb=kv_reserve_mb,
        slab_align_bytes=4096,
        warm_tier2_if_fits=True,
        enable_cpu_fallback=False,
        local_files_only=local_files_only,
    )
    moe_cache.wait_tier2_warm(timeout_s=30.0)
    return model, moe_cache


def release_model(model: Any, moe_cache: Any) -> None:
    try:
        moe_cache.close()
    finally:
        del model, moe_cache
        gc.collect()
        torch.cuda.empty_cache()


def run_suite_32k_int8(args: argparse.Namespace, model_path: str, tok: Any) -> Dict[str, Any]:
    print("\n=== Suite: 32k-int8 (v0.9.2 INT8 Dense Baseline) ===", flush=True)
    model, moe_cache = load_model_and_cache(
        model_path, kv_reserve_mb=args.kv_reserve_32k, local_files_only=not args.allow_download
    )
    kv = None
    try:
        input_ids = build_niah_prompt(tok, args.ctx_32k, args.passkey_32k, depth=args.depth_32k).to("cuda:0")
        actual_len = int(input_ids.shape[1])
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        kv = ElasticKVCache.auto_configure(
            model,
            max_seq_len=actual_len + max(96, args.timed_tokens + 32),
            kv_quant="int8",
            fused_decode=True,
            headroom_mb=220.0,
        )
        with torch.no_grad():
            t0 = time.perf_counter()
            out = prefill_chunked(model, input_ids, kv, chunk_size=args.chunk_32k)
            torch.cuda.synchronize()
            ttft = time.perf_counter() - t0
            first_logits = out.logits[0, -1, :].detach().clone()
            del out
            pre_mem = cuda_mem_snapshot()
            print(
                f"[32K INT8 Prefill] ctx={actual_len} TTFT={ttft:.1f}s | res={kv.resident_layers}/{kv.num_layers} | "
                f"moe_slots={moe_cache.num_vram_slots} | retries={pre_mem['num_alloc_retries']}",
                flush=True,
            )
            res = bench_decode(
                model,
                kv,
                moe_cache,
                first_logits,
                tok,
                args.passkey_32k,
                timed_steps=args.timed_tokens,
                ignore_eos_timing=True,
            )
            print(
                f"[v0.9.2 INT8 Dense] decode={res['decode_tok_s']:.2f} tok/s ({res['decode_ms_per_tok']:.1f} ms/tok) | "
                f"kv_h2d={res['kv_h2d_mib_per_tok']:.1f} MiB/tok | T1={res['moe_t1_hit_pct']:.1f}% | "
                f"got={res['answer']!r} -> {'PASS' if res['niah_pass'] else 'FAIL'}",
                flush=True,
            )
        return {
            "ctx_len": actual_len,
            "ttft_s": round(ttft, 1),
            "prefill_mem": pre_mem,
            "runs": [{"label": "v0.9.2-int8-dense", **res}],
        }
    finally:
        if kv is not None:
            kv.close()
        release_model(model, moe_cache)


def run_suite_32k_m1_m2_m3(args: argparse.Namespace, model_path: str, tok: Any) -> Dict[str, Any]:
    print("\n=== Suite: 32k-m1-m2-m3 (M1 Dense -> M2-A Promote -> M2-B Rebalance -> M3 Resident Sparse) ===", flush=True)
    model, moe_cache = load_model_and_cache(
        model_path, kv_reserve_mb=args.kv_reserve_32k, local_files_only=not args.allow_download
    )
    kv = None
    try:
        input_ids = build_niah_prompt(tok, args.ctx_32k, args.passkey_32k, depth=args.depth_32k).to("cuda:0")
        actual_len = int(input_ids.shape[1])
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        kv = ElasticKVCache.auto_configure(
            model,
            max_seq_len=actual_len + max(96, args.timed_tokens + 32),
            kv_quant="int4",
            kv_group_size=args.kv_group_size,
            fused_decode=True,
            headroom_mb=220.0,
        )
        init_res = kv.resident_layers
        init_moe = moe_cache.num_vram_slots
        print(f"[32K Init] ctx={actual_len} | resident={init_res}/{kv.num_layers} | moe_slots={init_moe}", flush=True)

        runs: List[Dict[str, Any]] = []
        with torch.no_grad():
            t0 = time.perf_counter()
            out = prefill_chunked(model, input_ids, kv, chunk_size=args.chunk_32k)
            torch.cuda.synchronize()
            ttft = time.perf_counter() - t0
            first_logits = out.logits[0, -1, :].detach().clone()
            del out
            pre_mem = cuda_mem_snapshot()
            print(
                f"[32K Post-Prefill] TTFT={ttft:.1f}s | alloc={pre_mem['alloc_mb']:.1f} MiB | "
                f"res={pre_mem['reserved_mb']:.1f} MiB | retries={pre_mem['num_alloc_retries']}",
                flush=True,
            )

            # M1: INT4 dense baseline (auto_configure residency, before promote/rebalance)
            m1_res = bench_decode(
                model,
                kv,
                moe_cache,
                first_logits,
                tok,
                args.passkey_32k,
                timed_steps=args.timed_tokens,
                ignore_eos_timing=True,
            )
            print(
                f"[M1 INT4 Dense]     res={m1_res['resident_layers']}/{kv.num_layers} | "
                f"decode={m1_res['decode_tok_s']:.2f} tok/s ({m1_res['decode_ms_per_tok']:.1f} ms/tok) | "
                f"kv_h2d={m1_res['kv_h2d_mib_per_tok']:.1f} MiB/tok | T1={m1_res['moe_t1_hit_pct']:.1f}% | "
                f"got={m1_res['answer']!r} -> {'PASS' if m1_res['niah_pass'] else 'FAIL'}",
                flush=True,
            )
            runs.append({"label": "m1-int4-dense", **m1_res})

            # M2-A: Promote-only using reclaimed prefill scratch/defrag
            drop_to_len(kv, actual_len)
            gc.collect()
            torch.cuda.empty_cache()
            tp0 = time.perf_counter()
            promoted_a = kv.promote_resident_layers(headroom_mb=150.0, model=model, moe_cache=moe_cache)
            promote_ms = (time.perf_counter() - tp0) * 1000.0
            m2a_res = bench_decode(
                model,
                kv,
                moe_cache,
                first_logits,
                tok,
                args.passkey_32k,
                timed_steps=args.timed_tokens,
                ignore_eos_timing=True,
            )
            print(
                f"[M2-A Promote-Only] promoted=+{promoted_a} -> res={m2a_res['resident_layers']}/{kv.num_layers} "
                f"({promote_ms:.0f} ms) | decode={m2a_res['decode_tok_s']:.2f} tok/s ({m2a_res['decode_ms_per_tok']:.1f} ms/tok) | "
                f"kv_h2d={m2a_res['kv_h2d_mib_per_tok']:.1f} MiB/tok | T1={m2a_res['moe_t1_hit_pct']:.1f}% | "
                f"got={m2a_res['answer']!r} -> {'PASS' if m2a_res['niah_pass'] else 'FAIL'}",
                flush=True,
            )
            runs.append({"label": "m2a-promote-only", "promoted": promoted_a, "promote_ms": round(promote_ms, 1), **m2a_res})

            # M2-B: Dynamic MoE <-> KV rebalance
            drop_to_len(kv, actual_len)
            reb = rebalance_moe_kv(
                moe_cache,
                kv,
                model=model,
                min_moe_slots=args.min_moe_slots,
                headroom_mb=150.0,
                preserve_hot_experts=True,
            )
            m2b_res = bench_decode(
                model,
                kv,
                moe_cache,
                first_logits,
                tok,
                args.passkey_32k,
                timed_steps=args.timed_tokens,
                ignore_eos_timing=True,
            )
            print(
                f"[M2-B Rebalance]    res={reb['before_resident']}->{reb['after_resident']}/{kv.num_layers} | "
                f"moe={reb['before_moe_slots']}->{reb['after_moe_slots']} ({reb['elapsed_ms']:.0f} ms) | "
                f"decode={m2b_res['decode_tok_s']:.2f} tok/s ({m2b_res['decode_ms_per_tok']:.1f} ms/tok) | "
                f"kv_h2d={m2b_res['kv_h2d_mib_per_tok']:.1f} MiB/tok | gap={m2b_res['gap_mb']:.1f} MiB | "
                f"got={m2b_res['answer']!r} -> {'PASS' if m2b_res['niah_pass'] else 'FAIL'}",
                flush=True,
            )
            runs.append({"label": "m2b-rebalance-dense", "rebalance": reb, **m2b_res})

            # M3: Build GPU-side INT8 page min/max index once and sweep top_k_pages
            drop_to_len(kv, actual_len)
            free_before, _ = torch.cuda.mem_get_info()
            tb0 = time.perf_counter()
            built = kv.enable_sparse_decode(
                page_size=args.page_size,
                top_k_pages=args.top_k_32k[0],
                sink_pages=args.sink_pages,
                recent_pages=args.recent_pages,
                min_seq_len=args.min_sparse_seq_len,
                offload_fetch=True,
            )
            torch.cuda.synchronize()
            idx_build_ms = (time.perf_counter() - tb0) * 1000.0
            free_after, _ = torch.cuda.mem_get_info()
            idx_delta_mb = (free_before - free_after) / 1048576.0
            print(
                f"[M3 Page Index]     built={built} layers in {idx_build_ms:.1f} ms | "
                f"delta_vram={idx_delta_mb:.1f} MiB | free={free_after / 1048576.0:.1f} MiB",
                flush=True,
            )

            for top_k in args.top_k_32k:
                drop_to_len(kv, actual_len)
                kv.sparse_top_k_pages = top_k
                sp_res = bench_decode(
                    model,
                    kv,
                    moe_cache,
                    first_logits,
                    tok,
                    args.passkey_32k,
                    timed_steps=args.timed_tokens,
                    ignore_eos_timing=True,
                )
                pct = min(100.0, 100.0 * (top_k * args.page_size) / actual_len)
                print(
                    f"[M3 Sparse K={top_k:3d}]   ({pct:4.1f}%) | "
                    f"decode={sp_res['decode_tok_s']:.2f} tok/s ({sp_res['decode_ms_per_tok']:.1f} ms/tok) | "
                    f"sp_calls={sp_res['sparse_decode_calls']} | T1={sp_res['moe_t1_hit_pct']:.1f}% | "
                    f"kv_h2d={sp_res['kv_h2d_mib_per_tok']:.1f} MiB/tok | "
                    f"got={sp_res['answer']!r} -> {'PASS' if sp_res['niah_pass'] else 'FAIL'}",
                    flush=True,
                )
                runs.append({
                    "label": f"m3-resident-sparse-k{top_k}",
                    "top_k_pages": top_k,
                    "scan_pct": round(pct, 1),
                    **sp_res,
                })

        return {
            "ctx_len": actual_len,
            "ttft_s": round(ttft, 1),
            "init_resident_layers": init_res,
            "init_moe_slots": init_moe,
            "prefill_mem": pre_mem,
            "index_build_ms": round(idx_build_ms, 1),
            "index_delta_vram_mb": round(idx_delta_mb, 1),
            "runs": runs,
        }
    finally:
        if kv is not None:
            kv.close()
        release_model(model, moe_cache)


def run_suite_32k_offload(args: argparse.Namespace, model_path: str, tok: Any) -> Dict[str, Any]:
    print("\n=== Suite: 32k-offload (Zero MoE Borrow: Dense Offload vs M3 Sparse Page Fetch) ===", flush=True)
    model, moe_cache = load_model_and_cache(
        model_path, kv_reserve_mb=args.kv_reserve_32k, local_files_only=not args.allow_download
    )
    kv = None
    try:
        input_ids = build_niah_prompt(
            tok, args.ctx_32k, args.passkey_offload, depth=args.depth_offload
        ).to("cuda:0")
        actual_len = int(input_ids.shape[1])
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        kv = ElasticKVCache.auto_configure(
            model,
            max_seq_len=actual_len + max(96, args.timed_tokens + 32),
            kv_quant="int4",
            kv_group_size=args.kv_group_size,
            fused_decode=True,
            headroom_mb=220.0,
        )
        runs: List[Dict[str, Any]] = []
        with torch.no_grad():
            t0 = time.perf_counter()
            out = prefill_chunked(model, input_ids, kv, chunk_size=args.chunk_32k)
            torch.cuda.synchronize()
            ttft = time.perf_counter() - t0
            first_logits = out.logits[0, -1, :].detach().clone()
            del out
            pre_mem = cuda_mem_snapshot()
            promoted = kv.promote_resident_layers(headroom_mb=240.0, model=model, moe_cache=moe_cache)
            print(
                f"[32K Offload Init] ctx={actual_len} TTFT={ttft:.1f}s | "
                f"res={kv.resident_layers}/{kv.num_layers} (+{promoted}) | moe_slots={moe_cache.num_vram_slots}",
                flush=True,
            )

            dn_res = bench_decode(
                model,
                kv,
                moe_cache,
                first_logits,
                tok,
                args.passkey_offload,
                timed_steps=args.timed_tokens,
                ignore_eos_timing=True,
            )
            print(
                f"[Offload Dense]       decode={dn_res['decode_tok_s']:.2f} tok/s ({dn_res['decode_ms_per_tok']:.1f} ms/tok) | "
                f"kv_h2d={dn_res['kv_h2d_mib_per_tok']:.1f} MiB/tok | "
                f"got={dn_res['answer']!r} -> {'PASS' if dn_res['niah_pass'] else 'FAIL'}",
                flush=True,
            )
            runs.append({"label": "m2a-dense-offload", **dn_res})

            drop_to_len(kv, actual_len)
            tb0 = time.perf_counter()
            kv.enable_sparse_decode(
                page_size=args.page_size,
                top_k_pages=args.top_k_offload[0],
                sink_pages=args.sink_pages,
                recent_pages=args.recent_pages,
                min_seq_len=args.min_sparse_seq_len,
                offload_fetch=True,
            )
            torch.cuda.synchronize()
            idx_build_ms = (time.perf_counter() - tb0) * 1000.0
            raw_slots_freed = kv._raw_slots == [None, None]
            print(f"[Offload Index Built] {idx_build_ms:.1f} ms | raw_slots_freed={raw_slots_freed}", flush=True)

            for top_k in args.top_k_offload:
                drop_to_len(kv, actual_len)
                kv.sparse_top_k_pages = top_k
                sp_res = bench_decode(
                    model,
                    kv,
                    moe_cache,
                    first_logits,
                    tok,
                    args.passkey_offload,
                    timed_steps=args.timed_tokens,
                    ignore_eos_timing=True,
                )
                pct = min(100.0, 100.0 * (top_k * args.page_size) / actual_len)
                print(
                    f"[Offload Sparse K={top_k:3d}] decode={sp_res['decode_tok_s']:.2f} tok/s "
                    f"({sp_res['decode_ms_per_tok']:.1f} ms/tok) | kv_h2d={sp_res['kv_h2d_mib_per_tok']:.1f} MiB/tok "
                    f"(off_fetches={sp_res['sparse_offload_fetches']}) | "
                    f"got={sp_res['answer']!r} -> {'PASS' if sp_res['niah_pass'] else 'FAIL'}",
                    flush=True,
                )
                runs.append({
                    "label": f"m3-offload-sparse-k{top_k}",
                    "top_k_pages": top_k,
                    "scan_pct": round(pct, 1),
                    **sp_res,
                })

        return {
            "ctx_len": actual_len,
            "ttft_s": round(ttft, 1),
            "prefill_mem": pre_mem,
            "index_build_ms": round(idx_build_ms, 1),
            "raw_slots_freed": raw_slots_freed,
            "runs": runs,
        }
    finally:
        if kv is not None:
            kv.close()
        release_model(model, moe_cache)


def run_suite_64k_hybrid(args: argparse.Namespace, model_path: str, tok: Any) -> Dict[str, Any]:
    print("\n=== Suite: 64k-hybrid (YaRN 2x Hybrid Sparse vs Same-Residency Dense on 6 GiB) ===", flush=True)
    if "expandable_segments" not in (os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or ""):
        print(
            "[WARN] PYTORCH_CUDA_ALLOC_CONF does not contain expandable_segments; "
            "64K prefill may see allocator retries or OOM on 6 GiB GPUs.",
            flush=True,
        )

    model, moe_cache = load_model_and_cache(
        model_path, kv_reserve_mb=args.kv_reserve_64k, local_files_only=not args.allow_download
    )
    kv = None
    try:
        yarn_info: Optional[Dict[str, Any]] = None
        if args.yarn_factor > 1.0:
            yarn_info = apply_yarn_rope_scaling(
                model, factor=args.yarn_factor, orig_max_pos=args.orig_max_pos
            )
            tok.model_max_length = int(round(args.orig_max_pos * args.yarn_factor))

        input_ids = build_niah_prompt(tok, args.ctx_64k, args.passkey_64k, depth=args.depth_64k).to("cuda:0")
        actual_len = int(input_ids.shape[1])
        headroom_toks = max(96, args.timed_tokens + 32)
        max_pos = int(getattr(model.config, "max_position_embeddings", args.orig_max_pos))
        if actual_len + headroom_toks > max_pos:
            raise RuntimeError(
                f"Prompt length + headroom ({actual_len + headroom_toks}) exceeds max_position_embeddings ({max_pos})."
            )

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        kv = ElasticKVCache.auto_configure(
            model,
            max_seq_len=actual_len + headroom_toks,
            kv_quant="int4",
            kv_group_size=args.kv_group_size,
            fused_decode=True,
            headroom_mb=240.0,
        )
        print(
            f"[64K Init] ctx={actual_len} | init_res={kv.resident_layers}/{kv.num_layers} | "
            f"moe_slots={moe_cache.num_vram_slots}",
            flush=True,
        )

        runs: List[Dict[str, Any]] = []
        with torch.no_grad():
            t0 = time.perf_counter()
            out = prefill_chunked(model, input_ids, kv, chunk_size=args.chunk_64k)
            torch.cuda.synchronize()
            ttft = time.perf_counter() - t0
            first_logits = out.logits[0, -1, :].detach().clone()
            del out
            pre_mem = cuda_mem_snapshot()
            print(
                f"[64K Prefill] ctx={actual_len} TTFT={ttft:.1f}s | retries={pre_mem['num_alloc_retries']}",
                flush=True,
            )

            # Build sparse page index FIRST (frees _raw_slots), then rebalance MoE <-> KV.
            tb0 = time.perf_counter()
            kv.enable_sparse_decode(
                page_size=args.page_size,
                top_k_pages=args.top_k_64k[0],
                sink_pages=args.sink_pages,
                recent_pages=args.recent_pages,
                min_seq_len=args.min_sparse_seq_len,
                offload_fetch=True,
            )
            torch.cuda.synchronize()
            idx_build_ms = (time.perf_counter() - tb0) * 1000.0
            raw_slots_freed = kv._raw_slots == [None, None]
            print(f"[64K Index Built] {idx_build_ms:.1f} ms | raw_slots_freed={raw_slots_freed}", flush=True)

            reb = rebalance_moe_kv(
                moe_cache,
                kv,
                model=model,
                min_moe_slots=args.min_moe_slots,
                headroom_mb=240.0,
                preserve_hot_experts=True,
            )
            print(
                f"[64K Rebalance] res={reb['before_resident']}->{reb['after_resident']}/{kv.num_layers} | "
                f"moe_slots={reb['before_moe_slots']}->{reb['after_moe_slots']} ({reb['elapsed_ms']:.0f} ms)",
                flush=True,
            )

            # Run hybrid sparse configs first (no _raw_slots overhead).
            for top_k in args.top_k_64k:
                drop_to_len(kv, actual_len)
                kv.sparse_top_k_pages = top_k
                sp_res = bench_decode(
                    model,
                    kv,
                    moe_cache,
                    first_logits,
                    tok,
                    args.passkey_64k,
                    timed_steps=args.timed_tokens,
                    ignore_eos_timing=True,
                )
                pct = min(100.0, 100.0 * (top_k * args.page_size) / actual_len)
                print(
                    f"[64K Hybrid Sparse K={top_k:3d} ({pct:4.1f}%)] decode={sp_res['decode_tok_s']:.2f} tok/s "
                    f"({sp_res['decode_ms_per_tok']:.1f} ms/tok) | kv_h2d={sp_res['kv_h2d_mib_per_tok']:.1f} MiB/tok "
                    f"(off_fetches={sp_res['sparse_offload_fetches']}) | T1={sp_res['moe_t1_hit_pct']:.1f}% | "
                    f"alloc={sp_res['alloc_mb']:.1f} MiB res={sp_res['reserved_mb']:.1f} MiB | "
                    f"nat_toks={sp_res['natural_tokens']} got={sp_res['answer']!r} -> "
                    f"{'PASS' if sp_res['niah_pass'] else 'FAIL'}",
                    flush=True,
                )
                runs.append({
                    "label": f"m3-64k-hybrid-sparse-k{top_k}",
                    "top_k_pages": top_k,
                    "scan_pct": round(pct, 1),
                    **sp_res,
                })

            # Free the page index before running 64K dense on the exact same residency split.
            drop_to_len(kv, actual_len)
            kv.disable_sparse_decode(free_index=True)
            gc.collect()
            torch.cuda.empty_cache()

            dn_res = bench_decode(
                model,
                kv,
                moe_cache,
                first_logits,
                tok,
                args.passkey_64k,
                timed_steps=args.timed_tokens,
                ignore_eos_timing=True,
            )
            print(
                f"[64K Dense Baseline  (100%)] decode={dn_res['decode_tok_s']:.2f} tok/s "
                f"({dn_res['decode_ms_per_tok']:.1f} ms/tok) | kv_h2d={dn_res['kv_h2d_mib_per_tok']:.1f} MiB/tok | "
                f"T1={dn_res['moe_t1_hit_pct']:.1f}% | alloc={dn_res['alloc_mb']:.1f} MiB "
                f"res={dn_res['reserved_mb']:.1f} MiB | nat_toks={dn_res['natural_tokens']} "
                f"got={dn_res['answer']!r} -> {'PASS' if dn_res['niah_pass'] else 'FAIL'}",
                flush=True,
            )
            runs.append({"label": "64k-dense-baseline", "scan_pct": 100.0, **dn_res})

        return {
            "ctx_len": actual_len,
            "ttft_s": round(ttft, 1),
            "yarn": yarn_info,
            "prefill_mem": pre_mem,
            "index_build_ms": round(idx_build_ms, 1),
            "raw_slots_freed": raw_slots_freed,
            "rebalance": reb,
            "runs": runs,
        }
    finally:
        if kv is not None:
            kv.close()
        release_model(model, moe_cache)


def print_summary_table(results: Dict[str, Any]) -> None:
    print("\n=== v0.9.3 Long-Context Summary ===", flush=True)
    header = f"{'Suite':<14} {'Run':<26} {'Res':>6} {'MoE':>5} {'H2D/tok':>10} {'tok/s':>7} {'ms/tok':>7} {'NIAH':>5}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for suite_name, payload in results.items():
        for r in payload.get("runs", []):
            res_str = f"{r['resident_layers']}/{r['num_layers']}"
            niah = "PASS" if r["niah_pass"] else "FAIL"
            print(
                f"{suite_name:<14} {r['label']:<26} {res_str:>6} {r['moe_slots']:>5} "
                f"{r['kv_h2d_mib_per_tok']:>7.1f} MB {r['decode_tok_s']:>7.2f} "
                f"{r['decode_ms_per_tok']:>7.1f} {niah:>5}",
                flush=True,
            )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reproducible elastic-pin v0.9.3 long-context benchmark (M1 INT4, M2 rebalance, M3 Quest sparse)."
    )
    p.add_argument("--model-path", type=str, default=None, help="Local model directory or HF repo ID.")
    p.add_argument("--allow-download", action="store_true", help="Allow HF Hub download if local snapshot is missing.")
    p.add_argument(
        "--suites",
        type=str,
        default=DEFAULT_SUITES,
        help=f"Comma-separated suites from {list(VALID_SUITES)} or 'all' (default: {DEFAULT_SUITES}).",
    )
    p.add_argument("--output-json", type=str, default=None, help="Optional path to save full JSON results.")

    p.add_argument("--ctx-32k", type=int, default=32000)
    p.add_argument("--ctx-64k", type=int, default=64000)
    p.add_argument("--depth-32k", type=float, default=0.40)
    p.add_argument("--depth-offload", type=float, default=0.45)
    p.add_argument("--depth-64k", type=float, default=0.50)
    p.add_argument("--passkey-32k", type=str, default="618394")
    p.add_argument("--passkey-offload", type=str, default="749205")
    p.add_argument("--passkey-64k", type=str, default="835192")

    p.add_argument("--kv-group-size", type=int, default=64, choices=(32, 64))
    p.add_argument("--page-size", type=int, default=32)
    p.add_argument("--sink-pages", type=int, default=4)
    p.add_argument("--recent-pages", type=int, default=16)
    p.add_argument("--min-sparse-seq-len", type=int, default=2048)
    p.add_argument("--top-k-32k", type=str, default="64,128,256")
    p.add_argument("--top-k-offload", type=str, default="64,128")
    p.add_argument("--top-k-64k", type=str, default="64,128,256")

    p.add_argument("--chunk-32k", type=int, default=512)
    p.add_argument("--chunk-64k", type=int, default=256)
    p.add_argument("--kv-reserve-32k", type=float, default=720.0)
    p.add_argument("--kv-reserve-64k", type=float, default=1280.0)
    p.add_argument("--min-moe-slots", type=int, default=256)
    p.add_argument("--timed-tokens", type=int, default=20)

    p.add_argument("--yarn-factor", type=float, default=2.0, help="YaRN factor for 64k-hybrid (<=1.0 disables YaRN).")
    p.add_argument("--orig-max-pos", type=int, default=32768)
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    suites = parse_suites(args.suites)
    args.top_k_32k = parse_int_list(args.top_k_32k)
    args.top_k_offload = parse_int_list(args.top_k_offload)
    args.top_k_64k = parse_int_list(args.top_k_64k)

    model_path = resolve_model_path(args.model_path, allow_download=args.allow_download)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=not args.allow_download)

    env = collect_env_info()
    print(f"[Env] {json.dumps(env, ensure_ascii=False)}", flush=True)
    print(f"[Model] {model_path}", flush=True)
    print(f"[Suites] {suites}", flush=True)

    suite_runners = {
        "32k-int8": run_suite_32k_int8,
        "32k-m1-m2-m3": run_suite_32k_m1_m2_m3,
        "32k-offload": run_suite_32k_offload,
        "64k-hybrid": run_suite_64k_hybrid,
    }
    results: Dict[str, Any] = {}
    for name in suites:
        results[name] = suite_runners[name](args, model_path, tok)

    print_summary_table(results)

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "env": env,
            "model_path": model_path,
            "args": {k: v for k, v in vars(args).items()},
            "suites": results,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
