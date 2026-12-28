#!/usr/bin/env python3
"""SDXL 1.0 FP16 (1024x1024) offload benchmark for libelasticpin v0.7.0."""

import argparse
import csv
import gc
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionXLPipeline
from PIL import Image

import elastic_pin
from elastic_pin.engine import _malloc_trim, get_host_ram_telemetry

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_PROMPT = (
    "A cinematic wide shot of a futuristic high-speed train gliding across a misty mountain bridge "
    "at golden hour, ultra detailed, crisp architectural lines, 8k photography"
)

CSV_FIELDS = [
    "mode",
    "resident_cfg",
    "num_blocks",
    "resident_blocks",
    "offloaded_blocks",
    "max_block_mb",
    "arena_gib",
    "setup_sec",
    "step0_sec",
    "steady_s_per_it",
    "denoise_total_sec",
    "end_to_end_sec",
    "peak_vram_denoise_mb",
    "peak_vram_total_mb",
    "trace_hit_rate_pct",
    "steady_pool_hit_rate_pct",
    "pool_cache_hits",
    "pool_demand_pins",
    "pool_reclaims",
    "pinned_mb",
    "host_rss_mb",
    "mem_avail_mb",
    "img_mean",
    "img_std",
    "img_mae_vs_ref",
]


def _enable_vae_mem_opts(pipe) -> None:
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    elif hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    elif hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()


def _compute_mae(img_path: Path, ref_path: Path) -> float:
    if not ref_path.exists() or img_path.resolve() == ref_path.resolve():
        return 0.0
    a = np.asarray(Image.open(img_path), dtype=np.float32)
    b = np.asarray(Image.open(ref_path), dtype=np.float32)
    return float(np.mean(np.abs(a - b)))


def run_bench(args: argparse.Namespace) -> dict:
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gpu_name = torch.cuda.get_device_name(device)
    disable_cudnn_unet = bool(args.no_cudnn or ("GTX 16" in gpu_name))
    if disable_cudnn_unet:
        print(
            f"[info] {gpu_name}: cuDNN disabled during FP16 UNet only (re-enabled for FP32 VAE decode)",
            flush=True,
        )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    t_e2e_start = time.perf_counter()
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True,
    )
    pipe.set_progress_bar_config(disable=True)

    # Identical CPU noise generator across all backends
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    handle = None
    setup_sec = 0.0
    denoise_stats = {}
    step_marks = {}
    peak_denoise_holder = [0.0]
    pool_step0 = {}
    t_denoise_start = 0.0

    def _on_step_end(_pipe, step_idx, _timestep, callback_kwargs):
        if step_idx == 0 or (step_idx + 1) % 4 == 0 or step_idx == args.steps - 1:
            torch.cuda.synchronize(device)
            now = time.perf_counter()
            step_marks[step_idx] = now
            dt = now - t_denoise_start
            print(f"    step {step_idx + 1:2d}/{args.steps} | elapsed={dt:5.1f}s", flush=True)

        if step_idx == 0:
            # Reset peak VRAM after step 0 so steady-state denoise VRAM excludes text encoders
            torch.cuda.reset_peak_memory_stats(device)
            if handle is not None:
                st0 = handle.pool_stats()
                if st0 is not None:
                    pool_step0["hits"] = st0.cache_hits
                    pool_step0["dpins"] = st0.demand_pins
        elif step_idx == args.steps - 1:
            peak_denoise_holder[0] = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

        return callback_kwargs

    if args.mode == "diffusers_seq":
        t_setup = time.perf_counter()
        pipe.enable_sequential_cpu_offload(gpu_id=0)
        _enable_vae_mem_opts(pipe)
        setup_sec = time.perf_counter() - t_setup

        torch.cuda.reset_peak_memory_stats(device)
        t_denoise_start = time.perf_counter()
        orig_decode = pipe.vae.decode

        def _cudnn_decode(*d_args, **d_kwargs):
            prev = torch.backends.cudnn.enabled
            torch.backends.cudnn.enabled = True
            try:
                return orig_decode(*d_args, **d_kwargs)
            finally:
                torch.backends.cudnn.enabled = prev

        pipe.vae.decode = _cudnn_decode
        prev_cudnn = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = not disable_cudnn_unet
        try:
            with torch.inference_mode():
                image = pipe(
                    prompt=args.prompt,
                    height=args.height,
                    width=args.width,
                    num_inference_steps=args.steps,
                    guidance_scale=7.5,
                    generator=gen,
                    callback_on_step_end=_on_step_end,
                ).images[0]
        finally:
            torch.backends.cudnn.enabled = prev_cudnn
            pipe.vae.decode = orig_decode
        torch.cuda.synchronize(device)
        peak_denoise_mb = peak_denoise_holder[0] or (
            torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        )
        peak_total_mb = max(
            peak_denoise_mb,
            torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
        )
        ram_now = get_host_ram_telemetry()
    else:
        # 1. Encode prompts on GPU, then move text encoders back to CPU
        pipe.text_encoder.to(device)
        pipe.text_encoder_2.to(device)
        with torch.inference_mode():
            (
                prompt_embeds,
                neg_prompt_embeds,
                pooled_prompt_embeds,
                neg_pooled_prompt_embeds,
            ) = pipe.encode_prompt(
                prompt=args.prompt,
                device=device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True,
            )
        pipe.text_encoder.to("cpu")
        pipe.text_encoder_2.to("cpu")
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

        # 2. Attach generic elastic_pin.offload() to SDXL UNet (2.57B params)
        res_cfg = "auto" if args.resident_blocks == "auto" else int(args.resident_blocks)
        handle = elastic_pin.offload(
            pipe.unet,
            device=device,
            dtype="fp16",
            min_block_mb=args.min_block_mb,
            max_block_mb=args.max_block_mb,
            resident_blocks=res_cfg,
            vram_headroom_mb=args.vram_headroom_mb,
            backend=args.mode,
            eviction_policy="cyclic_min",
            verbose=True,
        )
        setup_sec = handle.setup_seconds

        # 3. Denoise latents using trace-driven double-buffered UNet streaming
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t_denoise_start = time.perf_counter()
        prev_cudnn = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = not disable_cudnn_unet
        try:
            with torch.inference_mode():
                latents = pipe(
                    prompt_embeds=prompt_embeds,
                    negative_prompt_embeds=neg_prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    negative_pooled_prompt_embeds=neg_pooled_prompt_embeds,
                    height=args.height,
                    width=args.width,
                    num_inference_steps=args.steps,
                    guidance_scale=7.5,
                    generator=gen,
                    output_type="latent",
                    callback_on_step_end=_on_step_end,
                ).images
        finally:
            torch.backends.cudnn.enabled = prev_cudnn
        torch.cuda.synchronize(device)
        peak_denoise_mb = peak_denoise_holder[0] or (
            torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        )
        denoise_stats = handle.stats()
        ram_now = denoise_stats["host_ram"]

        # 4. Release BOTH offload pool AND resident UNet blocks before FP32 VAE decode
        handle.close()
        handle = None
        pipe.unet = None
        if hasattr(pipe, "components") and isinstance(pipe.components, dict):
            pipe.components["unet"] = None
        gc.collect()
        _malloc_trim()
        torch.cuda.empty_cache()

        pipe.vae.to(device=device, dtype=torch.float32)
        _enable_vae_mem_opts(pipe)
        with torch.inference_mode():
            img_t = pipe.vae.decode(
                latents.to(dtype=torch.float32) / pipe.vae.config.scaling_factor,
                return_dict=False,
            )[0]
            image = pipe.image_processor.postprocess(img_t, output_type="pil")[0]
        torch.cuda.synchronize(device)
        peak_total_mb = max(
            peak_denoise_mb,
            torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
        )

    e2e_sec = time.perf_counter() - t_e2e_start
    t_step0_end = step_marks.get(0, t_denoise_start)
    t_last_end = step_marks.get(args.steps - 1, time.perf_counter())
    step0_sec = max(0.0, t_step0_end - t_denoise_start)
    denoise_total_sec = max(0.0, t_last_end - t_denoise_start)
    steady_s_per_it = (
        max(0.0, t_last_end - t_step0_end) / max(args.steps - 1, 1)
        if args.steps > 1
        else step0_sec
    )

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.mode if args.mode == "diffusers_seq" else f"{args.mode}_{args.resident_blocks}"
    img_path = out_dir / f"sdxl_{tag}.png"
    image.save(img_path)

    arr = np.asarray(image, dtype=np.float32)
    ref_path = out_dir / "sdxl_diffusers_seq.png"
    mae = _compute_mae(img_path, ref_path)

    pool = denoise_stats.get("pool", {})
    total_hits = int(pool.get("cache_hits", 0))
    total_dpins = int(pool.get("demand_pins", 0))
    steady_hits = max(0, total_hits - int(pool_step0.get("hits", 0)))
    steady_dpins = max(0, total_dpins - int(pool_step0.get("dpins", 0)))
    steady_pool_hr = (
        100.0 * steady_hits / max(steady_hits + steady_dpins, 1)
        if (steady_hits + steady_dpins) > 0
        else 0.0
    )

    row = {
        "mode": args.mode,
        "resident_cfg": "-" if args.mode == "diffusers_seq" else str(args.resident_blocks),
        "num_blocks": int(denoise_stats.get("num_total_blocks", 0)),
        "resident_blocks": int(denoise_stats.get("num_resident_blocks", 0)),
        "offloaded_blocks": int(denoise_stats.get("num_offloaded_blocks", 0)),
        "max_block_mb": round(denoise_stats.get("max_block_bytes", 0) / (1024.0 ** 2), 1),
        "arena_gib": round(denoise_stats.get("arena_bytes", 0) / (1024.0 ** 3), 3),
        "setup_sec": round(setup_sec, 2),
        "step0_sec": round(step0_sec, 3),
        "steady_s_per_it": round(steady_s_per_it, 3),
        "denoise_total_sec": round(denoise_total_sec, 2),
        "end_to_end_sec": round(e2e_sec, 2),
        "peak_vram_denoise_mb": round(peak_denoise_mb, 1),
        "peak_vram_total_mb": round(peak_total_mb, 1),
        "trace_hit_rate_pct": round(float(denoise_stats.get("trace_hit_rate_pct", 0.0)), 2),
        "steady_pool_hit_rate_pct": round(steady_pool_hr, 2),
        "pool_cache_hits": steady_hits,
        "pool_demand_pins": steady_dpins,
        "pool_reclaims": int(pool.get("bg_reclaims", 0)),
        "pinned_mb": round(float(pool.get("pinned_mb", 0.0)), 1),
        "host_rss_mb": round(float(ram_now.get("rss_mb", 0.0)), 1),
        "mem_avail_mb": round(float(ram_now.get("mem_avail_mb", 0.0)), 1),
        "img_mean": round(float(arr.mean()), 2),
        "img_std": round(float(arr.std()), 2),
        "img_mae_vs_ref": round(mae, 3),
    }

    print(
        f"[V0.7 SDXL] mode={row['mode']:<13} | cfg={row['resident_cfg']:<4} | "
        f"blks={row['resident_blocks']}R+{row['offloaded_blocks']}S | "
        f"steady={row['steady_s_per_it']:.2f} s/it (step0={row['step0_sec']:.2f}s, denoise={row['denoise_total_sec']:.1f}s) | "
        f"VRAM_denoise={row['peak_vram_denoise_mb']:.0f} MiB (tot={row['peak_vram_total_mb']:.0f}) | "
        f"trace={row['trace_hit_rate_pct']:.1f}% | pool_steady={row['steady_pool_hit_rate_pct']:.2f}% | "
        f"pinned={row['pinned_mb']:.0f} MiB | RSS={row['host_rss_mb']:.0f} MiB | "
        f"img_mean={row['img_mean']:.1f} std={row['img_std']:.1f} MAE={row['img_mae_vs_ref']:.2f} -> {img_path}"
    )

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        write_header = (not args.append) or (not args.csv.exists())
        with args.csv.open("a" if args.append else "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_header:
                w.writeheader()
            w.writerow(row)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["diffusers_seq", "pageable", "elastic_pin"], required=True)
    ap.add_argument("--resident-blocks", default="auto")
    ap.add_argument("--min-block-mb", type=float, default=4.0)
    ap.add_argument("--max-block-mb", type=float, default=128.0)
    ap.add_argument("--vram-headroom-mb", type=float, default=1800.0)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--no-cudnn", action="store_true")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    run_bench(args)


if __name__ == "__main__":
    main()
