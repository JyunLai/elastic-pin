import argparse
import sys

from ._native import detect_hardware
from .engine import ElasticModelEngine


def main_info():
    parser = argparse.ArgumentParser(description="Inspect GPU & host hardware detected by libelasticpin")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    args = parser.parse_args()

    hw = detect_hardware(args.device)
    print("=================================================================")
    print("  libelasticpin Hardware & Compatibility Report")
    print("=================================================================")
    print(f"  GPU Device      : [{hw.device_id}] {hw.gpu_name} (SM {hw.compute_major}.{hw.compute_minor})")
    print(f"  VRAM            : {hw.vram_free_mb:.0f} MiB free / {hw.vram_total_mb:.0f} MiB total")
    print(f"  Copy Engines    : {hw.async_engine_count} ({'Full-Duplex DMA' if hw.async_engine_count >= 2 else 'Single Engine'})")
    print(f"  RO Pin Support  : {'YES (Zero-CoW)' if hw.host_register_readonly_supported else 'NO (Auto MAP_PRIVATE Fallback)'}")
    print(f"  Recommended Type: {'bfloat16' if hw.supports_bf16 else 'float16'}")
    print(f"  Host RAM / Swap : {hw.host_ram_avail_mb:.0f} / {hw.host_ram_total_mb:.0f} MiB RAM | {hw.host_swap_total_mb:.0f} MiB Swap")
    print(f"  CPU Threads     : {hw.cpu_threads}")
    print("=================================================================")


def main_run():
    parser = argparse.ArgumentParser(
        description="Run any HuggingFace LLM exceeding VRAM using libelasticpin double-buffered streaming"
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct",
                        help="HuggingFace model repo ID (e.g. Qwen/Qwen2.5-3B-Instruct or Qwen/Qwen2.5-7B-Instruct)")
    parser.add_argument("--prompt", type=str,
                        default="Explain in 3 concise bullet points why PCIe pinned memory speeds up GPU LLM offloading.",
                        help="User prompt")
    parser.add_argument("--max-tokens", type=int, default=64, help="Max new tokens to generate")
    parser.add_argument("--backend", choices=["elastic_pin", "pageable"], default="elastic_pin",
                        help="Offloading backend")
    parser.add_argument("--policy", choices=["lru", "mru", "cyclic_min", "lfu_decay"], default="cyclic_min",
                        help="Slab eviction policy under host RAM pressure")
    parser.add_argument("--resident-layers", type=str, default="auto",
                        help="Number of layers kept in VRAM ('auto' or integer, e.g. 0 for full streaming)")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    engine = ElasticModelEngine(
        model_id=args.model,
        device_id=args.device,
        dtype=args.dtype,
        backend=args.backend,
        resident_layers=args.resident_layers,
        eviction_policy=args.policy,
    )
    try:
        res = engine.generate(args.prompt, max_new_tokens=args.max_tokens)
        print("\n--- Model Output ---")
        print(res["response"])
        print("--------------------")
        print(
            f"[Metrics] backend={args.backend} | prompt={res['prompt_tokens']} tok | "
            f"generated={res['generated_tokens']} tok | time={res['elapsed_sec']:.2f} s | "
            f"speed={res['tokens_per_sec']:.2f} tok/s | peak_VRAM={res['peak_vram_mb']:.0f} MiB"
        )
        if "pool_delta" in res:
            d = res["pool_delta"]
            print(
                f"[libelasticpin] cache_hits={d['cache_hits']} | demand_pins={d['demand_pins']} | "
                f"bg_prepins={d['bg_prepins']} (swap={d['bg_swap_prepins']}, fadv={d['bg_fadvise_slabs']}) | bg_reclaims={d['bg_reclaims']} | "
                f"dma_leases={d['dma_leases']} | pinned_now={d['pinned_mb']:.0f} MiB"
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main_run()
