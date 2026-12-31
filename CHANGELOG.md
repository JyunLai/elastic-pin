# Changelog

## v0.9.2

- **INT8 Elastic KV Cache & Native CUDA Fused Flash-Decoding (`include/elastic_pin/kv_kernels.h`, `src/kv_kernels.cu`, `python/elastic_pin/kv_cache.py`):** Added per-head INT8 quantized KV slab storage with a split-K native CUDA Flash-Decoding kernel (`ep_kv_int8_flash_decode_f16`) that reads packed INT8 slabs directly without FP16 unpacking during decode, plus `ElasticKVCache.auto_configure()` (accounting for prefill `_active_kv` VRAM headroom) and `prefill_chunked()`. Fixed odd-layer double-buffer slot wrap-around aliasing during H2D prefetch.
- **Native CUDA NF4 Decode Kernels (`include/elastic_pin/nf4_kernels.h`, `src/nf4_kernels.cu`, `python/elastic_pin/quant4.py`, `CMakeLists.txt`):** Added compiled `libelasticpin_kernels.so` with native CUDA single-token NF4 GEMV, fused `gate+up+SiLU`, and host-indexed routed MoE SwiGLU kernels.
- **Hardware-Agnostic Auto-Probed Prefill GEMM & Direct `NF4 -> FP32` Dequant (`quant4.py`, `calibrate.py`):**
  - Added empirical startup micro-probing (`probe_gemm_compute_dtype`, 1.25x hysteresis, disk-cached by `(gpu, cc, torch, cuda, driver)`, overridable via `ELASTIC_PIN_GEMM_DTYPE=auto|fp16|fp32`) to detect non-Tensor-Core / cuBLAS FP16 fallback stacks without hardcoding GPU models. Tensor Core GPUs stay zero-overhead FP16; non-Tensor-Core GPUs (e.g. GTX 1660 Ti TU116 on `cu135`: `0.44` FP16 vs `3.01` FP32 TFLOPS) automatically switch to direct `_nf4_dequant_fp32_kernel` (**`235.8 GB/s`**, `1.83x` faster than `FP16 + .float()`) + FP32 GEMM with automatic OOM fallback to FP16.
  - Integrated GEMM dtype probing and self-healing legacy profile upgrades into `calibrate.py`.
- **MoE Batched-Miss Scratch Slot Protection (`python/elastic_pin/moe.py`, `tests/test_moe_scratch_protection.py`):** Fixed a batched prefill scratch-slot aliasing race via in-flight scratch slot tracking and wave pipelining, and added `kv_reserve_mb` budgeting to `load_elastic_moe()`.
- **Benchmarks (`Qwen/Qwen1.5-MoE-A2.7B-Chat` 14.3B NF4 + `quant_non_experts="shared_attn"` + INT8 Fused KV on GTX 1660 Ti 6 GiB VRAM / 16 GiB Host RAM, `701` T1 slots, NIAH Passkey Recall — `results/v092_long_context_moe_summary.json`):**
  - **4K (`3,929` tok, `chunk=1024`, auto `res=24/24`):** TTFT `44.5s ->` **`10.7s` (`367.1 tok/s`, `4.16x`)**, decode **`23.57 tok/s`**, peak **`5,472.7 MiB`**, NIAH **`PASS`** (`739418`).
  - **16K (`15,746` tok, `chunk=1024`, auto `res=3/24`):** TTFT `184.7s ->` **`60.3s` (`261.1 tok/s`, `3.06x`)**, decode **`6.97 tok/s`**, peak **`5,531.8 MiB`**, NIAH **`PASS`** (`941627`).
  - **32K (`30,761` tok, `chunk=512`, auto `res=0/24`):** TTFT `404.1s ->` **`180.3s` (`170.6 tok/s`, `2.24x`)**, decode **`3.56 tok/s`**, peak **`5,543.1 MiB`**, NIAH **`PASS`** (`618394`).
  - **4K Chunk Ablation (`res=0/24`, `4,096` tok):** `chunk=512` `43.35s -> 13.50s` (`3.21x`), `chunk=1024` `38.72s -> 10.84s` (`3.57x`), `chunk=2048` `36.01s ->` **`9.34s` (`438.6 tok/s`, `3.86x`)**.
  - **Reproducible Suite & Visualization:** Added `benchmarks/bench_long_context_moe.py`, `scripts/plot_v092_long_context.py`, `results/v092_long_context_moe_bench.csv`, `results/v092_long_context_moe_summary.json`, and `docs/assets/v092_long_context_moe.png`.
- **Tests:** `76/76` Python unit tests (`tests/test_moe_scratch_protection.py`, INT8 KV / fused Flash-Decode, direct `NF4 -> FP32` & GEMM probe, self-healing calibration) + `14/14` C++ core unit tests passing.

## v0.9.1

- **Generic MoE Loader & 4 KiB Tight Packing (`python/elastic_pin/moe_arch.py`, `python/elastic_pin/moe.py`, `load_elastic_moe`):** Extended Elastic-Pin beyond OLMoE with an architecture-agnostic MoE loader covering **Qwen2-MoE / Qwen1.5-MoE (with Shared Experts), Qwen3-MoE, Mixtral (including legacy `w1/w2/w3` checkpoints), and OLMoE**. Switched default `.epmoe` slab alignment to `4096` bytes (`slab_align_bytes=4096`), packing `Qwen1.5-MoE-A2.7B-Chat` (14.3B) routed experts from `28.6 GB` down to **`6.16 GiB`** (`3,156` pinned slabs, `0` background reclaims, `27.48s` cold pack, **`1.31s` warm reload**).
  - **Shared-Expert × Tier-2 DMA Overlap (`_attach_shared_expert_dma_overlap`, `moe.py`):** Reordered `shared_expert` / `shared_expert_gate` execution after the router gate inside sparse MoE blocks so Tier-2 H2D DMA launches immediately while dense FP16 `shared_expert` (`7.43 ms/tok` standalone across 24 layers, `1,584.0 MiB`) computes concurrently on `compute_stream`, hiding ~67–69% of its latency with bit-exact parity (`0.00000000` max logit diff vs serial).
  - **Adaptive VRAM Headroom (`moe.py`):** Replaced the hardcoded `1150 MiB` VRAM reserve with `min(1150 MiB, max(512 MiB, 10% total))` (`~576 MiB` reserved on GTX 1660 Ti `5,762 MiB`), raising out-of-the-box Tier-1 cache capacity to `307–312` slots without manual tuning.
  - **Zero-Repack AutoAWQ & Coalesced Fused AWQ Kernels (`codecs/awq.py`, `dispatch.py`, `calibrate.py`):** Added zero-repack AWQ MoE streaming and fused 2-kernel Top-K SwiGLU (`awq_moe_fused_swiglu`) with tuned SM 7.5 defaults: **`0.191 ms/layer` (`102.9 GB/s`)** on `Qwen3-30B-A3B` shape (`H=2048, I=768, top_k=8, g128`, **`10.45x`** faster than unfused), and coalesced `awq_gemv` (`2048→4096, g128`) at **`0.054 ms` (`81.1 GB/s`)**.
- **CI Optional-Torch Guard (`python/elastic_pin/__init__.py`, `tests/test_python_api.py`):** Guarded optional `torch` imports so CPU-only CI environments pass cleanly without requiring PyTorch (`3 passed, 1 skipped`).
- **Benchmarks & Determinism (`Qwen/Qwen1.5-MoE-A2.7B-Chat` on GTX 1660 Ti 6 GiB VRAM / 16 GiB Host RAM, Default Auto `312` slots, 48 decode tokens after warmup):**
  - `Serial shared_expert (Overlap OFF, Round 1)` (`T1=30.3%`, `blk_fb=4`): `20.13 tok/s` (`49.68 ms/tok`).
  - **`Shared-Expert × Tier-2 DMA Overlap (ON, Round 1)`** (`T1=31.1%`, `blk_fb=1`): **`22.46 tok/s`** (`44.52 ms/tok`, **`-5.16 ms/tok`**, **`+11.6%`**).
  - `Serial shared_expert (Overlap OFF, Round 2)` (`T1=32.2%`, `blk_fb=0`): `20.49 tok/s` (`48.81 ms/tok`).
  - **`Shared-Expert × Tier-2 DMA Overlap (ON, Round 2)`** (`T1=35.1%`, `blk_fb=0`): **`22.81 tok/s`** (`43.85 ms/tok`, **`-4.96 ms/tok`**, **`+11.3%`**).
  - **Determinism & DMA Sync Race Checks:** Warm Tier-1 repeat (`96/96` hits, `blk_fb=0`) `max_diff = 0.00000000`; pure Tier-2 DMA repeat (`slots=16`, `0/96` T1, `96` T2 DMA, `blk_fb=0`) `max_diff = 0.00000000`; Tier-1 warm vs pure Tier-2 DMA `max_diff = 0.00000000` (`top1_match=True`); Overlap OFF vs ON `max_diff = 0.00000000` (`top1_match=True`).
- **Tests:** Added `tests/test_generic_moe.py` (including `test_qwen2_moe_shared_expert_dma_overlap_parity`); `60/60` Python tests passing (plus CPU-only CI simulation).

## v0.9.0

- **3-Tier MoE Expert Slab Cache (`python/elastic_pin/moe.py`, `MoEExpertSlabCache`, `load_elastic_olmoe`):** Added slab-backed 3-tier MoE expert management combining a contiguous VRAM slot cache with LFU-decay admission (**Tier 1**), non-blocking pinned DRAM H2D DMA via `ElasticPinPool` (**Tier 2**), and asynchronous CPU co-execution fallback (**Tier 3**).
  - **C++ Core Extensions (`include/elastic_pin/`, `src/slab_pool.cpp`, `src/c_api.cpp`):** Added `EvictionPolicy::LFU_DECAY` with periodic counter halving, zero-block `try_copy_to_device_if_pinned` / `try_acquire_host_range_raw` fast paths, and shared read-only host base mapping for zero-copy Tier-3 CPU execution.
  - **Multi-Arch Dispatch & Hardware Cost Calibration (`dispatch.py`, `calibrate.py`):** Added SM 7.5 / SM 8.x / SM 9.x+ architecture profiles and live PCIe H2D / CPU GEMV micro-benchmarking (with disk caching) to solve per-layer makespan co-execution budgets automatically.
  - **Fused Top-K NF4 Triton Kernels with L1 LUT (`quant4.py`):** Implemented 2-kernel fused `nf4_moe_fused_swiglu` (Gate+Up+SiLU → Down+Weighted-Reduce) using 16-entry L1 constant lookup tables and group-level scaling, reaching **`123.8 GB/s`** (`0.216 ms/layer`, `3.45 ms` for 16 layers on GTX 1660 Ti) — up from `68.7 GB/s` with register mux trees — and generalized with slot-indirection + in-place `accum` for Split-Phase 3-tier offloading (overlapping Tier-1 compute with Tier-2 H2D DMA). Also upgraded `_nf4_gemv_kernel` and `_nf4_dequant_kernel` to L1 LUTs and added `wait_tier2_warm()` for deterministic Tier-2 warm-up.
  - **Static KV Cache + CUDA Graph Decode (`cuda_graph.py`, `CUDAGraphDecoder`):** Added a reusable single-token CUDA Graph decoder over HuggingFace `StaticCache` with GPU-side in-place causal mask updates, multi-prompt `reset()` reuse, greedy and temperature/`top_p` sampling, and bit-exact logits parity (`max logit diff = 0.0000`, `64/64` exact tokens vs eager `DynamicCache`).
- **Benchmarks (`allenai/OLMoE-1B-7B-0125-Instruct` on GTX 1660 Ti 6 GiB VRAM, PCIe 12.4 GB/s, 64 decode tokens after 16 warmup):**
  - `FP16 LRU + 3-Tier Fallback` (`291` slots, `4,424 MiB` VRAM): `10.11 tok/s` (`98.9 ms/tok`), `T1=54.0%`, `TTFT=9,520 ms`.
  - `FP16 LFU Dynamic Makespan (Auto)` (`291` slots, `4,424 MiB` VRAM): `13.13 tok/s` (`76.14 ms/tok`), `T1=59.8%`, `T2b=0`, `d_pins=0`.
  - `NF4 1GB 3-Tier (Unfused Warm T2)` (`321` slots, `1,964 MiB` VRAM): `20.81 tok/s` (`48.05 ms/tok`), `T1=60.9%`, `T2b=0`, `TTFT=1,262 ms`.
  - **`NF4 1GB 3-Tier (Fused Warm T2)`** (`321` slots, **`1,964 MiB`** VRAM): **`34.16 tok/s`** (`29.27 ms/tok`, **`+64.2%`** vs unfused, **`3.38x`** vs FP16 LRU), `T1=62.4%`, `T2b=0`, `d_pins=0`, `TTFT=1,261 ms`.
  - **`NF4 6GB Full-Resident (Eager Fused)`** (`1,024` slots, `4,204 MiB` VRAM): **`50.78 tok/s`** (`19.69 ms/tok`, **`5.02x`** vs FP16 LRU), `T1=100.0%`, `TTFT=1,176 ms`.
  - **`NF4 6GB Full-Resident (CUDA Graph)`** (`1,024` slots, `4,226 MiB` VRAM, `135 ms` capture): **`101.40 tok/s`** (`9.86 ms/tok`, **`2.00x`** vs Eager Fused, **`10.03x`** vs FP16 LRU), `T1=100.0%`, `TTFT=1,183 ms`, `64/64` exact token parity.
- **Tests, Benchmarks & Visualization:** Added `tests/test_moe.py`, `tests/test_calibrate.py`, `tests/test_dispatch.py`, `tests/test_cuda_graph.py`, `benchmarks/bench_moe.py`, `scripts/plot_v090_moe.py`, and `docs/assets/v090_moe_slab_cache.png` (53/53 Python tests passing).

## v0.8.0

- **Elastic KV Cache (`python/elastic_pin/kv_cache.py`, `ElasticKVCache` / `ElasticKVLayer`):** Added a HuggingFace `transformers`-compatible `Cache` backed by `ANONYMOUS_PERSISTENT` 2 MiB-aligned slabs (`MADV_PAGEOUT` lossless reclaim), enabling 16K–32K contexts on 6 GiB VRAM GPUs.
  - **C API & Python Bindings (`c_api.h`, `c_api.cpp`, `_native.py`):** Exposed `ep_pool_create_anonymous()` (`ANONYMOUS_EPHEMERAL` / `ANONYMOUS_PERSISTENT`) and `ep_pool_copy_from_device_async()` (`copy_from_device_async`, `d2h_stream_ptr`).
  - **Token-Major Layout & Incremental D2H:** Stores per-layer history as `[max_seq_len, 2, B, H, D]` with `pre_pin_all=False` so untouched capacity consumes zero physical RAM, and appends only newly generated tokens over `d2h_stream` (`kv_d2h_mb == kv_active_mb`, zero redundant re-uploads).
  - **Double-Buffered H2D Prefetch + Allocator Race Fix:** Overlaps next-layer H2D DMA and `prepin_range_async` lookahead on `h2d_stream` with compute, adding a `compute_stream -> h2d_stream` CUDA event barrier when `raw_slots` allocate or grow to eliminate recycled `CUDACachingAllocator` buffer races.
  - **Engine Integration (`engine.py`):** Added `kv_cache` (`"gpu" | "elastic_pin" | "cpu_pageable" | ElasticKVCache`), chunked prefill (`prefill_chunk_size`, `logits_to_keep=1`), prefill progress logging, and pre-`close()` `host_ram_active` telemetry.
- **Long-Context Benchmarks (`Qwen2.5-7B-Instruct-AWQ`, GTX 1660 Ti 6 GiB VRAM, `17R+11S`, Needle-in-a-Haystack):**
  - **4K (`4,058+31`):** `elastic_pin` **4,585.9 MiB** (`-189.5 MiB` vs GPU `4,775.4`), KV GPU workspace **28.0 MiB** (`8.0x` reduction), **4.79 tok/s** (`1.32x` vs `cpu_pageable` `3.62 tok/s`), `100.0%` prefetch hit, `needle=PASS`.
  - **8K (`8,162+31`):** `elastic_pin` **4,645.7 MiB** (`-394.5 MiB` vs GPU `5,040.2`), KV GPU workspace **52.0 MiB** (`8.6x`), **3.59 tok/s** (`89.1%` of GPU `4.03 tok/s`), `100.0%` prefetch hit, `needle=PASS`.
  - **16K (`16,370+31`):** GPU `DynamicCache` **OOM** (`5,457.1 MiB`); `elastic_pin` **4,846.6 MiB** (`193.6 MiB` below 8K GPU baseline), KV GPU workspace **103.2 MiB** (`8.7x`), **2.42 tok/s** (**`1.50x`** vs `cpu_pageable` `1.61 tok/s`), `needle=PASS`.
  - **32K (`32,729+31`):** GPU `DynamicCache` **OOM** (`5,457.3 MiB`); `elastic_pin` **5,186.6 MiB** (`575.4 MiB` headroom remaining), KV GPU workspace **196.0 MiB** (`9.1x` vs `1,791.5 MiB` active KV), **1.30 tok/s**, `35.0 tok/s` prefill, `100.0%` prefetch hit, `needle=PASS`.
  - **Live 8K `MADV_PAGEOUT` Reclaim (`--force-pageout`):** Reclaimed **224/224 slabs** (`448 MiB`), dropping live process RSS from **3,118 MiB → 2,670 MiB** (`-448 MiB`), then losslessly faulted back on decode (`448 demand_pins`, post-decode RSS **3,288 MiB**) with `needle=PASS`.
  - **Note on CSV RSS column:** `host_rss_mb` in `results/v080_kv_bench.csv` reflects post-`close()` RSS (`2,840.2–2,846.2 MiB`, verifying zero host RAM leak across 4K–32K); `host_rss_active_mb` was added afterward to record active pre-`close()` RSS.
- **Tests, Benchmarks & Visualization:** Added `tests/test_kv_cache.py` (C++ `11/11`, Python `30/30` passing including `MADV_PAGEOUT` integrity, allocator race regression, `reorder_cache` `B=2`, `reset()`, and chunked prefill with resident layers), `scripts/bench_kv_cache.py`, `scripts/run_v080_bench.sh`, `scripts/plot_v080_kv.py`, `results/v080_kv_bench.csv`, and `docs/assets/v080_elastic_kv_cache.png`.

## v0.7.0

- **Generic `nn.Module` Offloading (`python/elastic_pin/offload.py`, `elastic_pin.offload()`):** Extended `libelasticpin` beyond CausalLM models to support arbitrary PyTorch `nn.Module` architectures (e.g., SDXL UNet, ViT, ConvNeXt, custom DAGs) with zero model-code edits.
  - **Size-Aware Recursive Partitioner (`partition_module`):** Automatically keeps small modules (`< min_block_mb`) and tied/shared weights resident on GPU, recurses through non-callable containers (`ModuleList`/`ModuleDict`), and splits oversized stages (`> max_block_mb`) into bounded callable blocks.
  - **Trace-Driven Double-Buffered Scheduler (`ElasticOffloadHandle`):** Records the actual block execution order on pass 0, overlaps next-block H2D DMA and `prepin_range_async` lookahead on subsequent passes, and gracefully falls back/resynchronizes on dynamic control-flow branches.
  - **Ephemeral Disk-Backed Arena + Host RAM Cleanup:** Streams live module parameters into a 2 MiB-aligned `FILE_BACKED_READONLY` arena (auto-removed on `close()` or process exit) and immediately releases CPU tensor storage via `malloc_trim()`.
- **SDXL 1.0 FP16 1024×1024 Validation (GTX 1660 Ti 6 GiB / 15 GiB RAM, 12 steps):**
  - Automatically partitioned the 4.78 GiB UNet into **79 disjoint blocks** (median 66.3 MiB, max 114.6 MiB, 41.5 MiB always-resident).
  - `elastic_pin 0R+79S`: **23.03 s/it** (**792 MiB** denoise VRAM, **100.0%** trace hit, **99.53%** steady pool hit, **0.00 MAE** vs `diffusers` sequential offload), hiding virtually all 4.86 GiB/step PCIe transfer latency behind compute (`+0.04 s/it` vs `auto`).
  - `elastic_pin auto` (`56R+23S`): **22.99 s/it** (282.4s E2E vs 291.4s for `diffusers_seq`), **100.0%** trace hit, **99.79%** steady pool hit, **0.00 MAE**, and **4,272 MiB** Host RSS (**47.8% lower** than `diffusers_seq`'s 8,180 MiB).
- **Tests, Benchmarks & Visualization:** Added `tests/test_generic_offload.py` (20/20 tests passing), `scripts/bench_sdxl.py`, `scripts/plot_v070_sdxl.py`, `results/v070_sdxl_bench.csv`, and `docs/assets/v070_sdxl_offload.png`.

## v0.6.0

- **Pluggable `WeightCodec` Plugin Architecture (`python/elastic_pin/codecs/`):** Extracted format-specific packing, skeleton configuration, submodule replacement, and zero-copy slot binding out of `packer.py` and `engine.py` into `WeightCodec` / `LayerBinding` (`base.py`, `dense.py`, `nf4.py`, `awq.py`) with a decorator-based `register_codec()` registry and automatic `config.json` detection. Preserves exact `v0.5.0` SHA-256 arena cache keys for zero-rebuild upgrades.
- **Zero-Dependency AutoAWQ GEMM Streaming (`codecs/awq.py`):** Added zero-repack streaming of pre-quantized 4-bit AutoAWQ (`version="gemm"`, `zero_point=True`) checkpoints without requiring `autoawq`. Includes factored Triton W4A16 decode GEMV (`M <= 4`) and zero-transpose `[K, N]` scratch-buffer prefill kernels targeting Turing (SM 7.5).
- **FP32 Pre-Quantization Staging (`codecs/nf4.py`):** Staged weights to `torch.float32` prior to `quantize_nf4_groupwise` to avoid premature FP16 clamping on BF16/FP32 source checkpoints.
- **Benchmarks (`Qwen2.5-7B-Instruct` on GTX 1660 Ti 6 GiB / 15 GiB RAM):**
  - `AWQCodec` (`awq_g128`, `3.17 GiB`, **3.83x** smaller, 4.9s cold pack / 2.16s warm load): `0R+28S` reached **3.14 tok/s** (100.00% hit rate, 10.65 GB/s H2D, **3.88x** vs FP16 `0R`); `auto` (`17R+11S`) reached **5.79 tok/s** (99.98% hit rate, 1,276 MiB pinned, **5.97x** vs FP16 `auto`).
  - `NF4Codec` (`nf4_g64`, `3.28 GiB`, 3.71x smaller): `0R+28S` reached **3.02 tok/s** (99.70% hit rate); `auto` (`16R+12S`) reached **5.32 tok/s** (99.54% hit rate).
- **Tests, Benchmarks & Visualization:** Added `tests/test_codec_interface.py`, `tests/test_awq.py`, `scripts/bench_codecs.py`, `scripts/plot_v060_codecs.py`, and `docs/assets/v060_codec_comparison.png`.

## v0.5.0

- **Zero-Dependency NF4 (g64) Quantized Streaming (`python/elastic_pin/quant4.py`):** Added 4-bit NormalFloat group-wise quantization (`group_size=64`) packed into 2 MiB-aligned arenas with a custom Triton W4A16 GEMV kernel for Turing (SM 7.5) and automatic FP16 cuBLAS fallback for prefill, shrinking layer footprint by **3.71x–3.75x**.
- **Large-File Virtual Mapping Fix (`MAP_NORESERVE` in `src/slab_pool.cpp`):** Added `MAP_NORESERVE` to `MAP_PRIVATE | MAP_FIXED` and anonymous `mmap` calls so arenas exceeding physical RAM + Swap (e.g. 24.66 GiB FP16 on 15 GiB RAM + 4 GiB Swap) map cleanly under Linux default `overcommit_memory=0`.
- **Benchmarks (`GTX 1660 Ti 6 GiB VRAM / 15 GiB RAM`, `CYCLIC_MIN`):**
  - `Qwen2.5-7B-Instruct` NF4 (`3.28 GiB`, 3.71x smaller): `cfg=0` reached **3.08 tok/s** (99.92% hit rate, 10.67 GB/s H2D, **3.80x** vs FP16 `0R`); `cfg=auto` (`16R+12S`) reached **5.61 tok/s** (100.00% hit rate, **5.79x** vs FP16 `auto`).
  - `Qwen2.5-14B-Instruct` NF4 (`6.56 GiB`, 3.75x smaller): `cfg=0` reached **1.52 tok/s** (99.97% hit rate, 10.68 GB/s H2D); `cfg=auto` (`7R+41S`) reached **1.75 tok/s** (100.00% hit rate, **20.8x** vs 14B FP16).
  - `Qwen2.5-14B-Instruct` FP16 Overload (`24.66 GiB`, 1.64x Host RAM): survived zero-OOM at **0.084 tok/s** with **46.33%** hit rate (vs 46.77% theoretical `CYCLIC_MIN` bound) while holding `MemAvail` at **1,296 MiB** (~8% safety watermark).
- **Tests, Benchmark & Visualization:** Added `tests/test_quant4.py`, `scripts/bench_quant4.py`, `scripts/plot_v050_quant4.py`, and `docs/assets/v050_quant4_comparison.png`.

## v0.4.0

- **Single-Command Packaging (`scikit-build-core`):** Migrated `pyproject.toml` to `scikit-build-core` with integrated CMake build support (`pip install ".[llm,dev]"`).
- **Python Test Suite (`tests/test_python_api.py`):** Added `pytest` smoke tests covering package structure, hardware detection, runtime policy/mode validation, and telemetry fields (auto-skips GPU tests on CPU-only runners).
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Added automated Python compile checks and `pytest` CI workflow on push and pull requests.
- **Architecture Documentation:** Added Mermaid 5-state slab lifecycle and dual-thread control-plane diagrams to `README.md`.

## v0.3.3

- **Live OOM Survival Benchmark (`scripts/bench_oom_survival.py`):** Verified zero-OOM survival and automatic cache recovery under a +5,524 MiB external RAM spike (`11,596 → 6,862 → 11,596 MiB`, yielding 4,734 MiB and bouncing back to 0.95 tok/s).
- **Controlled Equal-Watermark Ablation (`scripts/bench_ablation_pressure.py`):** Isolated `disabled`, `fadv_willneed`, and `swap_inplace` under identical ~6.8 GiB cache caps, proving 8% watermark calibration is the primary gain and confirming `swap_inplace` lock contention (-5.3%).
- **Phase 1 Visualization & Docs:** Added `scripts/plot_phase1_v033.py`, `docs/v0.3.3_oom_and_ablation.md`, and updated `README.md` with live OOM survival and ablation figures.

## v0.3.2

- **Calibrated Adaptive Watermarks:** Updated `make_auto_pool_config` from conservative 18% to `clamp(8% * HostRAM, 1024, 2048) MiB` (`safe_watermark = reclaim + 512 MiB`), reclaiming ~1.59 GiB of usable pinned cache budget on 16 GiB hosts without sacrificing OOM safety.
- **Zero-Lock Pressure Readahead (`PressurePrepinMode::FADV_WILLNEED`):** Set coalesced `POSIX_FADV_WILLNEED` (2-layer lookahead) as the default background mode under memory pressure, eliminating `mmap_lock` and CUDA driver lock contention caused by concurrent background pin/unpin.
- **Runtime Mode Switching & Telemetry:** Exposed `ep_pool_set_pressure_prepin_mode` (`disabled`, `fadv_willneed`, `swap_inplace`) and `bg_fadvise_slabs` in the C ABI, Python bindings, and benchmark scripts.
- **Unit Test 11:** Added deterministic verification for zero-lock `POSIX_FADV_WILLNEED` behavior under forced pressure (11/11 tests passing).
- **Benchmarks (`Qwen2.5-7B-Instruct`, GTX 1660 Ti / 16 GiB RAM):** `cfg=0` reached **0.81 tok/s** (**39.40 s**, 96.01% hit rate, **9.72×** vs v0.2); `cfg=auto` reached **0.97 tok/s** (**33.15 s**, 99.62% hit rate, **11.70 GB/s** effective H2D).

## v0.3.1

- Added 1-for-1 zero-net-RAM swap pre-pinning (`SWAP_INPLACE`) under `CYCLIC_MIN` and `bg_swap_prepins` + host RSS/`MemAvail` telemetry (Unit Test 10).
- Identified `mmap_lock` / NVIDIA driver lock contention and watermark over-reservation via controlled 7B telemetry.

## v0.3.0

- Added `EvictionPolicy::CYCLIC_MIN` (Belady's MIN approximation for cyclic LLM layer scans) and Unit Test 9, eliminating cyclic thrashing on 7B full streaming (`0.08 → 0.61 tok/s`).
