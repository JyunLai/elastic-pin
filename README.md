# libelasticpin

**Elastic, PSI-Aware CUDA Pinned Memory Slab Pool for Consumer-GPU LLM Offloading**

`libelasticpin` is a portable C++/CUDA library and Python/PyTorch offloading engine designed to maximize PCIe DMA throughput when running Large Language Models (LLMs) that exceed consumer GPU VRAM (e.g., 6 GB GTX 1660 Ti) under tight host RAM budgets (e.g., 16 GB).

By combining **2 MiB Transparent Hugepage (THP) slabs**, **Linux PSI-driven elastic reclamation**, **Belady-approximate `CYCLIC_MIN` eviction**, and **zero-lock `POSIX_FADV_WILLNEED` pressure readahead**, `libelasticpin` keeps PCIe H2D pipelines saturated without triggering OOM thrashing or kernel lock contention.

## Architecture Overview

### 5-State Elastic Slab Lifecycle

```mermaid
stateDiagram-v2
    [*] --> RECLAIMED
    RECLAIMED --> PINNING : acquire() / prepin_async()
    PINNING --> ACTIVE_DMA : demand pin ok
    PINNING --> SOFT_PINNED : bg prepin ok
    PINNING --> RECLAIMED : pin error (rollback)
    ACTIVE_DMA --> SOFT_PINNED : cudaEvent completed
    SOFT_PINNED --> ACTIVE_DMA : cache hit (~1.4 us)
    SOFT_PINNED --> RECLAIMING : PSI / watermark reclaim
    RECLAIMING --> RECLAIMED : unpin + MADV_DONTNEED / MADV_PAGEOUT
```

### Dual-Thread Memory Control & Streaming Pipeline

```mermaid
flowchart LR
    subgraph PyTorch["Python / PyTorch Engine"]
        A["Forward Pre-Hook\n(Layer i)"] --> B["acquire_range()\n(Coalesced SlabRangeLease)"]
        B --> C["cudaMemcpyAsync\n(Double-Buffer VRAM)"]
    end

    subgraph Core["libelasticpin C++ Core (2 MiB THP Slabs)"]
        D[("Virtual Arena\nFILE_BACKED_READONLY /\nANONYMOUS_PERSISTENT")]
        E["PSI Reclaim Thread\n(epoll / poll + 8% WM)"]
        F["Prepin / Readahead Thread\n(FADV_WILLNEED under pressure)"]
    end

    B --> D
    E -- "evict farthest-future\n(CYCLIC_MIN)" --> D
    F -- "zero-lock async\nreadahead hints" --> D
    C -- "1 cudaEvent_t / layer" --> D
```

## Key Features

* **Elastic 2 MiB THP Slab Pool:** Reserves a contiguous virtual arena with `MADV_HUGEPAGE` and dynamically transitions slabs between `RECLAIMED`, `SOFT_PINNED`, and `ACTIVE_DMA` states.
* **DMA-Safe Coalesced Leases (`SlabRangeLease`):** Protects in-flight GPU transfers via a single pooled `cudaEvent_t` per layer range, guaranteeing zero premature unpinning during asynchronous H2D copies.
* **Belady-Approximate `CYCLIC_MIN` Eviction:** Eliminates LRU cyclic thrashing during sequential LLM layer scans by evicting the farthest-in-future slabs in $O(1)$ amortized time.
* **Zero-Lock Pressure Readahead (`PressurePrepinMode::FADV_WILLNEED`, default):** Under memory pressure, background workers avoid `cudaHostRegister` / `madvise(MADV_DONTNEED)` (preventing `mm->mmap_lock` and NVIDIA driver lock contention) and instead issue coalesced `POSIX_FADV_WILLNEED` hints (2-layer lookahead) to overlap NVMe I/O behind GPU compute.
* **Calibrated Adaptive Watermarks:** Automatically detects GPU/Host hardware and sets `reclaim_watermark = clamp(8% * HostRAM, 1024, 2048)` MiB with a `+512 MiB` hysteresis band alongside Linux PSI stall monitoring.
* **Portable C ABI & PyTorch Engine:** Clean C API (`include/elastic_pin/c_api.h`) with zero-copy ctypes bindings, `scikit-build-core` packaging, and a drop-in HuggingFace LLM streaming engine (`ElasticModelEngine`).

## 7.57x Faster 32K Decode & 64K Context on 6 GiB VRAM (`v0.9.3`)

`v0.9.3` pushes **32K-context 14.3B MoE decode on a 6 GiB GTX 1660 Ti** from `3.56 tok/s` (`v0.9.2`) to **`26.95 tok/s` (`7.57x`, 100% NIAH pass)** and unlocks **zero-OOM 64K-context inference at `19.90 tok/s`**:

- **M1 (Native CUDA Asymmetric INT4 KV):** Per-group (`g=64`) uint4 KV cache and fused Flash-Decoding (`ep_kv_int4_flash_decode_f16`) cut 32K KV size in half (`~1.62 GiB` vs `~2.93 GiB` INT8), lifting baseline to `6.10 tok/s`.
- **M2 (Defrag & MoE-KV Rebalance):** `rebalance_moe_kv()` reclaims prefill scratch and resizes Tier-1 MoE slabs (`716 -> 452` in `1.09s`, keeping hot experts) to promote `24/24` KV layers (`0.0 MiB/tok`, **`20.15 tok/s`**).
- **M3 (Quest Page-Level Sparse Decode):** `enable_sparse_decode()` builds a GPU INT8 page min/max index (`page_size=32`, `58.9 ms` / `102 MiB` at 32K) and attends Top-K pages (`sink=4`, `recent=16`). Offloaded layers fetch only Top-K pages and free `_raw_slots`, cutting KV PCIe traffic by `15.1x-30.3x`.

![v0.9.3 32K/64K INT4, Rebalance & Quest Sparse](docs/assets/v093_long_context_sparse.png)

| Suite (Qwen1.5-MoE, GTX 1660 Ti 6G) | Res | MoE | Scan | H2D/tok | Decode | Speedup | NIAH |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.9.2` INT8 Dense (32K base) | 0/24 | 701 | 100% | ~2930 MiB | 3.56 t/s | 1.00x | PASS |
| **M1** INT4 Dense (32K) | 1/24 | 716 | 100% | 1555.1 MiB | 6.10 t/s | 1.71x | PASS |
| **M2-A** Promote-Only (32K) | 5/24 | 716 | 100% | 1284.7 MiB | 7.01 t/s | 1.97x | PASS |
| **M2-B** Rebalance Dense (32K) | 24/24 | 452 | 100% | **0.0 MiB** | 20.15 t/s | 5.66x | PASS |
| **M3** Zero-Borrow Offload K=64 | 5/24 | 608 | 6.7% | **85.0 MiB** | **20.84 t/s** | 5.85x | **PASS** |
| **M3** Full-Resident Sparse K=128 | 24/24 | 452 | 13.3% | **0.0 MiB** | 26.38 t/s | 7.41x | **PASS** |
| **M3** Full-Resident Sparse K=64 | 24/24 | 452 | 6.7% | **0.0 MiB** | **26.95 t/s** | **7.57x** | **PASS** |
| 64K YaRN 2x Dense (retries=0) | 14/24 | 268 | 100% | 1352.2 MiB | 5.79 t/s | 1.00x | N/A* |
| **64K YaRN 2x Hybrid K=128** | 14/24 | 268 | 6.7% | **89.6 MiB** | **19.90 t/s** | **3.44x** | N/A* |
| **64K YaRN 2x Hybrid K=64** | 14/24 | 268 | 3.3% | **44.6 MiB** | 18.20 t/s | 3.14x | N/A* |

<sub>*Qwen1.5-MoE-A2.7B-Chat is trained to 32K; under training-free YaRN 2x extrapolation at 61.5K, both 100% Dense and Sparse emit EOS right after prefill, so 64K decode speed is measured with steady-state `ignore_eos` stepping.</sub>

```python
from elastic_pin import (
    ElasticKVCache, load_elastic_moe, prefill_chunked, rebalance_moe_kv
)

model, moe_cache = load_elastic_moe(
    "Qwen/Qwen1.5-MoE-A2.7B-Chat",
    quant="nf4", quant_non_experts="shared_attn", kv_reserve_mb=720.0,
)
with ElasticKVCache.auto_configure(
    model, max_seq_len=32768, kv_quant="int4", kv_group_size=64, fused_decode=True
) as kv:
    out = prefill_chunked(model, input_ids, kv, chunk_size=512)
    rebalance_moe_kv(moe_cache, kv, model=model, min_moe_slots=256)
    kv.enable_sparse_decode(page_size=32, top_k_pages=64, sink_pages=4, recent_pages=16)
```

```bash
# Reproduce v0.9.3 32K NIAH, 32K zero-borrow offload, 64K YaRN hybrid & chart
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=python \
  python scripts/bench_v093_long_context.py --output-json results/v093_long_context.json
python scripts/plot_v093_long_context.py
```

## 32K Long-Context MoE, INT8 Fused KV & Auto-Probed Prefill (`v0.9.2`)

`v0.9.2` unlocks **32K-context 14.3B MoE inference on a single 6 GiB consumer GPU** by combining **INT8 Elastic KV offloading with a native CUDA Fused Flash-Decoding kernel** (`libelasticpin_kernels.so`), **VRAM-aware `ElasticKVCache.auto_configure()`**, **batched-miss scratch slot protection**, and **hardware-agnostic auto-probed prefill GEMM dispatch** (with a direct `NF4 -> FP32` Triton dequantizer at **`234.6 GB/s`**, `1.83x` faster than `FP16 + .float()`).

On an **NVIDIA GeForce GTX 1660 Ti (6 GiB VRAM, SM 7.5 TU116, non-Tensor-Core)** with `16 GiB` host RAM, `Qwen/Qwen1.5-MoE-A2.7B-Chat` (`quant="nf4"`, `quant_non_experts="shared_attn"`, `kv_reserve_mb=720.0`, `701` Tier-1 slots) passes **4K, 16K, and 32K Needle-In-A-Haystack (NIAH)** passkey retrieval inside a single process under `5.55 GiB` peak VRAM — cutting prefill latency by **`2.2x–4.1x`** (and **`3.21x–3.86x`** in apples-to-apples 4K chunk ablations, reaching **`438.6 tok/s`** at `chunk=2048`):

![v0.9.2 Long-Context MoE & Auto-Probed Prefill Benchmark](docs/assets/v092_long_context_moe.png)

| Context (NIAH) | Auto Resident KV | Chunk | Legacy FP16 TTFT | `v0.9.2` Auto-Probed TTFT | Prefill Speedup | Decode Speed | Peak VRAM | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4K** (`3,929` tok) | `24 / 24` | `1024` | `44.5s` (`88.3 tok/s`) | **`10.7s` (`367.1 tok/s`)** | **`4.16x`** | **`23.57 tok/s`** | `5,472.7 MiB` | **PASS** |
| **16K** (`15,746` tok) | `3 / 24` | `1024` | `184.7s` (`85.3 tok/s`) | **`60.3s` (`261.1 tok/s`)** | **`3.06x`** | **`6.97 tok/s`** | `5,531.8 MiB` | **PASS** |
| **32K** (`30,761` tok) | `0 / 24` | `512` | `404.1s` (`76.1 tok/s`) | **`180.3s` (`170.6 tok/s`)** | **`2.24x`** | **`3.56 tok/s`** | `5,543.1 MiB` | **PASS** |

* **Hardware-Agnostic GEMM Probing:** Probes FP16 vs FP32 throughput once per `(gpu, cc, torch, cuda, driver)` stack with a `1.25x` hysteresis threshold (`ELASTIC_PIN_GEMM_DTYPE=auto|fp16|fp32` override). Tensor Core GPUs stay zero-overhead FP16; non-Tensor-Core / cuBLAS-fallback GPUs (`0.44` vs `3.01` TFLOPS on TU116) automatically switch to direct `NF4 -> FP32` + FP32 cuBLAS (falling back to FP16 on OOM).
* **4K Chunk Ablation (`res=0/24`, `4,096` tok):** `chunk=512` `43.35s -> 13.50s` (**`3.21x`**, `303.5 tok/s`); `chunk=1024` `38.72s -> 10.84s` (**`3.57x`**, `377.8 tok/s`); `chunk=2048` `36.01s -> 9.34s` (**`3.86x`**, **`438.6 tok/s`**).
* **INT8 Fused Flash-Decoding & Auto KV Budgeting:** Reads packed INT8 KV slabs directly in CUDA (`ep_kv_int8_flash_decode_f16`) while overlapping next-layer H2D prefetch, keeping 32K post-decode GPU KV workspace to **`~249 MiB`**.

```python
from elastic_pin import ElasticKVCache, load_elastic_moe, prefill_chunked

model, moe_cache = load_elastic_moe(
    "Qwen/Qwen1.5-MoE-A2.7B-Chat",
    quant="nf4",
    quant_non_experts="shared_attn",
    kv_reserve_mb=720.0,
)
with ElasticKVCache.auto_configure(
    model, max_seq_len=32768, kv_quant="int8", fused_decode=True, headroom_mb=150.0
) as kv:
    out = prefill_chunked(model, input_ids, kv, chunk_size=512)
```

```bash
# Reproduce v0.9.2 4K-32K NIAH, chunk ablation & README chart
PYTHONPATH=python python benchmarks/bench_long_context_moe.py
python scripts/plot_v092_long_context.py
```

## Generic MoE Loader, Shared-Expert Overlap & Fused AWQ (`v0.9.1`)

`v0.9.1` generalizes Elastic-Pin beyond OLMoE with **`load_elastic_moe(...)`** — an architecture-agnostic loader covering **Qwen2-MoE / Qwen1.5-MoE (with Shared Experts), Qwen3-MoE, Mixtral (including legacy `w1/w2/w3` checkpoints), and OLMoE**. It introduces **4 KiB tight `.epmoe` packing**, **Shared-Expert × Tier-2 DMA Overlap**, **adaptive VRAM headroom scaling**, and **coalesced Fused Top-K AWQ Triton kernels**.

On a **6 GiB NVIDIA GeForce GTX 1660 Ti** (`16 GiB` host RAM), `Qwen/Qwen1.5-MoE-A2.7B-Chat` (**14.3B**, 24 layers × 60 experts + `1584 MiB` FP16 `shared_expert`) packs from `28.6 GB` down to **`6.16 GiB`** (`3,156` pinned slabs, `0` background reclaims) and runs **out-of-the-box at `22.78–22.96 tok/s`** with zero blocking DMA (`blk_fb=0` in steady state) and bit-exact Tier-1/Tier-2 parity (`0.00000000` max logit diff).

![v0.9.1 Generic MoE & Fused AWQ Benchmark](docs/assets/v091_generic_moe.png)

| Mode (`Qwen1.5-MoE-A2.7B-Chat`, NVIDIA GeForce GTX 1660 Ti, Default Auto) | VRAM Slots | Decode Speed | Latency | T1 Hit | `blk_fb` | Delta vs Serial |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Serial `shared_expert` (Overlap OFF, Round 1) | 312 / 1440 | 20.42 tok/s | 48.97 ms | 31.1% | 2 | baseline |
| **Shared-Expert × Tier-2 DMA Overlap (ON, Round 1)** | **312 / 1440** | **22.96 tok/s** | **43.56 ms** | **35.2%** | **1** | **`-5.41 ms` (+12.4%)** |
| Serial `shared_expert` (Overlap OFF, Round 2) | 312 / 1440 | 20.17 tok/s | 49.58 ms | 28.7% | 0 | baseline |
| **Shared-Expert × Tier-2 DMA Overlap (ON, Round 2)** | **312 / 1440** | **22.78 tok/s** | **43.90 ms** | **32.9%** | **0** | **`-5.68 ms` (+12.9%)** |

* **Shared-Expert × Tier-2 DMA Overlap (`-5.68 ms/tok` saved):** Reorders `shared_expert(x)` after the lightweight router gate so Tier-2 H2D DMA launches immediately while `shared_expert` (`7.63 ms/tok` standalone) computes concurrently on `compute_stream` (`0.00000000` max logit diff vs serial).
* **4 KiB Tight Packing & Fast Reload:** Compresses `Qwen1.5-MoE` routed experts to **`6.16 GiB`** (`27.48s` cold pack, **`2.11s` warm reload**) and scales default VRAM reserve to `min(1150 MiB, max(512 MiB, 10% total))` (`566 MiB` free headroom after load).
* **Tuned Fused AWQ MoE & Dense GEMV (SM 7.5 Defaults):** `awq_moe_fused_swiglu` hits **`0.154 ms/layer` (`127.3 GB/s`)** on `Qwen3-30B-A3B` shape (`H=2048, I=768, top_k=8, g128`, **`11.93×`** vs unfused Dequant+MM and **`9.48×`** vs GEMV loop), and coalesced `awq_gemv` (`2048->4096, g128`) hits **`0.0562 ms` (`77.6 GB/s`)**.

```python
from transformers import AutoTokenizer
from elastic_pin import load_elastic_moe

model_id = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
tok = AutoTokenizer.from_pretrained(model_id)

# Out-of-the-box 3-tier NF4 (4 KiB tight pack + Shared-Expert x Tier-2 DMA overlap)
model, cache = load_elastic_moe(
    model_id,
    quant="nf4",
    group_size=64,
    slab_align_bytes=4096,
    warm_tier2_if_fits=True,
    enable_cpu_fallback=False,
)
cache.wait_tier2_warm()
```

```bash
# Reproduce v0.9.1 Generic MoE & Fused AWQ benchmark suite & chart
PYTHONPATH=python python benchmarks/bench_generic_moe.py
python scripts/plot_v091_generic_moe.py
```

## MoE 3-Tier Expert Cache, Fused NF4 & CUDA Graphs (`v0.9.0`)

`v0.9.0` introduces **`MoEExpertSlabCache`** for Mixture-of-Experts LLMs alongside **L1-LUT Fused Top-K NF4 Triton kernels** (`123.8 GB/s` on SM 7.5), **hardware-calibrated per-layer makespan scheduling**, and **`CUDAGraphDecoder`** over HuggingFace `StaticCache`. Under a tight **1 GiB expert VRAM budget**, Split-Phase Fused 3-Tier offloading overlaps Tier-1 hits with non-blocking Tier-2 pinned H2D DMA to reach **34.16 tok/s** (`1,964 MiB` total VRAM, zero blocking DMA); when experts fit in 6 GiB VRAM, **`CUDAGraphDecoder`** eliminates Python launch overhead to hit **101.40 tok/s (`9.86 ms/tok`)** with bit-exact logits (`64/64` exact tokens, `0.0000` max logit diff vs eager `DynamicCache`).

![v0.9.0 OLMoE-1B-7B 3-Tier & CUDA Graph Benchmark](docs/assets/v090_moe_slab_cache.png)

| Mode (`OLMoE-1B-7B-0125-Instruct`, GTX 1660 Ti) | VRAM Slots | Decode Speed | Latency | T1 Hit | `T2f / T2b / T3c` | TTFT | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP16 LRU + 3-Tier Fallback | 291 / 1024 | 10.11 tok/s | 98.90 ms | 54.0% | `3504 / 0 / 265` | 9,520 ms | 4,424 MiB |
| FP16 LFU GPU-Only (No CPU) | 289 / 1024 | 11.97 tok/s | 83.54 ms | 58.5% | `3301 / 97 / 0` | 9,302 ms | 4,400 MiB |
| FP16 LFU Dynamic Makespan (`Auto`) | 291 / 1024 | 13.13 tok/s | 76.14 ms | 59.8% | `1414 / 0 / 1879` | 9,595 ms | 4,424 MiB |
| NF4 1GB 3-Tier (Unfused Warm T2) | 321 / 1024 | 20.81 tok/s | 48.05 ms | 60.9% | `3205 / 0 / 0` | 1,262 ms | **1,964 MiB** |
| **NF4 1GB 3-Tier (Fused Warm T2)** | **321 / 1024** | **34.16 tok/s** *(3.38×)* | **29.27 ms** | **62.4%** | **`3078 / 0 / 0`** | **1,261 ms** | **1,964 MiB** |
| **NF4 6GB Full-Resident (Eager Fused)** | **1024 / 1024** | **50.78 tok/s** *(5.02×)* | **19.69 ms** | **100.0%** | `0 / 0 / 0` | **1,176 ms** | 4,204 MiB |
| **NF4 6GB Full-Resident (CUDA Graph)** | **1024 / 1024** | **101.40 tok/s** *(10.03×)* | **9.86 ms** | **100.0%** | `0 / 0 / 0` | **1,183 ms** | 4,226 MiB |

* **123.8 GB/s Fused Top-K NF4 on Turing (SM 7.5):** Replacing 15-op register mux trees with 16-entry L1 constant LUTs and group-level scaling lifted 8-expert fused SwiGLU throughput from `68.7 → 123.8 GB/s` (`0.216 ms/layer`, `3.45 ms` across all 16 layers), and slot-indirection + in-place `accum` brings the same 2-kernel fusion to 3-tier dynamic offloading (`+64.2%` over unfused NF4 3-tier).
* **Zero-Stall 3-Tier Offloading & Hardware Calibration:** `EvictionPolicy::LFU_DECAY` + `try_copy_to_device_if_pinned` + live PCIe/CPU calibration (`calibrate.py`) eliminate blocking demand pins (`T2b=0, d_pins=0`) while adapting automatically across FP16 and NF4 makespan regimes.
* **Reusable `CUDAGraphDecoder` (`+22 MiB`, `135 ms` Capture):** Captures the decode step once with GPU-side in-place causal masks and resets `StaticCache` in-place between variable-length prompts without recapturing.

```python
import torch
from transformers import AutoTokenizer
from elastic_pin import CUDAGraphDecoder
from elastic_pin.moe import load_elastic_olmoe

model_id = "allenai/OLMoE-1B-7B-0125-Instruct"
tok = AutoTokenizer.from_pretrained(model_id)

# 1) Full-resident NF4 + CUDA Graph decode (~101 tok/s on GTX 1660 Ti)
model, cache = load_elastic_olmoe(model_id, quant="nf4", group_size=64, preload_if_fits=True)
with CUDAGraphDecoder(model, max_cache_len=512, moe_cache=cache) as decoder:
    res = decoder.generate(tok("Explain MoE routing:\n", return_tensors="pt").input_ids.cuda(), max_new_tokens=64)
    print(f"{res.tok_per_s:.1f} tok/s:", tok.decode(res.token_ids, skip_special_tokens=True))
cache.close()

# 2) Tight 1 GiB VRAM budget — Split-Phase Fused 3-Tier (~34 tok/s at <2 GiB peak VRAM)
model, cache = load_elastic_olmoe(model_id, quant="nf4", vram_budget_mb=1024.0, preload_if_fits=False)
cache.wait_tier2_warm()
```

```bash
# Reproduce v0.9.0 OLMoE-1B-7B benchmark suite & chart
PYTHONPATH=python python benchmarks/bench_moe.py
python scripts/plot_v090_moe.py
```

## Elastic KV Cache for 16K–32K Contexts (`v0.8.0`)

`v0.8.0` introduces `ElasticKVCache` — a HuggingFace `transformers`-compatible KV cache backed by `ANONYMOUS_PERSISTENT` 2 MiB-aligned host slabs (`MADV_PAGEOUT` lossless reclaim). Using a token-major `[max_seq_len, 2, B, H, D]` layout, it appends only newly generated tokens over `d2h_stream` (`kv_d2h_mb == kv_active_mb`), overlaps next-layer H2D DMA into double-buffered GPU slots (`100%` prefetch hit rate), and bounds GPU KV workspace to **~196 MiB at 32K context** (`9.1x` smaller than native `DynamicCache`'s `1,791.5 MiB`).

![v0.8.0 ElasticKVCache Benchmark](docs/assets/v080_elastic_kv_cache.png)

| Context | Mode | Status / Needle | Peak VRAM | KV GPU Workspace | Prefill | Decode |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **4K** (`4,058+31`) | `gpu` (`DynamicCache`) | OK / PASS | 4,775.4 MiB | 223.6 MiB | 42.9 tok/s | 5.32 tok/s |
| **4K** (`4,058+31`) | `cpu_pageable` | OK / PASS | 4,585.9 MiB | 28.0 MiB | 42.9 tok/s | 3.62 tok/s |
| **4K** (`4,058+31`) | **`elastic_pin`** | OK / **PASS** | **4,585.9 MiB** | **28.0 MiB** (8.0x) | 42.9 tok/s | **4.79 tok/s** (1.32x) |
| **8K** (`8,162+31`) | `gpu` (`DynamicCache`) | OK / PASS | 5,040.2 MiB | 448.1 MiB | 42.0 tok/s | 4.03 tok/s |
| **8K** (`8,162+31`) | **`elastic_pin`** | OK / **PASS** | **4,645.7 MiB** | **52.0 MiB** (8.6x) | 41.9 tok/s | **3.59 tok/s** |
| **16K** (`16,370+31`) | `gpu` (`DynamicCache`) | **OOM** | 5,457.1 MiB | — | — | — |
| **16K** (`16,370+31`) | `cpu_pageable` | OK / PASS | 4,846.6 MiB | 103.2 MiB | 39.4 tok/s | 1.61 tok/s |
| **16K** (`16,370+31`) | **`elastic_pin`** | OK / **PASS** | **4,846.6 MiB** | **103.2 MiB** (8.7x) | 39.5 tok/s | **2.42 tok/s** (1.50x) |
| **32K** (`32,729+31`) | `gpu` (`DynamicCache`) | **OOM** | 5,457.3 MiB | — | — | — |
| **32K** (`32,729+31`) | **`elastic_pin`** | OK / **PASS** | **5,186.6 MiB** | **196.0 MiB** (9.1x) | 35.0 tok/s | **1.30 tok/s** |

* **Live 8K `MADV_PAGEOUT` Reclaim:** Forcing `reclaim_now()` after prefill evicted **224/224 slabs** (`448 MiB`), lowering live RSS from **3,118 → 2,670 MiB** (`-448 MiB`); subsequent decode faulted the KV history back losslessly (`448 demand_pins`, post-decode RSS **3,288 MiB**) with `needle=PASS`.
* **Leak Check:** `host_rss_mb` in `results/v080_kv_bench.csv` is measured post-`close()` (`2,840.2–2,846.2 MiB` across 4K–32K, `+6.0 MiB` delta). Subsequent runs also log pre-`close()` `host_rss_active_mb`.

```python
from elastic_pin import ElasticKVCache, load_elastic_model

# Via ElasticModelEngine (chunked prefill avoids lm_head activation spikes)
engine = load_elastic_model("Qwen/Qwen2.5-7B-Instruct-AWQ", dtype="awq")
res = engine.generate(
    prompt,
    max_new_tokens=64,
    kv_cache="elastic_pin",
    kv_max_seq_len=32768,
    prefill_chunk_size=1024,
)

# Or standalone with any HuggingFace causal LM
with ElasticKVCache(config=model.config, max_seq_len=32768) as kv:
    out = model.generate(**inputs, max_new_tokens=64, use_cache=True, cache=kv)
```

```bash
# Reproduce v0.8.0 4K-32K benchmark, live MADV_PAGEOUT check, and chart
bash scripts/run_v080_bench.sh 1024
PYTHONPATH=python python scripts/bench_kv_cache.py --kv-mode elastic_pin --context-len 8192 --force-pageout
python scripts/plot_v080_kv.py
```

> **Future Work (`v0.8.x` Decode Optimization):** Profiling `Qwen2.5-7B-AWQ` on SM 7.5 revealed that 32K decode latency is dominated by PyTorch's `fmha_cutlassF_f16_aligned_32x128_rf_sm75` kernel (`688.1 ms/tok` at 32K, ~90% of wall time and ~4x slower than KV H2D DMA), not PCIe bandwidth. A GQA-aware Split-K FlashDecoding Triton kernel is deferred as follow-up work — see [`docs/v0.8.1_sdpa_decode_profile.md`](docs/v0.8.1_sdpa_decode_profile.md).

## Generic `nn.Module` Offloading & SDXL 1.0 Validation (`v0.7.0`)

`v0.7.0` generalizes `libelasticpin` from CausalLM inference to **any PyTorch `nn.Module`** via `elastic_pin.offload(model, ...)`. A size-aware recursive partitioner splits oversized stages (such as SDXL UNet `down_blocks`/`up_blocks`) into bounded callable blocks while keeping small layers and tied weights resident, and a trace-driven double-buffered scheduler learns the runtime execution DAG on step 0 to overlap PCIe DMA and `prepin_range_async` lookahead on every subsequent step — with automatic fallback on dynamic branches.

![v0.7.0 Generic nn.Module Offloading on SDXL 1.0](docs/assets/v070_sdxl_offload.png)

| Mode (`SDXL 1.0 FP16`, 1024×1024, 12 steps) | UNet Blocks (`R+S`) | Steady Speed | Denoise / E2E | Denoise VRAM *(Total)* | Trace / Pool Hit | Pinned RAM | Host RSS | Pixel MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `diffusers_seq` *(HF sequential offload)* | — | 23.97 s/it | 288.4s / 291.4s | **525 MiB** *(3,074)* | — | 0 MiB | 8,180 MiB | 0.00 *(ref)* |
| `pageable` (`elastic_pin.offload`) | `0R + 79S` | 23.72 s/it | 287.2s / 294.7s | 792 MiB *(3,394)* | — | 0 MiB | 7,808 MiB | **0.00** |
| **`elastic_pin` (`0R`)** | `0R + 79S` | **23.03 s/it** | **277.3s** / 285.5s | **792 MiB** *(3,394)* | **100.0%** / **99.53%** | 4,966 MiB | 7,709 MiB | **0.00** |
| **`elastic_pin` (`auto`)** | **`56R + 23S`** | **22.99 s/it** | **276.1s** / **282.4s** | 4,395 MiB *(4,395)* | **100.0%** / **99.79%** | **1,322 MiB** | **4,272 MiB** | **0.00** |

* **Zero Unhidden PCIe Latency at 792 MiB VRAM:** On GTX 1660 Ti, streaming the entire 4.78 GiB SDXL UNet (`0R+79S`) runs within **0.04 s/it (0.16%)** of the `56R+23S` compute floor — saving **0.94 s/it** vs `diffusers_seq` with **0.00 pixel MAE**.
* **47.8% Lower Host RAM in `auto` Mode:** Packing only the 23 overflow blocks into a 1.29 GiB disk-backed arena cuts Host Process RSS from **8,180 MiB** down to **4,272 MiB**.

```python
import elastic_pin

# Attach elastic slab offloading to any PyTorch nn.Module (e.g., pipe.unet, ViT, custom DAG)
with elastic_pin.offload(pipe.unet, dtype="fp16", max_block_mb=128.0, resident_blocks="auto") as handle:
    latents = pipe(..., output_type="latent").images
```

```bash
# Reproduce v0.7.0 SDXL 1.0 benchmark & chart
PYTHONPATH=python python scripts/bench_sdxl.py --mode elastic_pin --resident-blocks auto --steps 12 --csv results/v070_sdxl_bench.csv
PYTHONPATH=python python scripts/plot_v070_sdxl.py
```

## Pluggable `WeightCodec` & Zero-Repack AWQ (`v0.6.0`)

`v0.6.0` decouples weight storage, packing, and compute kernels from the core slab pool via the **`WeightCodec` / `LayerBinding` plugin interface** (`python/elastic_pin/codecs/`). Passing `dtype="auto"` automatically inspects `config.json`, selects the matching codec (such as `AWQCodec` for pre-quantized AutoAWQ GEMM models), and streams native `qweight`/`qzeros`/`scales` straight into 2 MiB-aligned slabs **without installing `autoawq` or repacking weights**.

![v0.6.0 WeightCodec Comparison (FP16 vs NF4 vs AWQ)](docs/assets/v060_codec_comparison.png)

| Codec / Format (`Qwen2.5-7B`) | Layers (R+S) | Arena Size | Decode Speed | Eff. H2D | Hit Rate (`dpins`) | Peak VRAM | Pinned RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP16 `DenseCodec` *(v0.3.2)* | `0R + 28S` | 12.15 GiB | 0.81 tok/s | 10.60 GB/s | 96.01% | — | 12,046 MiB |
| FP16 `DenseCodec` *(v0.3.2)* | `2R + 26S` (`auto`) | 12.15 GiB | 0.97 tok/s | 11.70 GB/s | 99.62% | — | 11,532 MiB |
| **NF4 g64** `NF4Codec` | `0R + 28S` | 3.28 GiB *(3.71×)* | 3.02 tok/s *(3.73×)* | 10.48 GB/s | 99.70% (`160`) | 2,462 MiB | 3,360 MiB |
| **NF4 g64** `NF4Codec` | `16R + 12S` (`auto`) | 3.28 GiB *(3.71×)* | 5.32 tok/s *(5.49×)* | 7.91 GB/s | 99.54% (`105`) | 4,352 MiB | 1,440 MiB |
| **AWQ g128** `AWQCodec` | `0R + 28S` | **3.17 GiB** *(3.83×)* | **3.14 tok/s** *(3.88×)* | **10.65 GB/s** | **100.00%** (`0`) | **2,458 MiB** | **3,248 MiB** |
| **AWQ g128** `AWQCodec` | **`17R + 11S`** (`auto`) | **3.17 GiB** *(3.83×)* | **5.79 tok/s** *(5.97×)* | 7.72 GB/s | **99.98%** (`4`) | 4,430 MiB | **1,276 MiB** |

* **Zero-Repack Cold Start + One Extra Resident Layer:** Packing 196 pre-quantized AWQ matrices took **4.9 s** total cold start (2.16 s warm load on `0R`), saving ~111 MiB vs NF4 (`g64`) so `cfg=auto` fits **17 resident layers** on 6 GiB VRAM (**5.79 tok/s**).
* **Custom Codecs in Minutes:** Implement `WeightCodec` (`pack_layer` + `build_layer_bindings`) and register it via `register_codec()` — `engine.py` contains zero format-specific branches.

```bash
# Reproduce v0.6.0 multi-codec benchmark & chart
PYTHONPATH=python python scripts/bench_codecs.py --model Qwen/Qwen2.5-7B-Instruct-AWQ --dtype auto --resident-layers auto
PYTHONPATH=python python scripts/plot_v060_codecs.py
```

## NF4 Quantized Streaming & 14B Overload Survival (`v0.5.0`)

To break past PCIe 3.0's physical bandwidth ceiling on 6 GiB consumer GPUs, `v0.5.0` introduces zero-dependency **4-bit NormalFloat (`nf4`, `group_size=64`)** 2 MiB-aligned arena packing with a Turing-compatible (SM 7.5) **Triton W4A16 GEMV kernel** (auto-falling back to cuBLAS FP16 for prefill), plus `MAP_NORESERVE` virtual mapping for models larger than total Host RAM + Swap.

![v0.5.0 NF4 Quantized Streaming & 14B Overload Comparison](docs/assets/v050_quant4_comparison.png)

| Model | Dtype / Config | Layers (R+S) | Arena Size | Decode Speed | Eff. H2D | Hit Rate | Peak VRAM | MemAvail |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B-Instruct` | FP16 / `0` *(v0.3.2)* | `0R + 28S` | 12.15 GiB | 0.81 tok/s | 10.60 GB/s | 96.01% | — | — |
| `Qwen2.5-7B-Instruct` | FP16 / `auto` *(v0.3.2)* | `2R + 26S` | 12.15 GiB | 0.97 tok/s | 11.70 GB/s | 99.62% | — | — |
| `Qwen2.5-7B-Instruct` | **NF4 / `0`** | `0R + 28S` | **3.28 GiB** *(3.71×)* | **3.08 tok/s** *(3.80×)* | 10.67 GB/s | 99.92% | 2,462 MiB | 10,282 MiB |
| `Qwen2.5-7B-Instruct` | **NF4 / `auto`** | `16R + 12S` | **3.28 GiB** *(3.71×)* | **5.61 tok/s** *(5.79×)* | 8.34 GB/s | **100.00%** | 4,352 MiB | 12,309 MiB |
| `Qwen2.5-14B-Instruct` | FP16 / `0` *(Overload)* | `0R + 48S` | **24.66 GiB** *(1.64× RAM)* | 0.084 tok/s | 2.22 GB/s | **46.33%** | 4,046 MiB | **1,296 MiB** *(0 OOM)* |
| `Qwen2.5-14B-Instruct` | **NF4 / `0`** | `0R + 48S` | **6.56 GiB** *(3.75×)* | **1.52 tok/s** *(18.1×)* | **10.68 GB/s** | 99.97% | 3,412 MiB | 7,237 MiB |
| `Qwen2.5-14B-Instruct` | **NF4 / `auto`** | `7R + 41S` | **6.56 GiB** *(3.75×)* | **1.75 tok/s** *(20.8×)* | 10.47 GB/s | **100.00%** | 4,392 MiB | 7,794 MiB |

* **Near-Theoretical `CYCLIC_MIN` Efficiency:** Under 24.66 GiB FP16 overload on a 15 GiB host, the pool pinned `11.53 GiB` (46.77% of the arena) and achieved a **46.33%** hit rate while holding `MemAvail` at the 8% safety watermark (`1,296 MiB`) with zero OOM kills.
* **PCIe 3.0 Saturation + 20.8× Net Speedup:** Compressing 14B from 24.66 GiB to 6.56 GiB eliminates CoW re-pinning stalls (`54,202 → 0` demand pins) and saturates PCIe 3.0 at `10.68 GB/s`, lifting 14B decode from `0.084` to **`1.75 tok/s`**.

## Live OOM Survival & Automatic Recovery (`v0.3.3`)

Static CUDA pinned memory (`cudaHostAlloc` / PyTorch `pin_memory`) cannot be paged out by the OS; when another process suddenly demands host RAM, the system hits OOM-killer or freezes.

In our live contention benchmark (`Qwen2.5-7B-Instruct`, `cfg=auto`, 64 tokens, `sha256=0a9723be`), an external process allocated **5,524 MiB** of anonymous RAM mid-inference and held it for 18 seconds (static pinning would require **18,620 MiB > 15,905 MiB** Host RAM and OOM):

| Phase | Rolling Speed | Pinned Cache Range | Min Host `MemAvailable` | Outcome |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline** | 0.76 tok/s | 10,194 – 11,596 MiB | 2,612 MiB | Warmed up |
| **Contention (+5,524 MiB Hog)** | 0.43 tok/s | **6,862** – 11,594 MiB | **984 MiB** | **Yielded 4,734 MiB, 0 OOM** |
| **Recovery (Hog Released)** | **0.95 tok/s** | 8,088 – **11,596 MiB** | 2,286 MiB | **Auto-rebuilt full cache** |

## Equal-Watermark Pressure Ablation (`v0.3.3`)

To isolate the true performance impact of pressure-time background policies, we ran `Qwen2.5-7B-Instruct` (`cfg=0`, 24 tokens, bit-identical `sha256=5d421596`) in clean subprocesses under an identical strict watermark (`reclaim < 6,200 MiB / safe > 6,700 MiB`, capping pinned cache to ~6.8 GiB):

| Pressure Mode | Time | Speed | Hit Rate | `demand_pins` | `bg_swap` | `bg_fadvise` | `pinned_now` | `VmSwap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`disabled`** | **124.33 s** | **0.19 tok/s** | 53.81% | 69,217 | 0 | 0 | 6,922 MiB | 0 MiB |
| **`fadv_willneed`** | 124.63 s | 0.19 tok/s | 52.93% | 70,536 | 0 | 76,079 | 6,792 MiB | 0 MiB |
| **`swap_inplace`** | 130.91 s | 0.18 tok/s | **56.71%** | **64,873** | 4,747 | 0 | 6,894 MiB | 0 MiB |

### Controlled Ablation Takeaways

1. **8% Watermark Calibration Was the Primary Speedup Driver:** Under equal cache budgets, `disabled` (124.33 s) and `fadv_willneed` (124.63 s) perform virtually identically because `acquire_range()` already issues batched `POSIX_FADV_WILLNEED` on demand misses.
2. **Consumer GeForce CoW Pinning Is the True Miss Bottleneck:** On GTX 1660 Ti (`RO_Reg=NO-CoW_Fallback`), re-pinning costs ~1.41 ms/slab due to CoW page duplication and `cudaHostRegister` driver overhead rather than NVMe read latency.
3. **`swap_inplace` Hurts Throughput via Lock Contention:** Despite raising cache hit rate (+2.9%) and cutting 4,344 sync misses, background `cudaHostRegister`/`Unregister` slowed total runtime by **5.3%** (+6.58 s) due to `mm->mmap_lock` and NVIDIA driver lock contention.

## Qwen2.5-7B Progression (`v0.2 → v0.3.2`)

### Test Environment

* **GPU:** NVIDIA GeForce GTX 1660 Ti (SM 7.5, 5,762 MiB VRAM, 3 Copy Engines, `RO_Reg=NO-CoW_Fallback`)
* **Host RAM:** 15,905 MiB (calibrated watermarks: `reclaim < 1,272 MiB` / `safe > 1,784 MiB`)
* **Workload:** `Qwen/Qwen2.5-7B-Instruct` (FP16, 28 decoder layers, 32 generated tokens, bit-identical `sha256=d393f297`)

| Config / Version | Time | Speed | Eff. H2D BW | Hit Rate | `demand_pins` | `bg_prepins` | `pinned_now` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cfg=0` (0R+28S) — v0.2 (`LRU`)** | 383.12 s | 0.08 tok/s | 1.09 GB/s | 0.28% | 199,239 | 0 | 11,734 MiB |
| **`cfg=0` (0R+28S) — v0.3 (`CYCLIC_MIN`)** | 52.53 s | 0.61 tok/s | 7.95 GB/s | 90.65% | 18,688 | 0 | 11,400 MiB |
| **`cfg=0` (0R+28S) — v0.3.1 (`SWAP_INPLACE`)** | 71.68 s | 0.45 tok/s | 5.83 GB/s | 90.75% | 18,479 | 16,061 (`swap`) | 10,456 MiB |
| **`cfg=0` (0R+28S) — v0.3.2 (8% WM + `FADV`)** | **39.40 s** | **0.81 tok/s** | **10.60 GB/s** | **96.01%** | **7,968** | **0 (`fadv=8,463`)** | **12,046 MiB** |
| `cfg=auto` (2R+26S) — v0.2 (`LRU`) | 33.43 s | 0.96 tok/s | 11.60 GB/s | 99.56% | 814 | 0 | 11,596 MiB |
| `cfg=auto` (2R+26S) — v0.3 (`CYCLIC_MIN`) | 52.35 s | 0.61 tok/s | 7.41 GB/s | 90.81% | 17,056 | 0 | 10,572 MiB |
| `cfg=auto` (2R+26S) — v0.3.1 (`SWAP_INPLACE`) | 51.29 s | 0.62 tok/s | 7.56 GB/s | 94.91% | 9,449 | 9,057 (`swap`) | 10,554 MiB |
| **`cfg=auto` (2R+26S) — v0.3.2 (8% WM + `FADV`)** | **33.15 s** | **0.97 tok/s** | **11.70 GB/s** | **99.62%** | **696** | **991 (`fadv=413`)** | **11,532 MiB** |

* **9.72× Full-Streaming Speedup (`cfg=0`):** Cut latency from **383.12 s → 39.40 s** while holding `12,046 MiB` pinned (`MemAvail=1,300 MiB`, zero OOM).
* **PCIe 3.0 x16 Saturation (`cfg=auto`):** Achieved **11.70 GB/s** end-to-end effective streaming throughput (**0.97 tok/s**, **99.62%** hit rate).

## Quick Start

### 1. One-Command Install (`scikit-build-core`)

```bash
source .venv/bin/activate
pip install ".[llm,dev]"
```

### 2. Run C++ Core & Python Unit Tests

```bash
# C++/CUDA core unit tests (11 / 11 passing)
cmake -S . -B build -G Ninja
cmake --build build
./build/test_slab_pool

# Python API & C ABI tests
pytest -v tests/test_python_api.py
```

### 3. Reproduce Benchmarks & Charts

```bash
unset HF_HUB_ENABLE_HF_TRANSFER

# OOM Survival under +5.5 GiB external RAM spike
python scripts/bench_oom_survival.py \
  --model Qwen/Qwen2.5-7B-Instruct --resident-layers auto \
  --max-tokens 64 --baseline-sec 14 --hog-mb 5500 --hog-hold-sec 18 --hog-step-delay 0.10

# Equal-Watermark Pressure Mode Ablation
python scripts/bench_ablation_pressure.py \
  --model Qwen/Qwen2.5-7B-Instruct --resident-layers 0 \
  --reclaim-wm-mb 6200 --safe-wm-mb 6700 --max-tokens 24

# Regenerate charts
python scripts/plot_phase1_v033.py
python scripts/plot_benchmarks.py
```

### 4. Reproduce `v0.5.0` NF4 & 14B Benchmarks

```bash
# Qwen2.5-7B / 14B NF4 quantized streaming & 14B FP16 overload survival
PYTHONPATH=python python scripts/bench_quant4.py --model Qwen/Qwen2.5-7B-Instruct --dtype nf4 --resident-layers auto
PYTHONPATH=python python scripts/bench_quant4.py --model Qwen/Qwen2.5-14B-Instruct --dtype nf4 --resident-layers auto
PYTHONPATH=python python scripts/plot_v050_quant4.py
```

## Roadmap (`v0.6.0 → v1.0.0`)

| Version | Milestone | Key Deliverables |
| :---: | :--- | :--- |
| **`v0.6.0`** ✅ | **P0 · `WeightCodec` Plugin Interface** | Shipped `WeightCodec` / `LayerBinding` registry, FP32 NF4 pre-quantization staging, and zero-repack `AWQCodec` (GGUF deferred as optional plugin). |
| **`v0.7.0`** ✅ | **P1 · Generic `offload(nn.Module)`** | Trace-once Execution Unit scheduling replacing hardcoded decoder-layer discovery, extending elastic offload to VLMs and Diffusers (e.g., SDXL / FLUX). |
| **`v0.8.0`** ✅ | **Elastic KV Cache** | `ANONYMOUS_PERSISTENT` pool + lossless `MADV_PAGEOUT` offloading with a HuggingFace-compatible `ElasticKVCache` for 16K–32K contexts on 6 GiB VRAM. |
| **`v0.9.0`** ✅ | **P2 · MoE Expert Slab Cache, Fused NF4 & CUDA Graphs** | `lfu_decay` eviction, non-blocking `try_copy_to_device_if_pinned` fast path, 3-tier Split-Phase Fused NF4 (`34.16 tok/s` @ 1 GiB), hardware calibration, SM 7.5/8.x/9.x+ dispatch, and `CUDAGraphDecoder` (`101.40 tok/s`). |
| **`v0.9.1`** ✅ | **Generic MoE Loader, Shared-Expert Overlap & Fused AWQ** | Architecture-agnostic `load_elastic_moe(...)`, 4 KiB tight `.epmoe` packing, Shared-Expert × Tier-2 DMA overlap (`22.81 tok/s` on 14.3B `Qwen1.5-MoE` @ 6 GiB), and tuned fused AWQ kernels (`127.3 GB/s` on SM 7.5). |
| **`v1.0.0`** | **P3 · Ecosystem Integration & Serving** | One-line `diffusers` / `accelerate` hooks, cross-platform pressure fallback, and `elastic-pin serve` (OpenAI-compatible `/v1/chat/completions` + `/metrics`). |

## Documentation

* **Phase 1 (`v0.3.3`) OOM Survival & Controlled Ablation Report:** [`docs/v0.3.3_oom_and_ablation.md`](docs/v0.3.3_oom_and_ablation.md)
* **Detailed `v0.3.2` Benchmark Analysis:** [`docs/v0.3.2_benchmarks.md`](docs/v0.3.2_benchmarks.md)
* **Release History:** [`CHANGELOG.md`](CHANGELOG.md)