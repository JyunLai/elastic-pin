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

## Documentation

* **Phase 1 (`v0.3.3`) OOM Survival & Controlled Ablation Report:** [`docs/v0.3.3_oom_and_ablation.md`](docs/v0.3.3_oom_and_ablation.md)
* **Detailed `v0.3.2` Benchmark Analysis:** [`docs/v0.3.2_benchmarks.md`](docs/v0.3.2_benchmarks.md)
* **Release History:** [`CHANGELOG.md`](CHANGELOG.md)