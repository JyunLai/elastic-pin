# libelasticpin

**Elastic, PSI-Aware CUDA Pinned Memory Slab Pool for Consumer-GPU LLM Offloading**

`libelasticpin` is a portable C++/CUDA library and Python/PyTorch offloading engine designed to maximize PCIe DMA throughput when running Large Language Models (LLMs) that exceed consumer GPU VRAM (e.g., 6 GB GTX 1660 Ti) under tight host RAM budgets (e.g., 16 GB).

By combining **2 MiB Transparent Hugepage (THP) slabs**, **Linux PSI-driven elastic reclamation**, **Belady-approximate `CYCLIC_MIN` eviction**, and **zero-lock `POSIX_FADV_WILLNEED` pressure readahead**, `libelasticpin` keeps PCIe H2D pipelines saturated without triggering OOM thrashing or kernel lock contention.

---

## Key Features

- **Elastic 2 MiB THP Slab Pool:** Reserves a contiguous virtual arena with `MADV_HUGEPAGE` and dynamically transitions slabs between `RECLAIMED`, `SOFT_PINNED`, and `ACTIVE_DMA` states.
- **DMA-Safe Coalesced Leases (`SlabRangeLease`):** Protects in-flight GPU transfers via a single pooled `cudaEvent_t` per layer range, guaranteeing zero premature unpinning during asynchronous H2D copies.
- **Belady-Approximate `CYCLIC_MIN` Eviction:** Eliminates LRU cyclic thrashing during sequential LLM layer scans by evicting the farthest-in-future slabs in $O(1)$ amortized time.
- **Zero-Lock Pressure Readahead (`PressurePrepinMode::FADV_WILLNEED`, default):** Under memory pressure, background workers avoid `cudaHostRegister` / `madvise(MADV_DONTNEED)` (preventing `mm->mmap_lock` and NVIDIA driver lock contention) and instead issue coalesced `POSIX_FADV_WILLNEED` hints (2-layer lookahead) to overlap NVMe I/O behind GPU compute.
- **Calibrated Adaptive Watermarks:** Automatically detects GPU/Host hardware and sets `reclaim_watermark = clamp(8% * HostRAM, 1024, 2048)` MiB with a `+512 MiB` hysteresis band alongside Linux PSI stall monitoring.
- **Portable C ABI & PyTorch Engine:** Clean C API (`include/elastic_pin/c_api.h`) with zero-copy ctypes bindings and a drop-in HuggingFace LLM streaming engine (`ElasticModelEngine`).

---

## v0.3.2 Highlights & Qwen2.5-7B Benchmarks

![Qwen2.5-7B Progression](docs/assets/v032_qwen7b_progression.png)

### Test Environment

- **GPU:** NVIDIA GeForce GTX 1660 Ti (SM 7.5, 5,762 MiB VRAM, 3 Copy Engines, `RO_Reg=NO-CoW_Fallback`)
- **Host RAM:** 15,905 MiB (calibrated watermarks: `reclaim < 1,272 MiB` / `safe > 1,784 MiB`)
- **Workload:** `Qwen/Qwen2.5-7B-Instruct` (FP16, 28 decoder layers, 32 generated tokens)
- **Correctness:** All configurations verified bit-identical (`sha256=d393f297`)

### Performance Progression (`v0.2 → v0.3.2`)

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

### Key Findings

1. **9.72× Full-Streaming Speedup (`cfg=0`):** Cut latency from **383.12 s → 39.40 s** while holding `12,046 MiB` pinned (`MemAvail=1,300 MiB`, zero OOM).
2. **Zero-Lock Readahead Beats In-Place Swap:** Moving pressure-time background work from `cudaHostRegister` / `madvise` (`v0.3.1`) to pure `POSIX_FADV_WILLNEED` (`v0.3.2`) eliminated kernel `mmap_lock` and driver lock contention.
3. **PCIe 3.0 x16 Saturation (`cfg=auto`):** Achieved **11.70 GB/s** end-to-end effective streaming throughput (**0.97 tok/s**, **99.62%** hit rate).

---

## Quick Start

### 1. Build C++/CUDA Core & Run Unit Tests

```bash
cmake -S . -B build -G Ninja
cmake --build build
./build/test_slab_pool
```

All **11 / 11** portable core unit tests verify THP pre-pinning, `ACTIVE_DMA` reclamation immunity, async `cudaEvent` roundtrips, critical-path acquire latency (`~1.4 us` pre-pinned hit vs `~280 us` cold), `FILE_BACKED_READONLY` & `ANONYMOUS_PERSISTENT` integrity, coalesced `SlabRangeLease`, `CYCLIC_MIN` vs `LRU` (75% vs 0% hit rate), 1-for-1 `SWAP_INPLACE`, and zero-lock `FADV_WILLNEED`.

### 2. Install Python Package

```bash
source .venv/bin/activate
pip install --no-build-isolation --no-deps -e .
```

### 3. Run LLM Offloading Benchmarks & Regenerate Charts

```bash
unset HF_HUB_ENABLE_HF_TRANSFER

# Full Streaming (0 resident + 28 streamed layers)
python scripts/bench_llm_offload.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --resident-layers 0 \
  --backend elastic_pin \
  --policy cyclic_min \
  --max-tokens 32 \
  --csv results/m4_llm_qwen2.5-7b_v032.csv

# Hybrid Auto (2 resident + 26 streamed layers)
python scripts/bench_llm_offload.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --resident-layers auto \
  --backend elastic_pin \
  --policy cyclic_min \
  --max-tokens 32 \
  --csv results/m4_llm_qwen2.5-7b_v032.csv \
  --append

# Regenerate README benchmark figures from results/*.csv
python scripts/plot_benchmarks.py
```

---

## Documentation

- **Detailed v0.3.2 Benchmark Analysis:** [`docs/v0.3.2_benchmarks.md`](docs/v0.3.2_benchmarks.md)
- **Release History:** [`CHANGELOG.md`](CHANGELOG.md)