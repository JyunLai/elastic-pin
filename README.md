# elastic-pin

**A Lease-Based Elastic Pinned Host Memory Manager for Multi-Model LLM Offloading**

[![Status](https://img.shields.io/badge/status-Milestone%202%20Complete-brightgreen)](#roadmap)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20CUDA-blue)](#testbed-configuration)
[![Language](https://img.shields.io/badge/language-C%2B%2B20%20%7C%20CUDA-orange)](#quick-start)

---

## Motivation: The Pinning Dilemma

In three-tier LLM offloading (**GPU VRAM ↔ Host RAM ↔ NVMe SSD**), Host RAM acts as the GPU's L2 cache. Under multi-model and multi-tenant workloads on memory-constrained servers, Linux and CUDA force an awkward trade-off:

* **Static Pinned Memory (`cudaHostAlloc` + `O_DIRECT`):** Delivers full PCIe DMA throughput, but locks physical pages (`FOLL_PIN`) permanently out of the OS kernel's reach. Idle models cannot yield RAM back to competing processes, causing starvation or OOM kills.
* **Pageable Memory (`malloc` / `mmap`):** Managed elastically by Linux, but forces the CUDA driver to perform synchronous CPU staging copies on every `cudaMemcpyAsync`—destroying async overlap, amplifying Host DRAM traffic, and collapsing bidirectional PCIe bandwidth.
* **Naive Dynamic Pinning (`cudaHostRegister` on demand):** Avoids static locking, but pays tens to hundreds of microseconds of kernel/IOMMU page-table overhead on every transfer—slowing down the critical path if chunk granularity is too small or unamortized.

**`elastic-pin`** bridges this gap in pure user-space (C++20 + CUDA + Linux THP / PSI) using a **2 MB slab pool** with lease-based states (`Active-DMA` → `Soft-Pinned` → `Reclaimed`): hot tensors stay pinned for zero-copy reuse, while cold slabs yield physical memory instantly via `MADV_DONTNEED` (zero NVMe swap amplification) when Linux reports memory pressure.

---

## Milestone 1: Hardware Characterization & Motivation Study

Before implementing the core library, Milestone 1 establishes bare-metal microbenchmarks on a consumer Linux homelab to quantify all three legs of the Pinning Dilemma.

### Testbed Configuration

| Component | Specification |
| :--- | :--- |
| **CPU / Motherboard** | Intel Core i5-10400F (6C/12T) / ASUS ROG STRIX B460-G (PCIe 3.0) |
| **Host RAM** | 16 GB DDR4 Dual-Channel (2×8 GB @ 2133 MT/s) |
| **GPU** | NVIDIA GeForce GTX 1660 Ti (6 GB GDDR6, Turing `sm_75`, PCIe 3.0 x16, **3 Async Copy Engines**) |
| **Storage** | WD PC SN5000S 512 GB NVMe SSD (PCIe 3.0 x4, DRAM-less; `fio` 2 MB `io_uring` seq read: **3.54 GB/s**) |
| **OS / Driver / CUDA** | Ubuntu Server 24.04 LTS, `nvidia-open` 620.70.10, CUDA 13.5 (`nvcc` 13.5.79), GCC 13.3.0 |
| **Linux THP Policy** | `enabled: [madvise]`, `defrag: [madvise]` |

### Finding 1: Pageable Memory Collapses Full-Duplex PCIe Bandwidth by 2.69×

While single-direction H2D/D2H bandwidth drops by ~35% on pageable buffers, **simultaneous bidirectional transfer (loading Model B weights while offloading Model A KV cache) degrades by 2.69×** (8.19 GB/s vs. 22.02 GB/s). Because `cudaMemcpyAsync` on pageable host memory falls back to host-side staging, independent H2D and D2H CUDA streams are serialized and fail to exploit PCIe 3.0 x16 full-duplex hardware.

| Mode (256 MiB Buffer) | H2D (GB/s) | D2H (GB/s) | Simultaneous BiDir Sum (GB/s) |
| :--- | :---: | :---: | :---: |
| Pageable (`malloc`) | 8.45 | 7.98 | 8.19 |
| **Pinned (`cudaHostAlloc`)** | **12.51 (1.48×)** | **13.14 (1.65×)** | **22.02 (2.69×)** |

![PCIe Bandwidth Comparison](results/plots/01_bandwidth_comparison.png)

### Finding 2: 2 MB THP (`MADV_HUGEPAGE`) Cuts Pinning Overhead by Up to 2.44× Without Page Splitting

Sweeping `cudaHostRegister` / `cudaHostUnregister` latency across chunk sizes shows a ~55 µs fixed kernel/driver entry cost plus linear page-table walk overhead:

* Below **2 MB**, effective pinning throughput falls behind PCIe 3.0 H2D bandwidth (0.05 GB/s at 4 KB; 4.97 GB/s at 512 KB)—making fine-grained dynamic pinning CPU-bound.
* Enabling **2 MB Transparent Hugepages (`MADV_HUGEPAGE`)** cuts linear page-walk cost from ~27.8 µs/MB to ~10.9 µs/MB (**1.39× faster at 2 MB, 2.44× faster at 64 MB**).
* Reading `/proc/self/smaps_rollup` before and after `cudaHostRegister` confirms **100% → 100% THP retention** under Ubuntu 24.04 + `nvidia-open` 620.70 (the driver does not split 2 MB hugepages back into 4 KB pages).
* A **2 MB slab** achieves **19.40 GB/s** effective pinning throughput and a **30.5 µs** median unregister latency—fast enough for responsive background reclamation.

| Chunk | 4 KB `Reg P50` | 2 MB THP `Reg P50` | Speedup | 2 MB THP `Unreg P50` | Effective Rate (4 KB → THP) | THP Retention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2 MB** | 107.5 µs | **77.6 µs** | **1.39×** | 30.5 µs | 14.49 → **19.40 GB/s** | 100% → 100% |
| **4 MB** | 159.1 µs | **99.8 µs** | **1.59×** | 33.0 µs | 20.43 → **31.58 GB/s** | 100% → 100% |
| **8 MB** | 268.8 µs | **150.5 µs** | **1.79×** | 39.9 µs | 25.15 → **44.05 GB/s** | 100% → 100% |
| **16 MB** | 491.9 µs | **245.3 µs** | **2.01×** | 51.0 µs | 28.18 → **56.62 GB/s** | 100% → 100% |
| **64 MB** | 1830.8 µs | **751.5 µs** | **2.44×** | 120.6 µs | 30.82 → **76.95 GB/s** | 100% → 100% |

![Register Latency Sweep](results/plots/02_register_latency_sweep.png)
![Hugepage Comparison](results/plots/03_hugepage_comparison.png)

### Finding 3: Synchronous Reclamation Unlocks Coexistence, but Stalls Live DMA

In our initial Milestone 1 contention prototype, shedding cold 2 MB slabs synchronously on the main DMA thread allowed a competing neighbor to claim 100% of its requested memory, but introduced severe throughput dips (down to **4.63 GB/s**) and **42.9 ms** tail stalls during reclamation and re-pinning—motivating the asynchronous architecture of Milestone 2.

![Milestone 1 Memory Contention Timeline](results/plots/04_pressure_timeline.png)

---

## Milestone 2: `libelasticpin` Core C++20 Library

`libelasticpin` moves all heavy kernel/driver operations (`cudaHostRegister`, `cudaHostUnregister`, `MADV_DONTNEED`) completely off the inference critical path using a lock-decoupled 5-state machine:

```text
                acquire() (hit: 1.3 us)
  [RECLAIMED] ◄──────────────────────────► [SOFT_PINNED] ◄───► [ACTIVE_DMA]
       │  ▲     reclaim_thread (outside       ▲  (LRU list)     (active_leases > 0
       │  │     mutex: Unreg + MADV_DONTNEED) │                  or pending cudaEvent;
       ▼  │                                   │                  immune to reclaim)
   [PINNING] ──► (paced prepin_thread) ───────┘
```

### Key Architectural Mechanisms
* **Single Contiguous 2 MB THP Arena:** Reserves one 2 MB-aligned virtual region via `mmap` + `MADV_HUGEPAGE` (verified 64.0 / 64.0 MiB `AnonHugePages` retention in unit tests), keeping kernel VMA count at 1.
* **Non-Blocking `cudaEvent` Lease Tracking:** `SlabLease::release_on_stream(stream)` records a reusable non-timing `cudaEvent_t` and returns immediately; the slab stays `ACTIVE_DMA` (immune to reclamation) until the GPU finishes the transfer.
* **Linux PSI Monitor with Hysteresis:** Uses native `EPOLLPRI` on `/proc/pressure/memory` when permitted (`CAP_SYS_RESOURCE` or delegated cgroup v2), with automatic 20 ms fallback polling of PSI `total=` deltas and `MemAvailable`.
* **Paced Background Pre-Pinning:** Hides cold demand-pin latency (**261.6 µs → 1.3 µs, 208.1× faster**) while burst-pacing recovery (2 slabs / 1 ms) to prevent Linux `mmap_lock` and NVIDIA driver lock contention against live DMA.

### 4-Way Contention Benchmark (8,064 MiB Pool vs. 8,576 MiB Competing Neighbor)

| Mode | Neighbor Memory Obtained | Min `MemAvailable` | H2D Avg / Min (GB/s) | 64 MiB Batch Latency (P50 / P99 / Max) |
| :--- | :---: | :---: | :---: | :---: |
| `static_pinned` | 5,248 / 8,576 MiB (61.2% — starved) | 900 MiB | **12.52 / 12.27** | **5.34 / 5.63 / 6.16 ms** |
| `pageable` | 5,376 / 8,576 MiB (62.7% — stuck) | 1,003 MiB | 8.18 / 7.58 | 8.04 / 10.00 / 10.60 ms |
| `reclaimable` (M1 Sync) | **8,576 / 8,576 MiB (100%)** | **3,074 MiB** | 11.93 / 4.63 | 5.39 / 11.23 / 42.87 ms |
| **`elastic_pin` (M2 `libelasticpin`)** | **8,576 / 8,576 MiB (100%)** | **3,037 MiB** | **12.27 / 11.70** | **5.38 / 7.05 / 8.10 ms** |

* **5.29× Lower Worst-Case Stall:** Cuts peak 64 MiB DMA batch latency from **42.87 ms** (M1 sync) down to **8.10 ms**—beating even `pageable` (10.60 ms).
* **98.0% of Static Pinned Throughput + 100% Coexistence:** Sustains **12.27 GB/s** average (**11.70 GB/s** minimum, 2.53× higher floor than M1) with **128,704 cache hits / 0 demand pins** and exact slab accounting (`init_pins=4032`, `bg_reclaims=2688`, `bg_prepins=2688`).

![Milestone 2 Contention Timeline](results/plots/05_m2_pressure_timeline.png)
![Milestone 2 Stall Jitter Comparison](results/plots/06_m2_stall_jitter.png)

---

## Roadmap

- [x] **Milestone 1: Hardware Characterization & Motivation Suite**
  - [x] Pageable vs. Pinned H2D / D2H / Bidirectional PCIe benchmarks
  - [x] Chunk-size sweep & 2 MB THP (`MADV_HUGEPAGE`) pinning latency + retention verification
  - [x] Competing-neighbor memory contention timeline & automated plotting pipeline
- [x] **Milestone 2: `libelasticpin` Core C++20 Library**
  - [x] 2 MB THP contiguous slab allocator with 5-state machine (`RECLAIMED` / `PINNING` / `SOFT_PINNED` / `ACTIVE_DMA` / `RECLAIMING`)
  - [x] Non-blocking `cudaEvent` lease tracking & dual H2D/D2H async DMA streams
  - [x] Background reclamation daemon driven by Linux PSI (`EPOLLPRI` + fallback polling)
  - [x] Paced background pre-pinning to eliminate `mmap_lock` / driver contention
- [ ] **Milestone 3: Multi-Model Demo & Profiling**
  - [ ] `pybind11` Python bindings (or standalone `io_uring` + `.safetensors` + cuBLAS streamer)
  - [ ] Multi-model switching under memory contention + NVIDIA Nsight Systems (`nsys`) timeline captures

---

## Quick Start

### Prerequisites
* Linux kernel with THP (`madvise`) and PSI (`/proc/pressure/memory`) enabled
* NVIDIA GPU + CUDA Toolkit (`nvcc`), CMake >= 3.24, Ninja, GCC (C++20), `python3-matplotlib`
* Unlimited `memlock` (`ulimit -l` should print `unlimited`)

### Build, Test & Benchmark
```bash
git clone https://github.com/JyunLai/elastic-pin.git
cd elastic-pin

# 1. Build libelasticpin, unit tests, and benchmarks
cmake -B build -G Ninja && cmake --build build

# 2. Run Milestone 2 core unit tests (THP retention, ACTIVE_DMA safety, cudaEvent roundtrip, pre-pin speedup)
./build/test_slab_pool

# 3. Reproduce Milestone 1 & Milestone 2 benchmarks and regenerate all plots
./scripts/run_m1_benchmarks.sh
./scripts/run_m2_benchmarks.sh
```

Generated CSVs and 180 DPI charts are written to `results/` and `results/plots/`.