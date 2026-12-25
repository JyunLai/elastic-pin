# elastic-pin

**A Lease-Based Elastic Pinned Host Memory Manager for Multi-Model LLM Offloading**

[![Status](https://img.shields.io/badge/status-Milestone%201%20Complete-brightgreen)](#roadmap)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20CUDA-blue)](#testbed-configuration)
[![Language](https://img.shields.io/badge/language-C%2B%2B20%20%7C%20CUDA-orange)](#quick-start-reproduce-milestone-1)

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

---

### Finding 1: Pageable Memory Collapses Full-Duplex PCIe Bandwidth by 2.69×

While single-direction H2D/D2H bandwidth drops by ~35% on pageable buffers, **simultaneous bidirectional transfer (loading Model B weights while offloading Model A KV cache) degrades by 2.69×** (8.19 GB/s vs. 22.02 GB/s). Because `cudaMemcpyAsync` on pageable host memory falls back to host-side staging, independent H2D and D2H CUDA streams are serialized and fail to exploit PCIe 3.0 x16 full-duplex hardware.

| Mode (256 MiB Buffer) | H2D (GB/s) | D2H (GB/s) | Simultaneous BiDir Sum (GB/s) |
| :--- | :---: | :---: | :---: |
| Pageable (`malloc`) | 8.45 | 7.98 | 8.19 |
| **Pinned (`cudaHostAlloc`)** | **12.51 (1.48×)** | **13.14 (1.65×)** | **22.02 (2.69×)** |

![PCIe Bandwidth Comparison](results/plots/01_bandwidth_comparison.png)

---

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

---

### Finding 3: Elastic 2 MB Reclamation Unlocks 100% Coexistence at ~95% Pinned Speed

To evaluate memory contention safely, an 8,256 MiB host cache pool continuously streams a 512 MiB hot working set over PCIe H2D while a competing process requests 8,832 MiB between `t = 4s` and `t = 16s` (with a 1,024 MiB safety floor to avoid hanging headless SSH):

| Mode | Competing Neighbor Memory Obtained | Min System `MemAvailable` | Avg Hot-Set H2D |
| :--- | :---: | :---: | :---: |
| `static_pinned` | 5,376 / 8,832 MiB (60.9% — starved) | 894 MiB | 12.52 GB/s |
| `pageable` | 5,376 / 8,832 MiB (60.9% — dirty anon pages stuck) | 981 MiB | 8.20 GB/s |
| **`reclaimable` (2 MB THP Prototype)** | **8,832 / 8,832 MiB (100.0%)** | **3,089 MiB** | **11.88 GB/s (95% of pinned, 1.45× of pageable)** |

> **Why Milestone 2 Needs Async Background Reclamation:** In the bottom panel below, the green curve (`reclaimable`) shows brief throughput dips to ~7–9 GB/s around `t = 6–10s` and `t = 16–17.5s`. This occurs because the Milestone 1 prototype runs `yield_slab_2m` and `repin_slab_2m` synchronously on the main DMA thread. Moving reclamation and pre-pinning into an asynchronous Linux PSI (`epoll`) background thread in Milestone 2 will eliminate these stalls completely.

![Memory Contention Timeline](results/plots/04_pressure_timeline.png)

---

## Roadmap

- [x] **Milestone 1: Hardware Characterization & Motivation Suite**
  - [x] Pageable vs. Pinned H2D / D2H / Bidirectional PCIe benchmarks
  - [x] Chunk-size sweep & 2 MB THP (`MADV_HUGEPAGE`) pinning latency + retention verification
  - [x] Competing-neighbor memory contention timeline & automated plotting pipeline
- [ ] **Milestone 2: `libelasticpin` Core C++20 Library**
  - [ ] 2 MB THP slab allocator with `Active-DMA` / `Soft-Pinned` / `Reclaimed` state machine
  - [ ] Non-blocking `cudaEvent` lease tracking & dual H2D/D2H async DMA streams
  - [ ] Background reclamation daemon driven by Linux PSI (`/proc/pressure/memory` via `epoll`)
  - [ ] Sliding-window background pre-pinning to hide `cudaHostRegister` latency off the critical path
- [ ] **Milestone 3: Multi-Model Demo & Profiling**
  - [ ] `pybind11` Python bindings (or standalone `io_uring` + `.safetensors` + cuBLAS streamer)
  - [ ] Multi-model switching under memory contention + NVIDIA Nsight Systems (`nsys`) timeline captures

---

## Quick Start: Reproduce Milestone 1

### Prerequisites
* Linux kernel with THP (`madvise`) and PSI (`/proc/pressure/memory`) enabled
* NVIDIA GPU + CUDA Toolkit (`nvcc`), CMake >= 3.24, Ninja, GCC (C++20), `python3-matplotlib`
* Unlimited `memlock` (`ulimit -l` should print `unlimited` so large pinned pools can be allocated)

### Build, Run & Plot
```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/elastic-pin.git
cd elastic-pin

# Run all Milestone 1 benchmarks (safe floor enabled by default) and generate plots
./scripts/run_m1_benchmarks.sh
```

Generated CSVs and 180 DPI charts are written to `results/` and `results/plots/`.

> *(Optional)* To observe an actual Linux OOM kill (`SIGKILL`) on the competing neighbor process (which sets its own `oom_score_adj = +1000` to protect SSH), run `./scripts/run_m1_benchmarks.sh --real-oom`.