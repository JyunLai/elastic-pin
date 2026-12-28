# Changelog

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
