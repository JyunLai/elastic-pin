"""Python API & C ABI smoke tests for libelasticpin (v0.4.0).

GPU-dependent tests automatically skip when no CUDA device or compiled
libelasticpin.so is present (e.g., on CPU-only GitHub Actions runners).
"""

import importlib
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent


def test_package_version_and_imports():
    import elastic_pin

    assert hasattr(elastic_pin, "__version__")
    assert elastic_pin.__version__.startswith("0.")
    assert importlib.import_module("elastic_pin._native") is not None


def test_core_headers_and_sources_present():
    required = [
        ROOT / "CMakeLists.txt",
        ROOT / "pyproject.toml",
        ROOT / "include" / "elastic_pin" / "types.hpp",
        ROOT / "include" / "elastic_pin" / "slab_pool.hpp",
        ROOT / "include" / "elastic_pin" / "c_api.h",
        ROOT / "src" / "slab_pool.cpp",
        ROOT / "src" / "c_api.cpp",
        ROOT / "tests" / "test_slab_pool.cu",
    ]
    for path in required:
        assert path.exists(), f"Missing required project file: {path}"


def test_native_hardware_detection_and_policy_validation(tmp_path):
    try:
        from elastic_pin._native import NativeElasticPinPool, detect_hardware
    except Exception as exc:
        pytest.skip(f"Native library unavailable in this environment: {exc}")

    try:
        hw = detect_hardware(0)
    except Exception as exc:
        pytest.skip(f"CUDA device unavailable in this environment: {exc}")

    assert hw.host_ram_total_mb > 0
    assert hw.vram_total_mb > 0

    # Create a tiny 4 MiB temporary backing file (2 slabs)
    backing = tmp_path / "ep_pytest_4mb.bin"
    backing.write_bytes(b"\x01" * (4 * 1024 * 1024))

    pool = NativeElasticPinPool.create_file_backed(str(backing), device_id=0)
    try:
        assert pool.slab_size_bytes == 2 * 1024 * 1024
        assert pool.num_slabs == 2

        # Valid policy & pressure prepin mode transitions
        for pol in ("lru", "mru", "cyclic_min"):
            pool.set_eviction_policy(pol)
        for pmode in ("disabled", "fadv_willneed", "swap_inplace"):
            pool.set_pressure_prepin_mode(pmode)

        # Invalid inputs must raise ValueError cleanly
        with pytest.raises(ValueError):
            pool.set_eviction_policy("invalid_policy")
        with pytest.raises(ValueError):
            pool.set_pressure_prepin_mode("invalid_mode")

        # Stats struct exposes all v0.3.2+ telemetry fields
        st = pool.stats()
        for field in (
            "cache_hits",
            "demand_pins",
            "bg_prepins",
            "bg_swap_prepins",
            "bg_fadvise_slabs",
            "bg_reclaims",
            "dma_leases",
            "pinned_slabs",
        ):
            assert hasattr(st, field), f"PoolStats missing field: {field}"
    finally:
        pool.close()
