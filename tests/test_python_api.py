"""Python API & C ABI smoke tests for libelasticpin (v0.4.0).

GPU-dependent tests automatically skip when no CUDA device or compiled
libelasticpin.so is present (e.g., on CPU-only GitHub Actions runners).
"""

import dataclasses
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
    from elastic_pin._native import ElasticPinPool, HardwareInfo, PoolStats, detect_hardware

    try:
        hw = detect_hardware(0)
    except Exception as exc:
        pytest.skip(f"CUDA device or libelasticpin.so unavailable: {exc}")

    assert isinstance(hw, HardwareInfo)
    hw_dict = dataclasses.asdict(hw)
    assert any(isinstance(v, (int, float)) and v > 0 for v in hw_dict.values())

    # Create a tiny 4 MiB temporary backing file (2 slabs)
    backing = tmp_path / "ep_pytest_4mb.bin"
    backing.write_bytes(b"\x01" * (4 * 1024 * 1024))

    pool = ElasticPinPool(
        str(backing),
        device_id=0,
        min_pinned_slabs=1,
        enable_bg_daemon=False,
    )
    try:
        # Valid policy & pressure prepin mode transitions
        for pol in ("lru", "mru", "cyclic_min"):
            pool.set_eviction_policy(pol)
        for pmode in ("disabled", "fadv_willneed", "swap_inplace"):
            pool.set_pressure_prepin_mode(pmode)

        # Invalid inputs must raise cleanly
        with pytest.raises((ValueError, KeyError, RuntimeError)):
            pool.set_eviction_policy("invalid_policy")
        with pytest.raises((ValueError, KeyError, RuntimeError)):
            pool.set_pressure_prepin_mode("invalid_mode")

        # Exercise non-DMA control paths and verify telemetry struct
        assert isinstance(pool.poll_events(), int)
        assert isinstance(pool.reclaim_now(1), int)

        st = pool.stats()
        assert isinstance(st, PoolStats)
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


def test_lfu_decay_and_nonblocking_fast_path():
    import time

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")

    from elastic_pin import ElasticPinPool
    from elastic_pin._native import detect_hardware

    try:
        detect_hardware(0)
    except Exception as exc:
        pytest.skip(f"CUDA device or libelasticpin.so unavailable: {exc}")

    with ElasticPinPool.create_anonymous(
        num_slabs=8,
        persistent=False,
        eviction_policy="lfu_decay",
        reclaim_wm_mb=0.0,
        safe_wm_mb=0.0,
        min_pinned_slabs=0,
        enable_bg_daemon=True,
        pre_pin_all=False,
        prepin_pace_delay_us=0,
    ) as pool:
        dst = torch.empty(1024 * 1024, dtype=torch.uint8, device="cuda:0")
        hit0 = pool.try_copy_to_device_if_pinned(
            0, 1024 * 1024, dst.data_ptr(), prepin_on_miss=True
        )
        assert hit0 is False
        for _ in range(200):
            if pool.stats().pinned_slabs >= 1:
                break
            time.sleep(0.005)
        hit1 = pool.try_copy_to_device_if_pinned(
            0, 1024 * 1024, dst.data_ptr(), prepin_on_miss=False
        )
        torch.cuda.synchronize()
        st = pool.stats()
        assert hit1 is True
        assert st.fast_path_hits == 1
        assert st.fast_path_misses == 1
        assert st.demand_pins == 0
