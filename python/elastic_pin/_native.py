import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _find_library_path() -> str:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "_lib" / "libelasticpin.so",
        here.parent.parent / "build" / "libelasticpin.so",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return "libelasticpin.so"


class _EpHardwareInfo(ctypes.Structure):
    _fields_ = [
        ("device_id", ctypes.c_int32),
        ("gpu_name", ctypes.c_char * 128),
        ("compute_major", ctypes.c_int32),
        ("compute_minor", ctypes.c_int32),
        ("async_engine_count", ctypes.c_int32),
        ("host_register_readonly_supported", ctypes.c_int32),
        ("vram_total_mb", ctypes.c_double),
        ("vram_free_mb", ctypes.c_double),
        ("host_ram_total_mb", ctypes.c_double),
        ("host_ram_avail_mb", ctypes.c_double),
        ("host_swap_total_mb", ctypes.c_double),
        ("cpu_threads", ctypes.c_uint32),
    ]


class _EpPoolStats(ctypes.Structure):
    _fields_ = [
        ("cache_hits", ctypes.c_uint64),
        ("demand_pins", ctypes.c_uint64),
        ("init_pins", ctypes.c_uint64),
        ("bg_prepins", ctypes.c_uint64),
        ("bg_swap_prepins", ctypes.c_uint64),
        ("bg_fadvise_slabs", ctypes.c_uint64),
        ("bg_reclaims", ctypes.c_uint64),
        ("dma_leases", ctypes.c_uint64),
        ("psi_wakeups", ctypes.c_uint64),
        ("fast_path_hits", ctypes.c_uint64),
        ("fast_path_misses", ctypes.c_uint64),
        ("pinned_slabs", ctypes.c_size_t),
        ("active_dma_slabs", ctypes.c_size_t),
        ("reclaimed_slabs", ctypes.c_size_t),
        ("psi_epoll_active", ctypes.c_int32),
    ]


@dataclass
class HardwareInfo:
    device_id: int
    gpu_name: str
    compute_major: int
    compute_minor: int
    async_engine_count: int
    host_register_readonly_supported: bool
    vram_total_mb: float
    vram_free_mb: float
    host_ram_total_mb: float
    host_ram_avail_mb: float
    host_swap_total_mb: float
    cpu_threads: int

    @property
    def supports_bf16(self) -> bool:
        return self.compute_major >= 8


@dataclass
class PoolStats:
    cache_hits: int
    demand_pins: int
    init_pins: int
    bg_prepins: int
    bg_swap_prepins: int
    bg_fadvise_slabs: int
    bg_reclaims: int
    dma_leases: int
    psi_wakeups: int
    fast_path_hits: int
    fast_path_misses: int
    pinned_slabs: int
    active_dma_slabs: int
    reclaimed_slabs: int
    psi_epoll_active: bool


_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    lib_path = _find_library_path()
    lib = ctypes.CDLL(lib_path)

    lib.ep_detect_hardware.argtypes = [
        ctypes.c_int32, ctypes.POINTER(_EpHardwareInfo), ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.ep_detect_hardware.restype = ctypes.c_int

    lib.ep_pool_create_file_backed.argtypes = [
        ctypes.c_char_p, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        ctypes.c_size_t, ctypes.c_int32, ctypes.c_size_t, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.ep_pool_create_file_backed.restype = ctypes.c_int

    lib.ep_pool_create_anonymous.argtypes = [
        ctypes.c_size_t, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        ctypes.c_size_t, ctypes.c_int32, ctypes.c_int32, ctypes.c_size_t, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.ep_pool_create_anonymous.restype = ctypes.c_int

    lib.ep_pool_set_eviction_policy.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.ep_pool_set_eviction_policy.restype = ctypes.c_int

    lib.ep_pool_set_pressure_prepin_mode.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.ep_pool_set_pressure_prepin_mode.restype = ctypes.c_int

    lib.ep_pool_destroy.argtypes = [ctypes.c_void_p]
    lib.ep_pool_destroy.restype = None

    lib.ep_slab_size_bytes.argtypes = []
    lib.ep_slab_size_bytes.restype = ctypes.c_size_t

    lib.ep_pool_num_slabs.argtypes = [ctypes.c_void_p]
    lib.ep_pool_num_slabs.restype = ctypes.c_size_t

    lib.ep_pool_total_bytes.argtypes = [ctypes.c_void_p]
    lib.ep_pool_total_bytes.restype = ctypes.c_size_t

    lib.ep_pool_using_readonly_reg.argtypes = [ctypes.c_void_p]
    lib.ep_pool_using_readonly_reg.restype = ctypes.c_int32

    lib.ep_pool_h2d_stream.argtypes = [ctypes.c_void_p]
    lib.ep_pool_h2d_stream.restype = ctypes.c_uint64

    lib.ep_pool_d2h_stream.argtypes = [ctypes.c_void_p]
    lib.ep_pool_d2h_stream.restype = ctypes.c_uint64

    lib.ep_pool_host_base_ptr.argtypes = [ctypes.c_void_p]
    lib.ep_pool_host_base_ptr.restype = ctypes.c_uint64

    lib.ep_pool_try_acquire_host_range.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.ep_pool_try_acquire_host_range.restype = ctypes.c_int

    lib.ep_pool_release_host_range.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.ep_pool_release_host_range.restype = ctypes.c_int

    lib.ep_pool_prepin_range_async.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.ep_pool_prepin_range_async.restype = ctypes.c_int

    lib.ep_pool_copy_to_device_async.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.ep_pool_copy_to_device_async.restype = ctypes.c_int

    lib.ep_pool_try_copy_to_device_if_pinned.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.ep_pool_try_copy_to_device_if_pinned.restype = ctypes.c_int

    lib.ep_pool_copy_from_device_async.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.ep_pool_copy_from_device_async.restype = ctypes.c_int

    lib.ep_pool_poll_events.argtypes = [ctypes.c_void_p]
    lib.ep_pool_poll_events.restype = ctypes.c_size_t

    lib.ep_pool_reclaim_now.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ep_pool_reclaim_now.restype = ctypes.c_size_t

    lib.ep_pool_get_stats.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_EpPoolStats), ctypes.c_char_p, ctypes.c_size_t
    ]
    lib.ep_pool_get_stats.restype = ctypes.c_int

    lib.ep_sync_stream.argtypes = [ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t]
    lib.ep_sync_stream.restype = ctypes.c_int

    _LIB = lib
    return lib


def detect_hardware(device_id: int = 0) -> HardwareInfo:
    lib = _get_lib()
    raw = _EpHardwareInfo()
    err = ctypes.create_string_buffer(512)
    rc = lib.ep_detect_hardware(device_id, ctypes.byref(raw), err, len(err))
    if rc != 0:
        raise RuntimeError(f"ep_detect_hardware failed: {err.value.decode()}")
    return HardwareInfo(
        device_id=raw.device_id,
        gpu_name=raw.gpu_name.decode("utf-8", errors="replace"),
        compute_major=raw.compute_major,
        compute_minor=raw.compute_minor,
        async_engine_count=raw.async_engine_count,
        host_register_readonly_supported=bool(raw.host_register_readonly_supported),
        vram_total_mb=raw.vram_total_mb,
        vram_free_mb=raw.vram_free_mb,
        host_ram_total_mb=raw.host_ram_total_mb,
        host_ram_avail_mb=raw.host_ram_avail_mb,
        host_swap_total_mb=raw.host_swap_total_mb,
        cpu_threads=raw.cpu_threads,
    )


class ElasticPinPool:
    def __init__(
        self,
        file_path: str,
        device_id: int = 0,
        reclaim_wm_mb: float = -1.0,
        safe_wm_mb: float = -1.0,
        min_pinned_slabs: int = 32,
        enable_bg_daemon: bool = True,
        prepin_pace_burst: int = 2,
        prepin_pace_delay_us: int = 1000,
        eviction_policy: str = "cyclic_min",
    ):
        self._lib = _get_lib()
        self._handle = ctypes.c_void_p(0)
        err = ctypes.create_string_buffer(512)
        rc = self._lib.ep_pool_create_file_backed(
            str(file_path).encode("utf-8"),
            int(device_id),
            float(reclaim_wm_mb),
            float(safe_wm_mb),
            int(min_pinned_slabs),
            1 if enable_bg_daemon else 0,
            int(prepin_pace_burst),
            int(prepin_pace_delay_us),
            ctypes.byref(self._handle),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"ep_pool_create_file_backed failed: {err.value.decode()}")
        self._err = ctypes.create_string_buffer(512)
        self.set_eviction_policy(eviction_policy)

    @classmethod
    def create_anonymous(
        cls,
        num_slabs: int,
        persistent: bool = True,
        device_id: int = 0,
        reclaim_wm_mb: float = -1.0,
        safe_wm_mb: float = -1.0,
        min_pinned_slabs: int = 16,
        enable_bg_daemon: bool = True,
        pre_pin_all: bool = False,
        prepin_pace_burst: int = 2,
        prepin_pace_delay_us: int = 1000,
        eviction_policy: str = "cyclic_min",
    ) -> "ElasticPinPool":
        obj = cls.__new__(cls)
        obj._lib = _get_lib()
        obj._handle = ctypes.c_void_p(0)
        err = ctypes.create_string_buffer(512)
        rc = obj._lib.ep_pool_create_anonymous(
            int(num_slabs),
            1 if persistent else 0,
            int(device_id),
            float(reclaim_wm_mb),
            float(safe_wm_mb),
            int(min_pinned_slabs),
            1 if enable_bg_daemon else 0,
            1 if pre_pin_all else 0,
            int(prepin_pace_burst),
            int(prepin_pace_delay_us),
            ctypes.byref(obj._handle),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"ep_pool_create_anonymous failed: {err.value.decode()}")
        obj._err = ctypes.create_string_buffer(512)
        obj.set_eviction_policy(eviction_policy)
        return obj

    def set_eviction_policy(self, policy: str) -> None:
        mapping = {"lru": 0, "mru": 1, "cyclic_min": 2, "lfu_decay": 3}
        if policy not in mapping:
            raise ValueError(f"Unsupported eviction_policy: {policy}")
        rc = self._lib.ep_pool_set_eviction_policy(
            self._handle, mapping[policy], self._err, len(self._err)
        )
        if rc != 0:
            raise RuntimeError(f"set_eviction_policy failed: {self._err.value.decode()}")

    def set_pressure_prepin_mode(self, mode: str) -> None:
        mapping = {"disabled": 0, "fadv_willneed": 1, "swap_inplace": 2}
        if mode not in mapping:
            raise ValueError(f"Unsupported pressure_prepin_mode: {mode}")
        rc = self._lib.ep_pool_set_pressure_prepin_mode(
            self._handle, mapping[mode], self._err, len(self._err)
        )
        if rc != 0:
            raise RuntimeError(f"set_pressure_prepin_mode failed: {self._err.value.decode()}")

    @property
    def slab_size_bytes(self) -> int:
        return int(self._lib.ep_slab_size_bytes())

    @property
    def num_slabs(self) -> int:
        return int(self._lib.ep_pool_num_slabs(self._handle))

    @property
    def total_bytes(self) -> int:
        return int(self._lib.ep_pool_total_bytes(self._handle))

    @property
    def using_readonly_reg(self) -> bool:
        return bool(self._lib.ep_pool_using_readonly_reg(self._handle))

    @property
    def h2d_stream_ptr(self) -> int:
        return int(self._lib.ep_pool_h2d_stream(self._handle))

    @property
    def d2h_stream_ptr(self) -> int:
        return int(self._lib.ep_pool_d2h_stream(self._handle))

    @property
    def host_base_ptr(self) -> int:
        return int(self._lib.ep_pool_host_base_ptr(self._handle))

    def try_acquire_host_range(
        self,
        byte_offset: int,
        num_bytes: int,
        prepin_on_miss: bool = False,
    ) -> tuple[bool, int]:
        acquired = ctypes.c_int32(0)
        host_ptr = ctypes.c_uint64(0)
        rc = self._lib.ep_pool_try_acquire_host_range(
            self._handle,
            int(byte_offset),
            int(num_bytes),
            1 if prepin_on_miss else 0,
            ctypes.byref(acquired),
            ctypes.byref(host_ptr),
            self._err,
            len(self._err),
        )
        if rc != 0:
            raise RuntimeError(f"try_acquire_host_range failed: {self._err.value.decode()}")
        return bool(acquired.value), int(host_ptr.value)

    def release_host_range(self, byte_offset: int, num_bytes: int) -> None:
        rc = self._lib.ep_pool_release_host_range(
            self._handle,
            int(byte_offset),
            int(num_bytes),
            self._err,
            len(self._err),
        )
        if rc != 0:
            raise RuntimeError(f"release_host_range failed: {self._err.value.decode()}")

    def prepin_range_async(self, byte_offset: int, num_bytes: int) -> None:
        rc = self._lib.ep_pool_prepin_range_async(
            self._handle, int(byte_offset), int(num_bytes), self._err, len(self._err)
        )
        if rc != 0:
            raise RuntimeError(f"prepin_range_async failed: {self._err.value.decode()}")

    def copy_to_device_async(
        self,
        byte_offset: int,
        num_bytes: int,
        dst_gpu_ptr: int,
        cuda_stream_ptr: int = 0,
    ) -> None:
        rc = self._lib.ep_pool_copy_to_device_async(
            self._handle,
            int(byte_offset),
            int(num_bytes),
            int(dst_gpu_ptr),
            int(cuda_stream_ptr),
            self._err,
            len(self._err),
        )
        if rc != 0:
            raise RuntimeError(f"copy_to_device_async failed: {self._err.value.decode()}")

    def try_copy_to_device_if_pinned(
        self,
        byte_offset: int,
        num_bytes: int,
        dst_gpu_ptr: int,
        cuda_stream_ptr: int = 0,
        prepin_on_miss: bool = True,
    ) -> bool:
        copied = ctypes.c_int32(0)
        rc = self._lib.ep_pool_try_copy_to_device_if_pinned(
            self._handle,
            int(byte_offset),
            int(num_bytes),
            int(dst_gpu_ptr),
            int(cuda_stream_ptr),
            1 if prepin_on_miss else 0,
            ctypes.byref(copied),
            self._err,
            len(self._err),
        )
        if rc != 0:
            raise RuntimeError(f"try_copy_to_device_if_pinned failed: {self._err.value.decode()}")
        return bool(copied.value)

    def copy_from_device_async(
        self,
        byte_offset: int,
        num_bytes: int,
        src_gpu_ptr: int,
        cuda_stream_ptr: int = 0,
    ) -> None:
        rc = self._lib.ep_pool_copy_from_device_async(
            self._handle,
            int(byte_offset),
            int(num_bytes),
            int(src_gpu_ptr),
            int(cuda_stream_ptr),
            self._err,
            len(self._err),
        )
        if rc != 0:
            raise RuntimeError(f"copy_from_device_async failed: {self._err.value.decode()}")

    def poll_events(self) -> int:
        return int(self._lib.ep_pool_poll_events(self._handle))

    def reclaim_now(self, max_slabs: int) -> int:
        return int(self._lib.ep_pool_reclaim_now(self._handle, int(max_slabs)))

    def stats(self) -> PoolStats:
        raw = _EpPoolStats()
        rc = self._lib.ep_pool_get_stats(
            self._handle, ctypes.byref(raw), self._err, len(self._err)
        )
        if rc != 0:
            raise RuntimeError(f"ep_pool_get_stats failed: {self._err.value.decode()}")
        return PoolStats(
            cache_hits=raw.cache_hits,
            demand_pins=raw.demand_pins,
            init_pins=raw.init_pins,
            bg_prepins=raw.bg_prepins,
            bg_swap_prepins=raw.bg_swap_prepins,
            bg_fadvise_slabs=raw.bg_fadvise_slabs,
            bg_reclaims=raw.bg_reclaims,
            dma_leases=raw.dma_leases,
            psi_wakeups=raw.psi_wakeups,
            fast_path_hits=raw.fast_path_hits,
            fast_path_misses=raw.fast_path_misses,
            pinned_slabs=raw.pinned_slabs,
            active_dma_slabs=raw.active_dma_slabs,
            reclaimed_slabs=raw.reclaimed_slabs,
            psi_epoll_active=bool(raw.psi_epoll_active),
        )

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.ep_pool_destroy(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __enter__(self) -> "ElasticPinPool":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self):
        self.close()
