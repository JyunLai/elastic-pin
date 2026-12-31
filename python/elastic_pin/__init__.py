from ._native import ElasticPinPool, HardwareInfo, PoolStats, detect_hardware
from .dispatch import ArchProfile, KernelLaunchConfig, detect_arch_profile, resolve_arch_profile

__version__ = "0.9.2"

__all__ = [
    "__version__",
    "ElasticPinPool",
    "HardwareInfo",
    "PoolStats",
    "detect_hardware",
    "ArchProfile",
    "KernelLaunchConfig",
    "detect_arch_profile",
    "resolve_arch_profile",
]

try:
    from .engine import ElasticModelEngine, load_elastic_model

    __all__.extend(["ElasticModelEngine", "load_elastic_model"])
except ImportError:
    ElasticModelEngine = None
    load_elastic_model = None

try:
    from .kv_cache import ElasticKVCache, ElasticKVLayer, enable_elastic_flash_decode, prefill_chunked, rebalance_moe_kv, register_elastic_attention

    __all__.extend(["ElasticKVCache", "ElasticKVLayer", "enable_elastic_flash_decode", "prefill_chunked", "rebalance_moe_kv", "register_elastic_attention"])
except ImportError:
    ElasticKVCache = None
    ElasticKVLayer = None
    enable_elastic_flash_decode = None
    prefill_chunked = None
    rebalance_moe_kv = None
    register_elastic_attention = None

try:
    from .offload import ElasticOffloadHandle, offload, partition_module

    __all__.extend(["ElasticOffloadHandle", "offload", "partition_module"])
except ImportError:
    ElasticOffloadHandle = None
    offload = None
    partition_module = None

try:
    from .moe import (
        ElasticMoEExperts,
        MoECacheStats,
        MoEExpertSlabCache,
        MoEManifest,
        load_elastic_moe,
        load_elastic_olmoe,
        pack_moe_experts_from_tensors,
        pack_moe_from_safetensors,
        pack_olmoe_from_safetensors,
    )
    from .moe_arch import MoEArchSpec, detect_moe_arch

    __all__.extend([
        "ElasticMoEExperts",
        "MoEArchSpec",
        "MoECacheStats",
        "MoEExpertSlabCache",
        "MoEManifest",
        "detect_moe_arch",
        "load_elastic_moe",
        "load_elastic_olmoe",
        "pack_moe_experts_from_tensors",
        "pack_moe_from_safetensors",
        "pack_olmoe_from_safetensors",
    ])
except ImportError:
    ElasticMoEExperts = None
    MoEArchSpec = None
    MoECacheStats = None
    MoEExpertSlabCache = None
    MoEManifest = None
    detect_moe_arch = None
    load_elastic_moe = None
    load_elastic_olmoe = None
    pack_moe_experts_from_tensors = None
    pack_moe_from_safetensors = None
    pack_olmoe_from_safetensors = None

try:
    from .calibrate import (
        HardwareCalibration,
        MoEAutoPolicy,
        calibrate_hardware,
        hardware_fingerprint,
    )

    __all__.extend([
        "HardwareCalibration",
        "MoEAutoPolicy",
        "calibrate_hardware",
        "hardware_fingerprint",
    ])
except ImportError:
    HardwareCalibration = None
    MoEAutoPolicy = None
    calibrate_hardware = None
    hardware_fingerprint = None

try:
    from .cuda_graph import CUDAGraphDecodeResult, CUDAGraphDecoder

    __all__.extend(["CUDAGraphDecoder", "CUDAGraphDecodeResult"])
except ImportError:
    CUDAGraphDecoder = None
    CUDAGraphDecodeResult = None
