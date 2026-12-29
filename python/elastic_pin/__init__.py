from ._native import ElasticPinPool, HardwareInfo, PoolStats, detect_hardware
from .dispatch import ArchProfile, KernelLaunchConfig, detect_arch_profile, resolve_arch_profile

__version__ = "0.9.0"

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
    from .kv_cache import ElasticKVCache, ElasticKVLayer

    __all__.extend(["ElasticKVCache", "ElasticKVLayer"])
except ImportError:
    ElasticKVCache = None
    ElasticKVLayer = None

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
        load_elastic_olmoe,
        pack_moe_experts_from_tensors,
        pack_olmoe_from_safetensors,
    )

    __all__.extend([
        "ElasticMoEExperts",
        "MoECacheStats",
        "MoEExpertSlabCache",
        "MoEManifest",
        "load_elastic_olmoe",
        "pack_moe_experts_from_tensors",
        "pack_olmoe_from_safetensors",
    ])
except ImportError:
    ElasticMoEExperts = None
    MoECacheStats = None
    MoEExpertSlabCache = None
    MoEManifest = None
    load_elastic_olmoe = None
    pack_moe_experts_from_tensors = None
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
