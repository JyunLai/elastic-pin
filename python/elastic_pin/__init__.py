from ._native import ElasticPinPool, HardwareInfo, PoolStats, detect_hardware

__version__ = "0.8.0"

__all__ = [
    "__version__",
    "ElasticPinPool",
    "HardwareInfo",
    "PoolStats",
    "detect_hardware",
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
