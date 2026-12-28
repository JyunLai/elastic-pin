from ._native import ElasticPinPool, HardwareInfo, PoolStats, detect_hardware

__version__ = "0.7.0"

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
    from .offload import ElasticOffloadHandle, offload

    __all__.extend(["ElasticOffloadHandle", "offload"])
except ImportError:
    ElasticOffloadHandle = None
    offload = None
