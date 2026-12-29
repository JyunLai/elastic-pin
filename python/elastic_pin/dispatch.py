"""Hardware-aware multi-architecture kernel dispatch (SM 7.5 / 8.x / 9.x+ / CPU)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from ._native import detect_hardware

try:
    import torch
except ImportError:
    torch = None


@dataclass(frozen=True)
class KernelLaunchConfig:
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int


@dataclass(frozen=True)
class ArchProfile:
    tier: str  # "sm75" | "sm8x" | "sm9x_plus" | "cpu"
    major: int
    minor: int
    name: str
    supports_bf16: bool
    supports_fp8: bool
    supports_tma: bool
    supports_flash_attn: bool
    preferred_dtype: str  # "float16" | "bfloat16"
    async_engine_count: int
    shared_mem_kb: int
    nf4_dequant_block_bytes: int
    nf4_dequant_num_warps: int
    nf4_gemv: KernelLaunchConfig
    awq_dequant: KernelLaunchConfig
    awq_gemv: KernelLaunchConfig
    moe_expert_gemv: KernelLaunchConfig

    @property
    def arch_tag(self) -> str:
        if self.major < 0:
            return "cpu"
        return f"sm{self.major}{self.minor}"

    def torch_preferred_dtype(self):
        if torch is None:
            raise RuntimeError("PyTorch is required to resolve torch.dtype")
        return torch.bfloat16 if self.preferred_dtype == "bfloat16" else torch.float16


def resolve_arch_profile(
    major: int,
    minor: int,
    *,
    name: str = "",
    async_engine_count: int = 1,
    shared_mem_kb: int = 0,
) -> ArchProfile:
    """Resolve an ArchProfile purely from compute capability (unit-testable without GPU)."""
    if major < 0:
        return ArchProfile(
            tier="cpu",
            major=-1,
            minor=-1,
            name=name or "CPU",
            supports_bf16=False,
            supports_fp8=False,
            supports_tma=False,
            supports_flash_attn=False,
            preferred_dtype="float16",
            async_engine_count=0,
            shared_mem_kb=0,
            nf4_dequant_block_bytes=256,
            nf4_dequant_num_warps=4,
            nf4_gemv=KernelLaunchConfig(block_m=1, block_n=32, block_k=128, num_warps=4, num_stages=1),
            awq_dequant=KernelLaunchConfig(block_m=1, block_n=64, block_k=32, num_warps=4, num_stages=1),
            awq_gemv=KernelLaunchConfig(block_m=1, block_n=64, block_k=64, num_warps=4, num_stages=1),
            moe_expert_gemv=KernelLaunchConfig(block_m=1, block_n=64, block_k=64, num_warps=4, num_stages=1),
        )

    if major >= 9:
        # Hopper / Blackwell+ (SM 9.0+): wide tiles, deep cp.async/TMA pipeline, FP8 & BF16 native
        return ArchProfile(
            tier="sm9x_plus",
            major=major,
            minor=minor,
            name=name or f"SM {major}.{minor} GPU",
            supports_bf16=True,
            supports_fp8=True,
            supports_tma=True,
            supports_flash_attn=True,
            preferred_dtype="bfloat16",
            async_engine_count=async_engine_count,
            shared_mem_kb=shared_mem_kb or 228,
            nf4_dequant_block_bytes=1024,
            nf4_dequant_num_warps=8,
            nf4_gemv=KernelLaunchConfig(block_m=1, block_n=64, block_k=256, num_warps=8, num_stages=4),
            awq_dequant=KernelLaunchConfig(block_m=1, block_n=128, block_k=64, num_warps=8, num_stages=4),
            awq_gemv=KernelLaunchConfig(block_m=1, block_n=128, block_k=64, num_warps=8, num_stages=4),
            moe_expert_gemv=KernelLaunchConfig(block_m=1, block_n=128, block_k=128, num_warps=8, num_stages=4),
        )

    if major == 8:
        # Ampere / Ada (SM 8.0 - 8.9): BF16 Tensor Cores, FlashAttention, 3-stage cp.async
        smem = shared_mem_kb or (164 if minor == 0 else 100)
        return ArchProfile(
            tier="sm8x",
            major=major,
            minor=minor,
            name=name or f"SM {major}.{minor} GPU",
            supports_bf16=True,
            supports_fp8=(minor >= 9),
            supports_tma=False,
            supports_flash_attn=True,
            preferred_dtype="bfloat16",
            async_engine_count=async_engine_count,
            shared_mem_kb=smem,
            nf4_dequant_block_bytes=512,
            nf4_dequant_num_warps=4,
            nf4_gemv=KernelLaunchConfig(block_m=1, block_n=32, block_k=256, num_warps=4, num_stages=3),
            awq_dequant=KernelLaunchConfig(block_m=1, block_n=128, block_k=32, num_warps=4, num_stages=3),
            awq_gemv=KernelLaunchConfig(block_m=1, block_n=128, block_k=32, num_warps=4, num_stages=3),
            moe_expert_gemv=KernelLaunchConfig(block_m=1, block_n=64, block_k=128, num_warps=4, num_stages=3),
        )

    # Turing (SM 7.5) & pre-Ampere fallback: FP16 path, conservative register/SMEM footprint, 2 stages
    return ArchProfile(
        tier="sm75",
        major=major,
        minor=minor,
        name=name or f"SM {major}.{minor} GPU",
        supports_bf16=False,
        supports_fp8=False,
        supports_tma=False,
        supports_flash_attn=False,
        preferred_dtype="float16",
        async_engine_count=async_engine_count,
        shared_mem_kb=shared_mem_kb or 64,
        nf4_dequant_block_bytes=256,
        nf4_dequant_num_warps=4,
        nf4_gemv=KernelLaunchConfig(block_m=1, block_n=16, block_k=128, num_warps=4, num_stages=2),
        awq_dequant=KernelLaunchConfig(block_m=1, block_n=128, block_k=32, num_warps=4, num_stages=2),
        awq_gemv=KernelLaunchConfig(block_m=1, block_n=128, block_k=32, num_warps=4, num_stages=2),
        moe_expert_gemv=KernelLaunchConfig(block_m=1, block_n=32, block_k=64, num_warps=4, num_stages=2),
    )


_PROFILE_CACHE: Dict[Tuple[int, str], ArchProfile] = {}


def detect_arch_profile(device_id: int = 0, *, force_refresh: bool = False) -> ArchProfile:
    """Detect the active CUDA device's ArchProfile via libelasticpin / PyTorch."""
    key = (int(device_id), "cuda")
    if not force_refresh and key in _PROFILE_CACHE:
        return _PROFILE_CACHE[key]

    profile: Optional[ArchProfile] = None
    try:
        hw = detect_hardware(int(device_id))
        smem_kb = 0
        if torch is not None and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(int(device_id))
            smem_kb = int(getattr(props, "shared_memory_per_multiprocessor", 0) // 1024)
        profile = resolve_arch_profile(
            hw.compute_major,
            hw.compute_minor,
            name=hw.gpu_name,
            async_engine_count=hw.async_engine_count,
            shared_mem_kb=smem_kb,
        )
    except Exception:
        if torch is not None and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(int(device_id))
            props = torch.cuda.get_device_properties(int(device_id))
            smem_kb = int(getattr(props, "shared_memory_per_multiprocessor", 0) // 1024)
            profile = resolve_arch_profile(
                major, minor, name=props.name, shared_mem_kb=smem_kb
            )
        else:
            profile = resolve_arch_profile(-1, -1)

    _PROFILE_CACHE[key] = profile
    return profile


def clear_arch_profile_cache() -> None:
    _PROFILE_CACHE.clear()
