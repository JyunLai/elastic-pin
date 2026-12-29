import pytest
import torch

from elastic_pin.dispatch import (
    ArchProfile,
    clear_arch_profile_cache,
    detect_arch_profile,
    resolve_arch_profile,
)


@pytest.mark.parametrize(
    "major,minor,exp_tier,exp_bf16,exp_fp8,exp_tma,exp_fa,exp_dtype",
    [
        (-1, -1, "cpu", False, False, False, False, "float16"),
        (7, 5, "sm75", False, False, False, False, "float16"),
        (8, 0, "sm8x", True, False, False, True, "bfloat16"),
        (8, 6, "sm8x", True, False, False, True, "bfloat16"),
        (8, 9, "sm8x", True, True, False, True, "bfloat16"),
        (9, 0, "sm9x_plus", True, True, True, True, "bfloat16"),
        (10, 0, "sm9x_plus", True, True, True, True, "bfloat16"),
    ],
)
def test_resolve_arch_profile_tiers(
    major, minor, exp_tier, exp_bf16, exp_fp8, exp_tma, exp_fa, exp_dtype
):
    prof = resolve_arch_profile(major, minor)
    assert isinstance(prof, ArchProfile)
    assert prof.tier == exp_tier
    assert prof.supports_bf16 is exp_bf16
    assert prof.supports_fp8 is exp_fp8
    assert prof.supports_tma is exp_tma
    assert prof.supports_flash_attn is exp_fa
    assert prof.preferred_dtype == exp_dtype
    assert prof.moe_expert_gemv.num_warps >= 4
    assert prof.awq_gemv.block_n >= 32
    assert prof.nf4_gemv.block_k >= 64


def test_arch_pipeline_scaling_across_generations():
    sm75 = resolve_arch_profile(7, 5)
    sm86 = resolve_arch_profile(8, 6)
    sm90 = resolve_arch_profile(9, 0)

    assert sm75.nf4_gemv.num_stages < sm86.nf4_gemv.num_stages < sm90.nf4_gemv.num_stages
    assert sm75.awq_gemv.block_n <= sm86.awq_gemv.block_n <= sm90.awq_gemv.block_n
    assert sm75.nf4_dequant_block_bytes < sm86.nf4_dequant_block_bytes < sm90.nf4_dequant_block_bytes


def test_detect_live_device_profile():
    clear_arch_profile_cache()
    prof = detect_arch_profile(0, force_refresh=True)
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        assert prof.major == major and prof.minor == minor
        assert prof.shared_mem_kb > 0
        if major == 7 and minor == 5:
            assert prof.tier == "sm75"
            assert prof.supports_bf16 is False
    else:
        assert prof.tier == "cpu"
