"""Unit tests for generic nn.Module offloading (v0.7.0)."""

import copy

import pytest
import torch
import torch.nn as nn

import elastic_pin
from elastic_pin.offload import partition_module


class _WeightedBlock(nn.Module):
    """Callable residual MLP block with deterministic size (~2 * dim * dim * 4B in FP32)."""

    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, bias=True)
        self.fc2 = nn.Linear(dim, dim, bias=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(torch.relu(self.fc1(self.norm(x)))) * 0.1


class _MiniUNetDAG(nn.Module):
    """
    Mimics SDXL UNet structural challenges:
    - tiny stem/head (< min_block_mb -> resident)
    - ModuleList containers (must recurse, never hooked directly)
    - huge nested container (> max_block_mb -> split into sub-blocks)
    - non-declaration execution order (down -> mid -> up in reverse + repeated mid)
    - optional dynamic branch
    """

    def __init__(self, dim: int = 512):
        super().__init__()
        self.stem = nn.Linear(dim, dim, bias=False)
        # Shared weight pair (must stay resident)
        self.tied_a = nn.Linear(dim, dim, bias=False)
        self.tied_b = nn.Linear(dim, dim, bias=False)
        self.tied_b.weight = self.tied_a.weight

        self.down_blocks = nn.ModuleList([_WeightedBlock(dim), _WeightedBlock(dim)])
        self.mid_block = _WeightedBlock(dim)
        # Wrap two blocks inside one parent (> max_block_mb) to verify recursive splitting
        self.up_stage = nn.Module()
        self.up_stage.blocks = nn.ModuleList([_WeightedBlock(dim), _WeightedBlock(dim)])
        self.alt_branch = _WeightedBlock(dim)
        self.head = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, use_alt: bool = False) -> torch.Tensor:
        h = self.stem(x)
        h = self.tied_a(h) * 0.05 + h
        skips = []
        for blk in self.down_blocks:
            h = blk(h)
            skips.append(h)

        # Call mid_block twice (repeated block in one forward)
        h = self.mid_block(h)
        h = self.mid_block(h)

        if use_alt:
            h = self.alt_branch(h)

        # Non-declaration order: iterate up blocks in reverse
        for i in (1, 0):
            h = self.up_stage.blocks[i](h + skips[i] * 0.5)

        h = self.tied_b(h) * 0.05 + h
        return self.head(h)


def test_partitioner_respects_size_bounds_modulelist_and_shared_weights():
    # dim=512 in FP32:
    #   each _WeightedBlock ~= 2 * 512 * 512 * 4B ~= 2.0 MiB
    #   stem / tied ~= 1.0 MiB each
    #   up_stage total ~= 4.0 MiB (> max_block_mb=3.0 -> must split into 2 children!)
    model = _MiniUNetDAG(dim=512).eval()
    blocks = partition_module(
        model,
        min_block_mb=1.5,
        max_block_mb=3.0,
        target_dtype=torch.float32,
    )
    names = [b.name for b in blocks]

    assert "down_blocks" not in names, "ModuleList must never be selected directly"
    assert "up_stage" not in names, "Oversized parent must be split into children"
    assert "stem" not in names, "Tiny stem below min_block_mb must stay resident"
    assert "tied_a" not in names and "tied_b" not in names, "Shared weights must stay resident"

    expected = {
        "down_blocks.0",
        "down_blocks.1",
        "mid_block",
        "up_stage.blocks.0",
        "up_stage.blocks.1",
        "alt_branch",
    }
    assert set(names) == expected

    # Verify all selected blocks are strictly disjoint subtrees
    seen_mods = set()
    for blk in blocks:
        for sub in blk.module.modules():
            assert id(sub) not in seen_mods
            seen_mods.add(id(sub))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_offload_non_sequential_parity_trace_prediction_and_cleanup():
    torch.manual_seed(123)
    ref_model = _MiniUNetDAG(dim=512).eval()
    off_model = copy.deepcopy(ref_model).eval()

    device = torch.device("cuda:0")
    ref_model = ref_model.to(device=device, dtype=torch.float16)

    x_inputs = [
        torch.randn(2, 16, 512, device=device, dtype=torch.float16) for _ in range(4)
    ]
    with torch.inference_mode():
        ref_outs = [ref_model(x, use_alt=False) for x in x_inputs]

    # Force all 6 blocks to stream (0 resident) via libelasticpin
    handle = elastic_pin.offload(
        off_model,
        device=device,
        dtype="fp16",
        min_block_mb=0.75,
        max_block_mb=1.5,
        resident_blocks=0,
        backend="elastic_pin",
        verbose=False,
    )
    arena_path = handle._arena_path
    assert arena_path is not None and arena_path.exists()
    assert handle.stats()["num_offloaded_blocks"] == 6

    with torch.inference_mode():
        # Pass 0: cold trace discovery
        y0 = off_model(x_inputs[0], use_alt=False)
        torch.testing.assert_close(y0, ref_outs[0], atol=1e-3, rtol=1e-3)
        assert handle.stats()["trace_len"] == 6  # down0, down1, mid, mid, up1, up0

        # Passes 1..3: trace-driven pipelined prefetch should achieve 100% trace hit rate
        for i in range(1, 4):
            yi = off_model(x_inputs[i], use_alt=False)
            torch.testing.assert_close(yi, ref_outs[i], atol=1e-3, rtol=1e-3)

    st = handle.stats()
    assert st["trace_hits"] == 18  # 3 passes * 6 block invocations
    assert st["trace_misses"] == 0
    assert st["trace_hit_rate_pct"] == pytest.approx(100.0)
    assert st["pool"]["cache_hits"] > 0

    handle.close()
    assert not arena_path.exists(), "Ephemeral arena file should be cleaned up on close()"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_offload_dynamic_branch_fallback_and_adaptation():
    torch.manual_seed(77)
    ref_model = _MiniUNetDAG(dim=512).eval()
    off_model = copy.deepcopy(ref_model).eval()

    device = torch.device("cuda:0")
    ref_model = ref_model.to(device=device, dtype=torch.float16)
    x = torch.randn(2, 8, 512, device=device, dtype=torch.float16)

    with torch.inference_mode():
        ref_a = ref_model(x, use_alt=False)
        ref_b = ref_model(x, use_alt=True)

    with elastic_pin.offload(
        off_model,
        device=device,
        dtype="fp16",
        min_block_mb=0.75,
        max_block_mb=1.5,
        resident_blocks=0,
        backend="elastic_pin",
        verbose=False,
    ) as handle:
        with torch.inference_mode():
            # Lock onto branch A (len 6)
            torch.testing.assert_close(off_model(x, use_alt=False), ref_a, atol=1e-3, rtol=1e-3)
            torch.testing.assert_close(off_model(x, use_alt=False), ref_a, atol=1e-3, rtol=1e-3)
            assert handle.trace_misses == 0

            # Sudden switch to branch B (len 7): must fall back cleanly with exact parity
            torch.testing.assert_close(off_model(x, use_alt=True), ref_b, atol=1e-3, rtol=1e-3)
            misses_after_switch = handle.trace_misses
            assert misses_after_switch >= 1
            assert handle.stats()["trace_len"] == 7

            # Subsequent pass on branch B should now hit the newly learned trace with 0 new misses
            torch.testing.assert_close(off_model(x, use_alt=True), ref_b, atol=1e-3, rtol=1e-3)
            assert handle.trace_misses == misses_after_switch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_offload_pageable_baseline_and_partial_residency():
    torch.manual_seed(99)
    ref_model = _MiniUNetDAG(dim=512).eval()
    off_model = copy.deepcopy(ref_model).eval()

    device = torch.device("cuda:0")
    ref_model = ref_model.to(device=device, dtype=torch.float16)
    x = torch.randn(1, 8, 512, device=device, dtype=torch.float16)

    with torch.inference_mode():
        ref_out = ref_model(x, use_alt=True)

    with elastic_pin.offload(
        off_model,
        device=device,
        dtype="fp16",
        min_block_mb=0.75,
        max_block_mb=1.5,
        resident_blocks=2,
        backend="pageable",
        verbose=False,
    ) as handle:
        st = handle.stats()
        assert st["num_resident_blocks"] == 2
        assert st["num_offloaded_blocks"] == 4
        with torch.inference_mode():
            out = off_model(x, use_alt=True)
            torch.testing.assert_close(out, ref_out, atol=1e-3, rtol=1e-3)
