import sys

import pytest
import torch

from sglang.srt.utils.common import is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not is_gfx942_supported(), reason="gfx942-only dispatch"
)

# Qwen4-35B-A3B: 256 routed experts + the appended shared expert, topk 8 + 1.
NUM_EXPERTS, TOPK, MODEL_DIM = 257, 9, 2048


@pytest.fixture(scope="module")
def sorters():
    import aiter.fused_moe as fm

    from sglang.kernels.ops.moe.moe_sorting_small import (
        apply_aiter_moe_sort_dispatch_patch_gfx942,
    )

    apply_aiter_moe_sort_dispatch_patch_gfx942()
    patched = fm.moe_sorting
    return patched.__wrapped__, patched


def _routing(m, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    routed = [
        torch.randperm(NUM_EXPERTS - 1, generator=g, device="cuda")[: TOPK - 1]
        for _ in range(m)
    ]
    ids = torch.cat(
        [torch.stack(routed), torch.full((m, 1), NUM_EXPERTS - 1, device="cuda")], 1
    )
    weights = torch.rand((m, TOPK), generator=g, device="cuda")
    return ids.to(torch.int32), weights


def _routing_content(out, m, block_size):
    """(expert, token, weight) of every valid sorted entry; padding uses token ids >= m."""
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = out[:5]
    n = int(num_valid_ids[0])
    ids, weights = sorted_ids[:n].tolist(), sorted_weights[:n].tolist()
    experts = sorted_expert_ids[: n // block_size].tolist()
    content = {
        (experts[j // block_size], ids[j] & 0xFFFFFF, weights[j])
        for j in range(n)
        if ids[j] & 0xFFFFFF < m
    }
    assert len(content) == m * TOPK
    assert moe_buf.shape == (m, MODEL_DIM) and not moe_buf.any()
    return n, content


# Covers the Triton (M * topk <= 64), FlyDSL (M <= 24 or M >= 1024) and opus ranges.
@pytest.mark.parametrize("block_size", [32, 64])
@pytest.mark.parametrize("m", [1, 4, 7, 8, 16, 24, 25, 64, 256, 1024, 2048])
def test_sort_dispatch_matches_aiter(sorters, m, block_size):
    aiter_sort, dispatched_sort = sorters
    ids, weights = _routing(m)
    expected = _routing_content(
        aiter_sort(ids, weights, NUM_EXPERTS, MODEL_DIM, torch.bfloat16, block_size),
        m,
        block_size,
    )
    actual = _routing_content(
        dispatched_sort(
            ids, weights, NUM_EXPERTS, MODEL_DIM, torch.bfloat16, block_size
        ),
        m,
        block_size,
    )
    assert actual == expected


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
