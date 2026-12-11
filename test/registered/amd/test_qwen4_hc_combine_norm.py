"""Qwen4-35B HC fusion must preserve the BF16 residual before normalization."""
import pytest
import torch

from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="stage-b", runner_config="1-gpu-small-amd")


@pytest.mark.skipif(torch.version.hip is None, reason="HIP HC fusion")
@pytest.mark.parametrize("rows", [1, 7, 32, 128])
@torch.inference_mode()
def test_qwen4_combine_next_norm(rows):
    torch.manual_seed(42)
    config = HyperConnectionConfig(
        hc_count=4, hidden_size=2048, hc_lowrank=256, hc_per_branch_norm=True
    )
    current = GatedResidual(config).cuda().bfloat16()
    following = GatedResidual(config).cuda().bfloat16()
    for module in (current, following):
        for p in module.parameters():
            p.normal_(std=0.02)
    residual = torch.randn(rows, 8192, device="cuda", dtype=torch.bfloat16)
    normed = current.hc_norm(residual)
    block = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16)
    expected = current.combine(block, (residual, normed))
    actual, next_normed = current.combine_and_normalize(
        block, (residual, normed), following.hc_norm
    )
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=5e-3)
    if rows <= 32:
        assert next_normed is not None
        torch.testing.assert_close(
            next_normed, following.hc_norm(expected), rtol=1e-2, atol=1e-2
        )
    else:
        assert next_normed is None
