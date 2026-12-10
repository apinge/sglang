import sys

import pytest
import torch

from sglang.kernels.ops.moe.moe_sorting_small import untuned_moe_block_m
from sglang.srt.utils.common import is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="jit-kernel-unit", runner_config="amd")

# Qwen4-35B-A3B: 256 routed experts + the appended shared expert, topk 8 + 1.
EXPERTS, TOPK, HIDDEN = 257, 9, 2048


@pytest.mark.parametrize(
    "token,inter_dim,block_m",
    [
        (16, 512, 32),  # decode: aiter's default picks 128
        (1024, 512, 64),
        (8192, 512, 64),  # prefill chunk, TP1
        (8192, 256, 32),  # TP2 / TP4 shards keep 32 up to ~512 tokens per expert
        (16384, 256, 64),
        (32768, 128, 64),
    ],
)
def test_untuned_block_m_rule(token, inter_dim, block_m):
    assert untuned_moe_block_m(token, TOPK, EXPERTS, inter_dim) == block_m


@pytest.mark.skipif(not is_hip(), reason="aiter MoE")
@pytest.mark.parametrize("m", [4, 16, 128, 2048])
def test_untuned_block_m_fused_moe_accuracy(monkeypatch, m):
    import aiter.fused_moe as fm
    from aiter import ActivationType, QuantType
    from aiter.ops.shuffle import shuffle_weight

    inter = 512
    torch.manual_seed(0)
    w1 = (
        torch.randn(EXPERTS, 2 * inter, HIDDEN, device="cuda", dtype=torch.bfloat16)
        * 0.02
    )
    w2 = torch.randn(EXPERTS, HIDDEN, inter, device="cuda", dtype=torch.bfloat16) * 0.02
    x = torch.randn(m, HIDDEN, device="cuda", dtype=torch.bfloat16)
    routed = torch.stack(
        [torch.randperm(EXPERTS - 1, device="cuda")[: TOPK - 1] for _ in range(m)]
    )
    ids = torch.cat([routed, torch.full((m, 1), EXPERTS - 1, device="cuda")], 1).to(
        torch.int32
    )
    weights = torch.softmax(torch.randn(m, TOPK, device="cuda"), -1)

    ref = torch.zeros(m, HIDDEN, device="cuda")
    for e in ids.unique().tolist():
        rows, slot = (ids == e).nonzero(as_tuple=True)
        h = x[rows].float() @ w1[e].float().t()
        act = torch.nn.functional.silu(h[:, :inter]) * h[:, inter:]
        ref.index_add_(0, rows, (act @ w2[e].float().t()) * weights[rows, slot, None])

    monkeypatch.setattr(fm, "get_block_size_M", untuned_moe_block_m)
    fm.get_2stage_cfgs.cache_clear()
    try:
        out = fm.fused_moe(
            x,
            shuffle_weight(w1, (16, 16)),
            shuffle_weight(w2, (16, 16)),
            weights,
            ids,
            activation=ActivationType.Silu,
            quant_type=QuantType.No,
        )
    finally:
        monkeypatch.undo()
        fm.get_2stage_cfgs.cache_clear()
    # bf16 intermediates between the two stages bound the error at ~5e-3.
    assert ((out.float() - ref).norm() / ref.norm()).item() < 1e-2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
