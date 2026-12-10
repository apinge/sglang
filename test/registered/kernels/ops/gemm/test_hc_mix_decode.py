import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix_decode import (
    HC_MIX_DECODE_MAX_ROWS,
    hc_mix_decode,
    hc_mix_decode_supported,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(torch.version.hip is None, reason="ROCm-only kernel")

# Qwen4-35B-A3B GatedResidual shapes.
HC_COUNT = 4
HIDDEN_SIZE = 2048
LOWRANK = 256


def _reference_mix(x, w_down, w_up, compute_dtype=torch.float64):
    """Mirrors GatedResidual._mix_compute in hyperconnection.py."""
    x = x.to(compute_dtype)
    t = F.silu(F.linear(x, w_down.to(compute_dtype)) / HC_COUNT)
    u = torch.sigmoid(F.linear(t, w_up.to(compute_dtype)))
    return (
        u.unflatten(-1, (HC_COUNT, HIDDEN_SIZE))
        * x.unflatten(-1, (HC_COUNT, HIDDEN_SIZE))
    ).mean(dim=-2)


def _make_inputs(num_tokens):
    torch.manual_seed(0)
    k = HC_COUNT * HIDDEN_SIZE
    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device="cuda")
    w_down = torch.randn(LOWRANK, k, dtype=torch.bfloat16, device="cuda") * 0.02
    w_up = torch.randn(k, LOWRANK, dtype=torch.bfloat16, device="cuda") * 0.02
    return x, w_down, w_up


def _mix(x, w_down, w_up):
    return hc_mix_decode(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)


# Every config bucket and its edges: 1 row has its own two-launch path.
@pytest.mark.parametrize(
    "num_tokens", [*range(1, 34), 48, 63, 64, 65, 96, 127, HC_MIX_DECODE_MAX_ROWS]
)
def test_hc_mix_decode_matches_reference(num_tokens):
    x, w_down, w_up = _make_inputs(num_tokens)
    assert hc_mix_decode_supported(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    out = _mix(x, w_down, w_up)
    assert out.shape == (num_tokens, HIDDEN_SIZE) and out.dtype == torch.bfloat16
    torch.testing.assert_close(
        out.to(torch.float64), _reference_mix(x, w_down, w_up), rtol=1e-2, atol=5e-3
    )


@pytest.mark.parametrize("num_tokens", [1, 8, 64])
def test_hc_mix_decode_no_less_accurate_than_eager(num_tokens):
    x, w_down, w_up = _make_inputs(num_tokens)
    ref = _reference_mix(x, w_down, w_up)
    err = (_mix(x, w_down, w_up).to(torch.float64) - ref).abs().max()
    eager_err = (
        (_reference_mix(x, w_down, w_up, torch.bfloat16).to(torch.float64) - ref)
        .abs()
        .max()
    )
    assert err <= eager_err * 1.5 + 1e-6


def test_hc_mix_decode_is_deterministic():
    x, w_down, w_up = _make_inputs(16)
    first = _mix(x, w_down, w_up)
    for _ in range(3):
        assert torch.equal(_mix(x, w_down, w_up), first)


def test_hc_mix_decode_gate():
    x, w_down, w_up = _make_inputs(4)
    assert not hc_mix_decode_supported(
        x.float(), w_down.float(), w_up.float(), HC_COUNT, HIDDEN_SIZE
    )
    assert not hc_mix_decode_supported(
        x, w_down[:128], w_up[:, :128], HC_COUNT, HIDDEN_SIZE
    )
    x, w_down, w_up = _make_inputs(HC_MIX_DECODE_MAX_ROWS + 1)
    assert not hc_mix_decode_supported(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)


@pytest.mark.parametrize("num_tokens", [1, 8, 64])
def test_hc_mix_decode_graph_replay(num_tokens):
    x, w_down, w_up = _make_inputs(num_tokens)
    _mix(x, w_down, w_up)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _mix(x, w_down, w_up)
    for _ in range(3):
        x.add_(0.03125)
        graph.replay()
        torch.testing.assert_close(
            out.to(torch.float64), _reference_mix(x, w_down, w_up), rtol=1e-2, atol=5e-3
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
