from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="stage-b", runner_config="1-gpu-small-amd")

import math
import unittest

import torch

from sglang.kernels.ops.elementwise.qwen4_gate import (
    can_fuse_qwen4_gate_reduce,
    can_fuse_qwen4_gate_value,
    fused_qwen4_gate_reduce,
    fused_qwen4_gate_value,
)
from sglang.test.test_utils import CustomTestCase

HIDDEN_SIZES = (1024, 2048, 2560)
TOKENS = (1, 7, 48)


def _randn(generator, *shape):
    return torch.randn(shape, generator=generator, device="cuda").to(torch.bfloat16)


def _eager_gate_value(gate, value):
    # The unfused path in Qwen4ExpPLE, op for op in BF16.
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    return torch.sigmoid(gate) * value.unsqueeze(-2)


class TestQwen4Gate(CustomTestCase):
    def test_gate_value_matches_eager(self):
        for hidden in HIDDEN_SIZES:
            for tokens in TOKENS:
                with self.subTest(hidden=hidden, tokens=tokens):
                    g = torch.Generator(device="cuda").manual_seed(hidden + tokens)
                    gate, value = _randn(g, tokens, 4, 1), _randn(g, tokens, hidden)
                    self.assertTrue(can_fuse_qwen4_gate_value(gate, value))
                    torch.testing.assert_close(
                        fused_qwen4_gate_value(gate, value),
                        _eager_gate_value(gate, value),
                        atol=0,
                        rtol=0,
                    )

    def test_gate_reduce_matches_eager(self):
        for hidden in HIDDEN_SIZES:
            for tokens in TOKENS:
                with self.subTest(hidden=hidden, tokens=tokens):
                    g = torch.Generator(device="cuda").manual_seed(hidden + tokens)
                    key, query = (
                        _randn(g, tokens, 4, hidden),
                        _randn(g, tokens, 4, hidden),
                    )
                    value = _randn(g, tokens, hidden)
                    self.assertTrue(can_fuse_qwen4_gate_reduce(key, query, value))
                    gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(hidden)
                    torch.testing.assert_close(
                        fused_qwen4_gate_reduce(key, query, value),
                        _eager_gate_value(gate, value),
                        atol=0,
                        rtol=0,
                    )

    def test_rejects_unsupported_hidden(self):
        for hidden in (2056 + 4, 4096 + 16):
            gate = torch.zeros((2, 4, 1), dtype=torch.bfloat16, device="cuda")
            value = torch.zeros((2, hidden), dtype=torch.bfloat16, device="cuda")
            key = torch.zeros((2, 4, hidden), dtype=torch.bfloat16, device="cuda")
            self.assertFalse(can_fuse_qwen4_gate_value(gate, value))
            self.assertFalse(can_fuse_qwen4_gate_reduce(key, key, value))


if __name__ == "__main__":
    unittest.main()
