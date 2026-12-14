from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="stage-b", runner_config="1-gpu-small-amd")

import unittest

import torch

from sglang.kernels.ops.mamba.qwen4_short_conv import (
    _qwen4_verify_conv_reference,
    can_fuse_qwen4_verify_conv,
    fused_qwen4_verify_conv,
)
from sglang.test.test_utils import CustomTestCase

# Qwen4-35B-A3B PLE: conv kernel 4, dilation = ngram size 3 (state 9 columns).
KSIZE, DILATION = 4, 3


def _inputs(requests, width, channels, state_dtype, with_intermediate, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, generator=g, device="cuda").to(dtype)

    state_len = (KSIZE - 1) * DILATION
    slots = requests + 3
    rows = requests * width
    state_indices = torch.randperm(slots, generator=g, device="cuda")[:requests]
    intermediate = None
    if with_intermediate:
        intermediate = torch.full(
            (requests, width, channels, state_len),
            7.0,
            dtype=state_dtype,
            device="cuda",
        )
    return [
        randn(rows, channels),
        randn(rows, channels),
        randn(channels, 1, KSIZE),
        randn(slots, channels, state_len, dtype=state_dtype),
        state_indices.to(torch.int32),
        torch.rand(rows, generator=g, device="cuda") > 0.25,
        width,
        DILATION,
        intermediate,
    ]


class TestQwen4VerifyConv(CustomTestCase):
    def test_fused_matches_three_launch_reference(self):
        cases = [
            (1, 4, 8192, torch.bfloat16, True),
            (5, 4, 8192, torch.float32, True),
            (3, 4, 1000, torch.bfloat16, False),
            (12, 1, 2048, torch.bfloat16, True),
            (0, 4, 2048, torch.bfloat16, False),
        ]
        for seed, (requests, width, channels, state_dtype, inter) in enumerate(cases):
            with self.subTest(
                requests=requests, width=width, channels=channels, state=state_dtype
            ):
                args = _inputs(requests, width, channels, state_dtype, inter, seed)
                ref_args = list(args)
                if inter:
                    ref_args[-1] = args[-1].clone()
                self.assertTrue(can_fuse_qwen4_verify_conv(*args))
                torch.testing.assert_close(
                    fused_qwen4_verify_conv(*args),
                    _qwen4_verify_conv_reference(*ref_args),
                    atol=0,
                    rtol=0,
                )
                if inter:
                    torch.testing.assert_close(args[-1], ref_args[-1], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
