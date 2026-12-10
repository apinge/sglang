import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.fused_fake_quant_kv import (
    fake_quant_compressed_kv_fused,
    fake_quant_compressed_kv_fused_supported,
)
from sglang.kernels.ops.attention.dsv4.torch_quant import fake_quant_compressed_kv
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, stage="jit-kernel-unit", runner_config="amd")


def _split_kv(rows, d, scale, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    qkv = torch.randn((rows, 3 * d), generator=g, device="cuda") * scale
    qkv[:, ::7] *= 20  # heavy tails
    qkv[: max(1, rows // 8), :16] = 0  # all-zero blocks
    qkv = qkv.to(torch.bfloat16)
    # K contiguous, V a strided view of the fused qkv, as in the attention layer.
    return qkv[:, d : 2 * d].contiguous(), qkv[:, 2 * d :]


@pytest.mark.parametrize(
    "rows,d", [(1, 512), (4, 512), (32, 256), (128, 512), (8000, 256)]
)
@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 30.0, 1e3])
def test_fused_fake_quant_kv_bit_exact(rows, d, scale):
    k, v = _split_kv(rows, d, scale)
    assert fake_quant_compressed_kv_fused_supported(k, v)
    kf, vf = fake_quant_compressed_kv_fused(k, v)
    assert torch.equal(
        kf.view(torch.int16), fake_quant_compressed_kv(k).view(torch.int16)
    )
    assert torch.equal(
        vf.view(torch.int16), fake_quant_compressed_kv(v).view(torch.int16)
    )


def test_fused_fake_quant_kv_gate():
    k, v = _split_kv(4, 512, 1.0)
    assert not fake_quant_compressed_kv_fused_supported(k.float(), v.float())
    assert not fake_quant_compressed_kv_fused_supported(k[:, :384], v[:, :384])
    assert not fake_quant_compressed_kv_fused_supported(k, v[:2])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
