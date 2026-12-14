"""Qwen4 HC decode through aiter's FlyDSL gated-residual op (packed weights).

Runs a decoder layer's HC sequence (attention mix, attention combine fused with
the MLP mix, MLP combine) and the final mixer with and without the aiter op.

SGLANG_GR_AITER=1 HIP_VISIBLE_DEVICES=0 python -m pytest -q test/registered/amd/test_qwen4_gr_aiter.py
"""

import contextlib

import pytest
import torch

from sglang.srt.layers import gr_aiter
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=120, stage="stage-b", runner_config="1-gpu-small-amd")

HC, HS, LOWRANK = 4, 2048, 256
CONFIG = HyperConnectionConfig(
    hc_count=HC, hidden_size=HS, hc_lowrank=LOWRANK, hc_per_branch_norm=True
)


@pytest.fixture(autouse=True)
def aiter_gr(monkeypatch):
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("ROCm GPU required")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx942" or props.multi_processor_count != 80:
        pytest.skip("the aiter GR decode path is MI308X only")
    monkeypatch.setenv("SGLANG_GR_AITER", "1")
    gr_aiter.aiter_gr_ops.cache_clear()
    if gr_aiter.aiter_gr_ops() is None:
        pytest.skip("installed aiter has no pack_gr_decode_weights")
    yield
    gr_aiter.aiter_gr_ops.cache_clear()


def make_module(use_combine=True):
    module = GatedResidual(CONFIG, use_combine=use_combine).cuda().bfloat16()
    assert isinstance(module.quant_method, gr_aiter.AiterGRMethod)
    k = HC * HS
    module.hc_norm.weight.normal_(std=0.1)
    module.input_mix_weight_down.weight.normal_(std=k**-0.5)
    module.input_mix_weight_up.weight.normal_(std=LOWRANK**-0.5)
    if use_combine:
        module.block_inject_weight.weight.normal_(std=k**-0.5)
    module.quant_method.process_weights_after_loading(module)
    return module


@contextlib.contextmanager
def without_aiter(*modules):
    saved = [m._aiter_gr for m in modules]
    for m in modules:
        m._aiter_gr = None
    try:
        yield
    finally:
        for m, s in zip(modules, saved):
            m._aiter_gr = s


def run_layer(attn, mlp, final, hyper, attn_out, mlp_out):
    mixed_attn, res_attn = attn.mix(hyper)
    fused = attn.combine_and_mix(attn_out, res_attn, mlp)
    if fused is None:
        combined, normalized = attn.combine_and_normalize(
            attn_out, res_attn, mlp.hc_norm
        )
        mixed_mlp, res_mlp = mlp.mix(combined, normalized=normalized)
    else:
        mixed_mlp, res_mlp = fused
    out = mlp.combine(mlp_out, res_mlp)
    return fused is not None, (
        mixed_attn,
        res_mlp[0],
        mixed_mlp,
        out,
        final.mix(hyper)[0],
    )


@pytest.mark.parametrize("rows", [1, 2, 7, 32, 33])
@torch.inference_mode()
def test_qwen4_hc_layer_matches_sglang_kernels(rows):
    torch.manual_seed(rows)
    attn, mlp, final = make_module(), make_module(), make_module(use_combine=False)
    hyper = torch.randn(rows, HC * HS, device="cuda", dtype=torch.bfloat16)
    attn_out = torch.randn(rows, HS, device="cuda", dtype=torch.bfloat16)
    mlp_out = torch.randn(rows, HS, device="cuda", dtype=torch.bfloat16)

    fused, got = run_layer(attn, mlp, final, hyper, attn_out, mlp_out)
    with without_aiter(attn, mlp, final):
        _, want = run_layer(attn, mlp, final, hyper, attn_out, mlp_out)

    # SGLANG_GR_AITER_MAX_ROWS (32) bounds the aiter path.
    assert fused == (rows <= 32)
    names = ("attn mix", "combined", "mlp mix", "layer out", "final mix")
    for name, g, w in zip(names, got, want):
        err = ((g.float() - w.float()).norm() / w.float().norm()).item()
        assert err < 1e-2, f"{name}: rel L2 {err:.2e}"
