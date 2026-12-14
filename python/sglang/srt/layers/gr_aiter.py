"""Model lifecycle adapter for aiter's FlyDSL gated-residual (HC) op on MI308X.

aiter's two-stage GR op fuses a gated residual's combine, grouped RMSNorm, mix
and the next combine's inject logits. Its gfx942 split-K decode path reads
MFMA-ordered weight copies, built once after loading by this module's
post-load hook. The copies (folded merged down + inject weight and the packed
down and up weights) are kept beside the checkpoint weights, which the other
paths still read: about 15 MB per Qwen4-35B-A3B gated residual.
"""

import logging
from functools import lru_cache

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def aiter_gr_ops():
    """The aiter GR module, or None if this aiter lacks packed decode weights."""
    try:
        from aiter.ops.flydsl.kernels import hyper_connection_gated_residual as gr
    except ImportError as exc:
        logger.info("aiter GR op unavailable: %s", exc)
        return None
    if not hasattr(gr, "pack_gr_decode_weights"):
        logger.info("aiter GR op has no pack_gr_decode_weights; not using it")
        return None
    return gr


def supports_aiter_gr(module) -> bool:
    """Whether `module` (a GatedResidual with mix weights) can use the aiter op."""
    if not envs.SGLANG_GR_AITER.get() or torch.version.hip is None:
        return False
    weight = module.input_mix_weight_down.weight
    if weight.dtype != torch.bfloat16 or not weight.is_cuda:
        return False
    props = torch.cuda.get_device_properties(weight.device)
    return (
        props.gcnArchName.split(":")[0] == "gfx942"
        # aiter takes its split-K decode path on 80-CU parts (MI308X) only.
        and props.multi_processor_count == 80
        and module.hc_count in (1, 2, 4)
        # aiter's grouped-RMSNorm prologue tiles streams in 512-wide blocks.
        and module.hidden_size % 512 == 0
        and module.config.hc_lowrank % 32 == 0
        and 0 < module.config.hc_lowrank <= 512
        and aiter_gr_ops() is not None
    )


class AiterGRMethod:
    """Build the aiter weight copies through SGLang's post-load hook."""

    def __init__(self):
        self.max_rows = envs.SGLANG_GR_AITER_MAX_ROWS.get()

    @torch.no_grad()
    def process_weights_after_loading(self, module):
        if module._aiter_gr is not None:
            return
        gr = aiter_gr_ops()
        hc = module.hc_count
        w_inject = (
            module.block_inject_weight.weight
            if hasattr(module, "block_inject_weight")
            else None
        )
        merged = gr.merge_gr_two_stage_weight(
            module.input_mix_weight_down.weight, w_inject, hc
        )
        folded = gr.fold_norm_weight(merged, module.hc_norm.weight, hc)
        packed = gr.pack_gr_decode_weights(
            folded, module.input_mix_weight_up.weight, hc
        )
        module._aiter_gr = (folded, packed)
