"""HIP HC combine + per-branch Gemma RMSNorm.

Adapted from community commit cf8051f4e5a6a7339d4f005e2af05bb2f05559de.
The MI308X dispatch uses this only for small batches, validated at hidden=2048.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _hc_combine_norm_kernel(
    block,
    residual,
    normed,
    inject_weight,
    norm_weight,
    combined,
    normalized,
    s_block,
    s_residual,
    s_normed,
    s_combined,
    s_normalized,
    eps,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1)
    offs = tl.arange(0, HS)
    logit = 0.0
    for b in tl.static_range(HC):
        x = tl.load(normed + row * s_normed + b * HS + offs).to(tl.float32)
        w = tl.load(inject_weight + branch * (HC * HS) + b * HS + offs).to(tl.float32)
        logit += tl.sum(x * w, axis=0)
    gate = 2.0 * tl.sigmoid(logit * inv_hc)
    y = tl.load(block + row * s_block + offs).to(tl.float32)
    r = tl.load(residual + row * s_residual + branch * HS + offs).to(tl.float32)
    # The combine's BF16 result is what the next sublayer reads; normalize that.
    mixed = (r + gate * y).to(combined.dtype.element_ty)
    tl.store(combined + row * s_combined + branch * HS + offs, mixed)
    mixed = mixed.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(mixed * mixed, axis=0) / HS + eps)
    nw = tl.load(norm_weight + branch * HS + offs).to(tl.float32)
    tl.store(
        normalized + row * s_normalized + branch * HS + offs,
        (mixed * inv_rms * (1.0 + nw)).to(normalized.dtype.element_ty),
    )


def hc_combine_norm_supported(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    hidden_size: int,
) -> bool:
    return (
        hidden_size >= 64
        and hidden_size & (hidden_size - 1) == 0
        and block_output.dtype == residual.dtype == normed_residual.dtype
        and block_output.dtype in (torch.bfloat16, torch.float16)
        and block_output.ndim == 2
        and residual.ndim == 2
        and normed_residual.ndim == 2
        and block_output.stride(-1) == 1
        and residual.stride(-1) == 1
        and normed_residual.stride(-1) == 1
    )


def hc_combine_norm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``combined = residual + 2 sigmoid(normed_residual @ inject_weight.T / hc)
    * block_output`` per branch, and that result's per-branch Gemma RMSNorm.

    Matches ``GatedResidual.combine`` followed by
    ``GroupedGemmaRMSNorm(group_size=hidden_size)``, both accumulated in fp32."""
    rows = residual.shape[0]
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    if rows == 0:
        return combined, normalized
    _hc_combine_norm_kernel[(rows, hc_count)](
        block_output,
        residual,
        normed_residual,
        inject_weight,
        norm_weight,
        combined,
        normalized,
        block_output.stride(0),
        residual.stride(0),
        normed_residual.stride(0),
        combined.stride(0),
        normalized.stride(0),
        eps,
        1.0 / hc_count,
        HC=hc_count,
        HS=hidden_size,
        num_warps=8 if hidden_size >= 2048 else 4,
    )
    return combined, normalized
