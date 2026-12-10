"""Fused FP4 (E2M1) fake quantization of compressed K and V, one E4M3FN scale per 16 values.

Bit-exact with `torch_quant.fake_quant_compressed_kv` (about 20 elementwise/reduce launches
per tensor) in one launch for K and V:
  amax = |x|.amax(16-block); scale = e4m3fn(clamp(amax / 6, 2**-9, 448));
  y = round_fp4(clamp(x / scale, -6, 6)) * scale, rounded to x.dtype,
where round_fp4 snaps to the e2m1 grid with round-half-to-even.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _fq_block(x):
    amax = tl.max(tl.abs(x), axis=2, keep_dims=True)
    scale = tl.minimum(tl.maximum(amax * (1.0 / 6.0), 2.0**-9), 448.0)
    scale = scale.to(tl.float8e4nv).to(tl.float32)
    s = tl.minimum(tl.maximum(tl.math.div_rn(x, scale), -6.0), 6.0)
    mag = tl.abs(s)
    step = tl.where(mag < 2.0, 0.5, tl.where(mag < 4.0, 1.0, 2.0))
    sign = (s > 0).to(tl.float32) - (s < 0).to(tl.float32)
    return libdevice.rint(mag / step) * step * sign * scale


@triton.jit
def _fake_quant_kv_kernel(
    k_ptr,
    v_ptr,
    ko_ptr,
    vo_ptr,
    rows,
    k_stride,
    v_stride,
    D: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    which = tl.program_id(1)
    offs_m = pid * ROWS + tl.arange(0, ROWS)
    offs_d = tl.arange(0, D)
    mask = offs_m[:, None] < rows
    if which == 0:
        x = tl.load(
            k_ptr + offs_m[:, None] * k_stride + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        y = tl.reshape(_fq_block(tl.reshape(x, (ROWS, D // 16, 16))), (ROWS, D))
        tl.store(
            ko_ptr + offs_m[:, None] * D + offs_d[None, :],
            y.to(ko_ptr.dtype.element_ty),
            mask=mask,
        )
    else:
        x = tl.load(
            v_ptr + offs_m[:, None] * v_stride + offs_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        y = tl.reshape(_fq_block(tl.reshape(x, (ROWS, D // 16, 16))), (ROWS, D))
        tl.store(
            vo_ptr + offs_m[:, None] * D + offs_d[None, :],
            y.to(vo_ptr.dtype.element_ty),
            mask=mask,
        )


def fake_quant_compressed_kv_fused_supported(k: torch.Tensor, v: torch.Tensor) -> bool:
    return (
        k.is_cuda
        and k.dim() == 2
        and v.dim() == 2
        and k.shape == v.shape
        and k.dtype == v.dtype
        and k.dtype in (torch.bfloat16, torch.float16)
        and k.stride(1) == 1
        and v.stride(1) == 1
        and k.shape[1] % 16 == 0
        and triton.next_power_of_2(k.shape[1]) == k.shape[1]
    )


def fake_quant_compressed_kv_fused(k: torch.Tensor, v: torch.Tensor):
    rows, d = k.shape
    ko = torch.empty((rows, d), dtype=k.dtype, device=k.device)
    vo = torch.empty((rows, d), dtype=v.dtype, device=v.device)
    if rows == 0:
        return ko, vo
    block_rows = max(1, min(16, 4096 // d))
    _fake_quant_kv_kernel[(triton.cdiv(rows, block_rows), 2)](
        k,
        v,
        ko,
        vo,
        rows,
        k.stride(0),
        v.stride(0),
        D=d,
        ROWS=block_rows,
        num_warps=4,
    )
    return ko, vo
