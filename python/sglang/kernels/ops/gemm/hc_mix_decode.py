"""HC low-rank mix for decode/verify row counts on ROCm (Qwen4 GatedResidual, hc=4, lowrank=256).

out[m, j] = mean_g sigmoid((silu((x @ Wd^T)[m] / hc) @ Wu^T)[m, g*HS + j]) * x[m, g*HS + j]

Three kernels, no atomics, so the result is deterministic:
1. split-K down projection -> FP32 partials P[split, rows, R]
2. fixed-order sum over splits, silu(a / hc), BF16 round (as `fused_hc_mix` does) -> t[rows, R]
3. up projection, sigmoid gate, mean over the hc streams -> out[rows, HS]
Kernel boundaries replace `fused_hc_mix`'s grid barrier: on MI300 every XCD has its own L2,
so agent-scope acquire/release inside one kernel costs L2 writeback/invalidate.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _hc_down_dot_kernel(
    x_ptr,
    w_ptr,
    p_ptr,
    rows,
    K: tl.constexpr,
    R: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT: tl.constexpr,
):
    nb = tl.program_id(0)
    s = tl.program_id(1)
    K_SPLIT: tl.constexpr = K // SPLIT
    offs_m = tl.arange(0, ROWS)
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < rows
    acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
    for kk in range(0, K_SPLIT, BLOCK_K):
        k = s * K_SPLIT + kk + offs_k
        xt = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :], mask=mask_m[:, None], other=0.0
        )
        w = tl.load(w_ptr + offs_n[:, None] * K + k[None, :])
        acc = tl.dot(xt, tl.trans(w), acc)
    tl.store(
        p_ptr + (s * rows + offs_m[:, None]) * R + offs_n[None, :],
        acc,
        mask=mask_m[:, None],
    )


@triton.jit
def _hc_down_gemv_kernel(
    x_ptr,
    w_ptr,
    p_ptr,
    rows,
    K: tl.constexpr,
    R: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT: tl.constexpr,
):
    nb = tl.program_id(0)
    s = tl.program_id(1)
    K_SPLIT: tl.constexpr = K // SPLIT
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    for m in range(ROWS):
        if m < rows:
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for kk in range(0, K_SPLIT, BLOCK_K):
                k = s * K_SPLIT + kk + offs_k
                w = tl.load(w_ptr + offs_n[:, None] * K + k[None, :]).to(tl.float32)
                xv = tl.load(x_ptr + m * K + k).to(tl.float32)
                acc += tl.sum(w * xv[None, :], axis=1)
            tl.store(p_ptr + (s * rows + m) * R + offs_n, acc)


@triton.jit
def _hc_reduce_silu_kernel(
    p_ptr,
    t_ptr,
    rows,
    inv_hc,
    R: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
    a = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for s in range(SPLIT):
        a += tl.load(p_ptr + (s * rows + m) * R + offs)
    a = a * inv_hc
    tl.store(t_ptr + m * R + offs, (a * tl.sigmoid(a)).to(t_ptr.dtype.element_ty))


@triton.jit
def _hc_up_dot_kernel(
    x_ptr,
    w_ptr,
    t_ptr,
    out_ptr,
    rows,
    inv_hc,
    R: tl.constexpr,
    HC: tl.constexpr,
    HS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    jb = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    offs_r = tl.arange(0, R)
    mask_m = offs_m < rows
    t = tl.load(
        t_ptr + offs_m[:, None] * R + offs_r[None, :], mask=mask_m[:, None], other=0.0
    )
    offs_j = jb * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_g = tl.arange(0, HC)
    gj = tl.reshape(offs_g[:, None] * HS + offs_j[None, :], (HC * BLOCK_J,))
    w = tl.load(w_ptr + gj[:, None] * R + offs_r[None, :])
    acc = tl.dot(t, tl.trans(w))
    gate = tl.sigmoid(tl.reshape(acc, (ROWS, HC, BLOCK_J)))
    xg = tl.load(
        x_ptr
        + offs_m[:, None, None] * (HC * HS)
        + offs_g[None, :, None] * HS
        + offs_j[None, None, :],
        mask=mask_m[:, None, None],
        other=0.0,
    ).to(tl.float32)
    out = tl.sum(gate * xg, axis=1) * inv_hc
    tl.store(
        out_ptr + offs_m[:, None] * HS + offs_j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )


@triton.jit
def _hc_up_gemv_reduce_kernel(
    x_ptr,
    w_ptr,
    p_ptr,
    out_ptr,
    inv_hc,
    R: tl.constexpr,
    HC: tl.constexpr,
    HS: tl.constexpr,
    BLOCK_J: tl.constexpr,
    SPLIT: tl.constexpr,
):
    # One row: every program re-sums the SPLIT partials (SPLIT * R floats) instead of a reduce launch.
    jb = tl.program_id(0)
    offs_r = tl.arange(0, R)
    offs_j = jb * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_g = tl.arange(0, HC)
    gj = offs_g[:, None] * HS + offs_j[None, :]
    w = tl.load(w_ptr + gj[:, :, None] * R + offs_r[None, None, :]).to(tl.float32)
    a = tl.zeros((R,), dtype=tl.float32)
    for s in range(SPLIT):
        a += tl.load(p_ptr + s * R + offs_r)
    a = a * inv_hc
    t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty).to(tl.float32)
    gate = tl.sigmoid(tl.sum(w * t[None, None, :], axis=2))
    xg = tl.load(x_ptr + gj).to(tl.float32)
    out = tl.sum(gate * xg, axis=0) * inv_hc
    tl.store(out_ptr + offs_j, out.to(out_ptr.dtype.element_ty))


# Graph-timed on MI308X over the 81 Qwen4-35B-A3B HC weight pairs (rows > 1; one row has its own path).
# (max_rows, down: BLOCK_N, BLOCK_K, SPLIT, warps; up: BLOCK_J, warps)
_CONFIGS = (
    (32, (32, 128, 32, 2), (4, 1)),
    (64, (32, 256, 16, 4), (32, 4)),
    (128, (32, 256, 8, 4), (32, 8)),
)
HC_MIX_DECODE_MAX_ROWS = _CONFIGS[-1][0]


def hc_mix_decode_supported(
    x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, hc: int, hs: int
) -> bool:
    if x.dim() != 2:
        return False
    rows, k = x.shape
    return (
        torch.version.hip is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and w_down.dtype == x.dtype
        and w_up.dtype == x.dtype
        and 0 < rows <= HC_MIX_DECODE_MAX_ROWS
        and hc == 4
        and k == hc * hs
        and k % 4096 == 0
        and tuple(w_down.shape) == (256, k)
        and tuple(w_up.shape) == (k, 256)
        and x.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def hc_mix_decode(
    x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, hc: int, hs: int
) -> torch.Tensor:
    rows, k = x.shape
    r = w_down.shape[0]
    if rows == 1:
        # 2 launches: the up kernel re-sums the 8 partials (saves the reduce launch).
        split = 8
        p = torch.empty((split, 1, r), dtype=torch.float32, device=x.device)
        out = torch.empty((1, hs), dtype=x.dtype, device=x.device)
        _hc_down_gemv_kernel[(r // 2, split)](
            x,
            w_down,
            p,
            1,
            K=k,
            R=r,
            ROWS=1,
            BLOCK_N=2,
            BLOCK_K=1024,
            SPLIT=split,
            num_warps=1,
            num_stages=1,
        )
        _hc_up_gemv_reduce_kernel[(hs // 4,)](
            x,
            w_up,
            p,
            out,
            1.0 / hc,
            R=r,
            HC=hc,
            HS=hs,
            BLOCK_J=4,
            SPLIT=split,
            num_warps=4,
            num_stages=1,
        )
        return out
    (bn, bk, split, dw), (bj, uw) = next((d, u) for m, d, u in _CONFIGS if rows <= m)
    p = torch.empty((split, rows, r), dtype=torch.float32, device=x.device)
    t = torch.empty((rows, r), dtype=x.dtype, device=x.device)
    out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
    rows_pad = max(16, triton.next_power_of_2(rows))
    _hc_down_dot_kernel[(r // bn, split)](
        x,
        w_down,
        p,
        rows,
        K=k,
        R=r,
        ROWS=rows_pad,
        BLOCK_N=bn,
        BLOCK_K=bk,
        SPLIT=split,
        num_warps=dw,
        num_stages=1,
    )
    _hc_reduce_silu_kernel[(rows, r // 64)](
        p, t, rows, 1.0 / hc, R=r, SPLIT=split, BLOCK_R=64, num_warps=1
    )
    _hc_up_dot_kernel[(hs // bj,)](
        x,
        w_up,
        t,
        out,
        rows,
        1.0 / hc,
        R=r,
        HC=hc,
        HS=hs,
        ROWS=rows_pad,
        BLOCK_J=bj,
        num_warps=uw,
        num_stages=1,
    )
    return out
