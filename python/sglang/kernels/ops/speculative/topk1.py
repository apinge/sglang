from __future__ import annotations

import torch
import triton
import triton.language as tl

_DRAFT_TOPK1_BLOCK = 8192


@triton.jit
def _draft_topk1_partial_argmax_kernel(
    logits,
    partial_vals,
    partial_indices,
    logits_row_stride,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # int64 row base: row * stride overflows int32 once bs * vocab reaches 2^31.
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    offsets = split * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < vocab_size
    vals = tl.load(
        logits + row * logits_row_stride + offsets,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    # Keep NaNs on valid lanes from selecting the masked tail.
    vals = tl.where(vals == vals, vals, -1e30)

    max_val = tl.max(vals, axis=0)
    local_index = tl.argmax(vals, axis=0)
    out_offset = row * num_splits + split
    tl.store(partial_vals + out_offset, max_val)
    tl.store(partial_indices + out_offset, split * BLOCK + local_index)


@triton.jit
def _draft_topk1_finalize_kernel(
    partial_vals,
    partial_indices,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    num_splits: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_splits
    vals = tl.load(
        partial_vals + row * num_splits + offsets,
        mask=mask,
        other=-float("inf"),
    )

    split = tl.argmax(vals, axis=0)
    index = tl.load(partial_indices + row * num_splits + split).to(tl.int64)
    tl.store(topk_index + row, index)
    tl.store(topk_p + row, 1.0)
    if WRITE_DRAFT_TOKEN:
        tl.store(draft_tokens + row * draft_tokens_stride + draft_token_column, index)

    position = tl.load(positions + row)
    tl.store(positions + row, position + 1)


def draft_topk1_postprocess(
    next_token_logits: torch.Tensor,
    positions: torch.Tensor,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
):
    """Argmax draft logits for topk=1 and advance positions.

    PyTorch eager argmax reduces each row with too little parallelism for the
    GLM/DSV4 vocab widths in CUDA graph replay. This split reduction exposes
    the vocab dimension across CTAs, then finalizes one token per row.

    If ``draft_tokens`` is given, the finalize kernel also stores the argmax
    into ``draft_tokens[:, draft_token_column]``, mutating the caller-owned
    buffer in place. ``topk_p`` is returned as constant 1.0: topk=1 drafting
    is greedy and the chain probabilities are unused downstream.
    """
    assert next_token_logits.ndim == 2
    assert next_token_logits.stride(1) == 1
    assert positions.ndim == 1
    assert positions.is_contiguous()
    assert positions.shape[0] == next_token_logits.shape[0]
    assert positions.device == next_token_logits.device
    write_draft_token = draft_tokens is not None
    if write_draft_token:
        assert draft_tokens.ndim == 2
        assert draft_tokens.dtype == torch.long
        assert draft_tokens.device == next_token_logits.device
        assert draft_tokens.shape[0] == next_token_logits.shape[0]
        assert draft_tokens.stride(1) == 1
        assert 0 <= draft_token_column < draft_tokens.shape[1]

    bs, vocab_size = next_token_logits.shape
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=next_token_logits.device)
    topk_index = torch.empty(
        (bs, 1), dtype=torch.int64, device=next_token_logits.device
    )
    if bs == 0:
        return topk_p, topk_index

    block = _DRAFT_TOPK1_BLOCK
    num_splits = triton.cdiv(vocab_size, block)
    partial_vals = torch.empty(
        (bs, num_splits), dtype=torch.float32, device=next_token_logits.device
    )
    partial_indices = torch.empty(
        (bs, num_splits), dtype=torch.int32, device=next_token_logits.device
    )

    _draft_topk1_partial_argmax_kernel[(bs, num_splits)](
        next_token_logits,
        partial_vals,
        partial_indices,
        next_token_logits.stride(0),
        vocab_size,
        num_splits,
        BLOCK=block,
        num_warps=8,
    )
    # Dummy operand for the disabled draft-token slot: the pointer must be
    # valid even though the kernel never dereferences it (gated off by
    # WRITE_DRAFT_TOKEN).
    _draft_topk1_finalize_kernel[(bs,)](
        partial_vals,
        partial_indices,
        topk_p,
        topk_index,
        positions,
        draft_tokens if write_draft_token else topk_index,
        draft_tokens.stride(0) if write_draft_token else 0,
        draft_token_column,
        num_splits,
        WRITE_DRAFT_TOKEN=write_draft_token,
        BLOCK=triton.next_power_of_2(num_splits),
        num_warps=1,
    )
    return topk_p, topk_index


def draft_topk1_argmax_only(next_token_logits: torch.Tensor):
    """Select top-k=1 without mutating caller-owned positions."""
    # The upstream finalizer always advances positions. Draft-extend has already
    # consumed its positions, so absorb that side effect in a discarded buffer.
    scratch_positions = torch.zeros(
        next_token_logits.shape[0],
        dtype=torch.long,
        device=next_token_logits.device,
    )
    return draft_topk1_postprocess(next_token_logits, scratch_positions)


def split_argmax(logits: torch.Tensor) -> torch.Tensor:
    """Row argmax [rows] int64 (first maximum) with the vocab split across CTAs."""
    # The finalizer's position increment lands in a discarded buffer.
    scratch_positions = torch.empty(
        logits.shape[0], dtype=torch.long, device=logits.device
    )
    return draft_topk1_postprocess(logits, scratch_positions)[1].view(-1)


@triton.jit
def _tp_argmax_partial_kernel(
    logits,
    partial_vals,
    partial_ids,
    logits_row_stride,
    valid_cols,
    vocab_start,
    num_splits: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # _draft_topk1_partial_argmax_kernel over one rank's vocab shard, emitting
    # global token ids.
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    offsets = split * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(
        logits + row * logits_row_stride + offsets,
        mask=offsets < valid_cols,
        other=-float("inf"),
    ).to(tl.float32)
    vals = tl.where(vals == vals, vals, -1e30)
    out_offset = row * num_splits + split
    tl.store(partial_vals + out_offset, tl.max(vals, axis=0))
    tl.store(
        partial_ids + out_offset,
        vocab_start + split * BLOCK + tl.argmax(vals, axis=0),
    )


@triton.jit
def _tp_argmax_finalize_kernel(
    gathered_vals,
    gathered_ids,
    out,
    rank_stride,
    num_splits: tl.constexpr,
    num_candidates: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Candidates are read rank-major, i.e. in ascending vocab order, so the
    # first maximum wins exactly as in a full-vocab argmax.
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    offsets = (c // num_splits) * rank_stride + row * num_splits + c % num_splits
    vals = tl.load(
        gathered_vals + offsets, mask=c < num_candidates, other=-float("inf")
    )
    best = tl.argmax(vals, axis=0)
    best_offset = (
        (best // num_splits) * rank_stride + row * num_splits + best % num_splits
    )
    tl.store(out + row, tl.load(gathered_ids + best_offset).to(tl.int64))


def tp_sharded_argmax(
    local_logits: torch.Tensor, *, vocab_start: int, valid_cols: int, group
) -> torch.Tensor:
    """Full-vocab row argmax of TP vocab-parallel logits without gathering them.

    ``local_logits`` is this rank's [rows, shard] slice, whose column 0 is
    token ``vocab_start``; columns at or past ``valid_cols`` are padding.
    The ranks exchange one (max, token id) pair per 8192-column split instead
    of the logits, and all return the same [rows] int64 ids, identical to
    ``split_argmax`` over the gathered logits (first maximum, NaN never wins).
    ``group`` is the GroupCoordinator that shards the LM head.
    """
    assert local_logits.ndim == 2
    assert local_logits.stride(1) == 1
    rows, width = local_logits.shape
    device = local_logits.device
    out = torch.empty((rows,), dtype=torch.int64, device=device)
    if rows == 0:
        return out

    block = _DRAFT_TOPK1_BLOCK
    num_splits = triton.cdiv(width, block)
    # Values and ids share one buffer so a single collective moves both; the
    # ids travel as raw int32 bits (the gather is a byte copy).
    send = torch.empty((2, rows, num_splits), dtype=torch.float32, device=device)
    _tp_argmax_partial_kernel[(rows, num_splits)](
        local_logits,
        send[0],
        send[1].view(torch.int32),
        local_logits.stride(0),
        valid_cols,
        vocab_start,
        num_splits,
        BLOCK=block,
        num_warps=8,
    )
    world_size = group.world_size
    gathered = torch.empty(
        (world_size * send.numel(),), dtype=torch.float32, device=device
    )
    group.all_gather_into_tensor(gathered, send.view(-1))
    num_candidates = world_size * num_splits
    _tp_argmax_finalize_kernel[(rows,)](
        gathered,
        gathered.view(torch.int32)[rows * num_splits :],
        out,
        send.numel(),
        num_splits,
        num_candidates,
        BLOCK=triton.next_power_of_2(num_candidates),
        num_warps=1,
    )
    return out


@triton.jit
def _draft_topk1_from_ids_kernel(
    ids,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    rows,
    ADVANCE_POSITIONS: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < rows
    index = tl.load(ids + offsets, mask=mask)
    tl.store(topk_index + offsets, index, mask=mask)
    tl.store(topk_p + offsets, 1.0, mask=mask)
    if WRITE_DRAFT_TOKEN:
        tl.store(
            draft_tokens + offsets * draft_tokens_stride + draft_token_column,
            index,
            mask=mask,
        )
    if ADVANCE_POSITIONS:
        position = tl.load(positions + offsets, mask=mask)
        tl.store(positions + offsets, position + 1, mask=mask)


def draft_topk1_from_ids(
    ids: torch.Tensor,
    positions: torch.Tensor | None = None,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
):
    """``draft_topk1_postprocess`` for drafts whose argmax ids are precomputed.

    Takes the [rows] int64 ids of ``tp_sharded_argmax`` and has the same side
    effects: ``positions`` (if given) advance by one and ``draft_tokens`` (if
    given) receive the ids in ``draft_token_column``.
    """
    assert ids.ndim == 1 and ids.dtype == torch.int64 and ids.is_contiguous()
    rows = ids.shape[0]
    advance_positions = positions is not None
    if advance_positions:
        assert positions.shape == ids.shape and positions.is_contiguous()
    write_draft_token = draft_tokens is not None
    if write_draft_token:
        assert draft_tokens.ndim == 2 and draft_tokens.dtype == torch.long
        assert draft_tokens.shape[0] == rows and draft_tokens.stride(1) == 1
        assert 0 <= draft_token_column < draft_tokens.shape[1]

    topk_p = torch.empty((rows, 1), dtype=torch.float32, device=ids.device)
    topk_index = torch.empty((rows, 1), dtype=torch.int64, device=ids.device)
    if rows == 0:
        return topk_p, topk_index
    block = 256
    _draft_topk1_from_ids_kernel[(triton.cdiv(rows, block),)](
        ids,
        topk_p,
        topk_index,
        positions if advance_positions else ids,
        draft_tokens if write_draft_token else ids,
        draft_tokens.stride(0) if write_draft_token else 0,
        draft_token_column,
        rows,
        ADVANCE_POSITIONS=advance_positions,
        WRITE_DRAFT_TOKEN=write_draft_token,
        BLOCK=block,
        num_warps=4,
    )
    return topk_p, topk_index
