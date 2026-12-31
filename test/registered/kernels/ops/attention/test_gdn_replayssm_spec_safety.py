"""Accepted GDN prefixes exclude rejected nonfinite drafts and slotless rows.

Backport of the numerical/cursor contracts in upstream #46185, using the
legacy kernel API directly rather than its newer DFLASH backend fixture.
"""

import sys

import pytest
import torch
from sglang.kernels.ops.attention.fla.gdn_replayssm_spec_decode import (
    commit_gdn_replayssm_circular,
    commit_gdn_replayssm_spec,
    gdn_replayssm_spec_decode,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def test_slotless_rows_do_not_advance_cursors():
    # Upstream TestGDNReplaySSMSpecCursors: ring rows and state slots differ.
    def cursor(values, dtype):
        result = torch.zeros(12, dtype=dtype, device="cuda")
        for row, value in values.items():
            result[row] = value
        return result

    wp = cursor({3: 2, 5: 1, 7: 4, 11: 6}, torch.int32)
    base = cursor({3: 5, 5: 3, 7: 14, 9: 9, 11: 1}, torch.int32)
    flush = cursor({5: 1, 7: 1, 11: 1}, torch.int8)
    expected = [t.clone() for t in (wp, base, flush)]
    commit_gdn_replayssm_spec(
        write_pos=wp,
        cache_base=base,
        is_flush=flush,
        num_accepted=torch.tensor([3, 2, 8, 1], device="cuda"),
        replay_indices=torch.tensor([3, 5, 7, 9], device="cuda"),
        state_batch_indices=torch.tensor([2, -1, 4, -1], device="cuda"),
        max_cache_len=16,
        max_spec_len=8,
        fold_every_commit=True,
        null_block_id=-1,
    )
    for value, row3, row7 in zip(expected, (5, 5, 1), (8, 2, 1)):
        value[3], value[7] = row3, row7
    for actual, want in zip((wp, base, flush), expected):
        torch.testing.assert_close(actual, want, rtol=0, atol=0)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("poison", [float("nan"), float("inf"), -float("inf")])
def test_rejected_drafts_cannot_change_accepted_prefix(state_dtype, poison):
    # Qwen3.8 TP4 heads; a four-token MTP window with different accepted lengths.
    # Run across capacity folds and wraparound, including verifies with history.
    torch.manual_seed(2026)
    batch, width, h, hv, dim, length = 3, 4, 4, 12, 128, 16
    slots, rows = 7, 6
    state_indices = torch.tensor([2, 4, 1], device="cuda", dtype=torch.int32)
    replay_indices = torch.tensor([3, 1, 4], device="cuda", dtype=torch.int32)
    accepted = torch.tensor([1, 3, 4], device="cuda", dtype=torch.int32)
    qsl = torch.arange(0, (batch + 1) * width, width, device="cuda", dtype=torch.int32)

    def rand(*shape, dtype=torch.bfloat16):
        return (torch.randn(*shape, device="cuda") * 0.2).to(dtype)

    initial = rand(1, slots, hv, dim, dim, dtype=state_dtype)

    def arm():
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(*shape, device="cuda", dtype=dtype)

        return {
            "checkpoint_state": initial.clone(),
            "d_cache": zeros(1, rows, hv, length, dim),
            "k_cache": zeros(1, rows, h, length, dim),
            "g_cache": zeros(1, rows, hv, length, dtype=torch.float32),
            "d_residual_cache": zeros(1, rows, hv, length, dim),
            "k_residual_cache": zeros(1, rows, h, length, dim),
            "write_pos": zeros(rows, dtype=torch.int32),
            "cache_base": zeros(rows, dtype=torch.int32),
            "is_flush": zeros(rows, dtype=torch.int8),
        }

    clean, poisoned = arm(), arm()
    a_log, dt_bias = rand(hv, dtype=torch.float32), rand(hv)
    for step in range(20):
        inputs = {
            "q": rand(batch * width, h, dim),
            "k": rand(batch * width, h, dim),
            "v": rand(batch * width, hv, dim),
            "a": rand(batch * width, hv),
            "b": rand(batch * width, hv),
        }
        bad = {name: value.clone() for name, value in inputs.items()}
        if step % 2 == 0:
            for i, count in enumerate([1, 3, 4]):
                for value in bad.values():
                    value[i * width + count : (i + 1) * width] = poison

        outputs = []
        for state, window in ((clean, inputs), (poisoned, bad)):
            out = torch.empty_like(window["v"])
            gdn_replayssm_spec_decode(
                **window,
                A_log=a_log,
                dt_bias=dt_bias,
                checkpoint_state=state["checkpoint_state"][0],
                d_cache=state["d_cache"][0],
                k_cache=state["k_cache"][0],
                g_cache=state["g_cache"][0],
                rawv_cache=state["d_residual_cache"][0],
                rawk_cache=state["k_residual_cache"][0],
                beta_cache=None,
                out=out,
                query_start_loc=qsl,
                ssm_state_indices=state_indices,
                replay_indices=replay_indices,
                write_pos=state["write_pos"],
                cache_base=state["cache_base"],
                is_flush=state["is_flush"],
                max_cache_len=length,
                max_spec_len=width,
                null_block_id=-1,
                launch_mode="verify",
            )
            outputs.append(out)
        for i, count in enumerate([1, 3, 4]):
            count = count if step % 2 == 0 else width
            prefix = slice(i * width, i * width + count)
            assert torch.isfinite(outputs[1][prefix]).all()
            torch.testing.assert_close(
                outputs[1][prefix], outputs[0][prefix], rtol=0, atol=0
            )

        for state in (clean, poisoned):
            commit_gdn_replayssm_spec(
                write_pos=state["write_pos"],
                cache_base=state["cache_base"],
                is_flush=state["is_flush"],
                num_accepted=accepted,
                replay_indices=replay_indices,
                state_batch_indices=state_indices,
                max_cache_len=length,
                max_spec_len=width,
                fold_every_commit=state_dtype != torch.float32,
                null_block_id=-1,
            )
            commit_gdn_replayssm_circular(
                **state,
                state_batch_indices=state_indices,
                replay_indices=replay_indices,
                accept_lens=accepted,
                null_block_id=-1,
            )
        for name in ("checkpoint_state", "write_pos", "cache_base", "is_flush"):
            torch.testing.assert_close(poisoned[name], clean[name], rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
