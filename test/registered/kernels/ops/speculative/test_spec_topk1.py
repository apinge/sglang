from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="stage-b", runner_config="1-gpu-small-amd")

import unittest

import torch

from sglang.kernels.ops.speculative.topk1 import (
    draft_topk1_argmax_only,
    draft_topk1_from_ids,
    draft_topk1_postprocess,
    split_argmax,
    tp_sharded_argmax,
)
from sglang.test.test_utils import CustomTestCase


class _SimulatedTpGroup:
    """Single-process stand-in for a TP GroupCoordinator. The ranks run
    tp_sharded_argmax twice: a recording pass stores every rank's send buffer,
    and the replay pass gathers them in rank order."""

    def __init__(self, world_size: int, sends: dict, rank: int):
        self.world_size = world_size
        self.sends = sends
        self.rank = rank

    def all_gather_into_tensor(self, output, input):
        if len(self.sends) < self.world_size:
            self.sends[self.rank] = input.clone()
            output.zero_()
        else:
            output.copy_(torch.cat([self.sends[r] for r in range(self.world_size)]))


def _simulated_tp_argmax(logits: torch.Tensor, world_size: int, vocab_size: int):
    width = logits.shape[1] // world_size
    sends = {}
    results = []
    for _ in range(2):
        results = []
        for rank in range(world_size):
            start = rank * width
            results.append(
                tp_sharded_argmax(
                    logits[:, start : start + width].contiguous(),
                    vocab_start=start,
                    valid_cols=max(0, min(width, vocab_size - start)),
                    group=_SimulatedTpGroup(world_size, sends, rank),
                )
            )
    return results


def _make_logits_with_unique_argmax(
    batch_size: int,
    vocab_size: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn(
        (batch_size, vocab_size), dtype=dtype, device=device, generator=g
    )
    expected_index = (
        torch.arange(batch_size, dtype=torch.long, device=device) * 9973 + 17
    ) % vocab_size
    logits.scatter_(1, expected_index[:, None], 1000.0)
    return logits, expected_index[:, None]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestSpecTopk1Triton(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.device = torch.device("cuda")

    def test_draft_topk1_postprocess_matches_argmax_and_position_add(self):
        configs = [
            (1, 127, torch.float32),
            (4, 8192, torch.float16),
            (7, 8193, torch.bfloat16),
            (3, 50000, torch.float32),
        ]
        for batch_size, vocab_size, dtype in configs:
            with self.subTest(
                batch_size=batch_size, vocab_size=vocab_size, dtype=dtype
            ):
                logits, expected_index = _make_logits_with_unique_argmax(
                    batch_size,
                    vocab_size,
                    dtype=dtype,
                    device=self.device,
                    seed=vocab_size,
                )
                positions = torch.arange(
                    batch_size, dtype=torch.long, device=self.device
                )
                expected_positions = positions + 1

                topk_p, topk_index = draft_topk1_postprocess(logits, positions)

                torch.testing.assert_close(topk_index, expected_index, rtol=0, atol=0)
                torch.testing.assert_close(
                    topk_p,
                    torch.ones(
                        (batch_size, 1), dtype=torch.float32, device=self.device
                    ),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    positions, expected_positions, rtol=0, atol=0
                )

    def test_draft_topk1_masks_vocab_tail_and_nan(self):
        for vocab_size in (151666, 248320):
            cases = {
                "all_nan": torch.full(
                    (2, vocab_size),
                    float("nan"),
                    dtype=torch.float32,
                    device=self.device,
                ),
                "all_neg_inf": torch.full(
                    (2, vocab_size),
                    -float("inf"),
                    dtype=torch.float32,
                    device=self.device,
                ),
                "all_negative": torch.full(
                    (2, vocab_size),
                    -1.0,
                    dtype=torch.float32,
                    device=self.device,
                ),
            }
            partial_nan = (
                torch.arange(vocab_size, dtype=torch.float32, device=self.device)
                .remainder(97)
                .repeat(2, 1)
            )
            partial_nan[:, vocab_size // 2] = float("nan")
            cases["partial_nan"] = partial_nan

            for name, logits in cases.items():
                with self.subTest(vocab_size=vocab_size, case=name):
                    expected_logits = torch.where(
                        torch.isnan(logits),
                        torch.full_like(logits, -1e30),
                        logits,
                    )
                    expected_index = torch.argmax(expected_logits, dim=-1, keepdim=True)

                    topk_p, topk_index = draft_topk1_argmax_only(logits)

                    torch.testing.assert_close(
                        topk_index, expected_index, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        topk_p, torch.ones_like(topk_p), rtol=0, atol=0
                    )
                    self.assertTrue(torch.all(topk_index >= 0).item())
                    self.assertTrue(torch.all(topk_index < vocab_size).item())

    def test_draft_topk1_postprocess_can_write_draft_token_column(self):
        batch_size = 17
        # Multi-split vocab so the fused write composes with the split reduction.
        vocab_size = 50000
        logits, expected_index = _make_logits_with_unique_argmax(
            batch_size,
            vocab_size,
            dtype=torch.float32,
            device=self.device,
            seed=0,
        )
        positions = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        backing = torch.full((batch_size, 5), -1, dtype=torch.long, device=self.device)
        draft_tokens = backing[:, 1:4]

        topk_p, topk_index = draft_topk1_postprocess(
            logits, positions, draft_tokens, draft_token_column=2
        )

        torch.testing.assert_close(topk_index, expected_index, rtol=0, atol=0)
        torch.testing.assert_close(topk_p, torch.ones_like(topk_p), rtol=0, atol=0)
        # Exactly one backing column is written; both neighbors stay untouched.
        expected_backing = torch.full_like(backing, -1)
        expected_backing[:, 3] = expected_index[:, 0]
        torch.testing.assert_close(backing, expected_backing, rtol=0, atol=0)
        torch.testing.assert_close(
            positions, torch.ones_like(positions), rtol=0, atol=0
        )

    def test_row_strided_logits_view_matches_argmax(self):
        batch_size = 5
        vocab_size = 8193
        # Poison the padding columns: if the kernel used the dense vocab width
        # as the row stride it would read them and pick the wrong index.
        backing = torch.full(
            (batch_size, vocab_size + 64),
            2000.0,
            dtype=torch.float32,
            device=self.device,
        )
        logits, expected_index = _make_logits_with_unique_argmax(
            batch_size,
            vocab_size,
            dtype=torch.float32,
            device=self.device,
            seed=1,
        )
        backing[:, :vocab_size] = logits
        strided_logits = backing[:, :vocab_size]
        self.assertFalse(strided_logits.is_contiguous())
        positions = torch.zeros(batch_size, dtype=torch.long, device=self.device)

        topk_p, topk_index = draft_topk1_postprocess(strided_logits, positions)

        torch.testing.assert_close(topk_index, expected_index, rtol=0, atol=0)
        torch.testing.assert_close(topk_p, torch.ones_like(topk_p), rtol=0, atol=0)
        torch.testing.assert_close(
            positions, torch.ones_like(positions), rtol=0, atol=0
        )

    def test_empty_batch(self):
        logits = torch.empty((0, 1024), dtype=torch.float32, device=self.device)
        positions = torch.empty((0,), dtype=torch.long, device=self.device)
        draft_tokens = torch.empty((0, 3), dtype=torch.long, device=self.device)

        topk_p, topk_index = draft_topk1_postprocess(
            logits, positions, draft_tokens, draft_token_column=1
        )

        self.assertEqual(topk_p.shape, (0, 1))
        self.assertEqual(topk_index.shape, (0, 1))
        self.assertEqual(draft_tokens.numel(), 0)

    def test_non_contiguous_inputs_raise(self):
        logits = torch.empty((16, 4), dtype=torch.float32, device=self.device).t()
        positions = torch.arange(8, dtype=torch.long, device=self.device)[::2]

        with self.assertRaises(AssertionError):
            draft_topk1_postprocess(
                logits, torch.empty(4, dtype=torch.long, device=self.device)
            )
        with self.assertRaises(AssertionError):
            draft_topk1_postprocess(torch.empty((4, 16), device=self.device), positions)

    def test_tp_sharded_argmax_matches_gathered_split_argmax(self):
        configs = [
            # (rows, world_size, shard width, vocab_size, dtype)
            (3, 2, 124160, 248320, torch.bfloat16),
            (6, 2, 8193, 16000, torch.float32),
            (5, 4, 100, 333, torch.float16),
        ]
        for rows, world_size, width, vocab_size, dtype in configs:
            with self.subTest(world_size=world_size, width=width, dtype=dtype):
                g = torch.Generator(device=self.device).manual_seed(width)
                logits = torch.randn(
                    (rows, world_size * width), generator=g, device=self.device
                ).to(dtype)
                # Equal maxima on both sides of a rank boundary: lower id wins.
                logits[0, width - 1] = 100.0
                logits[0, width] = 100.0
                # NaN never wins; the maximum sits on the last valid column.
                logits[1, ::3] = float("nan")
                logits[1, vocab_size - 1] = 90.0
                # All -inf selects token 0 like a full-vocab argmax.
                logits[2] = float("-inf")
                # Padding past vocab_size must never win.
                logits[:, vocab_size:] = 1000.0
                expected = split_argmax(logits[:, :vocab_size].float())

                for got in _simulated_tp_argmax(logits, world_size, vocab_size):
                    torch.testing.assert_close(got, expected, rtol=0, atol=0)
                self.assertEqual(expected[0].item(), width - 1)
                self.assertEqual(expected[1].item(), vocab_size - 1)
                self.assertEqual(expected[2].item(), 0)

    def test_draft_topk1_from_ids_matches_postprocess_side_effects(self):
        batch_size = 9
        ids = torch.arange(batch_size, dtype=torch.long, device=self.device) * 7 + 3
        positions = torch.arange(batch_size, dtype=torch.long, device=self.device)
        backing = torch.full((batch_size, 4), -1, dtype=torch.long, device=self.device)

        topk_p, topk_index = draft_topk1_from_ids(
            ids, positions, backing, draft_token_column=2
        )

        torch.testing.assert_close(topk_index, ids[:, None], rtol=0, atol=0)
        torch.testing.assert_close(topk_p, torch.ones_like(topk_p), rtol=0, atol=0)
        expected_backing = torch.full_like(backing, -1)
        expected_backing[:, 2] = ids
        torch.testing.assert_close(backing, expected_backing, rtol=0, atol=0)
        torch.testing.assert_close(
            positions,
            torch.arange(1, batch_size + 1, dtype=torch.long, device=self.device),
            rtol=0,
            atol=0,
        )

        # Without positions/draft tokens only the top-k outputs are written.
        topk_p, topk_index = draft_topk1_from_ids(ids)
        torch.testing.assert_close(topk_index, ids[:, None], rtol=0, atol=0)
        torch.testing.assert_close(topk_p, torch.ones_like(topk_p), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
