"""A QSA model's chunked prefill must cut on its compress_ratio groups: the
compressed-index write plan asserts every chunked extend starts on one."""

import unittest
from types import SimpleNamespace

from sglang.srt.managers.scheduler import Scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _qsa_text_config(ratio):
    return SimpleNamespace(
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=512 * ratio,
        indexer_compress_ratio=ratio,
    )


def _align(hf_config, existing=None):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.model_config = SimpleNamespace(hf_config=hf_config)
    scheduler.truncation_align_size = existing
    scheduler.init_qsa_truncation_align()
    return scheduler.truncation_align_size


class TestQsaTruncationAlign(CustomTestCase):
    def test_qsa_model_cuts_on_compress_ratio(self):
        config = SimpleNamespace(text_config=_qsa_text_config(4))
        self.assertEqual(_align(config), 4)

    def test_keeps_existing_alignment_with_lcm(self):
        config = SimpleNamespace(text_config=_qsa_text_config(4))
        self.assertEqual(_align(config, existing=4096), 4096)
        self.assertEqual(_align(config, existing=6), 12)

    def test_other_models_unchanged(self):
        config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=2048))
        self.assertIsNone(_align(config))
        self.assertEqual(_align(config, existing=4096), 4096)


if __name__ == "__main__":
    unittest.main()
