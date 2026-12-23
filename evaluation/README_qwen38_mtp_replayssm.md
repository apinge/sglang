# Qwen3.8 Flash Next: MTP ReplaySSM on MI308X

The launcher `launch_qwen38_flash_next_fp8_mi308x_pure_tp_4_or_8_or_2.sh`
defaults to MTP with compact ReplaySSM, FP32 SSM state, a 16-entry ring and
Triton linear decode/verify/prefill. Full attention and MoE retain their AITER
backends. Compressed QSA uses page size 64; ReplaySSM selects `extra_buffer`
for radix checkpoints.

| Environment | Effective behavior |
|---|---|
| Defaults: `MTP=1 ENABLE_LINEAR_REPLAYSSM=1` | MTP 3/1/4 + `--enable-linear-replayssm-spec`; Triton linear backends |
| `MTP=1 ENABLE_LINEAR_REPLAYSSM=0` | Ordinary MTP; existing AITER linear backend defaults |
| `MTP=0` | Ordinary inference without MTP or ReplaySSM spec, even if the replay switch is left at 1 |

`MTP=0` does not enable the separate `--enable-linear-replayssm` decode-ring
protocol. The two ReplaySSM protocols are not interchangeable.

```bash
# TP2, MTP + ReplaySSM (defaults). Choose your available GPUs.
HIP_VISIBLE_DEVICES=6,7 CUDA_VISIBLE_DEVICES=6,7 TP_SIZE=2 \
  bash evaluation/launch_qwen38_flash_next_fp8_mi308x_pure_tp_4_or_8_or_2.sh

# Original MTP path; ReplaySSM disabled.
ENABLE_LINEAR_REPLAYSSM=0 TP_SIZE=2 \
  bash evaluation/launch_qwen38_flash_next_fp8_mi308x_pure_tp_4_or_8_or_2.sh

# Without MTP. No replay-specific flags are added.
MTP=0 TP_SIZE=2 \
  bash evaluation/launch_qwen38_flash_next_fp8_mi308x_pure_tp_4_or_8_or_2.sh
```

For TP4 set `TP_SIZE=4` and expose four GPUs. `PORT`, `MAX_RUNNING_REQUESTS`,
`CUDA_GRAPH_MAX_BS_DECODE` and `LINEAR_REPLAYSSM_CACHE_LEN` remain adjustable.
Ring length must be a power of two, at least 8 for this four-token verify
window. The default is 16, not a measured optimum for every workload.
`LINEAR_ATTN_PREFILL_BACKEND=aiter` can independently select AITER prefill.
Extra CLI arguments are appended last and may override launcher defaults.

The replay-off example restores the AITER defaults; it is not a controlled
Triton ReplaySSM A/B by itself. To keep all three linear backends identical
for an off/on comparison, append these flags to both runs:

```text
--linear-attn-decode-backend triton
--linear-attn-verify-backend triton
--linear-attn-prefill-backend triton
--mamba-radix-cache-strategy extra_buffer
```

## Backported correctness fixes

- Fork [#110](https://github.com/apinge/sglang/pull/110): commit PLE n-gram and
  short-conv state before the GDN ReplaySSM branches return.
- Upstream [#46185](https://github.com/sgl-project/sglang/pull/46185), partial
  cherry-pick: isolate rejected nonfinite drafts, mask uncommitted ring loads,
  and leave cursors unchanged for rows without a state slot. The legacy MTP
  caller passes state indices. DFLASH/DSPARK and unified-memory changes are
  outside this backport.
- Upstream [#42688](https://github.com/sgl-project/sglang/pull/42688): prevent
  later accepted history from contaminating a shorter tracked prefix.

GPU regressions:

```bash
HIP_VISIBLE_DEVICES=6 CUDA_VISIBLE_DEVICES=6 PYTHONPATH=python \
  python -m pytest -q \
  test/registered/kernels/ops/attention/test_gdn_replayssm_spec_safety.py \
  test/registered/kernels/ops/attention/test_gdn_replayssm_compact_commit.py

PYTHONPATH=python python -m pytest -q \
  test/registered/unit/spec/test_replayssm_ple_commit.py
```

Local validation on MI308X/gfx942 (2026-12-23): 118 GPU regressions and 25 PLE
CPU cases passed. Pre-fix negative controls reproduced stale-ring checkpoint
contamination and rejected-draft contamination of accepted outputs.
All eight TP2/TP4 × MTP on/off × ReplaySSM on/off launcher argument combinations
passed an argv capture check.

Qwen3.8 Flash Next PTPC FP8 with BF16 PLE was also served at TP2, FP32 SSM,
page64, radix `extra_buffer`, graph enabled, and max-running 32:

| Configuration | Basic requests | Long JSON generation | Prefix reuse |
|---|---:|---|---|
| Default MTP + ReplaySSM, Triton linear backends | 8/8 passed | 570 tokens, correct array of integers 1–128 | 4096 cached tokens |
| `MTP=0`, AITER linear backends | 8/8 passed | 570 tokens, correct array of integers 1–128 | 4096 cached tokens |

The basic requests cover arithmetic, JSON, a 4K-token shared prefix and four
concurrent requests. These are functional smoke checks, not a throughput
comparison or a full model quality evaluation. TP4 was checked only at the
launcher argument level.

These fixes do not add pending-history materialization for mixed-chunk
prefill, streaming-session extends or CPU retraction. Those paths need their
own integration; do not infer their correctness from an ordinary MTP smoke
test. Mixed chunk and streaming sessions are off by default in this base.
