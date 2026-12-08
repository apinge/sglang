#!/usr/bin/env bash
# Qwen4-35B-A3B PTPC FP8, MI308X TP1; launch parameters from /opt/tp1.md.
# Example: QWEN4_GPU_IDS=4 bash evaluation/launch_qwen4_35b_a3b_fp8_mi308x_tp1.sh
set -euo pipefail
# In Docker image that ships both pure SGLang and the ATOM sglang plugin,
# By default, during the sglang server launch, ATOM sglang plugin will be loaded automatically.
# We can force pure SGLang by setting following environment variables at beginning of launch script:
# - SGLANG_PLUGINS=none: allowlist matches no plugin, so none are loaded
# - unsetting external model/mm processor package overrides from ATOM sglang plugin
export SGLANG_PLUGINS=none
unset SGLANG_EXTERNAL_MODEL_PACKAGE
unset SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE

export HIP_VISIBLE_DEVICES="${QWEN4_GPU_IDS:-6,7}"
export CUDA_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES}"
unset ROCR_VISIBLE_DEVICES
export PYTHONPATH="/opt/sglang/python:/opt/aiter${PYTHONPATH:+:${PYTHONPATH}}"
export SGLANG_PLUGINS=none
unset SGLANG_EXTERNAL_MODEL_PACKAGE SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE
export SGLANG_USE_AITER=1
export SGLANG_DISABLE_CUDNN_CHECK=1
export AITER_MOE_PADDING_SIZE=64
export SGLANG_ROCM_USE_AITER_LINEAR_SHUFFLE=1
export SGLANG_ROCM_USE_AITER_LINEAR_FP8HIPB=1
export SGLANG_USE_AITER_NEW_CA=false
export SGLANG_USE_IPC_POOL_HANDLE_CACHE=1
export USE_AITER_COMM=1
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export SGLANG_QWEN4_SP_SDMA_RS=0
export SGLANG_QWEN4_SP_SDMA_AG=0
export SGLANG_QWEN4_SP_SDMA_AG_MOE=0
export MORI_ENABLE_SDMA=0
# Qwen3.8's PyHIP GR read supports hidden=2560; Qwen4-35B has hidden=2048.
export SGLANG_GR_READ_FLYDSL=0
export SGLANG_USE_PYHIP_QSA=1
export SGLANG_LOG_QSA_INDEXER_BACKEND=1

# Use the same PTPC FP8 / BF16 PLE checkpoint as the TP2/TP4 launcher.
MODEL_PATH="${MODEL_PATH:-/models/Qwen4-35B-A3B-PTPC-FP8-PLE-BF16}"
command=(
  "${SERVER_PYTHON:-/usr/bin/python}" -m sglang.launch_server
  --model-path "${MODEL_PATH}"
  --trust-remote-code
  --tp-size 1
  --attention-backend aiter
  --linear-attn-verify-backend aiter
  --speculative-algorithm EAGLE
  --speculative-num-steps 3
  --speculative-eagle-topk 1
  --speculative-num-draft-tokens 4
  --max-running-requests "${MAX_RUNNING_REQUESTS:-32}"
  --cuda-graph-config '{"decode":{"backend":"full","max_bs":32}}'
  --disable-radix-cache
  --context-length "${CONTEXT_LENGTH:-262144}"
  --model-loader-extra-config '{"enable_multithread_load": true}'
  --reasoning-parser auto
  --tool-call-parser auto
  --watchdog-timeout 1200
  --host "${HOST:-0.0.0.0}"
  --port "${PORT:-30000}"
)
command+=("$@")
printf 'Visible GPUs=%s; TP=1; SDMA=off; MTP=EAGLE 3/1/4\n' "$HIP_VISIBLE_DEVICES"
printf '%q ' "${command[@]}"
printf '\n'
exec "${command[@]}"
