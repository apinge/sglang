#!/usr/bin/env bash
set -euo pipefail
# In Docker image that ships both pure SGLang and the ATOM sglang plugin,
# By default, during the sglang server launch, ATOM sglang plugin will be loaded automatically.
# We can force pure SGLang by setting following environment variables at beginning of launch script:
# - SGLANG_PLUGINS=none: allowlist matches no plugin, so none are loaded
# - unsetting external model/mm processor package overrides from ATOM sglang plugin
export SGLANG_PLUGINS=none
unset SGLANG_EXTERNAL_MODEL_PACKAGE
unset SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE

source "$(dirname -- "${BASH_SOURCE[0]}")/setup_native_aiter.sh" "${SERVER_PYTHON:-python3}"

export SGLANG_DISABLE_CUDNN_CHECK=1
export SGLANG_VLM_CACHE_SIZE_MB=8192 #阿里用0
export SGLANG_USE_AITER=1
export SGLANG_ROCM_GPU_JPEG_DECODE=1
export LIBVA_DRIVERS_PATH="${LIBVA_DRIVERS_PATH:-${ROCM_PATH:-/opt/rocm-7.14}/lib/rocm_sysdeps/lib}"
export LIBVA_DRIVER_NAME="${LIBVA_DRIVER_NAME:-radeonsi}"
export AITER_MOE_PADDING_SIZE="${AITER_MOE_PADDING_SIZE:-64}"
export SGLANG_ROCM_USE_AITER_LINEAR_SHUFFLE=1 # internal branch
export SGLANG_ROCM_USE_AITER_LINEAR_FP8HIPB=1
export USE_AITER_COMM=1
export AITER_QUICK_REDUCE_QUANTIZATION=INT6

export SGLANG_USE_AITER_NEW_CA=false
export SGLANG_USE_IPC_POOL_HANDLE_CACHE=1

export HIP_GDN_SORT_IDX_BS=32768
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1 # pip uninstall torch-c-dlpack-ext

model="${MODEL_PATH:-/models/Qwen3.5-35B-A3B-PTPC-FP8/}"
draft_model="${DRAFT_MODEL_PATH:-/models/Qwen3.5-35B-A3B-DFlash}"

"${SERVER_PYTHON:-python3}" -m sglang.launch_server \
 --host "${HOST:-0.0.0.0}" --port "${PORT:-7080}" --served-model-name "${SERVED_MODEL_NAME:-$model}" \
 --model-path "${model}" \
 --tokenizer-backend fastokens \
 --tp-size 1 \
 --reasoning-parser qwen3 \
 --tool-call-parser qwen3_coder \
 --speculative-algorithm DFLASH \
 --speculative-draft-model-path "${draft_model}" \
 --speculative-num-draft-tokens 16 \
 --speculative-draft-attention-backend triton \
 --enable-multimodal \
 --mm-feature-transport cuda_ipc \
 --trust-remote-code \
 --chunked-prefill-size 32768 \
 --mem-fraction-static 0.7 \
 --max-prefill-tokens 32768 \
 --max-running-requests 32 \
 --cuda-graph-max-bs-decode 32 \
 --linear-attn-prefill-backend aiter \
 --attention-backend aiter \
 --mm-attention-backend aiter_attn \
 --kv-cache-dtype fp8_e4m3 \
 --mamba-radix-cache-strategy extra_buffer \
 --watchdog-timeout 1200 \
 --page-size 64  2>&1 | tee "${LOG_FILE:-qwen3.5-35B-fp8_tp1_dflash_radix_cache.log}"
#  --linear-attn-backend aiter \
#  --linear-attn-decode-backend aiter \

