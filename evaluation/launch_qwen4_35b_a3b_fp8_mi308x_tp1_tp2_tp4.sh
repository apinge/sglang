#!/usr/bin/env bash
# Qwen4-35B-A3B PTPC FP8, MI308X TP1/TP2/TP4; conventional TP collectives, no SDMA.
# Example: TP_SIZE=1 MTP=1 bash evaluation/launch_qwen4_35b_a3b_fp8_mi308x_tp1_tp2_tp4.sh
set -euo pipefail
# In Docker image that ships both pure SGLang and the ATOM sglang plugin,
# By default, during the sglang server launch, ATOM sglang plugin will be loaded automatically.
# We can force pure SGLang by setting following environment variables at beginning of launch script:
# - SGLANG_PLUGINS=none: allowlist matches no plugin, so none are loaded
# - unsetting external model/mm processor package overrides from ATOM sglang plugin
export SGLANG_PLUGINS=none
unset SGLANG_EXTERNAL_MODEL_PACKAGE
unset SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE

source "$(dirname -- "${BASH_SOURCE[0]}")/setup_native_aiter.sh" "${SERVER_PYTHON:-/usr/bin/python}"

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-${QWEN4_GPU_IDS:-4,5,6,7}}"
export CUDA_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES}"
export SGLANG_USE_AITER=1
export SGLANG_ROCM_GPU_JPEG_DECODE="${SGLANG_ROCM_GPU_JPEG_DECODE:-1}"
export LIBVA_DRIVERS_PATH="${LIBVA_DRIVERS_PATH:-${ROCM_PATH:-/opt/rocm-7.14}/lib/rocm_sysdeps/lib}"
export LIBVA_DRIVER_NAME="${LIBVA_DRIVER_NAME:-radeonsi}"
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
# MI308X decode kernels for Qwen4-35B-A3B; set one to 0 to use the previous path.
export SGLANG_HC_MIX_DECODE="${SGLANG_HC_MIX_DECODE:-1}"
export SGLANG_KV_FP4_FUSED="${SGLANG_KV_FP4_FUSED:-1}"
# Off by default (pending e2e accuracy); 0/0 leaves aiter's moe_sorting/get_block_size_M untouched.
export SGLANG_AITER_MOE_SORT_DISPATCH_GFX942="${SGLANG_AITER_MOE_SORT_DISPATCH_GFX942:-0}"
export SGLANG_AITER_MOE_UNTUNED_BLOCK_M="${SGLANG_AITER_MOE_UNTUNED_BLOCK_M:-0}"
export SGLANG_QWEN4_FUSE_LAYER_HC_NORM="${SGLANG_QWEN4_FUSE_LAYER_HC_NORM:-1}"

MODEL_PATH="${MODEL_PATH:-/models/Qwen4-35B-A3B-PTPC-FP8-PLE-BF16}"
TP_SIZE="${TP_SIZE:-2}"
MTP="${MTP:-1}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/logs/qwen4_35b_a3b_fp8_mi308x_tp${TP_SIZE}_mtp${MTP}_$(date -u +%Y%m%dT%H%M%SZ).log}"
mkdir -p "$(dirname -- "${LOG_FILE}")"
# Capture validation and server output while preserving the server's exit status.
exec > >(tee "${LOG_FILE}") 2>&1
printf 'Logging to: %s\n' "${LOG_FILE}"

[[ "$TP_SIZE" == 1 || "$TP_SIZE" == 2 || "$TP_SIZE" == 4 ]] || { echo 'TP_SIZE must be 1, 2 or 4' >&2; exit 2; }
[[ "$MTP" == 0 || "$MTP" == 1 ]] || { echo 'MTP must be 0 or 1' >&2; exit 2; }
#   --max-total-tokens "${MAX_TOTAL_TOKENS:-65536}"
command=(
  "${SERVER_PYTHON:-/usr/bin/python}" -m sglang.launch_server
  --model-path "${MODEL_PATH}"
  --tokenizer-path "${TOKENIZER_PATH:-${MODEL_PATH}}"
  --tokenizer-backend "${TOKENIZER_BACKEND:-huggingface}"
  --served-model-name "${SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
  --host "${HOST:-127.0.0.1}" --port "${PORT:-7080}"
  --trust-remote-code --tp-size "${TP_SIZE}"
  --json-model-override-args '{"text_config":{"kv_fp4_quant":false}}'
  --attention-backend aiter --moe-runner-backend aiter
  --linear-attn-backend triton
  --linear-attn-prefill-backend aiter
  --linear-attn-decode-backend aiter --linear-attn-verify-backend aiter
  --mamba-ssm-dtype float32 --kv-cache-dtype auto
  --no-ple-offload-embedding
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder
  --context-length "${CONTEXT_LENGTH:-262144}"
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE:-16384}"
  --mem-fraction-static "${MEM_FRACTION_STATIC:-0.85}"
  --max-running-requests "${MAX_RUNNING_REQUESTS:-32}"
  --cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS_DECODE:-32}"
  --mm-feature-transport cuda_ipc
  --watchdog-timeout 1200
)
if [[ "$MTP" == 1 ]]; then
  command+=(--speculative-algorithm EAGLE --speculative-num-steps 3
            --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
            --speculative-moe-runner-backend aiter)
fi
command+=("$@")
printf 'Physical GPUs=%s; TP=%s; SDMA=off; MTP=%s\n' "$HIP_VISIBLE_DEVICES" "$TP_SIZE" "$MTP"
printf '%q ' "${command[@]}"
printf '\n'
exec "${command[@]}"
