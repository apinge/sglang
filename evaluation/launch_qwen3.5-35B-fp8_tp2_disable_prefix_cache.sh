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

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${ROOT}/logs/server"

export SGLANG_DISABLE_CUDNN_CHECK=1
export SGLANG_VLM_CACHE_SIZE_MB=8192 #ali use 0
export SGLANG_USE_AITER=1
export SGLANG_ROCM_GPU_JPEG_DECODE=1
export LIBVA_DRIVERS_PATH="${LIBVA_DRIVERS_PATH:-${ROCM_PATH:-/opt/rocm-7.14}/lib/rocm_sysdeps/lib}"
export LIBVA_DRIVER_NAME="${LIBVA_DRIVER_NAME:-radeonsi}"
export AITER_MOE_PADDING_SIZE="${AITER_MOE_PADDING_SIZE:-64}"
export SGLANG_ROCM_USE_AITER_LINEAR_SHUFFLE=1
export SGLANG_ROCM_USE_AITER_LINEAR_FP8HIPB=1
export SGLANG_USE_AITER_NEW_CA=false
export SGLANG_USE_IPC_POOL_HANDLE_CACHE=1
export AITER_QUICK_REDUCE_QUANTIZATION=INT6
export USE_AITER_COMM=1
#export HIP_GDN_SORT_IDX_BS=32768

export TVM_FFI_DISABLE_TORCH_C_DLPACK=1 # pip uninstall torch-c-dlpack-ext

# mori for the SDMA all-reduce overlap of large prefills (SGLANG_QWEN4_SP_SDMA_RS=0 turns it off);
# without mori the all-reduce runs, with a warning.
export MORI_ENABLE_SDMA="${MORI_ENABLE_SDMA:-1}"
export MORI_SOCKET_IFNAME="${MORI_SOCKET_IFNAME:-lo}"
# mori must use the same libdrm copy as the HIP runtime (ROCm's rocm_sysdeps one).
ROCM_SYSDEPS_LIB="${ROCM_PATH:-/opt/rocm}/lib/rocm_sysdeps/lib"
if [[ -f "${ROCM_SYSDEPS_LIB}/librocm_sysdeps_drm_amdgpu.so.1" && "${LD_PRELOAD:-}" != *rocm_sysdeps_drm_amdgpu* ]]; then
  export LD_PRELOAD="${ROCM_SYSDEPS_LIB}/librocm_sysdeps_drm.so.2:${ROCM_SYSDEPS_LIB}/librocm_sysdeps_drm_amdgpu.so.1${LD_PRELOAD:+:${LD_PRELOAD}}"
fi


model="${MODEL_PATH:-/models/Qwen3.5-35B-A3B-PTPC-FP8/}"
cache_args=(--disable-radix-cache)
if [[ "${ENABLE_RADIX_CACHE:-0}" == 1 ]]; then
  # Donate the exact end-of-prefill state, including non-64-aligned prefixes.
  cache_args=(--mamba-radix-cache-strategy no_buffer --page-size 1 --disable-overlap-schedule --enable-metrics)
fi

"${SERVER_PYTHON:-python3}" -m sglang.launch_server \
  --host "${HOST:-0.0.0.0}" --port "${PORT:-7080}" --served-model-name "${SERVED_MODEL_NAME:-$model}" \
  --model-path "${model}" \
  --tokenizer-backend fastokens \
  --tp-size 2 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --enable-multimodal \
  --mm-feature-transport cuda_ipc \
  --trust-remote-code \
  --chunked-prefill-size 32768 \
  --mem-fraction-static 0.9 \
  --max-prefill-tokens 32768 \
  --max-running-requests 128 \
  --cuda-graph-max-bs-decode 128 \
  --linear-attn-prefill-backend aiter \
  --linear-attn-decode-backend aiter \
  --attention-backend aiter \
  --mm-attention-backend aiter_attn \
  --enable-strict-thinking \
  --kv-cache-dtype fp8_e4m3 \
  "${cache_args[@]}" \
  --watchdog-timeout 1200 \
  2>&1 | tee "${LOG_FILE:-${ROOT}/logs/server/qwen3.5-35B-fp8_tp2_disable_prefix_cache.log}"
  # --linear-attn-backend aiter \

