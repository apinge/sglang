#!/usr/bin/env bash
# Launch a fixed TP2 configuration matching the local pure SGLang baseline.
set -euo pipefail

if (( $# != 0 )); then
  printf 'Usage: %s\n' "$0" >&2
  exit 2
fi

# Keep the local launcher on native SGLang, including the model and MM processor.
export SGLANG_PLUGINS=none
unset SGLANG_EXTERNAL_MODEL_PACKAGE
unset SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="${SCRIPT_DIR}/logs/qwen3.8_flash_next_fp8_mi308x_customer_tp2_myregulate_$(date -u +%Y%m%dT%H%M%SZ).log"
mkdir -p "${SCRIPT_DIR}/logs"
exec > >(tee "${LOG_FILE}") 2>&1
printf 'Logging to: %s\n' "${LOG_FILE}"

MODEL_PATH=/models/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16
TP_SIZE=2
export CUDA_VISIBLE_DEVICES=4,5,6,7
export HIP_VISIBLE_DEVICES=4,5,6,7
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  printf 'Model config not found: %s/config.json\n' "${MODEL_PATH}" >&2
  exit 1
fi

export SGLANG_USE_AITER=1
export SGLANG_GR_READ_FLYDSL=1
export SGLANG_USE_PYHIP_QSA=1
export SGLANG_LOG_QSA_INDEXER_BACKEND=1
# The pure TP2 baseline uses 0.95 * 0.85 = 0.8075 after AITER resolution.
export SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1
# The local AITER PTPC MoE implementation requires alignment 64.
export AITER_MOE_PADDING_SIZE=64

export SGLANG_ROCM_GPU_JPEG_DECODE=1
export LIBVA_DRIVER_NAME=radeonsi
export LIBVA_DRIVERS_PATH=/opt/rocm-7.14/lib/rocm_sysdeps/lib
export SGLANG_VLM_CACHE_SIZE_MB=100
export SGLANG_MM_FEATURE_CACHE_MB=1024
export SGLANG_USE_IPC_POOL_HANDLE_CACHE=1
export SGLANG_SET_CPU_AFFINITY=0

# Use the local launcher's mori SDMA configuration for TP2 collectives.
export SGLANG_QWEN4_SEQ_PARALLEL=1
export SGLANG_QWEN4_SEQ_PARALLEL_MIN_TOKENS=2048
export SGLANG_QWEN4_SP_SDMA_RS=1
export SGLANG_QWEN4_SP_SDMA_AG=1
export SGLANG_QWEN4_SP_SDMA_AG_MOE=1
export SGLANG_QWEN4_SP_SDMA_RS_TRANSPORT=bf16
export SGLANG_QWEN4_SP_SDMA_RS_CHUNKS=2
export SGLANG_QWEN4_SP_SDMA_AG_MOE_CHUNKS=4
export MORI_ENABLE_SDMA=1
export MORI_SOCKET_IFNAME=lo
# mori and HIP need to share ROCm's libdrm libraries.
ROCM_SYSDEPS_LIB=/opt/rocm/lib/rocm_sysdeps/lib
if [[ -f "${ROCM_SYSDEPS_LIB}/librocm_sysdeps_drm_amdgpu.so.1" && "${LD_PRELOAD:-}" != *rocm_sysdeps_drm_amdgpu* ]]; then
  export LD_PRELOAD="${ROCM_SYSDEPS_LIB}/librocm_sysdeps_drm.so.2:${ROCM_SYSDEPS_LIB}/librocm_sysdeps_drm_amdgpu.so.1${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

python - "${TP_SIZE}" <<'PY'
import sys

import torch

tp_size = int(sys.argv[1])
if torch.version.hip is None:
    raise SystemExit("ROCm PyTorch is required: torch.version.hip is empty.")
if not torch.cuda.is_available():
    raise SystemExit("No ROCm GPU is available to PyTorch.")
visible_devices = torch.cuda.device_count()
if visible_devices < tp_size:
    raise SystemExit(
        f"TP_SIZE={tp_size} requires at least {tp_size} visible GPUs; "
        f"only {visible_devices} are visible."
    )
for index in range(tp_size):
    arch = torch.cuda.get_device_properties(index).gcnArchName.split(":", 1)[0]
    if arch != "gfx942":
        raise SystemExit(
            f"GPU {index} has architecture {arch}; this MI308X script requires gfx942."
        )
PY

# Cap KV tokens and size the Mamba pool at the measured pure TP2 baseline.
command=(
  python -m sglang.launch_server
  --model-path "${MODEL_PATH}"
  --served-model-name Qwen/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16
  --host 0.0.0.0
  --port 7080
  --tp-size "${TP_SIZE}"
  --dtype auto
  --tokenizer-mode auto
  --tokenizer-backend fastokens
  --attention-backend aiter
  --moe-runner-backend aiter
  --linear-attn-backend triton
  --linear-attn-prefill-backend aiter
  --linear-attn-decode-backend aiter
  --linear-attn-verify-backend aiter
  --kv-cache-dtype auto
  --chunked-prefill-size 16384
  --watchdog-timeout 1200
  --mem-fraction-static 0.8075
  --max-running-requests 32
  --cuda-graph-max-bs-decode 32
  --max-total-tokens 1513856
  --max-mamba-cache-size 176
  --mamba-ssm-dtype float32
  --no-ple-offload-embedding
  --mm-feature-transport cuda_ipc
  --speculative-algorithm EAGLE
  --speculative-num-steps 3
  --speculative-eagle-topk 1
  --speculative-num-draft-tokens 4
  --speculative-moe-runner-backend aiter
)

printf 'Launching: '
printf '%q ' "${command[@]}"
printf '\n'
exec "${command[@]}"
