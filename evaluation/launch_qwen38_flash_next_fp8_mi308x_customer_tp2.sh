#!/usr/bin/env bash
# Launch the customer TP2 serving configuration on the local MI308X checkpoint.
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
LOG_FILE="${SCRIPT_DIR}/logs/qwen3.8_flash_next_fp8_mi308x_customer_tp2_$(date -u +%Y%m%dT%H%M%SZ).log"
mkdir -p "${SCRIPT_DIR}/logs"
exec > >(tee "${LOG_FILE}") 2>&1
printf 'Logging to: %s\n' "${LOG_FILE}"

MODEL_PATH=/models/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16
TP_SIZE=2
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  printf 'Model config not found: %s/config.json\n' "${MODEL_PATH}" >&2
  exit 1
fi

export SGLANG_USE_AITER=1
export SGLANG_GR_READ_FLYDSL=1
export SGLANG_USE_PYHIP_QSA=1
# Keep the explicit 0.8 on the long-context AITER attention path.
export SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1
# The local AITER PTPC MoE implementation requires alignment 64.
export AITER_MOE_PADDING_SIZE=64

export SGLANG_ROCM_GPU_JPEG_DECODE=1
export LIBVA_DRIVER_NAME=radeonsi
export LIBVA_DRIVERS_PATH=/opt/rocm/lib/rocm_sysdeps/lib
export SGLANG_VLM_CACHE_SIZE_MB=8192
export SGLANG_MM_FEATURE_CACHE_MB=4096
export SGLANG_USE_IPC_POOL_HANDLE_CACHE=1
export SGLANG_SET_CPU_AFFINITY=0

export NCCL_ALGO=ring
export NCCL_NET_PLUGIN=none
export NCCL_DEBUG=WARN
export NCCL_SOCKET_FAMILY=AF_INET6
export NCCL_IB_DISABLE=1
export AITER_USE_SYSTEM_TRITON=1
export HIP_FORCE_DEV_KERNARG=1
export MIOPEN_DEBUG_FORCE_IMMED_MODE_FALLBACK=1
export PYTORCH_ALLOC_CONF=pinned_reserve_segment_size_mb:1024
export PYTORCH_ROCM_ARCH=gfx942
export TORCH_BLAS_PREFER_HIPBLASLT=1
export TRITON_HIP_USE_NEW_STREAM_PIPELINE=1
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1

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
export CUDA_VISIBLE_DEVICES=0,1,4,5,6,7
export HIP_VISIBLE_DEVICES=0,1,4,5,6,7
command=(
  python -m sglang.launch_server
  --model-path "${MODEL_PATH}"
  --served-model-name Qwen/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16
  --host 0.0.0.0
  --port 7080
  --tp-size "${TP_SIZE}"
  --dtype bfloat16
  --tokenizer-mode auto
  --tokenizer-backend huggingface
  --trust-remote-code
  --reasoning-parser qwen3
  --tool-call-parser qwen3_coder
  --attention-backend aiter
  --moe-runner-backend aiter
  --linear-attn-backend triton
  --linear-attn-prefill-backend aiter
  --linear-attn-decode-backend triton
  --linear-attn-verify-backend triton
  --kv-cache-dtype auto
  --chunked-prefill-size 16384
  --watchdog-timeout 1200
  --mem-fraction-static 0.80
  --max-running-requests 32
  --cuda-graph-max-bs-decode 32
  --max-mamba-cache-size 160
  --mamba-ssm-dtype float32
  --ple-offload-embedding
  --mm-feature-transport cuda_ipc
  --mm-process-config '{"image":{"max_pixels":1048576,"min_pixels":784}}'
  --speculative-algorithm NEXTN
  --speculative-num-steps 3
  --speculative-eagle-topk 1
  --speculative-num-draft-tokens 4
  --speculative-moe-runner-backend aiter
  --warmups primus
  --enable-cache-report
  --enable-metrics
  --log-requests-level 0
)

printf 'Launching: '
printf '%q ' "${command[@]}"
printf '\n'
exec "${command[@]}"
