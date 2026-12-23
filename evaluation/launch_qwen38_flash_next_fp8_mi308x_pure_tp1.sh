#!/usr/bin/env bash
# Launch Qwen3.8-Flash-Next-FP8 with pure TP1 on MI308X (gfx942).
set -euo pipefail
# In Docker image that ships both pure SGLang and the ATOM sglang plugin,
# By default, during the sglang server launch, ATOM sglang plugin will be loaded automatically.
# We can force pure SGLang by setting following environment variables at beginning of launch script:
# - SGLANG_PLUGINS=none: allowlist matches no plugin, so none are loaded
# - unsetting external model/mm processor package overrides from ATOM sglang plugin
export SGLANG_PLUGINS=none
unset SGLANG_EXTERNAL_MODEL_PACKAGE
unset SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE

source "$(dirname -- "${BASH_SOURCE[0]}")/setup_native_aiter.sh" python

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PLE_OFFLOAD_EMBEDDING="${PLE_OFFLOAD_EMBEDDING:-1}"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/logs/qwen3.8_flash_next_fp8_mi308x_pure_tp1_pleoffload${PLE_OFFLOAD_EMBEDDING}_$(date -u +%Y%m%dT%H%M%SZ).log}"
mkdir -p "$(dirname -- "${LOG_FILE}")"
# Capture both this script's preflight checks and all sglang serve output.
# Using a process substitution (instead of `command 2>&1 | tee`) preserves the
# server process's exit status when it terminates.
exec > >(tee "${LOG_FILE}") 2>&1
printf 'Logging to: %s\n' "${LOG_FILE}"

MODEL_PATH="${MODEL_PATH:-/models/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-7080}"
TP_SIZE="${TP_SIZE:-1}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.95}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-16384}"
#CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-8192}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-16}"
CUDA_GRAPH_MAX_BS_DECODE="${CUDA_GRAPH_MAX_BS_DECODE:-16}"
AITER_MOE_PADDING_SIZE="${AITER_MOE_PADDING_SIZE:-64}"

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Model config not found: ${MODEL_PATH}/config.json" >&2
  exit 1
fi

if [[ "${PLE_OFFLOAD_EMBEDDING}" != "0" && "${PLE_OFFLOAD_EMBEDDING}" != "1" ]]; then
  echo "PLE_OFFLOAD_EMBEDDING must be 0 or 1 (got ${PLE_OFFLOAD_EMBEDDING})." >&2
  exit 1
fi



python - "${TP_SIZE}" <<'PY'
import sys

import torch

tp_size = int(sys.argv[1])
if torch.version.hip is None:
    raise SystemExit("ROCm PyTorch is required: torch.version.hip is empty.")
if not torch.cuda.is_available():
    raise SystemExit("No ROCm GPU is available to PyTorch.")
if torch.cuda.device_count() < tp_size:
    raise SystemExit(
        f"TP_SIZE={tp_size} requires at least {tp_size} visible GPUs; "
        f"only {torch.cuda.device_count()} are visible."
    )
for index in range(tp_size):
    arch = torch.cuda.get_device_properties(index).gcnArchName.split(":", 1)[0]
    if arch != "gfx942":
        raise SystemExit(
            f"GPU {index} has architecture {arch}; this MI308X script requires gfx942."
        )
PY

# Match the AMD nightly correctness configuration. Explicit AITER backends are
# selected below while this disables the unreleased global paged-QSA path.
#unset SGLANG_USE_AITER
export SGLANG_USE_AITER=1
export AITER_MOE_PADDING_SIZE
# export CUDA_VISIBLE_DEVICES=7
# export HIP_VISIBLE_DEVICES=7
export SGLANG_GR_READ_FLYDSL="${SGLANG_GR_READ_FLYDSL:-0}"
export SGLANG_USE_PYHIP_QSA="${SGLANG_USE_PYHIP_QSA:-0}"
command=(
  sglang serve
  --model-path "${MODEL_PATH}"
  --tokenizer-backend fastokens
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --tp-size "${TP_SIZE}"
  --attention-backend triton
  --moe-runner-backend triton
  --kv-cache-dtype auto
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}"
  --watchdog-timeout 1200
  --disable-radix-cache
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
  --max-running-requests "${MAX_RUNNING_REQUESTS}"
  --cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS_DECODE}"
  # --speculative-algorithm NEXTN
  # --speculative-num-steps 3
  # --speculative-eagle-topk 1
  # --speculative-num-draft-tokens 4
)

# Use an explicit negative flag for the GPU-resident control case. TP1 needs
# PLE_OFFLOAD_EMBEDDING=1 to move the full 47.68 GiB n-gram table out of HBM.
if (( PLE_OFFLOAD_EMBEDDING )); then
  command+=(--ple-offload-embedding)
else
  command+=(--no-ple-offload-embedding)
fi

if (( $# > 0 )); then
  command+=("$@")
fi

printf 'Launching: '
printf '%q ' "${command[@]}"
printf '\n'
exec "${command[@]}"

