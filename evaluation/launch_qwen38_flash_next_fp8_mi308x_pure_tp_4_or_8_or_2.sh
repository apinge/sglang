#!/usr/bin/env bash
# Launch Qwen3.8-Flash-Next-FP8 with pure TP2/TP4/TP8 on MI308X (gfx942).
# Examples (other settings stay the same):
#   MAMBA_SSM_DTYPE=float32 bash evaluation/launch_qwen38_flash_next_fp8_mi308x_pure_tp_4_or_8_or_2.sh
#   MAMBA_SSM_DTYPE=bfloat16 bash evaluation/launch_qwen38_flash_next_fp8_mi308x_pure_tp_4_or_8_or_2.sh
#   ENABLE_LINEAR_REPLAYSSM=1 bash evaluation/launch_qwen38_flash_next_fp8_mi308x_pure_tp_4_or_8_or_2.sh
#   MTP=0 bash evaluation/launch_qwen38_flash_next_fp8_mi308x_pure_tp_4_or_8_or_2.sh
set -euo pipefail
# In Docker image that ships both pure SGLang and the ATOM sglang plugin,
# By default, during the sglang server launch, ATOM sglang plugin will be loaded automatically.
# We can force pure SGLang by setting following environment variables at beginning of launch script:
# - SGLANG_PLUGINS=none: allowlist matches no plugin, so none are loaded
# - unsetting external model/mm processor package overrides from ATOM sglang plugin
export SGLANG_PLUGINS=none
unset SGLANG_EXTERNAL_MODEL_PACKAGE
unset SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Load this checkout when another SGLang install is present in the environment.
export PYTHONPATH="${SCRIPT_DIR}/../python${PYTHONPATH:+:${PYTHONPATH}}"
# Respect caller GPU selection before both the preflight and the server launch.
if [[ -n "${HIP_VISIBLE_DEVICES:-}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES}"
elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" && -z "${HIP_VISIBLE_DEVICES:-}" ]]; then
  export HIP_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"
fi
PLE_OFFLOAD_EMBEDDING="${PLE_OFFLOAD_EMBEDDING:-0}"
MTP="${MTP:-1}"
[[ "$MTP" == 0 || "$MTP" == 1 ]] || { echo "MTP must be 0 or 1" >&2; exit 2; }
# Manual launches default replay off; the MTP CI cases opt in explicitly.
ENABLE_LINEAR_REPLAYSSM="${ENABLE_LINEAR_REPLAYSSM:-0}"
[[ "$ENABLE_LINEAR_REPLAYSSM" == 0 || "$ENABLE_LINEAR_REPLAYSSM" == 1 ]] || {
  echo "ENABLE_LINEAR_REPLAYSSM must be 0 or 1" >&2; exit 2;
}
LINEAR_REPLAYSSM_CACHE_LEN="${LINEAR_REPLAYSSM_CACHE_LEN:-16}"
REPLAYSSM_SPEC=0
if [[ "$MTP" == 1 && "$ENABLE_LINEAR_REPLAYSSM" == 1 ]]; then
  REPLAYSSM_SPEC=1
  [[ "$LINEAR_REPLAYSSM_CACHE_LEN" =~ ^[1-9][0-9]*$ ]] || {
    echo "LINEAR_REPLAYSSM_CACHE_LEN must be an integer power of two >= 16" >&2; exit 2;
  }
  if (( LINEAR_REPLAYSSM_CACHE_LEN < 16 || (LINEAR_REPLAYSSM_CACHE_LEN & (LINEAR_REPLAYSSM_CACHE_LEN - 1)) != 0 )); then
    echo "LINEAR_REPLAYSSM_CACHE_LEN must be a power of two >= 16 for compact ReplaySSM" >&2
    exit 2
  fi
fi
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/logs/qwen3.8_flash_next_fp8_mi308x_pure_tp_4_or_8_pleoffload${PLE_OFFLOAD_EMBEDDING}_$(date -u +%Y%m%dT%H%M%SZ).log}"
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
TP_SIZE="${TP_SIZE:-2}"
# TP2 needs room for HIPBLAS initialization and graph capture after KV sizing;
# TP4/TP8 have previously been validated with the more conservative 0.85.
if [[ -z "${MEM_FRACTION_STATIC:-}" ]]; then
  if (( TP_SIZE == 2 )); then
    MEM_FRACTION_STATIC=0.95
  else
    MEM_FRACTION_STATIC=0.85
  fi
fi
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-16384}"
# Persistent SSM state pool; the AITER per-chunk h snapshots remain BF16.
# Default to float32 for the FP32-state control run; set MAMBA_SSM_DTYPE=bfloat16 to use BF16.
MAMBA_SSM_DTYPE="${MAMBA_SSM_DTYPE:-float32}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-32}"
CUDA_GRAPH_MAX_BS_DECODE="${CUDA_GRAPH_MAX_BS_DECODE:-32}"
# PTPC padding is applied after TP slicing; pass the alignment to the server.
export AITER_MOE_PADDING_SIZE="${AITER_MOE_PADDING_SIZE:-64}"
# Spec ReplaySSM uses its own Triton verify kernels. Ordinary MTP/non-MTP
# retains the existing AITER defaults when replay is inactive.
LINEAR_ATTN_DECODE_BACKEND=aiter
LINEAR_ATTN_VERIFY_BACKEND=aiter
if (( REPLAYSSM_SPEC )); then
  LINEAR_ATTN_DECODE_BACKEND=triton
  LINEAR_ATTN_VERIFY_BACKEND=triton
fi
# Prefill is independently selectable; default to the original Triton path
# for replay runs so the initial integration check uses one linear backend.
LINEAR_ATTN_PREFILL_BACKEND="${LINEAR_ATTN_PREFILL_BACKEND:-${LINEAR_ATTN_DECODE_BACKEND}}"
case "${LINEAR_ATTN_PREFILL_BACKEND}" in
  triton|aiter)
    ;;
  *)
    echo "LINEAR_ATTN_PREFILL_BACKEND must be 'triton' or 'aiter' (got ${LINEAR_ATTN_PREFILL_BACKEND})." >&2
    exit 1
    ;;
esac

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Model config not found: ${MODEL_PATH}/config.json" >&2
  exit 1
fi

if (( TP_SIZE != 4 && TP_SIZE != 8 && TP_SIZE != 2)); then
  echo "This pure-TP script supports TP_SIZE=4 or TP_SIZE=8 or TP 2(got ${TP_SIZE})." >&2
  exit 1
fi

if [[ "${PLE_OFFLOAD_EMBEDDING}" != "0" && "${PLE_OFFLOAD_EMBEDDING}" != "1" ]]; then
  echo "PLE_OFFLOAD_EMBEDDING must be 0 or 1 (got ${PLE_OFFLOAD_EMBEDDING})." >&2
  exit 1
fi

case "${MAMBA_SSM_DTYPE}" in
  float32|bfloat16) ;;
  *)
    echo "MAMBA_SSM_DTYPE must be float32 or bfloat16 for this AITER GDN setup (got ${MAMBA_SSM_DTYPE})." >&2
    exit 1
    ;;
esac


"${SERVER_PYTHON:-python}" - "${TP_SIZE}" <<'PY'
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
export SGLANG_ROCM_GPU_JPEG_DECODE=1
export LIBVA_DRIVERS_PATH="${LIBVA_DRIVERS_PATH:-${ROCM_PATH:-/opt/rocm-7.14}/lib/rocm_sysdeps/lib}"
export LIBVA_DRIVER_NAME="${LIBVA_DRIVER_NAME:-radeonsi}"
export SGLANG_GR_READ_FLYDSL="${SGLANG_GR_READ_FLYDSL:-1}"
export SGLANG_USE_PYHIP_QSA="${SGLANG_USE_PYHIP_QSA:-1}"
export SGLANG_LOG_QSA_INDEXER_BACKEND="${SGLANG_LOG_QSA_INDEXER_BACKEND:-1}"
# Sequence-parallel hyper-connection residual for TP prefill (TP > 1); set 0 to disable.
export SGLANG_QWEN4_SEQ_PARALLEL="${SGLANG_QWEN4_SEQ_PARALLEL:-1}"
export SGLANG_QWEN4_SEQ_PARALLEL_MIN_TOKENS="${SGLANG_QWEN4_SEQ_PARALLEL_MIN_TOKENS:-2048}"
# SP communication over SDMA, overlapped with compute (RS, attention/GDN input AG,
# MoE input AG); set a switch to 0 to keep that collective on aiter.
export SGLANG_QWEN4_SP_SDMA_RS="${SGLANG_QWEN4_SP_SDMA_RS:-1}"
export SGLANG_QWEN4_SP_SDMA_AG="${SGLANG_QWEN4_SP_SDMA_AG:-1}"
export SGLANG_QWEN4_SP_SDMA_AG_MOE="${SGLANG_QWEN4_SP_SDMA_AG_MOE:-1}"
export SGLANG_QWEN4_SP_SDMA_RS_TRANSPORT="${SGLANG_QWEN4_SP_SDMA_RS_TRANSPORT:-bf16}"
# RS row chunks per owner block and MoE input AG row ranges; the per-TP defaults were
# measured on 12000-token prefills and match qwen4_exp.py's _sdma_rs_chunks / _sdma_ag_moe_chunks.
if (( TP_SIZE == 2 )); then
  export SGLANG_QWEN4_SP_SDMA_RS_CHUNKS="${SGLANG_QWEN4_SP_SDMA_RS_CHUNKS:-2}"
  export SGLANG_QWEN4_SP_SDMA_AG_MOE_CHUNKS="${SGLANG_QWEN4_SP_SDMA_AG_MOE_CHUNKS:-4}"
else
  export SGLANG_QWEN4_SP_SDMA_RS_CHUNKS="${SGLANG_QWEN4_SP_SDMA_RS_CHUNKS:-1}"
  export SGLANG_QWEN4_SP_SDMA_AG_MOE_CHUNKS="${SGLANG_QWEN4_SP_SDMA_AG_MOE_CHUNKS:-2}"
fi
# mori posts the copies from the GPU (amd_mori, pinned in python/pyproject_other.toml);
# without a usable mori the aiter collectives run, with a warning.
export MORI_ENABLE_SDMA="${MORI_ENABLE_SDMA:-1}"
export MORI_SOCKET_IFNAME="${MORI_SOCKET_IFNAME:-lo}"
# mori must use the same libdrm copy as the HIP runtime (ROCm's rocm_sysdeps one).
ROCM_SYSDEPS_LIB="${ROCM_PATH:-/opt/rocm}/lib/rocm_sysdeps/lib"
if [[ -f "${ROCM_SYSDEPS_LIB}/librocm_sysdeps_drm_amdgpu.so.1" && "${LD_PRELOAD:-}" != *rocm_sysdeps_drm_amdgpu* ]]; then
  export LD_PRELOAD="${ROCM_SYSDEPS_LIB}/librocm_sysdeps_drm.so.2:${ROCM_SYSDEPS_LIB}/librocm_sysdeps_drm_amdgpu.so.1${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
printf 'GR read: installed PyHIP enabled=%s; TP=%s; AITER_MOE_PADDING_SIZE=%s; LINEAR_ATTN_PREFILL_BACKEND=%s\n' \
  "${SGLANG_GR_READ_FLYDSL}" "${TP_SIZE}" "${AITER_MOE_PADDING_SIZE}" \
  "${LINEAR_ATTN_PREFILL_BACKEND}"
printf 'SSM state dtype: %s (extra CLI arguments may override script defaults)\n' "${MAMBA_SSM_DTYPE}"
printf 'MTP=%s; ReplaySSM spec=%s (requested=%s, L=%s); linear decode=%s verify=%s prefill=%s\n' \
  "$MTP" "$REPLAYSSM_SPEC" "$ENABLE_LINEAR_REPLAYSSM" "$LINEAR_REPLAYSSM_CACHE_LEN" \
  "$LINEAR_ATTN_DECODE_BACKEND" "$LINEAR_ATTN_VERIFY_BACKEND" "$LINEAR_ATTN_PREFILL_BACKEND"
if [[ "$MTP" == 0 && "$ENABLE_LINEAR_REPLAYSSM" == 1 ]]; then
  echo 'MTP=0: skipping spec ReplaySSM; using ordinary non-speculative inference.'
fi
command=(
  "${SERVER_PYTHON:-python}" -m sglang.launch_server
  --model-path "${MODEL_PATH}"
  --tokenizer-backend fastokens
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --tp-size "${TP_SIZE}"
  --attention-backend aiter
  --moe-runner-backend aiter
  --linear-attn-backend triton
  --linear-attn-decode-backend "${LINEAR_ATTN_DECODE_BACKEND}"
  --linear-attn-prefill-backend "${LINEAR_ATTN_PREFILL_BACKEND}"
  --linear-attn-verify-backend "${LINEAR_ATTN_VERIFY_BACKEND}"
  --kv-cache-dtype auto
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}"
  --watchdog-timeout 1200
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
  --max-running-requests "${MAX_RUNNING_REQUESTS}"
  --cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS_DECODE}"
  --mm-feature-transport cuda_ipc
  --mamba-ssm-dtype "${MAMBA_SSM_DTYPE}"
)

if [[ "$MTP" == 1 ]]; then
  command+=(--speculative-algorithm EAGLE --speculative-num-steps 3
            --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
            --speculative-moe-runner-backend aiter)
fi

if (( REPLAYSSM_SPEC )); then
  command+=(--enable-linear-replayssm-spec
            --linear-replayssm-cache-len "${LINEAR_REPLAYSSM_CACHE_LEN}"
            --mamba-radix-cache-strategy extra_buffer)
fi

# Use an explicit negative flag for the control run so the A/B result cannot be
# affected by an upstream model-specific default.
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
