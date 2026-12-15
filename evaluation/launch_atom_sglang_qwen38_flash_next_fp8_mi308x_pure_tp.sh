#!/usr/bin/env bash
# Qwen3.8 Flash Next PTPC FP8, SGLang scheduler + ATOM model backend.
# MI308X GPUs 0,1, pure TP2 (EP1), with BF16 MTP (MTP=0 serves the target model only).
# Launch: bash /opt/sglang/evaluation/launch_atom_sglang_qwen38_flash_next_fp8_mi308x_pure_tp.sh
# CI and launch_atom_sglang_qwen4_35b_a3b_fp8_mi308x_tp.sh override MODEL_PATH, SERVED_MODEL_NAME,
# HOST, PORT, TP_SIZE, MTP and LOG_FILE; extra arguments are passed to the server.
set -euo pipefail


export MODEL_PATH="${MODEL_PATH:-/models/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0,1}}"
export CUDA_VISIBLE_DEVICES="$HIP_VISIBLE_DEVICES"
export GPU_ARCHS=gfx942
export SGLANG_PLUGINS=atom_sglang
export SGLANG_EXTERNAL_MODEL_PACKAGE=atom.plugin.sglang.models
export SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=atom.plugin.sglang.models
export SGLANG_USE_AITER=1
# Use automatic table discovery even if this shell previously ran a debug config.
unset AITER_CONFIG_FMOE
export AITER_BYPASS_TUNE_CONFIG=0
export AITER_ONLINE_TUNE=0
export ATOM_QSA_FLYDSL_ATTN=0
# Keep optional kernels/SDMA on the portable ATOM paths for production AITER.
export ATOM_GDN_PREFILL_BACKEND=triton
export ATOM_GDN_DECODE_BACKEND=triton
export ATOM_QWEN4_EXP_SP_SDMA=0

TP_SIZE="${TP_SIZE:-2}"
MTP="${MTP:-1}"
[[ "$MTP" == 0 || "$MTP" == 1 ]] || { echo "MTP must be 0 or 1" >&2; exit 2; }
# Capture this script's output and the server log while preserving the server's exit status.
exec > >(tee "${LOG_FILE:-qwen3.8-atom.log}") 2>&1

command=(
  "${SERVER_PYTHON:-python}" -m sglang.launch_server
  --model-path "$MODEL_PATH" --trust-remote-code
  --served-model-name "${SERVED_MODEL_NAME:-$MODEL_PATH}"
  --host "${HOST:-127.0.0.1}" --port "${PORT:-7080}" --tp-size "$TP_SIZE" --ep-size 1
  --attention-backend aiter --kv-cache-dtype bf16 --page-size 64
  --context-length 32768 --max-running-requests 32
  --mem-fraction-static 1.0
  --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 32
  --mamba-radix-cache-strategy extra_buffer --max-mamba-cache-size 80
  --mamba-ssm-dtype float32
  --max-total-tokens 2097152
  --mm-feature-transport cuda_ipc
)
if [[ "$MTP" == 1 ]]; then
  command+=(--speculative-algorithm EAGLE --speculative-num-steps 3
            --speculative-num-draft-tokens 4 --speculative-eagle-topk 1)
  # --speculative-use-rejection-sampling
fi
command+=("$@")
printf 'Launching: '
printf '%q ' "${command[@]}"
printf '\n'
exec "${command[@]}"
