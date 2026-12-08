#!/usr/bin/env bash
# Use the same GSM8K evaluator and defaults as the other MI308X recipes.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}/../python:/opt/aiter${PYTHONPATH:+:${PYTHONPATH}}"
# The evaluator is an HTTP client; prevent incidental imports using other GPUs.
export HIP_VISIBLE_DEVICES="${QWEN4_GPU_IDS:-4,5}"
export CUDA_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES}"
unset ROCR_VISIBLE_DEVICES
export BENCH_HOST="${BENCH_HOST:-127.0.0.1}"
export BENCH_PORT="${BENCH_PORT:-30804}"
export BENCH_SERVED_MODEL="${BENCH_SERVED_MODEL:-Qwen4-35B-A3B}"
export GSM8K_OUTPUT_DIR="${GSM8K_OUTPUT_DIR:-/opt/qwen4-enablement/results/gsm8k-tp2-$(date -u +%Y%m%dT%H%M%SZ)}"
exec bash "${SCRIPT_DIR}/run_gsm8k.sh" "$@"
