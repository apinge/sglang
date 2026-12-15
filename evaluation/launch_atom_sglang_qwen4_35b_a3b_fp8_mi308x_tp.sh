#!/usr/bin/env bash
# Qwen4-35B-A3B PTPC FP8, SGLang scheduler + ATOM model backend; MI308X pure TP2 with BF16 MTP.
# SGLang maps the checkpoint's Qwen4MoeForConditionalGeneration onto
# Qwen4ExpForConditionalGeneration, which ATOM serves with the Qwen3.8 ATOM launcher settings.
# Needs an ATOM revision that supports Qwen4-35B: compat/qwen38-sglang-production-aiter
# does not map the qwen4_moe config and its fused HC kernels require hidden size 2560.
# ATOM has no KV FP4 round trip, so the native launcher's kv_fp4_quant override is not
# needed; a text_config JSON override also replaces the config ATOM loads weights with.
# Launch: bash evaluation/launch_atom_sglang_qwen4_35b_a3b_fp8_mi308x_tp.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_PATH="${MODEL_PATH:-/models/Qwen4-35B-A3B-PTPC-FP8-PLE-BF16}"
export LOG_FILE="${LOG_FILE:-qwen4-35b-atom.log}"
# Same reasoning and tool-call parsers as the native Qwen4 launcher.
exec bash "${SCRIPT_DIR}/launch_atom_sglang_qwen38_flash_next_fp8_mi308x_pure_tp.sh" \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  "$@"
