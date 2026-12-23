#!/usr/bin/env bash
# Qwen3.8 Flash Next PTPC FP8, SGLang scheduler + ATOM model backend.
# MI308X GPUs 6,7 by default, pure TP2 (EP1), with BF16 MTP.
# Override devices with ATOM_VISIBLE_DEVICES, the HTTP port with PORT,
# and the FlyDSL 0.6.0-compatible source with ATOM_AITER_ROOT.
# Launch: bash /opt/sglang/evaluation/launch_atom_sglang_qwen38_flash_next_fp8_mi308x_pure_tp.sh
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python}"
export MODEL_PATH="${MODEL_PATH:-/models/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16}"
export HIP_VISIBLE_DEVICES="${ATOM_VISIBLE_DEVICES:-6,7}"
export CUDA_VISIBLE_DEVICES="$HIP_VISIBLE_DEVICES"
export GPU_ARCHS=gfx942
ATOM_AITER_ROOT="${ATOM_AITER_ROOT:-/opt/aiter_main}"
if [[ ! -f "$ATOM_AITER_ROOT/aiter/__init__.py" || ! -d "$ATOM_AITER_ROOT/csrc" ]]; then
  printf 'ATOM aiter checkout is incomplete: %s\n' "$ATOM_AITER_ROOT" >&2
  exit 1
fi
ATOM_AITER_ROOT="$(cd -- "$ATOM_AITER_ROOT" && pwd -P)"
export ATOM_AITER_ROOT
export PYTHONPATH="$ATOM_AITER_ROOT:/opt/ATOM:/opt/sglang/python"
export AITER_META_DIR="$ATOM_AITER_ROOT"
export CK_DIR="$ATOM_AITER_ROOT/3rdparty/composable_kernel"
unset HIP_KITTENS_DIR OPUS_GEN_CO_DIR
export AITER_USE_SYSTEM_TRITON=1
export AITER_MAX_JOBS="${AITER_MAX_JOBS:-32}"

# Native HIP/C++ extensions belong to this aiter checkout and base stack.
# Keep them reusable when only FlyDSL or its compiler cache changes.
export AITER_JIT_DIR="${ATOM_AITER_JIT_DIR:-$ATOM_AITER_ROOT/aiter/jit}"

# FlyDSL/Triton use their own cache keys and default locations. An explicit
# test-cache override relocates compiler caches without moving native .so files.
if [[ -n "${ATOM_CACHE_ROOT:-}" ]]; then
  export TRITON_CACHE_DIR="$ATOM_CACHE_ROOT/triton"
  export FLYDSL_RUNTIME_CACHE_DIR="$ATOM_CACHE_ROOT/flydsl"
  export FLYDSL_AUTOTUNE_CACHE_DIR="$ATOM_CACHE_ROOT/flydsl-autotune"
  export AITER_FLYDSL_AOT_CACHE_DIR="$ATOM_CACHE_ROOT/flydsl-aot"
  export TORCHINDUCTOR_CACHE_DIR="$ATOM_CACHE_ROOT/torch-inductor"
  export TORCH_EXTENSIONS_DIR="$ATOM_CACHE_ROOT/torch-extensions"
fi
LOG_DIR="${ATOM_LOG_DIR:-/opt/aiter-stacks/logs}"
LOG_FILE="${ATOM_LOG_FILE:-$LOG_DIR/atom-sglang-$(date -u +%Y%m%dT%H%M%SZ)-$$.log}"
if [[ ! -d "$CK_DIR/include/ck" ]]; then
  printf 'ATOM aiter CK submodule is missing: %s\nRun: git -C "%s" submodule update --init --recursive\n' \
    "$CK_DIR" "$ATOM_AITER_ROOT" >&2
  exit 1
fi
mkdir -p "$AITER_JIT_DIR" "$(dirname "$LOG_FILE")"
cd /opt/sglang

export SGLANG_PLUGINS=atom_sglang
export SGLANG_EXTERNAL_MODEL_PACKAGE=atom.plugin.sglang.models
export SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=atom.plugin.sglang.models
export SGLANG_USE_AITER=1
# Use automatic table discovery even if this shell previously ran a debug config.
#unset AITER_CONFIG_FMOE
export AITER_BYPASS_TUNE_CONFIG=0
export AITER_ONLINE_TUNE=0
export ATOM_QSA_FLYDSL_ATTN="${ATOM_QSA_FLYDSL_ATTN:-1}"
# Exercise ATOM's FlyDSL GDN and SDMA paths for this performance configuration.
export ATOM_GDN_PREFILL_BACKEND=flydsl
export ATOM_GDN_DECODE_BACKEND=flydsl
export ATOM_QWEN4_EXP_SP_SDMA="${ATOM_QWEN4_EXP_SP_SDMA:-1}"
if [[ "$ATOM_QWEN4_EXP_SP_SDMA" == "1" ]]; then
  # MORI and HIP must share the same libdrm instance for SDMA GPU VM handles.
  ROCM_SYSDEPS=/opt/rocm-7.14/lib/rocm_sysdeps/lib
  export LD_PRELOAD="$ROCM_SYSDEPS/librocm_sysdeps_drm.so.2:$ROCM_SYSDEPS/librocm_sysdeps_drm_amdgpu.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
fi

"$PYTHON_BIN" - <<'PY'
import importlib.metadata as metadata
import importlib.util
import os
import sys
from pathlib import Path

assert sys.version_info[:2] == (3, 10), sys.version
assert metadata.version("flydsl") == "0.6.0", metadata.version("flydsl")
aiter = importlib.util.find_spec("aiter")
expected = Path(os.environ["AITER_META_DIR"], "aiter", "__init__.py").resolve()
assert aiter is not None and aiter.origin and Path(aiter.origin).resolve() == expected, (aiter, expected)
print(f"Python: {sys.executable}; aiter source: {aiter.origin}", flush=True)
print(f"AITER native JIT: {os.environ['AITER_JIT_DIR']}", flush=True)
for package in ("torch", "triton", "flydsl", "transformers"):
    print(f"{package}: {metadata.version(package)}", flush=True)
PY
echo "Devices: $HIP_VISIBLE_DEVICES; log: $LOG_FILE"
"$PYTHON_BIN" -u -m sglang.launch_server \
  --model-path "$MODEL_PATH" --trust-remote-code \
  --host 127.0.0.1 --port "${PORT:-7080}" --tp-size 2 --ep-size 1 \
  --reasoning-parser qwen3 \
  --attention-backend aiter --kv-cache-dtype bf16 --page-size 64 \
  --context-length 16384 --max-running-requests 32 \
  --mem-fraction-static "${MEM_FRACTION_STATIC:-1.0}" \
  --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 32 \
  --mamba-radix-cache-strategy extra_buffer --max-mamba-cache-size 80 \
  --mamba-ssm-dtype float32 \
  --max-total-tokens "${MAX_TOTAL_TOKENS:-2097152}" \
  --speculative-algorithm EAGLE --speculative-num-steps 3 \
  --speculative-num-draft-tokens 4 --speculative-eagle-topk 1 "$@" 2>&1 | tee "$LOG_FILE"
  # --speculative-use-rejection-sampling
