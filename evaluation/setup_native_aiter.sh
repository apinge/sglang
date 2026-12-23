#!/usr/bin/env bash
# Source this before Python preflight checks or native SGLang server imports.
# Optional arguments: Python interpreter (defaults to SERVER_PYTHON/python3).
# NATIVE_AITER_ROOT and NATIVE_AITER_JIT_DIR are explicit native-stack overrides.

NATIVE_AITER_ROOT="${NATIVE_AITER_ROOT:-/opt/aiter}"
if [[ ! -f "$NATIVE_AITER_ROOT/aiter/__init__.py" || ! -d "$NATIVE_AITER_ROOT/csrc" ]]; then
  printf 'Native aiter checkout is incomplete: %s\n' "$NATIVE_AITER_ROOT" >&2
  return 1
fi
NATIVE_AITER_ROOT="$(cd -- "$NATIVE_AITER_ROOT" && pwd -P)"
_native_sglang_python="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../python" && pwd -P)"

export NATIVE_AITER_ROOT
export PYTHONPATH="$NATIVE_AITER_ROOT:$_native_sglang_python${PYTHONPATH:+:$PYTHONPATH}"
export AITER_META_DIR="$NATIVE_AITER_ROOT"
export AITER_JIT_DIR="${NATIVE_AITER_JIT_DIR:-$NATIVE_AITER_ROOT/aiter/jit}"
export CK_DIR="$NATIVE_AITER_ROOT/3rdparty/composable_kernel"
unset HIP_KITTENS_DIR OPUS_GEN_CO_DIR _native_sglang_python

# Python's current directory can precede PYTHONPATH. Check without importing
# aiter or initializing the GPU, so another checkout cannot silently win.
"${1:-${SERVER_PYTHON:-python3}}" - <<'PY'
import importlib.metadata as metadata
import importlib.util
import os
from pathlib import Path

expected = Path(os.environ["AITER_META_DIR"], "aiter", "__init__.py").resolve()
spec = importlib.util.find_spec("aiter")
actual = Path(spec.origin).resolve() if spec is not None and spec.origin else None
if actual != expected:
    raise SystemExit(
        f"Native aiter resolves to {actual}, expected {expected}. "
        "Run this launcher outside another aiter checkout."
    )
print(f"Native aiter: {actual}; JIT: {os.environ['AITER_JIT_DIR']}", flush=True)
for package in ("torch", "triton", "flydsl", "pyhip"):
    try:
        version = metadata.version(package)
    except metadata.PackageNotFoundError:
        version = "not installed"
    print(f"Native runtime {package}: {version}", flush=True)
PY
