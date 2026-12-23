# Qwen3.5, Qwen3.8 & Qwen4 Model Evaluation Guide

## Target Model

Qwen3.5 + DFlash
Target Model

- [sammysun0711/Qwen3.5-397B-A17B-PTPC-FP8](https://huggingface.co/sammysun0711/Qwen3.5-397B-A17B-PTPC-FP8)
- [sammysun0711/Qwen3.5-35B-A3B-PTPC-FP8](https://huggingface.co/sammysun0711/Qwen3.5-35B-A3B-PTPC-FP8)

Draft Model：

- [z-lab/Qwen3.5-397B-A17B-DFlash](https://huggingface.co/z-lab/Qwen3.5-397B-A17B-DFlash)
- [z-lab/Qwen3.5-35B-A3B-DFlash](https://huggingface.co/z-lab/Qwen3.5-35B-A3B-DFlash)

Qwen3.8 + MTP

- [sammysun0711/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16](https://huggingface.co/sammysun0711/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16)

Qwen4 35B + MTP

- TP1/TP2/TP4: [yinfeliu/Qwen4-35B-A3B-PTPC-FP8-PLE-BF16](https://huggingface.co/yinfeliu/Qwen4-35B-A3B-PTPC-FP8-PLE-BF16)

## Set Environment

Native SGLang and ATOM-SGLang share the same ROCm Python environment but select
different aiter source trees. The current native Qwen3.8/gfx942 stack uses Python
3.10, ROCm/HIP 7.14, ROCm Torch 2.12, Triton 3.8, and FlyDSL 0.6.0. Keep the
existing Torch/HIP/Triton builds when changing aiter or PyHIP. The ATOM launcher
keeps the existing `/opt/aiter_main` checkout and uses the installed FlyDSL 0.6.0.
That source snapshot pins 0.5.5 for installation; runtime compatibility with
0.6.0 is checked separately, without reinstalling or replacing the checkout.

The following revisions record the Qwen3.8/gfx942 compatibility work; they are
reproducible validation snapshots, not a claim that the development branches or
installation manifests already contain every fix:

| Component | Source checkout | Validation revision |
| --- | --- | --- |
| Native aiter | `/opt/aiter`, `apinge/aiter` | `f9deecf47ece51d446cc1f8c6acaf36e5ff1e74b` (local 0.6.0 follow-up to [PR #21](https://github.com/apinge/aiter/pull/21)) |
| ATOM's aiter | `/opt/aiter_main`, `apinge/aiter:qwen_atom_sglang_1216` | `12eb26c682ee8a2df4199550294775083e9abac4`, used with installed FlyDSL 0.6.0 |
| PyHIP | `/opt/pyhip`, based on `tingqli/pyhip:dev` | `5fbb58319a93b902665af0d2fd5cda2166812c6d` (local documentation follow-up to [PR #71](https://github.com/tingqli/pyhip/pull/71)) |
| ATOM | `/opt/ATOM`, `apinge/ATOM:compat/qwen38-sglang-production-aiter` | `5aee8b1911e77c5f9697a72bbb4a81661e44baac` |

The native aiter revision includes the FlyDSL API and MoE broadcast-view fixes,
0.6.0 dependency pins, and deferred gfx1250 FMHA imports so its removed legacy
allocator does not block gfx942 initialization. The PyHIP revision retains the
GR read `aux` API fix and documents the 0.6.0 checks; its kernel behavior is unchanged.

As recorded on 2026-12-23, both companion PRs are still open and the two new local
commits above have not been pushed. Do not assume they can be fetched from GitHub
or used by remote CI yet. The native aiter/PyHIP install commands below reuse the
prepared local checkouts. For a new machine, transfer those commits or wait until
the matching refs are published before installing the 0.6.0 stack.

Selected native checks passed with global FlyDSL 0.6.0: FP8/BF16 MoE (including
T=16384), GDN decode/verify/prefill, K5 state/snapshot variants, FP8 GEMM, and
PyHIP GR read/QSA. SGLang's
`test/registered/attention/test_gdn_flydsl_gfx942.py` also passed all four tests,
covering backend selection and the decode/verify/prefill chains against Triton.
Full-model correctness and performance still require the per-model evaluations
below; the separate ATOM smoke results are recorded in its launch section.

### Open GDN timing observation

The upgrade proceeds with a recorded concern at **batch=8, pad=1** (seven active
requests and one `state_index=-1` slot). For TP2, Hk=8/Hv=24 and K=V=128, the
affected candidates are `gdn_decode_fused_h8x24_d128_c1_4w8x8_z` (fused) and
`gdn_decode_fused_h8x24_d128_c0_4w8x8` (packed), from aiter's
`aiter/ops/flydsl/kernels/gdn_decode_fused.py`.

| Batch | Padding slots | Fused latency change, 0.6.0 vs 0.5.5 | Packed latency change |
| ---: | ---: | ---: | ---: |
| 1 | 0 | +2.72% | -3.71% |
| 8 | 0 | -3.25% | -6.67% |
| 8 | 1 | +8.38% | +6.75% |

These are three-run medians from the operator test. Fixed-input CUDA Graph
checks also measured slower values, but repeated runs of the same version
drifted substantially. This is an open performance concern, not an established
regression for all batch=8 requests or evidence of non-regression. Other batch
sizes were not swept. The full record is in the native aiter checkout at
`docs/flydsl_060_qwen38_gfx942.md`; keep full-model throughput/TPOT checks separate.

### Installation

For an already prepared environment, skip reinstallation and use the launchers
in the next section. The clone commands below are for **new directories only**;
preserve existing checkouts, local commits, and caches. They assume the ROCm image
already supplies the build tools and serving dependencies. `--no-deps` preserves
that environment; it does not install missing dependencies for a bare Python setup.

1. Docker image:
   ```text
   rocm/ali-private:ubuntu22.04_rocm7.14.0_cp310_torch2.12.0_sglang_d0a5b96_aiter_b7aed05_20261020
   ```
2. Install the prepared native aiter snapshot:
   ```bash
   cd /opt/aiter
   git merge-base --is-ancestor f9deecf47ece51d446cc1f8c6acaf36e5ff1e74b HEAD
   git submodule sync --recursive
   git submodule update --init --recursive
   python -m pip install --no-deps flydsl==0.6.0
   AITER_USE_SYSTEM_TRITON=1 PREBUILD_KERNELS=0 \
     python -m pip install --no-deps --no-build-isolation -e .
   ```
   Keep `AITER_USE_SYSTEM_TRITON=1`: aiter's install hook can otherwise replace
   Triton. Its editable-install hook can also install its pinned FlyDSL even when
   pip receives `--no-deps`, so check out the compatible source before installing.
   Do not upgrade Python merely to match a newer Triton installation script;
   the native checks above used the existing Python 3.10/Triton 3.8 build.

3. Install the prepared PyHIP snapshot containing the GR read fix:
   ```bash
    cd /opt/pyhip
    git merge-base --is-ancestor 5fbb58319a93b902665af0d2fd5cda2166812c6d HEAD
    python -m pip install --no-deps --no-build-isolation -e .
    cd ..
   ```
   The formal ROCm dependency pins are in `python/pyproject_other.toml`. Update
   its PyHIP references after the fix is merged upstream, using the actual merged
   revision. Until then, use an explicit compatible checkout for this shared-stack
   evaluation; do not let a broad dependency reinstall replace it with an older pin.

4. Install sglang:
   ```bash
   cd /opt
   git clone https://github.com/apinge/sglang.git -b qwen4_v0.5.21
   cd sglang
   # Check out the candidate revision being evaluated, including the native launcher helper.
   # git checkout <evaluation_commit>
   # Build sgl-kernel only when the prepared installation needs rebuilding.
   cd python/sglang/kernels/aot
   cp pyproject_rocm.toml pyproject.toml
   python setup_rocm.py install

   # Register SGLang over the already prepared runtime dependencies.
   cd ../../../..
   cp python/pyproject_other.toml python/pyproject.toml
   SGLANG_BUILD_RUST_EXTS=none \
     python -m pip install --no-deps --no-build-isolation -e python
   ```
   These copies intentionally modify the active `pyproject.toml` files locally.
   Permanent ROCm dependency changes belong in `python/pyproject_other.toml` or
   `python/sglang/kernels/aot/pyproject_rocm.toml`; do not commit the copied variants
   over the repository's default manifests. After source pins are aligned, a fresh
   dependency bootstrap can use the HIP extras with constraints for the selected
   ROCm stack. The commands above reuse dependencies already present in the image.

5. Install ATOM (only for ATOM evaluation):

   Reuse the same system Python and prepare the newer aiter source in a separate
   directory. Do not replace the native `/opt/aiter` editable installation:

   ```bash
   cd /opt
   git clone --branch qwen_atom_sglang_1216 https://github.com/apinge/aiter.git /opt/aiter_main
   cd /opt/aiter_main
   git checkout --detach 12eb26c682ee8a2df4199550294775083e9abac4
   git submodule sync --recursive
   git submodule update --init --recursive
   ```

   The ATOM launcher selects this source tree through environment variables;
   a second `pip install -e` of aiter is not needed. Keep both source trees and
   their native JIT directories separate. If a checkout already exists, verify
   its revision and preserve local changes instead of rerunning the clone block.
   This snapshot's setup hook still pins FlyDSL 0.5.5. Do not run a second
   `pip install -e` for it: that could downgrade the shared FlyDSL installation.
   `PYTHONPATH`, `AITER_META_DIR`, and the separate JIT directory select its
   source at runtime while the installed compiler remains 0.6.0.

   Clone ATOM's compatibility branch into a new `/opt/ATOM` directory:

   ```bash
   cd /opt
   git clone --single-branch --branch compat/qwen38-sglang-production-aiter \
     https://github.com/apinge/ATOM.git /opt/ATOM
   git -C /opt/ATOM checkout --detach 5aee8b1911e77c5f9697a72bbb4a81661e44baac
   ```

   Install only ATOM itself with the same system Python used to launch SGLang:

   ```bash
   cd /opt/ATOM
   ATOM_MESH_BUILD=0 python -m pip install --no-deps --no-build-isolation -e .
   ```

   This uses the existing build tools (`setuptools` with `editable_wheel` support, `wheel`, and
   `setuptools-scm`; the current environment has versions 81.0.0, 0.47.0, and 10.2.1 respectively).
   `--no-deps` preserves the production dependencies, and `--no-build-isolation` reuses these
   build tools. Keep both flags: this ATOM branch declares Transformers 5.16.1, while the tested
   production environment uses 5.12.1. `ATOM_MESH_BUILD=0` skips the Rust mesh build, which is not
   needed for this SGLang plugin launch. No venv or rebuild of Torch, SGLang, or AITER is required
   for this installation; kernels may still JIT-compile on first use.

   Check that the SGLang plugin entry point is installed without loading it:

   ```bash
   python - <<'PY'
   from importlib.metadata import entry_points

   plugin = next(p for p in entry_points(group="sglang.srt.plugins") if p.name == "atom_sglang")
   assert plugin.value == "atom.plugin.sglang.register:register_plugin"
   print("ATOM plugin:", plugin.value)
   PY
   ```

   The native launchers already apply plugin isolation and select their own aiter
   checkout. See [ATOM Qwen3.8 and Native SGLang](#atom-qwen38-and-native-sglang)
   before adding a new launcher or selecting a different source location.


## ATOM Qwen3.8 and Native SGLang

The ATOM evaluation uses the
[apinge/ATOM `compat/qwen38-sglang-production-aiter` branch](https://github.com/apinge/ATOM/tree/compat/qwen38-sglang-production-aiter).
It shares the production Python/Torch/HIP/Triton/FlyDSL environment while selecting
the existing `/opt/aiter_main` source by default. No venv is required for this
source-tree switch. The source revision remains `12eb26c682ee`; only the shared
FlyDSL installation changes from 0.5.5 to 0.6.0.

| Launch mode | aiter Python/META source | Native JIT directory |
| --- | --- | --- |
| Native SGLang | `/opt/aiter` | `/opt/aiter/aiter/jit` by default |
| ATOM-SGLang | `/opt/aiter_main`, or `ATOM_AITER_ROOT` | `<ATOM_AITER_ROOT>/aiter/jit` by default; `ATOM_AITER_JIT_DIR` overrides it |

The ATOM process uses one aiter for both SGLang's common components and the ATOM
model backend. These settings do not load two aiter versions inside one worker,
and they do not switch the installed FlyDSL or Triton package.

Launch Qwen3.8 + MTP with
[`evaluation/launch_atom_sglang_qwen38_flash_next_fp8_mi308x_pure_tp.sh`](launch_atom_sglang_qwen38_flash_next_fp8_mi308x_pure_tp.sh):

```bash
cd /opt/sglang
bash evaluation/launch_atom_sglang_qwen38_flash_next_fp8_mi308x_pure_tp.sh
```

This launcher explicitly selects `SGLANG_PLUGINS=atom_sglang` and sets both external model and
multimodal processor packages to `atom.plugin.sglang.models`. It places `ATOM_AITER_ROOT`
first on `PYTHONPATH`, sets `AITER_META_DIR` to that root and `CK_DIR` to its
`3rdparty/composable_kernel` submodule, and
checks Python 3.10, FlyDSL 0.6.0 and the selected aiter source before launching.
It also prints the selected native JIT directory.

Native HIP/C++ modules such as `module_moe_asm.so` are reused from the selected
checkout's fixed JIT directory. A FlyDSL-only upgrade does not require moving
or rebuilding these modules when the aiter native sources, Python ABI,
Torch/HIP stack and native build options remain the same. Keep each aiter
checkout's native modules separate; a changed native build requires compatible
rebuilt modules or a different `ATOM_AITER_JIT_DIR`.

FlyDSL and Triton manage their own compiler cache keys. The launcher uses their
default locations unless the caller supplies cache environment variables.
FlyDSL normally uses `~/.flydsl/cache`; aiter's FlyDSL AOT cache defaults to its
`aot` subdirectory. `ATOM_CACHE_ROOT` optionally relocates the compiler caches
for an experiment, independently of `ATOM_AITER_JIT_DIR`. When clearing a
FlyDSL cache, clear its actual configured location rather than the native
`aiter/jit/*.so` files. An explicit `AITER_REBUILD` can still force a native build.

If a previous validation used a separate native JIT directory, retain or copy
its completed compatible `.so` files before switching directories. Do not copy
its build locks or interrupt an active builder by replacing its output.
ATOM evaluation remains manual and is not added to native SGLang CI.

Manual validation on 2026-12-23 kept `/opt/aiter_main` at `12eb26c682ee` and
ATOM at `5aee8b1911e7`, with installed FlyDSL 0.6.0 and the unchanged
Python 3.10/Torch/HIP/Triton stack:

- `ATOM/tests/test_aiter_flydsl_gdn.py`, selecting prefill/decode tests: 28
  passed, including state updates and mixed-padding graph replay.
- The actual TP2 + MTP launcher started on GPUs 6,7. Health returned 200;
  logs confirmed the ATOM model implementation, FlyDSL GDN prefill and QSA
  prefill, and the `/opt/aiter_main` source.
- A short arithmetic request returned `42`; a 12,025-token context request
  returned the exact marker from its beginning. Both finished with `stop`.
- The original `check_acc_long_oai.py` request (`xhigh`, 4096-token budget)
  exhausted its budget with repeated reasoning and no final answer. A separate
  0.6.0 run at `temperature=0`, `seed=1234` returned a coherent answer and
  finished with `stop` after 1503 completion tokens. An isolated 0.5.5 server
  using those same fixed request parameters also exhausted 4096 tokens without
  a final answer. Budget exhaustion was therefore not unique to 0.6.0; the
  generations were not identical, and the original request is not recorded as
  an unconditional accuracy pass.

The 0.5.5 comparison used a separate venv; the shared installation stayed at
0.6.0. This verifies startup and selected functional paths, not full-model
accuracy or performance equivalence. The native GDN timing concern above remains
open. Test servers were stopped after validation; the launcher remains available
for manual performance testing.

Defaults are GPUs 6,7, port 7080, TP2/EP1, context length 16384, and Qwen3 reasoning
parsing. `ATOM_VISIBLE_DEVICES`, `ATOM_AITER_ROOT`, `ATOM_AITER_JIT_DIR`, `PORT`, `MODEL_PATH`, `ATOM_CACHE_ROOT` and
`ATOM_LOG_FILE` provide explicit overrides. Choose a different port when comparing
two servers, and pass the same port to the clients, for example:

```bash
cd /opt/sglang
PORT=9080 ATOM_VISIBLE_DEVICES=6,7 \
  bash evaluation/launch_atom_sglang_qwen38_flash_next_fp8_mi308x_pure_tp.sh
# In another shell, after the server is ready:
cd /opt/sglang/evaluation
BENCH_PORT=9080 bash run_qwen38_pure_text_bench.sh
```

All direct **native SGLang** launchers in `evaluation/` already disable the ATOM
plugin and source [`setup_native_aiter.sh`](setup_native_aiter.sh) before Python
preflight checks. For a new native launcher in this directory, use:

```bash
export SGLANG_PLUGINS=none
unset SGLANG_EXTERNAL_MODEL_PACKAGE
unset SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE
source "$(dirname -- "${BASH_SOURCE[0]}")/setup_native_aiter.sh" "${SERVER_PYTHON:-python3}"
```

The helper defaults to `/opt/aiter`, sets `PYTHONPATH`, `AITER_META_DIR`,
`AITER_JIT_DIR` and `CK_DIR` together, and clears inherited HipKittens/Opus source
overrides. `NATIVE_AITER_ROOT` and `NATIVE_AITER_JIT_DIR` select another native
checkout or JIT directory. The root must be a complete source checkout with
`aiter/__init__.py` and `csrc/`.

The helper prints the resolved aiter path and installed Torch/Triton/FlyDSL/PyHIP
versions without importing the GPU backends or initializing the GPU. It does not
force a FlyDSL version over the selected companion ref's dependency pin.
If another checkout in the current directory wins Python's import resolution,
it stops instead of mixing that Python code with native META/JIT resources. Run
from `/opt/sglang` or `evaluation/`, not from another aiter checkout.

In the current SGLang version, an unset or empty `SGLANG_PLUGINS` loads all installed plugins,
including a globally installed ATOM plugin. Clearing only the two external package variables
does not prevent ATOM from applying runtime patches. `none` is a non-matching plugin allowlist
in this environment and prevents that automatic loading. Run the launchers with `bash` rather
than `source` so their settings stay within their own processes.

R-Fork inherits the native selection through its base launcher. Its cross-container
wrapper forwards the same native paths; `NATIVE_AITER_ROOT` there refers to the
checkout **inside the new container**. The CI image selects `/ci/aiter` explicitly,
and the CI driver preserves these two native-stack overrides when cleaning the
server environment. Benchmark, profile and HTTP evaluation clients do not choose
the running server's aiter version.

The two local `launch_qwen38_flash_next_fp8_mi308x_customer_tp2*.sh` profiles are
not tracked in this branch; they are not prerequisites for the guide's commands.


## Tokenizer

- Native SGLang Qwen3.5 and Qwen3.8 launch scripts select `--tokenizer-backend fastokens`.
  The HIP dependencies in `python/pyproject_other.toml` install Fastokens 0.3.6.
- Qwen3.8 base, MTP, and R-Fork CI cases share the TP2/TP4/TP8 launcher.
  The TP1 and long-context launchers also select Fastokens; R-Fork wrappers
  inherit it from the shared launcher.
- Qwen4 uses the checkpoint's native Hugging Face tokenizer and processor.
  Keep the model root as the tokenizer path for multimodal requests.



## Qwen3.5 Target Only Evaluation

Commands below beginning with `./` assume `cd /opt/sglang/evaluation`.


### Launch server

Target model: [sammysun0711/Qwen3.5-397B-A17B-PTPC-FP8](https://huggingface.co/sammysun0711/Qwen3.5-397B-A17B-PTPC-FP8)

```bash
./launch_qwen3.5-397B-fp8_tp8_disable_prefix_cache.sh
```

Target model: [sammysun0711/Qwen3.5-35B-A3B-PTPC-FP8](https://huggingface.co/sammysun0711/Qwen3.5-35B-A3B-PTPC-FP8)

```bash
./launch_qwen3.5-35B-fp8_tp2_disable_prefix_cache.sh
```

At TP2 the launcher overlaps the prefill all-reduces with compute over SDMA through mori (install it as for
Qwen3.8 below; without mori the all-reduce runs, with a warning; `SGLANG_QWEN4_SP_SDMA_RS=0` turns it off)
and selects the FlyDSL GDN decode (`--linear-attn-decode-backend aiter`).
In decode it fuses each layer-boundary all-reduce with the residual add and RMSNorm into one aiter kernel
(`--enable-aiter-allreduce-fusion --disable-aiter-allreduce-fusion-in-prefill`); prefill keeps the SDMA path.
Prefills up to 10240 tokens replay a breakable prefill CUDA graph (`--cuda-graph-backend-prefill breakable
--cuda-graph-max-bs-prefill 10240`). From 3072 tokens the graph runs the SDMA overlap in two row chunks; larger
prefills run it eagerly (2 chunks, 4 from 16384 tokens). Inside the graph the GDN layers keep the FlyDSL prefill
front end (conv + split + q/k L2 norm in one kernel) in their eager break.



### Run benchmark

```bash
./run_qwen35_pure_text_bench.sh
```



### Run GSM8K Accuracy verification

```bash
./run_gsm8k.sh
```



### Run Profile

```bash
./run_qwen35_pure_text_profile.sh
```



## Qwen3.5 + DFlash Evaluation



### Launch server

Target model: [sammysun0711/Qwen3.5-397B-A17B-PTPC-FP8](https://huggingface.co/sammysun0711/Qwen3.5-397B-A17B-PTPC-FP8)
Draft model: [z-lab/Qwen3.5-397B-A17B-DFlash](https://huggingface.co/z-lab/Qwen3.5-397B-A17B-DFlash)

```bash
./launch_qwen3.5-397B-fp8_tp8_dflash_with_prefix_cache.sh
```

Target model: [sammysun0711/Qwen3.5-35B-A3B-PTPC-FP8](https://huggingface.co/sammysun0711/Qwen3.5-35B-A3B-PTPC-FP8)
Draft model: [z-lab/Qwen3.5-35B-A3B-DFlash](https://huggingface.co/z-lab/Qwen3.5-35B-A3B-DFlash)

```bash
./launch_qwen3.5-35B-fp8_tp1_dflash_with_prefix_cache_mfs0.7_bs32.sh
```



### Run benchmark

```bash
./run_qwen35_pure_text_bench.sh
```



### Run GSM8K Accuracy verification

```bash
./run_gsm8k.sh
```



### Run Profile

```bash
./run_qwen35_pure_text_profile.sh
```



## Qwen3.8 + MTP Evaluation



### Launch server

Target model: [sammysun0711/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16](https://huggingface.co/sammysun0711/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16)

```bash
./launch_qwen38_flash_next_fp8_mi308x_pure_tp_4_or_8_or_2.sh
```

The script enables the sequence-parallel hyper-connection residual for prefills of at least 2048 tokens, with its
reduce-scatter and all-gathers overlapped with compute over SDMA through mori (see
`benchmark/qwen4_seq_parallel/README.md`). mori is not in the base image:

```bash
apt-get update && apt-get install -y libibverbs-dev   # build-time only
pip install "amd_mori @ git+https://github.com/apinge/mori.git@addc8bb63540d669540d66ece35a04578da970a8"
```

Without mori the aiter collectives run, with a warning. `SGLANG_QWEN4_SP_SDMA_RS=0`, `SGLANG_QWEN4_SP_SDMA_AG=0` and
`SGLANG_QWEN4_SP_SDMA_AG_MOE=0` keep the corresponding collective on aiter; `SGLANG_QWEN4_SEQ_PARALLEL=0` restores
the all-reduce.



### Run benchmark

```bash
./run_qwen38_pure_text_bench.sh
```



### Run GSM8K Accuracy verification

```bash
./run_gsm8k.sh
```



### Run Profile

```bash
./run_qwen38_pure_text_profile.sh
```

### TP1 startup

Run from `evaluation/`. TP1 enables PLE offload and disables PyHIP QSA by default, without MTP:

```bash
CUDA_VISIBLE_DEVICES=6 HIP_VISIBLE_DEVICES=6 ./launch_qwen38_flash_next_fp8_mi308x_pure_tp1.sh
```

### 1M context

The long-context script defaults to TP2 and `CONTEXT_LEN=1048576`. It sets `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1` to allow a context length beyond the checkpoint's configured limit. `ROPE_TYPE=default` keeps the checkpoint RoPE; `ROPE_TYPE=yarn` applies YaRN with factor 4.0 and original context 262144 through a runtime override.

Start the server from `evaluation/`:

```bash
GPU_DEVICES=6,7 ROPE_TYPE=yarn ./launch_qwen38_flash_next_fp8_mi308x_long_server_1m.sh
```

Send one 1,000,000-token input with 350 output tokens:

```bash
python3 -m sglang.benchmark.serving \
  --backend sglang \
  --model /models/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16 \
  --host 127.0.0.1 --port 7080 \
  --dataset-name random --tokenize-prompt \
  --random-input-len 1000000 \
  --random-output-len 350 \
  --random-range-ratio 1.0 \
  --num-prompts 1 --max-concurrency 1 \
  --warmup-requests 0 --flush-cache \
  --cache-report
```


## Qwen4 35B Evaluation

Target model: [yinfeliu/Qwen4-35B-A3B-PTPC-FP8-PLE-BF16](https://huggingface.co/yinfeliu/Qwen4-35B-A3B-PTPC-FP8-PLE-BF16).

Run from `evaluation/`. TP1/TP2/TP4 use the same launcher, model path
`/models/Qwen4-35B-A3B-PTPC-FP8-PLE-BF16`, port `7080` and served model name `Qwen4-35B-A3B`.
The defaults are TP2, EAGLE MTP 3/1/4 and 256K context, with SDMA and KV FP4 round-trip disabled.
Weights remain PTPC FP8 and the KV cache uses BF16.
The launcher enables `SGLANG_HC_MIX_DECODE`, `SGLANG_KV_FP4_FUSED` and
`SGLANG_QWEN4_FUSE_LAYER_HC_NORM` by default; set one to `0` to use the previous path.
`SGLANG_AITER_MOE_SORT_DISPATCH_GFX942` and `SGLANG_AITER_MOE_UNTUNED_BLOCK_M`
default to `0`, preserving aiter's existing sorting and tile selection.
Run one configuration at a time; override `MODEL_PATH` or `PORT` as needed.
Console output is also saved under `evaluation/logs/`, with TP, MTP and a UTC timestamp in the filename.
Set `LOG_FILE=/path/to/server.log` to choose another log file.

### Launch server

```bash
# TP1 + MTP
TP_SIZE=1 bash launch_qwen4_35b_a3b_fp8_mi308x_tp1_tp2_tp4.sh

# TP2 + MTP (default)
TP_SIZE=2 bash launch_qwen4_35b_a3b_fp8_mi308x_tp1_tp2_tp4.sh

# TP2 target-only
TP_SIZE=2 MTP=0 bash launch_qwen4_35b_a3b_fp8_mi308x_tp1_tp2_tp4.sh

# TP4 + MTP
TP_SIZE=4 bash launch_qwen4_35b_a3b_fp8_mi308x_tp1_tp2_tp4.sh
```

To re-enable KV FP4 round-trip for comparison, append the model-config override:

```bash
TP_SIZE=2 bash launch_qwen4_35b_a3b_fp8_mi308x_tp1_tp2_tp4.sh \
  --json-model-override-args '{"text_config":{"kv_fp4_quant":true}}'
```

### Run benchmark

Use the same workload for TP1/TP2/TP4: 8,000 input tokens, 500 output tokens,
128 requests at concurrency 8, with 10 warmup requests.

```bash
BENCH_MODEL=/models/Qwen4-35B-A3B-PTPC-FP8-PLE-BF16 \
BENCH_SERVED_MODEL=Qwen4-35B-A3B BENCH_PORT=7080 \
INPUT_TOKENS=8000 OUTPUT_TOKENS=500 MAX_CONCURRENCY=8 \
NUM_PROMPTS=128 WARMUP_REQUESTS=10 DATASET_NAME=random \
bash run_qwen35_pure_text_bench.sh
```

### Run GSM8K

Use the shared evaluator for all TP sizes; defaults are 200 questions, 5-shot and temperature 0.
Use a fresh result directory for each run. If the server's `PORT` is overridden,
set `BENCH_PORT` to the same value for both benchmark and GSM8K.

```bash
PYTHONPATH=/opt/sglang/python:/opt/aiter \
HIP_VISIBLE_DEVICES=4,5 CUDA_VISIBLE_DEVICES=4,5 \
BENCH_PORT=7080 BENCH_SERVED_MODEL=Qwen4-35B-A3B \
GSM8K_OUTPUT_DIR="gsm8k-qwen4-$(date -u +%Y%m%dT%H%M%SZ)" \
bash run_gsm8k.sh
```

<details>
<summary>Qwen3.5, Qwen3.8 & Qwen4 CI Overview</summary>

### PR test:
- These GPU CI cases evaluate native SGLang only. The optional ATOM-SGLang setup above is for manual evaluation; it adds no ATOM installation step, case or matrix entry to this CI flow.
- CI runs each selected case in its own GitHub Actions matrix job using `evaluation/Dockerfile.ci` and the existing launch, benchmark, `run_gsm8k.sh`, and `run_multimodal_test.sh` scripts.
- The default image is `rocm/ali-private:ubuntu22.04_rocm7.14.0_cp310_torch2.12.0_sglang_4d63dea_aiter_514c166_20261105_v2`. All Qwen3.5/Qwen3.8 launchers select `--mm-feature-transport cuda_ipc`. CI enables rocJPEG and supplies the ROCm libva driver settings.
- Non-draft fork PRs require the `run-qwen4-ci` label to run GPU cases. Adding the label triggers a new run through the `labeled` event.
- Case jobs run serially on the shared host, each with its own image container, console logs, and result artifact. Docker builds reuse cached layers.
- CI skips Docker registry login and requires the configured base image (`QWEN4_BASE_IMAGE`, or the workflow default) in each GPU runner's Docker image store. A missing image fails the case before the build. The default Docker builder uses the cached image with `--pull=false`, and case containers use `--pull=never`.
- Each new CI run resolves AITER `qwen38-flash-next-dev` and pyhip `dev` to their latest commits. Cases and GPU-only retries use the same resolved SHAs, recorded in `build.json`. Manual and reusable workflows accept `aiter_ref` and `pyhip_ref` overrides; companion-repository callers default to their PR or workflow commit.
- CI installs the selected aiter at `/ci/aiter` and exports `NATIVE_AITER_ROOT=/ci/aiter`; the driver preserves it for native launchers. For cross-repository fixes not yet merged into their default development branches, select compatible companion refs explicitly instead of assuming that resolving the default branches includes them. The shared-stack snapshot above does not alter CI's default refs or the formal Python dependency pins.
- Each GPU case job has a 60-minute timeout, including the image build. Cancellation stops its container, and the container also exits after 60 minutes from creation so its server workers cannot keep holding GPUs if the runner disconnects. Timed-out cases fail the final CI gate.
- The final **Qwen4 CI** job calls `python3 scripts/ci/qwen4_ci.py summarize` to publish one combined table and the number of passing cases (for example, **9/9** for the default PR matrix).
- The default case order is Qwen4 35B TP2 base/MTP, Qwen3.8 Flash TP2 base/MTP/R-Fork, Qwen3.5 35B TP2 base, Qwen3.5 35B TP2 C1, Qwen3.5 35B TP1 DFlash, Qwen3.5 397B TP8 base, then Qwen3.5 397B TP8 DFlash. Local runs and the Actions matrix use this order. PR runs skip `Qwen3.8-Flash-TP2-RFork`; it runs in the daily schedule, or when selected with the `case` input. Direct local runs can evaluate multiple cases in one container and share its normal kernel cache:

```bash
python3 scripts/ci/qwen4_ci.py --models-root /raid/models \
  --client-root /path/to/pinned-client --output /tmp/qwen4-results-new
```

For serving cases, the default command runs **performance, GSM8K accuracy, then a multimodal smoke test** against the
same server. The R-Fork case checks startup, transferred weights, and GSM8K instead.
Use it without `--accuracy-only` or `--smoke` for the full workload.
Performance uses 10 warmup requests. `Qwen3.5-35B-TP2-Base` runs
`run_qwen35_pure_text_bench.sh` with 256 random requests at concurrency 8.
Other serving cases, including `Qwen3.5-35B-TP2-C1` (the TP2 base server at concurrency 1), use 128 random requests at concurrency 1.
Qwen3.5 and Qwen4 use 8,000 input / 500 output tokens (`Qwen3.5-35B-TP2-C1` uses 5,000 / 500), and Qwen3.8 uses 12,000 / 350.
Accuracy scores 200 examples and enforces the recorded gate.
`Qwen3.5-35B-TP2-Base` also fails when its server log does not show the FlyDSL GDN decode or, after the full
performance phase, the SDMA all-reduce overlap, so a missing mori cannot pass silently.

Resolve both development branches before building the local image. Passing their
SHAs refreshes changed sources while preserving Docker's cache for unchanged layers:

```bash
mkdir -p /tmp/qwen4-buildx
aiter_sha=$(git ls-remote https://github.com/apinge/aiter.git refs/heads/qwen38-flash-next-dev | awk '{print $1}')
pyhip_sha=$(git ls-remote https://github.com/tingqli/pyhip.git refs/heads/dev | awk '{print $1}')
BUILDX_CONFIG=/tmp/qwen4-buildx docker build --network=host --progress=plain \
  --build-arg "AITER_REF=$aiter_sha" --build-arg "PYHIP_REF=$pyhip_sha" \
  -f evaluation/Dockerfile.ci -t qwen4-ci:local .
```

Use that image to run the local benchmark and accuracy checks:

```bash
(
  set -euo pipefail
  qwen4_work=$(mktemp -d /tmp/qwen4-local.XXXXXX)
  qwen4_container="$(basename "$qwen4_work")"
  echo "Results: $qwen4_work"
  touch /tmp/qwen4-mi308x.lock
  docker run -d --name "$qwen4_container" --device /dev/kfd --device /dev/dri \
    --ipc=host --network=host --group-add video --ulimit nofile=65536:65536 \
    --security-opt seccomp=unconfined \
    -v /raid/models:/models:ro -v "$qwen4_work:/results" \
    -v /tmp/qwen4-mi308x.lock:/tmp/qwen4-mi308x.lock \
    qwen4-ci:local sleep infinity
  cleanup() {
    docker exec "$qwen4_container" chown -R "$(id -u):$(id -g)" /results || true
    docker rm -f "$qwen4_container" >/dev/null || true
  }
  trap cleanup EXIT
  docker cp "$qwen4_container:/ci/build.json" "$qwen4_work/build.json"
  docker exec "$qwen4_container" python3 scripts/ci/qwen4_ci.py \
    --case Qwen3.5-397B-TP8-DFlash --gpus 0,1,2,3,4,5,6,7 \
    --port 17880 --output /results/evaluation \
    2>&1 | tee "$qwen4_work/console.log"
  cat "$qwen4_work/evaluation/summary.md"
)
```

Remove `--case Qwen3.5-397B-TP8-DFlash` to run all cases sequentially, or pass
comma-separated case IDs from the table below.

The command exits nonzero for launch errors, incomplete requests, invalid results, or an accuracy regression. Logs, native JSON/HTML reports, and `summary.md` are written under the fresh output directory. Build provenance lists the source commits and installed package versions. Keep `QWEN4_WORK_ROOT` outside `/home` on hosts with limited home storage; Docker layers remain in the daemon's data root.
Use a fresh `--output-dir` for each direct evaluator run. Ordinary evaluations retain model-specific report filenames; strict GSM8K runs use `gsm8k.json/html`.

Default serving runs use the performance workloads described above and 200 GSM8K examples each (the R-Fork case runs GSM8K only). The accuracy gate permits at most a 3% relative drop: `score >= recorded_reference * 0.97`; performance thresholds are advisory.


| Case ID                 | Reference | Minimum correct / 200 |
| ----------------------- | --------- | --------------------- |
| Qwen4-35B-TP2-Base       | 97.0%     | 189                   |
| Qwen4-35B-TP2-MTP        | 97.0%     | 189                   |
| Qwen3.8-Flash-TP2-Base  | 98.0%     | 191                   |
| Qwen3.8-Flash-TP2-MTP   | 98.5%     | 192                   |
| Qwen3.8-Flash-TP2-RFork | 98.0%     | 191                   |
| Qwen3.5-35B-TP2-Base    | 97.0%     | 189                   |
| Qwen3.5-35B-TP2-C1      | 97.0%     | 189                   |
| Qwen3.5-35B-TP1-DFlash  | 97.0%     | 189                   |
| Qwen3.5-397B-TP8-Base   | 99.0%     | 193                   |
| Qwen3.5-397B-TP8-DFlash | 98.5%     | 192                   |

Each case runs on the first idle GPUs (under 1 GiB used) among `--gpus`, which
defaults to all eight; use `--case Qwen3.5-35B-TP1-DFlash --gpus 2,3` to restrict
the candidates. Comma-separated case IDs and GPU indices are supported. A selected subset
reports its coverage and does not reuse prior results. `--accuracy-only` runs the
200-example gate without the performance benchmark. `--smoke` uses two requests
and two examples and reports diagnostic results with the accuracy gate disabled.
`--port` selects an unused server port.

`Qwen3.8-Flash-TP2-RFork` checks R-Fork scale-out within one container. CI runs it daily, not on PRs; select it with the `case` input to run it on demand. It uses four idle GPUs:
1. It starts a TP2 seed on the first two, loaded from disk on `--port`.
2. It starts a second TP2 instance on the other two, on `--port + 1`, with `--load-format remote_instance` over RCCL. Transfer group ports start at 62000.
3. The case fails if any of these hold:
   - the new instance does not load via R-Fork;
   - any rank's per-tensor checksums (`SGLANG_DEBUG_WEIGHT_CHECKSUM_DIR`) differ from the seed's;
   - the new instance fails the GSM8K gate.
4. The summary also reports the new instance's startup time and `load_weight`. The seed log is `seed.log`; the new instance's log is `server.log`.

R-Fork does not run the multimodal smoke test; its multimodal summary column is
`not applicable`. Serving cases require a successful multimodal response and
rocJPEG request-batch decoding, including in daily pressure runs.


### Daily Pressure Test
- The daily run starts at **04:00 China time** and runs pressure and multimodal checks for serving cases. The R-Fork case checks loading and weight checksums instead, then the seed and server logs.
- Pressure uses `benchmark_example-20261013-363695ea/concurrency/run.sh` with `LLM_AUTO_SEQ_SIGMA=4`. Qwen3.8 uses `tk_in:12000,tk_out:350,conc:1-2-4-8-12-16-32`; Qwen3.5 uses `tk_in:8000,tk_out:500,conc:1-2-4-8-12-16-32`. Fixed concurrency levels use 8, 8, 8, 16, 32, 32, and 64 main requests respectively, with repost warmups disabled.
- CI checks the complete server log for error, core-dump, segmentation-fault, and GPU memory-access-fault markers. Matches fail the case. The daily summary shows each case's status, multimodal status, and any failure messages. The original `server.log`, pressure console log, and multimodal response are retained for debugging.
- To run one pressure case locally, add `--pressure` to the driver command. `--smoke --pressure` runs two requests at concurrency one. The CI image adds the pinned concurrency-client packages without upgrading the serving runtime;
</details>
