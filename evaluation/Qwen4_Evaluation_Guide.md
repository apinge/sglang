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

1. Docker image:
  ```bash
   rocm/ali-private:ubuntu22.04_rocm7.14.0_cp310_torch2.12.0_sglang_d0a5b96_aiter_b7aed05_20261020
  ```
2. Install aiter:
  ```bash
   cd /opt
   pip uninstall -y amd-aiter
   rm -rf /opt/aiter ~/.aiter
   git clone https://github.com/apinge/aiter.git -b qwen38-flash-next-dev
   cd aiter
   # git checkout <target_commit>
   git submodule sync && git submodule update --init --recursive
   pip install -e .
  ```
3. Setup pyhip
  ```bash
    cd /opt
    pip uninstall -y pyhip
    rm -rf pyhip
    git clone https://github.com/tingqli/pyhip.git -b dev
    cd pyhip
    pip install -e .
    cd ..
  ```
4. Install sglang:
  ```bash
   cd /opt
   pip uninstall -y sglang sglang-kernel
   rm -rf /opt/sglang
   git clone https://github.com/apinge/sglang.git -b qwen4_v0.5.21
   cd sglang
   # git checkout <target_commit>
   # Compile sgl-kernel
   pip install --upgrade pip
   cd python/sglang/kernels/aot
   python setup_rocm.py install

   # Install sglang python package
   cd ../../../..
   rm -rf python/pyproject.toml && mv python/pyproject_other.toml python/pyproject.toml
   SGLANG_BUILD_RUST_EXTS=none pip install -e "python[all_hip]"
  ```
5. Install ATOM (only for ATOM evaluation):

   Reuse the production environment prepared above. Clone the compatibility branch into a new
   `/opt/ATOM` directory. If that directory already exists, verify its branch/commit and preserve
   local changes instead of cloning over it.

   ```bash
   cd /opt
   git clone --single-branch --branch compat/qwen38-sglang-production-aiter \
     https://github.com/apinge/ATOM.git /opt/ATOM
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

   Before starting any pure SGLang evaluation in this shared environment, apply the three
   isolation settings in [ATOM Qwen3.8 and Native SGLang](#atom-qwen38-and-native-sglang) below.


## ATOM Qwen3.8 and Native SGLang

The final ATOM evaluation uses the
[apinge/ATOM `compat/qwen38-sglang-production-aiter` branch](https://github.com/apinge/ATOM/tree/compat/qwen38-sglang-production-aiter).
It shares the existing production SGLang/AITER environment and system Python; no venv is required.

Launch Qwen3.8 + MTP with
[`evaluation/launch_atom_sglang_qwen38_flash_next_fp8_mi308x_pure_tp.sh`](launch_atom_sglang_qwen38_flash_next_fp8_mi308x_pure_tp.sh):

```bash
cd /opt/sglang
bash evaluation/launch_atom_sglang_qwen38_flash_next_fp8_mi308x_pure_tp.sh
```

This launcher explicitly selects `SGLANG_PLUGINS=atom_sglang` and sets both external model and
multimodal processor packages to `atom.plugin.sglang.models`. `MODEL_PATH`, `SERVED_MODEL_NAME`,
`HOST`, `PORT`, `TP_SIZE`, `MTP` (default `1`; `0` serves the target model only) and `LOG_FILE`
override its defaults, and extra arguments are passed to the server. The ATOM CI cases below use it.

For **pure SGLang** evaluation, including Qwen3.5 and Qwen3.8, add the following to each native
launch script **before any Python process starts**, including preflight checks:

```bash
export SGLANG_PLUGINS=none
unset SGLANG_EXTERNAL_MODEL_PACKAGE
unset SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE
```

In the current SGLang version, an unset or empty `SGLANG_PLUGINS` loads all installed plugins,
including a globally installed ATOM plugin. Clearing only the two external package variables
does not prevent ATOM from applying runtime patches. `none` is a non-matching plugin allowlist
in this environment and prevents that automatic loading. Run the launchers with `bash` rather
than `source` so their settings stay within their own processes.


## Tokenizer

- Native SGLang Qwen3.5 and Qwen3.8 launch scripts select `--tokenizer-backend fastokens`.
  The HIP dependencies in `python/pyproject_other.toml` install Fastokens 0.3.6.
- Qwen3.8 base, MTP, and R-Fork CI cases share the TP2/TP4/TP8 launcher.
  The TP1 and long-context launchers also select Fastokens; R-Fork wrappers
  inherit it from the shared launcher.
- Qwen4 uses the checkpoint's native Hugging Face tokenizer and processor.
  Keep the model root as the tokenizer path for multimodal requests.



## Qwen3.5 Target Only Evaluation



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
The launcher also enables the MI308X decode kernels `SGLANG_HC_MIX_DECODE`, `SGLANG_KV_FP4_FUSED`,
`SGLANG_AITER_MOE_SORT_DISPATCH_GFX942`, `SGLANG_AITER_MOE_UNTUNED_BLOCK_M` and `SGLANG_QWEN4_FUSE_LAYER_HC_NORM`;
set one to `0` to use the previous path.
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
<summary>Qwen 3.5 & Qwen 3.8 CI Overview</summary>
### PR test:
- CI runs each selected case in its own GitHub Actions matrix job using `evaluation/Dockerfile.ci` and the existing launch, benchmark, `run_gsm8k.sh`, and `run_multimodal_test.sh` scripts.
- The default image is `rocm/ali-private:ubuntu22.04_rocm7.14.0_cp310_torch2.12.0_sglang_4d63dea_aiter_514c166_20261105_v2`. All Qwen3.5/Qwen3.8 launchers select `--mm-feature-transport cuda_ipc`. CI enables rocJPEG and supplies the ROCm libva driver settings.
- Non-draft fork PRs require the `run-qwen4-ci` label to run GPU cases. Adding the label triggers a new run through the `labeled` event.
- Case jobs run serially on the shared host, each with its own image container, console logs, and result artifact. Docker builds reuse cached layers.
- CI skips Docker registry login and requires the configured base image (`QWEN4_BASE_IMAGE`, or the workflow default) in each GPU runner's Docker image store. A missing image fails the case before the build. The default Docker builder uses the cached image with `--pull=false`, and case containers use `--pull=never`.
- Each new CI run resolves AITER `qwen38-flash-next-dev` and pyhip `dev` to their latest commits. Cases and GPU-only retries use the same resolved SHAs, recorded in `build.json`. Manual and reusable workflows accept `aiter_ref` and `pyhip_ref` overrides; companion-repository callers default to their PR or workflow commit.
- Each GPU case job has a 60-minute timeout, including the image build. Cancellation stops its container, and the container also exits after 60 minutes from creation so its server workers cannot keep holding GPUs if the runner disconnects. Timed-out cases fail the final CI gate.
- The final **Qwen4 CI** job calls `python3 scripts/ci/qwen4_ci.py summarize` to publish one combined table and the number of passing cases (for example, **7/7**).
- The default case order is Qwen3.8 Flash TP2 base, Qwen3.8 Flash TP2 MTP, Qwen3.8 Flash TP2 R-Fork, Qwen3.5 35B TP2 base, Qwen3.5 35B TP2 C1, Qwen3.5 35B TP1 DFlash, Qwen3.5 397B TP8 base, then Qwen3.5 397B TP8 DFlash. Local runs and the Actions matrix use this order. PR runs skip `Qwen3.8-Flash-TP2-RFork`; it runs in the daily schedule, or when selected with the `case` input. Direct local runs can evaluate multiple cases in one container and share its normal kernel cache:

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
Qwen3.5 uses 8,000 input / 500 output tokens (`Qwen3.5-35B-TP2-C1` uses 5,000 / 500), and Qwen3.8 uses 12,000 / 350.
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

Default runs evaluate all cases with 128 fixed-length performance requests and 200 GSM8K examples each (the R-Fork case runs GSM8K only). The accuracy gate permits at most a 3% relative drop: `score >= recorded_reference * 0.97`; performance thresholds are advisory.


| Case ID                 | Reference | Minimum correct / 200 |
| ----------------------- | --------- | --------------------- |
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

### ATOM CI
- `.github/workflows/atom-ci.yml` (**ATOM MI308X CI**) runs SGLang with the ATOM model backend on the same harness, image recipe, models, evaluation scripts and GSM8K references. PRs run it only with the `run-atom-ci` label (otherwise the workflow is skipped); it also runs daily at **06:00 China time** and on manual dispatch.
- Each run resolves [apinge/ATOM `compat/qwen38-sglang-production-aiter`](https://github.com/apinge/ATOM/tree/compat/qwen38-sglang-production-aiter) (or the `atom_repository` / `atom_ref` inputs) once, like AITER and pyhip. `evaluation/Dockerfile.ci` installs it with `--build-arg ATOM_REF=<sha>` (and `ATOM_REPOSITORY`; `--no-deps`, `ATOM_MESH_BUILD=0`); without `ATOM_REF` the image has no ATOM, as for Qwen4 CI.
- Cases, all run by default:
  - `Qwen3.8-Flash-TP2-ATOM-MTP` (98.5%) and `Qwen3.8-Flash-TP2-ATOM-Base` (98.0%): `launch_atom_sglang_qwen38_flash_next_fp8_mi308x_pure_tp.sh` with `MTP=1` / `MTP=0`, the Qwen3.8 performance workload (12,000 / 350 tokens, concurrency 1).
  - `Qwen4-35B-TP2-ATOM-MTP` (98.5%): `launch_atom_sglang_qwen4_35b_a3b_fp8_mi308x_tp.sh`, the Qwen3.5 workload (8,000 / 500 tokens, concurrency 1). It needs ATOM with Qwen4-35B support ([ROCm/ATOM #4160](https://github.com/ROCm/ATOM/pull/4160): `qwen4_moe` config aliases and the hidden-2048 hyper-connection row kernel).
  - Each case also runs GSM8K and the multimodal smoke test with rocJPEG.
- SGLang silently serves its native model when an external model package fails to import, so every ATOM case also fails unless `server.log` shows `ATOM model class for Qwen4ExpForConditionalGeneration is <class 'atom....'>`.
- Each case job has a 90-minute timeout (ATOM's Triton GDN kernels autotune during server warmup). The final **ATOM CI** job publishes the summary. Run the cases locally with an ATOM image: `python3 scripts/ci/qwen4_ci.py --suite atom [--case <ID>]`.
</details>
