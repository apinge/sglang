#!/usr/bin/env bash
set -euo pipefail

export INPUT_TOKENS=5000 DATASET_NAME=random-ids MAX_CONCURRENCY=1
export NUM_PROMPTS="${NUM_PROMPTS:-8}" WARMUP_REQUESTS=1 BENCH_OUTPUT_FILE=prefill_5k.jsonl
exec bash "$(dirname "$0")/run_qwen35_pure_text_bench.sh" --tokenize-prompt
