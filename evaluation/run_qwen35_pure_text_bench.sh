#!/usr/bin/env bash
set -euo pipefail

model="${BENCH_MODEL:-/models/Qwen3.5-397B-A17B-PTPC-FP8}"
input_tokens="${INPUT_TOKENS:-8000}"
output_tokens="${OUTPUT_TOKENS:-500}"
num_prompts="${NUM_PROMPTS:-128}"
max_concurrency="${MAX_CONCURRENCY:-1}"
warmup_requests="${WARMUP_REQUESTS:-10}"
dataset_name="${DATASET_NAME:-random}"
host="${BENCH_HOST:-localhost}"
port="${BENCH_PORT:-7080}"
log_file="${BENCH_LOG_FILE:-pure_text_perf.log}"

echo "bench model: ${model}"
echo "input tokens: ${input_tokens}"
echo "output tokens: ${output_tokens}"
echo "max concurrency: ${max_concurrency}"
echo "num prompts: ${num_prompts}"
echo "dataset-name: ${dataset_name}"

if [[ -n "${CACHE_HIT_RATE:-}" ]]; then
    # Each batch-size entry is a separate, sequentially measured request.
    run_batches() {
        local count="$1" output_len="$2" result="$3" i
        local batch_sizes=()
        for ((i=0; i<count; i++)); do batch_sizes+=(1); done
        python3 -m sglang.benchmark.one_batch_server \
            --model-path None --base-url "http://${host}:${port}" --local-tokenizer-path "$model" \
            --dataset-name "$dataset_name" --seed "${BENCH_SEED:-42}" \
            --dataset-path "${DATASET_PATH:-/models/benchmark_datasets/ShareGPT_V3_unfiltered_cleaned_split.json}" \
            --batch-size "${batch_sizes[@]}" --input-len "$input_tokens" --output-len "$output_len" \
            --skip-warmup --cache-hit-rate "$CACHE_HIT_RATE" --result-filename "$result" 2>&1 | tee -a "$log_file"
    }
    if (( warmup_requests > 0 )); then
        run_batches "$warmup_requests" 32 /dev/null
    fi
    run_batches "$num_prompts" "$output_tokens" "${BENCH_OUTPUT_FILE:-performance.jsonl}"
    exit 0
fi

python3 -m sglang.bench_serving \
    --backend sglang \
    --model "${model}" \
    --served-model-name "${BENCH_SERVED_MODEL:-$model}" \
    --dataset-path "${DATASET_PATH:-/models/benchmark_datasets/ShareGPT_V3_unfiltered_cleaned_split.json}" \
    --seed "${BENCH_SEED:-42}" \
    --flush-cache --output-details \
    --output-file "${BENCH_OUTPUT_FILE:-performance.jsonl}" \
    --dataset-name "${dataset_name}" \
    --host "${host}" \
    --port "${port}" \
    --num-prompts "${num_prompts}" \
    --random-input-len "${input_tokens}" \
    --random-output-len "${output_tokens}" \
    --random-range-ratio 1.0 \
    --warmup-requests "${warmup_requests}" \
    --max-concurrency "${max_concurrency}" 2>&1 | tee "${log_file}"
