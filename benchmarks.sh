#!/usr/bin/env bash
set -u

BENCH_DIR="benchmarks"
mkdir -p "$BENCH_DIR"

PROMPTS="${PROMPTS:-1}"
MAX_TOKENS="${MAX_TOKENS:-512}"
TEMPERATURE="${TEMPERATURE:-0}"
WARMUP="${WARMUP:-1}"

MODELS=(
  "mlx-community/Qwen3.5-122B-A10B-8bit"
  "mlx-community/Qwen3.5-122B-A10B-bf16"
  "mlx-community/Qwen3.5-122B-A10B-mxfp4"
  "mlx-community/Qwen3.5-397B-A17B-4bit"
  "mlx-community/Qwen3.5-9B-MLX-4bit"
  "mlx-community/Qwen3.5-9B-bf16"
  "mlx-community/Qwen3.6-27B-8bit"
  "mlx-community/Qwen3.6-27B-OptiQ-4bit"
  "mlx-community/Qwen3.6-27B-bf16"
  "mlx-community/Qwen3.6-27B-mxfp4"
  "mlx-community/Qwen3.6-35B-A3B-8bit"
  "mlx-community/Qwen3.6-35B-A3B-bf16"
  "mlx-community/Qwen3.6-35B-A3B-nvfp4"
)

sanitize_filename() {
  printf '%s' "$1" | sed 's#/#__#g'
}

for model in "${MODELS[@]}"; do
  name="$(sanitize_filename "$model")"
  log_file="${BENCH_DIR}/${name}.txt"
  json_file="${BENCH_DIR}/${name}.json"

  echo "============================================================"
  echo "Benchmarking: $model"
  echo "Log:  $log_file"
  echo "JSON: $json_file"
  echo "============================================================"

  (
    echo "Model: $model"
    echo "Started: $(date '+%Y-%m-%d %H:%M:%S')"
    echo

    /usr/bin/time -l vllm-mlx-bench \
      --model "$model" \
      --prompts "$PROMPTS" \
      --max-tokens "$MAX_TOKENS" \
      --temperature "$TEMPERATURE" \
      --warmup "$WARMUP" \
      --output "$json_file"

    status=$?

    echo
    echo "Exit status: $status"
    echo "Finished: $(date '+%Y-%m-%d %H:%M:%S')"

    exit "$status"
  ) > "$log_file" 2>&1

  status=$?

  if [ "$status" -eq 0 ]; then
    echo "OK: $model"
  else
    echo "FAILED: $model"
    echo "See: $log_file"
  fi

  echo
done

echo "All benchmark attempts completed."
