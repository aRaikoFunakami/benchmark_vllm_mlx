#!/usr/bin/env bash
#
# Usage:
#   1. Save this file as:
#        run_models.sh
#
#   2. Create prompt files:
#        mkdir -p prompts
#        vi prompts/yahoo_transit.txt
#        vi prompts/another_test.txt
#
#      All *.txt files under ./prompts are loaded automatically.
#
#   3. Configure endpoints if needed:
#        export PUBLIC_HOST=your-server.example.com
#        export PORT=8000
#
#      Copilot uses:
#        http://${PUBLIC_HOST}:${PORT}/v1
#
#      Claude Code uses:
#        http://${PUBLIC_HOST}:${PORT}
#
#   4. Run:
#        chmod +x run_models.sh
#        ./run_models.sh
#
#   5. Outputs:
#        outputs/output_copilot__<model>__<prompt_name>.txt
#        outputs/output_claude__<model>__<prompt_name>.txt
#        server_logs/server_<model>.log
#
# Notes:
#   - macOS compatible: does not use setsid, timeout, or date -Is.
#   - Each model starts one vllm-mlx server.
#   - If the server does not become ready, that model is skipped.
#   - For each prompt file, copilot is run first, then claude is run.
#   - Each client run is killed after CLIENT_TIMEOUT_SEC seconds.
#   - Claude Code is run with --dangerously-skip-permissions.
#   - Claude Code requires an Anthropic-compatible gateway.
#     If vllm-mlx only exposes OpenAI-compatible /v1/chat/completions,
#     Claude Code needs a proxy/shim that provides Anthropic /v1/messages.

set -Eeuo pipefail

PORT=8000
HOST="0.0.0.0"
PUBLIC_HOST="${PUBLIC_HOST:-localhost}"

COPILOT_BASE_URL="http://${PUBLIC_HOST}:${PORT}/v1"
CLAUDE_BASE_URL="http://${PUBLIC_HOST}:${PORT}"
CLAUDE_AUTH_TOKEN="dummy"

READY_TEXT="Starting server at http://0.0.0.0:${PORT}"
READY_TIMEOUT_SEC=900
CLIENT_TIMEOUT_SEC=1800

PROMPT_DIR="./prompts"
OUTPUT_DIR="./outputs"
SERVER_LOG_DIR="./server_logs"

mkdir -p "$OUTPUT_DIR" "$SERVER_LOG_DIR"

MODELS=(
  "mlx-community/Qwen3.5-122B-A10B-bf16"
#  "mlx-community/Qwen3.5-122B-A10B-mxfp4"
#  "mlx-community/Qwen3.5-397B-A17B-4bit"
#  "mlx-community/Qwen3.5-9B-MLX-4bit"
  "mlx-community/Qwen3.5-9B-bf16"
#  "mlx-community/Qwen3.6-27B-OptiQ-4bit"
  "mlx-community/Qwen3.6-27B-bf16"
#  "mlx-community/Qwen3.6-27B-mxfp4"
  "mlx-community/Qwen3.6-35B-A3B-bf16"
#  "mlx-community/Qwen3.6-35B-A3B-nvfp4"
  "mlx-community/Qwen3-Coder-Next-bf16"
)

now_iso() {
  date "+%Y-%m-%dT%H:%M:%S%z"
}

start_server() {
  local repo="$1"
  local model="$2"
  local log_file="$3"

  vllm-mlx serve "$repo" \
    --port "$PORT" \
    --continuous-batching \
    --host "$HOST" \
    --served-model-name "$model" \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    >"$log_file" 2>&1 &

  echo $!
}

cleanup_pid() {
  local pid="${1:-}"

  [[ -z "$pid" ]] && return

  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true

    for _ in {1..30}; do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done

    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
    fi

    wait "$pid" 2>/dev/null || true
  fi
}

cleanup_server() {
  local pid="${1:-}"

  cleanup_pid "$pid"

  for _ in {1..30}; do
    if ! lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
}

wait_ready() {
  local log_file="$1"
  local server_pid="$2"
  local start_ts
  start_ts=$(date +%s)

  while true; do
    if grep -Fq "$READY_TEXT" "$log_file"; then
      return 0
    fi

    if ! kill -0 "$server_pid" 2>/dev/null; then
      echo "SERVER_EXITED_UNEXPECTEDLY"
      echo
      echo "---- server log ----"
      cat "$log_file" || true
      echo "--------------------"
      return 1
    fi

    if (( $(date +%s) - start_ts > READY_TIMEOUT_SEC )); then
      echo "SERVER_READY_TIMEOUT"
      echo
      echo "---- server log ----"
      cat "$log_file" || true
      echo "--------------------"
      return 1
    fi

    sleep 2
  done
}

run_with_watchdog() {
  local output_file="$1"
  shift

  local tmp_file="${output_file}.tmp"

  "$@" >"$tmp_file" 2>&1 &
  local client_pid=$!

  local start_ts
  start_ts=$(date +%s)

  while kill -0 "$client_pid" 2>/dev/null; do
    if (( $(date +%s) - start_ts > CLIENT_TIMEOUT_SEC )); then
      echo "WATCHDOG_TIMEOUT: killing client PID=${client_pid}" >>"$tmp_file"

      kill -TERM "$client_pid" 2>/dev/null || true
      sleep 5
      kill -KILL "$client_pid" 2>/dev/null || true
      wait "$client_pid" 2>/dev/null || true

      cat "$tmp_file"
      rm -f "$tmp_file"
      return 124
    fi

    sleep 2
  done

  wait "$client_pid"
  local status=$?

  cat "$tmp_file"
  rm -f "$tmp_file"

  return "$status"
}

run_client() {
  local runner="$1"
  local model="$2"
  local prompt_file="$3"
  local output_file="$4"

  {
    echo "RUNNER=${runner}"
    echo "MODEL=${model}"
    echo "PROMPT_FILE=${prompt_file}"
    echo "STARTED_AT=$(now_iso)"
    echo

    set +e

    if [[ "$runner" == "copilot" ]]; then
      export COPILOT_PROVIDER_BASE_URL="$COPILOT_BASE_URL"
      export COPILOT_PROVIDER_TYPE="openai"
      export COPILOT_MODEL="$model"

      run_with_watchdog "$output_file" \
        bash -lc 'time copilot --allow-all -p "$(cat "$1")"' _ "$prompt_file"

    elif [[ "$runner" == "claude" ]]; then
      export ANTHROPIC_BASE_URL="$CLAUDE_BASE_URL"
      export ANTHROPIC_API_KEY="$CLAUDE_AUTH_TOKEN"
      export ANTHROPIC_AUTH_TOKEN="$CLAUDE_AUTH_TOKEN"
      export ANTHROPIC_MODEL="$model"
      export ANTHROPIC_SMALL_FAST_MODEL="$model"

      run_with_watchdog "$output_file" \
        bash -lc 'time claude --dangerously-skip-permissions -p "$(cat "$1")"' _ "$prompt_file"

    else
      echo "ERROR: unknown runner: ${runner}"
      return 2
    fi

    status=$?
    set -e

    echo
    echo "FINISHED_AT=$(now_iso)"
    echo "EXIT_STATUS=${status}"

    if [[ "$status" -eq 124 ]]; then
      echo "RESULT=CLIENT_TIMEOUT"
    elif [[ "$status" -eq 0 ]]; then
      echo "RESULT=OK"
    else
      echo "RESULT=CLIENT_FAILED"
    fi

    return "$status"
  } 2>&1 | tee "$output_file"
}

shopt -s nullglob
PROMPT_FILES=("$PROMPT_DIR"/*.txt)

if [[ ${#PROMPT_FILES[@]} -eq 0 ]]; then
  echo "ERROR: no prompt files found in ${PROMPT_DIR}"
  echo "Create prompt files like: ${PROMPT_DIR}/yahoo_transit.txt"
  exit 1
fi

total_models=${#MODELS[@]}
total_prompts=${#PROMPT_FILES[@]}
model_index=0

for repo in "${MODELS[@]}"; do
  model_index=$((model_index + 1))

  model="${repo#mlx-community/}"
  safe_model="${model//[^A-Za-z0-9_.-]/_}"

  server_log="${SERVER_LOG_DIR}/server_${safe_model}.log"

  echo
  echo "============================================================"
  echo "[${model_index}/${total_models}] START ${model}"
  echo "============================================================"

  : > "$server_log"

  echo "[${model_index}/${total_models}] Launching server..."
  server_pid=$(start_server "$repo" "$model" "$server_log")

  echo "[${model_index}/${total_models}] Waiting for server ready..."

  if ! wait_ready "$server_log" "$server_pid"; then
    echo "[${model_index}/${total_models}] SERVER_FAILED_OR_TIMEOUT: skip this model"
    cleanup_server "$server_pid"
    continue
  fi

  echo "[${model_index}/${total_models}] Server ready"

  prompt_index=0

  for prompt_file in "${PROMPT_FILES[@]}"; do
    prompt_index=$((prompt_index + 1))

    prompt_base="$(basename "$prompt_file")"
    prompt_name="${prompt_base%.*}"
    safe_prompt="${prompt_name//[^A-Za-z0-9_.-]/_}"

    for runner in copilot claude; do
      output_file="${OUTPUT_DIR}/output_${runner}__${safe_model}__${safe_prompt}.txt"

      echo
      echo "[${model_index}/${total_models}] [${prompt_index}/${total_prompts}] Running ${runner}: ${prompt_base}"
      echo "[${model_index}/${total_models}] [${prompt_index}/${total_prompts}] Output: ${output_file}"

      set +e
      run_client "$runner" "$model" "$prompt_file" "$output_file"
      client_status=$?
      set -e

      if [[ "$client_status" -eq 124 ]]; then
        echo "[${model_index}/${total_models}] [${prompt_index}/${total_prompts}] ${runner}: TIMEOUT"
      elif [[ "$client_status" -eq 0 ]]; then
        echo "[${model_index}/${total_models}] [${prompt_index}/${total_prompts}] ${runner}: OK"
      else
        echo "[${model_index}/${total_models}] [${prompt_index}/${total_prompts}] ${runner}: FAILED status=${client_status}"
      fi
    done
  done

  echo
  echo "[${model_index}/${total_models}] Cleaning up server..."
  cleanup_server "$server_pid"

  echo "[${model_index}/${total_models}] DONE ${model}"
done