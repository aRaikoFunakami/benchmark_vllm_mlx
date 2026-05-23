#!/usr/bin/env bash
#
# Usage:
#   ./run_eval.sh <model>
#
# Example:
#   ./run_eval.sh Qwen3.6-27B-bf16
#
# The server must already be running before executing this script.
#
# Outputs:
#   outputs/output_copilot__<model>__<prompt_name>.txt
#   outputs/output_claude__<model>__<prompt_name>.txt
#
# Configuration:
#   PUBLIC_HOST  - hostname of the running server (default: localhost)
#   PORT         - port of the running server (default: 8000)

set -Eeuo pipefail

MODEL="${1:-}"
if [[ -z "$MODEL" ]]; then
  echo "Usage: $0 <model>"
  echo "Example: $0 Qwen3.6-27B-bf16"
  exit 1
fi

PORT="${PORT:-8000}"
PUBLIC_HOST="${PUBLIC_HOST:-localhost}"

COPILOT_BASE_URL="http://${PUBLIC_HOST}:${PORT}/v1"
CLAUDE_BASE_URL="http://${PUBLIC_HOST}:${PORT}"
CLAUDE_AUTH_TOKEN="dummy"

PROMPT_DIR="./prompts"
OUTPUT_DIR="./outputs"

mkdir -p "$OUTPUT_DIR"

shopt -s nullglob
PROMPT_FILES=("$PROMPT_DIR"/*.txt)

if [[ ${#PROMPT_FILES[@]} -eq 0 ]]; then
  echo "ERROR: no prompt files found in ${PROMPT_DIR}"
  exit 1
fi

safe_model="${MODEL//[^A-Za-z0-9_.-]/_}"

now_iso() {
  date "+%Y-%m-%dT%H:%M:%S%z"
}

total_prompts=${#PROMPT_FILES[@]}
prompt_index=0

for prompt_file in "${PROMPT_FILES[@]}"; do
  prompt_index=$((prompt_index + 1))
  prompt_base="$(basename "$prompt_file")"
  prompt_name="${prompt_base%.*}"
  safe_prompt="${prompt_name//[^A-Za-z0-9_.-]/_}"

  for runner in copilot claude; do
    output_file="${OUTPUT_DIR}/output_${runner}__${safe_model}__${safe_prompt}.txt"

    echo "[${prompt_index}/${total_prompts}] ${runner} | model=${MODEL} | prompt=${prompt_base}"
    echo "  -> ${output_file}"

    {
      echo "RUNNER=${runner}"
      echo "MODEL=${MODEL}"
      echo "PROMPT_FILE=${prompt_file}"
      echo "STARTED_AT=$(now_iso)"
      echo "---"

      if [[ "$runner" == "copilot" ]]; then
        COPILOT_PROVIDER_BASE_URL="$COPILOT_BASE_URL" \
        COPILOT_PROVIDER_TYPE="openai" \
        COPILOT_MODEL="$MODEL" \
          copilot --allow-all -p "$(cat "$prompt_file")"

      elif [[ "$runner" == "claude" ]]; then
        ANTHROPIC_BASE_URL="$CLAUDE_BASE_URL" \
        ANTHROPIC_API_KEY="$CLAUDE_AUTH_TOKEN" \
        ANTHROPIC_AUTH_TOKEN="$CLAUDE_AUTH_TOKEN" \
        ANTHROPIC_MODEL="$MODEL" \
        ANTHROPIC_SMALL_FAST_MODEL="$MODEL" \
          claude --dangerously-skip-permissions -p "$(cat "$prompt_file")"
      fi

      echo "---"
      echo "FINISHED_AT=$(now_iso)"
    } > "$output_file" 2>&1

    echo "  done"
  done
done

echo
echo "All done. Outputs in: ${OUTPUT_DIR}"
