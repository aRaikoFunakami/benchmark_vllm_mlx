#!/usr/bin/env bash
# Run only BFCL models that have not been attempted yet, fastest first.
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CATEGORIES="${BFCL_TEST_CATEGORIES:-${BFCL_TEST_CATEGORY:-single_turn}}"
RUNNER="${BFCL_RUNNER:-${SCRIPT_DIR}/run_bfcl_categories.sh}"
export CATEGORIES

# The slow full single_turn runs can exceed the runner default (10h).
export BFCL_TIMEOUT_GENERATE="${BFCL_TIMEOUT_GENERATE:-86400}"
export BFCL_CONTINUE_ON_ERROR="${BFCL_CONTINUE_ON_ERROR:-1}"

models_csv="$(
  python3 - <<'PY'
import csv
import json
import os
import sys
from pathlib import Path

root = Path.cwd()
categories = [
    c.strip()
    for c in os.environ.get("CATEGORIES", "").replace(",", " ").split()
    if c.strip()
]
if not categories:
    categories = ["single_turn"]

# Speeds are from docs/benchmarks/mac-studio-results.md. Descending tok/s means
# shortest expected runtime first for the same BFCL category set.
models_by_speed = [
    ("mlx-community/Qwen3.6-35B-A3B-nvfp4", 103.47),
    ("mlx-community/Qwen3.6-35B-A3B-8bit", 87.73),
    ("mlx-community/Qwen3.6-35B-A3B-bf16", 73.85),
    ("mlx-community/Qwen3.5-9B-MLX-4bit", 114.77),
    ("mlx-community/Qwen3.5-9B-bf16", 42.56),
    ("mlx-community/Qwen3.6-27B-mxfp4", 41.79),
    ("mlx-community/Qwen3.6-27B-OptiQ-4bit", 37.08),
    ("mlx-community/Qwen3.6-27B-8bit", 23.67),
    ("mlx-community/Qwen3.6-27B-bf16", 13.58),
]
models_by_speed.sort(key=lambda item: item[1], reverse=True)

attempted: set[tuple[str, str]] = set()
for events_path in sorted((root / "bfcl_runs").glob("*/events.jsonl")):
    try:
        lines = events_path.read_text().splitlines()
    except FileNotFoundError:
        continue
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        category = event.get("category")
        model = event.get("model")
        phase = event.get("phase")
        status = event.get("status")
        if category in categories and model and phase == "generate" and status == "started":
            attempted.add((category, model))

selected: list[str] = []
for repo, _speed in models_by_speed:
    model = repo.rsplit("/", 1)[-1]
    if any((category, model) not in attempted for category in categories):
        selected.append(repo)

writer = csv.writer(sys.stdout, lineterminator="")
writer.writerow(selected)
PY
)"

if [[ -z "$models_csv" ]]; then
  echo "No unattempted BFCL models for categories: ${CATEGORIES}" >&2
  exit 0
fi

echo "Categories: ${CATEGORIES}"
echo "Models fastest-first:"
printf '%s\n' "$models_csv" | tr ',' '\n' | sed 's/^/  /'
echo

exec "$RUNNER" \
  --categories "$CATEGORIES" \
  --models "$models_csv" \
  --continue-on-error \
  "$@"
