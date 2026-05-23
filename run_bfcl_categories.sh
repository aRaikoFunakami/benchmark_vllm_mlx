#!/usr/bin/env bash
# Thin wrapper — all logic lives in scripts/run_bfcl.py
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec uv run python "${SCRIPT_DIR}/scripts/run_bfcl.py" "$@"

