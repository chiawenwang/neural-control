#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 1 ]]; then
    printf 'Usage: bash scripts/exp1_status.sh runs/exp1_S_YYYYMMDD-HHMM\n' >&2
    exit 2
fi
exec "${PYTHON:-python}" scripts/exp1_batch.py status --directory "$1"
