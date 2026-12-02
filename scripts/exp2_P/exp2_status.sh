#!/usr/bin/env bash
# Progress of an experiment-2 batch:  watch -n 10 bash scripts/exp2_P/exp2_status.sh runs/exp2_P/<version>_YYYYMMDD-HHMM
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# -ne 1 ]]; then
    printf 'Usage: watch -n 10 bash scripts/exp2_P/exp2_status.sh runs/exp2_P/<version>_YYYYMMDD-HHMM\n' >&2
    exit 2
fi
exec "${PYTHON:-python}" scripts/exp2_P/exp2_batch.py status --directory "$1"
