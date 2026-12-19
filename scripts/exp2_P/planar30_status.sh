#!/usr/bin/env bash
# Progress of a planar30 batch:  watch -n 10 bash scripts/exp2_P/planar30_status.sh runs/exp2_P/planar30_YYYYMMDD-HHMM
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# -ne 1 ]]; then
    printf 'Usage: watch -n 10 bash scripts/exp2_P/planar30_status.sh runs/exp2_P/planar30_YYYYMMDD-HHMM\n' >&2
    exit 2
fi
python_bin=${PYTHON:-$HOME/miniconda3/envs/neural-control/bin/python}
[[ -x $python_bin ]] || python_bin=python
exec "$python_bin" scripts/exp2_P/planar30_batch.py status --directory "$1"
