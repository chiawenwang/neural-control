#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python_bin=${PYTHON:-python}
workers=${EXP1_WORKERS:-7}
prepared=${EXP1_PREPARED:-runs/exp1_S/prepared}
rollout_budget=250
check_rollout_budget() {
    "$python_bin" - "$prepared" "$rollout_budget" <<'PYTHON'
import sys
from pathlib import Path

import yaml

base, budget = Path(sys.argv[1]), int(sys.argv[2])
for task in ("pegs", "weave"):
    path = base / "config" / f"task_shape_{task}_3d.yaml"
    actual = yaml.safe_load(path.read_text())["train"]["max_rollouts"]
    if actual != budget:
        raise SystemExit(f"{path}: max_rollouts is {actual}; expected {budget}")
print(f"Rollout budget: {budget} per run")
PYTHON
}
scenes=()
if [[ ${1:-} == --scenes ]]; then
    if [[ ${2:-} != S1 && ${2:-} != S2 ]]; then
        printf 'Expected S1 or S2 after --scenes.\n' >&2
        exit 2
    fi
    scenes=(--scenes "$2")
    shift 2
fi
if [[ ${1:-} == --plan ]]; then
    if [[ $# -eq 1 && -z ${EXP1_PREPARED:-} ]]; then
        check_rollout_budget
    fi
    exec "$python_bin" scripts/exp1_S/exp1_batch.py plan --workers "$workers" --directory "${2:-$prepared}" "${scenes[@]}"
fi
if [[ $# -eq 0 ]]; then
    batch="runs/exp1_S/v1_$(date +%Y%m%d-%H%M)"
elif [[ $# -eq 2 && $1 == --resume && -d $2/logs ]]; then
    batch=$2
else
    printf 'Usage: bash scripts/exp1_S/run_exp1.sh [--scenes S1|S2] [--plan [directory] | --resume directory]\n' >&2
    exit 2
fi
dirty=$(git status --porcelain)
if [[ -n $dirty ]]; then
    printf 'The worktree has uncommitted changes. Consider committing locally first.\n%s\n' "$dirty"
    printf 'Continue with this worktree? [y/N] '
    read -r reply
    [[ $reply == y ]] || exit 1
fi
root=$PWD
if ! command -v tmux >/dev/null 2>&1; then
    printf 'tmux is required to start exp1.\n' >&2
    exit 1
fi
if tmux has-session -t '=exp1' 2>/dev/null; then
    printf 'tmux session exp1 already exists.\n' >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then
    if [[ -z ${EXP1_PREPARED:-} ]]; then
        check_rollout_budget
    fi
    "$python_bin" scripts/exp1_S/exp1_batch.py prepare --source "$prepared" --directory "$batch" "${scenes[@]}"
fi
printf -v command '%q ' "$python_bin" "$root/scripts/exp1_S/exp1_batch.py" run --workers "$workers" --directory "$batch" "${scenes[@]}"
tmux new-session -d -s exp1 -c "$root" "$command"
printf 'Experiment: %s\n' "$batch"
printf 'Progress: watch -n 10 bash scripts/exp1_S/exp1_status.sh %q\n' "$batch"
printf 'Attach: tmux attach -t exp1\n'
printf 'Stop: tmux send-keys -t exp1 C-c\n'
printf 'Resume: bash scripts/exp1_S/run_exp1.sh --resume %q\n' "$batch"
