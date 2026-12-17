#!/usr/bin/env bash
# Experiment 1 (task S: S1, S2), paper v3: the 30 cm scenes (configs/task_shape_S{1,2}_30cm.yaml, the
# rod and pegs of the planar30 P scenes), prepared by scripts/exp1_S/design_s30.py freeze in
# runs/exp1_S/prepared_s30. The batch of v2 (exp1_batch.py: 9 methods x 5 seeds, H1, greedy; 250
# rollouts, 20 failures, Adam lr 3e-5; the gripper keepout as a boundary loss) with the processing
# of the planar30 P v3 configs. Batch runs/exp1_S/v3_<YYYYMMDD-HHMM>, tmux session exp1_v3.
#
#   bash scripts/exp1_S/run_exp1_s30.sh [--scenes S1|S2]               start a new batch
#   bash scripts/exp1_S/run_exp1_s30.sh [--scenes S1|S2] --plan [dir]  list the jobs (default: a dry-run batch
#                                                               prepared in a temporary directory, removed after)
#   bash scripts/exp1_S/run_exp1_s30.sh --resume runs/exp1_S/v3_...    continue a stopped batch
#
# Workers: $EXP1_WORKERS (default 7, at most 7). Python: $PYTHON (default python).
set -euo pipefail
cd "$(dirname "$0")/../.."
python_bin=${PYTHON:-python}
workers=${EXP1_WORKERS:-7}
prepared=${EXP1_PREPARED:-runs/exp1_S/prepared_s30}
rollout_budget=250
session=exp1_v3
keepout=(--keepout penalty)
check_rollout_budget() {
    "$python_bin" - "$prepared" "$rollout_budget" <<'PYTHON'
import sys
from pathlib import Path

import yaml

sys.path.insert(0, "scripts/exp1_S")
from exp1_batch import scene_config

base, budget = Path(sys.argv[1]), int(sys.argv[2])
for scene in ("S1", "S2"):
    path = scene_config(base, scene)
    actual = yaml.safe_load(path.read_text())["train"]["max_rollouts"]
    if actual != budget:
        raise SystemExit(f"{path}: max_rollouts is {actual}; expected {budget}")
print(f"Rollout budget: {budget} per run")
PYTHON
}
show_keepout() {
    "$python_bin" - "$1" <<'PYTHON'
import sys
from pathlib import Path

import yaml

for path in sorted(Path(sys.argv[1], "config").glob("task_shape_*_30cm.yaml")):
    train = yaml.safe_load(path.read_text())["train"]
    print(f"{path.name}: train.keepout = {train.get('keepout', 'reject')}, "
          f"train.keepout_penalty = {train.get('keepout_penalty')}")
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
    if [[ $# -eq 2 ]]; then
        exec "$python_bin" scripts/exp1_S/exp1_batch.py plan --workers "$workers" --directory "$2" "${scenes[@]}" "${keepout[@]}"
    fi
    if [[ -z ${EXP1_PREPARED:-} ]]; then
        check_rollout_budget
    fi
    dry=$(mktemp -d "${TMPDIR:-/tmp}/exp1_v3_plan.XXXXXX")
    trap 'rm -rf "$dry"' EXIT
    "$python_bin" scripts/exp1_S/exp1_batch.py prepare --source "$prepared" --directory "$dry/batch" "${scenes[@]}" "${keepout[@]}"
    "$python_bin" scripts/exp1_S/exp1_batch.py plan --workers "$workers" --directory "$dry/batch" "${scenes[@]}" "${keepout[@]}"
    show_keepout "$dry/batch"
    printf '(dry run: prepared in %s, removed now; a new batch goes to runs/exp1_S/v3_<YYYYMMDD-HHMM>)\n' "$dry/batch"
    exit 0
fi
if [[ $# -eq 0 ]]; then
    batch="runs/exp1_S/v3_$(date +%Y%m%d-%H%M)"
elif [[ $# -eq 2 && $1 == --resume && -d $2/logs ]]; then
    batch=$2
else
    printf 'Usage: bash scripts/exp1_S/run_exp1_s30.sh [--scenes S1|S2] [--plan [directory] | --resume directory]\n' >&2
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
    printf 'tmux is required to start exp1 v3.\n' >&2
    exit 1
fi
if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'tmux session %s already exists.\n' "$session" >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then
    if [[ -z ${EXP1_PREPARED:-} ]]; then
        check_rollout_budget
    fi
    "$python_bin" scripts/exp1_S/exp1_batch.py prepare --source "$prepared" --directory "$batch" "${scenes[@]}" "${keepout[@]}"
    show_keepout "$batch"
fi
printf -v command '%q ' "$python_bin" "$root/scripts/exp1_S/exp1_batch.py" run --workers "$workers" --directory "$batch" \
    "${scenes[@]}" "${keepout[@]}"
tmux new-session -d -s "$session" -c "$root" "$command"
printf 'Experiment: %s\n' "$batch"
printf 'Progress: watch -n 10 bash scripts/exp1_S/exp1_status.sh %q\n' "$batch"
printf 'Attach: tmux attach -t %s\n' "$session"
printf 'Stop: tmux send-keys -t %s C-c\n' "$session"
printf 'Resume: bash scripts/exp1_S/run_exp1_s30.sh --resume %q\n' "$batch"
printf 'Summary: %q/summary.md (written when the batch finishes)\n' "$batch"
