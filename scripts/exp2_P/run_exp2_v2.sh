#!/usr/bin/env bash
# Experiment 2 (task P: P1, P2), paper v2: as scripts/exp2_P/run_exp2.sh, with the gripper keepout as a
# boundary loss (exp2_batch.py --keepout penalty). Batch runs/exp2_P/v2_<YYYYMMDD-HHMM> from
# runs/exp2_P/prepared, tmux session exp2_v2 (runs alongside exp1_v2 and the v1 sessions).
#
#   bash scripts/exp2_P/run_exp2_v2.sh [--scenes P1|P2]               start a new batch
#   bash scripts/exp2_P/run_exp2_v2.sh [--scenes P1|P2] --plan [dir]  list the jobs (default: a dry-run batch
#                                                              prepared in a temporary directory, removed after)
#   bash scripts/exp2_P/run_exp2_v2.sh --resume runs/exp2_P/v2_...      continue a stopped batch
#   bash scripts/exp2_P/run_exp2_v2.sh --trial dir                    one short job (P1 state L-BFGS s0, 3 rollouts) in dir
# The rollout budget (250) is checked when a batch is prepared (exp2_batch.py PROTOCOL).
set -euo pipefail
cd "$(dirname "$0")/../.."
python_bin=${PYTHON:-python}
workers=${EXP2_WORKERS:-7}
prepared=${EXP2_PREPARED:-runs/exp2_P/prepared}
session=exp2_v2
keepout=(--keepout penalty)
usage() {
    printf 'Usage: bash scripts/exp2_P/run_exp2_v2.sh [--scenes P1|P2] [--plan [directory] | --resume directory | --trial directory]\n' >&2
    exit 2
}
show_keepout() {
    "$python_bin" - "$1" <<'PYTHON'
import sys
from pathlib import Path

import yaml

for path in sorted(Path(sys.argv[1], "config").glob("task_path_*_3d.yaml")):
    train = yaml.safe_load(path.read_text())["train"]
    print(f"{path.name}: max_rollouts = {train.get('max_rollouts')}, train.keepout = {train.get('keepout', 'reject')}, "
          f"train.keepout_penalty = {train.get('keepout_penalty')}")
PYTHON
}
scenes=()
if [[ ${1:-} == --scenes ]]; then
    [[ ${2:-} == P1 || ${2:-} == P2 ]] || usage
    scenes=(--scenes "$2")
    shift 2
fi
if [[ ${1:-} == --plan ]]; then
    if [[ $# -eq 2 ]]; then
        exec "$python_bin" scripts/exp2_P/exp2_batch.py plan --workers "$workers" --directory "$2" "${scenes[@]}" "${keepout[@]}"
    fi
    dry=$(mktemp -d "${TMPDIR:-/tmp}/exp2_v2_plan.XXXXXX")
    trap 'rm -rf "$dry"' EXIT
    "$python_bin" scripts/exp2_P/exp2_batch.py prepare --source "$prepared" --directory "$dry/batch" "${scenes[@]}" "${keepout[@]}"
    "$python_bin" scripts/exp2_P/exp2_batch.py plan --workers "$workers" --directory "$dry/batch" "${scenes[@]}" "${keepout[@]}"
    show_keepout "$dry/batch"
    printf '(dry run: prepared in %s, removed now; a new batch goes to runs/exp2_P/v2_<YYYYMMDD-HHMM>)\n' "$dry/batch"
    exit 0
fi
trial=()
if [[ $# -eq 0 ]]; then
    batch="runs/exp2_P/v2_$(date +%Y%m%d-%H%M)"
    new=1
elif [[ $# -eq 2 && $1 == --resume && -d $2/logs ]]; then
    batch=$2
    new=0
elif [[ $# -eq 2 && $1 == --trial ]]; then
    batch=$2
    new=1
    trial=(--trial)
else
    usage
fi
if ! command -v tmux >/dev/null 2>&1; then
    printf 'tmux is required to start exp2 v2.\n' >&2
    exit 1
fi
if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'tmux session %s already exists (attach: tmux attach -t %s); not starting another batch.\n' "$session" "$session" >&2
    exit 1
fi
dirty=$(git status --porcelain -- src scripts configs)
if [[ -n $dirty && ${#trial[@]} -eq 0 && ! -f $batch/smoke.json && -z ${EXP2_ALLOW_DIRTY:-} ]]; then
    printf 'src/, scripts/ or configs/ have uncommitted changes (each run saves its diff).\n%s\n' "$dirty"
    printf 'Continue with this worktree? [y/N] '
    read -r reply
    [[ $reply == y ]] || exit 1
fi
root=$PWD
if [[ $new -eq 1 ]]; then
    "$python_bin" scripts/exp2_P/exp2_batch.py prepare --source "$prepared" --directory "$batch" "${scenes[@]}" "${trial[@]}" "${keepout[@]}"
    show_keepout "$batch"
fi
printf -v command '%q ' "$python_bin" "$root/scripts/exp2_P/exp2_batch.py" run --workers "$workers" --directory "$batch" \
    "${scenes[@]}" "${keepout[@]}"
tmux new-session -d -s "$session" -c "$root" "$command"
printf 'Experiment: %s\n' "$batch"
printf 'Progress: watch -n 10 bash scripts/exp2_P/exp2_status.sh %q\n' "$batch"
printf 'Attach:   tmux attach -t %s   (detach: Ctrl-b d)\n' "$session"
printf 'Stop:     tmux send-keys -t %s C-c   (running jobs end within 30 s; completed ones are kept)\n' "$session"
printf 'Resume:   bash scripts/exp2_P/run_exp2_v2.sh --resume %q\n' "$batch"
printf 'Summary:  python scripts/exp2_P/exp2_batch.py summary --directory %q\n' "$batch"
