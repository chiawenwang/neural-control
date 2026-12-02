#!/usr/bin/env bash
# Experiment 2 (task P): prepare runs/exp2_P/v1_<YYYYMMDD-HHMM>/ from runs/exp2_P/prepared/
# and run it in the background in the tmux session "exp2" (7 jobs in parallel).
#
#   bash scripts/exp2_P/run_exp2.sh [--scenes P1|P2]               start a new batch
#   bash scripts/exp2_P/run_exp2.sh [--scenes P1|P2] --plan [dir]  list the jobs (default: a new batch)
#   bash scripts/exp2_P/run_exp2.sh --resume runs/exp2_P/v1_...     continue a stopped batch
#   bash scripts/exp2_P/run_exp2.sh --trial dir                    one short job (P1 state L-BFGS s0, 3 rollouts) in dir
set -euo pipefail
cd "$(dirname "$0")/../.."
python_bin=${PYTHON:-python}
workers=${EXP2_WORKERS:-7}
prepared=${EXP2_PREPARED:-runs/exp2_P/prepared}
usage() {
    printf 'Usage: bash scripts/exp2_P/run_exp2.sh [--scenes P1|P2] [--plan [directory] | --resume directory | --trial directory]\n' >&2
    exit 2
}
scenes=()
if [[ ${1:-} == --scenes ]]; then
    [[ ${2:-} == P1 || ${2:-} == P2 ]] || usage
    scenes=(--scenes "$2")
    shift 2
fi
if [[ ${1:-} == --plan ]]; then
    exec "$python_bin" scripts/exp2_P/exp2_batch.py plan --workers "$workers" --directory "${2:-runs/exp2_P/new}" "${scenes[@]}"
fi
trial=()
if [[ $# -eq 0 ]]; then
    batch="runs/exp2_P/v1_$(date +%Y%m%d-%H%M)"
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
    printf 'tmux is required to start exp2.\n' >&2
    exit 1
fi
if tmux has-session -t '=exp2' 2>/dev/null; then
    printf 'tmux session exp2 already exists (attach: tmux attach -t exp2); not starting another batch.\n' >&2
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
    "$python_bin" scripts/exp2_P/exp2_batch.py prepare --source "$prepared" --directory "$batch" "${scenes[@]}" "${trial[@]}"
fi
printf -v command '%q ' "$python_bin" "$root/scripts/exp2_P/exp2_batch.py" run --workers "$workers" --directory "$batch" "${scenes[@]}"
tmux new-session -d -s exp2 -c "$root" "$command"
printf 'Experiment: %s\n' "$batch"
printf 'Progress: watch -n 10 bash scripts/exp2_P/exp2_status.sh %q\n' "$batch"
printf 'Attach:   tmux attach -t exp2   (detach: Ctrl-b d)\n'
printf 'Stop:     tmux send-keys -t exp2 C-c   (running jobs end within 30 s; completed ones are kept)\n'
printf 'Resume:   bash scripts/exp2_P/run_exp2.sh --resume %q\n' "$batch"
printf 'Summary:  python scripts/exp2_P/exp2_batch.py summary --directory %q\n' "$batch"
