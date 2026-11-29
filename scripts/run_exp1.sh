#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${PYTHON:-python}
workers=${EXP1_WORKERS:-7}
prepared=${EXP1_PREPARED:-runs/exp1_S_prepared}
if [[ ${1:-} == --plan ]]; then
    exec "$python_bin" scripts/exp1_batch.py plan --workers "$workers" --directory "${2:-$prepared}"
fi
if [[ $# -eq 0 ]]; then
    batch="runs/exp1_S_$(date +%Y%m%d-%H%M)"
elif [[ $# -eq 2 && $1 == --resume && -d $2/logs ]]; then
    batch=$2
else
    printf 'Usage: bash scripts/run_exp1.sh [--plan [directory] | --resume directory]\n' >&2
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
if [[ $# -eq 0 ]]; then
    "$python_bin" scripts/exp1_batch.py prepare --source "$prepared" --directory "$batch"
fi
control="$batch/logs"
if command -v tmux >/dev/null 2>&1; then
    if tmux has-session -t '=exp1' 2>/dev/null; then
        printf 'tmux session exp1 already exists.\n' >&2
        exit 1
    fi
    printf -v command '%q ' "$python_bin" "$root/scripts/exp1_batch.py" run --workers "$workers" --directory "$batch"
    tmux new-session -d -s exp1 -c "$root" "$command"
    printf 'Progress: tmux attach -t exp1   Stop: tmux send-keys -t exp1 C-c\n'
else
    nohup setsid "$python_bin" "$root/scripts/exp1_batch.py" run --workers "$workers" --directory "$batch" \
        >> "$control/console.log" 2>&1 </dev/null &
    printf 'Progress: tail -f %s/master.log\n' "$control"
    printf 'Stop: send SIGINT to the PID in %s/supervisor.json\n' "$control"
fi
printf 'Status: bash scripts/exp1_status.sh %q\n' "$batch"
