#!/usr/bin/env bash
# Experiment 3 (TRO): homotopy step count M on S1 and P1 -- C refinement, D peak memory, E timing
# (scripts/exp3_refinement.py). Batch runs/exp3_M_<YYYYMMDD-HHMM>_v1. Each part runs in its own tmux
# session (exp3_C, exp3_D, exp3_E). C may run in parallel (EXP3_WORKERS, default 7); D runs one job
# at a time; E is a single process and NOTHING ELSE MAY RUN ON THE MACHINE while it runs.
# Order: C, then D, then E.
#
#   bash scripts/run_exp3_v1.sh C               new batch, part C
#   bash scripts/run_exp3_v1.sh C DIR           resume part C in DIR (finished jobs are kept)
#   bash scripts/run_exp3_v1.sh D DIR           part D (resumable)
#   bash scripts/run_exp3_v1.sh E DIR           part E (checks that no other experiment session runs)
#   bash scripts/run_exp3_v1.sh report DIR      CSVs and summary.md from DIR/raw (no rerun)
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${PYTHON:-python}
workers=${EXP3_WORKERS:-7}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
usage() {
    printf 'Usage: bash scripts/run_exp3_v1.sh C [DIR] | D DIR | E DIR | report DIR\n' >&2
    exit 2
}
part=${1:-}
case $part in
    C) [[ $# -le 2 ]] || usage; batch=${2:-runs/exp3_M_$(date +%Y%m%d-%H%M)_v1} ;;
    D|E|report) [[ $# -eq 2 && -d $2/config ]] || usage; batch=$2 ;;
    *) usage ;;
esac
if [[ $part == report ]]; then
    exec "$python_bin" scripts/exp3_refinement.py report --dir "$batch"
fi
dirty=$(git status --porcelain -- src scripts configs)
if [[ -n $dirty && -z ${EXP3_ALLOW_DIRTY:-} ]]; then
    printf 'src/, scripts/ or configs/ have uncommitted changes (recorded in config/git.diff).\n%s\n' "$dirty"
    printf 'Continue with this worktree? [y/N] '
    read -r reply
    [[ $reply == y ]] || exit 1
fi
command -v tmux >/dev/null 2>&1 || { printf 'tmux is required.\n' >&2; exit 1; }
session=exp3_$part
if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'tmux session %s already exists (attach: tmux attach -t %s).\n' "$session" "$session" >&2
    exit 1
fi
if [[ $part == E ]]; then
    others=$(tmux ls -F '#S' 2>/dev/null | grep -E '^exp' || true)
    if [[ -n $others ]]; then
        printf 'E must run alone on the machine; these sessions are still open:\n%s\n' "$others" >&2
        exit 1
    fi
    printf 'E measures wall time: nothing else may run on this machine until it ends. Load average: %s\n' \
        "$(cut -d' ' -f1-3 /proc/loadavg)"
    printf 'Start E now? [y/N] '
    read -r reply
    [[ $reply == y ]] || exit 1
fi
mkdir -p "$batch/logs"
root=$PWD
case $part in
    C) args=(C --dir "$batch" --workers "$workers") ;;
    D) args=(D --dir "$batch" --workers 1) ;;
    E) args=(E --dir "$batch") ;;
esac
printf -v command '%q ' "$python_bin" "$root/scripts/exp3_refinement.py" "${args[@]}"
tmux new-session -d -s "$session" -c "$root" "$command 2>&1 | tee -a $(printf '%q' "$batch/logs/$part.log")"
printf 'Experiment: %s (part %s)\n' "$batch" "$part"
printf 'Attach:  tmux attach -t %s   (detach: Ctrl-b d)\n' "$session"
printf 'Log:     %s/logs/%s.log\n' "$batch" "$part"
printf 'Resume:  bash scripts/run_exp3_v1.sh %s %q\n' "$part" "$batch"
printf 'Summary: %s/summary.md (rewritten when a part ends; bash scripts/run_exp3_v1.sh report %q)\n' "$batch" "$batch"
