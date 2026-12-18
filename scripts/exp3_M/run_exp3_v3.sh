#!/usr/bin/env bash
# Experiment 3 (TRO), v3: performance of the state-based gradient on S1, S2, P1, P2 of the v3 batches
# (scripts/exp3_M/exp3_v3.py; docs/prompt_exp3_training_efficiency.md). Batch runs/exp3_M/v3_<YYYYMMDD-HHMM>.
# Each scene runs in its batch's interpreter (S: miniconda base, P: the conda env neural-control;
# EXP3_PY_S / EXP3_PY_P override). Parallel parts use EXP3_WORKERS (default 10).
#
#   bash scripts/exp3_M/run_exp3_v3.sh train          new batch: A.1, rerun ours with the iterates stored (tmux exp3v3_train)
#   bash scripts/exp3_M/run_exp3_v3.sh train DIR      resume it (finished runs are kept)
#   bash scripts/exp3_M/run_exp3_v3.sh AB DIR         parts A and B (tmux exp3v3_AB); refuses when the rerun differs
#   bash scripts/exp3_M/run_exp3_v3.sh C DIR          part C, one job at a time (tmux exp3v3_C)
#   bash scripts/exp3_M/run_exp3_v3.sh D DIR          part D: accuracy (parallel), item 6, memory (one at a time) (tmux exp3v3_D)
#   bash scripts/exp3_M/run_exp3_v3.sh Dtime DIR      part D timing: NOTHING ELSE MAY RUN (tmux exp3v3_Dtime)
#   bash scripts/exp3_M/run_exp3_v3.sh report DIR     CSVs and summary.md from DIR/raw (no rerun)
set -euo pipefail
cd "$(dirname "$0")/../.."
workers=${EXP3_WORKERS:-10}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python_bin=${EXP3_PY_S:-$HOME/miniconda3/bin/python}
usage() {
    printf 'Usage: bash scripts/exp3_M/run_exp3_v3.sh train [DIR] | AB|C|D|Dtime|report DIR\n' >&2
    exit 2
}
part=${1:-}
case $part in
    train) [[ $# -le 2 ]] || usage; batch=${2:-runs/exp3_M/v3_$(date +%Y%m%d-%H%M)} ;;
    AB|C|D|Dtime|report) [[ $# -eq 2 && -d $2/config ]] || usage; batch=$2 ;;
    *) usage ;;
esac
script=scripts/exp3_M/exp3_v3.py
if [[ $part == report ]]; then
    exec "$python_bin" "$script" report --dir "$batch"
fi
dirty=$(git status --porcelain -- src scripts configs)
[[ -z $dirty ]] || printf 'Note: src/, scripts/ or configs/ have uncommitted changes (recorded in config/git.diff).\n%s\n' "$dirty"
session=exp3v3_$part
if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'tmux session %s already exists (attach: tmux attach -t %s).\n' "$session" "$session" >&2
    exit 1
fi
mkdir -p "$batch/logs"
root=$PWD
case $part in
    train) printf -v command '%q ' "$python_bin" "$root/$script" train --dir "$batch" --workers "$workers" ;;
    AB) printf -v a '%q ' "$python_bin" "$root/$script" A --dir "$batch" --workers "$workers"
        printf -v b '%q ' "$python_bin" "$root/$script" B --dir "$batch" --workers "$workers"
        command="$a && $b" ;;
    C) printf -v command '%q ' "$python_bin" "$root/$script" C --dir "$batch" ;;
    D) printf -v command '%q ' "$python_bin" "$root/$script" D --dir "$batch" --workers "$workers" ;;
    Dtime) others=$(tmux ls -F '#S' 2>/dev/null | grep -vx "$session" || true)
        [[ -z $others ]] || { printf 'Dtime must run alone; other tmux sessions: %s\n' "$others" >&2; exit 1; }
        printf 'Dtime measures wall time: nothing else may run until it ends. Load average: %s\n' "$(cut -d' ' -f1-3 /proc/loadavg)"
        printf -v command '%q ' "$python_bin" "$root/$script" D --dir "$batch" --time ;;
esac
tmux new-session -d -s "$session" -c "$root" "($command) 2>&1 | tee -a $(printf '%q' "$batch/logs/$part.log")"
printf 'Experiment: %s (part %s)\n' "$batch" "$part"
printf 'Attach:  tmux attach -t %s   (detach: Ctrl-b d)\n' "$session"
printf 'Log:     %s/logs/%s.log\n' "$batch" "$part"
printf 'Summary: %s/summary.md\n' "$batch"
