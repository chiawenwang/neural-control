#!/usr/bin/env bash
# Experiment 3 (TRO), v2: homotopy step count M on S1 and P1 of the v3 batches (30 cm planar30 cord and pegs:
# runs/exp1_S/v3_20261217-1217, runs/exp2_P/v3_20261217-0214) -- C refinement, D peak memory, E timing
# (scripts/exp3_M/exp3_refinement.py). Batch runs/exp3_M/v2_<YYYYMMDD-HHMM>. C may run in parallel
# (EXP3_WORKERS, default 7); D runs one job at a time; E is a single process and NOTHING ELSE MAY RUN
# ON THE MACHINE while it runs. Order: C, then D, then E.
#
#   bash scripts/exp3_M/run_exp3_v2.sh all             everything, unattended, in tmux session exp3: new batch,
#                                               C -> D -> E -> report; stops at the first failure (C also
#                                               when the batch checks are not reproduced) or, before E, when
#                                               another exp* process or tmux session is running
#   bash scripts/exp3_M/run_exp3_v2.sh all DIR         the same, continuing the batch DIR (finished jobs are kept)
#   bash scripts/exp3_M/run_exp3_v2.sh C               new batch, part C (tmux session exp3_C)
#   bash scripts/exp3_M/run_exp3_v2.sh C DIR           resume part C in DIR (finished jobs are kept)
#   bash scripts/exp3_M/run_exp3_v2.sh D DIR           part D (tmux exp3_D; resumable)
#   bash scripts/exp3_M/run_exp3_v2.sh E DIR           part E (tmux exp3_E; refuses while other exp* sessions are open)
#   bash scripts/exp3_M/run_exp3_v2.sh report DIR      CSVs and summary.md from DIR/raw (no rerun)
#
# Python: $PYTHON, else the conda env neural-control (the versions of the v3 batches, which
# exp3_refinement.py checks); no activation needed.
set -euo pipefail
cd "$(dirname "$0")/../.."
workers=${EXP3_WORKERS:-7}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
usage() {
    printf 'Usage: bash scripts/exp3_M/run_exp3_v2.sh all [DIR] | C [DIR] | D DIR | E DIR | report DIR\n' >&2
    exit 2
}
find_python() {
    if [[ -n ${PYTHON:-} ]]; then
        [[ -x $PYTHON ]] || command -v "$PYTHON" >/dev/null 2>&1 || { printf 'PYTHON=%s not found.\n' "$PYTHON" >&2; exit 1; }
        printf '%s\n' "$PYTHON"
        return
    fi
    local candidates=()
    if command -v conda >/dev/null 2>&1; then
        candidates+=("$(conda info --base 2>/dev/null)/envs/neural-control/bin/python")
    fi
    candidates+=("$HOME/miniconda3/envs/neural-control/bin/python" "$HOME/anaconda3/envs/neural-control/bin/python")
    local p
    for p in "${candidates[@]}"; do
        if [[ -x $p ]]; then
            printf '%s\n' "$p"
            return
        fi
    done
    printf 'No python of the conda env neural-control found (tried: %s); set PYTHON=...\n' "${candidates[*]}" >&2
    exit 1
}
# exp* experiment processes and tmux sessions other than exp3's own
other_experiments() {
    tmux ls -F '#S' 2>/dev/null | grep -E '^exp' | grep -vE '^exp3(_|$)' | sed 's/^/tmux session: /' || true
    # (a status script or a watch on one is not an experiment)
    ps -eo pid=,args= | grep -E 'scripts/(run_)?exp[0-9]' | grep -vE 'exp3|grep|_status\.sh' | sed 's/^/process: /' || true
}
dirty_warning() {
    local dirty
    dirty=$(git status --porcelain -- src scripts configs)
    [[ -z $dirty ]] || printf 'Note: src/, scripts/ or configs/ have uncommitted changes (recorded in config/git.diff).\n%s\n' "$dirty"
}

# ---------------------------------------------------------------- all, inside tmux
if [[ ${1:-} == __all ]]; then
    set +e                                   # every stage's exit status is handled below
    batch=$2
    python_bin=$3
    logs=$batch/logs
    status=$logs/all_status.txt
    rm -f "$status" "$logs/all_FAILED.txt"    # a continued batch: the last attempt's verdict (kept in all.log)
    timing=()
    start_all=$(date +%s)
    say() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$logs/all.log"; }
    finish() {
        say "$1"
        printf '%s\n' "$1" >"$status"
        for t in "${timing[@]}"; do say "  $t"; done
        say "total $(( $(date +%s) - start_all )) s"
        printf 'Press Enter to close this tmux session.\n'
        read -r _ || true
        exit "$2"
    }
    stage() {
        local name=$1
        shift
        local t0=$SECONDS
        say "== $name: start"
        "$python_bin" scripts/exp3_M/exp3_refinement.py "$@" 2>&1 | tee -a "$logs/$name.log"
        local rc=${PIPESTATUS[0]}
        timing+=("$name: $(( SECONDS - t0 )) s")
        if [[ $rc -ne 0 ]]; then
            {
                printf 'Stage %s failed (exit %s). Last lines of logs/%s.log:\n' "$name" "$rc" "$name"
                tail -n 8 "$logs/$name.log"
            } | tee "$logs/all_FAILED.txt" | tee -a "$logs/all.log"
            finish "FAILED at $name (exit $rc); see $logs/all_FAILED.txt" 1
        fi
        say "== $name: done ($(( SECONDS - t0 )) s)"
    }
    say "exp3 all: $batch, python $python_bin"
    stage C C --dir "$batch" --workers "$workers"
    stage D D --dir "$batch" --workers 1
    others=$(other_experiments)
    if [[ -n $others ]]; then
        {
            printf 'E not started: other experiments are running (E must run alone on the machine):\n%s\n' "$others"
            printf 'C and D are complete; start E later with: bash scripts/exp3_M/run_exp3_v2.sh E %s\n' "$batch"
        } | tee "$logs/all_FAILED.txt" | tee -a "$logs/all.log"
        finish "STOPPED before E; see $logs/all_FAILED.txt" 1
    fi
    say "load average before E: $(cut -d' ' -f1-3 /proc/loadavg)"
    stage E E --dir "$batch"
    stage report report --dir "$batch"
    finish "DONE. Summary: $batch/summary.md" 0
fi

# ---------------------------------------------------------------- launchers
part=${1:-}
case $part in
    all) [[ $# -le 2 ]] || usage; batch=${2:-runs/exp3_M/v2_$(date +%Y%m%d-%H%M)}
         [[ $# -eq 1 || -d $2/config ]] || usage ;;
    C) [[ $# -le 2 ]] || usage; batch=${2:-runs/exp3_M/v2_$(date +%Y%m%d-%H%M)} ;;
    D|E|report) [[ $# -eq 2 && -d $2/config ]] || usage; batch=$2 ;;
    *) usage ;;
esac
python_bin=$(find_python)
"$python_bin" -c 'import numpy, scipy' || { printf '%s cannot import numpy/scipy.\n' "$python_bin" >&2; exit 1; }
if [[ $part == report ]]; then
    exec "$python_bin" scripts/exp3_M/exp3_refinement.py report --dir "$batch"
fi
command -v tmux >/dev/null 2>&1 || { printf 'tmux is required.\n' >&2; exit 1; }
root=$PWD
if [[ $part == all ]]; then
    session=exp3
    if tmux has-session -t "=$session" 2>/dev/null; then
        printf 'tmux session %s already exists (attach: tmux attach -t %s).\n' "$session" "$session" >&2
        exit 1
    fi
    if [[ $# -eq 1 && -e $batch ]]; then
        printf '%s already exists; wait a minute or remove it.\n' "$batch" >&2
        exit 1
    fi
    dirty_warning
    mkdir -p "$batch/logs"
    printf -v command '%q ' bash "$root/scripts/exp3_M/run_exp3_v2.sh" __all "$batch" "$python_bin"
    tmux new-session -d -s "$session" -c "$root" "$command"
    printf 'Experiment: %s (C -> D -> E -> report, unattended)\n' "$batch"
    printf 'Python:     %s\n' "$python_bin"
    printf 'Attach:     tmux attach -t %s   (detach: Ctrl-b d)\n' "$session"
    printf 'Log:        %s/logs/all.log   (status: %s/logs/all_status.txt when it ends)\n' "$batch" "$batch"
    printf 'Summary:    %s/summary.md\n' "$batch"
    exit 0
fi
dirty=$(git status --porcelain -- src scripts configs)
if [[ -n $dirty && -z ${EXP3_ALLOW_DIRTY:-} ]]; then
    printf 'src/, scripts/ or configs/ have uncommitted changes (recorded in config/git.diff).\n%s\n' "$dirty"
    printf 'Continue with this worktree? [y/N] '
    read -r reply
    [[ $reply == y ]] || exit 1
fi
session=exp3_$part
if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'tmux session %s already exists (attach: tmux attach -t %s).\n' "$session" "$session" >&2
    exit 1
fi
if [[ $part == E ]]; then
    others=$(other_experiments)
    if [[ -n $others ]]; then
        printf 'E must run alone on the machine; these are still running:\n%s\n' "$others" >&2
        exit 1
    fi
    printf 'E measures wall time: nothing else may run on this machine until it ends. Load average: %s\n' \
        "$(cut -d' ' -f1-3 /proc/loadavg)"
    printf 'Start E now? [y/N] '
    read -r reply
    [[ $reply == y ]] || exit 1
fi
mkdir -p "$batch/logs"
case $part in
    C) args=(C --dir "$batch" --workers "$workers") ;;
    D) args=(D --dir "$batch" --workers 1) ;;
    E) args=(E --dir "$batch") ;;
esac
printf -v command '%q ' "$python_bin" "$root/scripts/exp3_M/exp3_refinement.py" "${args[@]}"
tmux new-session -d -s "$session" -c "$root" "$command 2>&1 | tee -a $(printf '%q' "$batch/logs/$part.log")"
printf 'Experiment: %s (part %s)\n' "$batch" "$part"
printf 'Attach:  tmux attach -t %s   (detach: Ctrl-b d)\n' "$session"
printf 'Log:     %s/logs/%s.log\n' "$batch" "$part"
printf 'Resume:  bash scripts/exp3_M/run_exp3_v2.sh %s %q\n' "$part" "$batch"
printf 'Summary: %s/summary.md (rewritten when a part ends; bash scripts/exp3_M/run_exp3_v2.sh report %q)\n' "$batch" "$batch"
