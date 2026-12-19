#!/usr/bin/env bash
# Planar 30 cm path scenes P1 / P2 (configs/task_path_P*_planar30.yaml): designed motions, greedy, ours
# and its ablations (scripts/exp2_P/planar30_batch.py). Batch runs/exp2_P/planar30_<YYYYMMDD-HHMM>, tmux
# session exp2_planar30; the validation batch (--check) runs/exp2_P/planar30_check_<YYYYMMDD-HHMM>, tmux
# session exp2_planar30_check. A session stays open at the end until Enter is pressed.
#
#   bash scripts/exp2_P/run_planar30.sh [--scenes P1|P2]                 start a new batch
#   bash scripts/exp2_P/run_planar30.sh [--scenes P1|P2] --check         the validation batch: P1 targets, free +
#                                                                        replay, greedy, ours hold s0; P1 greedy at
#                                                                        nv = 61; P2 targets, ours thread s0
#                                                                        (full rollout budget)
#   bash scripts/exp2_P/run_planar30.sh [--scenes P1|P2] --paper         experiment 2 of the paper on these scenes
#                                                                        (planar30_batch.py --paper: 7 methods x 5
#                                                                        seeds, H1, greedy, ablations; 250 rollouts):
#                                                                        runs/exp2_P/planar30_paper_<YYYYMMDD-HHMM>,
#                                                                        tmux session exp2_planar30_paper
#   bash scripts/exp2_P/run_planar30.sh [--scenes P1|P2] --plan [DIR]    list the jobs, run nothing
#   bash scripts/exp2_P/run_planar30.sh [--scenes P1|P2] --plan --paper  the --paper jobs (prepared in a temporary
#                                                                        directory, removed after)
#   bash scripts/exp2_P/run_planar30.sh --resume DIR                     continue a stopped batch (done jobs skipped;
#                                                                        a check batch in its own session)
#   bash scripts/exp2_P/run_planar30.sh --trial DIR                      one short job (P1 targets + P1 hold s0,
#                                                                        3 rollouts) in DIR
#   bash scripts/exp2_P/run_planar30.sh [--scenes P1|P2] --init-check DIR
#                                       targets, then the initializations of ours (P1 hold; P2 thread and
#                                       hold) as training starts from them: numbers and figures, no training
#
# Workers: $PLANAR30_WORKERS (default 6). Python: $PYTHON, else the conda env neural-control.
set -euo pipefail
cd "$(dirname "$0")/../.."
workers=${PLANAR30_WORKERS:-6}
session=exp2_planar30
batch_py=scripts/exp2_P/planar30_batch.py
usage() {
    printf 'Usage: bash scripts/exp2_P/run_planar30.sh [--scenes P1|P2] [--check | --paper | --plan [DIR | --paper] | --resume DIR | --trial DIR | --init-check DIR]\n' >&2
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
# exp* experiment processes and tmux sessions other than this one
other_experiments() {
    tmux ls -F '#S' 2>/dev/null | grep -E '^exp' | grep -vx "$session" | sed 's/^/tmux session: /' || true
    ps -eo pid=,pcpu=,etime=,args= | grep -E 'scripts/(exp[0-9]|run_exp|train_(path|shape)\.py)' \
        | grep -vE "grep|planar30" | sed 's/^/process: /' || true
}

scenes=()
if [[ ${1:-} == --scenes ]]; then
    [[ ${2:-} == P1 || ${2:-} == P2 ]] || usage
    scenes=(--scenes "$2")
    shift 2
fi
python_bin=$(find_python)
"$python_bin" -c 'import numpy, scipy, yaml, matplotlib' || { printf '%s cannot import numpy/scipy/yaml/matplotlib.\n' "$python_bin" >&2; exit 1; }

case ${1:-} in
    --plan)
        [[ $# -le 2 ]] || usage
        if [[ ${2:-} == --paper ]]; then
            dry=$(mktemp -d "${TMPDIR:-/tmp}/planar30_paper_plan.XXXXXX")
            trap 'rm -rf "$dry"' EXIT
            "$python_bin" "$batch_py" prepare --directory "$dry/batch" --paper "${scenes[@]}"
            "$python_bin" "$batch_py" plan --workers "$workers" --directory "$dry/batch" "${scenes[@]}"
            printf '(dry run, prepared in %s and removed now; protocol in the batch configs:)\n' "$dry/batch"
            grep -h '^# written by planar30_batch.py prepare --paper' "$dry"/batch/config/*.yaml | sort -u
            exit 0
        fi
        dir=${2:-runs/exp2_P/planar30_$(date +%Y%m%d-%H%M)}
        exec "$python_bin" "$batch_py" plan --workers "$workers" --directory "$dir" "${scenes[@]}" ;;
    --init-check)
        [[ $# -eq 2 ]] || usage
        exec "$python_bin" "$batch_py" init-check --directory "$2" "${scenes[@]}" ;;
esac

mode=full
if [[ $# -eq 0 ]]; then
    batch="runs/exp2_P/planar30_$(date +%Y%m%d-%H%M)"
    new=1
elif [[ $# -eq 1 && $1 == --check ]]; then
    batch="runs/exp2_P/planar30_check_$(date +%Y%m%d-%H%M)"
    new=1
    mode=check
elif [[ $# -eq 1 && $1 == --paper ]]; then
    batch="runs/exp2_P/planar30_paper_$(date +%Y%m%d-%H%M)"
    new=1
    mode=paper
elif [[ $# -eq 2 && $1 == --resume ]]; then
    [[ -d $2/logs && -f $2/scenes.json ]] || { printf '%s is not a planar30 batch.\n' "$2" >&2; exit 1; }
    batch=$2
    new=0
    mode=$("$python_bin" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("mode", "full"))' "$2/scenes.json")
elif [[ $# -eq 2 && $1 == --trial ]]; then
    batch=$2
    new=1
    mode=trial
else
    usage
fi
[[ $mode == check ]] && session=exp2_planar30_check
[[ $mode == paper ]] && session=exp2_planar30_paper
command -v tmux >/dev/null 2>&1 || { printf 'tmux is required to start the planar30 batch.\n' >&2; exit 1; }
if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'tmux session %s already exists (attach: tmux attach -t %s); not starting another batch.\n' "$session" "$session" >&2
    exit 1
fi
if [[ $new -eq 1 && -e $batch/config ]]; then
    printf '%s is already prepared; use --resume %s\n' "$batch" "$batch" >&2
    exit 1
fi
dirty=$(git status --porcelain -- src scripts configs)
if [[ -n $dirty && $mode != trial && -z ${PLANAR30_ALLOW_DIRTY:-} ]]; then
    printf 'src/, scripts/ or configs/ have uncommitted changes (recorded in DIR/config/git.diff):\n%s\n' "$dirty"
    printf 'Continue with this worktree? [y/N] '
    read -r reply
    [[ $reply == y ]] || exit 1
fi
others=$(other_experiments)
if [[ -n $others ]]; then
    printf 'Other experiments running now (check that the CPUs suffice for %s more workers; %s cores, load %s):\n%s\n' \
        "$workers" "$(nproc)" "$(cut -d' ' -f1-3 /proc/loadavg)" "$others"
else
    printf 'No other exp* experiment running (%s cores, load %s).\n' "$(nproc)" "$(cut -d' ' -f1-3 /proc/loadavg)"
fi
root=$PWD
if [[ $new -eq 1 ]]; then
    prep=()
    [[ $mode != full ]] && prep=("--$mode")
    "$python_bin" "$batch_py" prepare --directory "$batch" "${scenes[@]}" "${prep[@]}"
fi
printf -v command '%q ' "$python_bin" "$root/$batch_py" run --workers "$workers" --directory "$batch" "${scenes[@]}"
tmux new-session -d -s "$session" -c "$root" \
    "$command; rc=\$?; printf '\\nBatch supervisor ended (exit %s). Summary: %s/summary.md\\nPress Enter to close this tmux session.\\n' \$rc $(printf '%q' "$batch"); read -r _"
printf 'Experiment: %s\n' "$batch"
printf 'Python:     %s (workers %s)\n' "$python_bin" "$workers"
printf 'Progress:   watch -n 10 bash scripts/exp2_P/planar30_status.sh %q\n' "$batch"
printf 'Attach:     tmux attach -t %s   (detach: Ctrl-b d)\n' "$session"
printf 'Stop:       tmux send-keys -t %s C-c   (running jobs end within 30 s; completed ones are kept)\n' "$session"
printf 'Resume:     bash scripts/exp2_P/run_planar30.sh --resume %q\n' "$batch"
printf 'Summary:    %s/summary.md   (written at the end; again: %s %s summary --directory %q)\n' \
    "$batch" "$python_bin" "$batch_py" "$batch"
