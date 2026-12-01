#!/usr/bin/env bash
# Pilot of train.keepout: penalty on S2: 3 methods x seeds 0, 2, 3, all 9 jobs in parallel (nohup).
#
#   bash scripts/pilot/run_keepout_s2.sh                  the pilot (runs/pilot_keepout_S2, after setup_keepout_s2.sh)
#   bash scripts/pilot/run_keepout_s2.sh --out-dir DIR    a reject-mode control instead: the paper_v1 S2 config,
#                                                         results in DIR/S2, logs in DIR/logs
# Each job logs to <dir>/logs/<method>_s<seed>.log; the script waits for all of them.
set -euo pipefail
cd "$(dirname "$0")/../.."
python_bin=${PYTHON:-python}
paper=runs/exp1_S_20261130-1119_paper_v1
base=runs/pilot_keepout_S2
config=$base/config/task_shape_weave_3d.yaml
if [[ ${1:-} == --out-dir ]]; then
    [[ -n ${2:-} ]] || { printf 'Usage: bash scripts/pilot/run_keepout_s2.sh [--out-dir DIR]\n' >&2; exit 2; }
    base=$2
    config=$paper/config/task_shape_weave_3d.yaml
    mkdir -p "$base/S2" "$base/logs"
    for d in targets inits; do
        [[ -e $base/S2/$d ]] || cp -r "$paper/S2/$d" "$base/S2/"
    done
elif [[ $# -gt 0 ]]; then
    printf 'Usage: bash scripts/pilot/run_keepout_s2.sh [--out-dir DIR]\n' >&2
    exit 2
fi
if [[ ! -f $config || ! -d $base/S2/targets || ! -d $base/S2/inits ]]; then
    printf 'Missing %s or %s/S2/{targets,inits}: run scripts/pilot/setup_keepout_s2.sh first.\n' "$config" "$base" >&2
    exit 1
fi
mkdir -p "$base/logs"
declare -A flags=(
    [net_state_lbfgs]="--param net --grad-method state --optimizer lbfgs"
    [net_proxy_lbfgs]="--param net --grad-method proxy --grad-impl reverse --optimizer lbfgs"
    [rates_state_lbfgs]="--param rates --grad-method state --optimizer lbfgs"
)
for seed in 0 2 3; do
    for method in net_state_lbfgs net_proxy_lbfgs rates_state_lbfgs; do
        log=$base/logs/${method}_s${seed}.log
        # shellcheck disable=SC2086
        nohup "$python_bin" scripts/train_shape.py train --batch-output --config "$config" --out "$base/S2" \
            --target S2 --seed "$seed" ${flags[$method]} > "$log" 2>&1 &
        printf 'started %-18s seed %s (pid %s) -> %s\n' "$method" "$seed" "$!" "$log"
    done
done
wait
printf 'All 9 jobs finished. Summary: python scripts/pilot/summarize_keepout_s2.py\n'
