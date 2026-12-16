#!/usr/bin/env bash
# Planar 30 cm path scenes P1 / P2 (configs/task_path_P*_planar30.yaml): designed motions,
# greedy, our runs with their ablations, the free-rod comparison of P1, figures and tables.
#
#   bash scripts/exp2_P/run_planar30.sh [OUT] [--plan]
#
# OUT defaults to runs/exp2_P/planar30_<stamp>; P1 and P2 go to OUT/P1, OUT/P2.
# Greedy: the reference tracker on x, z, phi with cap 0.01 (the planar design's).
# Ours: state gradient, L-BFGS, network, from the common (perturbed designed) initialization;
#   P1: planar penalty on / off, seeds 0-2;
#   P2: seeds 0-2 with both penalties, and on seed 0 the planar / buffer penalty off, both off,
#       and the initializations hold and polyline.
set -euo pipefail
cd "$(dirname "$0")/../.."
python_bin=${PYTHON:-python}
out=${1:-runs/exp2_P/planar30_$(date +%Y%m%d-%H%M)}
plan=false
[[ "${2:-}" == "--plan" || "${1:-}" == "--plan" ]] && plan=true
jobs_max=${JOBS:-6}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

run() {   # run LOG CMD...
  local log=$1; shift
  if $plan; then echo "$* > $log"; else "$@" > "$log" 2>&1; fi
}
wait_slot() { while (( $(jobs -rp | wc -l) >= jobs_max )); do wait -n; done; }

P1=configs/task_path_P1_planar30.yaml
P2=configs/task_path_P2_planar30.yaml
mkdir -p "$out/P1" "$out/P2" "$out/logs"
TP="$python_bin scripts/train_path.py"
PL="$python_bin scripts/exp2_P/planar30.py"

# designed motions and the common initializations (cached, before the parallel jobs)
run "$out/logs/P1_targets.log" $TP targets --config $P1 --out "$out/P1" &
run "$out/logs/P2_targets.log" $TP targets --config $P2 --out "$out/P2" &
wait
run "$out/logs/P1_inits.log" $TP inits --config $P1 --out "$out/P1" --target P1 --seeds 0 1 2 &
run "$out/logs/P2_inits.log" $TP inits --config $P2 --out "$out/P2" --target P2 --seeds 0 1 2 &
run "$out/logs/P1_free.log" $PL free --config $P1 --out "$out/P1" --target P1 &
wait

train() {   # train SCENE CONFIG SEED TAG [extra args]
  local s=$1 c=$2 seed=$3 tag=$4; shift 4
  wait_slot
  run "$out/logs/${s}_train${tag}_s${seed}.log" $TP train --config "$c" --out "$out/$s" --target "$s" \
      --seed "$seed" --tag "$tag" --batch-output "$@" &
}
for seed in 0 1 2; do
  train P1 $P1 $seed ""
  train P1 $P1 $seed _noplane --no-planar-penalty
  train P2 $P2 $seed ""
done
train P2 $P2 0 _noplane --no-planar-penalty
train P2 $P2 0 _nonear --no-near-penalty
train P2 $P2 0 _nopen --no-planar-penalty --no-near-penalty
train P2 $P2 0 _hold --init hold
train P2 $P2 0 _polyline --init polyline
wait_slot
run "$out/logs/P1_greedy.log" $TP greedy --config $P1 --out "$out/P1" --target P1 --cap 0.01 --no-gif &
wait_slot
run "$out/logs/P2_greedy.log" $TP greedy --config $P2 --out "$out/P2" --target P2 --cap 0.01 --no-gif &
wait
$plan && exit 0

# figures and tables
d=$out/P1
runs1=(ours="$d/P1_net_state_lbfgs_s0.npz" greedy="$d/P1_greedy_state_greedy_s0.npz"
       free_replay="$d/P1_replay.npz" ours_noplane="$d/P1_net_state_lbfgs_noplane_s0.npz")
$PL figure --config $P1 --out "$d" --target P1 --runs "${runs1[@]:0:3}"
$PL table --config $P1 --out "$d" --target P1 --runs designed="$d/targets/P1.npz" "${runs1[@]}" \
    ours_s1="$d/P1_net_state_lbfgs_s1.npz" ours_s2="$d/P1_net_state_lbfgs_s2.npz" \
    ours_noplane_s1="$d/P1_net_state_lbfgs_noplane_s1.npz" ours_noplane_s2="$d/P1_net_state_lbfgs_noplane_s2.npz"
d=$out/P2
runs2=(ours="$d/P2_net_state_lbfgs_s0.npz" greedy="$d/P2_greedy_state_greedy_s0.npz" ffb="$d/targets/P2.npz")
$PL figure --config $P2 --out "$d" --target P2 --runs "${runs2[@]}"
$PL table --config $P2 --out "$d" --target P2 --runs "${runs2[@]}" \
    ours_s1="$d/P2_net_state_lbfgs_s1.npz" ours_s2="$d/P2_net_state_lbfgs_s2.npz" \
    ours_noplane="$d/P2_net_state_lbfgs_noplane_s0.npz" ours_nonear="$d/P2_net_state_lbfgs_nonear_s0.npz" \
    ours_nopen="$d/P2_net_state_lbfgs_nopen_s0.npz" ours_hold="$d/P2_net_state_lbfgs_hold_s0.npz" \
    ours_polyline="$d/P2_net_state_lbfgs_polyline_s0.npz"
echo "done -> $out"
