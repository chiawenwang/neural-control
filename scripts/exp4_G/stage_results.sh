#!/usr/bin/env bash
# Stage the finished exp4 results for a commit (git add only; the commit is separate).
#
#   bash scripts/exp4_G/stage_results.sh runs/exp4_G/v1_<stamp> [--with-W] [--with-G]
#
# Included: phases A1-A4, A3, A3b (with the B5 runs on Other as its target-sides-first arm), F4,
# F5, with --with-W phase W and with --with-G phase G; summary.md, design.md, paper_data/, margin/, the roadmap JSONs
# and a sha256 manifest of the roadmap pickles (the pickles are ~115 MB each: not committed).
# Excluded: B7 (invalid margin), B5 on Snap and Same, the Same-start (pegs) roadmaps, and phase W
# unless --with-W.
set -euo pipefail
cd "$(dirname "$0")/../.."
B=${1:?batch directory}
with_w=no; with_g=no
for arg in "${@:2}"; do
  case $arg in --with-W) with_w=yes ;; --with-G) with_g=yes ;; *) echo "unknown option $arg" >&2; exit 2 ;; esac
done
( cd "$B/roadmaps" && sha256sum roadmap_weave_*.pkl > ../roadmaps_pkl.sha256 )
ex=(
  ":(exclude,glob)$B/**/*.pkl"
  ":(exclude,glob)$B/Same/global/**"
  ":(exclude,glob)$B/roadmaps/roadmap_pegs_*"
  ":(exclude,glob)$B/logs/build_pegs_*" ":(exclude,glob)$B/logs/jobs/build_pegs_*"
  ":(exclude,glob)$B/logs/B7_*" ":(exclude,glob)$B/logs/jobs/B7_*"
  ":(exclude,glob)$B/logs/B5_Snap_*" ":(exclude,glob)$B/logs/jobs/B5_Snap_*"
  ":(exclude,glob)$B/logs/B5_Same_*" ":(exclude,glob)$B/logs/jobs/B5_Same_*"
  ":(exclude,glob)$B/Snap/global/*_kmin*"
)
# B5 on Snap: target-sides-first runs (no tag) other than A3's rrt_blind / kpiece_aware L-BFGS
for stem in S2_rrt_aware_state_lbfgs_s S2_rrt_aware_greedy_s S2_kpiece_blind_state_lbfgs_s S2_kpiece_blind_greedy_s \
            S2_rrt_blind_greedy_s S2_kpiece_aware_greedy_s \
            S2_rates_state_lbfgs_rrt_aware_s S2_rates_state_lbfgs_kpiece_blind_s \
            S2_greedy_state_greedy_rrt_aware_s S2_greedy_state_greedy_kpiece_blind_s \
            S2_greedy_state_greedy_rrt_blind_s S2_greedy_state_greedy_kpiece_aware_s; do
  ex+=(":(exclude,glob)$B/Snap/global/${stem}[0-9]*")
done
if [[ $with_g != yes ]]; then
  ex+=(":(exclude,glob)$B/**/*_G_*" ":(exclude,glob)$B/logs/G_*" ":(exclude,glob)$B/logs/jobs/G_*"
       ":(exclude,glob)$B/logs/supervisor_G.out")
fi
if [[ $with_w != yes ]]; then
  ex+=(":(exclude,glob)$B/**/*_wsr*" ":(exclude,glob)$B/logs/W_*" ":(exclude,glob)$B/logs/jobs/W_*"
       ":(exclude,glob)$B/logs/supervisor_W.out")
fi
git add -- "$B" "${ex[@]}"
# GitHub refuses files over 100 MB (a run that starts while results are staged records them in its
# git diff, see Snap/S2_greedy_state_greedy_wsr_s3.diff)
big=$(git diff --cached --name-only -z -- "$B" | while IFS= read -r -d '' f; do
  if [[ -f $f && $(stat -c %s "$f") -gt $((95 * 1024 * 1024)) ]]; then echo "$f"; fi
done)
if [[ -n $big ]]; then
  printf 'staged files over 95 MB, not committable:\n%s\n' "$big" >&2
  exit 1
fi
git diff --cached --stat -- "$B" | tail -n 1
