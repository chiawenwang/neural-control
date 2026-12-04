#!/usr/bin/env bash
# Start phase W once every A3b/F4/F5 job has ended (done, failed or skipped).
cd "$(dirname "$0")/../../../.."
B=runs/exp4_G/v1_20261204-0713
until [ $(grep -E "(A3b_|F4_|F5_|build_weave_[a-z_]*_sides_)[A-Za-z0-9_]* (done|FAILED|skipped)" $B/logs/master.log | awk '{print $2}' | sort -u | wc -l) -ge 175 ]; do sleep 60; done
PY=~/miniconda3/envs/neural-control/bin/python
tmux new-session -d -s exp4_W -c "$PWD" "$PY scripts/exp4_G/exp4_batch.py run --directory $B --phases W --workers 15 2>&1 | tee -a $B/logs/supervisor_W.out"
echo "$(date -Is) phase W started" >> $B/logs/master.log
