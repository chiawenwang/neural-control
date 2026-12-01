#!/usr/bin/env bash
# Pilot of train.keepout: penalty on S2: prepare runs/pilot_keepout_S2/ from the paper_v1 batch.
#
#   bash scripts/pilot/setup_keepout_s2.sh
#
# Copies S2's frozen targets and initializations, and writes the paper_v1 S2 config with
# only train.keepout: penalty and train.keepout_penalty added. Refuses to overwrite.
set -euo pipefail
cd "$(dirname "$0")/../.."
python_bin=${PYTHON:-python}
paper=runs/exp1_S_20261130-1119_paper_v1
pilot=runs/pilot_keepout_S2
config=task_shape_weave_3d.yaml
for d in "$pilot/S2/targets" "$pilot/S2/inits" "$pilot/config/$config"; do
    if [[ -e $d ]]; then
        printf '%s already exists; remove %s to set the pilot up again.\n' "$d" "$pilot" >&2
        exit 1
    fi
done
mkdir -p "$pilot/config" "$pilot/S2" "$pilot/logs"
cp -r "$paper/S2/targets" "$paper/S2/inits" "$pilot/S2/"
"$python_bin" - "$paper/config/$config" "$pilot/config/$config" <<'EOF'
import sys
import yaml
src, dst = sys.argv[1:]
cfg = yaml.safe_load(open(src))
cfg["train"]["keepout"] = "penalty"
cfg["train"]["keepout_penalty"] = {"weight": 1.0e3, "smoothing": 1.0e-3, "samples": [0.0, 0.5, 1.0],
                                   "offset": 0.0, "hard_margin": 0.0}
with open(dst, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
EOF
printf 'Pilot set up in %s (config %s, targets and inits from %s).\n' "$pilot" "$pilot/config/$config" "$paper"
