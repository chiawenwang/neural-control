"""Prepare the three scenes of experiment 4 (global sampling) from the v2 inputs of experiment 1.

All three use the v2 configuration of experiment 1 (frozen target, keepout as a
boundary loss, 250 rollouts, M = 100, solved = RMS <= 2.5 mm) and 5 initializations:

* ``Same``  -- the S1 inits of v2 (straight compression from the light-left-contact start;
  they end on the target branch, between the pegs, without a snap);
* ``Snap``  -- the S2 inits of v2 (they thread the gap from the clear start);
* ``Other`` -- the S2 inits of the ``global_planner_baseline`` batch (70 % of the straight
  move to the target's end pose, ending below both pegs without passing the gap),
  regenerated against the v2 target with scripts/exp1_S/prepare_exp1_inits.py.

Output (``runs/exp4_G/prepared`` by default)::

    config/default.yaml, config/task_<Scene>.yaml, config/*_frozen.json, config/S1_initial_approach.npz
    <Scene>/targets/<T>.{json,npz}, <Scene>/inits/<T>_s<seed>.{json,npz}     (T = S1 or S2)
    scenes.json, prepare_report.json

    python scripts/exp4_G/prepare_exp4.py [--dest runs/exp4_G/prepared]
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "runs/exp1_S/v2_20261201-0434"
BASELINE = ROOT / "runs/exp1_S/global_planner_baseline_20261129-1321"
SCENES = {"Same": ("pegs", "S1", V2), "Snap": ("weave", "S2", V2), "Other": ("weave", "S2", None)}


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


def scene_config(dest, scene, task, target):
    """``config/task_<scene>.yaml``: the v2 config with its file references moved into ``dest``."""
    cfg = yaml.safe_load((V2 / "config" / f"task_shape_{task}_3d.yaml").read_text())
    spec = cfg["task"]["shape_targets"][target]
    spec["frozen_target"] = rel(dest / "config" / f"{target}_frozen.json")
    if spec.get("initial_approach"):
        spec["initial_approach"] = rel(dest / "config" / Path(spec["initial_approach"]).name)
    cfg["output"]["experiment_name"] = f"exp4_{scene}"
    path = dest / "config" / f"task_{scene}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def main(dest, python):
    dest = dest.resolve()
    if dest.exists():
        raise SystemExit(f"{dest} exists; remove it or pick another --dest")
    (dest / "config").mkdir(parents=True)
    shutil.copy2(V2 / "config" / "default.yaml", dest / "config" / "default.yaml")
    shutil.copy2(V2 / "config" / "S1_initial_approach.npz", dest / "config" / "S1_initial_approach.npz")
    for task, target in (("pegs", "S1"), ("weave", "S2")):
        shutil.copy2(V2 / "config" / f"task_shape_{task}_3d_frozen.json", dest / "config" / f"{target}_frozen.json")
    scenes, report = {}, {"source": rel(V2), "baseline": rel(BASELINE)}
    for scene, (task, target, source) in SCENES.items():
        cfg = scene_config(dest, scene, task, target)
        shutil.copytree(V2 / target / "targets", dest / scene / "targets")
        if source is not None:
            shutil.copytree(source / target / "inits", dest / scene / "inits")
        scenes[scene] = {"config": rel(cfg), "out": rel(dest / scene), "target": target}
    # Other: prepare_exp1_inits.py on a scratch layout <base>/config/task_shape_weave_3d.yaml, <base>/S2/targets
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base / "config").mkdir()
        shutil.copy2(dest / "config" / "task_Other.yaml", base / "config" / "task_shape_weave_3d.yaml")
        shutil.copytree(dest / "Other" / "targets", base / "S2" / "targets")
        procs = [subprocess.Popen([python, str(ROOT / "scripts/exp1_S/prepare_exp1_inits.py"), str(base), "S2",
                                   str(seed)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                 for seed in range(5)]
        logs = [p.communicate()[0] for p in procs]
        if any(p.returncode for p in procs):
            raise SystemExit("Other inits failed:\n" + "\n".join(logs))
        shutil.copytree(base / "S2" / "inits", dest / "Other" / "inits")
    same_as_baseline = []
    for seed in range(5):
        with np.load(dest / f"Other/inits/S2_s{seed}.npz") as new, \
             np.load(BASELINE / f"S2/inits/S2_s{seed}.npz") as old:
            same_as_baseline.append(bool(np.array_equal(new["U_init"], old["U_init"])))
    report["other_commands_equal_baseline"] = same_as_baseline
    report["other_rms_mm"] = [1e3 * json.loads((dest / f"Other/inits/S2_s{s}.json").read_text())["rms"]
                              for s in range(5)]
    (dest / "scenes.json").write_text(json.dumps(scenes, indent=1))
    (dest / "prepare_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", type=Path, default=ROOT / "runs/exp4_G/prepared")
    p.add_argument("--python", default=sys.executable)
    a = p.parse_args()
    main(a.dest, a.python)
