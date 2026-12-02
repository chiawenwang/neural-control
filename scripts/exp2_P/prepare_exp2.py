"""Freeze the experiment-2 (task P) inputs: configs, design commands and reference paths.

    python scripts/exp2_P/prepare_exp2.py [--out runs/exp2_P/prepared]

P1 and P2 share the scenes, start poses and end pose of experiment 1 (S1, S2);
each designed motion (``design.npz``: the gripper commands of 200 steps) was
selected on 2026-11-30 (runs/exp2_P/design: P1 = smooth candidate 13, P2 =
B-spline parent 3, psi +1.05, w 0.9 / 0.5 in [0, lam_c] / [lam_c, 1]).  The
reference of each is its own mid-node trajectory with the pegs (exactly
reachable, not fitted), replayed here in the environment of
``train_path.make_env`` -- which must reproduce the design's replay bit for
bit, or the script stops.  Written: config/ (the P configs, default.yaml, the
S1 approach, <P>_frozen.json with the arrays' sha256), <P>/targets/<P>.npz/json
(the files ``train_path.py`` loads) and design/ (the design scripts and
selection records, for provenance).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]          # scripts/exp2_P/ -> repository root
sys.path.insert(0, str(ROOT / "scripts"))
import train_path as P  # noqa: E402

EXP1 = ROOT / "runs" / "exp1_S" / "prepared"
DESIGN = ROOT / "runs" / "exp2_P" / "design"
TARGET = EXP1 / "S1" / "targets" / "S1.npz"          # the experiment-1 target shape (S1 = S2)
SCENES = {
    "P1": dict(exp1="task_shape_pegs_3d.yaml", shape="S1", config="task_path_pegs_3d.yaml",
               design=DESIGN / "smooth_candidates" / "P1_13.npz", record=DESIGN / "smooth_candidates" / "P1_13.json",
               description="P1: both pegs touched throughout (left peg below, right peg above the rod); "
                           "straight end-pose move with a +8 mm z waypoint (smooth candidate 13)",
               twist_branch=False),
    "P2": dict(exp1="task_shape_weave_3d.yaml", shape="S2", config="task_path_weave_3d.yaml",
               design=DESIGN / "bspline3" / "p3_psi+1.05.npz", record=DESIGN / "bspline3" / "p3_psi+1.05.json",
               description="P2: thread between both pegs from below; clamped cubic B-spline gripper path "
                           "(parent 3, lam=0.3 via removed), yaw bump +1.05 sin(pi lam), 55 steps before the "
                           "first contact (w 0.9) and 145 after (w 0.5)",
               twist_branch=True),
}
PATH_INIT = dict(seed_base=2000, rms_band=[0.005, 0.01], require_contact=True,
                 end_pos=0.01, end_ang=0.05, end_yaw=0.05, bump_pos=0.01, bump_ang=0.05, bump_yaw=0.05,
                 side_sequence=True)
PROVENANCE = ["/tmp/exp2-smooth.py",
              "/tmp/claude-1000/-home-sciarm20-neural-control/6f1847d2-4a81-4ffa-8299-654713d13fb5/scratchpad/bspline3.py"]


def repo_path(path):
    """``path`` relative to the repository root when inside it (written into the frozen inputs), else absolute."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write_config(name, sc, out):
    c = yaml.safe_load((EXP1 / "config" / sc["exp1"]).read_text())
    spec_s = c["task"]["shape_targets"][sc["shape"]]
    c["rod"]["dt"] = 0.005                                   # 200 steps (total_time 1)
    c["train"]["reject_snap"] = True                         # P: a snap makes a rollout infeasible
    spec = {"description": sc["description"], "touch": [0, 1], "build": "frozen",
            "gripper_keepout": spec_s["gripper_keepout"],
            "frozen_target": repo_path(out / "config" / f"{name}_frozen.json")}
    if spec_s.get("initial_approach"):
        src = ROOT / spec_s["initial_approach"]
        dst = out / "config" / src.name
        shutil.copy2(src, dst)
        spec["initial_approach"] = repo_path(dst)
    c["task"] = {"start_as_shape": True, "path_targets": {name: spec},
                 "path_init": dict(PATH_INIT, twist_branch=sc["twist_branch"]),
                 "target_criteria": c["task"]["target_criteria"]}
    path = out / "config" / sc["config"]
    path.write_text(yaml.safe_dump(c, sort_keys=False))
    return path


def build_target(name, sc, out, cfg_path):
    cfg = P.experiment_config(cfg_path)
    env, cp = P.make_env(cfg)
    free, cf = P.make_env(cfg, pegs=False)
    z = np.load(sc["design"])
    U, X_design = z["U"], z["X"]
    assert env.Nsteps == len(U) == 200 and env.mid_node == 15, (env.Nsteps, len(U), env.mid_node)
    tw = []
    res = P.T.rollout(env, cp, U, keep_J="last", record=True, reject_snap=True,
                      on_step=lambda k, info, u: tw.append(env.energy.total_twist(info["q"])))
    if not res["ok"]:
        raise SystemExit(f"{name}: the design fails in the formal environment ({res['reason']})")
    X = np.array([env.positions(q) for q in [cp["q"], *res["q_list"]]])
    if not np.array_equal(X, X_design):
        raise SystemExit(f"{name}: formal replay differs from the design replay by {np.abs(X - X_design).max():.3e}")
    node = env.mid_node
    ref, m0 = X[1:, node], X[0, node]
    fr = P.T.rollout(free, cf, U, keep_J="last")
    mids_free = np.array([free.positions(q)[node] for q in fr["q_list"]]) if fr["ok"] else np.zeros((0, 3))
    rec = res["rec"]
    touch = rec["touching"].any(axis=2)
    sides = P.peg_side_sequence(env, X)
    summ = P.side_summary(sides)
    target = np.load(TARGET)["shape"]
    end_rms = float(np.sqrt(np.mean(np.sum((X[-1, 2:-2] - target[2:-2]) ** 2, axis=1))))
    cs = P.contact_stats(rec, [0, 1])
    intervals = []
    for t in touch.T:
        d = np.diff(np.r_[False, t, False].astype(int))
        intervals.append([[int(a) + 1, int(b)] for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))])
    design_rec = json.loads(Path(sc["record"]).read_text())
    j = {"name": name, "description": sc["description"], "spec": cfg.task.path_targets[name], "build": "frozen",
         "require_touch": [0, 1], "N": int(env.Nsteps), "nv": int(env.nv), "mid_node": int(node), "m0": m0.tolist(),
         "config": str(cfg_path), "contact_model": cfg.peg.get("model", "smooth"),
         "smoothing": float(cfg.peg.get("smoothing", 1e-4)), "onset_step": [None if o is None else int(o) for o in res["onset"]],
         **cs, "contact_intervals": intervals, "final_touching": res["final_touching"],
         "max_penetration": res["max_penetration"], "max_abs_twist": float(np.abs(tw).max()),
         "twist_end": float(tw[-1]), "twist_flips": P.twist_flips(tw), "min_self_clearance": res["min_self_clearance"],
         "snap_steps": res["snap_steps"], "e_fit": 0.0, "designed_rms_vs_ref": 0.0, "criteria_ok": True,
         "path_length": float(np.sum(np.linalg.norm(np.diff(np.vstack([m0, ref]), axis=0), axis=1))),
         "free_rod_vs_ref_rms": float(np.sqrt(np.mean(np.sum((mids_free - ref) ** 2, axis=1)))) if fr["ok"] else None,
         "sides": summ, "side_sequence": sides, "end_shape_rms_vs_exp1_target": end_rms,
         "exp1_target": repo_path(TARGET), "design_record": repo_path(sc["record"]),
         "design_params": design_rec.get("params") or {k: design_rec.get(k) for k in
                                                       ("parent", "psi", "window", "spline", "knots", "via_poses", "w",
                                                        "n_before_contact", "fine")}}
    tdir = out / name / "targets"
    tdir.mkdir(parents=True, exist_ok=True)
    arrays = dict(ref=ref, sine=ref, U_ref=U, m0=m0, mids=ref, shapes=X[1:], mids_free=mids_free,
                  min_clearance=rec["min_clearance"], force=rec["force"], touching=rec["touching"],
                  twist=np.array(tw), q_start=np.asarray(cp["q"]))
    np.savez_compressed(tdir / f"{name}.npz", **arrays)
    (tdir / f"{name}.json").write_text(json.dumps(j, indent=1, default=P._json_default))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    frozen = {"scene": name, "design": repo_path(sc["design"]), "design_record": repo_path(sc["record"]),
              "exp1_config": repo_path(EXP1 / "config" / sc["exp1"]), "exp1_target": repo_path(TARGET),
              "sha256": {"U_ref": sha(U), "ref": sha(ref), "shapes": sha(X[1:]), "q_start": sha(np.asarray(cp["q"])),
                         "exp1_target_shape": sha(target)},
              "frame_start": {k: sha(np.asarray(v, float)) for k, v in cp["frame"].items()},
              "commit": commit}
    (out / "config" / f"{name}_frozen.json").write_text(json.dumps(frozen, indent=1))
    print(f"[{name}] frozen: ref path {j['path_length'] * 1e3:.0f} mm, contact {intervals}, sides {summ}, "
          f"max |twist| {j['max_abs_twist']:.2f} rad (flips {j['twist_flips']}), end shape vs exp1 target "
          f"{end_rms * 1e3:.2e} mm, penetration {res['max_penetration'] * 1e3:.3f} mm", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "exp2_P" / "prepared")
    ap.add_argument("--scenes", nargs="+", default=list(SCENES), choices=list(SCENES))
    args = ap.parse_args()
    out = args.out.resolve()
    (out / "config").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "configs" / "default.yaml", out / "config" / "default.yaml")
    (out / "design").mkdir(exist_ok=True)
    for src in PROVENANCE:
        if Path(src).is_file():
            shutil.copy2(src, out / "design" / Path(src).name)
    for name in args.scenes:
        sc = SCENES[name]
        shutil.copy2(sc["record"], out / "design" / f"{name}_design.json")
        build_target(name, sc, out, write_config(name, sc, out))


if __name__ == "__main__":
    main()
