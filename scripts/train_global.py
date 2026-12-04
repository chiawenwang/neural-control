"""Global-to-local pipeline of experiment 4: branch-labelled roadmap, query, local refinement.

``build`` grows one roadmap (src/branch_roadmap.py) on the coarse rod from the scene's
settled start, with one of the four selection rules and a fixed budget; it does not
depend on the target and is saved as ``roadmap_<start>_<rule>_s<seed>.pkl`` (+ ``.json``,
the coverage log).  ``refine`` queries it for the scene's target
(:func:`branch_roadmap.query`, ``--n-candidates`` motions with distinct descriptor
sequences), replays every candidate on the fine rod, and warm-starts the local stage
from the best replay:

* ``state_lbfgs``: ``train_shape.py train --param rates --grad-method state --optimizer
  lbfgs --init-U <candidate> --freeze-before <k>``, k the step after the last snap of
  the replay (no freezing without a snap); rollout budget 250 minus the replays;
* ``greedy``: ``train_shape.py greedy --init-U <candidate>``.

``--kappa-min auto`` (margin ablation) rejects trials whose margin drops below half the
candidate's own smallest margin along its motion.  Costs are kept apart: coarse
quasi-static steps and wall time of the roadmap, fine replays, local rollouts.

    python scripts/train_global.py build  --config C --out DIR/roadmaps --rule kpiece_aware --seed 0 --start weave
    python scripts/train_global.py refine --config C --out DIR/Other --target S2 --scene Other \\
        --roadmap DIR/roadmaps/roadmap_weave_kpiece_aware_s0.pkl --rule kpiece_aware --refiner state_lbfgs --seed 0
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "scripts"))

import train_shape as S          # noqa: E402  (limits BLAS threads before numpy)
import argparse                  # noqa: E402
import copy                      # noqa: E402
import json                      # noqa: E402
import shutil                    # noqa: E402
import subprocess                # noqa: E402
import time                      # noqa: E402

import numpy as np               # noqa: E402

import branch_descriptor as BD   # noqa: E402
import branch_roadmap as BR      # noqa: E402

COARSE_NV = 21
BUDGET = 250                     # rollouts of a run, the global stage's fine replays included


def coarse_config(cfg, nv):
    c = copy.deepcopy(cfg)
    c["rod"]["nv"] = int(nv)
    return c


def scene_bounds(cfg, u0):
    """The planner's box and angle limits: the workspace, widened to contain the start pose."""
    k = len(u0) // 2
    lo, hi = S.workspace_bounds(cfg, k)
    r = np.asarray(u0, float)[k:]
    lo, hi = np.minimum(lo, r), np.maximum(hi, r)
    return (lo[:3], hi[:3]), (lo[3:], hi[3:])


def target_descriptor(cfg, env):
    spec = next(iter(cfg.task["shape_targets"].values()))
    shape = np.asarray(json.loads((_ROOT / spec["frozen_target"]).read_text())["shape"], float)
    q = np.array(env.q, float)
    q[:env.n_pos] = shape.ravel()
    return BD.descriptor(env, q)


def cmd_build(a):
    cfg = S.experiment_config(a.config)
    u0 = S.initial_control(cfg)
    env_f, _ = S.make_env(cfg)
    env_c, cp_c = S.make_env(coarse_config(cfg, a.nv))
    box, ang = scene_bounds(cfg, u0)
    keepout = None
    if getattr(env_f, "gripper_keepout", None) is not None:      # the fine rod's clamp edge
        keepout = (env_f.gripper_keepout[0], env_f.gripper_keepout[1], env_f.deltaL)
    params = BR.RoadmapParams(seed=a.seed, max_extends=a.max_extends, max_steps=a.max_steps,
                              select_desc=a.select_desc)
    t0 = time.time()
    rm = BR.BranchRoadmap(env_c, u0, cp_c, a.rule, params, box=box, ang_lim=ang, keepout=keepout,
                          target_desc=target_descriptor(cfg, env_f))
    rm.grow(log_every=a.log_every)
    wall = time.time() - t0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    variant = "_sides" if a.select_desc == "sides" else ""
    stem = out / f"roadmap_{a.start}_{a.rule}{variant}_s{a.seed}"
    rm.save(stem.with_suffix(".pkl"))
    descs = rm.descriptors()
    rec = {"rule": a.rule, "seed": a.seed, "start": a.start, "config": str(a.config), "nv": int(env_c.nv),
           "params": BR.asdict(params), "nodes": len(rm.nodes), "extends": rm.n_extends, "coarse_steps": rm.steps,
           "wall": wall, "descriptors": [BD.label(d) for d in descs],
           "descriptor_counts": {BD.label(d): sum(n.desc == d for n in rm.nodes) for d in descs},
           "target_descriptor": BD.label(rm.target_desc), "first_found": rm.first_found, "first_found_sides": rm.first_found_sides,
           "snap_arcs": sum(n.arc == "snap" for n in rm.nodes), "failures": rm.failures,
           "kappa_start": rm.kappa0, "box": [list(map(float, b)) for b in box],
           "angles": [list(map(float, b)) for b in ang], "log": rm.log,
           "repro": S.start_record(cfg, a.seed, out, stem.name)["repro"]}
    stem.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=S._json_default))
    print(f"[{stem.name}] {len(rm.nodes)} nodes, {rm.n_extends} extends, {rm.steps} coarse steps, "
          f"{wall:.0f}s, descriptors {rec['descriptors']}, target {rec['target_descriptor']} first at "
          f"{rm.first_found}, snap arcs {rec['snap_arcs']}, failures {rm.failures}", flush=True)


def last_change(labels):
    """Index of the last step whose label differs from the previous one (labels[0] is the start
    state, labels[k + 1] the state after step k), or None when the label never changes."""
    ch = [k for k in range(1, len(labels)) if labels[k] != labels[k - 1]]
    return ch[-1] - 1 if ch else None


def replay(env, cp, U, target_shape, nodes, schur=False):
    """One fine rollout of a candidate: RMS, descriptor sequence, snaps, smallest margin, and the
    last step at which the descriptor (``last_change``) and the peg sides (``last_change_sides``)
    change."""
    env.kappa_track = True
    env.margin_schur = bool(schur)
    try:
        t = time.time()
        r = S.T.rollout(env, cp, U, keep_J="none")
    finally:
        env.kappa_track = False
        env.margin_schur = False
    out = {"ok": bool(r["ok"]), "reason": r["reason"], "snaps": int(r["snaps"]), "snap_steps": r["snap_steps"],
           "time": time.time() - t}
    if r["ok"]:
        L = S.T.terminal_loss(env, r["q_list"][-1], target_shape, nodes)[0]
        labels = [BD.label(BD.descriptor(env, q)) for q in [cp["q"], *r["q_list"]]]
        out.update(rms=float(np.sqrt(L)), kappa_min=float(r["min_kappa"]),
                   kappa_schur_min=float(r["min_kappa_schur"]) if schur else None,
                   desc_seq=[x for i, x in enumerate(labels) if i == 0 or x != labels[i - 1]],
                   final_desc=labels[-1], last_change=last_change(labels),
                   last_change_sides=last_change([x.lower() for x in labels]))
    return out


def cmd_refine(a):
    cfg = S.experiment_config(a.config)
    env, cp = S.make_env(cfg)
    out = Path(a.out)
    gdir = out / "global"
    (gdir / "targets").mkdir(parents=True, exist_ok=True)
    for f in (out / "targets").iterdir():
        if not (gdir / "targets" / f.name).exists():
            shutil.copy2(f, gdir / "targets" / f.name)
    target_shape, _, trec = S.load_target(out, a.target, cfg, env)
    nodes = S.T.free_nodes(env)
    M = env.Nsteps
    rm = BR.load(a.roadmap)
    build = json.loads(Path(a.roadmap).with_suffix(".json").read_text())
    stem = f"{a.target}_{a.rule}_{a.refiner}{a.tag}_s{a.seed}"
    t0 = time.time()
    q_t = np.array(env.q, float)
    q_t[:env.n_pos] = target_shape.ravel()
    tdesc = BD.descriptor(env, q_t)
    tsides = BD.sides(tdesc)
    # query modes: loss_only (rank by loss), sides_first (paths ending on the target's peg sides
    # first), descriptor_first (on the target's full descriptor first, then its sides)
    mode = a.query or ("loss_only" if a.loss_only else "sides_first")
    cands = BR.query(rm, target_shape, nodes, n_c=a.n_candidates, M=M,
                     target_sides=None if mode == "loss_only" else tsides,
                     target_desc=tdesc if mode == "descriptor_first" else None)
    t_query = time.time() - t0
    rows = []
    for c in cands:
        rep = replay(env, cp, c["U"], target_shape, nodes, schur=a.margin_schur)
        rep["desc_match"] = rep.get("desc_seq") == c["desc_labels"]
        rows.append({"node": c["node"], "coarse_rms": c["rms"], "coarse_desc_seq": c["desc_labels"],
                     "coarse_target_sides": bool(c["target_sides"]), "coarse_target_desc": bool(c["target_desc"]),
                     "coarse_kappa_min": c["kappa_min"], "length": c["length"], "cost": c["cost"],
                     "coarse_snap_step": c["snap_step"], "path_nodes": c["n_nodes"], "replay": rep})
    n_replays = len(rows)
    t_global = time.time() - t0
    ok = [i for i, r in enumerate(rows) if r["replay"]["ok"]]
    rec = {"task": "global", "status": "done", "scene": a.scene, "target": a.target, "rule": a.rule,
           "refiner": a.refiner, "seed": a.seed, "tag": a.tag, "roadmap": str(a.roadmap),
           "target_sides": list(tsides), "target_label": BD.label(tdesc),
           "query": mode, "freeze_rule": a.freeze_rule,
           "greedy_workspace": bool(a.enforce_workspace), "lbfgs_workspace": a.lbfgs_workspace,
           "workspace_hull": bool(a.workspace_hull),
           "build": {k: build.get(k) for k in ("nodes", "extends", "coarse_steps", "wall", "descriptors",
                                               "first_found", "first_found_sides", "snap_arcs", "nv")},
           "query_time": t_query, "replay_time": t_global - t_query, "fine_replays": n_replays,
           "candidates": rows, "chosen": None, "local": None}
    rpath = gdir / f"{stem}.json"
    if not ok:
        rec["status_detail"] = "no candidate replays on the fine rod"
        rpath.write_text(json.dumps(rec, indent=1, default=S._json_default))
        print(f"[{stem}] no admissible candidate: {[r['replay']['reason'] for r in rows]}", flush=True)
        return
    # the warm start: the best replay that ends on the target's peg sides, else the best replay;
    # descriptor_first: on the target's full descriptor first, then its sides, then the RMS
    on_t = [i for i in ok if mode != "loss_only"
            and tuple(1 if ch.lower() == "a" else -1 for ch in rows[i]["replay"]["final_desc"])
            == tuple(tsides)]
    if mode == "descriptor_first":
        best = min(ok, key=lambda i: (rows[i]["replay"]["final_desc"] != BD.label(tdesc), i not in on_t,
                                      rows[i]["replay"]["rms"]))
    else:
        best = min(on_t or ok, key=lambda i: rows[i]["replay"]["rms"])
    ch = rows[best]
    U = cands[best]["U"]
    cand_npz = gdir / f"{stem}_cand.npz"
    np.savez_compressed(cand_npz, U_init=U, waypoints=cands[best]["waypoints"])
    fine_snaps = ch["replay"]["snap_steps"]
    last_snap = max(fine_snaps) if fine_snaps else (ch["coarse_snap_step"] if ch["coarse_snap_step"] >= 0 else None)
    # snap: freeze the increments up to the last snap (the default); last_change: up to the last
    # step at which the replay's descriptor changes
    anchor = {"snap": last_snap, "last_change": ch["replay"]["last_change"],
              "last_change_sides": ch["replay"]["last_change_sides"]}[a.freeze_rule]
    freeze = None if anchor is None or a.no_freeze else int(anchor) + 1
    if freeze is not None and freeze >= M:
        freeze = M - 1
    rec["chosen"] = {"index": best, "on_target_sides": best in on_t, "freeze_before": freeze,
                     "last_snap_step": last_snap, "last_change": ch["replay"]["last_change"],
                     "last_change_sides": ch["replay"]["last_change_sides"],
                     "replay_rms": ch["replay"]["rms"], "replay_final": ch["replay"]["final_desc"],
                     "coarse_final": ch["coarse_desc_seq"][-1],
                     "has_target_desc": ch["replay"]["final_desc"] == BD.label(tdesc),
                     "has_target_desc_coarse": ch["coarse_desc_seq"][-1] == BD.label(tdesc),
                     "cand_npz": str(cand_npz)}
    budget = BUDGET - n_replays
    tag = f"_{a.rule}{a.tag}"
    common = ["--config", str(a.config), "--out", str(gdir), "--target", a.target, "--init-U", str(cand_npz)]
    if a.refiner == "state_lbfgs":
        cmd = S_cmd("train") + ["--batch-output", *common, "--seed", str(a.seed), "--param", "rates",
                                "--grad-method", "state", "--optimizer", "lbfgs", "--track-branch",
                                "--max-rollouts", str(budget), "--tag", tag]
        if freeze is not None:
            cmd += ["--freeze-before", str(freeze)]
        if a.lbfgs_workspace:
            cmd += ["--workspace", a.lbfgs_workspace]
        if a.workspace_hull:
            cmd += ["--workspace-hull"]
        if a.margin_schur:
            cmd += ["--margin-schur"]
        if a.kappa_min is not None:
            kmin = 0.5 * ch["replay"]["kappa_min"] if a.kappa_min == "auto" else float(a.kappa_min)
            cmd += ["--kappa-min", repr(kmin)]
            rec["chosen"]["kappa_min_rule"] = kmin
        name = f"{a.target}_rates_state_lbfgs{tag}_s{a.seed}"
    else:
        cmd = S_cmd("greedy") + [*common, "--seed", str(a.seed), "--cap", str(a.greedy_cap), "--tag", tag]
        if a.enforce_workspace:
            cmd += ["--enforce-workspace"]
        if a.workspace_hull:
            cmd += ["--workspace-hull"]
        if a.margin_schur:
            cmd += ["--margin-schur"]
        name = f"{a.target}_greedy_state_greedy{tag}_s{a.seed}"
    rec["local"] = {"command": cmd, "name": name, "budget": budget}
    print(f"[{stem}] {n_replays} candidates, best replay {ch['replay']['rms'] * 1e3:.2f} mm "
          f"({ch['replay']['desc_seq']}, coarse {ch['coarse_desc_seq']}), freeze before {freeze}; "
          f"refining with {a.refiner}", flush=True)
    t1 = time.time()
    proc = subprocess.run(cmd, cwd=_ROOT)
    rec["local"].update(exit=proc.returncode, wall=time.time() - t1)
    loc = gdir / f"{name}.json"
    if loc.is_file():
        rec["local"]["summary"] = str(loc)
    else:
        rec["status"] = "local_failed"
    rpath.write_text(json.dumps(rec, indent=1, default=S._json_default))


def S_cmd(sub):
    return [sys.executable, str(_ROOT / "scripts" / "train_shape.py"), sub]


def main():
    cmds = ("build", "refine")
    argv = sys.argv[1:]
    cmd = argv.pop(0) if argv and argv[0] in cmds else None
    if cmd is None:
        raise SystemExit(f"usage: train_global.py {{{','.join(cmds)}}} ...")
    ap = argparse.ArgumentParser(description=f"exp4 global stage ({cmd})")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rule", choices=BR.RULES, required=True)
    ap.add_argument("--seed", type=int, default=0)
    if cmd == "build":
        ap.add_argument("--start", required=True, help="name of the start (roadmap file name)")
        ap.add_argument("--select-desc", dest="select_desc", choices=("full", "sides"), default="full",
                        help="aware rules: select by the full descriptor or the peg sides (file suffix _sides)")
        ap.add_argument("--nv", type=int, default=COARSE_NV)
        ap.add_argument("--max-extends", dest="max_extends", type=int, default=BR.RoadmapParams.max_extends)
        ap.add_argument("--max-steps", dest="max_steps", type=int, default=BR.RoadmapParams.max_steps)
        ap.add_argument("--log-every", dest="log_every", type=int, default=50)
    else:
        ap.add_argument("--target", required=True)
        ap.add_argument("--scene", required=True)
        ap.add_argument("--roadmap", required=True)
        ap.add_argument("--refiner", choices=("state_lbfgs", "greedy"), required=True)
        ap.add_argument("--n-candidates", dest="n_candidates", type=int, default=5)
        ap.add_argument("--kappa-min", dest="kappa_min", default=None,
                        help="'auto' (half the candidate's smallest margin) or a value; default off")
        ap.add_argument("--no-freeze", dest="no_freeze", action="store_true")
        ap.add_argument("--freeze-rule", dest="freeze_rule", choices=("snap", "last_change", "last_change_sides"),
                        default="snap",
                        help="freeze the increments up to the last snap of the replay (default), the last "
                             "change of its descriptor, or the last change of its peg sides")
        ap.add_argument("--query", choices=("sides_first", "loss_only", "descriptor_first"), default=None,
                        help="candidate ranking (default sides_first; --loss-only = loss_only)")
        ap.add_argument("--enforce-workspace", dest="enforce_workspace", action="store_true",
                        help="greedy: reject trials outside the workspace box (widened to the start pose)")
        ap.add_argument("--lbfgs-workspace", dest="lbfgs_workspace", choices=("record", "reject"), default=None,
                        help="train.workspace of the L-BFGS refinement (default: the config's)")
        ap.add_argument("--workspace-hull", dest="workspace_hull", action="store_true",
                        help="widen the workspace box to the start pose and the candidate's commands")
        ap.add_argument("--margin-schur", dest="margin_schur", action="store_true",
                        help="record the fold margin (Schur complement on the positions) in replays and runs")
        ap.add_argument("--loss-only", dest="loss_only", action="store_true",
                        help="rank candidates by loss alone (no preference for the target's peg sides)")
        ap.add_argument("--greedy-cap", dest="greedy_cap", type=float, default=0.005)
        ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    (cmd_build if cmd == "build" else cmd_refine)(a)


if __name__ == "__main__":
    main()
