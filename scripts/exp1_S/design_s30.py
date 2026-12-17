"""Design the 30 cm shape scenes S1 / S2 (experiment 1 on the rod and pegs of experiment 2 v3).

    python scripts/exp1_S/design_s30.py search --scene S1|S2 --out DIR [--n 240] [--workers 12]
    python scripts/exp1_S/design_s30.py report --out DIR [--top 4]
    python scripts/exp1_S/design_s30.py freeze --target-from DIR/S2/c191 [--prepared runs/exp1_S/prepared_s30]

The scenes of runs/exp1_S/prepared (rod 0.5 m, TPU 8 mm, pegs r = 20 mm) scaled by 0.6 about the
left clamp (0, 0.25) in x-z, with the 2 mm cord (materials.cord_2mm, L = 0.30 m, nv = 31) and the
pegs of experiment 2 v3 (r = 15 mm, k_c = 7.86e7 EI / L^4, smoothing 5e-5); M = 100.  The
gripper starts at y = 0 and its designed motion moves it by |dy| <= 1.5 cm (the workspace box of
training is y in +-1.5 cm); free nodes and the gripper's angles are not restricted.

  S1  start clear of both pegs (>= 5 mm), a straight move of the gripper (du) pressing the rod
      onto both pegs, no snap.
  S2  the old S2 via points (threading between the pegs from below) scaled (positions x 0.6,
      dy clipped to +-1.5 cm), snap admitted; the search perturbs them.

Each candidate is a config (task.shape_targets with du or via) checked by ``train_shape.py
targets`` -- the paper's target criteria (Appendix C) -- and then measured: the smallest
eigenvalue of the free Hessian along the designed motion (S1: the stability-penalty onset is
0.6 of it), the final shape's, the descents (slips / snaps) and the gripper's y excursion.
Writes DIR/<scene>/candidates.json and, with ``report``, DIR/report.md and figures.

``freeze``: the chosen design's terminal shape becomes the target S1 and S2 share
(configs/task_shape_S30_frozen.json; configs/task_shape_S{1,2}_30cm.yaml use it), and the
prepared directory of the paper batch (scripts/exp1_S/run_exp1_s30.sh) is made from them: the
configs, both targets (``train_shape.py targets``: every criterion met, the same shape), the five
initializations of each scene (prepare_exp1_inits.py; S2 threaded, as in the batches v1 and v2) and
design.md with the numbers of the designed motions.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
import os
from pathlib import Path
import subprocess
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")           # BLAS threads in forked workers spin (the S2 search hung for hours)

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "exp1_S")]
PREPARED = ROOT / "runs" / "exp1_S" / "prepared" / "config"
SCALE = 0.6                                  # 0.30 / 0.50
CLAMP = np.array([0.0, 0.25])                # left clamp (x, z), the centre of the scaling
Y_MAX = 0.015                                # [m] the gripper's |dy| (start at y = 0)
S1_STARTS = [(0.28, 0.24, 1.0), (0.28, 0.24, 1.2), (0.28, 0.24, 1.4), (0.28, 0.26, 1.4), (0.29, 0.22, -0.6),
             (0.29, 0.22, -0.4), (0.29, 0.22, -0.2), (0.29, 0.22, 0.0), (0.29, 0.22, 0.2), (0.29, 0.22, 0.4),
             (0.29, 0.22, 0.6), (0.29, 0.22, 0.8), (0.29, 0.24, 0.4), (0.29, 0.24, 0.6), (0.29, 0.24, 0.8),
             (0.29, 0.24, 1.0), (0.29, 0.24, 1.2), (0.29, 0.24, 1.4), (0.29, 0.26, 0.8), (0.29, 0.26, 1.0),
             (0.29, 0.26, 1.2), (0.29, 0.26, 1.4), (0.29, 0.28, 1.0), (0.29, 0.28, 1.2), (0.29, 0.28, 1.4)]
PEG_B_X = 0.155                              # [m] peg B moved left from the scaled 0.204: the S wraps it
                                             #   with slack instead of the rod pulled over it


def scaled_xz(xz):
    return (CLAMP + SCALE * (np.asarray(xz, dtype=float) - CLAMP)).tolist()


def scaled_pose(u):
    x, z = scaled_xz([u[0], u[2]])
    return [x, 0.0, z, *[float(a) for a in u[3:]]]


def old(scene):
    name = {"S1": "task_shape_pegs_3d.yaml", "S2": "task_shape_weave_3d.yaml"}[scene]
    return yaml.safe_load((PREPARED / name).read_text())


def base_config(scene, u_right):
    """The 30 cm scene with the gripper starting at ``u_right`` (no target yet)."""
    o = old(scene)
    return {
        "rod": {"material": "cord_2mm", "nv": 31, "dt": 0.01, "total_time": 1.0, "rod_length": 0.30,
                "max_newton_iter": 200, "gravity": [0.0, 0.0, -9.81]},
        "start": {"u_left": [float(v) for v in o["start"]["u_left"]], "u_right": [float(v) for v in u_right]},
        "peg": {"enabled": True, "center_xz": scaled_xz(o["peg"]["center_xz"]), "center_y": 0.0,
                "half_length_y": 0.18, "radius": 0.015, "k_contact": 7.6214e5, "model": "smooth",
                "smoothing": 5.0e-5, "samples_per_edge": 4,
                "extra": [{"center_xz": [PEG_B_X, scaled_xz(o["peg"]["extra"][0]["center_xz"])[1]],
                           "center_y": 0.0}]},
        "workspace": {"enabled": True, "position_min_3d": [0.04, -Y_MAX, 0.10],
                      "position_max_3d": [0.30, Y_MAX, 0.385],
                      "orientation_limits_3d": [[-1.3, 1.3], [-1.3, 1.3], [-1.3, 1.3]]},
        "newton": {"continuation": True, "max_substeps": 64, "stability_check": True, "snap_rule": True,
                   "predictor": "tangent", "max_node_step": 0.01, "snap_kick": 5.0e-4},
        "train": {"solve_rms": 2.5e-3, "max_penetration": 2.5e-4, "workspace": "record"},
        "task": {"target_criteria": {"start_clearance": 0.005, "free_fraction": 0.30, "max_penetration": 2.5e-4,
                                     "e_fit_ratio": 0.4, "max_bend_strain": None},
                 "shape_targets": {}},
    }


def old_s2_via():
    """The old S2 via points, positions x SCALE, dy clipped to +-Y_MAX."""
    out = []
    for lam, dx, dy, dz, dth, dph, dyaw in old("S2")["task"]["shape_targets"]["S2"]["via"]:
        out.append([lam, SCALE * dx, float(np.clip(SCALE * dy, -Y_MAX, Y_MAX)), SCALE * dz, dth, dph, dyaw])
    return out


def candidate(scene, rng, i):
    """Candidate ``i``: ``(config, spec summary)``; candidate 0 is the scaled old scene itself."""
    if scene == "S1":
        # the start: the old S1's topology (peg A above the rod, B below it), clear of both (>= 5 mm). A grid
        # of sagged free equilibria (x 0.16..0.29, z 0.18..0.36, phi -0.6..1.4; theta = yaw = 0) has such
        # starts only with the rod nearly straight (x 0.28..0.29): the slack comes from the move, which
        # ends the gripper near (0.21..0.25, 0.25..0.29) so that the target is a curved S
        x, z, ph = S1_STARTS[rng.integers(len(S1_STARTS))]
        u = [x, 0.0, z, 0.0, ph, 0.0]
        du = [rng.uniform(0.21, 0.25) - x, rng.uniform(-Y_MAX, Y_MAX), rng.uniform(0.25, 0.29) - z,
              rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)]
        cfg = base_config("S1", u)
        cfg["task"]["shape_targets"] = {"S1": {
            "du": [float(v) for v in du], "description": "straight move pressing the rod onto both pegs",
            "allow_snap": False, "contact_fraction": 0.5, "touch": [0, 1], "start_policy": "clear",
            "sagged_start": True}}
        return cfg, {"u_right": u, "du": du}
    u = scaled_pose(old("S2")["start"]["u_right"])
    via = old_s2_via()
    # the gripper climbs between the pegs (old x 0.168 next to the old B at 0.204): shifted with B, the
    # rows before and after the climb by half of it
    shift = PEG_B_X - scaled_xz(old("S2")["peg"]["extra"][0]["center_xz"])[0]
    for row, f in zip(via, (0.0, 0.5, 1.0, 1.0, 0.5, 0.0)):
        row[1] += f * shift
    via[-1][1], via[-1][3] = 0.232 - u[0], 0.274 - u[2]     # the end with slack (the c023 S, chord 0.78 L)
    if i > 0:
        for row in via:
            row[1] += rng.normal(0, 0.008)
            row[2] = float(np.clip(row[2] + rng.normal(0, 0.004), -Y_MAX, Y_MAX))
            row[3] += rng.normal(0, 0.008)
            for c in (4, 5, 6):
                row[c] += rng.normal(0, 0.08)
        # the end with slack: gripper near (0.21..0.25, 0.25..0.29) instead of the old (0.261, 0.250)
        via[-1][1] = rng.uniform(0.21, 0.25) - u[0]
        via[-1][3] = rng.uniform(0.25, 0.29) - u[2]
    cfg = base_config("S2", u)
    cfg["task"]["shape_targets"] = {"S2": {
        "via": [[float(v) for v in row] for row in via], "description": "thread between both pegs from below",
        "allow_snap": True, "contact_fraction": 0.5, "touch": [0, 1], "start_policy": "clear",
        "sagged_start": True}}
    return cfg, {"u_right": u, "via": via}


def measure(cfg_path, scene):
    """Eigenvalues, descents and the gripper's y along the designed motion."""
    import train_shape as TS
    import traj_opt as T
    cfg = TS.experiment_config(cfg_path)
    env, cp = TS.make_env(cfg)
    u0 = TS.initial_control(cfg)
    spec = TS.target_paths(cfg)[scene][1]
    U = TS.designed_commands(u0, spec, env.Nsteps)
    fi = env.free_index
    lam, descents = [], []

    def on_step(k, info, u):
        J = info["J"][np.ix_(fi, fi)]
        lam.append(float(np.linalg.eigvalsh(0.5 * (J + J.T))[0]))
        for s in (info.get("snaps") or []):
            descents.append({"step": k + 1, "kind": s.get("kind"), "energy_drop": s.get("energy_drop"),
                             "mid_jump": s.get("mid_jump")})
    res = T.rollout(env, cp, U, keep_J="none", record=False, reject_snap=False, on_step=on_step)
    lam = np.asarray(lam)
    k = int(np.argmin(lam)) if lam.size else None
    return {"ok": res["ok"], "min_eig": float(lam.min()) if lam.size else None, "min_eig_step": None if k is None else k + 1,
            "final_eig": float(lam[-1]) if lam.size else None, "eig": lam.tolist(), "descents": descents,
            "snaps": res["snaps"], "gripper_max_abs_dy": float(np.abs(U[:, len(u0) // 2 + 1] - u0[len(u0) // 2 + 1]).max())}


def run_one(job):
    scene, out, i, seed = job
    rng = np.random.default_rng(seed * 100003 + i)
    cfg, summ = candidate(scene, rng, i)
    d = Path(out) / scene / f"c{i:03d}"
    d.mkdir(parents=True, exist_ok=True)
    cfg_path = d / "config.yaml"
    text = yaml.safe_dump(cfg, sort_keys=False)
    done = (d / "targets" / f"{scene}.json").exists() and cfg_path.exists() and cfg_path.read_text() == text
    if not done:                             # a rerun keeps the targets of an unchanged candidate
        cfg_path.write_text(text)
        p = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_shape.py"), "targets", "--config",
                            str(cfg_path), "--out", str(d)], cwd=ROOT, capture_output=True, text=True)
        (d / "targets.log").write_text(p.stdout + p.stderr)
    log = (d / "targets.log").read_text() if (d / "targets.log").exists() else ""
    rec = {}
    try:
        rec = json.loads((d / "targets" / f"{scene}.json").read_text())
    except (OSError, ValueError):
        return {"i": i, "ok": False, "error": log[-400:], **summ}
    row = {"i": i, "ok": True, "criteria_ok": rec["criteria_ok"],
           "failed": [k for k, v in rec["criteria"].items() if not v], **summ,
           **{k: rec.get(k) for k in ("onset_step", "final_force", "max_penetration", "rms_free_vs_target",
                                      "rms_straight_vs_target", "rms_start_vs_target", "snap_steps",
                                      "min_self_clearance", "max_bend_strain", "start_clearance")},
           "contact_steps": rec["criteria_values"].get("min_contact_steps", {}).get("value"),
           "chord": float(np.hypot(rec["u_final"][6] - CLAMP[0], rec["u_final"][8] - CLAMP[1]))}
    if rec["criteria_ok"]:
        row.update(measure(cfg_path, scene))
    return row


def cmd_search(args):
    out = Path(args.out)
    (out / args.scene).mkdir(parents=True, exist_ok=True)
    jobs = [(args.scene, str(out), i, args.seed) for i in range(args.n)]
    with Pool(args.workers) as pool:
        rows = pool.map(run_one, jobs)
    (out / args.scene / "candidates.json").write_text(json.dumps(rows, indent=1, default=float))
    good = [r for r in rows if r.get("criteria_ok")]
    print(f"{args.scene}: {len(good)}/{len(rows)} candidates meet every criterion")


def score(r, scene):
    """Higher is better: the pegs matter (no-peg error), contact long enough, gentle forces, margin."""
    s = min(r["rms_free_vs_target"] or 0, 0.04) * 100 + min(r["min_eig"] or 0, 2e-5) * 5e4
    s += min(max(0.26 - r["chord"], 0.0), 0.05) * 60   # slack: a curved S, not the rod pulled straight
    if scene == "S1":
        s += 0.5 * min(r["rms_start_vs_target"] or 0, 0.05) * 20
    return s


def cmd_report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    out = Path(args.out)
    md = ["# 30 cm shape scenes: design candidates", ""]
    for scene in ("S1", "S2"):
        f = out / scene / "candidates.json"
        if not f.is_file():
            continue
        rows = json.loads(f.read_text())
        good = sorted([r for r in rows if r.get("criteria_ok") and r.get("ok")], key=lambda r: -score(r, scene))
        fails = {}
        for r in rows:
            for k in r.get("failed", []):
                fails[k] = fails.get(k, 0) + 1
        md += [f"## {scene}: {len(good)} / {len(rows)} candidates meet every criterion", "",
               f"Most common failures: {dict(sorted(fails.items(), key=lambda kv: -kv[1])[:6])}", ""]
        groups = [("", good)]
        if scene == "S2":                    # the old S2 crosses a fold (a snap at step 87 of 100)
            snapping = [r for r in good if r["snaps"]]
            groups = [(f"### with a snap, as the old S2 ({len(snapping)})", snapping),
                      (f"### without a snap ({len(good) - len(snapping)})", [r for r in good if not r["snaps"]])]
        for title, group in groups:
            md += [title, ""] if title else []
            md += _report_group(out, scene, group[:args.top], plt, Circle)
    (out / "report.md").write_text("\n".join(md) + "\n")
    print(f"report: {out / 'report.md'}")


def _report_group(out, scene, rows, plt, Circle):
    md = ["| cand | onset A/B | contact steps | F end A/B (N) | pen (mm) | no-peg err (mm) | straight-move err (mm) "
          "| start->target (mm) | min eig (step) | final eig | descents | max dy (mm) | bend (%) | chord / L |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| c{r['i']:03d} | {r['onset_step']} | {r['contact_steps']} | "
                  f"{' / '.join(f'{x:.2f}' for x in r['final_force'])} | {r['max_penetration'] * 1e3:.3f} | "
                  f"{r['rms_free_vs_target'] * 1e3:.1f} | "
                  f"{'—' if r['rms_straight_vs_target'] is None else round(r['rms_straight_vs_target'] * 1e3, 1)} | "
                  f"{r['rms_start_vs_target'] * 1e3:.1f} | {r['min_eig']:.2e} ({r['min_eig_step']}) | "
                  f"{r['final_eig']:.2e} | {len(r['descents'])} ({r['snaps']} snaps at {r['snap_steps']}) | "
                  f"{r['gripper_max_abs_dy'] * 1e3:.1f} | {r['max_bend_strain'] * 100:.1f} | {r['chord'] / 0.30:.2f} |")
    md += [""]
    for r in rows:
        d = out / scene / f"c{r['i']:03d}"
        z = np.load(d / "targets" / f"{scene}.npz")
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        pegs = [cfg["peg"]["center_xz"], cfg["peg"]["extra"][0]["center_xz"]]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
        S = z["shapes"]
        for ax, (a, b, lab) in zip(axes[:2], ((0, 2, "z"), (0, 1, "y"))):
            if lab == "z":
                for c in pegs:
                    ax.add_patch(Circle(c, cfg["peg"]["radius"], color=".75"))
            for k in range(0, len(S), 10):
                ax.plot(S[k][:, a], S[k][:, b], color=".7", lw=.6)
            ax.plot(S[-1][:, a], S[-1][:, b], "k", lw=2, label="target (end of the designed motion)")
            U = z["U_ref"][:, 6:]
            ax.plot(U[:, 0], U[:, 1 if lab == "y" else 2], "r:", lw=1.2, label="gripper path")
            ax.set(xlabel="x (m)", ylabel=f"{lab} (m)", aspect="equal")
            ax.grid(alpha=.3)
        axes[0].legend(fontsize=7)
        axes[0].set_title(f"{scene} c{r['i']:03d}: x-z (snapshots every 10 steps)")
        axes[1].set_title("x-y (free nodes may leave y = 0)")
        axes[2].semilogy(np.arange(1, len(r["eig"]) + 1), np.maximum(r["eig"], 1e-12))
        for k in r["snap_steps"] or []:
            axes[2].axvline(k + 1, color="r", ls="--", lw=.8)
            axes[0].plot(S[k][:, 0], S[k][:, 2], "b--", lw=1, label=f"before the snap (step {k})")
        axes[2].set(title="smallest eigenvalue of the free Hessian", xlabel="step")
        axes[2].grid(alpha=.3)
        fig.savefig(out / f"{scene}_c{r['i']:03d}.png", dpi=110)
        plt.close(fig)
        md.append(f"![{scene} c{r['i']:03d}]({scene}_c{r['i']:03d}.png)")
    md += [""]
    return md + [""]


FROZEN = ROOT / "configs" / "task_shape_S30_frozen.json"
SCENE_CONFIGS = {"S1": ROOT / "configs" / "task_shape_S1_30cm.yaml", "S2": ROOT / "configs" / "task_shape_S2_30cm.yaml"}


def cmd_freeze(args):
    import shutil
    src = Path(args.target_from)
    shape = np.load(src / "targets" / "S2.npz")["designed_shape"]
    if FROZEN.exists() and not np.array_equal(np.asarray(json.loads(FROZEN.read_text())["shape"]), shape):
        raise SystemExit(f"{FROZEN} holds another shape; remove it to freeze a new one")
    FROZEN.write_text(json.dumps({"regular": "design_terminal_equilibrium", "shape": shape.tolist(),
                                  "fit_params": [], "e_fit": 0.0, "e_max": 0,
                                  "source": f"design_s30.py search --scene S2 (peg B at x {PEG_B_X}), "
                                            f"candidate {src.name}: the terminal equilibrium of its "
                                            "designed motion"}, indent=1) + "\n")
    prep = Path(args.prepared)
    if prep.exists() and not args.resume:
        raise SystemExit(f"{prep} exists (--resume: keep its targets and initializations, make the missing ones)")
    (prep / "config").mkdir(parents=True, exist_ok=True)
    rel = str((prep / "config" / FROZEN.name).resolve().relative_to(ROOT))
    shutil.copy2(FROZEN, prep / "config" / FROZEN.name)
    shutil.copy2(src / "config.yaml", prep / "config" / f"design_candidate_S2_{src.name}.yaml")
    shutil.copy2(ROOT / "configs" / "default.yaml", prep / "config" / "default.yaml")
    md = ["# Experiment 1 v3 (30 cm S scenes): prepared inputs", "",
          f"Target: the terminal equilibrium of S2 design candidate {src.name} (its config: "
          f"`config/design_candidate_S2_{src.name}.yaml`; `{FROZEN.relative_to(ROOT)}`), shared by S1 and S2.",
          "S1's start and move: a straight move from a clear start of the S1 start grid to that end pose.", ""]
    shapes = {}
    for scene, cfg_src in SCENE_CONFIGS.items():
        text = cfg_src.read_text().replace(str(FROZEN.relative_to(ROOT)), rel)
        cfg_path = prep / "config" / cfg_src.name
        if cfg_path.exists() and cfg_path.read_text() != text:
            raise SystemExit(f"{cfg_path} differs from {cfg_src}")
        cfg_path.write_text(text)
        p = None if (prep / scene / "targets" / f"{scene}.json").exists() else subprocess.run([sys.executable, str(ROOT / "scripts" / "train_shape.py"), "targets", "--config",
                            str(cfg_path), "--out", str(prep / scene)], cwd=ROOT, capture_output=True, text=True)
        if p is not None:
            (prep / scene / "targets.log").write_text(p.stdout + p.stderr)
        if p is not None and p.returncode:
            raise SystemExit(f"{scene} targets failed:\n{(p.stdout + p.stderr)[-2000:]}")
        rec = json.loads((prep / scene / "targets" / f"{scene}.json").read_text())
        if not rec["criteria_ok"]:
            raise SystemExit(f"{scene}: criteria not met: {[k for k, v in rec['criteria'].items() if not v]}")
        shapes[scene] = np.load(prep / scene / "targets" / f"{scene}.npz")["shape"]
        m = measure(cfg_path, scene)
        md += [f"## {scene}", "",
               f"- designed motion vs target {rec['designed_error'] * 1e3:.2e} mm; onset A/B {rec['onset_step']}, "
               f"final force {np.round(rec['final_force'], 3).tolist()} N, max penetration "
               f"{rec['max_penetration'] * 1e3:.3f} mm, snaps {rec['snap_steps'] or 'none'}",
               f"- no-peg replay vs target {rec['rms_free_vs_target'] * 1e3:.1f} mm, straight move "
               + ("infeasible" if rec["rms_straight_vs_target"] is None
                  else f"{rec['rms_straight_vs_target'] * 1e3:.1f} mm")
               + f", start vs target {rec['rms_start_vs_target'] * 1e3:.1f} mm",
               f"- smallest free-Hessian eigenvalue {m['min_eig']:.3e} (step {m['min_eig_step']}), final "
               f"{m['final_eig']:.3e}; descents {len(m['descents'])}; gripper max |dy| "
               f"{m['gripper_max_abs_dy'] * 1e3:.1f} mm", ""]
    if not np.array_equal(shapes["S1"], shapes["S2"]):
        raise SystemExit("S1 and S2 targets differ")
    import prepare_exp1_inits as inits
    for scene in ("S1", "S2"):                 # S2 as in the paper's batches: threaded, in the band
        for seed in range(5):                  # S2: most directions flip the rod's out-of-plane bow
            if not (prep / scene / "inits" / f"{scene}_s{seed}.json").exists():
                inits.generate(prep, scene, seed, threaded=scene == "S2", attempts=20 if scene == "S1" else 60)
    for scene in ("S1", "S2"):
        md += [f"## {scene} initializations", "", "| seed | attempt | scale | RMS (mm) |", "|---|---|---|---|"]
        for seed in range(5):
            r = json.loads((prep / scene / "inits" / f"{scene}_s{seed}.json").read_text())
            md.append(f"| {seed} | {r['attempt']} | {r['scale']:g} | {r['rms'] * 1e3:.2f} |")
        md.append("")
    (prep / "design.md").write_text("\n".join(md) + "\n")
    print(f"prepared: {prep}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("search", "report", "freeze"))
    ap.add_argument("--scene", choices=("S1", "S2"))
    ap.add_argument("--out")
    ap.add_argument("--target-from", help="freeze: the design candidate directory (S2) whose end shape is the target")
    ap.add_argument("--prepared", default=str(ROOT / "runs" / "exp1_S" / "prepared_s30"))
    ap.add_argument("--resume", action="store_true", help="freeze: complete an existing prepared directory")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--top", type=int, default=4)
    args = ap.parse_args()
    {"search": cmd_search, "report": cmd_report, "freeze": cmd_freeze}[args.action](args)


if __name__ == "__main__":
    main()
