"""Planar 30 cm path scenes P1 / P2 (configs/task_path_P*_planar30.yaml): comparisons, figure, table.

The designed motions, greedy and training runs are scripts/train_path.py's
(``targets``, ``greedy``, ``train``); this script adds what only these scenes
need and measures every run the same way.

    C=configs/task_path_P1_planar30.yaml
    python scripts/exp2_P/planar30.py free   --config $C --out DIR --target P1
        # the tracker on the same target WITHOUT the pegs (DIR/P1_free.npz/.json), and that
        # plan replayed with the pegs (DIR/P1_replay.npz/.json)
    python scripts/exp2_P/planar30.py figure --config $C --out DIR --target P1 \\
        --runs ours=DIR/P1_net_state_lbfgs_s0.npz greedy=DIR/P1_greedy_state_greedy_s0.npz ...
        # x-z figure: rod snapshots of the first run, the target, the mid-node and gripper paths,
        # the pegs and their buffer circles; error and contact force over lambda
    python scripts/exp2_P/planar30.py table  --config $C --out DIR --target P1 --runs label=NPZ ...
        # DIR/<target>_table.md / .json: RMS, max, contact timeline, planarity, stretch, bending
        # strain, gripper distance from the pegs and share in the buffer, L_near / L_collision, time

Every run is measured by rolling its commands out again with the pegs
(traj_opt.rollout, snaps counted, not rejected); a run file is any npz with
``U_final`` (train, greedy), ``U`` (free, replay) or ``U_ref`` (targets/<name>.npz,
the designed motion).  Contact: the normal force of a peg above 2 % of the
rod's weight.
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "scripts"))

from blas_threads import limit_blas_threads
limit_blas_threads()

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

import path_tracking as PT  # noqa: E402
import regular_targets as RT  # noqa: E402
import traj_opt as T  # noqa: E402
import tro_style as ts  # noqa: E402
import train_path as TP  # noqa: E402
from env_factory import initial_control, workspace_bounds, resolve_material  # noqa: E402
from train_shape import _json_default  # noqa: E402

CONTACT_SHARE = 0.02          # contact: force above this share of the rod's weight


def rod_weight(cfg):
    m = resolve_material(cfg)
    return m["rho_al"] * np.pi * (m["R_outer"] ** 2 - m["r_inner"] ** 2) * float(cfg.rod.rod_length) * 9.81


def report_penalty(env, cfg):
    """The keepout's two layers with the config's weights, for reporting (whatever train.keepout is)."""
    pegs = T.pegs_of(env)
    kp = cfg.train.get("keepout_penalty") or {}
    near = kp.get("near") or {}
    centers = np.array([[p.cx, p.cz] for p in pegs])
    samples = kp.get("samples", (0.0, 0.5, 1.0))
    return T.CommandPenalty({
        "collision": T.BoundaryPenalty(centers, [p.radius + env.R_outer for p in pegs], env.deltaL,
                                       float(kp.get("smoothing", 1e-3)), float(kp.get("weight", 1e3)),
                                       1.0 / env.Nsteps, samples=samples),
        "near": T.NearPenalty(centers, [p.radius for p in pegs], env.deltaL, float(near.get("radius_factor", 2.0)),
                              float(near.get("weight", 1e-5)), 1.0 / env.Nsteps, samples=samples)})


def _crosses(P, a, b):
    """Whether the x-z polyline ``P`` (n, 2) crosses the segment ``a``-``b``."""
    def orient(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))
    p, q = P[:-1], P[1:]
    return bool(np.any((orient(p, q, a) * orient(p, q, b) < 0) & (orient(a, b, p) * orient(a, b, q) < 0)))


def measure(cfg, env, cp, U, ref, peg_env=None):
    """Roll ``U`` out in ``env`` and measure it (module docstring); the gripper's distances
    from the pegs and the gap checks use ``peg_env``'s pegs (default ``env``'s), so a
    run without the pegs is measured against the same geometry.

    ``gripper_crosses_gap`` / ``rod_crosses_gap_end``: the gripper path, or the
    final rod, crosses the segment between the first two peg centers; ``side_end``:
    per peg, whether the rod's nearest node at the end is below or above its center.
    """
    peg_env = env if peg_env is None else peg_env
    pegs = T.pegs_of(peg_env)
    res = T.rollout(env, cp, U, keep_J="none", record=True, reject_snap=False)
    n = len(res["q_list"])
    S = np.array([env.positions(q) for q in res["q_list"]])
    mids = S[:, env.mid_node] if n else np.zeros((0, 3))
    err = np.linalg.norm(mids - ref[:n], axis=1)
    F = res["rec"]["force"][:n]
    on = F > CONTACT_SHARE * rod_weight(cfg)
    M = len(U)
    V = np.asarray(U)[:, U.shape[1] // 2:]
    out = {"ok": bool(res["ok"]), "reason": res["reason"], "steps": n, "rms": float(np.sqrt(np.mean(err ** 2))),
           "max": float(err.max()), "end": float(err[-1]), "snaps": int(res["snaps"]),
           "contact": [[round((int(np.flatnonzero(c)[0]) + 1) / M, 2), round((int(np.flatnonzero(c)[-1]) + 1) / M, 2)]
                       if c.any() else None for c in on.T],
           "final_force": F[-1].tolist(), "max_out_of_plane": float(res["max_out_of_plane"]),
           "max_stretch": float(res["max_stretch"]),
           "max_bend_strain": float(RT.strain_history(S, env.R_outer)["max"]) if n else np.nan,
           "max_penetration": float(res["max_penetration"]), "phi": [float(V[:, 4].min()), float(V[:, 4].max())],
           "arrays": {"S": S, "mids": mids, "err": err, "F": F, "U": np.asarray(U)}}
    if pegs:
        pen = report_penalty(peg_env, cfg)
        near = pen.terms["near"].report(V)
        X = S[-1]
        out.update(min_center_distance=near["min_center_distance"], near_fraction=near["near_fraction"],
                   loss_parts=pen.parts(V),
                   min_collision_clearance=float(np.min(np.array(near["min_center_distance"])
                                                        - np.array([p.radius + env.R_outer for p in pegs]))),
                   side_end=["below" if X[np.argmin(np.hypot(X[:, 0] - p.cx, X[:, 2] - p.cz)), 2] < p.cz else "above"
                             for p in pegs])
        if len(pegs) >= 2:
            a, b = np.array([pegs[0].cx, pegs[0].cz]), np.array([pegs[1].cx, pegs[1].cz])
            out.update(gripper_crosses_gap=_crosses(V[:, [0, 2]], a, b),
                       rod_crosses_gap_end=_crosses(X[:, [0, 2]], a, b))
    return out


def load_run(path):
    """``(U, wall time [s] or None)`` of a run file (module docstring)."""
    z = np.load(path)
    U = next(z[k] for k in ("U_final", "U", "U_ref") if k in z.files)
    js = Path(path).with_suffix(".json")
    t = None
    if js.exists():
        d = json.load(open(js))
        t = d.get("train_time", d.get("time", (d.get("tracker") or {}).get("time")))
    return U, t


def scene(args):
    cfg = TP.experiment_config(args.config)
    env, cp = TP.make_env(cfg)
    ref = np.load(Path(args.out) / "targets" / f"{args.target}.npz")["ref"]
    return cfg, env, cp, ref


def cmd_free(args):
    """The tracker on the target without the pegs, then its plan replayed with them."""
    cfg, env, cp, ref = scene(args)
    env_free, cp_free = TP.make_env(cfg, pegs=False)
    u0 = initial_control(cfg)
    to = TP.tracker_opts(cfg)
    t0 = time.time()
    tr = PT.track_reference(env_free, cp_free, u0, ref, env_free.mid_node, cap=to["max_step"], damping=to["damping"],
                            angle_scale=to["angle_scale"], alphas=to["alphas"],
                            ws_bounds=workspace_bounds(cfg, len(u0) // 2), reject_snap=True,
                            **TP.tracker_limits(to))
    t_free = time.time() - t0
    out = Path(args.out)
    U = tr["U"]
    du = U[:, len(u0) // 2:] - u0[len(u0) // 2:]
    free = {"rms": tr["rms"], "max": tr["max"], "held": tr["held"], "rejected": tr["rejected"], "time": t_free,
            "dphi": [float(du[:, 4].min()), float(du[:, 4].max())], "dx": [float(du[:, 0].min()), float(du[:, 0].max())],
            "dz": [float(du[:, 2].min()), float(du[:, 2].max())]}
    np.savez_compressed(out / f"{args.target}_free.npz", U=U, err=tr["err"], ref=ref)
    json.dump(free, open(out / f"{args.target}_free.json", "w"), indent=1, default=_json_default)
    rep = measure(cfg, env, cp, U, ref)
    arr = rep.pop("arrays")
    np.savez_compressed(out / f"{args.target}_replay.npz", U=U, err=arr["err"], ref=ref, F=arr["F"], S=arr["S"])
    json.dump(rep, open(out / f"{args.target}_replay.json", "w"), indent=1, default=_json_default)
    print(f"[{args.target}] no pegs: rms {tr['rms'] * 1e3:.3f} mm, max {tr['max'] * 1e3:.3f} mm, held {tr['held']}, "
          f"dphi {np.round(free['dphi'], 3).tolist()}, gripper dx {np.round(free['dx'], 3).tolist()}, "
          f"dz {np.round(free['dz'], 3).tolist()} ({t_free:.0f}s)\n"
          f"[{args.target}] replayed with the pegs: rms {rep['rms'] * 1e3:.2f} mm, max {rep['max'] * 1e3:.2f} mm, "
          f"snaps {rep['snaps']}, {'ok' if rep['ok'] else rep['reason']}", flush=True)


def parse_runs(items):
    """``label=npz`` items as ``(label, path)``; a missing file is skipped with a note."""
    out = []
    for it in items:
        label, path = it.split("=", 1)
        if Path(path).exists():
            out.append((label, path))
        else:
            print(f"  (skipped {label}: no {path})")
    return out


def cmd_table(args):
    cfg, env, cp, ref = scene(args)
    rows = []
    for label, path in parse_runs(args.runs):
        U, t = load_run(path)
        m = measure(cfg, env, cp, U, ref)
        m.pop("arrays")
        rows.append({"label": label, "file": str(path), "time": t, **m})
        print(f"  {label}: rms {m['rms'] * 1e3:.3f} mm", flush=True)
    out = Path(args.out)
    json.dump(rows, open(out / f"{args.target}_table.json", "w"), indent=1, default=_json_default)
    mm = lambda v: "-" if v is None else f"{v * 1e3:.2f}"  # noqa: E731
    head = ("| run | RMS (mm) | max (mm) | contact A / B (lambda) | F end (N) | snaps | max abs y (mm) | "
            "stretch (%) | bend (%) | gripper-peg (mm) | in buffer | L_near | L_coll | time (s) |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        cont = " / ".join("-" if c is None else f"{c[0]:.2f}-{c[1]:.2f}" for c in r["contact"])
        lines.append(
            f"| {r['label']} | {r['rms'] * 1e3:.3f} | {r['max'] * 1e3:.3f} | {cont} | "
            f"{' / '.join(f'{f:.2f}' for f in r['final_force'])} | {r['snaps']} | {mm(r['max_out_of_plane'])} | "
            f"{r['max_stretch'] * 100:.3f} | {r['max_bend_strain'] * 100:.1f} | "
            f"{' / '.join(f'{d * 1e3:.0f}' for d in r['min_center_distance'])} | "
            f"{' / '.join(f'{f:.2f}' for f in r['near_fraction'])} | {r['loss_parts']['near']:.2e} | "
            f"{r['loss_parts']['collision']:.2e} | {'-' if r['time'] is None else round(r['time'])} |")
    txt = "\n".join(lines)
    (out / f"{args.target}_table.md").write_text(txt + "\n")
    print(txt)


def cmd_figure(args):
    cfg, env, cp, ref = scene(args)
    data = [(label, measure(cfg, env, cp, load_run(path)[0], ref)) for label, path in parse_runs(args.runs)]
    draw(cfg, env, cp, ref, data, Path(args.out) / f"{args.target}_planar30", f"{args.target}: x-z plane",
         args.snapshots)


def draw(cfg, env, cp, ref, data, stem, title, snapshots=4):
    """The x-z figure of a scene (TRO style): (a) the pegs and their buffer circles, the
    target, the start rod, rod snapshots and the final rod of the first run, every run's
    mid-node path (solid) and gripper path (dotted); (b) the mid-node error and (c) each
    peg's contact force over lambda.  ``data``: ``(label, measure(...))`` pairs."""
    pegs = T.pegs_of(env)
    f_near = float(((cfg.train.get("keepout_penalty") or {}).get("near") or {}).get("radius_factor", 2.0))
    X0 = env.positions(cp["q"])
    lam = np.arange(1, len(ref) + 1) / len(ref)
    colors = [ts.VERMILION, ts.GREEN, ts.PURPLE, ts.ORANGE, ts.SKY]       # blue is the final rod's
    dashes = ("-", (0, (4, 2)), ":")
    with ts.style():
        fig = plt.figure(figsize=(ts.DBL_W, 3.0))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], hspace=0.55, wspace=0.28)
        ax = fig.add_subplot(gs[:, 0])
        for p in pegs:
            ax.add_patch(Circle((p.cx, p.cz), p.radius, facecolor=ts.OBSTACLE, edgecolor=ts.GRAY, linewidth=0.5))
            ax.add_patch(Circle((p.cx, p.cz), f_near * p.radius, fill=False, **ts.ROLE["workspace"]))
        a0 = data[0][1]["arrays"]
        n = len(a0["S"])
        ax.plot(X0[:, 0], X0[:, 2], **ts.ROLE["rod_init"], label="Start rod")
        idx = np.linspace(0, n - 1, snapshots + 2).round().astype(int)[1:-1]
        for c, k in zip(ts.snapshot_colors(len(idx)), idx):
            ax.plot(a0["S"][k, :, 0], a0["S"][k, :, 2], color=c, linewidth=0.8)
        ax.plot(a0["S"][-1, :, 0], a0["S"][-1, :, 2], **ts.ROLE["rod"], label=f"Final rod, {data[0][0]}")
        ax.plot(ref[:, 0], ref[:, 2], **ts.ROLE["reference"], label="Target")
        for (label, m), c in zip(data, colors):
            A = m["arrays"]
            ax.plot(A["mids"][:, 0], A["mids"][:, 2], color=c, linewidth=1.0, label=f"Mid node, {label}")
            ax.plot(A["U"][:, -6], A["U"][:, -4], color=c, linestyle=(0, (1, 1.2)), linewidth=0.9)
        ax.plot([], [], color=ts.GRAY, linestyle=(0, (1, 1.2)), linewidth=0.9, label="Gripper (dotted)")
        ax.plot(*X0[env.mid_node, [0, 2]], **ts.ROLE["start"])
        ax.plot(*ref[-1, [0, 2]], **ts.ROLE["goal"])
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x$ (m)")
        ax.set_ylabel(r"$z$ (m)")
        ts.style_2d(ax, nticks=5)
        ts.panel_title(ax, "(a)", title)
        ax.legend(loc="best", fontsize=ts.FS_TICK, frameon=False)
        ae = fig.add_subplot(gs[0, 1])
        for (label, m), c in zip(data, colors):
            e = m["arrays"]["err"]
            ae.plot(lam[:len(e)], np.maximum(e, 1e-6) * 1e3, color=c, linewidth=1.0, label=label)
        ae.set_yscale("log")
        ae.set_ylabel("Mid-node error (mm)")
        ts.style_2d(ae)
        ts.panel_title(ae, "(b)")
        ae.legend(loc="best", fontsize=ts.FS_TICK, frameon=False)
        af = fig.add_subplot(gs[1, 1], sharex=ae)
        for (label, m), c in zip(data, colors):
            F = m["arrays"]["F"]
            for j, ls in zip(range(F.shape[1]), dashes):
                af.plot(lam[:len(F)], F[:, j], color=c, linestyle=ls, linewidth=1.0)
        for j, ls in zip(range(len(pegs)), dashes):
            af.plot([], [], color=ts.GRAY, linestyle=ls, linewidth=1.0, label=f"Peg {'ABC'[j]}")
        af.axhline(CONTACT_SHARE * rod_weight(cfg), color=ts.LIGHT_GRAY, linewidth=0.5)
        af.set_xlabel(r"$\lambda$")
        af.set_ylabel("Contact force (N)")
        ts.style_2d(af)
        ts.panel_title(af, "(c)")
        af.legend(loc="best", fontsize=ts.FS_TICK, frameon=False)
        ts.save(fig, str(stem), width=ts.DBL_W)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="planar 30 cm path scenes")
    ap.add_argument("cmd", choices=("free", "figure", "table"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--runs", nargs="+", default=[], help="label=npz, the first is drawn with its rod")
    ap.add_argument("--snapshots", type=int, default=4)
    args = ap.parse_args()
    {"free": cmd_free, "figure": cmd_figure, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    main()
