"""Generate and verify a shared set of five S1/S2 initial trajectories."""
import argparse
import json
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))   # train_shape
import train_shape as S  # noqa: E402


def topology(X, centers):
    a, b = X[:-1], X[1:]
    signs = []
    for x, z in centers:
        crossing = ((a[:, 0] - x) * (b[:, 0] - x) <= 0) & (abs(b[:, 0] - a[:, 0]) > 1e-12)
        p, q = a[crossing], b[crossing]
        h = p[:, 2] + (x - p[:, 0]) * (q[:, 2] - p[:, 2]) / (q[:, 0] - p[:, 0]) - z
        if not len(h) or ((h > 0).any() and (h < 0).any()):
            return None
        signs.append(float(np.min(h) if (h > 0).all() else np.max(h)))
    return signs


def gap(X, centers, radius):
    p, q = centers
    d = q - p
    edge = np.diff(X, axis=0)
    offset = p - X[:-1]
    det = edge[:, 0] * d[1] - edge[:, 1] * d[0]
    good = abs(det) > 1e-12
    edge, off = edge[good], offset[good]
    s = (off[:, 0]*d[1] - off[:, 1]*d[0])/det[good]
    t = (off[:, 0]*edge[:, 1] - off[:, 1]*edge[:, 0])/det[good]
    margin = radius / np.linalg.norm(d)
    return bool(((s >= 0) & (s <= 1) & (t > margin) & (t < 1 - margin)).any())


def generate(base, scene, seed):
    name = "pegs" if scene == "S1" else "weave"
    cfg = S.experiment_config(base / "config" / f"task_shape_{name}_3d.yaml")
    env, cp = S.make_env(cfg)
    env.keepout_penalty = None      # initializations reject the gripper keepout in either train.keepout mode
    u0 = S.initial_control(cfg)
    target, U_ref, _ = S.load_target(base / scene, scene, cfg, env)
    n = len(U_ref)
    nodes = S.T.free_nodes(env)
    obstacles = S.T.pegs_of(env)
    centers = np.array([[p.cx, p.cz] for p in obstacles])
    expected = [-1, 1] if scene == "S1" else [-1, -1]
    radius = obstacles[0].radius + env.R_outer
    if scene == "S2":
        U_ref = u0 + (.70 * np.arange(1, n+1)/n)[:, None]*(U_ref[-1]-u0)
    band = [.015, .025] if scene == "S1" else None
    trials = []
    def check(U):
        r = S.T.rollout(env, cp, U)
        if not r["ok"]:
            return {"ok": False, "reason": r["reason"]}, None
        X = np.array([env.positions(q) for q in r["q_list"]])
        sides = [topology(x, centers) for x in X]
        same = all(h is not None and np.array_equal(np.sign(h), expected) for h in sides)
        crosses = scene == "S2" and any(gap(x[:, [0, 2]], centers, radius) for x in X)
        # The gap test also covers interpolated accepted states for non-threading S2 inits.
        if scene == "S2" and same and not crosses:
            sweep = np.concatenate([env.positions(cp["q"])[None], X])
            crosses = any(gap(((1-t)*a+t*b)[:, [0, 2]], centers, radius)
                          for a, b in zip(sweep, sweep[1:]) for t in (.25, .50, .75))
        loss = S.T.terminal_loss(env, r["q_list"][-1], target, nodes)[0]
        rms = float(np.sqrt(loss))
        ws = S.T.workspace_violation(U, 6, S.workspace_bounds(cfg, 6))
        valid = (same and not crosses and not r["snaps"] and not r["end_contact"]
                 and r["min_self_clearance"] >= 0 and (band is None or band[0] <= rms <= band[1]))
        return dict(ok=valid, rms=rms, final_sides=sides[-1], snap_steps=r["snap_steps"],
                    gap_crossed=crosses, max_penetration=r["max_penetration"],
                    min_self_clearance=r["min_self_clearance"], workspace_violation=ws), X

    for attempt in range(20):
        unit, offsets = S.initial_commands(cfg, U_ref, seed + 1000*attempt)
        scales = (1, .7, .49, 1.5, 2, 3, .34) if band else (1, .7, .49, .34)
        for scale in scales:
            U = U_ref + scale * (unit - U_ref)
            commanded, X = check(U)
            trials.append(dict(attempt=attempt, scale=scale, **commanded))
            if not commanded["ok"]:
                continue
            param = S.T.make_parameterization("net", n, 6, hidden=int(cfg.train.get("hidden", 64)), seed=seed)
            xi, fit = param.from_piecewise_rates(S.rates_of(U, u0, 6, n))
            net_U = S.T.commands(u0, param.rates(xi), 6, 1/n)
            network, Y = check(net_U)
            if not network["ok"]:
                continue
            difference = float(np.max(np.linalg.norm(X-Y, axis=2)))
            if difference > .0001:
                continue
            dst = base / scene / "inits"
            dst.mkdir(exist_ok=True)
            path = dst / f"{scene}_s{seed}"
            np.savez_compressed(path.with_suffix(".npz"), U_init=U, U_network=net_U)
            record = dict(target=scene, seed=seed, attempt=attempt, scale=scale, rms=commanded["rms"],
                          rms_band=band, **offsets, command=commanded, network=network,
                          max_fitted_node_difference=difference, fit=fit, tried=trials)
            path.with_suffix(".json").write_text(json.dumps(record, indent=2, default=S._json_default))
            print(scene, seed, attempt, scale, commanded["rms"], network["rms"], difference, flush=True)
            return
    raise SystemExit(f"No admissible fitted initial trajectory for {scene} seed {seed}: {trials[-5:]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("scene", choices=("S1", "S2"))
    parser.add_argument("seed", type=int, choices=range(5))
    args = parser.parse_args()
    generate(args.base, args.scene, args.seed)
