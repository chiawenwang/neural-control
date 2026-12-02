"""Scan the S2 gap approach and prepare new initializations without training."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))   # train_shape
import prepare_exp1_inits as init  # noqa: E402
import train_shape as S  # noqa: E402


def distance_to_segment(points, center):
    a, b = points[:-1], points[1:]
    edge = b-a
    t = np.clip(np.sum((center-a)*edge, axis=1) / np.maximum(np.sum(edge**2, axis=1), 1e-25), 0, 1)
    return float(np.linalg.norm(a+t[:, None]*edge-center, axis=1).min())


def main(source, dest):
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source / "config", dest / "config")
    shutil.copytree(source / "S2/targets", dest / "S2/targets")
    stage = dest / "S2/inits"
    stage.mkdir()
    cfg = S.experiment_config(dest / "config/task_shape_weave_3d.yaml")
    env, cp = S.make_env(cfg)
    u0 = S.initial_control(cfg)
    target, p1, _ = S.load_target(dest / "S2", "S2", cfg, env)
    M = len(p1)
    if M != 100:
        raise ValueError("Expected a 100-step S2 design")
    p0 = u0 + (.7 * np.arange(1, M+1)/M)[:, None]*(p1[-1]-u0)
    delta = p1-p0
    nodes = S.T.free_nodes(env)
    pegs = S.T.pegs_of(env)
    P = np.array([[p.cx, p.cz] for p in pegs])
    radius = pegs[0].radius + env.R_outer
    center = P.mean(axis=0)
    x0 = env.positions(cp["q"]).copy()
    ws = S.workspace_bounds(cfg, 6)

    def rollout(U):
        r = S.T.rollout(env, cp, U)
        X = np.array([env.positions(q) for q in r["q_list"]]).reshape(-1, env.nv, 3)
        sweep = np.concatenate([x0[None], X])
        gap_step = next((i for i, x in enumerate(sweep) if init.gap(x[:, [0, 2]], P, radius)), None)
        interp_gap = next((i for i, (a, b) in enumerate(zip(sweep, sweep[1:]), 1)
                           if any(init.gap(((1-t)*a+t*b)[:, [0, 2]], P, radius)
                                  for t in (.25, .5, .75))), None)
        r_end = S.T.terminal_loss(env, r["q_list"][-1], target, nodes)[0] if r["ok"] else None
        end = init.topology(X[-1], P) if r["ok"] else None
        record = dict(ok=bool(r["ok"] and not r["end_contact"] and r["min_self_clearance"] >= 0),
                      reason=r["reason"], steps=len(X), final_sides=end,
                      first_gap_step=gap_step, first_interpolated_gap_step=interp_gap,
                      crossed_gap=gap_step is not None or interp_gap is not None,
                      min_gap_axis_distance=min(distance_to_segment(x[:, [0, 2]], center) for x in sweep),
                      snap_steps=[i+1 for i in r["snap_steps"]],
                      max_penetration=r["max_penetration"], end_contact=r["end_contact"],
                      min_self_clearance=r["min_self_clearance"], loss=r_end,
                      rms=float(np.sqrt(r_end)) if r_end is not None else None,
                      workspace_violation=S.T.workspace_violation(U, 6, ws))
        return record, X

    scan = []
    rows = []
    for i in range(21):
        alpha = i / 20
        r, X = rollout(p0 + alpha*delta)
        rows.append((r, X))
        scan.append(dict(alpha=alpha, **r))
        print(json.dumps(scan[-1]), flush=True)
    crossings = [i for i, r in enumerate(scan) if r["crossed_gap"]]
    if not crossings:
        raise SystemExit("No grid point intersects the gap")
    i_star = crossings[0]
    prior = [i for i in range(i_star-1, -1, -1) if scan[i]["ok"]]
    if not prior:
        raise SystemExit("No feasible grid point precedes first crossing")
    i_base = prior[0]
    base = p0 + (i_base/20)*delta
    alpha = i_base/20
    h = 1e-4
    values = [(offset, rollout(base + offset*h*delta)[0]) for offset in (-1, 1)]
    nearby_same = all(v["ok"] and v["crossed_gap"] == scan[i_base]["crossed_gap"]
                      and v["snap_steps"] == scan[i_base]["snap_steps"]
                      and v["final_sides"] is not None and scan[i_base]["final_sides"] is not None
                      and np.array_equal(np.sign(v["final_sides"]), np.sign(scan[i_base]["final_sides"]))
                      for _, v in values)
    derivative = (values[1][1]["loss"] - values[0][1]["loss"])/(2*h) if nearby_same else None
    out = dest / "figures"
    out.mkdir()
    (dest / "gap_scan.json").write_text(json.dumps(dict(scan=scan, alpha_star=i_star/20, alpha_base=alpha,
         alpha_derivative=derivative, diagnostic=dict(step=h, samples=values, same_branch=nearby_same)), indent=2))
    np.savez_compressed(dest / "S2_gap_paths.npz", P0=p0, P1=p1, base=base)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot([r["alpha"] for r in scan], [1000*r["rms"] if r["rms"] is not None else np.nan for r in scan], "o-")
    ax.axvline(i_star/20, color="C3", ls="--", label=f"First gap crossing: {i_star/20:g}")
    ax.axvline(alpha, color="C2", ls=":", label=f"Initialization base: {alpha:g}")
    ax.set(xlabel=r"$\alpha$", ylabel="Terminal RMS (mm)")
    ax.legend()
    fig.savefig(out / "S2_alpha_scan.png", dpi=160)
    plt.close(fig)

    def accepted(r):
        return (r["ok"] and not r["crossed_gap"] and r["final_sides"] is not None
                and all(v < 0 for v in r["final_sides"]))

    for seed in range(5):
        tried = []
        for attempt in range(20):
            unit, offsets = S.initial_commands(cfg, base, seed + 1000*attempt)
            for scale in (1, .7, .49, 1.5, 2, 3, .34):
                U = base + scale*(unit-base)
                command, X = rollout(U)
                trial = dict(attempt=attempt, scale=scale, command=command)
                tried.append(trial)
                if not accepted(command):
                    continue
                param = S.T.make_parameterization("net", M, 6, hidden=int(cfg.train.get("hidden", 64)), seed=seed)
                xi, fit = param.from_piecewise_rates(S.rates_of(U, u0, 6, M))
                U_net = S.T.commands(u0, param.rates(xi), 6, 1/M)
                fitted, Y = rollout(U_net)
                trial["network"] = fitted
                if not accepted(fitted) or fitted["snap_steps"] != command["snap_steps"]:
                    continue
                diff = float(np.linalg.norm(X-Y, axis=2).max())
                if diff > .0001:
                    continue
                record = dict(target="S2", seed=seed, attempt=attempt, scale=scale, alpha_base=alpha,
                              rms=command["rms"], rms_band=None, **offsets, command=command, network=fitted,
                              max_fitted_node_difference=diff, fit=fit, tried=tried)
                f = stage / f"S2_s{seed}"
                f.with_suffix(".json").write_text(json.dumps(record, indent=2, default=S._json_default))
                np.savez_compressed(f.with_suffix(".npz"), U_init=U, U_network=U_net)
                print(f"seed {seed}: attempt={attempt} scale={scale} RMS={command['rms']}", flush=True)
                break
            else:
                continue
            break
        else:
            raise SystemExit(f"No accepted initialization for seed {seed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    main(args.source, args.destination)
