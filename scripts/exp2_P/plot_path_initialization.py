"""Experiment 2: check and draw the common initializations of task P.

    python scripts/exp2_P/plot_path_initialization.py [--base runs/exp2_P/prepared] [--seeds 0 1 2 3 4]

For every scene and seed: the network of each seed fitted to the initial rates
(as ``train_path.setup`` does) must replay the commanded initial trajectory --
the commands and the mid-node trajectories of both rollouts are compared
(``figures/init_fit_check.json``).  Figures (``figures/``): <P>_inits_xz.png
(main view: pegs, reference, every seed's initial mid-node path and end rod),
<P>_inits_xy.png (top view) and <P>_inits_rods.png (per seed: rod shapes
along the initial trajectory, its end shape and the experiment-1 target).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[2]          # scripts/exp2_P/ -> repository root
sys.path.insert(0, str(ROOT / "scripts"))
import train_path as P  # noqa: E402

CONFIGS = {"P1": "task_path_pegs_3d.yaml", "P2": "task_path_weave_3d.yaml"}
SEED_COLORS = ["#1f6fb2", "#d1495b", "#2a9d5c", "#e08a1e", "#7b4fa0"]


def rollout_mids(env, cp, U):
    res = P.T.rollout(env, cp, U, keep_J="last", record=True, reject_snap=True)
    X = np.array([env.positions(q) for q in [cp["q"], *res["q_list"]]])
    return res, X


def draw_pegs(ax, env, dim):
    for p in P.T.pegs_of(env):
        if dim == 2:
            ax.add_patch(Circle((p.cx, p.cz), p.radius, color="0.78", zorder=0))
        else:
            ax.axvspan(p.cx - p.radius, p.cx + p.radius, color="0.88", zorder=0)


def scene(base, name, seeds, report):
    cfg = P.experiment_config(base / "config" / CONFIGS[name])
    env, cp = P.make_env(cfg)
    out = base / name
    ref, U_ref, trec = P.load_target(out, name, cfg, env)
    zt = np.load(out / "targets" / f"{name}.npz")
    target = np.load(ROOT / trec["exp1_target"])["shape"]
    u0 = P.initial_control(cfg)
    k_end, M = len(u0) // 2, env.Nsteps
    k = len(u0) - k_end
    inits = {}
    for s in seeds:
        U, rec = P.calibrated_init(cfg, out, name, s, env, cp, U_ref, ref, trec, u0)
        param = P.T.make_parameterization("net", M, k, hidden=int(cfg.train.get("hidden", 64)), seed=s)
        xi0, fit = param.from_piecewise_rates(P.rates_of(U, u0, k_end, M))   # as train_path.setup (frozen targets)
        U_net = P.T.commands(u0, param.rates(xi0), k_end, 1.0 / M)
        r_cmd, X_cmd = rollout_mids(env, cp, U)
        r_net, X_net = rollout_mids(env, cp, U_net)
        rms = lambda X: float(np.sqrt(np.mean(np.sum((X[1:, env.mid_node] - ref) ** 2, axis=1))))  # noqa: E731
        report[f"{name}_s{s}"] = {
            "scale": rec["scale"], "rms_mm": rec["rms"] * 1e3, "draws": rec.get("draws", rec["attempt"] + 1),
            "rollouts": rec.get("rollouts"), "onset": rec["onset"], "contact_fraction": rec.get("contact_fraction"),
            "max_penetration_mm": rec["max_penetration"] * 1e3, "max_abs_twist": rec.get("max_abs_twist"),
            "sides": rec.get("sides"), "twist_flips": rec.get("twist_flips"),
            "net_fit": {kk: fit[kk] for kk in fit if np.isscalar(fit[kk])},
            "net_max_command_diff": float(np.abs(U_net - U).max()),
            "cmd_rollout_ok": r_cmd["ok"], "net_rollout_ok": r_net["ok"],
            "net_vs_cmd_mid_max_mm": float(np.abs(X_net[:, env.mid_node] - X_cmd[:, env.mid_node]).max() * 1e3)
            if r_net["ok"] and r_cmd["ok"] else None,
            "rms_cmd_mm": rms(X_cmd) * 1e3 if r_cmd["ok"] else None,
            "rms_net_mm": rms(X_net) * 1e3 if r_net["ok"] else None,
            "net_snaps": r_net["snaps"] if r_net["ok"] else None}
        inits[s] = X_cmd
        print(f"[{name} s{s}] c {rec['scale']:.3f}, rms {rec['rms'] * 1e3:.2f} mm, draws "
              f"{report[f'{name}_s{s}']['draws']}; network: max |dU| {report[f'{name}_s{s}']['net_max_command_diff']:.2e}, "
              f"mid-node max diff {report[f'{name}_s{s}']['net_vs_cmd_mid_max_mm']} mm", flush=True)
    X_ref = np.vstack([env.positions(cp["q"])[None], zt["shapes"]])
    node = env.mid_node
    for dim, tag in ((2, "xz"), (1, "xy")):
        fig, ax = plt.subplots(figsize=(7.5, 5.2), layout="constrained")
        draw_pegs(ax, env, dim)
        ax.plot(X_ref[0, :, 0], X_ref[0, :, dim], color="0.35", lw=1.2, label="start rod")
        ax.plot(target[:, 0], target[:, dim], color="k", lw=1.0, ls="--", label="exp. 1 target")
        ax.plot(ref[:, 0], ref[:, dim], color="k", lw=2.2, label="reference (mid node)")
        for s, X in inits.items():
            c = SEED_COLORS[s % len(SEED_COLORS)]
            ax.plot(X[1:, node, 0], X[1:, node, dim], color=c, lw=1.1, label=f"seed {s}")
            ax.plot(X[-1, :, 0], X[-1, :, dim], color=c, lw=0.7, alpha=0.6)
        ax.set(xlabel="x (m)", ylabel=("z" if dim == 2 else "y") + " (m)", aspect="equal",
               title=f"{name}: common initializations ({'side view x-z' if dim == 2 else 'top view x-y'})")
        ax.legend(fontsize=7, loc="best")
        fig.savefig(base / "figures" / f"{name}_inits_{tag}.png", dpi=150)
        plt.close(fig)
    fig, axs = plt.subplots(1, len(inits), figsize=(4.2 * len(inits), 3.8), layout="constrained", squeeze=False)
    for ax, (s, X) in zip(axs[0], inits.items()):
        draw_pegs(ax, env, 2)
        for kk in range(0, M + 1, 25):
            ax.plot(X[kk, :, 0], X[kk, :, 2], color=SEED_COLORS[s % 5], lw=0.6, alpha=0.25 + 0.6 * kk / M)
        ax.plot(target[:, 0], target[:, 2], color="k", lw=1.0, ls="--")
        ax.plot(X[-1, :, 0], X[-1, :, 2], color=SEED_COLORS[s % 5], lw=1.6)
        ax.plot(ref[:, 0], ref[:, 2], color="k", lw=1.2)
        r = report[f"{name}_s{s}"]
        ax.set(aspect="equal", xlabel="x (m)", ylabel="z (m)",
               title=f"seed {s}: c {r['scale']:.2f}, rms {r['rms_mm']:.1f} mm")
    fig.suptitle(f"{name}: rod every 25 steps (light to dark), end rod (bold), exp. 1 target (dashed), reference (black)")
    fig.savefig(base / "figures" / f"{name}_inits_rods.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=Path, default=ROOT / "runs" / "exp2_P" / "prepared")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--scenes", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    args = ap.parse_args()
    (args.base / "figures").mkdir(parents=True, exist_ok=True)
    report = {}
    for name in args.scenes:
        scene(args.base, name, args.seeds, report)
    (args.base / "figures" / "init_fit_check.json").write_text(json.dumps(report, indent=1, default=P._json_default))


if __name__ == "__main__":
    main()
