# -*- coding: utf-8 -*-
"""Load one saved run (train_shape.py / train_path.py, train or greedy) and draw a diagnostic figure.

A run ``NAME`` in ``OUT`` is the files

    OUT/NAME.json     summary: settings, stop, final / best / init verdict (``evaluation``,
                      every check with its value), counters, diagnostics, ``repro``
                      (git commit + dirty flag, frame convention, resolved config, seed,
                      versions, BLAS, machine)
    OUT/NAME.npz      arrays: frame_convention; xi / U / q of the init, final and best rollouts, and per step
                      of each (prefix init_ / final_ / best_): u, a1_ref, refTwist_ref,
                      alpha_ref, stable, newton_iterations, substeps, snap, snap_by,
                      descent_iterations, descent_energy_drop, min_clearance, penetration,
                      force, touching, energy_elastic / _contact / _gravity, strain,
                      self_clearance
    OUT/NAME.jsonl    one line per rollout ("type": "eval": kind init / ls / step, loss, rms,
                      ok, reason, step_reason, timing, counters, frame-state changes, descents)
                      and per accepted iterate ("type": "iter": gradient norm, step, L-BFGS
                      memory, ...); not written by greedy
    OUT/NAME.diff     ``git diff HEAD`` when the tree was dirty

The figure is built from these files alone: the scene (pegs) from the resolved
config in ``repro``, the rod from ``q``, the gripper axes from ``u`` and the
material frames from ``a1_ref`` and the edge angles in ``q``.

    python scripts/load_run.py --out runs/exp1_S/v2_20261201-0434/S1 --name S1_net_state_lbfgs_s0 --plot
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / 'src'))

import argparse
import json
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_run(out, name):
    """``dict(summary, arrays, evals, iters, repro, diff)`` of run ``name`` in ``out``."""
    out = Path(out)
    with open(out / f"{name}.json") as fh:
        summary = json.load(fh)
    with np.load(out / f"{name}.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    evals, iters = [], []
    if (out / f"{name}.jsonl").exists():
        with open(out / f"{name}.jsonl") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    (evals if rec.get("type") == "eval" else iters).append(rec)
    diff = (out / f"{name}.diff").read_text() if (out / f"{name}.diff").exists() else None
    check_convention(summary, arrays, name)
    return {"summary": summary, "arrays": arrays, "evals": evals, "iters": iters,
            "repro": summary.get("repro"), "diff": diff}


def check_convention(summary, arrays, name=""):
    """Warn (not fail) when a run was not saved under this code's zero-roll convention.

    Gripper axes and material frames drawn from such a run would be off by
    90 degrees about the tangent (``SimulatorEnv_3D.FRAME_CONVENTION``)."""
    from SimulatorEnv_3D import FRAME_CONVENTION
    found = {"json repro": (summary.get("repro") or {}).get("frame_convention"),
             "npz": str(arrays["frame_convention"]) if "frame_convention" in arrays else None}
    bad = {k: v for k, v in found.items() if v != FRAME_CONVENTION}
    if bad:
        warnings.warn(f"run {name}: frame convention {bad} differs from this code's "
                      f"{FRAME_CONVENTION!r} (missing = saved before 2026-11-29, when m1 at zero "
                      f"roll was R e_z): gripper axes and material frames would be off by 90 deg",
                      stacklevel=3)
    return not bad


def scene(run):
    """The environment of the run (pegs included), rebuilt from its resolved config."""
    from config import ConfigNamespace
    from env_factory import build_env, reset_env
    cfg = ConfigNamespace(run["repro"]["config_resolved"])
    env = build_env(cfg)
    reset_env(env, cfg)
    return env


def plot(run, path, which="final"):
    from utils import draw_obstacles, draw_gripper_frames, material_frames
    A, S = run["arrays"], run["summary"]
    env = scene(run)
    key = {"final": "q_traj", "init": "q_traj_init", "best": "q_traj_best"}[which]
    Q = A[key]
    q = Q[-1]
    u = A[f"{which}_u"][len(Q) - 1]
    X = env.positions(q)
    fig = plt.figure(figsize=(11, 4.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    draw_obstacles(ax, env)
    if "target_shape" in A:
        T = A["target_shape"]
        ax.plot(T[:, 0], T[:, 1], T[:, 2], "k--", lw=1, label="target")
    if "ref" in A:
        ax.plot(A["ref"][:, 0], A["ref"][:, 1], A["ref"][:, 2], "k--", lw=1, label="reference path")
    X0 = env.positions(A["q_init"])
    ax.plot(X0[:, 0], X0[:, 1], X0[:, 2], color="0.6", lw=1.5, label="start")
    ax.plot(X[:, 0], X[:, 1], X[:, 2], "o-", color="C0", ms=2.5, lw=2, label=f"{which} rollout, end")
    L = float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum())
    draw_gripper_frames(ax, env, q, 0.12 * L, u)
    if f"{which}_a1_ref" in A:
        mid, _, m1, _ = material_frames(env, q, A[f"{which}_a1_ref"][len(Q) - 1])
        sel = slice(1, None, 3)
        ax.quiver(*mid[sel].T, *(0.06 * L * m1[sel]).T, color="C3", lw=1, label="material m1")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    lo, hi = np.vstack([X, X0]).min(0), np.vstack([X, X0]).max(0)
    c, r = 0.5 * (lo + hi), 0.6 * max(hi - lo)
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.legend(fontsize=7, loc="upper left")
    ev = (S.get("evaluation") or {}).get(which, {})
    ax.set_title(f"{S['target_name']} {S['param']} {S['grad_method']} {S['optimizer']} s{S['seed']}: "
                 f"{which} rms {S.get(which + '_rms', float('nan')) * 1e3:.2f} mm\n"
                 f"admissible {ev.get('admissible')}, solved {ev.get('solved')}", fontsize=8)
    ax2 = fig.add_subplot(1, 2, 2)
    if run["evals"]:
        e = run["evals"]
        idx = np.arange(len(e))
        rms = np.array([np.nan if r["rms"] is None else r["rms"] for r in e]) * 1e3
        ok = np.array([r["ok"] for r in e])
        ax2.semilogy(idx[ok], rms[ok], ".", color="0.6", label="every admissible rollout")
        if (~ok).any():
            for i in idx[~ok]:
                ax2.axvline(i, color="C3", lw=0.6, alpha=0.6)
            ax2.plot([], [], color="C3", lw=0.6, label="infeasible trial")
        it = [r for r in run["iters"]]
        ax2.semilogy([r["eval"] for r in it], [r["rms"] * 1e3 for r in it], "o-", color="C0", ms=3,
                     label="accepted iterates")
        ax2.set_xlabel("rollout")
    else:                                         # greedy: per-step error
        ax2.semilogy(A["iter_rms"] * 1e3, color="C0", label="greedy, per step")
        ax2.set_xlabel("step")
    ax2.set_ylabel("task RMS (mm)")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def describe(run):
    S, A = run["summary"], run["arrays"]
    rp = run["repro"] or {}
    print(f"{S['target_name']} {S['param']} {S['grad_method']} {S['optimizer']} seed {S['seed']}: "
          f"stop '{S['stop']}', {S.get('rollouts')} rollouts, final rms "
          f"{(S.get('final_rms') or float('nan')) * 1e3:.3f} mm, solved {S.get('solved')}")
    print(f"  git {rp.get('git', {}).get('commit')} dirty {rp.get('git', {}).get('dirty')}; "
          f"versions {rp.get('versions')}; BLAS {(rp.get('blas') or {}).get('env')}")
    print(f"  arrays: {len(A)}; per-step keys of the final rollout: "
          f"{sorted(k[6:] for k in A if k.startswith('final_'))}")
    print(f"  rollout records {len(run['evals'])}, iterate records {len(run['iters'])}; "
          f"diagnostics {S.get('diagnostics')}")
    print(f"  counters (total) {S.get('counters_total')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--plot", action="store_true", help="write OUT/NAME_diag.png")
    ap.add_argument("--which", choices=("final", "best", "init"), default="final")
    args = ap.parse_args()
    run = load_run(args.out, args.name)
    describe(run)
    if args.plot:
        print("figure ->", plot(run, Path(args.out) / f"{args.name}_diag.png", args.which))


if __name__ == "__main__":
    main()
