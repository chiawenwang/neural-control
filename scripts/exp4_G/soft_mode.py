"""Soft mode of the start state and the eigenvalue that vanishes at a fold (exp4, margin analysis).

For a scene: the smallest eigenpairs of the free-DOF Hessian G_x at the settled start (which
DOFs carry the lowest mode: node positions vs edge twist angles, and where along the rod), and
along a motion with a snap-through, the k smallest eigenvalues per step, with the lowest mode
followed by eigenvector overlap (continuous tracking), so that the eigenvalue that goes to
zero at the fold can be told from the persistent soft mode.  ``--walk K --sub N`` also walks
control steps K-1 -> K+1 in N substeps each and writes, per substep, lambda_min of G_x and of
its Schur complement on the node positions (twist condensed out), up to the first snap.

    python scripts/exp4_G/soft_mode.py --config C --init NPZ --out JSON [--k 6] [--walk 75 --sub 60 --dat F]
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import train_shape as S  # noqa: E402
import numpy as np  # noqa: E402

import branch_descriptor as BD  # noqa: E402


def free_hessian(env, J):
    f = env.free_index
    G = J[np.ix_(f, f)]
    return 0.5 * (G + G.T) / (env.EI / env.deltaL ** 3)


def mode_parts(env, v):
    """Where the eigenvector ``v`` (free DOFs) lives: energy share of positions vs twist, by node/edge."""
    full = np.zeros(env.n_dof)
    full[env.free_index] = v
    pos = full[:env.n_pos].reshape(-1, 3)
    tw = full[env.n_pos:]
    w_pos = float(np.sum(pos ** 2))
    node_w = np.sum(pos ** 2, axis=1)
    return {"share_positions": w_pos, "share_twist": float(np.sum(tw ** 2)),
            "position_share_xyz": (np.sum(pos ** 2, axis=0)).tolist(),
            "top_nodes": [int(i) for i in np.argsort(-node_w)[:5]],
            "top_edges_twist": [int(i) for i in np.argsort(-tw ** 2)[:5]],
            "node_weight": node_w.tolist(), "edge_twist_weight": (tw ** 2).tolist()}


def schur_positions(env, G):
    """Schur complement of G (free DOFs) on the node positions: the twist angles condensed out."""
    f = env.free_index
    ip, it = np.flatnonzero(f < env.n_pos), np.flatnonzero(f >= env.n_pos)
    return G[np.ix_(ip, ip)] - G[np.ix_(ip, it)] @ np.linalg.solve(G[np.ix_(it, it)], G[np.ix_(it, ip)])


def fold_walk(env, cp, U, K, nsub, path):
    """Substeps of control steps K and K+1 (from the committed state of step K-1); per substep
    lambda_min(G_x), lambda_min(Schur), snap flag; stops after the first snap."""
    S.T.rollout(env, cp, U[:K], keep_J="none")
    u_prev, rows = U[K - 1], []
    for k in (K, K + 1):
        for j in range(1, nsub + 1):
            _, _, info = env.step(u_prev + (U[k] - u_prev) * j / nsub)
            G = free_hessian(env, info["J"])
            rows.append([k + j / nsub, float(np.linalg.eigvalsh(G)[0]),
                         float(np.linalg.eigvalsh(schur_positions(env, G))[0]), int(bool(info.get("snap")))])
            if info.get("snap"):
                break
        if rows[-1][3]:
            break
        u_prev = U[k]
    with open(path, "w") as f:
        f.write("s lam_min_G lam_min_schur snap\n")
        for r in rows:
            f.write(f"{r[0]:.6f} {r[1]:.6g} {r[2]:.6g} {r[3]}\n")
    return rows


def main(a):
    cfg = S.experiment_config(a.config)
    env, cp = S.make_env(cfg)
    u0 = S.initial_control(cfg)
    node = env._control_node_from_pose(u0)
    _, _, J, _ = env._solve(cp["q"], node, False)
    G = free_hessian(env, J)
    w, V = np.linalg.eigh(G)
    out = {"config": a.config, "nv": int(env.nv), "start_eigs": w[:a.k].tolist(),
           "start_modes": [mode_parts(env, V[:, i]) for i in range(3)]}
    U = np.load(a.init)["U_init"]
    env.set_state(cp)
    prev_v = V[:, 0]
    rows = []
    for k, u in enumerate(U):
        _, _, info = env.step(u)
        if not info["converged"]:
            break
        G = free_hessian(env, info["J"])
        w, V = np.linalg.eigh(G)
        ov = np.abs(V[:, :a.k].T @ prev_v)
        j = int(np.argmax(ov))                     # the start's soft mode, followed by overlap
        prev_v = V[:, j]
        rows.append({"step": k, "eigs": w[:a.k].tolist(), "soft_mode_index": j, "soft_overlap": float(ov[j]),
                     "schur_min": float(np.linalg.eigvalsh(schur_positions(env, G))[0]),
                     "soft_eig": float(w[j]), "min_excl_soft": float(np.min(np.delete(w[:a.k], j))),
                     "snap": bool(info.get("snap")), "desc": BD.label(BD.descriptor(env, info["q"]))})
    out["steps"] = rows
    if a.walk:
        out["walk"] = fold_walk(env, cp, U, a.walk, a.sub, a.dat)
    Path(a.out).write_text(json.dumps(out, indent=1))
    s = out["start_modes"][0]
    print(f"start eigs {np.round(out['start_eigs'], 9).tolist()}; mode 0: positions {s['share_positions']:.3f} "
          f"(x,y,z {np.round(s['position_share_xyz'], 3).tolist()}), twist {s['share_twist']:.3f}, top nodes "
          f"{s['top_nodes']}, top twist edges {s['top_edges_twist']}")
    for r in rows:
        if r["snap"] or r["step"] % 10 == 0 or r["step"] >= len(rows) - 2:
            print(r["step"], r["desc"], "snap" if r["snap"] else "", np.round(r["eigs"][:4], 9).tolist(),
                  "soft idx", r["soft_mode_index"], round(r["soft_overlap"], 3), "min excl soft", f"{r['min_excl_soft']:.3g}",
                  "schur", f"{r['schur_min']:.3g}")
    for r in out.get("walk", [])[-12:]:
        print("walk", r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--init", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--walk", type=int, default=None, help="control step before the snap to walk finely")
    p.add_argument("--sub", type=int, default=60)
    p.add_argument("--dat", default=None)
    main(p.parse_args())
