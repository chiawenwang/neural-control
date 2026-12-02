"""GIF of a greedy-helix run (experiments/helix_turns_fix, 2026-11-24) in the style of
``utils.save_trajectory_gif``.

Those runs predate the 2010 DER rewrite: they were solved with the 2008 model
(``q = [positions | yaw_l, yaw_r]``, Bishop frame seeded with the yaw reference
``t x normalize(e_z x t)`` = ``R e_z``, uniform twist ``Phi = yaw_r - yaw_l - H``)
and recorded no frame state.  This script rebuilds what the renderer needs from
the saved data: per-edge material angles ``theta_i = yaw_l + Phi i / (ne - 1)`` about
the Bishop directors (the 2008 model's material frame, exactly), and the controls
in today's zero-roll convention (``m1 = R e_y``, i.e. old yaw + pi/2).  It checks
that the rebuilt frame meets both grippers' directors and the recorded twist.

    python media/scripts/render_helix_gif.py [--name t2_right_yawff] [--frames 150]
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]          # media/scripts/ -> repository root
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from rodframes import gripper_rotation, parallel_transport, signed_angle, tangents  # noqa: E402
from utils import save_trajectory_gif  # noqa: E402

RUNS = ROOT / "experiments/helix_turns_fix"
E_Z = np.array([0.0, 0.0, 1.0])


def old_director(t):
    """The 2008 model's yaw reference of tangent ``t`` (old ``gripper_director``)."""
    a = np.cross(E_Z, t)
    return np.cross(t, a / np.linalg.norm(a))


def bishop(pos):
    """Bishop directors of every edge, seeded with ``old_director`` of the first edge."""
    t = tangents(pos)
    u = np.empty_like(t)
    u[0] = old_director(t[0])
    for i in range(1, len(t)):
        u[i] = parallel_transport(u[i - 1], t[i - 1], t[i])
    return t, u


def rebuild(q, u, n_pos):
    """``(q in today's layout, a1, holonomy, twist)`` of one 2008-model state."""
    pos = q[:n_pos].reshape(-1, 3)
    yaw_l, yaw_r = q[n_pos:]
    t, a1 = bishop(pos)
    H = signed_angle(old_director(t[-1]), a1[-1], t[-1])
    phi = yaw_r - yaw_l - H
    theta = yaw_l + phi * np.arange(len(t)) / (len(t) - 1)
    return np.r_[q[:n_pos], theta], a1, H, phi


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="t2_right_yawff")
    parser.add_argument("--title", default="Helix, 2 turns")
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--dpi", type=int, default=110)
    parser.add_argument("--view", type=float, nargs=2, default=(25, -100), metavar=("ELEV", "AZIM"))
    parser.add_argument("--out", type=Path, default=RUNS,
                        help="output directory; in the run directory an older GIF is kept as <name>_old.gif")
    args = parser.parse_args()
    summary = json.loads((RUNS / f"{args.name}.json").read_text())
    with np.load(RUNS / f"{args.name}.npz", allow_pickle=True) as z:
        Q, U, target, twist = z["q"], z["u"], z["target"], z["twist"]
    nv = int(summary["nv"])
    n_pos = 3 * nv
    assert Q.shape[1] == n_pos + 2, f"not a 2008-model record: q has {Q.shape[1]} DOFs"

    q_new, a1_traj, err_end, err_twist = [], [], 0.0, 0.0
    for q, u in zip(Q, U):
        qn, a1, _, phi = rebuild(q, u, n_pos)
        q_new.append(qn)
        a1_traj.append(a1)
        pos = q[:n_pos].reshape(-1, 3)
        t = tangents(pos)
        m1 = np.cos(qn[n_pos:])[:, None] * a1 + np.sin(qn[n_pos:])[:, None] * np.cross(t, a1)
        for edge, pose in ((0, u[3:6]), (-1, u[9:12])):         # old m1 of the gripper: R e_z
            err_end = max(err_end, np.linalg.norm(m1[edge] - gripper_rotation(*pose)[:, 2]))
        if np.isfinite(twist[len(q_new) - 1]):
            err_twist = max(err_twist, abs(phi - twist[len(q_new) - 1]))
    print(f"rebuilt frames: max |m1 - gripper director| {err_end:.2e}, "
          f"max |twist - recorded| {err_twist:.2e} rad")
    if err_end > 1e-6 or err_twist > 1e-6:
        sys.exit("rebuilt material frame does not match the record; not rendering")

    U_new = U.copy()
    U_new[:, [5, 11]] += np.pi / 2                     # old yaw (m1 = R e_z) -> m1 = R e_y
    free = np.arange(n_pos)                            # the run's RMS is over every node
    env = SimpleNamespace(nv=nv, n_pos=n_pos, mid_node=nv // 2, obstacles=[],
                          free_index=free, workspace_box=None,
                          positions=lambda q: np.asarray(q)[:n_pos].reshape(-1, 3))
    old = args.out / f"{args.name}.gif"
    if args.out == RUNS and old.exists() and not (RUNS / f"{args.name}_old.gif").exists():
        old.rename(RUNS / f"{args.name}_old.gif")
    save_trajectory_gif(q_new, env, None, save_path=str(args.out), filename=f"{args.name}.gif",
                        fps=20, dpi=args.dpi, max_frames=args.frames, title=args.title,
                        target_shape=target, u_traj=U_new, a1_traj=a1_traj,
                        gripper_node=nv - 1, view=tuple(args.view))
    rms = 1e3 * np.sqrt(np.mean(np.sum((Q[-1, :n_pos].reshape(-1, 3) - target) ** 2, axis=1)))
    print(f"final RMS {rms:.2f} mm (recorded rms_final {1e3 * summary['rms_final']:.2f} mm)")


if __name__ == "__main__":
    main()
