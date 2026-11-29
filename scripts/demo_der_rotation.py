"""Rotate a clamped 3D DER through half a turn, with and without a peg."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blas_threads import limit_blas_threads

limit_blas_threads()

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.patches import Circle
import numpy as np

from config import load_config
from contact import PegObstacle, get_contact_energy
from env_factory import build_env
from rodframes import gripper_rotation

ENERGY_NAMES = ("total", "stretch", "bend", "twist", "contact", "gravity")
CASES = ("with_peg", "no_peg")
COLORS = ("#13658b", "#be552e")
ARROW_LENGTH = 0.075


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--tilt-deg", type=float, default=12)
    parser.add_argument("--span-ratio", type=float, default=0.93,
                        help="Clamp separation as a fraction of the undeformed rod length.")
    parser.add_argument("--peg-height", type=float, default=-0.044,
                        help="Peg axis z in metres, relative to the clamp plane.")
    parser.add_argument("--direction", type=int, choices=(+1, -1), default=+1)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/demo_der")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--frames", default="0,0.25,0.5,0.75,1.0",
                        help="Comma-separated progress values in [0, 1].")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        args.frames = [float(s) for s in args.frames.split(",")]
    except ValueError:
        parser.error("--frames must be a comma-separated list of numbers")
    if not all(0 <= s <= 1 for s in args.frames):
        parser.error("--frames values must lie in [0, 1]")
    if len({round(100 * s) for s in args.frames}) != len(args.frames):
        parser.error("--frames must have distinct rounded percentages for PNG filenames")
    if args.steps < 1 or args.fps < 1:
        parser.error("--steps and --fps must be positive")
    if not 0 < args.tilt_deg < 89.9 or not np.isfinite(args.peg_height):
        parser.error("--tilt-deg must be in (0, 89.9) and --peg-height must be finite")
    if not 0 < args.span_ratio < 1:
        parser.error("--span-ratio must be in (0, 1)")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    return args


def rotation_path(position, tilt, direction, elevation_eps):
    """Return pose(s) with fixed position and orientation R_x(direction * pi * s) R0."""
    initial = gripper_rotation(0.0, tilt)

    def pose(s):
        angle = direction * np.pi * s
        c, d = np.cos(angle), np.sin(angle)
        rotation = np.array([[1, 0, 0], [0, c, -d], [0, d, c]]) @ initial
        tx, ty, tz = rotation[:, 0]
        azimuth = np.arctan2(ty, tx)
        elevation = np.arctan2(tz, np.hypot(tx, ty))
        assert abs(elevation) <= tilt + 1e-12
        assert abs(elevation) < np.pi / 2 - elevation_eps
        local = gripper_rotation(azimuth, elevation).T @ rotation
        roll = np.arctan2(local[2, 1], local[1, 1])
        # Keep the roll continuous at the half-turn in either direction.
        roll += 2 * np.pi * np.round((angle - roll) / (2 * np.pi))
        return np.r_[position, azimuth, elevation, roll]

    return pose


def make_peg(env, config, span, height):
    return PegObstacle(span / 2, 0, height, config.radius, config.half_length_y,
                       env.R_outer, env.nv, env.deltaL, k_contact=config.k_contact,
                       smoothing=config.smoothing, samples_per_edge=config.samples_per_edge)


def initialize(env, initial):
    """Compress and tilt the initially straight rod under gravity."""
    env.reset()
    rest = env.u_prev.copy()
    iterations = 0
    for j, s in enumerate(np.linspace(0, 1, 21)):
        info = env.settle(rest + s * (initial - rest))
        iterations += info["newton_iterations"]
        if not info["converged"] or info["stable"] is False:
            return info, iterations, j
    return info, iterations, None


def save_state(env, info, peg, step):
    q = env.q
    energies = env.energy.energy_components(q)
    energies["contact"] = get_contact_energy(q, env.obstacles, n_pos=env.n_pos)
    energies["gravity"] = float(-env.W @ q)
    energies["total"] = sum(energies.values())
    contact = peg.report(q, dense_samples=64) if peg else {}
    _, _, _, m1, _ = env.energy.frames(q)
    return dict(
        step=step, positions=env.positions().copy(), edge_angles=env.twist_angles().copy(),
        material_director=m1, control=info["control"], converged=info["converged"],
        newton_iterations=info["newton_iterations"], substeps=info["substeps"],
        snap=info["snap"], snap_by=info["snap_by"] or "",
        min_clearance=contact.get("min_clearance", np.nan),
        contact_force=contact.get("force", np.nan),
        **{f"energy_{name}": energies[name] for name in ENERGY_NAMES},
    )


def fail_message(info):
    return (f"{info['reason'] or 'unstable equilibrium'} "
            f"(converged={info['converged']}, stable={info['stable']}, "
            f"residual={info['newton']['residual']:.3g}, "
            f"iterations={info['newton_iterations']})")


def rollout(env, name, checkpoint, info0, peg, left, pose, args):
    env.clear_obstacles()
    env.set_state(checkpoint)
    if peg:
        if peg.report(env.q, dense_samples=64)["n_touching"]:
            reason = "peg intersects or touches the settled initial rod"
            print(f"{name}: {reason}", flush=True)
            return [], dict(failed_step=0, failure_reason=reason)
        env.add_obstacle(peg)

    rows = [save_state(env, info0, peg, 0)]
    for step in range(1, args.steps + 1):
        previous = env.get_state()
        _, _, info = env.step(np.r_[left, pose(step / args.steps)])
        if not info["converged"] or info["stable"] is False:
            reason = fail_message(info)
            print(f"{name}: step {step}/{args.steps} failed: {reason}", flush=True)
            env.set_state(previous)
            return rows, dict(failed_step=step, failure_reason=reason,
                              failed_converged=info["converged"],
                              failed_newton_iterations=info["newton_iterations"])
        rows.append(save_state(env, info, peg, step))
        if info["snap"]:
            print(f"{name}: snap-through at step {step} ({info['snap_by']})", flush=True)
    return rows, dict(failed_step=-1, failure_reason="")


def scene_limits(rollouts, cone, peg):
    points = [cone, *peg.bounds()]
    for rows in rollouts:
        for row in rows:
            positions = row["positions"]
            midpoints = (positions[:-1] + positions[1:]) / 2
            left = row["control"][:6]
            points.extend([positions, midpoints + 0.023 * row["material_director"],
                           left[:3] + ARROW_LENGTH * gripper_rotation(*left[3:])[:, 0]])
    points = np.vstack(points)
    return points.min(axis=0) - 0.025, points.max(axis=0) + 0.025


def draw_frame(ax, row, name, color, cone, peg, limits, args):
    ax.clear()
    lo, hi = limits
    ax.set_xlabel("x [m]", labelpad=1)
    ax.set_ylabel("y", labelpad=-5)
    ax.set_zlabel("z", labelpad=-5)
    ax.set_box_aspect(hi - lo, zoom=0.97)
    ax.view_init(elev=20, azim=-78)
    ax.set_proj_type("ortho")
    ax.set_xticks([0, 0.25, 0.5])
    ax.set_yticks([-0.1, 0.1])
    ax.set_zticks([z for z in (-0.05, 0, 0.05) if lo[2] <= z <= hi[2]])
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
    ax.tick_params(labelsize=7, pad=0)
    ax.plot(*cone.T, ls="--", lw=1.4, color="#a26216")
    if peg:
        peg.draw_surface(ax, alpha=0.46, color="#778392")
    if row is None:
        ax.set_title(f"{name} · unavailable", fontsize=10)
        return
    pos = row["positions"]
    ax.plot(*pos.T, lw=3, color=color)
    ax.scatter(*pos[[0, -1]].T, s=23, color="#232935", depthshade=False)
    # Draw both tangents pointing from the clamps into the rod. The simulator
    # orients all edges left to right, so its right tangent points outward.
    for sign, end in zip((1, -1), row["control"].reshape(2, 6)):
        tangent = sign * gripper_rotation(*end[3:])[:, 0]
        ax.quiver(*end[:3], *tangent, length=ARROW_LENGTH, color="#232935",
                  linewidth=1.5, arrow_length_ratio=0.25)
    midpoints = (pos[:-1] + pos[1:]) / 2
    directors = row["material_director"]
    take = slice(1, None, 3)
    ax.quiver(*midpoints[take].T, *directors[take].T, length=0.023,
              color="#71609b", arrow_length_ratio=0.26, linewidth=1)
    step = row["step"]
    angle = args.direction * 180 * step / args.steps
    ax.set_title(f"{name} · φ {angle:g}° · step {step}/{args.steps}", fontsize=9)


def save_gif(path, panels, draw, indices, fps):
    fig, axs = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.05),
                            subplot_kw={"projection": "3d"}, squeeze=False)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.03, top=0.89, wspace=0.02)
    writer = PillowWriter(fps=fps)
    with writer.saving(fig, str(path), dpi=78):
        for i in indices:
            for ax, case in zip(axs[0], panels):
                draw(ax, case, i)
            writer.grab_frame()
    plt.close(fig)


def save_figures(rollouts, cone, peg, args):
    limits = scene_limits(rollouts, cone, peg)

    def draw(ax, case, i):
        rows = rollouts[case]
        row = rows[i] if i < len(rows) else None
        draw_frame(ax, row, CASES[case], COLORS[case], cone, peg if case == 0 else None,
                   limits, args)

    fig, axs = plt.subplots(2, len(args.frames), squeeze=False,
                            figsize=(2.8 * len(args.frames), 4.4),
                            subplot_kw={"projection": "3d"})
    for case, rows in enumerate(rollouts):
        for col, s in enumerate(args.frames):
            i = round(s * args.steps)
            draw(axs[case, col], case, i)
            if i < len(rows):
                single = plt.figure(figsize=(5.2, 3.6))
                draw(single.add_subplot(projection="3d"), case, i)
                single.savefig(args.out / CASES[case] / f"frame_{round(100*s):03d}.png", dpi=130)
                plt.close(single)
        if rows and not args.no_gif:
            indices = np.linspace(0, len(rows) - 1, min(61, len(rows)), dtype=int)
            save_gif(args.out / CASES[case] / "rollout.gif", [case], draw, indices, args.fps)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.95, hspace=0.09,
                        wspace=0.05)
    fig.savefig(args.out / "comparison_keyframes.png", dpi=125)
    plt.close(fig)

    longest = max(map(len, rollouts))
    if longest and not args.no_gif:
        indices = np.linspace(0, longest - 1, min(61, longest), dtype=int)
        save_gif(args.out / "comparison.gif", [0, 1], draw, indices, args.fps)

    save_peg_axis_view(rollouts, peg, limits, args)


def save_peg_axis_view(rollouts, peg, limits, args):
    """Project the keyframes onto the x–z plane along the cylinder axis."""
    lo, hi = limits
    fig, axs = plt.subplots(2, len(args.frames), squeeze=False, sharex=True, sharey=True,
                            figsize=(2.6 * len(args.frames), 3.5), layout="constrained")
    for case, rows in enumerate(rollouts):
        for col, progress in enumerate(args.frames):
            ax = axs[case, col]
            step = round(progress * args.steps)
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[2], hi[2]), aspect="equal",
                   xticks=[0, 0.25, 0.5])
            ax.grid(alpha=0.25)
            if case == 0:
                ax.add_patch(Circle((peg.cx, peg.cz), peg.radius, facecolor="#c2c8d0",
                                    edgecolor="#778392", zorder=2))
                ax.set_title(f"φ {args.direction * 180 * step / args.steps:g}°")
            else:
                ax.set_xlabel("x [m]")
            if col == 0:
                ax.set_ylabel(f"{CASES[case]}\nz [m]")
            if step < len(rows):
                pos = rows[step]["positions"]
                ax.plot(pos[:, 0], pos[:, 2], lw=2.3, color=COLORS[case], zorder=3)
                ax.scatter(pos[[0, -1], 0], pos[[0, -1], 2], s=16, color="#232935", zorder=4)
            else:
                ax.text(0.5, 0.5, "Unavailable", transform=ax.transAxes, ha="center")
            ax.label_outer()
    fig.savefig(args.out / "comparison_peg_axis.png", dpi=140)
    plt.close(fig)


def save_energy(rollouts, args):
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.4), sharex=True, layout="constrained")
    for ax, name in zip(axs.flat, ENERGY_NAMES):
        for case, rows in enumerate(rollouts):
            ax.plot([r["step"] for r in rows], [r[f"energy_{name}"] for r in rows],
                    color=COLORS[case], label=CASES[case], ls=("-", "--")[case])
            for r in rows:
                if r["snap"]:
                    ax.axvline(r["step"], color=COLORS[case], ls=":", alpha=0.8)
        ax.set(title=name.capitalize(), ylabel="Energy [J]")
        ax.grid(alpha=0.25)
    for ax in axs[-1]:
        ax.set_xlabel("Step")
    axs[0, 0].legend(fontsize=8)
    fig.savefig(args.out / "energy.png", dpi=130)
    plt.close(fig)


def main():
    args = parse_args()
    started = perf_counter()
    np.random.seed(args.seed)
    cfg = load_config(ROOT / "configs/task_shape_pegs_3d.yaml")
    cfg.peg.enabled = False
    cfg.rod.material = "soft_strip"
    cfg.rod.total_time = args.steps * cfg.rod.dt
    env = build_env(cfg)
    tilt = np.deg2rad(args.tilt_deg)
    span = args.span_ratio * env.rod_length
    left = np.array([0, 0, 0, 0, -tilt, 0])
    pose = rotation_path([span, 0, 0], tilt, args.direction, float(cfg.env.ph_eps))
    peg = make_peg(env, cfg.peg, span, args.peg_height)

    info0, init_iterations, init_failure = initialize(env, np.r_[left, pose(0)])
    print(f"Initialization: {init_iterations} iterations, {perf_counter()-started:.2f} s",
          flush=True)
    checkpoint = env.get_state()
    rollouts = []
    for name, obstacle in zip(CASES, (peg, None)):
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        if init_failure is None:
            rows, status = rollout(env, name, checkpoint, info0, obstacle, left, pose, args)
        else:
            reason = f"initialization increment {init_failure}/20: {fail_message(info0)}"
            print(f"{name}: {reason}", flush=True)
            rows, status = [], dict(failed_step=0, failure_reason=reason,
                                    failed_converged=info0["converged"],
                                    failed_newton_iterations=info0["newton_iterations"])
        rollouts.append(rows)
        arrays = {key: np.asarray([r[key] for r in rows]) for key in rows[0]} if rows else {}
        np.savez_compressed(out / "traj.npz", **arrays, **status, steps_requested=args.steps,
                            tilt_deg=args.tilt_deg, span_ratio=args.span_ratio,
                            direction=args.direction, seed=args.seed,
                            peg_height=args.peg_height if obstacle else np.nan,
                            initialization_iterations=init_iterations)
        snaps = [r["step"] for r in rows if r["snap"]]
        print(f"{name}: {max(0, len(rows)-1)}/{args.steps} rotation steps, "
              f"snaps {snaps}, {sum(r['newton_iterations'] for r in rows[1:])} iterations",
              flush=True)
        if obstacle and rows:
            first_touch = next((r["step"] for r in rows
                                if r["min_clearance"] < 3 * peg.eps), None)
            gap = min(r["min_clearance"] for r in rows)
            print(f"  First contact: {first_touch}; minimum clearance: {1e3*gap:.3f} mm",
                  flush=True)

    cone_poses = [pose(s) for s in np.linspace(0, 1, 121)]
    cone = np.array([p[:3] - ARROW_LENGTH * gripper_rotation(*p[3:])[:, 0]
                     for p in cone_poses])
    save_figures(rollouts, cone, peg, args)
    save_energy(rollouts, args)
    print(f"Saved to {args.out} in {perf_counter()-started:.1f} s", flush=True)
    return int(any(len(rows) != args.steps + 1 for rows in rollouts))


if __name__ == "__main__":
    sys.exit(main())
