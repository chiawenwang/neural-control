"""Rotate a clamped 3D DER through half a turn, with and without a peg."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]          # media/scripts/ -> repository root
sys.path.insert(0, str(ROOT / "src"))

from blas_threads import limit_blas_threads

limit_blas_threads()

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.animation import PillowWriter
import numpy as np

from config import load_config
from contact import PegObstacle, get_contact_energy
from env_factory import build_env
from rodframes import gripper_rotation

ENERGY_NAMES = ("total", "stretch", "bend", "twist", "contact", "gravity")
CASES = ("with_peg", "no_peg")
ROD_COLOR = "#13658b"                  # Unified color for both 3D DLOs
COLORS = ("#13658b", "#be552e")        # Contrast colors for the bottom energy curve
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
    parser.add_argument("--out", type=Path, default=ROOT / "media/demo_der")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--fps", type=int, default=12,
                        help="GIF playback speed in frames per second (lower = slower).")
    parser.add_argument("--n-frames", type=int, default=121,
                        help="Number of sampled frames across the rotation.")
    parser.add_argument("--zoom", type=float, default=1.70,
                        help="3D camera zoom factor for slide_comparison.gif.")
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
    if args.steps < 1 or args.fps < 1 or args.n_frames < 2:
        parser.error("--steps, --fps must be positive and --n-frames >= 2")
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
            points.extend([positions, midpoints + 0.032 * row["material_director"]])
    points = np.vstack(points)
    return points.min(axis=0) - 0.005, points.max(axis=0) + 0.005


def draw_gripper_triad(ax, origin, R, length=0.064):
    """Draw a crisp RGB coordinate frame (x=red, y=green, z=blue) on the controlled gripper."""
    triad_colors = ("#ef4444", "#16a34a", "#2563eb")
    for col_idx, c in enumerate(triad_colors):
        vec = R[:, col_idx]
        ax.quiver(*origin, *vec, length=length, color=c,
                  linewidth=2.2, arrow_length_ratio=0.28, zorder=10)


def draw_discrete_rod(ax, pos, directors, color, contact_mask=None):
    """Render DER as discrete segments + solid node dots + red material directors m1."""
    ax.plot(*pos.T, lw=2.4, color=color, alpha=0.90, zorder=4)

    interior = np.arange(1, len(pos) - 1)
    if contact_mask is not None and np.any(contact_mask[interior]):
        normal_idx = interior[~contact_mask[interior]]
        touch_idx = interior[contact_mask[interior]]
        if len(normal_idx):
            ax.scatter(*pos[normal_idx].T, s=28, color=color,
                       edgecolors="white", linewidths=0.45, depthshade=False, zorder=6)
        ax.scatter(*pos[touch_idx].T, s=36, color="#ea580c",
                   edgecolors="white", linewidths=0.5, depthshade=False, zorder=7)
    else:
        ax.scatter(*pos[interior].T, s=28, color=color,
                   edgecolors="white", linewidths=0.45, depthshade=False, zorder=6)

    ax.scatter(*pos[[0, -1]].T, s=48, marker="s", color="#111827",
               edgecolors="white", linewidths=0.5, depthshade=False, zorder=8)

    midpoints = (pos[:-1] + pos[1:]) / 2
    take = slice(0, None, 2)
    ax.quiver(*midpoints[take].T, *directors[take].T, length=0.032,
              color="#dc2626", arrow_length_ratio=0.30, linewidth=1.5, alpha=0.92, zorder=9)


def draw_frame_slide(ax, row, title, color, cone, peg, limits, zoom=1.70):
    ax.clear()
    lo, hi = limits
    ax.set_facecolor("white")
    ax.set_axis_off()
    ax.set_box_aspect(hi - lo, zoom=zoom)
    ax.view_init(elev=22, azim=-74)
    ax.set_proj_type("ortho")
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))

    z_floor = lo[2] - 0.005

    ax.plot(*cone.T, ls="--", lw=1.1, color="#d97706", alpha=0.45)

    if peg:
        peg.draw_surface(ax, alpha=0.45, color="#94a3b8")
        ax.plot([peg.cx, peg.cx], [lo[1] + 0.015, hi[1] - 0.015], [z_floor, z_floor],
                lw=5.0, color="#cbd5e1", alpha=0.35, solid_capstyle="round")

    if row is None:
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=-4)
        return

    pos = row["positions"]

    ax.plot(pos[:, 0], pos[:, 1], np.full(len(pos), z_floor),
            lw=2.0, color="#cbd5e1", alpha=0.40)

    contact_active = False
    contact_mask = None
    if peg and np.isfinite(row["min_clearance"]) and row["min_clearance"] < 3 * peg.eps:
        contact_active = True
        dist_to_axis = np.hypot(pos[:, 0] - peg.cx, pos[:, 2] - peg.cz) - (peg.radius + peg.r_rod)
        contact_mask = dist_to_axis < 4 * peg.eps

    draw_discrete_rod(ax, pos, row["material_director"], color, contact_mask=contact_mask)

    right_ctrl = row["control"][6:]
    R_right = gripper_rotation(*right_ctrl[3:])
    draw_gripper_triad(ax, right_ctrl[:3], R_right, length=0.064)

    if contact_active and np.isfinite(row["contact_force"]):
        label = f"{title}   ·   F = {row['contact_force']:.2f} N"
        t_color = "#ea580c"
    else:
        label = title
        t_color = "#111827"
    if row["snap"]:
        label += "   ·   SNAP"
    ax.set_title(label, fontsize=12.0, fontweight="bold", color=t_color, y=0.96)


def save_slide_gif(path, rollouts, cone, peg, limits, args, dpi=150):
    """Generate a clean, full-bleed widescreen slide GIF with synced energy plot."""
    longest = max(map(len, rollouts))
    if not longest:
        return
    n_frames = min(args.n_frames, longest)
    indices = np.linspace(0, longest - 1, n_frames, dtype=int)

    fig = plt.figure(figsize=(12.2, 5.8), facecolor="white")
    gs = GridSpec(2, 2, height_ratios=[4.6, 1.0], hspace=0.02, wspace=-0.06,
                  left=0.005, right=0.995, top=0.94, bottom=0.09)
    ax_peg = fig.add_subplot(gs[0, 0], projection="3d")
    ax_free = fig.add_subplot(gs[0, 1], projection="3d")
    ax_eng = fig.add_subplot(gs[1, :])

    # Inset the bottom energy plot slightly so y-axis labels are never clipped
    p = ax_eng.get_position()
    ax_eng.set_position([0.07, p.y0, 0.90, p.height])

    angles_all = [args.direction * 180 * np.arange(len(r)) / args.steps for r in rollouts]
    e_total = [[row["energy_total"] for row in r] for r in rollouts]
    labels = ("With Peg", "Without Peg")
    styles = ("-", "--")

    peg_rows = rollouts[0]
    touch_angles = [args.direction * 180 * r["step"] / args.steps for r in peg_rows
                    if np.isfinite(r["min_clearance"]) and r["min_clearance"] < 3 * peg.eps]

    writer = PillowWriter(fps=args.fps)
    with writer.saving(fig, str(path), dpi=dpi):
        for frame_pos, i in enumerate(indices):
            row_peg = rollouts[0][i] if i < len(rollouts[0]) else None
            row_free = rollouts[1][i] if i < len(rollouts[1]) else None
            cur_angle = args.direction * 180 * i / args.steps

            fig.suptitle(f"φ = {cur_angle:5.1f}°", fontsize=13.5, fontweight="bold",
                         color="#111827", y=0.985)

            # Same DLO color for both 3D views; contrast is shown in the energy plot below
            draw_frame_slide(ax_peg, row_peg, labels[0], ROD_COLOR, cone, peg, limits, zoom=args.zoom)
            draw_frame_slide(ax_free, row_free, labels[1], ROD_COLOR, cone, None, limits, zoom=args.zoom)

            ax_eng.clear()
            ax_eng.set_facecolor("white")
            if touch_angles:
                ax_eng.axvspan(min(touch_angles), max(touch_angles),
                               color="#fed7aa", alpha=0.35, label="Contact")
            for c in range(2):
                if len(angles_all[c]):
                    ax_eng.plot(angles_all[c], e_total[c], color=COLORS[c],
                                ls=styles[c], lw=2.0, label=labels[c])
                    if i < len(e_total[c]):
                        ax_eng.scatter([cur_angle], [e_total[c][i]], color=COLORS[c],
                                       s=38, zorder=6)
            ax_eng.axvline(cur_angle, color="#374151", ls=":", lw=1.2)
            ax_eng.set_xlim(0, args.direction * 180)
            ax_eng.set_xlabel("φ [deg]", fontsize=9.5, color="#374151")
            ax_eng.set_ylabel("Energy [J]", fontsize=9.5, color="#374151")
            ax_eng.tick_params(labelsize=8.5, colors="#4b5563")
            ax_eng.grid(alpha=0.22)
            ax_eng.spines["top"].set_visible(False)
            ax_eng.spines["right"].set_visible(False)
            ax_eng.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=3)

            # Brief pause at 0° and 180° for clean presentation looping
            repeats = 6 if frame_pos == 0 else (12 if frame_pos == len(indices) - 1 else 1)
            for _ in range(repeats):
                writer.grab_frame()
    plt.close(fig)


def save_figures(rollouts, cone, peg, args):
    limits = scene_limits(rollouts, cone, peg)
    longest = max(map(len, rollouts))
    if longest and not args.no_gif:
        save_slide_gif(args.out / "slide_comparison.gif", rollouts, cone, peg, limits, args)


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
        snaps = [r["step"] for r in rows if r["snap"]]
        print(f"{name}: {max(0, len(rows)-1)}/{args.steps} steps, snaps {snaps}", flush=True)

    cone_poses = [pose(s) for s in np.linspace(0, 1, 121)]
    cone = np.array([p[:3] - ARROW_LENGTH * gripper_rotation(*p[3:])[:, 0]
                     for p in cone_poses])
    save_figures(rollouts, cone, peg, args)
    print(f"Saved slide_comparison.gif to {args.out} in {perf_counter()-started:.1f} s", flush=True)
    return int(any(len(rows) != args.steps + 1 for rows in rollouts))


if __name__ == "__main__":
    sys.exit(main())