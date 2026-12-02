"""Generate an academic slide-ready slow-motion GIF of one Newton solve:
(1) Previous equilibrium (u_{k-1}) -> (2) Animated boundary control step (Delta u)
with moving gripper RGB triad -> (3) Extended hold on perturbed m=0 state ->
(4) Newton iterations with mid-solve peg contact -> (5) Commit Frame State."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]          # media/scripts/ -> repository root
sys.path.insert(0, str(ROOT / "src"))

from blas_threads import limit_blas_threads
limit_blas_threads()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

from config import load_config
from contact import PegObstacle, any_crossed, get_contact_forces, step_cap_factor
from env_factory import build_env
from newton import is_stable
from rodframes import gripper_rotation


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s-start", type=float, default=0.22,
                        help="Pre-jump rotation progress in [0, 1] (guaranteed no-contact).")
    parser.add_argument("--s-target", type=float, default=0.80,
                        help="Target rotation progress after single large perturbation.")
    parser.add_argument("--dx", type=float, default=0.0,
                        help="Optional x-translation (m) of right gripper on the boundary step.")
    parser.add_argument("--dy", type=float, default=0.0,
                        help="Optional y-translation (m) of right gripper on the boundary step.")
    parser.add_argument("--dz", type=float, default=0.0,
                        help="Optional z-translation (m) of right gripper on the boundary step.")
    parser.add_argument("--min-init-gap", type=float, default=0.010,
                        help="Minimum clearance (m) enforced before the jump.")
    parser.add_argument("--hold-prev", type=int, default=14,
                        help="Frames (at 10 fps) to hold the previous equilibrium u_{k-1}.")
    parser.add_argument("--step-frames", type=int, default=10,
                        help="Animation frames for the boundary step u_{k-1} -> u_k.")
    parser.add_argument("--hold-perturb", type=int, default=24,
                        help="Frames (at 10 fps) to hold right after perturbation (m = 0).")
    parser.add_argument("--zoom", type=float, default=1.28,
                        help="3D camera zoom factor for the centered main overview.")
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--dpi", type=int, default=140)
    parser.add_argument("--out", type=Path,
                        default=ROOT / "media/demo_der/slide_single_newton.gif")
    return parser.parse_args()


def rotation_path(position, tilt, direction, elevation_eps):
    initial = gripper_rotation(0.0, tilt)

    def pose(s):
        angle = direction * np.pi * s
        c, d = np.cos(angle), np.sin(angle)
        rotation = np.array([[1, 0, 0], [0, c, -d], [0, d, c]]) @ initial
        tx, ty, tz = rotation[:, 0]
        azimuth = np.arctan2(ty, tx)
        elevation = np.arctan2(tz, np.hypot(tx, ty))
        local = gripper_rotation(azimuth, elevation).T @ rotation
        roll = np.arctan2(local[2, 1], local[1, 1])
        roll += 2 * np.pi * np.round((angle - roll) / (2 * np.pi))
        return np.r_[position, azimuth, elevation, roll]

    return pose


def make_snapshot(env, qq, peg, ctrl, it_idx=None, f_nodes=None, residual=0.0):
    """Capture rod geometry, directors, gripper pose, and peg contact metrics."""
    pos = env.positions(qq).copy()
    _, _, _, m1, _ = env.energy.frames(qq)
    if f_nodes is None:
        f_nodes = np.zeros_like(pos)
    report = peg.report(qq, dense_samples=64) if peg is not None else {}
    min_clr = float(report.get("min_clearance", np.nan))
    f_contact = float(report.get("force", 0.0))
    if not np.isfinite(f_contact):
        f_contact = 0.0
    contact_active = bool(
        peg is not None and np.isfinite(min_clr) and min_clr < 3.0 * peg.eps
    )
    contact_mask = None
    if contact_active:
        dist = np.hypot(pos[:, 0] - peg.cx, pos[:, 2] - peg.cz) - (peg.radius + peg.r_rod)
        contact_mask = dist < 4.0 * peg.eps

    return dict(
        it=it_idx, pos=pos, m1=m1.copy(),
        ctrl=ctrl.copy(),
        f_nodes=f_nodes, residual=residual,
        min_clearance=min_clr, contact_force=f_contact,
        contact_active=contact_active, contact_mask=contact_mask,
    )


def trace_newton_solve(env, target_control, peg, max_iter=50):
    """Run one quasi-static Newton solve (with contact) and record every iteration."""
    control_node = env._control_node_from_pose(target_control)
    q = env._apply_boundary(env.q.copy(), control_node)
    free = env.free_index
    W = env.W
    tol = env.tol
    n_pos = env.n_pos
    obstacles = env.obstacles
    max_node_step = env.newton_cfg.get("max_node_step")

    def residual(qq, want_jac=True):
        if want_jac:
            F_el, J_el = env.energy.force_and_jacobian(qq)
            Fc, Jc = get_contact_forces(qq, obstacles, n_pos=n_pos)
            return -F_el - Fc - W, -J_el - Jc
        F_el = env.energy.force(qq)
        Fc = get_contact_forces(qq, obstacles, forces_only=True, n_pos=n_pos)
        return -F_el - Fc - W, None

    f, J = residual(q, True)
    r = float(np.linalg.norm(f[free]))
    recent = [r]
    lam = 0.0
    history = []

    def record(it_idx, qq, ff, rr):
        f_nodes = -ff[:n_pos].reshape(-1, 3).copy()
        f_nodes[[0, 1, -2, -1]] = 0.0
        history.append(make_snapshot(env, qq, peg, target_control,
                                     it_idx=it_idx, f_nodes=f_nodes, residual=rr))

    record(0, q, f, r)

    converged = False
    for it in range(1, max_iter + 1):
        if r < tol:
            converged = True
            break

        J_ff = J[np.ix_(free, free)]
        f_free = f[free]
        scale = max(float(np.abs(np.diag(J_ff)).max()), 1.0)

        accepted = False
        for _ in range(6):
            A = J_ff + lam * scale * np.eye(J_ff.shape[0]) if lam > 0.0 else J_ff
            try:
                dq = np.linalg.solve(A, f_free)
            except np.linalg.LinAlgError:
                lam = max(lam * 10.0, 1e-10)
                continue
            r_ref = max(recent)
            guard = bool(max_node_step) and bool(obstacles)
            alpha = 1.0
            if guard:
                full = np.zeros_like(q)
                full[free] = dq
                alpha = step_cap_factor(full[:n_pos], max_node_step)
            for _ in range(12):
                q_try = q.copy()
                q_try[free] = q[free] - alpha * dq
                if guard and any_crossed(obstacles, q, q_try):
                    alpha *= 0.5
                    continue
                f_try, _ = residual(q_try, False)
                r_try = float(np.linalg.norm(f_try[free]))
                if np.isfinite(r_try) and r_try <= r_ref:
                    accepted = True
                    break
                alpha *= 0.5
            if accepted:
                break
            lam = max(lam * 10.0, 1e-8)

        if not accepted:
            q_try = q.copy()
            q_try[free] = q[free] - dq
        else:
            lam = max(lam * 0.5, 0.0)

        q = q_try
        f, J = residual(q, True)
        r = float(np.linalg.norm(f[free]))
        recent.append(r)
        if len(recent) > 8:
            recent.pop(0)
        record(it, q, f, r)

        if r < tol:
            converged = True
            break

    stable = is_stable(J, free) if converged else False
    if converged and stable:
        env.energy.commit(q, directors=env._yaw_directors(target_control))
    return history, converged, stable, tol


def draw_clipped_peg_3d(ax, peg, y_lo, y_hi, alpha=0.46, color="#94a3b8"):
    """Draw the peg cylinder trimmed to [y_lo, y_hi] so it doesn't bloat the 3D viewport."""
    theta = np.linspace(0.0, 2.0 * np.pi, 36)
    y = np.linspace(y_lo, y_hi, 2)
    T, Y = np.meshgrid(theta, y)
    X = peg.cx + peg.radius * np.cos(T)
    Z = peg.cz + peg.radius * np.sin(T)
    ax.plot_surface(X, Y, Z, color=color, alpha=alpha, linewidth=0,
                    antialiased=True, shade=True, zorder=2)


def draw_gripper_triad_3d(ax, origin, R, length=0.068, alpha=1.0, lw=2.3, ls="-", zorder=10):
    for col_idx, c in enumerate(("#ef4444", "#16a34a", "#2563eb")):
        ax.quiver(*origin, *R[:, col_idx], length=length, color=c,
                  linewidth=lw, linestyle=ls, arrow_length_ratio=0.28,
                  alpha=alpha, zorder=zorder)


def draw_ortho_view(ax, plane, h, pos_prev, peg, limits_2d, arrow_scale,
                    phase, right_origin, R_right, ghost_triad=None):
    """Draw one tight-framed orthographic projection (XZ, XY, or YZ)."""
    ax.clear()
    ax.set_facecolor("white")
    lo, hi = limits_2d
    pos = h["pos"]
    is_commit = (phase == "commit")
    show_residual = phase in ("perturb_hold", "newton")
    rod_color = "#15803d" if is_commit else ("#7c3aed" if phase == "step" else "#13658b")
    contact_active = h["contact_active"]
    contact_mask = h["contact_mask"]

    if plane == "XZ":
        a, b = 0, 2
        tag, xlabel, ylabel = "Front View (X–Z)", "x [m]", "z [m]"
    elif plane == "XY":
        a, b = 0, 1
        tag, xlabel, ylabel = "Top View (X–Y)", "x [m]", "y [m]"
    else:  # YZ
        a, b = 1, 2
        tag, xlabel, ylabel = "Side View (Y–Z)", "y [m]", "z [m]"

    if plane == "XZ":
        ax.add_patch(Circle((peg.cx, peg.cz), peg.radius,
                            fc="#cbd5e1", ec="#64748b", lw=1.2, alpha=0.85, zorder=2))
        env_color = "#ea580c" if contact_active else "#94a3b8"
        ax.add_patch(Circle((peg.cx, peg.cz), peg.radius + peg.r_rod,
                            fc="none", ec=env_color, ls="--", lw=1.1, alpha=0.9, zorder=3))
    elif plane == "XY":
        ax.add_patch(Rectangle((peg.cx - peg.radius, -1.0),
                               2.0 * peg.radius, 2.0,
                               fc="#cbd5e1", ec="#64748b", lw=1.0, alpha=0.45, zorder=2))
    else:  # YZ
        ax.add_patch(Rectangle((-1.0, peg.cz - peg.radius),
                               2.0, 2.0 * peg.radius,
                               fc="#cbd5e1", ec="#64748b", lw=1.0, alpha=0.45, zorder=2))

    # Ghost of previous equilibrium (k-1)
    if phase != "prev":
        ax.plot(pos_prev[:, a], pos_prev[:, b], lw=1.35, ls="--", color="#9ca3af", alpha=0.65, zorder=3)

    ax.plot(pos[:, a], pos[:, b], lw=2.1, color=rod_color, alpha=0.92, zorder=4)
    interior = np.arange(1, len(pos) - 1)
    if contact_mask is not None and np.any(contact_mask[interior]):
        norm_idx = interior[~contact_mask[interior]]
        touch_idx = interior[contact_mask[interior]]
        if len(norm_idx):
            ax.scatter(pos[norm_idx, a], pos[norm_idx, b], s=20, color=rod_color,
                       edgecolors="white", linewidths=0.4, zorder=6)
        ax.scatter(pos[touch_idx, a], pos[touch_idx, b], s=30, color="#ea580c",
                   edgecolors="white", linewidths=0.5, zorder=7)
    else:
        ax.scatter(pos[interior, a], pos[interior, b], s=20, color=rod_color,
                   edgecolors="white", linewidths=0.4, zorder=6)

    ax.scatter(pos[[0, -1], a], pos[[0, -1], b], s=32, marker="s", color="#111827",
               edgecolors="white", linewidths=0.45, zorder=8)

    mids = (pos[:-1] + pos[1:]) / 2.0
    take = slice(0, None, 2)
    m1_len = 0.025
    ax.quiver(mids[take, a], mids[take, b],
              m1_len * h["m1"][take, a], m1_len * h["m1"][take, b],
              angles="xy", scale_units="xy", scale=1.0,
              color="#dc2626", width=0.006, headwidth=3.5, headlength=4.0,
              alpha=0.88, zorder=9)

    triad_len = 0.044
    # Ghost of previous gripper RGB triad
    if ghost_triad is not None:
        g_orig, g_R = ghost_triad
        for col_idx, c in enumerate(("#ef4444", "#16a34a", "#2563eb")):
            vec = triad_len * g_R[:, col_idx]
            if np.hypot(vec[a], vec[b]) > 1e-4:
                ax.quiver(g_orig[a], g_orig[b], vec[a], vec[b],
                          angles="xy", scale_units="xy", scale=1.0,
                          color=c, width=0.005, headwidth=3.0, headlength=3.5,
                          alpha=0.26, zorder=8)

    # Current gripper RGB triad
    for col_idx, c in enumerate(("#ef4444", "#16a34a", "#2563eb")):
        vec = triad_len * R_right[:, col_idx]
        if np.hypot(vec[a], vec[b]) > 1e-4:
            ax.quiver(right_origin[a], right_origin[b], vec[a], vec[b],
                      angles="xy", scale_units="xy", scale=1.0,
                      color=c, width=0.0075, headwidth=3.6, headlength=4.2, zorder=10)

    if show_residual:
        f_vec = h["f_nodes"] * arrow_scale
        mags = np.hypot(f_vec[:, a], f_vec[:, b])
        mask = mags > 2e-3
        if np.any(mask):
            ax.quiver(pos[mask, a], pos[mask, b], f_vec[mask, a], f_vec[mask, b],
                      angles="xy", scale_units="xy", scale=1.0,
                      color="#ea580c", width=0.007, headwidth=3.8, headlength=4.5,
                      alpha=0.90, zorder=10)

    ax.set_xlim(lo[a], hi[a])
    ax.set_ylim(lo[b], hi[b])
    ax.set_aspect("equal", adjustable="datalim")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.tick_params(labelsize=7.5, colors="#4b5563", length=2.5, pad=2)
    ax.set_xlabel(xlabel, fontsize=8.0, color="#374151", labelpad=1.5)
    ax.set_ylabel(ylabel, fontsize=8.0, color="#374151", labelpad=1.5)
    ax.grid(True, alpha=0.18, lw=0.6)
    for spine in ax.spines.values():
        spine.set_color("#d1d5db")
        spine.set_linewidth(0.8)

    ax.text(0.025, 0.94, tag, transform=ax.transAxes, ha="left", va="top",
            fontsize=8.5, fontweight="bold", color="#111827",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#e5e7eb", alpha=0.88))


def draw_telemetry_panel(ax, h, phase, first_contact_it, delta_deg, delta_p_mm):
    """Draw a compact, non-overlapping academic legend and live contact telemetry box."""
    ax.clear()
    ax.set_facecolor("#f8fafc")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#e2e8f0")
        spine.set_linewidth(0.9)

    clr_mm = h["min_clearance"] * 1e3 if np.isfinite(h["min_clearance"]) else np.nan
    fc_val = h["contact_force"]

    if phase == "prev":
        status, st_color = "PREV EQUILIBRIUM (k−1)", "#334155"
    elif phase == "step":
        status, st_color = "BOUNDARY STEP  Δu", "#7c3aed"
    elif phase == "perturb_hold":
        status, st_color = "PERTURBED  (m = 0)", "#d97706"
    elif phase == "commit":
        status, st_color = "COMMITTED  (sym(J) ≻ 0)", "#15803d"
    elif h["contact_active"]:
        status, st_color = "CONTACT ACTIVE", "#ea580c"
    else:
        status, st_color = "FREE  (NO CONTACT)", "#13658b"

    ax.text(0.06, 0.93, status, ha="left", va="top",
            fontsize=8.4, fontweight="bold", color=st_color)
    ax.text(0.06, 0.78, f"Clearance d_min:  {clr_mm:+6.2f} mm",
            ha="left", va="top", fontsize=7.9, color="#1f2937")
    ax.text(0.06, 0.65, f"Contact Force F_c: {fc_val:6.3f} N",
            ha="left", va="top", fontsize=7.9, color="#1f2937")
    if phase in ("prev", "step", "perturb_hold"):
        step_txt = f"Step Δφ = {delta_deg:+.1f}°"
        if delta_p_mm > 0.1:
            step_txt += f", |Δp| = {delta_p_mm:.0f} mm"
        ax.text(0.06, 0.52, step_txt, ha="left", va="top", fontsize=7.5, color="#7c3aed")
    else:
        hit_txt = (f"First contact at m = {first_contact_it}"
                   if first_contact_it is not None else "No peg contact reached")
        ax.text(0.06, 0.52, hit_txt, ha="left", va="top", fontsize=7.5, color="#64748b")

    ax.plot([0.05, 0.95], [0.43, 0.43], color="#e2e8f0", lw=0.9)

    handles = [
        Line2D([0], [0], color="#13658b", lw=2.0, marker="o", ms=3.8, label="DER nodes & edges"),
        Line2D([0], [0], color="#9ca3af", lw=1.4, ls="--", label="Previous eq. (k−1)"),
        Line2D([0], [0], color="#dc2626", lw=1.8, label="Material director m₁"),
        Line2D([0], [0], color="#ea580c", lw=1.8, marker="o", ms=3.8, label="Residual −G / Contact"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.0),
              frameon=False, fontsize=7.2, handlelength=1.5, labelspacing=0.22,
              borderpad=0.3, ncol=1)


def compute_tight_limits(all_snapshots, peg):
    """Compute tight 3D and 2D bounds anchored to the rod + peg XZ cross-section only."""
    pts = []
    for h in all_snapshots:
        pos = h["pos"]
        mids = (pos[:-1] + pos[1:]) / 2.0
        pts.extend([pos, mids + 0.030 * h["m1"]])
    rod_pts = np.vstack(pts)

    r_env = peg.radius + peg.r_rod
    x_min = min(float(rod_pts[:, 0].min()), peg.cx - r_env)
    x_max = max(float(rod_pts[:, 0].max()), peg.cx + r_env)
    z_min = min(float(rod_pts[:, 2].min()), peg.cz - r_env)
    z_max = max(float(rod_pts[:, 2].max()), peg.cz + r_env)

    y_mid = 0.5 * (float(rod_pts[:, 1].min()) + float(rod_pts[:, 1].max()))
    y_half_rod = 0.5 * (float(rod_pts[:, 1].max()) - float(rod_pts[:, 1].min()))

    y_half_3d = max(y_half_rod + 0.030, 0.075)
    lo_3d = np.array([x_min - 0.014, y_mid - y_half_3d, z_min - 0.014])
    hi_3d = np.array([x_max + 0.024, y_mid + y_half_3d, z_max + 0.018])

    y_half_2d = max(y_half_rod + 0.022, 0.055)
    lo_2d = np.array([x_min - 0.018, y_mid - y_half_2d, z_min - 0.018])
    hi_2d = np.array([x_max + 0.028, y_mid + y_half_2d, z_max + 0.022])

    return (lo_3d, hi_3d), (lo_2d, hi_2d)


def save_newton_gif(path, prev_snap, step_snaps, history, peg, converged, stable, tol,
                    delta_deg, delta_p_mm, args):
    all_snaps = [prev_snap, *step_snaps, *history]
    (lo_3d, hi_3d), (lo_2d, hi_2d) = compute_tight_limits(all_snaps, peg)
    z_floor = lo_3d[2] - 0.004
    peg_y3d = (lo_3d[1] + 0.004, hi_3d[1] - 0.004)

    f0_max = max(float(np.linalg.norm(history[0]["f_nodes"], axis=1).max()), 1e-12)
    arrow_scale = 0.078 / f0_max

    its = [h["it"] for h in history]
    res = [max(h["residual"], 1e-16) for h in history]
    contact_its = [h["it"] for h in history if h["contact_active"]]
    first_contact_it = contact_its[0] if contact_its else None

    pos_prev = prev_snap["pos"]
    right_prev = prev_snap["ctrl"][6:]
    R_prev = gripper_rotation(*right_prev[3:])

    # Build explicit animation timeline:
    # (phase, snapshot, newton_idx_or_None, repeat_frames, progress_frac)
    timeline = [("prev", prev_snap, None, args.hold_prev, 0.0)]
    n_mid = len(step_snaps)
    for k, snap in enumerate(step_snaps, start=1):
        timeline.append(("step", snap, None, 2, k / (n_mid + 1)))

    timeline.append(("perturb_hold", history[0], 0, args.hold_perturb, 1.0))
    for idx in range(1, len(history)):
        h = history[idx]
        rep = 12 if (first_contact_it is not None and h["it"] == first_contact_it) else 8
        timeline.append(("newton", h, idx, rep, 1.0))

    if converged and stable:
        timeline.append(("commit", history[-1], len(history) - 1, 26, 1.0))

    fig_w, fig_h = 13.2, 6.9
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    gs_outer = GridSpec(2, 2, width_ratios=[1.38, 1.0], height_ratios=[2.35, 1.0],
                        wspace=0.14, hspace=0.18,
                        left=0.01, right=0.985, top=0.915, bottom=0.075)

    ax_res = fig.add_subplot(gs_outer[1, 0], zorder=5)
    pr = ax_res.get_position()
    ax_res.set_position([0.068, pr.y0, pr.width - 0.058, pr.height])

    p3 = gs_outer[0, 0].get_position(fig)
    xc = 0.5 * (p3.x0 + p3.x1)
    yc = 0.5 * (p3.y0 + p3.y1) + 0.01
    box_in = 6.6
    w_fig = box_in / fig_w
    h_fig = box_in / fig_h
    ax3d = fig.add_axes([xc - 0.5 * w_fig, yc - 0.5 * h_fig, w_fig, h_fig],
                        projection="3d", zorder=1)
    ax3d.set_anchor("C")

    gs_right_top = gs_outer[0, 1].subgridspec(2, 1, hspace=0.26)
    ax_xz = fig.add_subplot(gs_right_top[0, 0], zorder=5)
    ax_xy = fig.add_subplot(gs_right_top[1, 0], zorder=5)

    gs_right_bot = gs_outer[1, 1].subgridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.20)
    ax_yz = fig.add_subplot(gs_right_bot[0, 0], zorder=5)
    ax_tel = fig.add_subplot(gs_right_bot[0, 1], zorder=5)

    writer = PillowWriter(fps=10)
    with writer.saving(fig, str(path), dpi=args.dpi):
        for phase, h, idx, repeats, frac in timeline:
            pos = h["pos"]
            right_cur = h["ctrl"][6:]
            R_cur = gripper_rotation(*right_cur[3:])
            ghost_triad = None if phase == "prev" else (right_prev[:3], R_prev)
            is_commit = (phase == "commit")
            show_residual = phase in ("perturb_hold", "newton")

            # --- Global Banner ---
            if phase == "prev":
                banner = "Previous Committed Equilibrium (k−1)   ·   u_{k−1}   ·   No Contact"
                banner_color = "#334155"
            elif phase == "step":
                banner = f"Apply Boundary Control Step Δu:  u_{{k−1}} → u_k  (Δφ = {frac * delta_deg:+.0f}°)"
                banner_color = "#7c3aed"
            elif phase == "perturb_hold":
                banner = f"Boundary Step Applied (m = 0)   ·   ||G(y, z)|| = {h['residual']:.2e}   ·   Free DOFs Unrelaxed"
                banner_color = "#d97706"
            elif phase == "commit":
                banner = "Quasi-Static Equilibrium Accepted   →   Commit Frame State (a₁, τ_ref, φ̃)"
                banner_color = "#15803d"
            else:
                tag = "  ·  Contact Engaged" if h["contact_active"] else "  ·  No Contact"
                banner = f"Newton Iterate  m = {h['it']}   ·   ||G(y, z)|| = {h['residual']:.2e}{tag}"
                banner_color = "#ea580c" if h["contact_active"] else "#111827"
            fig.suptitle(banner, fontsize=12.8, fontweight="bold", color=banner_color, y=0.97)

            # --- Top-Left: Centered Hero 3D Overview ---
            ax3d.clear()
            ax3d.set_facecolor("none")
            ax3d.set_axis_off()
            ax3d.set_box_aspect(hi_3d - lo_3d, zoom=args.zoom)
            ax3d.view_init(elev=22, azim=-74)
            ax3d.set_proj_type("ortho")
            ax3d.set(xlim=(lo_3d[0], hi_3d[0]),
                     ylim=(lo_3d[1], hi_3d[1]),
                     zlim=(lo_3d[2], hi_3d[2]))

            draw_clipped_peg_3d(ax3d, peg, peg_y3d[0], peg_y3d[1], alpha=0.46, color="#94a3b8")
            ax3d.plot([peg.cx, peg.cx], [peg_y3d[0], peg_y3d[1]], [z_floor, z_floor],
                      lw=5.0, color="#cbd5e1", alpha=0.35, solid_capstyle="round")
            ax3d.plot(pos[:, 0], pos[:, 1], np.full(len(pos), z_floor),
                      lw=2.0, color="#cbd5e1", alpha=0.40)

            if phase != "prev":
                ax3d.plot(*pos_prev.T, lw=1.6, ls="--", color="#9ca3af", alpha=0.60)

            rod_color = "#15803d" if is_commit else ("#7c3aed" if phase == "step" else "#13658b")
            ax3d.plot(*pos.T, lw=2.6, color=rod_color, alpha=0.92, zorder=4)
            interior = np.arange(1, len(pos) - 1)
            cmask = h["contact_mask"]
            if cmask is not None and np.any(cmask[interior]):
                norm_i = interior[~cmask[interior]]
                touch_i = interior[cmask[interior]]
                if len(norm_i):
                    ax3d.scatter(*pos[norm_i].T, s=30, color=rod_color,
                                 edgecolors="white", linewidths=0.45, depthshade=False, zorder=6)
                ax3d.scatter(*pos[touch_i].T, s=42, color="#ea580c",
                             edgecolors="white", linewidths=0.5, depthshade=False, zorder=7)
            else:
                ax3d.scatter(*pos[interior].T, s=30, color=rod_color,
                             edgecolors="white", linewidths=0.45, depthshade=False, zorder=6)

            ax3d.scatter(*pos[[0, -1]].T, s=54, marker="s", color="#111827",
                         edgecolors="white", linewidths=0.5, depthshade=False, zorder=8)

            mids = (pos[:-1] + pos[1:]) / 2.0
            take = slice(0, None, 2)
            ax3d.quiver(*mids[take].T, *h["m1"][take].T, length=0.032,
                        color="#dc2626", arrow_length_ratio=0.30, linewidth=1.55,
                        alpha=0.92, zorder=9)

            # Ghost old RGB triad + live moving/current RGB triad
            if ghost_triad is not None:
                draw_gripper_triad_3d(ax3d, right_prev[:3], R_prev, length=0.064,
                                      alpha=0.25, lw=1.4, ls="--", zorder=8)
            draw_gripper_triad_3d(ax3d, right_cur[:3], R_cur, length=0.068,
                                  alpha=1.0, lw=2.4, zorder=11)

            if show_residual:
                f_vec = h["f_nodes"] * arrow_scale
                mags = np.linalg.norm(f_vec, axis=1)
                mask = mags > 2e-3
                if np.any(mask):
                    ax3d.quiver(*pos[mask].T, *f_vec[mask].T, color="#ea580c",
                                linewidth=2.0, arrow_length_ratio=0.30, alpha=0.92, zorder=10)

            # --- Right Column: Synced Tight Orthographic 3-Views ---
            for ax_v, plane in ((ax_xz, "XZ"), (ax_xy, "XY"), (ax_yz, "YZ")):
                draw_ortho_view(ax_v, plane, h, pos_prev, peg, (lo_2d, hi_2d),
                                arrow_scale, phase, right_cur[:3], R_cur,
                                ghost_triad=ghost_triad)

            # --- Bottom-Right: Live Telemetry & Legend ---
            draw_telemetry_panel(ax_tel, h, phase, first_contact_it, delta_deg, delta_p_mm)

            # --- Bottom-Left: Residual Convergence Curve ---
            ax_res.clear()
            ax_res.set_facecolor("white")
            if idx is not None and first_contact_it is not None and h["it"] >= first_contact_it:
                ax_res.axvspan(first_contact_it - 0.35, max(its) + 0.5,
                               color="#fed7aa", alpha=0.35, zorder=1)
                ax_res.axvline(first_contact_it, color="#ea580c", ls=":", lw=1.2, zorder=2)
                ax_res.text(first_contact_it + 0.15, max(res) * 1.9,
                            f"Contact (m={first_contact_it})",
                            ha="left", va="top", fontsize=8.0, fontweight="bold", color="#c2410c")

            ax_res.semilogy(its, res, color="#cbd5e1", lw=1.6, ls="--", zorder=3)
            if idx is not None:
                ax_res.semilogy(its[:idx + 1], res[:idx + 1], color="#13658b",
                                lw=2.2, marker="o", ms=4.2, zorder=4)
                dot_color = "#15803d" if is_commit else ("#d97706" if phase == "perturb_hold" else "#ea580c")
                ax_res.scatter([its[idx]], [res[idx]], color=dot_color, s=66, zorder=6)
            else:
                msg = "Equilibrium at u_{k−1} (||G|| < tol)" if phase == "prev" else "Stepping boundary u_{k−1} → u_k ..."
                msg_c = "#334155" if phase == "prev" else "#7c3aed"
                ax_res.text(0.5, 0.52, msg, transform=ax_res.transAxes, ha="center", va="center",
                            fontsize=9.0, fontweight="bold", color=msg_c,
                            bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec=msg_c, lw=1.0))

            ax_res.axhline(tol, color="#15803d", ls=":", lw=1.4, zorder=2)
            ax_res.text(max(its) + 0.3, tol * 1.45, f"tol = {tol:.0e}",
                        ha="right", va="bottom", fontsize=8.0, color="#15803d")

            ax_res.set_xlim(-0.4, max(its) + 0.5)
            ax_res.set_ylim(min(min(res), tol) * 0.25, max(res) * 4.5)
            ax_res.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
            ax_res.set_xlabel("Newton Iteration m", fontsize=9.0, color="#374151")
            ax_res.set_ylabel("||G(y, z)||", fontsize=9.0, color="#374151")
            ax_res.tick_params(labelsize=8.0, colors="#4b5563")
            ax_res.grid(True, which="major", alpha=0.22)
            ax_res.spines["top"].set_visible(False)
            ax_res.spines["right"].set_visible(False)

            if is_commit:
                ax_res.text(0.52, 0.25, "sym(J) ≻ 0  ·  Commit Frame State",
                            transform=ax_res.transAxes, ha="center", va="center",
                            fontsize=8.8, fontweight="bold", color="#15803d",
                            bbox=dict(boxstyle="round,pad=0.35", fc="#dcfce7",
                                      ec="#15803d", lw=1.1))

            for _ in range(repeats):
                writer.grab_frame()
    plt.close(fig)


def main():
    args = parse_args()
    cfg = load_config(ROOT / "configs/task_shape_pegs_3d.yaml")
    cfg.peg.enabled = False
    cfg.rod.material = "soft_strip"
    env = build_env(cfg)

    span = 0.93 * env.rod_length
    tilt = np.deg2rad(12.0)
    left = np.array([0.0, 0.0, 0.0, 0.0, -tilt, 0.0])
    pose = rotation_path([span, 0.0, 0.0], tilt, +1, float(cfg.env.ph_eps))
    peg = PegObstacle(span / 2, 0.0, -0.044, cfg.peg.radius, cfg.peg.half_length_y,
                      env.R_outer, env.nv, env.deltaL, k_contact=cfg.peg.k_contact,
                      smoothing=cfg.peg.smoothing, samples_per_edge=cfg.peg.samples_per_edge)

    # 1. Settle initial rod without peg, then add peg
    env.reset()
    rest = env.u_prev.copy()
    init_ctrl = np.r_[left, pose(0.0)]
    for s in np.linspace(0, 1, 21):
        env.settle(rest + s * (init_ctrl - rest))
    env.add_obstacle(peg)

    # 2. Smoothly rotate up to s_start while strictly keeping a visible pre-contact gap
    actual_s_start = 0.0
    for s in np.linspace(0.0, args.s_start, 25)[1:]:
        prev_state = env.get_state()
        env.step(np.r_[left, pose(s)])
        clr = peg.report(env.q, dense_samples=64)["min_clearance"]
        if clr < args.min_init_gap:
            env.set_state(prev_state)
            break
        actual_s_start = float(s)

    prev_ctrl = np.r_[left, pose(actual_s_start)]
    q_prev = env.q.copy()
    prev_snap = make_snapshot(env, q_prev, peg, prev_ctrl)
    print(f"Pre-jump state (k-1): s={actual_s_start:.2f}, "
          f"min_clearance={prev_snap['min_clearance'] * 1e3:.2f} mm (no contact)")

    # 3. Build intermediate animation snapshots for the boundary step u_{k-1} -> u_k
    step_snaps = []
    for frac in np.linspace(0.0, 1.0, args.step_frames + 1)[1:-1]:
        s_t = actual_s_start + frac * (args.s_target - actual_s_start)
        right_t = pose(s_t).copy()
        right_t[0] += frac * args.dx
        right_t[1] += frac * args.dy
        right_t[2] += frac * args.dz
        ctrl_t = np.r_[left, right_t]
        q_t = env._apply_boundary(q_prev.copy(), env._control_node_from_pose(ctrl_t))
        step_snaps.append(make_snapshot(env, q_t, peg, ctrl_t))

    # 4. Single large boundary step into peg contact
    right_target = pose(args.s_target).copy()
    right_target[0] += args.dx
    right_target[1] += args.dy
    right_target[2] += args.dz
    target_ctrl = np.r_[left, right_target]

    delta_deg = 180.0 * (args.s_target - actual_s_start)
    delta_p_mm = float(np.linalg.norm([args.dx, args.dy, args.dz])) * 1e3

    history, converged, stable, tol = trace_newton_solve(
        env, target_ctrl, peg, max_iter=args.max_iter
    )
    contact_its = [h["it"] for h in history if h["contact_active"]]
    print(
        f"Newton trace: {len(history) - 1} iters, converged={converged}, stable={stable}, "
        f"step=({delta_deg:+.1f} deg, {delta_p_mm:.1f} mm), "
        f"m0_clr={history[0]['min_clearance'] * 1e3:.2f} mm, "
        f"first_contact={contact_its[0] if contact_its else None}, "
        f"final_Fc={history[-1]['contact_force']:.3f} N"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_newton_gif(args.out, prev_snap, step_snaps, history, peg, converged, stable, tol,
                    delta_deg, delta_p_mm, args)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
    # python scripts/demo_single_newton.py --dx -0.020 --dz 0.015 --hold-perturb 30