from pathlib import Path
from io import BytesIO
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"


def make_gripper_bc_gif(path: Path = Path("anim_gripper_bc_horizontal.gif")):
    def rodrigues(v, axis, angle):
        nrm = np.linalg.norm(axis)
        if nrm < 1e-12:
            return v.copy()
        k = axis / nrm
        return (v * np.cos(angle)
                + np.cross(k, v) * np.sin(angle)
                + k * np.dot(k, v) * (1.0 - np.cos(angle)))

    def parallel_transport(v, t0, t1):
        t0 = t0 / np.linalg.norm(t0)
        t1 = t1 / np.linalg.norm(t1)
        c = np.cross(t0, t1)
        s = np.linalg.norm(c)
        if s < 1e-12:
            return v.copy()
        ang = np.arctan2(s, np.dot(t0, t1))
        return rodrigues(v, c / s, ang)

    def signed_angle_about(t, a, b):
        return float(np.arctan2(np.dot(t, np.cross(a, b)), np.dot(a, b)))

    def gripper_frame(alpha, beta, gamma):
        # Exact match to R = R_z(alpha) R_y(-beta) R_x(gamma) = [t, m1, m2]
        t = np.array([np.cos(alpha) * np.cos(beta),
                      np.sin(alpha) * np.cos(beta),
                      np.sin(beta)])
        n = np.array([-np.sin(alpha), np.cos(alpha), 0.0])
        b_n = np.cross(t, n)
        m1 = np.cos(gamma) * n + np.sin(gamma) * b_n
        m2 = np.cross(t, m1)
        return t, n, b_n, m1, m2

    def smoothstep(u):
        u = np.clip(u, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    def pulse_out_and_back(u):
        if u < 0.40:
            return smoothstep(u / 0.40)
        elif u < 0.60:
            return 1.0
        else:
            return 1.0 - smoothstep((u - 0.60) / 0.40)

    FPS = 25
    N_TOTAL = 225

    alpha_single = np.deg2rad(42.0)
    beta_single = np.deg2rad(35.0)
    gamma_single = np.deg2rad(55.0)

    alpha_full = np.deg2rad(36.0)
    beta_full = np.deg2rad(32.0)
    gamma_full = np.deg2rad(46.0)

    traj = []
    t_prev = np.array([1.0, 0.0, 0.0])
    a1_curr = np.array([0.0, 1.0, 0.0])

    for f in range(N_TOTAL):
        if f < 15:
            phase_id = 0
            alpha, beta, gamma = 0.0, 0.0, 0.0
        elif f < 60:
            phase_id = 1
            s = pulse_out_and_back((f - 15) / 44.0)
            alpha, beta, gamma = alpha_single * s, 0.0, 0.0
        elif f < 105:
            phase_id = 2
            s = pulse_out_and_back((f - 60) / 44.0)
            alpha, beta, gamma = 0.0, beta_single * s, 0.0
        elif f < 150:
            phase_id = 3
            s = pulse_out_and_back((f - 105) / 44.0)
            alpha, beta, gamma = 0.0, 0.0, gamma_single * s
        elif f < 210:
            phase_id = 4
            u = (f - 150) / 59.0
            s = smoothstep(min(1.0, u / 0.50))
            alpha, beta, gamma = alpha_full * s, beta_full * s, gamma_full * s
        else:
            phase_id = 5
            s = smoothstep((f - 210) / 14.0)
            alpha = alpha_full * (1.0 - s)
            beta = beta_full * (1.0 - s)
            gamma = gamma_full * (1.0 - s)

        t, n, bn, m1, m2 = gripper_frame(alpha, beta, gamma)
        a1_curr = parallel_transport(a1_curr, t_prev, t)
        a1_curr -= np.dot(a1_curr, t) * t
        a1_curr /= np.linalg.norm(a1_curr)
        t_prev = t.copy()

        phi_tilde = signed_angle_about(t, n, a1_curr)
        theta = gamma - phi_tilde
        traj.append((phase_id, alpha, beta, gamma, t, n, bn, a1_curr.copy(), m1, m2, phi_tilde, theta))

    fig = plt.figure(figsize=(11.0, 4.70), dpi=145, facecolor="white")
    ax3d = fig.add_axes([0.00, 0.02, 0.58, 0.85], projection="3d")
    ax_cs = fig.add_axes([0.60, 0.11, 0.38, 0.72])
    banner_txt = fig.text(0.50, 0.945, "", fontsize=12.6, fontweight="bold",
                          ha="center", va="center", family="sans-serif", color="#111827")
    e_bar = 0.52

    def add_3d_box(ax, origin, u_ax, v_ax, w_ax, lu, lv, lw, fc="#cbd5e1", ec="#475569", alpha=0.26):
        corners = [origin + su * lu * u_ax + sv * lv * v_ax + sw * lw * w_ax
                   for su in (0, 1) for sv in (-0.5, 0.5) for sw in (-0.5, 0.5)]
        c = np.array(corners)
        faces = [
            [c[0], c[1], c[3], c[2]], [c[4], c[5], c[7], c[6]],
            [c[0], c[1], c[5], c[4]], [c[2], c[3], c[7], c[6]],
            [c[0], c[2], c[6], c[4]], [c[1], c[3], c[7], c[5]],
        ]
        ax.add_collection3d(Poly3DCollection(faces, facecolors=fc, edgecolors=ec, linewidths=0.75, alpha=alpha, zorder=4))

    def draw_horizontal_gripper(ax, t, m1, m2):
        # Jaws placed horizontally along +/- m1 (left & right), thin vertically along m2
        for sgn in (-1.0, +1.0):
            add_3d_box(ax, -0.20 * t + sgn * 0.125 * m1, t, m1, m2,
                       lu=0.44, lv=0.044, lw=0.032, fc="#cbd5e1", ec="#475569", alpha=0.26)
        add_3d_box(ax, 0.24 * t, t, m1, m2, lu=0.065, lv=0.295, lw=0.055, fc="#94a3b8", ec="#334155", alpha=0.40)
        add_3d_box(ax, 0.305 * t, t, m1, m2, lu=0.11, lv=0.11, lw=0.065, fc="#64748b", ec="#334155", alpha=0.46)

    def draw_angle_sector_3d(ax, center, u0, u1, radius, color, label, lbl_offset=np.zeros(3), lbl_scale=1.36):
        ang = float(np.arccos(np.clip(np.dot(u0, u1), -1.0, 1.0)))
        if ang < np.deg2rad(2.5):
            return
        axis = np.cross(u0, u1)
        if np.linalg.norm(axis) < 1e-10:
            return
        arc_pts = np.array([center + radius * rodrigues(u0, axis, s) for s in np.linspace(0.0, ang, 28)])
        ax.plot(*arc_pts.T, color=color, lw=2.5, zorder=11)
        ax.add_collection3d(Poly3DCollection([np.vstack([center, arc_pts, center])],
                                             facecolors=color, edgecolors="none", alpha=0.22, zorder=6))
        lbl_pos = center + (radius * lbl_scale) * rodrigues(u0, axis, 0.5 * ang) + lbl_offset
        ax.text(*lbl_pos, label, color=color, fontsize=11.8, fontweight="bold", ha="center", va="center", zorder=12)

    def update(f):
        phase_id, alpha, beta, gamma, t, n, bn, a1, m1, m2, phi_tilde, theta = traj[f]
        titles = {
            0: (r"Initial Horizontal Pose:  $\mathbf{u}=(\mathbf{p},0,0,0),\;\mathbf{R}=\mathbf{I}_3\;\Rightarrow\;[\mathbf{t},\mathbf{m}_1,\mathbf{m}_2]=[\mathbf{e}_x,\mathbf{e}_y,\mathbf{e}_z]$", "#111827"),
            1: (rf"1. Yaw Only ($\alpha = {np.rad2deg(alpha):4.1f}^\circ$):  $\mathbf{{R}} = \mathbf{{R}}_z(\alpha)$   (about $\mathbf{{e}}_z$, then return)", "#1749a0"),
            2: (rf"2. Pitch Only ($\beta = {np.rad2deg(beta):4.1f}^\circ$):  $\mathbf{{R}} = \mathbf{{R}}_y(-\beta)$   (elevation $+\beta$, $\tilde{{\varphi}}=0$, then return)", "#16a34a"),
            3: (rf"3. Roll Only ($\gamma = {np.rad2deg(gamma):4.1f}^\circ$):  $\mathbf{{R}} = \mathbf{{R}}_x(\gamma)$   (about $\mathbf{{t}}$, $\theta^{{N-2}}=\gamma$, then return)", "#dc2626"),
            4: (rf"4. Full Formula:  $\mathbf{{R}} = \mathbf{{R}}_z(\alpha)\mathbf{{R}}_y(-\beta)\mathbf{{R}}_x(\gamma)$   $(\alpha={np.rad2deg(alpha):.0f}^\circ,\;\beta={np.rad2deg(beta):.0f}^\circ,\;\gamma={np.rad2deg(gamma):.0f}^\circ)$", "#17324d"),
            5: (r"Reset to Horizontal World Frame:  $(\alpha, \beta, \gamma) \to (0^\circ, 0^\circ, 0^\circ)$", "#475569"),
        }
        banner_txt.set_text(titles[phase_id][0])
        banner_txt.set_color(titles[phase_id][1])

        ax3d.clear()
        ax3d.set_facecolor("white")
        ax3d.set_axis_off()
        ax3d.set_box_aspect([1.22, 1.22, 1.08], zoom=1.32)
        ax3d.view_init(elev=23, azim=-126)
        ax3d.set_proj_type("ortho")
        ax3d.set_xlim(-0.78, 0.88)
        ax3d.set_ylim(-0.72, 0.90)
        ax3d.set_zlim(-0.54, 0.84)

        origin = np.zeros(3)
        ax_len = 0.76
        for vec, lbl, off in (
            (np.array([1.0, 0.0, 0.0]), r"$\mathbf{e}_x$", np.array([0.08, -0.03, -0.03])),
            (np.array([0.0, 1.0, 0.0]), r"$\mathbf{e}_y$", np.array([-0.04, 0.09, -0.02])),
            (np.array([0.0, 0.0, 1.0]), r"$\mathbf{e}_z$", np.array([0.0, 0.0, 0.07])),
        ):
            ax3d.quiver(*origin, *vec, length=ax_len, color="#111827", lw=2.2, arrow_length_ratio=0.13, zorder=7)
            neg = -0.34 * vec
            ax3d.plot([neg[0], 0], [neg[1], 0], [neg[2], 0], color="#9ca3af", ls=":", lw=1.0, zorder=2)
            ax3d.text(*(ax_len * vec + off), lbl, color="#111827", fontsize=13.5, fontweight="bold", ha="center", va="center", zorder=12)

        c_ang = np.linspace(0, 2 * np.pi, 72)
        ax3d.plot(0.46 * np.cos(c_ang), 0.46 * np.sin(c_ang), np.zeros_like(c_ang), color="#cbd5e1", ls="--", lw=0.9, zorder=1)

        x_nm2, x_nm1 = -0.5 * e_bar * t, +0.5 * e_bar * t
        p_tail = x_nm2 - 0.36 * t + np.array([-0.14, 0.14, -0.14])
        rod_pts = np.array([(1 - s)**2 * p_tail + 2 * (1 - s) * s * (x_nm2 - 0.20 * t) + s**2 * x_nm2
                            for s in np.linspace(0, 1, 22)])
        ax3d.plot(*rod_pts.T, color="#64748b", lw=2.2, alpha=0.55, zorder=3)
        ax3d.plot([x_nm2[0], x_nm1[0]], [x_nm2[1], x_nm1[1]], [x_nm2[2], x_nm1[2]], color="#111827", lw=4.0, zorder=8)
        ax3d.scatter(*np.vstack([x_nm2, x_nm1]).T, s=58, color="#111827", edgecolors="white", lw=0.8, depthshade=False, zorder=10)
        ax3d.text(*(x_nm2 + np.array([-0.05, 0.06, -0.12])), r"$\mathbf{x}_{N-2}$", fontsize=11.5, color="#111827", ha="center")
        ax3d.text(*(x_nm1 + 0.06 * t + np.array([0.04, -0.06, -0.13])), r"$\mathbf{x}_{N-1}$", fontsize=11.5, color="#111827", ha="center")

        draw_horizontal_gripper(ax3d, t, m1, m2)

        if phase_id in (1, 4) and alpha > np.deg2rad(2.5):
            t_xy = np.array([np.cos(alpha), np.sin(alpha), 0.0])
            draw_angle_sector_3d(ax3d, origin, np.array([1.0, 0.0, 0.0]), t_xy, 0.38, "#1749a0",
                                 rf"$\alpha={np.rad2deg(alpha):.0f}^\circ$", np.array([0.12, -0.02, -0.13]), 1.48)
            if phase_id == 4 and beta > np.deg2rad(2.5):
                t_tip, t_proj = 0.44 * t, 0.44 * np.cos(beta) * t_xy
                ax3d.plot([t_tip[0], t_proj[0]], [t_tip[1], t_proj[1]], [t_tip[2], t_proj[2]], color="#16a34a", ls=":", lw=1.3, zorder=8)
                ax3d.plot([0, t_proj[0]], [0, t_proj[1]], [0, 0], color="#1749a0", ls="--", lw=1.3, zorder=8)

        if phase_id in (2, 4) and beta > np.deg2rad(2.5):
            t_xy = np.array([np.cos(alpha), np.sin(alpha), 0.0])
            draw_angle_sector_3d(ax3d, origin, t_xy, t, 0.42, "#16a34a",
                                 rf"$\beta={np.rad2deg(beta):.0f}^\circ$", np.array([0.09, -0.06, 0.03]), 1.44)

        if phase_id in (3, 4) and gamma > np.deg2rad(2.5):
            g_off = np.array([-0.06, 0.03, 0.06]) if phase_id == 4 else np.array([0.0, 0.04, 0.04])
            draw_angle_sector_3d(ax3d, origin, n, m1, 0.33, "#dc2626",
                                 rf"$\gamma={np.rad2deg(gamma):.0f}^\circ$", g_off, 1.44 if phase_id == 4 else 1.38)

        v_len = 0.45
        ax3d.quiver(*origin, *n, length=v_len, color="#16a34a", lw=2.8, arrow_length_ratio=0.18, zorder=9)
        ax3d.quiver(*origin, *a1, length=0.41 if np.linalg.norm(a1 - n) < 0.08 else v_len, color="#1749a0", lw=2.8, arrow_length_ratio=0.18, zorder=10)
        ax3d.quiver(*origin, *m1, length=0.37 if np.linalg.norm(m1 - n) < 0.08 else v_len, color="#dc2626", lw=3.0, arrow_length_ratio=0.18, zorder=11)
        ax3d.quiver(*origin, *t, length=0.44, color="#0f766e", lw=2.3, arrow_length_ratio=0.18, zorder=9)

        an_close = np.linalg.norm(a1 - n) < 0.08
        mn_close = np.linalg.norm(m1 - n) < 0.08
        if an_close and mn_close:
            tip = v_len * n
            for dz, lbl, col in ((0.14, r"$\mathbf{m}_1$", "#dc2626"), (0.05, r"$\mathbf{a}_1$", "#1749a0"), (-0.05, r"$\mathbf{n}$", "#16a34a")):
                ax3d.text(*(tip + np.array([0.0, 0.05, dz])), lbl, color=col, fontsize=13, fontweight="bold", ha="center", va="center", zorder=12)
        elif an_close:
            ax3d.text(*((v_len + 0.08) * m1 + np.array([0.0, 0.03, 0.04])), r"$\mathbf{m}_1$", color="#dc2626", fontsize=13.5, fontweight="bold", ha="center", va="center", zorder=12)
            tip = v_len * n
            ax3d.text(*(tip + np.array([0.0, 0.05, 0.05])), r"$\mathbf{a}_1$", color="#1749a0", fontsize=13, fontweight="bold", ha="center", va="center", zorder=12)
            ax3d.text(*(tip + np.array([0.0, 0.05, -0.05])), r"$\mathbf{n}$", color="#16a34a", fontsize=13, fontweight="bold", ha="center", va="center", zorder=12)
        else:
            ax3d.text(*((v_len + 0.09) * m1 + np.array([0.02, 0.01, 0.08])), r"$\mathbf{m}_1$", color="#dc2626", fontsize=13.5, fontweight="bold", ha="center", va="center", zorder=12)
            ax3d.text(*((v_len + 0.08) * a1 + np.array([0.05, -0.03, 0.03])), r"$\mathbf{a}_1$", color="#1749a0", fontsize=13.5, fontweight="bold", ha="center", va="center", zorder=12)
            ax3d.text(*((v_len + 0.08) * n + np.array([0.02, 0.05, -0.06])), r"$\mathbf{n}$", color="#16a34a", fontsize=13.5, fontweight="bold", ha="center", va="center", zorder=12)

        ax3d.text(*(0.46 * t + np.array([0.02, -0.03, 0.07])), r"$\mathbf{t}$", color="#0f766e", fontsize=13, fontweight="bold", ha="center", va="center", zorder=12)

        # Cross-Section View along t^{N-2}
        ax_cs.clear()
        ax_cs.set_facecolor("white")
        ax_cs.set_xlim(-1.42, 1.54)
        ax_cs.set_ylim(-1.38, 1.44)
        ax_cs.set_aspect("equal")
        ax_cs.axis("off")
        ax_cs.set_title(r"Cross-Section View (along $\mathbf{t}^{N-2}$)", fontsize=12.5, fontweight="bold", color="#111827", pad=4, family="sans-serif")
        ax_cs.add_patch(Circle((0, 0), 1.0, facecolor="#f8fafc", edgecolor="#94a3b8", lw=1.6, zorder=1))
        ax_cs.scatter([0], [0], s=65, facecolor="white", edgecolor="#111827", lw=2.0, zorder=10)
        ax_cs.scatter([0], [0], s=14, color="#111827", zorder=11)
        ax_cs.text(-0.08, -0.13, r"$\mathbf{t}^{N-2}$", fontsize=12.5, color="#111827", ha="right", va="top")

        def draw_cs_vec(ang, color, label, r_lbl=1.24, vec_len=0.98):
            vx, vy = vec_len * np.cos(ang), vec_len * np.sin(ang)
            ax_cs.add_patch(FancyArrowPatch((0, 0), (vx, vy), arrowstyle="-|>,head_length=8,head_width=5", color=color, lw=2.8, zorder=7))
            ax_cs.text(r_lbl * np.cos(ang), r_lbl * np.sin(ang), label, color=color, fontsize=13, fontweight="bold", ha="center", va="center")

        draw_cs_vec(0.0, "#16a34a", r"$\mathbf{n}(\mathbf{t})$", r_lbl=1.28, vec_len=1.00)
        draw_cs_vec(phi_tilde, "#1749a0", r"$\mathbf{a}_1^{N-2}$", r_lbl=1.25 if abs(phi_tilde) > 0.14 else 1.24, vec_len=0.96 if abs(phi_tilde) > 0.14 else 0.84)
        if abs(phi_tilde) <= 0.14:
            ax_cs.texts[-1].set_position((1.16, -0.23))
        draw_cs_vec(gamma, "#dc2626", r"$\mathbf{m}_1^{N-2}$", r_lbl=1.25 if abs(gamma) > 0.14 else 1.22, vec_len=0.98 if abs(gamma) > 0.14 else 0.70)
        if abs(gamma) <= 0.14:
            ax_cs.texts[-1].set_position((1.12, 0.23))

        def draw_cs_arc(a_start, a_end, radius, color, label, r_txt):
            if abs(a_end - a_start) < np.deg2rad(3.0):
                return
            ts = np.linspace(a_start, a_end, 35)
            ax_cs.plot(radius * np.cos(ts), radius * np.sin(ts), color=color, lw=2.1, zorder=5)
            mid_a = 0.5 * (a_start + a_end)
            ax_cs.text(r_txt * np.cos(mid_a), r_txt * np.sin(mid_a), label, color=color, fontsize=12, fontweight="bold", ha="center", va="center")

        draw_cs_arc(0.0, phi_tilde, 0.42, "#1749a0", r"$\tilde{\varphi}$", 0.56)
        draw_cs_arc(phi_tilde, gamma, 0.65, "#dc2626", r"$\theta^{N-2}$", 0.81)
        draw_cs_arc(0.0, gamma, 1.07, "#16a34a", r"$\gamma$", 1.19)

        ax_cs.text(
            0.0, -1.26,
            rf"$\theta^{{N-2}} = \gamma - \tilde{{\varphi}} = {np.rad2deg(gamma):4.1f}^\circ - ({np.rad2deg(phi_tilde):+4.1f}^\circ) = {np.rad2deg(theta):4.1f}^\circ$",
            fontsize=11.5, color="#111827", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.34", fc="#f8fafc", ec="#cbd5e1", lw=0.9)
        )

    pil_frames = []
    for f in range(N_TOTAL):
        update(f)
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=145)
        buf.seek(0)
        pil_frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=256))

    pil_frames[0].save(path, save_all=True, append_images=pil_frames[1:],
                       duration=int(round(1000 / FPS)), loop=0, optimize=False)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="GIF of the gripper boundary condition (slides).")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parents[1] / "gripper_bc" / "anim_gripper_bc_horizontal.gif",
                    help="output GIF (default: media/gripper_bc/anim_gripper_bc_horizontal.gif)")
    out = ap.parse_args().out
    out.parent.mkdir(parents=True, exist_ok=True)
    make_gripper_bc_gif(out)