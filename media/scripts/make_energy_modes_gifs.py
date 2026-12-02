"""
Generate 3 seamless-looping animated GIFs for Slide 10 (Discrete Elastic Energy):
  1. anim_stretching.gif  - 2 nodes oscillating like a spring vs. rest length
  2. anim_bending.gif     - 3 nodes flexing with dynamic turning angle phi_i
  3. anim_twisting.gif    - 2 cross-sections twisting with dynamic angle tau_i

Usage:
    python media/scripts/make_energy_modes_gifs.py [--out DIR]     (default: media/energy_modes)
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Ellipse, FancyArrowPatch
from matplotlib.animation import FuncAnimation, PillowWriter

# Match LaTeX/TikZ styling from the slide deck
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"

OUT_DIR = Path(__file__).resolve().parents[1] / "energy_modes"     # media/energy_modes

C_ROD = "#2b2b2b"
C_REST = "#a8a8a8"
C_RED = "#b80000"
C_BLUE = "#1632b8"
C_DISK_FILL = "#ececec"
C_DISK_EDGE = "#8a8a8a"

N_FRAMES = 60
FPS = 30


def _setup_ax(figsize=(4.4, 2.5), xlim=(-0.2, 2.2), ylim=(-0.6, 0.9)):
    fig, ax = plt.subplots(figsize=figsize, dpi=180, facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    return fig, ax


def make_stretching_gif(path: Path):
    """Two nodes oscillating like a spring around rest length e_bar."""
    fig, ax = _setup_ax(xlim=(-0.22, 2.25), ylim=(-0.58, 0.72))

    L0 = 1.35
    y_rest = -0.28
    y_act = 0.25

    # Static rest rod (bottom)
    ax.plot([0, L0], [y_rest, y_rest], color=C_REST, lw=5.5, solid_capstyle="round", zorder=1)
    ax.scatter([0, L0], [y_rest, y_rest], s=260, facecolor="white", edgecolor=C_REST, lw=3.2, zorder=2)
    ax.text(L0 * 0.5, y_rest - 0.22, r"$\bar{e}^j$", color="#777777", fontsize=17, ha="center", va="top")

    # Faint vertical reference line at rest length
    ax.plot([L0, L0], [y_rest + 0.14, y_act + 0.26], color="#cccccc", ls="--", lw=1.5, zorder=0)

    # Dynamic artists
    (rod_line,) = ax.plot([0, L0], [y_act, y_act], color=C_ROD, lw=5.5, solid_capstyle="round", zorder=3)
    nodes = ax.scatter([0, L0], [y_act, y_act], s=260, facecolor="white", edgecolor=C_ROD, lw=3.2, zorder=4)
    len_txt = ax.text(L0 * 0.5, y_act + 0.20, r"$|\mathbf{e}^j|$", color=C_ROD, fontsize=17, ha="center", va="bottom")

    arrow = FancyArrowPatch((L0 + 0.12, y_act), (L0 + 0.42, y_act),
                            arrowstyle="-|>,head_length=8,head_width=5",
                            color=C_RED, lw=3.5, zorder=5)
    ax.add_patch(arrow)

    def update(frame):
        phase = 2.0 * np.pi * frame / N_FRAMES
        # Smooth spring oscillation: mostly stretching + slight compression
        delta = 0.34 * np.sin(phase)
        L = L0 + delta

        rod_line.set_data([0, L], [y_act, y_act])
        nodes.set_offsets(np.array([[0, y_act], [L, y_act]]))
        len_txt.set_position((L * 0.5, y_act + 0.20))

        # Arrow points right when stretched, left when compressed
        if abs(delta) < 0.04:
            arrow.set_visible(False)
        else:
            arrow.set_visible(True)
            sgn = 1.0 if delta > 0 else -1.0
            start_x = L + sgn * 0.14
            end_x = L + sgn * (0.14 + 0.22 + 0.28 * abs(delta))
            arrow.set_positions((start_x, y_act), (end_x, y_act))
        return rod_line, nodes, len_txt, arrow

    anim = FuncAnimation(fig, update, frames=N_FRAMES, interval=1000 / FPS, blit=False)
    anim.save(path, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"Saved {path}")


def make_bending_gif(path: Path):
    """Three nodes flexing smoothly with dynamic turning angle phi_i."""
    fig, ax = _setup_ax(xlim=(-1.25, 1.35), ylim=(-0.62, 0.78))

    L = 1.05
    alpha = np.deg2rad(22.0)  # fixed left edge slope
    p0 = np.array([-L * np.cos(alpha), -L * np.sin(alpha)])
    p1 = np.array([0.0, 0.05])
    # Unit tangent of left edge
    t0 = (p1 - p0) / np.linalg.norm(p1 - p0)
    ext_end = p1 + 0.85 * t0

    # Static left edge & dashed tangent extension
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=C_ROD, lw=5.5, solid_capstyle="round", zorder=3)
    ax.plot([p1[0], ext_end[0]], [p1[1], ext_end[1]], color=C_REST, ls="--", lw=2.8, zorder=1)

    # Dynamic right edge, nodes, arc, label
    (right_line,) = ax.plot([p1[0], p1[0] + L], [p1[1], p1[1]], color=C_ROD, lw=5.5, solid_capstyle="round", zorder=3)
    nodes = ax.scatter([p0[0], p1[0], p1[0] + L], [p0[1], p1[1], p1[1]],
                       s=260, facecolor="white", edgecolor=C_ROD, lw=3.2, zorder=5)

    arc_patch = None
    phi_txt = ax.text(0.55, 0.15, r"$\phi_i$", color=C_RED, fontsize=20, ha="left", va="center")

    def update(frame):
        nonlocal arc_patch
        phase = 2.0 * np.pi * frame / N_FRAMES
        # Turning angle oscillates smoothly between 12 deg and 66 deg
        phi_deg = 39.0 - 27.0 * np.cos(phase)
        phi = np.deg2rad(phi_deg)

        theta_left_deg = np.rad2deg(np.arctan2(t0[1], t0[0]))
        theta_right_deg = theta_left_deg - phi_deg
        theta_right = np.deg2rad(theta_right_deg)

        p2 = p1 + L * np.array([np.cos(theta_right), np.sin(theta_right)])
        right_line.set_data([p1[0], p2[0]], [p1[1], p2[1]])
        nodes.set_offsets(np.array([p0, p1, p2]))

        if arc_patch is not None:
            arc_patch.remove()
        arc_r = 0.46
        arc_patch = Arc(p1, 2 * arc_r, 2 * arc_r, angle=0,
                        theta1=theta_right_deg, theta2=theta_left_deg,
                        color=C_RED, lw=3.2, zorder=4)
        ax.add_patch(arc_patch)

        mid_ang = np.deg2rad(0.5 * (theta_left_deg + theta_right_deg))
        txt_pos = p1 + (arc_r + 0.14) * np.array([np.cos(mid_ang), np.sin(mid_ang)])
        phi_txt.set_position(txt_pos)
        return right_line, nodes, arc_patch, phi_txt

    anim = FuncAnimation(fig, update, frames=N_FRAMES, interval=1000 / FPS, blit=False)
    anim.save(path, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"Saved {path}")


def make_twisting_gif(path: Path):
    """Two cross-section ellipses; right material director rotates with twist tau_i."""
    fig, ax = _setup_ax(xlim=(-1.35, 1.35), ylim=(-0.72, 0.85))

    x_left, x_right = -0.78, 0.78
    ell_w, ell_h = 0.26, 0.96

    # Back half of rod
    ax.plot([-1.15, x_left], [0, 0], color=C_ROD, lw=5.5, zorder=1)
    # Left cross-section (fixed)
    ax.add_patch(Ellipse((x_left, 0), ell_w, ell_h, facecolor=C_DISK_FILL, edgecolor=C_DISK_EDGE, lw=2.4, zorder=2))
    # Middle rod segment
    ax.plot([x_left, x_right], [0, 0], color=C_ROD, lw=5.5, zorder=3)
    # Right cross-section
    ax.add_patch(Ellipse((x_right, 0), ell_w, ell_h, facecolor=C_DISK_FILL, edgecolor=C_DISK_EDGE, lw=2.4, zorder=4))
    # Right stub
    ax.plot([x_right + ell_w * 0.48, 1.15], [0, 0], color=C_ROD, lw=5.5, zorder=3)

    # Fixed left material director m1 (pointing straight up)
    arr_left = FancyArrowPatch((x_left, 0.0), (x_left, 0.40),
                               arrowstyle="-|>,head_length=8,head_width=5",
                               color=C_RED, lw=3.8, zorder=6)
    ax.add_patch(arr_left)

    # Faint reference vertical line on right disk (zero twist reference)
    ax.plot([x_right, x_right], [0.0, 0.48], color="#aaaaaa", ls="--", lw=1.6, zorder=5)

    # Dynamic right material director & blue twist arc
    arr_right = FancyArrowPatch((x_right, 0.0), (x_right, 0.40),
                                arrowstyle="-|>,head_length=8,head_width=5",
                                color=C_RED, lw=3.8, zorder=7)
    ax.add_patch(arr_right)

    (arc_line,) = ax.plot([], [], color=C_BLUE, lw=3.0, zorder=6)
    tau_txt = ax.text(x_right + 0.18, 0.62, r"$\tau_i$", color=C_BLUE, fontsize=20, ha="left", va="bottom")

    # Project a 3D vector (0, sin(tau), cos(tau)) in the cross-section onto the oblique ellipse
    def disk_pt(tau, scale=0.84):
        # Oblique projection matching the ellipse aspect ratio
        dx = scale * (ell_w * 0.55) * np.sin(tau) + scale * 0.20 * np.sin(tau)
        dy = scale * (ell_h * 0.44) * np.cos(tau)
        return x_right + dx, dy

    def update(frame):
        phase = 2.0 * np.pi * frame / N_FRAMES
        # Smooth twist oscillation between 10 deg and 78 deg
        tau = np.deg2rad(44.0 - 34.0 * np.cos(phase))

        tip_x, tip_y = disk_pt(tau, scale=0.92)
        arr_right.set_positions((x_right, 0.0), (tip_x, tip_y))

        # Blue arc from 0 to tau outside the tip
        ts = np.linspace(0.0, tau, 30)
        ax_pts = [disk_pt(t, scale=1.18) for t in ts]
        arc_line.set_data([p[0] for p in ax_pts], [p[1] for p in ax_pts])

        mid_x, mid_y = disk_pt(0.55 * tau, scale=1.38)
        tau_txt.set_position((mid_x, mid_y))
        return arr_right, arc_line, tau_txt

    anim = FuncAnimation(fig, update, frames=N_FRAMES, interval=1000 / FPS, blit=False)
    anim.save(path, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output directory (default: media/energy_modes)")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    make_stretching_gif(out / "anim_stretching.gif")
    make_bending_gif(out / "anim_bending.gif")
    make_twisting_gif(out / "anim_twisting.gif")