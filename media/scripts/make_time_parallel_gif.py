"""
Generate a clean 3-stage animation for Slide 8 (Bergou 2010 Time-Parallel Frames):
  Stage 1: Unknown node positions x move -> tangent t^j updates
  Stage 2: Reference director a1 parallel-transports in time (P_{t_{k-1} -> t_k})
  Stage 3: Unknown material angle theta^j rotates a1 -> physical material director m1

Usage:
    python media/scripts/make_time_parallel_gif.py [--out FILE]    (default: media/time_parallel/anim_time_parallel.gif)
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.animation import FuncAnimation, PillowWriter

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "serif"

OUT_PATH = Path(__file__).resolve().parents[1] / "time_parallel" / "anim_time_parallel.gif"

C_ROD = "#2b2b2b"
C_GHOST = "#c4c4c4"
C_BLUE = "#1632b8"
C_BLUE_LIGHT = "#9eb0f0"
C_RED = "#b80000"
C_TEAL = "#0f766e"


def rodrigues(v, axis, angle):
    axis = axis / np.linalg.norm(axis)
    return (v * np.cos(angle)
            + np.cross(axis, v) * np.sin(angle)
            + axis * np.dot(axis, v) * (1.0 - np.cos(angle)))


def parallel_transport(v, t0, t1):
    t0 = t0 / np.linalg.norm(t0)
    t1 = t1 / np.linalg.norm(t1)
    c = np.cross(t0, t1)
    s = np.linalg.norm(c)
    if s < 1e-10:
        return v.copy()
    ang = np.arctan2(s, np.dot(t0, t1))
    return rodrigues(v, c / s, ang)


# Clean orthographic 3D -> 2D projection
CAM_R = np.array([0.92, -0.35, 0.16])
CAM_R /= np.linalg.norm(CAM_R)
CAM_U = np.array([0.10, 0.55, 0.83])
CAM_U -= np.dot(CAM_U, CAM_R) * CAM_R
CAM_U /= np.linalg.norm(CAM_U)


def proj(pt3):
    return np.array([np.dot(pt3, CAM_R), np.dot(pt3, CAM_U)])


def smoothstep(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def make_time_parallel_gif(path: Path):
    # Previous step (k-1) edge geometry
    p0_prev = np.array([-0.85, 0.0, -0.10])
    p1_prev = np.array([0.85, 0.15, -0.15])
    t_prev = (p1_prev - p0_prev) / np.linalg.norm(p1_prev - p0_prev)
    a1_prev = np.array([0.0, 0.22, 0.98])
    a1_prev -= np.dot(a1_prev, t_prev) * t_prev
    a1_prev /= np.linalg.norm(a1_prev)

    # Current step (k) edge geometry (nodes moved by solver)
    p0_curr = np.array([-0.80, -0.05, 0.08])
    p1_curr = np.array([0.72, 0.52, 0.58])
    t_curr = (p1_curr - p0_curr) / np.linalg.norm(p1_curr - p0_curr)
    a1_curr = parallel_transport(a1_prev, t_prev, t_curr)

    theta_target = np.deg2rad(58.0)

    # Frame timeline:
    #   0..15  : hold step k-1
    #   16..42 : Stage 1 (x moves -> t updates)
    #   43..69 : Stage 2 (a1 parallel-transports in time)
    #   70..94 : Stage 3 (theta rotates a1 -> m1)
    #   95..124: hold final state
    N_TOTAL = 125
    FPS = 25

    fig, ax = plt.subplots(figsize=(5.6, 4.2), dpi=180, facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-0.65, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.04)

    title_txt = ax.text(0.0, 1.07, "", fontsize=13.5, fontweight="bold",
                        ha="center", va="center", color=C_ROD, family="sans-serif")

    # Static ghost of step k-1
    gp0, gp1 = proj(p0_prev), proj(p1_prev)
    gmid = 0.5 * (gp0 + gp1)
    ga1_tip = proj(0.5 * (p0_prev + p1_prev) + 0.62 * a1_prev)

    ax.plot([gp0[0], gp1[0]], [gp0[1], gp1[1]], color=C_GHOST, lw=4.5, solid_capstyle="round", zorder=1)
    ax.scatter([gp0[0], gp1[0]], [gp0[1], gp1[1]], s=150, facecolor="white", edgecolor=C_GHOST, lw=2.5, zorder=2)
    ax.add_patch(FancyArrowPatch(gmid, ga1_tip, arrowstyle="-|>,head_length=7,head_width=4.5",
                                 color=C_BLUE_LIGHT, lw=2.6, zorder=2))
    ax.text(gp1[0] + 0.06, gp1[1] - 0.08, r"step $k-1$", color="#999999", fontsize=12, ha="left")
    ax.text(ga1_tip[0] - 0.06, ga1_tip[1] + 0.05, r"$\mathbf{a}_1^j|_{k-1}$", color="#7e94e6", fontsize=14, ha="right")

    # Dynamic artists
    (edge_line,) = ax.plot([], [], color=C_ROD, lw=5.0, solid_capstyle="round", zorder=4)
    nodes_sc = ax.scatter([gp0[0], gp1[0]], [gp0[1], gp1[1]], s=180, facecolor="white", edgecolor=C_ROD, lw=2.8, zorder=6)

    arr_t = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>,head_length=7,head_width=4.5", color=C_TEAL, lw=3.0, zorder=5)
    arr_a1 = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>,head_length=8,head_width=5", color=C_BLUE, lw=3.2, zorder=7)
    arr_m1 = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>,head_length=8,head_width=5", color=C_RED, lw=3.4, zorder=8)
    ax.add_patch(arr_t)
    ax.add_patch(arr_a1)
    ax.add_patch(arr_m1)

    (arc_line,) = ax.plot([], [], color=C_RED, lw=2.2, ls="-", zorder=7)
    txt_t = ax.text(0, 0, r"$\mathbf{t}_k^j$", color=C_TEAL, fontsize=15, ha="left", va="top")
    txt_a1 = ax.text(0, 0, r"$\mathbf{a}_1^j|_k$", color=C_BLUE, fontsize=15, ha="right", va="bottom")
    txt_m1 = ax.text(0, 0, r"$\mathbf{m}_1^j$", color=C_RED, fontsize=15, ha="left", va="bottom")
    txt_th = ax.text(0, 0, r"$\theta^j$", color=C_RED, fontsize=15, ha="center", va="bottom")

    def update(f):
        s1 = smoothstep((f - 16) / 26.0)
        s2 = smoothstep((f - 43) / 26.0)
        s3 = smoothstep((f - 70) / 24.0)

        p0 = (1 - s1) * p0_prev + s1 * p0_curr
        p1 = (1 - s1) * p1_prev + s1 * p1_curr
        mid3 = 0.5 * (p0 + p1)
        t_vec = (p1 - p0) / np.linalg.norm(p1 - p0)

        # Stage labels
        if f < 16:
            title_txt.set_text("Previous Equilibrium (Step k − 1)")
            title_txt.set_color("#666666")
        elif f < 43:
            title_txt.set_text("1. Unknown x moves  →  Tangent t updates")
            title_txt.set_color(C_TEAL)
        elif f < 70:
            title_txt.set_text("2. Time-parallel transport  →  Reference frame a₁")
            title_txt.set_color(C_BLUE)
        else:
            title_txt.set_text("3. Unknown θ rotates a₁  →  Material frame m₁")
            title_txt.set_color(C_RED)

        q0, q1, qmid = proj(p0), proj(p1), proj(mid3)
        edge_line.set_data([q0[0], q1[0]], [q0[1], q1[1]])
        nodes_sc.set_offsets(np.array([q0, q1]))

        # Tangent arrow (visible once Stage 1 begins)
        if f >= 16:
            qt_tip = proj(mid3 + 0.52 * t_vec)
            arr_t.set_visible(True)
            arr_t.set_positions(qmid, qt_tip)
            txt_t.set_visible(True)
            txt_t.set_position((qt_tip[0] + 0.04, qt_tip[1] - 0.04))
        else:
            arr_t.set_visible(False)
            txt_t.set_visible(False)

        # Reference director a1: stays at a1_prev until Stage 2, then transports to a1_curr
        if f < 43:
            a1_now = a1_prev
            base_a1 = 0.5 * (p0_prev + p1_prev) if f < 16 else mid3
            arr_a1.set_visible(f >= 43)
            txt_a1.set_visible(False)
        else:
            # Interpolate geodesic transport from t_prev to t_curr
            c = np.cross(t_prev, t_curr)
            ang = np.arctan2(np.linalg.norm(c), np.dot(t_prev, t_curr))
            a1_now = rodrigues(a1_prev, c, ang * s2)
            base_a1 = mid3
            qa1_tip = proj(base_a1 + 0.65 * a1_now)
            arr_a1.set_visible(True)
            arr_a1.set_positions(qmid, qa1_tip)
            txt_a1.set_visible(s2 > 0.7)
            txt_a1.set_position((qa1_tip[0] - 0.04, qa1_tip[1] + 0.04))

        # Material director m1 (Stage 3: rotate around t_curr by theta * s3)
        if f >= 70:
            th = theta_target * s3
            m1_now = rodrigues(a1_curr, t_curr, th)
            qm1_tip = proj(mid3 + 0.65 * m1_now)
            arr_m1.set_visible(True)
            arr_m1.set_positions(qmid, qm1_tip)
            txt_m1.set_visible(s3 > 0.35)
            txt_m1.set_position((qm1_tip[0] + 0.05, qm1_tip[1] + 0.02))

            # Draw rotation arc in 3D plane orthogonal to t_curr
            ts = np.linspace(0.0, th, 25)
            arc_pts = [proj(mid3 + 0.36 * rodrigues(a1_curr, t_curr, a)) for a in ts]
            arc_line.set_data([p[0] for p in arc_pts], [p[1] for p in arc_pts])
            if s3 > 0.35:
                mid_arc = proj(mid3 + 0.48 * rodrigues(a1_curr, t_curr, 0.5 * th))
                txt_th.set_visible(True)
                txt_th.set_position((mid_arc[0] + 0.02, mid_arc[1] + 0.02))
            else:
                txt_th.set_visible(False)
        else:
            arr_m1.set_visible(False)
            txt_m1.set_visible(False)
            txt_th.set_visible(False)
            arc_line.set_data([], [])

        return edge_line, nodes_sc, arr_t, arr_a1, arr_m1, arc_line, title_txt

    anim = FuncAnimation(fig, update, frames=N_TOTAL, interval=1000 / FPS, blit=False)
    anim.save(path, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT_PATH, help="output GIF (default: media/time_parallel/anim_time_parallel.gif)")
    out = ap.parse_args().out
    out.parent.mkdir(parents=True, exist_ok=True)
    make_time_parallel_gif(out)