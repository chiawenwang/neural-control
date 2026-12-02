"""Fig. ``fig:rod`` of the T-RO manuscript (Sec. VI-A): discrete elastic rod with
time-parallel reference frames, and the gripper convention.

Single-column schematic (3.5 in wide), four panels::

    (a) rod in 3D: a fixed support holding the first edge vertical, nodes x_i
        (clamped filled, free hollow), the reference director a_1^j (blue) and
        the material director m_1^j (red) on two neighbouring edges e^{i-1}, e^i,
        the gripper at x_{N-1}
    (b) cross-section at node i, seen along t^i: the directors of e^{i-1}
        parallel transported to e^i (dashed: P a_1^{i-1}, P m_1^{i-1}), a_1^i,
        m_1^i; reference twist tau^ref_i, material angle theta^i, material
        twist tau_i = theta^i - theta^{i-1} + tau^ref_i
    (c) gripper pose u = (p, alpha, beta, gamma), all angles at x_{N-2}, each in
        the plane normal to its rotation axis (Q = Rot_z(a) Rot_y(-b) Rot_x(g)):
        alpha about e_z (e_x -> horizontal projection t_h of t), -beta about
        n = Rot_z(alpha) e_y (t_h -> t), gamma about t (n -> m_1); p = x_{N-1}
    (d) gripper edge seen along t^{N-2}: n, a_1^{N-2}, m_1^{N-2}; phi~, theta^{N-2}
        and gamma (theta^{N-2} = gamma - phi~)
    No formulas and no panel separators in the figure; the caption carries both.

Conventions (paper-TRO/sections/03_problem_setup.tex, 06_contact.tex):
Q = Rot_z(alpha) Rot_y(-beta) Rot_x(gamma) = [t, m_1, m_2],
t = (cos a cos b, sin a cos b, sin b), n = e_z x t / |e_z x t|,
m_1 = cos(gamma) n + sin(gamma) t x n; reference directors are carried in time,
so adjacent reference frames differ by the reference twist
tau^ref_i = angle_{t^i}(P a_1^{i-1}, a_1^i); theta^{N-2} = gamma - phi~.

The figure is a schematic and reads no data: the geometry is generated here,
and the angles of (b) and (d) are computed from the 3D frames of (a) and (c)
(the reference-director gauge psi and phi~ are free choices, as in the rod,
where they depend on the history).

Style: project rules ("IEEE T-RO figure style", ``src/tro_style.py``): drawn
at final size on one canvas whose data unit is the inch, Times / stix, 10 pt
panel letters, 8 pt symbols, 7 pt words; high contrast: rod, nodes, gripper
outlines, axes and angle arcs in black, directors in blue (reference
a_1), red (material m_1) and green (zero-roll n), every vector labelled
so that grayscale print stays readable; editable text in PDF (TrueType) and
SVG (``<text>``); ``gid`` on every element. ``check_layout`` fails the run if
two labels overlap, a label leaves the canvas, or a label sits on a rod,
vector, arc or axis line.

Run from anywhere::

    python fig_rod_model.py

Writes ``fig_rod_model.{pdf,svg,png}`` and ``fig_rod_model_gray.png`` next to
this file. Include with ``\\includegraphics[width=\\columnwidth]{...}``; do not
rescale.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon  # noqa: E402

HERE = Path(__file__).resolve().parent
for _p in (HERE, *HERE.parents):                      # src/tro_style.py of the repository
    if (_p / "src" / "tro_style.py").is_file():
        sys.path.insert(0, str(_p / "src"))
        break
    if (_p / "tro_style.py").is_file():
        sys.path.insert(0, str(_p))
        break
import tro_style as ts  # noqa: E402

STEM = HERE / "fig_rod_model"

# ---------------------------------------------------------------- canvas (inches)
W, H = ts.COL_W, 3.00
ROW2_TOP = 1.48                       # top of the lower row (c), (d)
SPLIT1 = SPLIT2 = 2.27                # x where (b) and (d) start

# ---------------------------------------------------------------- look
FS_PANEL, FS_SYM, FS_TXT = 10, ts.FS_LABEL, ts.FS_TICK
INK = ts.BLACK
C_REF, C_MAT, C_N = ts.BLUE, "#D62728", ts.GREEN     # a_1 blue, every m_1 red, n green
LW_ROD, LW_VEC, LW_ARC, LW_AX, LW_BOX = 1.6, 0.9, 0.6, 0.6, 0.45
DASH = (0, (2.6, 1.4))
JAW_FILL = 0.92                       # gray level of the jaws (opaque), shaded per face
BODY_FILL = 0.80                      # gray level of palm and wrist
LIGHT = np.array([-0.3, -0.5, 0.8]) / np.linalg.norm([-0.3, -0.5, 0.8])
HEAD = "-|>,head_length=3.4,head_width=1.5"
RAY = 1.40                            # ray length / disk radius in (b), (d)

# ---------------------------------------------------------------- symbols
def B(s):                                        # bold vector symbol
    return rf"\mathbf{{{s}}}"


def m(s):
    return f"${s}$"


# ---------------------------------------------------------------- geometry
EZ = np.array([0.0, 0.0, 1.0])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rot(v, k, a):
    """Rotate ``v`` about the unit axis ``k`` by ``a`` (right hand)."""
    k = unit(k)
    return v * np.cos(a) + np.cross(k, v) * np.sin(a) + k * np.dot(k, v) * (1.0 - np.cos(a))


def transport(v, t0, t1):
    """Discrete parallel transport: the rotation about t0 x t1 taking t0 to t1."""
    c = np.cross(t0, t1)
    s = np.linalg.norm(c)
    if s < 1e-12:
        return v.copy()
    return rot(v, c / s, np.arctan2(s, np.dot(t0, t1)))


def signed_angle(t, a, b):
    return float(np.arctan2(np.dot(t, np.cross(a, b)), np.dot(a, b)))


def zero_roll(t):
    return unit(np.cross(EZ, t))


def pose_frame(alpha, beta, gamma):
    """[t, n, m_1, m_2] of Q = Rot_z(alpha) Rot_y(-beta) Rot_x(gamma)."""
    t = np.array([np.cos(alpha) * np.cos(beta), np.sin(alpha) * np.cos(beta), np.sin(beta)])
    n = np.array([-np.sin(alpha), np.cos(alpha), 0.0])
    m1 = np.cos(gamma) * n + np.sin(gamma) * np.cross(t, n)
    return t, n, m1, np.cross(t, m1)


class Cam:
    """Orthographic camera: model point -> canvas inches (+ depth toward the viewer)."""

    def __init__(self, elev, azim, scale, origin):
        el, az = np.deg2rad(elev), np.deg2rad(azim)
        self.e = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        self.r = np.array([-np.sin(az), np.cos(az), 0.0])
        self.u = np.cross(self.e, self.r)
        self.s, self.o = scale, np.asarray(origin, float)

    def __call__(self, p):
        p = np.asarray(p, float)
        return self.o + self.s * np.stack([p @ self.r, p @ self.u], axis=-1)

    def depth(self, p):
        return np.asarray(p, float) @ self.e


def fit_cam(elev, azim, pts, box):
    """Camera whose projection of ``pts`` fits the canvas box (x0, y0, x1, y1), centred."""
    c = Cam(elev, azim, 1.0, (0.0, 0.0))
    Q = c(np.asarray(pts, float))
    lo, hi = Q.min(0), Q.max(0)
    s = min((box[2] - box[0]) / (hi[0] - lo[0]), (box[3] - box[1]) / (hi[1] - lo[1]))
    ctr_box = 0.5 * np.array([box[0] + box[2], box[1] + box[3]])
    return Cam(elev, azim, s, ctr_box - s * 0.5 * (lo + hi))


# ---------------------------------------------------------------- drawing helpers
_TEXTS, _SEGS = [], []                 # labels, straight pieces of lines (for check_layout)
_CTX = {}                              # renderer and data transform, for label placement


def text(ax, gid, xy, s, size=FS_SYM, ha="center", va="center", color=INK, **kw):
    t = ax.text(xy[0], xy[1], s, ha=ha, va=va, fontsize=size, color=color, zorder=20, **kw)
    t.set_gid(gid)
    _TEXTS.append(t)
    return t


def _box(t):
    return t.get_window_extent(_CTX["r"]).transformed(_CTX["inv"])


def _free(bb):
    if bb.x0 < 0.01 or bb.y0 < 0.01 or bb.x1 > W - 0.01 or bb.y1 > H - 0.01:
        return False
    if any(bb.overlaps(_box(t)) for t in _TEXTS):
        return False
    return not any(_seg_hits_box(np.asarray(a), np.asarray(b), bb, 0.012) for _, a, b in _SEGS)


def place(ax, gid, anchor, s, prefer=0.0, size=FS_SYM, color=INK, dists=(0.03, 0.06, 0.09, 0.12)):
    """Put a label next to ``anchor``, in the first free spot around it: directions
    fanning out from ``prefer`` (degrees), nearest distance first. The text box
    touches the anchor circle on its near side (ha/va from the direction)."""
    order = [0]
    for k in range(1, 9):
        order += [k * 22.5, -k * 22.5]
    t = ax.text(0, 0, s, fontsize=size, color=color, zorder=20)
    t.set_gid(gid)
    for d in dists:
        for o in order:
            ph = np.deg2rad(prefer + o)
            v = np.array([np.cos(ph), np.sin(ph)])
            t.set_ha("left" if v[0] > 0.38 else "right" if v[0] < -0.38 else "center")
            t.set_va("bottom" if v[1] > 0.38 else "top" if v[1] < -0.38 else "center")
            t.set_position(tuple(np.asarray(anchor, float) + d * v))
            if _free(_box(t)):
                _TEXTS.append(t)
                return t
    ph = np.deg2rad(prefer)                       # nothing free: keep the preferred spot
    t.set_position(tuple(np.asarray(anchor, float) + dists[0] * np.array([np.cos(ph), np.sin(ph)])))
    _TEXTS.append(t)
    return t


def polyline(ax, gid, P, color=INK, lw=LW_AX, ls="-", z=3, check=True, **kw):
    P = np.asarray(P, float)
    ln = Line2D(P[:, 0], P[:, 1], color=color, linewidth=lw, linestyle=ls, zorder=z,
                solid_capstyle="round", solid_joinstyle="round", **kw)
    ln.set_gid(gid)
    ax.add_line(ln)
    if check:
        _SEGS.extend((gid, a, b) for a, b in zip(P[:-1], P[1:]))
    return ln


def arrow(ax, gid, p0, p1, color=INK, lw=LW_VEC, ls="-", z=6):
    fa = FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle=HEAD, mutation_scale=1.0,
                         color=color, linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0,
                         zorder=z, joinstyle="miter")
    fa.set_gid(gid)
    ax.add_patch(fa)
    _SEGS.append((gid, np.asarray(p0, float), np.asarray(p1, float)))
    return np.asarray(p1, float)


def arc2(ax, gid, c, r, a0, a1, color=INK, lw=LW_ARC, head=True, z=7, flat=1.0):
    """Planar arc (canvas) from angle a0 to a1, arrow head at a1."""
    ph = np.linspace(a0, a1, 60)
    P = np.asarray(c) + r * np.c_[np.cos(ph), flat * np.sin(ph)]
    if head:
        polyline(ax, gid + "_line", P[:-3], color=color, lw=lw, z=z)
        arrow(ax, gid, P[-4], P[-1], color=color, lw=lw, z=z)
    else:
        polyline(ax, gid, P, color=color, lw=lw, z=z)
    return P


def arc3(ax, cam, gid, c, u0, axis, ang, r, color=INK, lw=LW_ARC, z=7):
    """Arc in 3D about ``axis`` through ``c``, from direction ``u0`` over ``ang``."""
    ph = np.linspace(0.0, ang, 60)
    P = cam(np.array([c + r * rot(u0, axis, a) for a in ph]))
    polyline(ax, gid + "_line", P[:-3], color=color, lw=lw, z=z)
    arrow(ax, gid, P[-4], P[-1], color=color, lw=lw, z=z)
    return P


def node(ax, gid, xy, clamped, size=3.6, z=9):
    ln = Line2D([xy[0]], [xy[1]], marker="o", markersize=size, linestyle="none",
                markerfacecolor=INK if clamped else "white", markeredgecolor=INK,
                markeredgewidth=0.8, zorder=z)
    ln.set_gid(gid)
    ax.add_line(ln)


def box_faces(cam, gid, origin, U, V, Wd, lu, lv, lw, fill, behind):
    """Visible faces of an opaque rectangular block (as in the gripper GIF): ``lu``
    along U from origin, ``lv``/``lw`` centred along V/Wd. A face is kept if it is
    turned toward the viewer; it carries its 3D corners, plane, gray level (``fill``
    shaded by its orientation) and whether its block lies behind the rod axis."""
    c = np.array([origin + su * lu * U + sv * lv * V + sw * lw * Wd
                  for su in (0, 1) for sv in (-0.5, 0.5) for sw in (-0.5, 0.5)])
    centre = c.mean(0)
    back = behind(centre)
    out = []
    faces = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    for k, f in enumerate(faces):
        P3 = c[list(f)]
        nrm = unit(P3.mean(0) - centre)                # outward normal of a box face
        if np.dot(nrm, cam.e) <= 1e-9:                 # turned away: hidden
            continue
        shade = min(1.0, fill * (0.86 + 0.14 * abs(np.dot(nrm, LIGHT))))
        out.append(dict(gid=f"{gid}_f{k}", P3=P3, Q=cam(P3), nrm=nrm, shade=shade, back=back))
    return out


def _clip(subject, clipper):
    """Sutherland-Hodgman: intersection of two convex polygons (canvas, any orientation)."""
    def side(a, b, p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    sgn = 1.0 if sum(side(clipper[i - 1], clipper[i], clipper.mean(0))
                     for i in range(len(clipper))) > 0 else -1.0
    out = list(subject)
    for i in range(len(clipper)):
        a, b = clipper[i - 1], clipper[i]
        inp, out = out, []
        for j in range(len(inp)):
            p, q = inp[j - 1], inp[j]
            sp, sq = sgn * side(a, b, p), sgn * side(a, b, q)
            if sq >= 0:
                if sp < 0:
                    out.append(p + (q - p) * sp / (sp - sq))
                out.append(q)
            elif sp >= 0:
                out.append(p + (q - p) * sp / (sp - sq))
        if not out:
            return None
    return np.array(out)


def _area(P):
    return 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))


def _depth_at(cam, face, xy):
    """Depth (toward the viewer) of the face plane under the canvas point ``xy``."""
    xr, yu = (np.asarray(xy) - cam.o) / cam.s
    n, p0 = face["nrm"], face["P3"][0]
    return (np.dot(n, p0) - xr * np.dot(n, cam.r) - yu * np.dot(n, cam.u)) / np.dot(n, cam.e)


def draw_faces(ax, cam, faces):
    """Hidden-surface drawing of block faces: for every pair of faces that overlap on
    the canvas, the one whose plane is nearer the viewer inside the overlap is drawn
    later (topological order). Faces of blocks behind the rod go under it (zorder
    below 5), the others over it."""
    n = len(faces)
    after = {k: set() for k in range(n)}               # after[k]: faces drawn after k
    for a, b in itertools.combinations(range(n), 2):
        I = _clip(faces[a]["Q"], faces[b]["Q"])
        if I is None or len(I) < 3 or _area(I) < 1e-6:
            continue
        xy = I.mean(0)
        if _depth_at(cam, faces[a], xy) > _depth_at(cam, faces[b], xy):
            after[b].add(a)
        else:
            after[a].add(b)
    order, indeg = [], {k: 0 for k in range(n)}
    for k in after:
        for j in after[k]:
            indeg[j] += 1
    ready = sorted((k for k in range(n) if indeg[k] == 0),
                   key=lambda k: cam.depth(faces[k]["P3"].mean(0)))
    while ready:
        k = ready.pop(0)
        order.append(k)
        for j in after[k]:
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(j)
    order += [k for k in range(n) if k not in order]   # (cycles: none for these blocks)
    for rank, k in enumerate(order):
        f = faces[k]
        z = (2.0 if f["back"] else 6.0) + 0.01 * rank
        poly = Polygon(f["Q"], closed=True, facecolor=(f["shade"],) * 3, edgecolor=INK,
                       linewidth=LW_BOX, joinstyle="round", zorder=z)
        poly.set_gid(f["gid"])
        ax.add_patch(poly)
        _SEGS.extend((f["gid"], a, b) for a, b in zip(f["Q"], np.roll(f["Q"], -1, axis=0)))


def gripper(ax, cam, gid, xa, xb, m1, size=1.0):
    """Two-jaw gripper holding the edge xa -> xb (jaws along +/- m_1, as in the GIF):
    jaws over the outer part of the edge, a palm just beyond xb, a wrist block;
    opaque, visible faces only, hidden-surface ordered."""
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    e = np.linalg.norm(xb - xa)
    t = (xb - xa) / e
    m1 = unit(m1 - np.dot(m1, t) * t)
    m2 = np.cross(t, m1)

    def behind(p):                       # behind the rod axis, seen from the camera
        q = xa + np.dot(p - xa, t) * t
        return cam.depth(p) < cam.depth(q)

    # sizes (along m_1 x along m_2): the palm is the largest plate; the jaws and the wrist
    # lie inside its outline, all centred on the rod axis in m_2
    g = size * e
    palm_w, palm_h = 0.62 * g, 0.24 * g
    jaw_w, jaw_h, jaw_off = 0.07 * g, 0.14 * g, 0.24 * g
    wrist_w, wrist_h = 0.22 * g, 0.18 * g
    assert jaw_off + 0.5 * jaw_w < 0.5 * palm_w and jaw_h < palm_h
    assert wrist_w < palm_w and wrist_h < palm_h
    t_jaw0, t_palm, t_wrist = 0.42 * e, 0.10 * e, 0.24 * e     # jaw start, palm and wrist depths
    faces = []
    for k, s in enumerate((-1.0, 1.0)):
        faces += box_faces(cam, f"{gid}_jaw{k}", xa + t_jaw0 * t + s * jaw_off * m1, t, m1, m2,
                           1.04 * e - t_jaw0, jaw_w, jaw_h, JAW_FILL, behind)
    faces += box_faces(cam, f"{gid}_palm", xa + 1.04 * e * t, t, m1, m2, t_palm, palm_w, palm_h,
                       BODY_FILL, behind)
    faces += box_faces(cam, f"{gid}_wrist", xa + (1.04 * e + t_palm) * t, t, m1, m2, t_wrist,
                       wrist_w, wrist_h, BODY_FILL, behind)
    draw_faces(ax, cam, faces)
    return xa + (1.04 * e + t_palm + t_wrist) * t   # back end of the wrist


def panel_letter(ax, gid, x0, y_top, s):
    text(ax, gid, (x0, y_top), s, size=FS_PANEL, ha="left", va="top")


# ---------------------------------------------------------------- the rod of (a)
N = 10
I_NODE = 4                              # node i of (a)/(b); edges e^{i-1}, e^i
X_GRIP = np.array([2.2, 0.7, 0.8])      # x_{N-1}
T_GRIP = unit([1.0, -0.5, -0.2])        # tangent of the gripper edge in (a)
PSI_IM1 = np.deg2rad(10.0)              # a_1^{i-1} from the upward normal of e^{i-1} (gauge)
TAU_REF = np.deg2rad(-35.0)             # reference twist at node i
THETA_IM1, THETA_I = np.deg2rad(120.0), np.deg2rad(125.0)  # material angles
# material twist tau_i = theta^i - theta^{i-1} + tau^ref_i = -30 deg


def _bezier(P0, P1, P2, P3, s):
    s = s[:, None]
    return (1 - s) ** 3 * P0 + 3 * (1 - s) ** 2 * s * P1 + 3 * (1 - s) * s ** 2 * P2 + s ** 3 * P3


def rod_nodes():
    """x_0 on the floor, first edge vertical (fixed clamp), last edge along T_GRIP
    (gripper); the free part is a cubic Bezier curve tangent to both clamped edges,
    resampled to equal spacing, which also sets the edge length of the clamped edges."""
    e = 0.3
    for _ in range(8):
        x1, xn2 = np.array([0.0, 0.0, e]), X_GRIP - e * T_GRIP
        s = np.linspace(0.0, 1.0, 800)
        C = _bezier(x1, x1 + 1.0 * EZ, xn2 - 0.9 * T_GRIP, xn2, s)
        L = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        e = L[-1] / (N - 3)
    q = np.linspace(0.0, L[-1], N - 2)
    mid = np.c_[[np.interp(q, L, C[:, k]) for k in range(3)]].T
    return np.vstack([np.zeros(3), mid, X_GRIP])


def rod_frames(X):
    """Reference and material directors of edges i-1 and i, and their transports.

    a_1^{i-1} is a free choice (in the rod it results from the history); a_1^i
    differs from its parallel transport P a_1^{i-1} by the reference twist."""
    t = np.array([unit(b - a) for a, b in zip(X[:-1], X[1:])])
    i = I_NODE
    up = unit(EZ - np.dot(EZ, t[i - 1]) * t[i - 1])
    a_im1 = rot(up, t[i - 1], PSI_IM1)
    m_im1 = rot(a_im1, t[i - 1], THETA_IM1)
    pa = unit(transport(a_im1, t[i - 1], t[i]))           # P a_1^{i-1}
    pm = unit(transport(m_im1, t[i - 1], t[i]))           # P m_1^{i-1}
    a_i = rot(pa, t[i], TAU_REF)
    m_i = rot(a_i, t[i], THETA_I)
    return t, dict(a_im1=a_im1, pa=pa, a_i=a_i, m_im1=m_im1, pm=pm, m_i=m_i)


# ---------------------------------------------------------------- the gripper pose of (c), (d)
ALPHA, BETA, GAMMA = np.deg2rad(30.0), np.deg2rad(40.0), np.deg2rad(110.0)
PHI_T = np.deg2rad(45.0)                # phi~: angle from n to a_1^{N-2} (history, gauge)


def draw():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    _CTX.update(r=fig.canvas.get_renderer(), inv=ax.transData.inverted())

    draw_rod(ax)
    draw_node_section(ax)
    draw_pose(ax)
    draw_gripper_section(ax)
    return fig, ax


# ---------------------------------------------------------------- (a)
def fixed_clamp(ax, P0):
    """Fixed support under x_0 (the clamped first edge stands vertically on it):
    a short ground line with hatch ticks below, drawn in the plane of the page."""
    w, d, n = 0.30, 0.06, 6
    x0, y0 = P0
    polyline(ax, "clamp_ground", [(x0 - w / 2, y0), (x0 + w / 2, y0)], lw=1.0, z=4)
    for k in range(n):
        xa = x0 - w / 2 + (k + 0.5) * w / n
        polyline(ax, f"clamp_hatch{k}", [(xa + 0.025, y0), (xa - 0.025, y0 - d)], lw=0.5, z=4)


def draw_rod(ax):
    X = rod_nodes()
    t, F = rod_frames(X)
    e = np.linalg.norm(X[1] - X[0])
    ext = np.vstack([X, X[N - 1] + 0.45 * e * unit(X[N - 1] - X[N - 2])])
    cam = fit_cam(30, -84, ext, (0.30, ROW2_TOP + 0.26, SPLIT1 - 0.30, H - 0.22))
    P = cam(X)
    panel_letter(ax, "letter_a", 0.02, H - 0.01, "(a)")

    clamped = {0, 1, N - 2, N - 1}
    polyline(ax, "rod", P, lw=LW_ROD, z=5)
    for k, p in enumerate(P):
        node(ax, f"node_{k}", p, k in clamped)
    fixed_clamp(ax, P[0])
    gripper(ax, cam, "grip", X[N - 2], X[N - 1], rot(zero_roll(t[N - 2]), t[N - 2], np.deg2rad(60)))

    # directors on e^{i-1} and e^i (edge midpoints)
    i = I_NODE
    L = 0.30
    c0, c1 = 0.5 * (X[i - 1] + X[i]), 0.5 * (X[i] + X[i + 1])
    tip = {}
    for gid, c, v, col in (("a_im1", c0, F["a_im1"], C_REF), ("m_im1", c0, F["m_im1"], C_MAT),
                           ("a_i", c1, F["a_i"], C_REF), ("m_i", c1, F["m_i"], C_MAT)):
        tip[gid] = arrow(ax, f"vec_{gid}", cam(c), cam(c + L * v), color=col)

    # labels: first free spot around each anchor (verified again by check_layout)
    place(ax, "lab_a_im1", tip["a_im1"], m(B("a") + "_1^{i-1}"), 150, color=C_REF)
    place(ax, "lab_a_i", tip["a_i"], m(B("a") + "_1^{i}"), 30, color=C_REF)
    place(ax, "lab_m_im1", tip["m_im1"], m(B("m") + "_1^{i-1}"), 200, color=C_MAT)
    place(ax, "lab_m_i", tip["m_i"], m(B("m") + "_1^{i}"), -30, color=C_MAT)
    place(ax, "lab_x0", P[0], m(B("x") + "_0"), 0, dists=(0.17, 0.20, 0.23))
    place(ax, "lab_x1", P[1], m(B("x") + "_1"), 180)
    place(ax, "lab_xi", P[i], m(B("x") + "_i"), 90)
    place(ax, "lab_xN1", P[N - 1], m(B("x") + "_{N-1}"), -90, dists=(0.08, 0.11, 0.14))
    return X, t, F


# ---------------------------------------------------------------- (b)
def section(ax, gid, c, R, t_label, t_label_dxy):
    """Cross-section: thin outline, no fill; the tangent points out of the page."""
    sec = Circle(c, R, facecolor="none", edgecolor=INK, linewidth=0.5, zorder=1)
    sec.set_gid(f"{gid}_outline")
    ax.add_patch(sec)
    dot = Circle(c, 0.028, facecolor="white", edgecolor=INK, linewidth=0.6, zorder=9)
    dot.set_gid(f"{gid}_axis")
    ax.add_patch(dot)
    cc = Circle(c, 0.008, facecolor=INK, edgecolor="none", zorder=10)
    cc.set_gid(f"{gid}_axis_dot")
    ax.add_patch(cc)
    text(ax, f"{gid}_t", np.asarray(c) + t_label_dxy, t_label)


def ray(ax, gid, c, ang, R, color, ls="-"):
    c = np.asarray(c, float)
    return arrow(ax, gid, c + 0.035 * np.array([np.cos(ang), np.sin(ang)]),
                 c + RAY * R * np.array([np.cos(ang), np.sin(ang)]), color=color, ls=ls)


def draw_node_section(ax):
    """Cross-section at node i, seen along t^i (out of the page)."""
    X = rod_nodes()
    t, F = rod_frames(X)
    i = I_NODE
    tau = signed_angle(t[i], F["pa"], F["a_i"])            # tau^ref_i
    th = signed_angle(t[i], F["a_i"], F["m_i"])            # theta^i
    th0 = signed_angle(t[i], F["pa"], F["pm"])             # theta^{i-1} (kept by transport)
    tw = signed_angle(t[i], F["pm"], F["m_i"])             # material twist tau_i
    assert abs(tw - (th - th0 + tau)) < 1e-9
    panel_letter(ax, "letter_b", SPLIT1 + 0.03, H - 0.01, "(b)")
    c, R = np.array([2.84, 2.13]), 0.30
    base = np.deg2rad(30.0)                                 # P a_1^{i-1} drawn here
    section(ax, "secb", c, R, m(B("t") + "^{i}"), (0.0, -0.11))
    ray(ax, "secb_pa", c, base, R, C_REF, ls=DASH)
    ray(ax, "secb_pm", c, base + th0, R, C_MAT, ls=DASH)
    ray(ax, "secb_a", c, base + tau, R, C_REF)
    ray(ax, "secb_m", c, base + tau + th, R, C_MAT)
    arc2(ax, "secb_tau", c, 0.62 * R, base, base + tau, color=C_REF)
    arc2(ax, "secb_theta", c, 0.36 * R, base + tau, base + tau + th, color=C_MAT)
    arc2(ax, "secb_twist", c, 1.12 * R, base + th0, base + th0 + tw, color=INK)
    rr = RAY * R
    for gid, ang, s, col in (("pa", base, B("P") + B("a") + "_1^{i-1}", C_REF),
                             ("pm", base + th0, B("P") + B("m") + "_1^{i-1}", C_MAT),
                             ("a", base + tau, B("a") + "_1^{i}", C_REF),
                             ("m", base + tau + th, B("m") + "_1^{i}", C_MAT)):
        place(ax, f"secb_lab_{gid}", c + rr * np.array([np.cos(ang), np.sin(ang)]), m(s),
              np.rad2deg(ang), color=col, dists=(0.02, 0.05, 0.08))
    for gid, a0, a1, r0, s, col, sz in (
            ("tau", base, base + tau, 0.62, r"\tau^{\mathrm{ref}}_i", C_REF, FS_TXT),
            ("theta", base + tau, base + tau + th, 0.36, r"\theta^{i}", C_MAT, FS_SYM),
            ("twist", base + th0, base + th0 + tw, 1.12, r"\tau_i", INK, FS_SYM)):
        mid = 0.5 * (a0 + a1)
        place(ax, f"secb_lab_{gid}", c + r0 * R * np.array([np.cos(mid), np.sin(mid)]), m(s),
              np.rad2deg(mid), size=sz, color=col, dists=(0.02, 0.04, 0.06, 0.09, 0.12))


# ---------------------------------------------------------------- (c)
def draw_pose(ax):
    """Gripper pose at x_{N-2}: Q = Rot_z(alpha) Rot_y(-beta) Rot_x(gamma).

    Every angle is drawn in the plane normal to its rotation axis:
    alpha about e_z (e_x -> t_h), -beta about n = Rot_z(alpha) e_y (t_h -> t),
    gamma about t (n -> m_1)."""
    t, n, m1, m2 = pose_frame(ALPHA, BETA, GAMMA)
    e_bar = 1.0
    La, Lv = 0.50, 0.56                   # world axes, n and m_1
    g = 0.45 * e_bar                      # gripper size (jaw spacing) as in gripper()
    ext = [np.zeros(3), 1.40 * e_bar * t, La * EZ, Lv * m1, Lv * n, La * np.array([1.0, 0, 0]),
           La * np.array([0, 1.0, 0]), 1.4 * e_bar * t + 0.30 * g * m1, 1.4 * e_bar * t - 0.30 * g * m1,
           0.42 * e_bar * t + 0.30 * g * m1, 0.42 * e_bar * t - 0.30 * g * m1]
    cam = fit_cam(40, -72, ext, (0.30, 0.20, SPLIT2 - 0.10, ROW2_TOP - 0.16))
    panel_letter(ax, "letter_c", 0.02, ROW2_TOP - 0.03, "(c)")
    O = np.zeros(3)                       # x_{N-2}
    xb = O + e_bar * t                    # x_{N-1} = p
    ex, ey = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    th_xy = np.array([np.cos(ALPHA), np.sin(ALPHA), 0.0])
    # the three elementary rotations of Q, checked: alpha about e_z takes e_x -> t_h and
    # e_y -> n; -beta about n takes t_h -> t; gamma about t takes n -> m_1
    for u0, k, ang, u1 in ((ex, EZ, ALPHA, th_xy), (ey, EZ, ALPHA, n), (th_xy, n, -BETA, t),
                           (n, t, GAMMA, m1)):
        assert np.allclose(rot(u0, k, ang), u1), "rotation convention"

    # world axes through x_{N-2} (thin, black) and the horizontal projection of t
    tips = {k: arrow(ax, f"ax_{k}", cam(O), cam(La * v), color=INK, lw=LW_AX)
            for k, v in (("x", ex), ("y", ey), ("z", EZ))}
    polyline(ax, "t_h", cam(np.array([O, 0.84 * th_xy])), lw=LW_AX, ls=DASH)

    # gripper edge and gripper (jaws along +/- m_1)
    polyline(ax, "rod_edge", cam(np.array([O, xb])), lw=LW_ROD, z=5)
    node(ax, "node_a", cam(O), True)
    node(ax, "node_b", cam(xb), True)
    gripper(ax, cam, "gripc", O, xb, m1, size=0.45)

    # n, m_1
    p_n = arrow(ax, "vec_n", cam(O), cam(Lv * n), color=C_N)
    p_m = arrow(ax, "vec_m1", cam(O), cam(Lv * m1), color=C_MAT)

    # the three angles, each about its own axis
    R_A, R_B, R_G = 0.34, 0.70, 0.28
    arc3(ax, cam, "arc_alpha", O, ex, EZ, ALPHA, R_A)               # about e_z
    arc3(ax, cam, "arc_beta", O, th_xy, -n, BETA, R_B)              # -beta about n
    arc3(ax, cam, "arc_gamma", O, n, t, GAMMA, R_G)                 # about t

    # labels: angles first (nearest their arcs), then vectors, then points
    for r_al in (0.44, 0.48, 0.52, 0.56, 0.60, 0.66, 0.74):                  # alpha: on its bisector, inside its wedge
        lab = text(ax, "lab_alpha", cam(r_al * rot(ex, EZ, 0.5 * ALPHA)), m(r"\alpha"))
        _TEXTS.remove(lab)
        if _free(_box(lab)):
            break
        lab.remove()
    _TEXTS.append(lab)
    for gid, P3, ang in (("gamma", R_G * rot(n, t, 0.5 * GAMMA), 200),
                         ("beta", R_B * rot(th_xy, -n, 0.5 * BETA), 0)):
        place(ax, f"lab_{gid}", cam(P3), m("\\" + gid), ang, dists=(0.02, 0.04, 0.07, 0.10))
    place(ax, "lab_n", p_n, m(B("n")), 100, color=C_N)
    place(ax, "lab_m1", p_m, m(B("m") + "_1"), 150, color=C_MAT)
    for k, ang in (("z", 90), ("y", 30), ("x", -60)):
        place(ax, f"lab_e{k}", tips[k], m(B("e") + f"_{k}"), ang)
    place(ax, "lab_xa", cam(O), m(B("x") + "_{N-2}"), 220)
    place(ax, "lab_xb", cam(xb), m(B("x") + "_{N-1}=" + B("p")), -60, dists=(0.08, 0.12, 0.16))
    place(ax, "lab_t", cam(0.80 * R_B * t), m(B("t")), 90, dists=(0.03, 0.06, 0.09, 0.12, 0.15, 0.18))


# ---------------------------------------------------------------- (d)
def draw_gripper_section(ax):
    """Gripper edge seen along t^{N-2}: n, a_1^{N-2}, m_1^{N-2}; theta = gamma - phi~."""
    t, n, m1, _ = pose_frame(ALPHA, BETA, GAMMA)
    a1 = rot(n, t, PHI_T)
    phi = signed_angle(t, n, a1)
    gam = signed_angle(t, n, m1)
    th = signed_angle(t, a1, m1)
    assert abs(th - (gam - phi)) < 1e-9
    panel_letter(ax, "letter_d", SPLIT2 + 0.03, ROW2_TOP - 0.03, "(d)")
    c, R = np.array([2.74, 0.62]), 0.34
    base = np.deg2rad(-20.0)
    section(ax, "secd", c, R, m(B("t") + "^{N-2}"), (0.0, -0.12))
    ray(ax, "secd_n", c, base, R, C_N)
    ray(ax, "secd_a", c, base + phi, R, C_REF)
    ray(ax, "secd_m", c, base + gam, R, C_MAT)
    arc2(ax, "secd_phi", c, 0.28 * R, base, base + phi, color=C_REF)
    arc2(ax, "secd_theta", c, 0.45 * R, base + phi, base + gam, color=C_MAT)
    arc2(ax, "secd_gamma", c, 1.12 * R, base, base + gam, color=INK)
    mid = base + phi + 0.5 * th                             # theta^{N-2}: on the bisector of its wedge
    text(ax, "secd_lab_theta", c + 0.74 * R * np.array([np.cos(mid), np.sin(mid)]),
         m(r"\theta^{N-2}"), color=C_MAT, size=FS_TXT)
    for gid, a0, a1, r0, s, col in (("phi", base, base + phi, 0.28, r"\tilde{\varphi}", C_REF),
                                    ("gamma", base, base + gam, 1.12, r"\gamma", INK)):
        mid = 0.5 * (a0 + a1)
        place(ax, f"secd_lab_{gid}", c + r0 * R * np.array([np.cos(mid), np.sin(mid)]), m(s),
              np.rad2deg(mid), color=col, dists=(0.02, 0.04, 0.06, 0.09, 0.12),
              size=FS_TXT if gid == "theta" else FS_SYM)
    rr = RAY * R
    for gid, ang, s, col in (("n", base, B("n"), C_N), ("a", base + phi, B("a") + "_1^{N-2}", C_REF),
                             ("m", base + gam, B("m") + "_1^{N-2}", C_MAT)):
        place(ax, f"secd_lab_{gid}", c + rr * np.array([np.cos(ang), np.sin(ang)]), m(s),
              np.rad2deg(ang), color=col, dists=(0.02, 0.05, 0.08))


# ---------------------------------------------------------------- checks
def _seg_hits_box(a, b, bb, e):
    """Does the segment a-b pass within ``e`` of the box ``bb`` (Liang-Barsky clip)?"""
    x0, y0, x1, y1 = bb.x0 - e, bb.y0 - e, bb.x1 + e, bb.y1 + e
    d = b - a
    t0, t1 = 0.0, 1.0
    for p, q in ((-d[0], a[0] - x0), (d[0], x1 - a[0]), (-d[1], a[1] - y0), (d[1], y1 - a[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return False
            continue
        r = q / p
        if p < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1:
            return False
    return True


def check_layout(fig):
    """No label outside the canvas, no two labels overlapping, no label on a line."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.axes[0].transData.inverted()
    boxes = {t.get_gid(): t.get_window_extent(r).transformed(inv) for t in _TEXTS}
    bad = []
    for g, bb in boxes.items():
        if bb.x0 < 0 or bb.x1 > W or bb.y0 < 0 or bb.y1 > H:
            bad.append(f"{g}: outside the canvas")
    for (g0, b0), (g1, b1) in itertools.combinations(boxes.items(), 2):
        if b0.overlaps(b1):
            bad.append(f"{g0} overlaps {g1}")
    for g, bb in boxes.items():
        for gs, a, b in _SEGS:
            if _seg_hits_box(np.asarray(a), np.asarray(b), bb, 0.004):
                bad.append(f"{g} on line {gs}")
    return sorted(set(bad))


def main():
    with ts.style():
        fig, _ = draw()
        bad = check_layout(fig)
        for b in bad:
            print("[layout]", b)
        ts.save(fig, STEM, formats=("pdf", "svg"), preview=False, tight=False)
        fig.savefig(STEM.with_suffix(".png"), dpi=600)
        plt.close(fig)
    from PIL import Image
    Image.open(STEM.with_suffix(".png")).convert("L").save(STEM.parent / f"{STEM.name}_gray.png")
    if bad:
        raise SystemExit(f"{len(bad)} layout problem(s)")


if __name__ == "__main__":
    main()
