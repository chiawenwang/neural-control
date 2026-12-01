"""Result plotting helpers shared by the training scripts.

* ``save_trajectory_gif`` -> <name>.gif in the run directory (the whole control rollout, frame by frame)
* ``maybe_save_trajectory_gif`` -> the same, but only if ``output.save_gif`` is on
* ``paper_scene`` -> the scene figure of every task for the manuscript: single
  column, IEEE T-RO style (src/tro_style.py), .pdf/.svg with editable text
  plus a .png preview.  The training scripts only say what to draw (rods,
  paths, markers); obstacles, workspace and gripper frames come from
  here, so all task figures look the same.  The other functions are the
  quick-look diagnostics and are unchanged.

Both draw the environment's obstacles translucently (``draw_obstacles``) and
the gripper frames at the clamped ends (``draw_gripper_frames``: x along the
tangent, y the yaw director, z = x cross y), so what the robot holds and what
the rod must avoid are visible in every output.  Everything orientational is
drawn from what the rollout recorded: the gripper axes from the control u_k,
the material frames from the frame state's reference director ``a1_ref`` and
the edge angles in q (:func:`material_frames`).
"""
import os
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter


# ---------------------------------------------------------------------------
# Trajectory animation
# ---------------------------------------------------------------------------

def _positions(q, env):
    """Node coordinates out of a DOF vector, ``(nv, 3)``.

    The DOF vector carries the edge angles after the positions, so a plain
    reshape would be wrong; the environment knows the split.
    """
    return env.positions(q)


def _as_frames(q_traj, max_frames, env):
    """Stack a list of flat q vectors into (n_frames, nv, 3), subsampled.

    Also returns the source step index of every kept frame, so anything else
    derived per step (the tracking target, the material frames) can be
    subsampled to match instead of guessing.
    """
    frames = np.asarray([_positions(q, env) for q in q_traj])
    idx = np.arange(len(frames))
    if max_frames and len(frames) > max_frames:
        # Keep the first and last frame, evenly subsample in between.
        idx = np.unique(np.linspace(0, len(frames) - 1, max_frames).round().astype(int))
        frames = frames[idx]
    return frames, idx


# ---------------------------------------------------------------------------
# Obstacles and gripper frames (drawn in every figure and animation)
# ---------------------------------------------------------------------------

#: The gripper frame's axes: x along the clamped tangent, y the yaw director
#: (the cross-section direction the gripper holds), z = x cross y.
_GRIPPER_AXIS_COLORS = ("#d62728", "#2ca02c", "#1f77b4")
_GRIPPER_AXIS_LABELS = ("gripper x (tangent)", "gripper y (m1)", "gripper z (m2)")


def draw_obstacles(ax, env, alpha=0.35, color="steelblue"):
    """Draw the environment's rigid obstacles translucently.

    Spheres and pegs from ``env.obstacles``.  Returns the artists.
    """
    artists = []
    for obs in getattr(env, "obstacles", []) or []:
        if hasattr(obs, "draw_surface"):                   # the peg (a cylinder)
            artists.extend(obs.draw_surface(ax, alpha=alpha, color=color))
            continue
        if hasattr(obs, "draw") or not hasattr(obs, "radius"):
            continue
        u = np.linspace(0, 2 * np.pi, 24)
        v = np.linspace(0, np.pi, 16)
        xs = obs.cx + obs.radius * np.outer(np.cos(u), np.sin(v))
        ys = obs.cy + obs.radius * np.outer(np.sin(u), np.sin(v))
        zs = obs.cz + obs.radius * np.outer(np.ones_like(u), np.cos(v))
        artists.append(ax.plot_surface(xs, ys, zs, color=color, alpha=alpha, linewidth=0,
                                       shade=True))
    return artists


def draw_workspace(ax, env, color="darkorange"):
    """Draw the gripper workspace (``env.workspace_box``, set by ``build_env``).

    A wireframe box over the allowed gripper
    positions; nothing when the workspace is off.  Returns the artists.
    """
    box = getattr(env, "workspace_box", None)
    if box is None:
        return []
    lo, hi = box
    label = "gripper workspace"
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])])
    artists = []
    for i in range(8):
        for j in range(i + 1, 8):
            if np.count_nonzero(corners[i] != corners[j]) == 1:      # an edge of the box
                seg = corners[[i, j]]
                artists.extend(ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=color, lw=1.0,
                                       ls="--", alpha=0.8, label=label if not artists else None))
    return artists


def gripper_frames(env, q, u):
    """``[(origin, axes), ...]`` of both gripped ends.

    ``axes`` is ``(3, 3)`` with the rows x, y, z: the columns of the gripper's
    ``R = Rz(th) Ry(-ph) Rx(yaw) = [t m1 m2]`` (``rodframes.gripper_rotation``):
    x the tangent, y the material director ``m1`` it holds, z = x cross y.  The orientation is the control's: ``u`` (12 values) is the
    command ``q`` was solved under (the rollout records it per step); ``q``
    gives the origins.
    """
    from rodframes import gripper_rotation
    if u is None:
        raise ValueError("gripper_frames needs the control u that q was solved under "
                         "(recorded per step as rec['u'] / U)")
    u = np.asarray(u, dtype=float).reshape(-1)
    if u.size != 12:
        raise ValueError(f"gripper_frames: u must have 12 values, got {u.size}")
    pos = _positions(q, env)
    out = []
    for node, pose in ((0, u[3:6]), (len(pos) - 1, u[9:12])):
        R = gripper_rotation(*pose)
        out.append((pos[node], R.T.copy()))
    return out


def draw_gripper_frames(ax, env, q, length, u, linewidth=2.0):
    """Draw the gripper frames of ``q`` as arrows of ``length``; returns the artists.

    ``u``: the control ``q`` was solved under (see :func:`gripper_frames`).
    """
    artists = []
    for origin, axes in gripper_frames(env, q, u):
        for a, color in zip(axes, _GRIPPER_AXIS_COLORS):
            d = a * length
            artists.append(ax.quiver(origin[0], origin[1], origin[2], d[0], d[1], d[2],
                                     color=color, linewidth=linewidth,
                                     arrow_length_ratio=0.25, zorder=11))
    return artists


def gripper_frame_legend(ax):
    """Legend entries for the gripper axes (a quiver has none of its own)."""
    from matplotlib.lines import Line2D
    for color, label in zip(_GRIPPER_AXIS_COLORS, _GRIPPER_AXIS_LABELS):
        ax.add_line(Line2D([], [], color=color, lw=2, label=label))


# ---------------------------------------------------------------------------
# Material frames (torsion only)
# ---------------------------------------------------------------------------

#: The material director m1 in the paper scene figures.
_M1_COLOR = "#d55e00"


def material_frames(env, q, a1):
    """``(midpoints, t, m1, m2)`` of every edge at ``q``, each ``(ne, 3)``.

    ``a1`` is the frame state's reference director at ``q`` (``a1_ref``, which
    the rollout records per step after the step's commit, so it belongs to
    that step's ``q``); ``a2 = t x a1`` and the material frame is the reference
    frame rotated by the edge angle in ``q`` (rodframes.material_directors).
    """
    from rodframes import material_directors
    X = _positions(q, env)
    theta = np.asarray(q, dtype=float)[env.n_pos:]
    t = np.diff(X, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    a1 = np.asarray(a1, dtype=float)
    m1, m2 = material_directors(a1, np.cross(t, a1), theta)
    return 0.5 * (X[1:] + X[:-1]), t, m1, m2


#: Look of the rollout GIF (same as scripts/make_demo_der_rotation.py): one rod
#: colour, node dots, black clamped ends, red material directors m1, orange
#: contact nodes, an RGB triad per gripper, opaque grey pegs and a floor shadow.
_GIF_ROD = "#13658b"
_GIF_CONTACT = "#ea580c"
_GIF_DIRECTOR = "#dc2626"
_GIF_TRIAD = ("#ef4444", "#16a34a", "#2563eb")
_GIF_PEG, _GIF_PEG_CAP, _GIF_PEG_EDGE = "#c9d1dc", "#e2e8f0", "#64748b"
_GIF_SHADOW = "#cbd5e1"
_GIF_TARGET = "#4b5563"
_GIF_TRACK = "#be552e"
_GIF_INK, _GIF_INK2 = "#111827", "#4b5563"


def _contact_nodes(env, X, width=4.0):
    """Mask of the nodes within ``width`` smoothing lengths of a peg surface."""
    mask = np.zeros(len(X), dtype=bool)
    for obs in getattr(env, "obstacles", []) or []:
        if hasattr(obs, "r_rod") and hasattr(obs, "eps"):
            gap = np.hypot(X[:, 0] - obs.cx, X[:, 2] - obs.cz) - (obs.radius + obs.r_rod)
            mask |= gap < width * obs.eps
    return mask


class _Occlusion:
    """Draw order of the GIF scene under the orthographic camera ``view``.

    mplot3d sorts whole artists, not pixels, so an opaque peg would either hide
    the whole rod or none of it.  Instead every point is ray-cast towards the
    camera against the (cut) pegs: a point a peg hides gets a ``zorder`` just
    below that peg's, any other point one above all pegs.  Pegs are ranked by
    depth (far peg first)."""

    FRONT = 100.0

    @staticmethod
    def eye_of(view):
        """Unit vector towards the camera of ``view = (elev, azim)`` (degrees)."""
        el, az = np.deg2rad(view)
        return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])

    def __init__(self, pegs, view):
        self.eye = self.eye_of(view)
        self.pegs = pegs                          # [(cx, cz, radius, y0, y1), ...]
        depth = [self.eye @ (cx, 0.5 * (y0 + y1), cz) for cx, cz, _, y0, y1 in pegs]
        self.peg_z = 10.0 + 10.0 * np.argsort(np.argsort(depth))

    def layer(self, P):
        """``zorder`` base per point ``(n, 3)``: below the farthest peg hiding it, else FRONT."""
        P = np.atleast_2d(P)
        z = np.full(len(P), self.FRONT)
        ex, ey, ez = self.eye
        a = ex * ex + ez * ez
        for (cx, cz, r, y0, y1), pz in zip(self.pegs, self.peg_z):
            dx, dz = P[:, 0] - cx, P[:, 2] - cz
            b = 2 * (dx * ex + dz * ez)
            disc = b * b - 4 * a * (dx * dx + dz * dz - r * r)
            root = np.sqrt(np.maximum(disc, 0.0))
            t0, t1 = (-b - root) / (2 * a), (-b + root) / (2 * a)       # inside the circle
            if abs(ey) > 1e-12:                                        # inside the y range
                ta, tb = (y0 - P[:, 1]) / ey, (y1 - P[:, 1]) / ey
                t0, t1 = np.maximum(t0, np.minimum(ta, tb)), np.minimum(t1, np.maximum(ta, tb))
            hidden = (disc > 0) & (t1 > np.maximum(t0, 0.0) + 1e-9)
            z[hidden] = np.minimum(z[hidden], pz - 1.0)
        return z

    def runs(self, P, sub=4):
        """``[(polyline, zorder base), ...]``: ``P`` subdivided ``sub`` times per segment
        and cut where the layer changes, so each piece is drawn in its own layer."""
        P = np.asarray(P, dtype=float)
        if len(P) < 2:
            return [(P, self.layer(P)[0])] if len(P) else []
        t = (np.arange(sub) / sub)[None, :, None]
        Q = np.vstack([(P[:-1, None] * (1 - t) + P[1:, None] * t).reshape(-1, 3), P[-1:]])
        z = self.layer(0.5 * (Q[1:] + Q[:-1]))
        cuts = np.flatnonzero(np.diff(z)) + 1
        return [(Q[a:b + 1], z[a]) for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(z)])]


def _gif_pegs(env, rod_y, rod_len, eye_y, reach):
    """``[(cx, cz, radius, y0, y1), ...]``: the pegs cut around the rod's y range
    ``rod_y``, reaching ``reach[0]`` rod lengths out on the camera side and
    ``reach[1]`` on the far side (the near end sticking out shows what is in front)."""
    near, far = reach[0] * rod_len, reach[1] * rod_len
    lo, hi = (rod_y[0] - near, rod_y[1] + far) if eye_y < 0 else (rod_y[0] - far, rod_y[1] + near)
    return [(obs.cx, obs.cz, obs.radius, max(obs.cy - obs.half_length, lo),
             min(obs.cy + obs.half_length, hi))
            for obs in getattr(env, "obstacles", []) or [] if hasattr(obs, "draw_surface")]


def _light_azdeg(eye):
    """Compass azimuth (deg, clockwise from north = +y) of a light 40 deg left of the camera."""
    return (90.0 - np.degrees(np.arctan2(eye[1], eye[0])) - 40.0) % 360.0


def _draw_pegs(ax, env, occ):
    """Opaque pegs (``occ.pegs``, in ``occ``'s layers): shaded side, the cap facing
    the camera and the two silhouette lines; spheres as in :func:`draw_obstacles`."""
    from matplotlib.colors import LightSource
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    th = np.linspace(0.0, 2 * np.pi, 72)
    light = LightSource(azdeg=_light_azdeg(occ.eye), altdeg=55)
    ex, ey, ez = occ.eye
    for (cx, cz, r, y0, y1), pz in zip(occ.pegs, occ.peg_z):
        T, Y = np.meshgrid(th[::-1], (y0, y1))         # this order: normals point outwards
        ax.plot_surface(cx + r * np.cos(T), Y, cz + r * np.sin(T), color=_GIF_PEG,
                        linewidth=0, shade=True, antialiased=False, lightsource=light,
                        zorder=pz)
        y_cap = y0 if ey < 0 else y1
        rim = np.column_stack([cx + r * np.cos(th), np.full_like(th, y_cap), cz + r * np.sin(th)])
        ax.add_collection3d(Poly3DCollection([rim], facecolor=_GIF_PEG_CAP,
                                             edgecolor=_GIF_PEG_EDGE, linewidth=0.9, zorder=pz + 0.5))
        for a in np.arctan2(-ex, ez) + np.array([0.0, np.pi]):         # silhouette generators
            ax.plot([cx + r * np.cos(a)] * 2, [y0, y1], [cz + r * np.sin(a)] * 2,
                    color=_GIF_PEG_EDGE, lw=0.9, zorder=pz + 0.5)
    spheres = [o for o in getattr(env, "obstacles", []) or [] if not hasattr(o, "draw_surface")]
    if spheres:
        draw_obstacles(ax, SimpleNamespace(obstacles=spheres), alpha=0.45, color=_GIF_PEG)


def _step_errors(frames, env, target, target_shape, track):
    """``(error per frame in mm, label)``: the shape RMS over the free nodes, the
    tracked node's distance to the per-step target, or to the fixed target."""
    if target_shape is not None:
        free = getattr(env, "free_index", None)
        nodes = (np.unique(free[free < env.n_pos] // 3) if free is not None
                 else np.arange(frames.shape[1]))
        d = frames[:, nodes] - np.asarray(target_shape, dtype=float)[nodes]
        return 1e3 * np.sqrt(np.mean(np.sum(d ** 2, axis=2), axis=1)), "Shape RMS [mm]"
    if target is None:
        return None, None
    if target.ndim == 2:
        n = min(len(frames), len(target))
        err = np.full(len(frames), np.nan)
        err[:n] = np.linalg.norm(frames[:n, track] - target[:n], axis=1)
        return 1e3 * err, "Tracking error [mm]"
    return 1e3 * np.linalg.norm(frames[:, track] - target, axis=1), "Distance to target [mm]"


def save_trajectory_gif(q_traj, env, target_pos, save_path='outputs',
                        filename='control_animation.gif',
                        fps=20, dpi=100, max_frames=200, title='DLO control rollout',
                        track_node=None, track_label='Midpoint', gripper_node=None,
                        target_shape=None, u_traj=None, a1_traj=None,
                        view=(22, -74), zoom=0.95, hold=(0.5, 1.5), error_panel=True,
                        peg_reach=(0.18, 0.05)):
    """Animate the full control rollout of the rod and write it out as a GIF.

    Parameters
    ----------
    q_traj : sequence of flat configuration vectors (one DOF vector each),
        one per control step -- i.e. the committed rollout, not a training epoch.
    target_pos : the point-to-point target ``(3,)``, or a tracking target
        trajectory ``(n_steps, 3)``; a trajectory is drawn as a dashed curve
        with the current target marked on it.
    track_node : the node whose position and path are highlighted (default:
        the mid node) when there is a target point or path; ``track_label``
        names it in the legend.
    gripper_node : if given, that node's path is drawn as well (the gripper).
    target_shape : a whole target rod shape ``(nv, 3)`` (shape formation),
        drawn as a static dashed curve; ``target_pos`` may then be None.
    u_traj : the controls ``q_traj`` was solved under, one per entry (the
        recorded U): the gripper axes.  Required.
    a1_traj : the recorded frame state's ``a1_ref``, one per entry: the
        material directors m1 drawn on every other edge.  Required.
    view : ``(elev, azim)`` of the orthographic camera; ``zoom`` its zoom.
    hold : seconds the first and the last frame stay on screen.
    error_panel : plot the error per step (shape RMS, tracking error or
        distance to the target) under the scene, with the current step marked.
    peg_reach : how far (rod lengths) the cut pegs reach past the rod's y range
        on the camera side and on the far side.

    The style is the one of ``scripts/make_demo_der_rotation.py``: no axes,
    an equal-scale box fitted to the rod, targets and pegs, node dots, black
    clamped ends, nodes touching a peg in orange, a floor shadow and an RGB
    gripper triad (x along the clamped tangent, y the yaw director, z their
    cross product) at both ends.  The pegs are opaque and cut around the rod;
    whatever a peg hides is drawn behind it (:class:`_Occlusion`).

    Returns the path written, or ``None`` if there was nothing to animate.
    """
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D

    if q_traj is None or len(q_traj) == 0:
        print("No trajectory recorded - skipping GIF.")
        return None
    if u_traj is None or a1_traj is None:
        raise ValueError("save_trajectory_gif needs the recorded controls (u_traj) and "
                         "frame state (a1_traj) of every step")
    all_frames = np.asarray([_positions(q, env) for q in q_traj])
    frames, src_idx = _as_frames(q_traj, max_frames, env)
    n_steps = len(q_traj)
    track = env.mid_node if track_node is None else int(track_node)
    target = None if target_pos is None else np.asarray(target_pos, dtype=float)
    is_traj_target = target is not None and target.ndim == 2
    shape = None if target_shape is None else np.asarray(target_shape, dtype=float)
    errors, error_label = _step_errors(all_frames, env, target, shape, track)
    if not error_panel:
        errors = None
    rod_len = float(np.linalg.norm(np.diff(all_frames[0], axis=0), axis=1).sum())

    # An equal-scale box around everything that moves or is aimed at and the
    # pegs, cut around the rod in y.
    rod_y = (all_frames[..., 1].min(), all_frames[..., 1].max())
    occ = _Occlusion(_gif_pegs(env, rod_y, rod_len, _Occlusion.eye_of(view)[1], peg_reach), view)
    pts = [all_frames.reshape(-1, 3)]
    if target is not None:
        pts.append(target.reshape(-1, 3))
    if shape is not None:
        pts.append(shape)
    for cx, cz, r, y0, y1 in occ.pegs:
        pts.append(np.array([[cx - r, y0, cz - r], [cx + r, y1, cz + r]]))
    for lo_o, hi_o in obstacle_bounds(env):
        if not any(np.isclose(lo_o[0], cx - r) for cx, _, r, _, _ in occ.pegs):
            pts.append(np.stack([lo_o, hi_o]))
    pts = np.vstack(pts)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pad = 0.06 * (hi - lo).max()
    lo, hi = lo - pad, hi + pad
    z_floor = lo[2]

    # mplot3d fits the scene into a square inside the axes, so the 3D axes is a
    # square as wide as the figure, centred on the scene band; its empty top and
    # bottom fall outside the figure or under the error panel.
    width, band = 7.2, 4.2                       # in: figure width, scene band height
    below = 2.05 if errors is not None else 0.75   # in: legend (+ error panel)
    head = 0.8                                   # in: title above the scene band
    height = band + below + head
    fig = plt.figure(figsize=(width, height), facecolor="white")
    centre = (below + 0.5 * band) / height
    ax = fig.add_axes([0.0, centre - 0.5 * width / height, 1.0, width / height],
                      projection="3d", zorder=0)
    ax_err = None
    if errors is not None:
        ax_err = fig.add_axes([0.12, 0.55 / height, 0.82, 1.0 / height], zorder=1)
    ax.set_facecolor("white")
    ax.set_axis_off()
    ax.set_proj_type("ortho")
    ax.view_init(elev=view[0], azim=view[1])
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
    ax.set_box_aspect(hi - lo, zoom=zoom)
    ax.computed_zorder = False                   # draw order from _Occlusion

    _draw_pegs(ax, env, occ)
    handles = [(Line2D([], [], color=_GIF_ROD, lw=2.4, marker="o", ms=4.5, mfc=_GIF_ROD,
                       mec="white", mew=0.4), "DLO")]
    def polyline(P, **kw):
        return [ax.plot(*piece.T, zorder=z + 0.1, **kw)[0] for piece, z in occ.runs(P)]

    dashed = dict(color=_GIF_TARGET, ls=(0, (4, 2.5)), lw=1.6, alpha=0.9)
    if shape is not None:
        polyline(shape, **dashed)
        handles.append((Line2D([], [], color=_GIF_TARGET, ls=(0, (4, 2.5)), lw=1.6),
                        "Target shape"))
    if is_traj_target:
        polyline(target, **dashed)
        handles.append((Line2D([], [], color=_GIF_TARGET, ls=(0, (4, 2.5)), lw=1.6),
                        "Reference path"))
    elif target is not None:
        ax.scatter(*target, s=110, marker="x", color=_GIF_TARGET, linewidths=2.4,
                   depthshade=False, zorder=occ.layer(target)[0] + 0.6)
        handles.append((Line2D([], [], color=_GIF_TARGET, marker="x", ls="none", ms=8, mew=2.2),
                        "Target"))
    show_track = target is not None
    if show_track:
        handles.append((Line2D([], [], color=_GIF_TRACK, lw=1.8), f"{track_label} path"))
    if gripper_node is not None:
        handles.append((Line2D([], [], color=_GIF_INK2, lw=1.0, ls=":"), "Gripper path"))
    if getattr(env, "obstacles", None):
        handles.append((Line2D([], [], color=_GIF_CONTACT, marker="o", ls="none", ms=6,
                               mec="white", mew=0.4), "Contact"))
    handles.append((Line2D([], [], color=_GIF_DIRECTOR, lw=1.6), r"Director $\mathbf{m}_1$"))
    handles.append((tuple(Line2D([], [], color=c, lw=2.2) for c in _GIF_TRIAD),
                    "Gripper frame"))
    fig.legend(*zip(*handles), loc="lower center",
               bbox_to_anchor=(0.5, (below - 0.6) / height),
               ncol=len(handles) if len(handles) <= 5 else -(-len(handles) // 2), fontsize=9, frameon=False, columnspacing=1.4,
               handlelength=2.2, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)})

    top = 1 - 0.2 / height
    fig.text(0.04, top, title, fontsize=12.5, fontweight="bold", color=_GIF_INK,
             va="top", ha="left")
    title_right = fig.text(0.96, top, "", fontsize=11.5, color=_GIF_INK, va="top", ha="right")
    error_name = {"Shape RMS [mm]": "RMS"}.get(error_label, (error_label or "").split(" [")[0].lower())

    marker = cursor = None
    if ax_err is not None:
        steps = np.arange(1, n_steps + 1)
        ax_err.set_facecolor("white")
        ax_err.plot(steps, errors, color=_GIF_ROD, lw=1.8)
        finite = errors[np.isfinite(errors) & (errors > 0)]
        if finite.size and finite.max() / finite.min() > 50:
            ax_err.set_yscale("log")
        marker, = ax_err.plot([], [], "o", color=_GIF_ROD, ms=6, mec="white", mew=0.8, zorder=6)
        cursor = ax_err.axvline(1, color="#374151", ls=":", lw=1.2)
        ax_err.set_xlim(1, n_steps)
        ax_err.set_xlabel("Control step", fontsize=9.5, color="#374151")
        ax_err.set_ylabel(error_label, fontsize=9.5, color="#374151")
        ax_err.tick_params(labelsize=8.5, colors=_GIF_INK2)
        ax_err.grid(alpha=0.22)
        for side in ("top", "right"):
            ax_err.spines[side].set_visible(False)

    dynamic = []
    director_len = 0.065 * rod_len
    triad_len = 0.13 * rod_len

    def scatter(P, z, **kw):
        """``P`` scattered layer by layer (``z`` the layer of each point)."""
        for layer in np.unique(z):
            dynamic.append(ax.scatter(*P[z == layer].T, depthshade=False, zorder=layer + 0.3,
                                      **kw))

    def draw(k):
        while dynamic:
            dynamic.pop().remove()
        i = int(src_idx[k])
        X = frames[k]
        dynamic.extend(ax.plot(X[:, 0], X[:, 1], np.full(len(X), z_floor),
                               lw=2.0, color=_GIF_SHADOW, alpha=0.5, zorder=1))
        if show_track:
            dynamic.extend(polyline(all_frames[:i + 1, track], color=_GIF_TRACK, lw=1.8,
                                    alpha=0.95))
        if gripper_node is not None:
            dynamic.extend(polyline(all_frames[:i + 1, gripper_node], color=_GIF_INK2, lw=1.0,
                                    ls=":"))
        dynamic.extend(polyline(X, lw=2.4, color=_GIF_ROD, solid_capstyle="round"))
        inner = np.arange(1, len(X) - 1)
        touch = _contact_nodes(env, X)[inner]
        z_nodes = occ.layer(X)
        for idx, color, size in ((inner[~touch], _GIF_ROD, 22), (inner[touch], _GIF_CONTACT, 32)):
            if len(idx):
                scatter(X[idx], z_nodes[idx], s=size, color=color, edgecolors="white",
                        linewidths=0.45)
        mid, _, m1, _ = material_frames(env, q_traj[i], a1_traj[i])
        mid, m1 = mid[::2], m1[::2]
        z_mid = occ.layer(mid)
        for layer in np.unique(z_mid):
            sel = z_mid == layer
            dynamic.append(ax.quiver(*mid[sel].T, *m1[sel].T, length=director_len,
                                     color=_GIF_DIRECTOR, arrow_length_ratio=0.3, linewidth=1.3,
                                     alpha=0.9, zorder=layer + 0.2))
        scatter(X[[0, -1]], z_nodes[[0, -1]] + 0.2, s=44, marker="s", color=_GIF_INK,
                edgecolors="white", linewidths=0.5)
        for origin, axes in gripper_frames(env, q_traj[i], u_traj[i]):
            z = occ.layer(origin)[0] + 0.6
            for a, color in zip(axes, _GIF_TRIAD):
                dynamic.append(ax.quiver(*origin, *a, length=triad_len, color=color,
                                         linewidth=2.0, arrow_length_ratio=0.28, zorder=z))
        if is_traj_target:
            j = min(i, len(target) - 1)
            dynamic.append(ax.scatter(*target[j], s=70, facecolors="none",
                                      edgecolors=_GIF_TARGET, linewidths=1.8, depthshade=False,
                                      zorder=occ.layer(target[j])[0] + 0.6))
        status = f"step {i + 1} / {n_steps}"
        if errors is not None and np.isfinite(errors[i]):
            status += f"   \u00b7   {error_name} {errors[i]:.3f} mm"
            marker.set_data([i + 1], [errors[i]])
            cursor.set_xdata([i + 1, i + 1])
        title_right.set_text(status)

    os.makedirs(save_path, exist_ok=True)
    out = os.path.join(save_path, filename)
    writer = PillowWriter(fps=fps)
    with writer.saving(fig, out, dpi=dpi):
        for k in range(len(frames)):
            draw(k)
            repeats = 1
            if k == 0:
                repeats = max(1, round(hold[0] * fps))
            elif k == len(frames) - 1:
                repeats = max(1, round(hold[1] * fps))
            for _ in range(repeats):
                writer.grab_frame(facecolor="white")
    plt.close(fig)
    print(f"Saved {len(frames)}-frame animation to {out}")
    return out


def maybe_save_trajectory_gif(cfg, q_traj, env, target_pos, save_path='outputs',
                              filename='control_animation.gif',
                              title='DLO control rollout', **kwargs):
    """``save_trajectory_gif`` gated on the ``output.save_gif`` config switch."""
    out_cfg = cfg.get('output', {}) or {}
    if not out_cfg.get('save_gif', False):
        return None
    return save_trajectory_gif(
        q_traj, env, target_pos, save_path=save_path, filename=filename,
        fps=out_cfg.get('gif_fps', 20),
        dpi=out_cfg.get('gif_dpi', 100),
        max_frames=out_cfg.get('gif_max_frames', 200),
        title=title, **kwargs,
    )


def obstacle_bounds(env):
    """``[(2, 3) array of lo/hi], ...`` of the obstacles ``draw_obstacles`` draws."""
    out = []
    for obs in getattr(env, "obstacles", []) or []:
        if hasattr(obs, "bounds"):
            out.append(np.stack(obs.bounds()).astype(float)[:, :3])
        elif hasattr(obs, "radius") and not hasattr(obs, "draw"):
            c = np.array([obs.cx, obs.cy, obs.cz], dtype=float)
            out.append(np.stack([c - obs.radius, c + obs.radius]))
    return out


#: draw order of the curve roles (obstacles 1 < workspace < rods 3 < paths < markers)
_ROLE_Z = {"reference": 4.1, "achieved": 4.0, "gripper_path": 3.9}


def paper_scene(path, env, *, rod_init=None, rod_final=None, rod_snaps=(),
                rod_labels=("Initial rod", "Final rod"), curves=(), points=(), frames_q=None,
                frames_u=None, frames_a1=None, extent=(), title=None, view=(22, -58), workspace="auto", margin=0.04,
                limits=None, height=3.0, ncol=3):
    """Single-column scene figure for the manuscript; returns the written paths.

    Parameters
    ----------
    path : output path; ``.pdf``, ``.svg`` and a ``.png`` preview are written.
    env : the environment, for the obstacles (``draw_obstacles``),
        ``env.workspace_box`` and the gripper frames.
        May be None (then rods must be node arrays).
    rod_init, rod_final : a DOF vector (``_positions`` splits off the edge
        angles) or a node array ``(nv, 3)``; light gray / blue.
    rod_snaps : intermediate rods, drawn in a gray ramp (light -> dark).
    curves : ``[(points (n, 3), role, label), ...]``, ``role`` a key of
        ``tro_style.ROLE`` ("reference", "achieved", "gripper_path", ...) or a
        style dict.  ``points`` : the same for single markers ("start",
        "goal", "gripper"); ``label=None`` keeps one out of the legend.
    frames_q : DOF vector whose gripper frames are drawn (x/y/z triads).
    frames_u : the control ``frames_q`` was solved under (the recorded u_k);
        required with ``frames_q``.
    frames_a1 : optional, the recorded ``a1_ref`` of ``frames_q``: the material
        director m1 is then drawn on every third edge (as scripts/load_run.py).
    extent : more point sets the view has to contain.
    workspace : how the gripper workspace (``env.workspace_box``) is shown --
        "fit": the view contains the whole box; "clip": the view is fitted to
        the scene and the box drawn where it reaches into it (faces cut by
        the view boundary drawn fainter); "off": not drawn; "auto": "fit"
        if the box is at most 1.6x the scene, else "off".
    margin : room around the scene, as a fraction of its largest side (0.04);
        with "clip", a larger margin shows more of the workspace.
    limits : ``(lo, hi)`` -- the exact view box instead (equal scale); the
        workspace is then clipped to it.  Keep the scene inside: 3D axes do
        not clip lines.
    """
    import tro_style as ts
    pos = lambda x: (np.asarray(x, dtype=float) if np.ndim(x) == 2    # noqa: E731
                     else np.asarray(_positions(x, env), dtype=float))
    co = lambda A: [np.asarray(A, dtype=float).reshape(-1, 3)[:, i] for i in range(3)]  # noqa: E731
    style = lambda r: dict(ts.ROLE[r]) if isinstance(r, str) else dict(r)                   # noqa: E731
    with ts.style():
        fig = plt.figure(figsize=(ts.COL_W, height))
        ax = fig.add_subplot(111, projection="3d")
        ts.style_3d(ax, view=view)
        ext = [np.asarray(e, dtype=float).reshape(-1, 3) for e in extent if np.size(e)]
        scene = []                                    # legend entries that are not plain lines
        # ---- rigid geometry, restyled to one quiet tone; always under the rod
        if env is not None:
            before = ts.snapshot(ax)
            draw_obstacles(ax, env, alpha=0.55, color=ts.OBSTACLE)
            if ts.restyle_scene(ax, before):
                scene.append(ts.scene_handle("Obstacle"))
            ext += obstacle_bounds(env)
        # ---- the rod: start (light), intermediate states (gray ramp), end (blue)
        if rod_init is not None:
            X = pos(rod_init)
            ax.plot(*co(X), **ts.ROLE["rod_init"], zorder=ts.Z_ROD, label=rod_labels[0])
            ext.append(X)
        snaps = [pos(x) for x in rod_snaps] if rod_snaps is not None else []
        for X, c in zip(snaps, ts.snapshot_colors(len(snaps))):
            ax.plot(*co(X), color=c, linewidth=0.7, zorder=ts.Z_ROD - 0.5)
            ext.append(X)
        if rod_final is not None:
            X = pos(rod_final)
            ax.plot(*co(X), **ts.ROLE["rod"], zorder=ts.Z_ROD, label=rod_labels[1])
            ext.append(X)
        # ---- paths and markers
        for P, role, label in curves:
            z = _ROLE_Z.get(role, ts.Z_PATH) if isinstance(role, str) else ts.Z_PATH
            ax.plot(*co(P), **style(role), zorder=z, label=label)
            ext.append(np.asarray(P, dtype=float).reshape(-1, 3))
        for P, role, label in points:
            ax.plot(*co(P), **style(role), zorder=ts.Z_MARK, label=label)
            ext.append(np.asarray(P, dtype=float).reshape(-1, 3))
        # ---- gripper frames (x/y/z triads), one legend entry
        if frames_q is not None and env is not None:
            L = 0.1 * env.rod_length
            before = ts.snapshot(ax)
            draw_gripper_frames(ax, env, frames_q, L, frames_u, linewidth=1.0)
            if frames_a1 is not None:
                mid, _, m1, _ = material_frames(env, frames_q, frames_a1)
                sel = slice(1, None, 3)
                ax.quiver(*mid[sel].T, *(0.5 * L * m1[sel]).T, color=_M1_COLOR,
                          linewidth=0.6, arrow_length_ratio=0.2)
            for a in list(ax.collections) + list(ax.lines):
                if id(a) not in before:
                    a.set_zorder(ts.Z_MARK)
            scene.append(ts.triad_handle(_GRIPPER_AXIS_COLORS))
            for origin, _ in gripper_frames(env, frames_q, frames_u):
                ext.append(np.stack([origin - L, origin + L]))
        # ---- view, workspace, legend
        box = getattr(env, "workspace_box", None) if env is not None else None
        ws_lo, ws_hi = ((np.asarray(box[0], dtype=float)[:3], np.asarray(box[1], dtype=float)[:3])
                        if box is not None else (None, None))
        mode = ts.workspace_mode(workspace, ws_lo, ws_hi, ext) if ws_lo is not None else "off"
        if limits is not None and mode == "fit":    # the view is given: show what is in it
            mode = "clip"
        if mode == "fit":
            ext.append(np.stack([ws_lo, ws_hi]))
        ts.fit_box(ax, ext, pad=margin, limits=limits)
        if mode in ("fit", "clip"):
            h = ts.draw_box(ax, ws_lo, ws_hi, label="Gripper workspace")
            if h is not None:
                scene.append(h)
        handles, _ = ax.get_legend_handles_labels()
        ts.legend_top(fig, ax, handles=handles + scene, ncol=ncol, title=title)
        paths = ts.save(fig, path, width=ts.COL_W)
        plt.close(fig)
    return paths
