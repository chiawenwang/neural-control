"""RSS teaser: the hysteresis loop on the equilibrium landscape ``E(s, theta)``.

    python -m paper_figures.fig_rss_teaser.draw [--scenario obstacle|free] [--workers 4]

Renders the cached computation of ``compute.py`` (computing it first if there
is no cache for the current settings). One figure per scenario, 3.5 x 2.3 in:

(a) ``E(s, theta)`` as a rasterized gray surface, theta (the boundary
    condition) left to right, ``s`` (midpoint height) into the page. The
    realized loop on top: balls joined by dashed links, both colored by
    ``lambda`` (time), arrows beside each branch, a curved arrow for each snap
    (A -> B at the forward fold, B -> A at the reverse fold), the saddle line
    ending at both folds. At ``theta*`` the cross-section ``E(s; theta*)`` and
    two highlighted balls: same clamp angle, two shapes (O1); one valley segment
    is labeled smooth on the branch (O2).
(b) the two rods at ``theta*``: forward leg (branch A) and return leg (branch
    B), with the obstacle.

Outputs (only under this folder): ``fig_rss_teaser[_free].{pdf,svg,png}``
(vector PDF with TrueType fonts, SVG with text as text, PNG at 600 dpi; white
background), ``*_gray.png`` (grayscale check), ``manifest.json`` (QA) and
``data/`` (loop CSV, surface NPZ, ``landscape_summary.json``).
"""
from __future__ import annotations

import paper_figures  # noqa: F401  (src/ on sys.path, BLAS threads)

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                 # noqa: E402
import numpy as np                                              # noqa: E402
from matplotlib.collections import LineCollection               # noqa: E402
from matplotlib.colors import LinearSegmentedColormap           # noqa: E402
from matplotlib.transforms import ScaledTranslation             # noqa: E402
from PIL import Image                                           # noqa: E402

from paper_figures.common import draw, style                    # noqa: E402
from paper_figures.common.export import Exporter                # noqa: E402
from paper_figures.common.paths import rel                      # noqa: E402
from paper_figures.fig_rss_teaser import compute as C           # noqa: E402
from paper_figures.fig_teaser.landscape import (                # noqa: E402  (read-only reuse)
    _arclen, _bar_patches, _beside, _snap_curve, project)

HERE = C.HERE

#: light-to-mid gray for the surface, so the lambda-colored loop stands out
SURFACE_CMAP = LinearSegmentedColormap.from_list("surface_gray", ["#FAFAFA", "#7A7A7A"])


class LocalExporter(Exporter):
    """:class:`Exporter` writing into this folder instead of ``paper_figures/out``."""

    def __init__(self, fig_name, figure_size_in):           # noqa: D107  (no super(): no out/ dirs)
        self.fig_name = fig_name
        self.dirs = {"base": HERE, "components": HERE, "data": C.DATA_DIR}
        C.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.path = HERE / "manifest.json"
        self.manifest = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.manifest.update({"figure": fig_name, "canvas_in": [float(v) for v in figure_size_in]})
        self.manifest.setdefault("components", {})
        self.saved = []


# -------------------------------------------------------------- the loop

def key_states(sc, cfg):
    """Step indices of the balls, in order along the loop, and of theta*."""
    M, (k1, k2) = sc["M"], sc["k_snaps"]
    j, label = sc["j"], sc["branch"]
    j_star = int(round(cfg["draw"]["theta_star_factor"] * sc["theta_c"]["theta_c"] / sc["dtheta"]))
    kA = int(np.nonzero((j == j_star) & (label == "A"))[0][0])
    kB = int(np.nonzero((j == j_star) & (label == "B"))[0][0])
    if j_star not in sc["landscapes"]:
        raise RuntimeError(f"theta* (index {j_star}) has no landscape")
    order = sorted({0, kA, k1 - 1, k1, M // 4, kB, k2 - 1, k2, 3 * M // 4})
    return {"balls": order, "end": M, "kA": kA, "kB": kB, "j_star": j_star,
            "theta_star": float(j_star * sc["dtheta"])}


def saddle_line(sc):
    """The barrier between the two valleys, ``(theta, s, E)``, from the reverse
    fold to the forward fold: validated saddles of the full system at every
    theta with two wells, closed by the two folds."""
    pts = []
    for jj, o in sc["landscapes"].items():
        if len(o["wells"]) < 2:
            continue
        ws = sorted(w["s"] for w in o["wells"])
        cand = [e for e in o["extrema"] if e["kind"] == "max" and e.get("match")
                and ws[0] < e["s_eq"] < ws[-1] and e["min_eig_eq"] < 0]
        if cand:
            e = max(cand, key=lambda e: e["E_eq"])
            pts.append((o["theta"], e["s_eq"], e["E_eq"]))
    for t in (sc["theta_c"], sc["theta_c_rev"]):
        pts.append((t["theta_c"], t["s_at_fold"], t["E_at_fold"]))
    return np.array(sorted(pts))


def surface_mesh(sc, cfg):
    """``(T, S, Z, z_top)``: one row per theta of the landscape grid over one
    common s range (the wells of every theta, padded by ``s_pad`` = [front, back]:
    a tall front wall would hide the front valley); the energy
    is capped at ``z_top``, ``energy_top_margin`` above the highest saddle (the
    walls outside the wells climb two orders of magnitude higher)."""
    dc = cfg["draw"]
    n = dc["panel_a"]["n_s_plot"]
    s_all = sc["s_grid"]
    js = sorted(sc["landscapes"])
    ws = [w["s"] for jj in js for w in sc["landscapes"][jj]["wells"]]
    E_min = min(w["E"] for jj in js for w in sc["landscapes"][jj]["wells"])
    E_sad = max(e["E_eq"] for jj in js for e in sc["landscapes"][jj]["extrema"]
                if e["kind"] == "max" and e.get("match"))
    z_top = E_sad + dc["energy_top_margin"] * (E_sad - E_min)
    s_lo, s_hi = min(ws) - dc["s_pad"][0], max(ws) + dc["s_pad"][1]
    T, S, Z = (np.empty((len(js), n)) for _ in range(3))
    for r, jj in enumerate(js):
        o = sc["landscapes"][jj]
        E = o["grid_E"]
        fin = np.isfinite(E)
        S[r] = np.linspace(s_lo, s_hi, n)
        Z[r] = np.minimum(np.interp(S[r], s_all[fin], E[fin]), z_top)
        T[r] = o["theta"]
    return T, S, Z, z_top


# --------------------------------------------------------------- panel (a)

#: base symbols and their sub/superscripts as separate texts: mathtext scripts
#: are 70 % of the base size, below the 7 pt minimum
SYMBOLS = {"theta_c": [(r"$\theta$", 0.0), (r"$c$", -1.6)],
           "-theta_c": [(r"$-\theta$", 0.0), (r"$c$", -1.6)],
           "theta*": [(r"$\theta$", 0.0), (r"$\ast$", 2.2)]}


def compound_text(ax, x, y, parts, *, gid, ha="center", va="center", size=style.FONT_SIZE,
                  script_size=style.MIN_FONT_SIZE):
    """``parts`` [(text, dy_pt)] set left to right at ``(x, y)`` (data units);
    the first at ``size``, the scripts (dy != 0) at ``script_size``, all one
    alignment as a block."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    texts, widths = [], []
    for i, (txt, dy) in enumerate(parts):
        t = ax.text(x, y, txt, fontsize=size if dy == 0 else script_size, ha="left", va=va)
        t.set_gid(f"{gid}_{i}")
        texts.append((t, dy))
        widths.append(t.get_window_extent(r).width / fig.dpi)
    x0 = {"left": 0.0, "center": -0.5, "right": -1.0}[ha] * sum(widths)
    for (t, dy), w in zip(texts, widths):
        t.set_transform(ax.transData + ScaledTranslation(x0, dy * style.PT, fig.dpi_scale_trans))
        x0 += w
    return [t for t, _ in texts]


def dashed_lambda(ax, P, lam, a, b, *, dash, gap, lw, min_dashes, gid, zorder=7):
    """Dashes along the polyline ``P`` (inches) between arc lengths ``a`` and
    ``b``, each colored by ``lambda`` at its middle; the pattern is fitted so
    the link starts and ends with a whole dash."""
    c = _arclen(P)
    if b <= a:
        return None
    n = max(min_dashes, round(((b - a) / style.PT + gap) / (dash + gap)))
    f = (b - a) / style.PT / (n * dash + (n - 1) * gap)
    segs, cols = [], []
    for i in range(n):
        t0 = a + i * f * (dash + gap) * style.PT
        t1 = t0 + f * dash * style.PT
        t = np.concatenate([[t0], c[(c > t0) & (c < t1)], [t1]])
        segs.append(np.column_stack([np.interp(t, c, P[:, m]) for m in range(2)]))
        cols.append(style.lambda_color(float(np.interp(0.5 * (t0 + t1), c, lam))))
    lc = LineCollection(segs, colors=cols, linewidths=lw, capstyle="butt", zorder=zorder,
                        clip_on=False)
    lc.set_gid(gid)
    ax.add_collection(lc)
    return lc


def draw_panel_a(fig, sc, cfg, ks):
    dc = cfg["draw"]
    pa = dc["panel_a"]
    T, S, Z, z_top = surface_mesh(sc, cfg)
    W, H = fig.get_size_inches()
    l, b, w, h = pa["axes_rect_in"]
    ax = fig.add_axes([l / W, b / H, w / W, h / H], projection="3d")
    ax.set_proj_type("ortho")
    ax.computed_zorder = False
    ax.view_init(elev=pa["elev"], azim=pa["azim"])
    ax.set_box_aspect(pa["box_aspect"], zoom=pa["zoom"])
    th_max = sc["theta_max"]
    box = (-th_max, th_max, float(S.min()), float(S.max()), float(Z.min()), float(Z.max()))
    ax.set_xlim(*box[0:2])
    ax.set_ylim(*box[2:4])
    ax.set_zlim(*box[4:6])
    # gray by height, Lambert-shaded by the face normals in the displayed box
    zc = 0.25 * (Z[:-1, :-1] + Z[1:, :-1] + Z[:-1, 1:] + Z[1:, 1:])
    fc = SURFACE_CMAP((zc - zc.min()) / (np.ptp(zc) + 1e-12))
    asp = np.asarray(pa["box_aspect"], dtype=float)
    P = np.stack([(T - box[0]) / (box[1] - box[0]), (S - box[2]) / (box[3] - box[2]),
                  (Z - box[4]) / (box[5] - box[4])], axis=-1) * asp
    nrm = np.cross(P[1:, :-1] - P[:-1, :-1], P[:-1, 1:] - P[:-1, :-1])
    nrm *= np.sign(nrm[..., 2:3]) / (np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12)
    light = np.asarray(pa["light_dir"], dtype=float)
    amb = pa["light_ambient"]
    fc[..., :3] *= (amb + (1.0 - amb) * np.clip(nrm @ (light / np.linalg.norm(light)), 0, 1))[..., None]
    surf = ax.plot_surface(T, S, Z, facecolors=fc, rstride=1, cstride=1, linewidth=0,
                           antialiased=False, shade=False, rasterized=True, zorder=1)
    surf.set_gid("surface")
    # cross-section at theta* (O1) and the saddle line, in 3D (depth-correct)
    r_star = sorted(sc["landscapes"]).index(ks["j_star"])
    (cut,) = ax.plot(T[r_star], S[r_star], Z[r_star], color=style.INK, lw=pa["theta_star_lw_pt"], zorder=2.5)
    cut.set_gid("theta_star_section")
    for r in range(0, len(T), pa["section_every"]):   # faint constant-theta sections
        if r != r_star:
            (sec,) = ax.plot(T[r], S[r], Z[r], color=pa["section_color"], lw=pa["section_lw_pt"],
                             zorder=1.5)
            sec.set_gid(f"section_{r}")
    sad = saddle_line(sc)
    (line,) = ax.plot(*sad.T, color=pa["saddle_color"], lw=pa["saddle_lw_pt"], zorder=3,
                      solid_capstyle="round")
    line.set_gid("saddle_line")
    draw.unclip(ax)
    ax.set_axis_off()
    fig.canvas.draw()

    # ---- 2D overlay in inches
    ov = fig.add_axes([0, 0, 1, 1])
    ov.set_axis_off()
    ov.set_xlim(0, W)
    ov.set_ylim(0, H)
    ov.set_zorder(ax.get_zorder() + 1)
    p, lam = sc["path"], sc["lam"]
    xyz = np.column_stack([sc["theta"], p["s"], p["E"]])
    balls, end = ks["balls"], ks["end"]
    k1, k2 = sc["k_snaps"]
    C2 = {k: project(fig, ax, xyz[[k]])[0] for k in balls + [end]}
    rad = 0.5 * pa["ball_size_pt"] * style.PT + 0.5 * style.BALL_RING_LW * style.PT
    stops = balls + [end]
    for ka, kb in zip(stops[:-1], stops[1:]):
        if kb in (k1, k2) and ka == kb - 1:
            continue                                   # a snap: its own arrow
        P = project(fig, ax, xyz[ka:kb + 1])
        c = _arclen(P)
        dashed_lambda(ov, P, lam[ka:kb + 1], rad + 0.006, c[-1] - rad - 0.006,
                      dash=pa["link_dash_pt"][0], gap=pa["link_dash_pt"][1], lw=pa["link_lw_pt"],
                      min_dashes=2, gid=f"link_k{ka}_k{kb}")
    # arrows beside each branch, right of the direction of travel
    M = sc["M"]
    segs = {"A_out": (0, k1 - 1), "B_out": (k1, M // 4), "B_back": (M // 4, k2 - 1),
            "A_out2": (k2, 3 * M // 4), "A_back": (3 * M // 4, end)}
    for name in pa["beside_arrows"]:
        ka, kb = segs[name]
        Q = _beside(project(fig, ax, xyz[ka:kb + 1]), pa["beside_offset_in"], pa["beside_trim"],
                    pa["beside_smooth_in"])
        if len(Q) > 2:
            draw.arrow(ov, Q, head_in=pa["head_in"], gid=f"arrow_{name}")
    snaps = {}
    for name, k in (("fwd", k1), ("rev", k2)):
        B = _snap_curve(C2[k - 1], C2[k], pa[f"snap_{name}"], rad + pa["snap_gap_in"])
        draw.arrow(ov, B, head_in=pa["head_in"], gid=f"snap_arrow_{name}")
        snaps[name] = B
    # balls (theta* pair larger)
    for k in balls:
        big = k in (ks["kA"], ks["kB"])
        draw.ball(ov, *C2[k], color=style.lambda_color(lam[k]), gid=f"ball_k{k}",
                  size_pt=pa["ball_size_pt"] * (1.35 if big else 1.0), edge=style.BALL_RING,
                  edge_lw=style.BALL_RING_LW, zorder=9)
    # hand-placed axes: theta along the front edge, s up the right edge, E at the left
    t_lo, t_hi, s_lo, s_hi, z_lo, z_hi = box
    tick, gap, fs = pa["tick_in"], pa["ticklabel_gap_in"], style.FONT_SIZE
    o_t = project(fig, ax, [[t_lo, s_lo, z_lo], [t_hi, s_lo, z_lo]])
    o_s = project(fig, ax, [[t_hi, s_lo, z_lo], [t_hi, s_hi, z_lo]])
    o_e = project(fig, ax, [[t_lo, s_lo, z_lo], [t_lo, s_lo, z_hi]])
    for nm, P in (("theta", o_t), ("s", o_s), ("energy", o_e)):
        draw.polyline(ov, P, color=style.INK, lw=style.LW_AUX, gid=f"axis_{nm}")
    tc = sc["theta_c"]["theta_c"]
    ticks = [(-abs(sc["theta_c_rev"]["theta_c"]), SYMBOLS["-theta_c"]), (0.0, [(r"$0$", 0.0)]),
             (ks["theta_star"], SYMBOLS["theta*"]), (abs(tc), SYMBOLS["theta_c"])]
    for v, parts in ticks:
        q = project(fig, ax, [[v, s_lo, z_lo]])[0]
        draw.polyline(ov, [q, q - [0, tick]], color=style.INK, lw=style.LW_AUX, gid=f"tick_theta_{v:+.3f}")
        compound_text(ov, q[0], q[1] - tick - gap, parts, ha="center", va="top",
                      gid=f"ticklabel_theta_{v:+.3f}")
    off = pa["axis_labels"]
    t = ov.text(*(0.5 * (o_t[0] + o_t[1]) + off["theta"]), r"clamp angle $\theta$",
                fontsize=fs, ha="center", va="center")
    t.set_gid("label_theta")
    t = ov.text(*(o_s[1] + off["s"]), r"$s$", fontsize=style.LABEL_SIZE,
                ha="center", va="center")
    t.set_gid("label_s")
    t = ov.text(*(0.5 * (o_e[0] + o_e[1]) + off["energy"]), "energy", fontsize=fs, ha="center",
                va="center", rotation=90)
    t.set_gid("label_energy")
    # process labels
    lab = pa["labels"]
    sad_xy = project(fig, ax, sad[[0, -1]])
    cut_xy = project(fig, ax, np.column_stack([T[r_star], S[r_star], Z[r_star]]))
    anchors = {"start": (C2[0], "start", "center"),
               "fold_rev": (sad_xy[0], "fold", "center"),
               "fold_fwd": (sad_xy[-1], "fold", "center"),
               "snap_fwd": (snaps["fwd"][int(np.argmax(snaps["fwd"][:, 0]))], "snap", "right"),
               "snap_rev": (snaps["rev"][int(np.argmin(snaps["rev"][:, 0]))], "snap", "right"),
               "same_theta": (cut_xy[int(np.argmax(cut_xy[:, 1]))], "same angle, two shapes",
                              "center")}
    for nm, (b_name, kk) in (("valley_A", ("A", 3 * M // 4)), ("valley_B", ("B", M // 4))):
        anchors[nm] = (C2[kk], b_name, "center")
    for nm, (at, txt, ha) in anchors.items():
        if nm not in lab:
            continue
        t = ov.text(*(np.asarray(at) + lab[nm]), txt, fontsize=fs, ha=ha, va="center",
                    linespacing=0.95)
        t.set_gid(f"label_{nm}")
    # the saddle line's name, along it
    S2 = project(fig, ax, sad)
    c = _arclen(S2)
    i = min(int(np.searchsorted(c, pa["saddle_label_at"] * c[-1])), len(S2) - 2)
    d = S2[i + 1] - S2[i]
    nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    t = ov.text(*(S2[i] + pa["saddle_label_offset_in"] * nrm), "saddle", fontsize=fs,
                color=pa["saddle_color"], ha="center", va="center",
                rotation=float(np.degrees(np.arctan2(d[1], d[0]))), rotation_mode="anchor")
    t.set_gid("label_saddle")
    # O2: along one valley segment, rotated with it
    seg = pa["smooth_segment"]
    ka, kb = segs[seg]
    P = project(fig, ax, xyz[ka:kb + 1])
    c = _arclen(P)
    i = int(np.searchsorted(c, pa["smooth_at"] * c[-1]))
    d = P[min(i + 3, len(P) - 1)] - P[max(i - 3, 0)]
    nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    at = P[i] + pa["smooth_offset_in"] * nrm
    t = ov.text(*at, "smooth on the branch", fontsize=fs, ha="center", va="center",
                rotation=float(np.degrees(np.arctan2(d[1], d[0]))), rotation_mode="anchor")
    t.set_gid("label_smooth")
    return ax, ov, {"box": box, "z_top": z_top, "balls_in": {int(k): C2[k].tolist() for k in C2}}


# --------------------------------------------------------------- panel (b)

def draw_rod(ax, nodes, lam, pb, scale, gid, obstacle=None):
    in2m = 1.0 / scale
    if obstacle is not None:
        draw.circle_obstacle(ax, obstacle["center"], obstacle["radius"], gid=f"obstacle_{gid}")
    draw.polyline(ax, nodes, color=style.lambda_color(lam), lw=style.LW_DATA_THICK,
                  gid=f"rod_{gid}", zorder=3)
    cl, cw = pb["clamp_in"]
    draw.clamp_glyph(ax, nodes[0], nodes[1] - nodes[0], length=cl * in2m, width=cw * in2m,
                     gid=f"clamp_left_{gid}")
    draw.clamp_glyph(ax, nodes[-1], nodes[-2] - nodes[-1], length=cl * in2m, width=cw * in2m,
                     gid=f"clamp_right_{gid}")
    mid = nodes[len(nodes) // 2]
    draw.ball(ax, *mid, color=style.lambda_color(lam), gid=f"ball_{gid}", size_pt=4.2 * 1.35,
              edge=style.BALL_RING, edge_lw=style.BALL_RING_LW, zorder=6)


def draw_panel_b(fig, sc, cfg, ks):
    pb = cfg["draw"]["panel_b"]
    scale = pb["scale_in_per_m"]
    W, H = fig.get_size_inches()
    l, b, w, h = pb["rect_in"]
    ax = fig.add_axes([l / W, b / H, w / W, h / H])
    ax.set_axis_off()
    ax.set_xlim(0, w / scale)
    ax.set_ylim(0, h / scale)
    p, lam = sc["path"], sc["lam"]
    ob = sc.get("obstacle")
    states = [("A", ks["kA"], "A, way out"), ("B", ks["kB"], "B, way back")]
    ext = []
    for _, k, _ in states:
        nd = p["nodes"][k]
        r_ball = 0.5 * 4.2 * 1.35 * style.PT / scale          # the midpoint ball reaches past the rod
        y = [nd[:, 1].min() - r_ball, nd[:, 1].max() + r_ball]
        if ob is not None:
            y += [ob["center"][1] - ob["radius"], ob["center"][1] + ob["radius"]]
        ext.append((min(y), max(y)))
    title_h = pb["title_in"] / scale
    gap = pb["gap_in"] / scale
    y_top = h / scale - pb["header_in"] / scale
    for (name, k, title), (y0, y1) in zip(states, ext):
        nd = p["nodes"][k]
        x0 = 0.5 * (w / scale - (nd[-1, 0] - nd[0, 0])) - nd[0, 0]
        dy = y_top - title_h - y1
        shift = np.array([x0, dy])
        o = None
        if ob is not None:
            o = {"center": np.asarray(ob["center"]) + shift, "radius": ob["radius"]}
        draw_rod(ax, nd + shift, lam[k], pb, scale, f"theta_star_{name}", o)
        t = ax.text(0.5 * w / scale, y_top - 0.5 * title_h, title, fontsize=style.FONT_SIZE,
                    ha="center", va="center")
        t.set_gid(f"label_rod_{name}")
        y_top = dy + y0 - gap
    compound_text(ax, 0.5 * w / scale, h / scale - 0.5 * pb["header_in"] / scale,
                  [(r"both at $\theta = \theta$", 0.0), (r"$\ast$", 2.2)], gid="label_rods_header")
    if y_top + gap < 0:
        raise ValueError(f"panel (b): sketches overflow the column by {-(y_top + gap) * scale:.3f} in")
    return ax


def draw_colorbar(fig, cfg):
    cb = cfg["draw"]["colorbar"]
    W, H = fig.get_size_inches()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    (x0, y0), (bw, bh) = cb["origin_in"], cb["bar_in"]
    _bar_patches(ax, x0, y0, bw, bh, cb["n_patches"], True)
    ym = y0 + 0.5 * bh
    for x, s, ha, fsz in ((x0 - 0.03, "0", "right", style.FONT_SIZE),
                          (x0 + bw + 0.03, "1", "left", style.FONT_SIZE),
                          (x0 + bw + 0.11, r"$\lambda$", "left", style.LABEL_SIZE)):
        t = ax.text(x, ym, s, fontsize=fsz, ha=ha, va="center")
        t.set_gid(f"colorbar_{s.strip('$')}")
    t = ax.text(x0 + 0.5 * bw, y0 + bh + 0.025, "time along the loop", fontsize=style.FONT_SIZE,
                ha="center", va="bottom")
    t.set_gid("colorbar_title")
    return ax


# ------------------------------------------------------------------ data

def write_data(sc, tag, ddir):
    p = sc["path"]
    with open(ddir / f"loop{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "lambda", "theta_rad", "leg", "branch", "s_over_L", "E_over_EI_L",
                    "newton_iterations", "min_hessian_eig", "contact_over_EI_L", "attempts"])
        for k in range(len(sc["lam"])):
            w.writerow([k, f"{sc['lam'][k]:.6f}", f"{sc['theta'][k]:.8f}", int(sc["leg"][k]),
                        sc["branch"][k], f"{p['s'][k]:.8f}", f"{p['E'][k]:.8f}", p["iterations"][k],
                        f"{p['min_eig'][k]:.6e}", f"{p['contact'][k]:.6e}", p["attempts"][k]])
    js = sorted(sc["landscapes"])
    np.savez_compressed(ddir / f"surface{tag}.npz", s_over_L=sc["s_grid"],
                        theta=np.array([sc["landscapes"][j]["theta"] for j in js]),
                        E_over_EI_L=np.array([sc["landscapes"][j]["grid_E"] for j in js]))


# ------------------------------------------------------------------ driver

def render(sc, cfg, ex, stem, draft=None):
    fig = plt.figure(figsize=tuple(cfg["figure"]["size_in"]))
    ks = key_states(sc, cfg)
    _, _, info = draw_panel_a(fig, sc, cfg, ks)
    draw_panel_b(fig, sc, cfg, ks)
    cax = draw_colorbar(fig, cfg)
    for lab, (x, y) in cfg["draw"]["panel_labels"].items():
        t = cax.text(x, y, lab, fontsize=style.LABEL_SIZE, ha="left", va="top", fontweight="bold")
        t.set_gid(f"panel_label_{lab.strip('()')}")
    if draft is not None:                            # unchecked preview while iterating
        fig.savefig(f"{draft}/{stem}.png", dpi=300, facecolor="white")
        plt.close(fig)
        return ks
    ex.save(fig, stem, variant="axes", background="white",
            data_scale={"theta_star_rad": ks["theta_star"], "k_theta_star": [ks["kA"], ks["kB"]],
                        "balls_k": ks["balls"], "panel_b_scale_in_per_m": cfg["draw"]["panel_b"]["scale_in_per_m"],
                        "surface_box": info["box"]},
            notes="hysteresis loop on E(s, theta); (b) rods at theta* from both legs")
    png = HERE / f"{stem}.png"
    Image.open(png).convert("L").save(HERE / f"{stem}_gray.png")
    return ks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", default=None, help="obstacle | free (default: both, main first)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--config", default=str(C.CONFIG_PATH))
    ap.add_argument("--draft", default=None, metavar="DIR",
                    help="only write an unchecked PNG preview into DIR (layout iteration)")
    args = ap.parse_args(argv)
    cfg = C.load_cfg(args.config)
    style.apply()
    res = C.load_or_compute(cfg, workers=args.workers)
    ex = LocalExporter(cfg["figure"]["name"], cfg["figure"]["size_in"])
    main_sc = cfg["draw"]["scenario"]
    names = [args.scenario] if args.scenario else [main_sc] + [n for n in ("obstacle", "free")
                                                               if n != main_sc and n in res]
    summary = {"cache_hash": res.get("_hash"), "settings": res.get("_spec"),
               "units": {"s": "L", "E": "EI/L", "theta": "rad"}, "main_scenario": main_sc}
    for name in ("free", "obstacle"):
        if name in res:
            summary[name] = C.summarize(res[name])
    for name in names:
        sc = res[name]
        stem = cfg["figure"]["name"] + ("" if name == main_sc else f"_{name}")
        print(f"\nscenario '{name}' -> {stem}")
        write_data(sc, "" if name == main_sc else f"_{name}", ex.dirs["data"])
        ks = render(sc, cfg, ex, stem, args.draft)
        if args.draft:
            continue
        summary[name]["theta_star"] = {"theta_rad": ks["theta_star"], "k_forward_A": ks["kA"],
                                       "k_return_B": ks["kB"],
                                       "lambda": [float(sc["lam"][ks["kA"]]), float(sc["lam"][ks["kB"]])],
                                       "s": [float(sc["path"]["s"][ks["kA"]]),
                                             float(sc["path"]["s"][ks["kB"]])]}
    if args.draft:
        return
    (ex.dirs["data"] / "landscape_summary.json").write_text(
        json.dumps(summary, indent=1, default=float) + "\n")
    C.print_report(summary)
    print(f"\nwritten: {', '.join(ex.saved)} in {rel(HERE)}")


if __name__ == "__main__":
    main()
