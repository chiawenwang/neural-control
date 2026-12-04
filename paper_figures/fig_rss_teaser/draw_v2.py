"""RSS teaser v2: top view of ``E(s, theta)`` with the loop, and the rod shapes.

    python -m paper_figures.fig_rss_teaser.draw_v2 [--draft DIR] [--workers 4]

Renders the cached v2 computation (``compute.load_or_compute_v2``: one circle,
``config.yaml: obstacle_v2``), computing it first if needed. Two layouts from
``config.yaml: draw_v2``: double column (``fig_rss_teaser_v2``, (a) left, (b)
right) and single column (``fig_rss_teaser_v2_single``, (a) above (b)).

(a) Filled contours of ``E(s, theta)`` (viridis, low = dark), clipped at a
    stated level (``extend="max"``), with its colorbar. The realized loop as
    one white curve with a black outline, direction arrows, the two snaps as
    dashed arrows, the folds as hollow circles. Numbered states sampled along
    the loop, filled by time ``lambda``; the two at ``theta*`` share a dotted
    vertical line (O1). Valleys labeled branch A / branch B.
(b) The sampled rod shapes in true coordinates, colored by ``lambda``, with
    the clamps and the obstacle; the same numbers at the rod midpoints.

Outputs in this folder: ``fig_rss_teaser_v2[_single].{pdf,svg,png}`` (QA by
``common/export.py``), ``*_gray.png`` and ``*_deutan.png`` (color-vision
checks), ``data/v2_states.csv`` (the sampled states), ``data/landscape_summary_v2.json``.
"""
from __future__ import annotations

import paper_figures  # noqa: F401  (src/ on sys.path, BLAS threads)

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe                             # noqa: E402
import matplotlib.ticker                                        # noqa: E402
import matplotlib.pyplot as plt                                 # noqa: E402
import numpy as np                                              # noqa: E402
from matplotlib.colors import LinearSegmentedColormap           # noqa: E402
from matplotlib.patches import FancyArrowPatch                  # noqa: E402
from PIL import Image                                           # noqa: E402

from paper_figures.common import draw, style                    # noqa: E402
from paper_figures.common.paths import rel                      # noqa: E402
from paper_figures.fig_rss_teaser import compute as C           # noqa: E402
from paper_figures.fig_rss_teaser.draw import SYMBOLS, LocalExporter, compound_text  # noqa: E402

HERE = C.HERE
STROKE_PT = 0.8                 # dark outline of white text on the contours

#: Machado et al. (2009) deuteranopia, severity 1, on linear RGB
DEUTAN = np.array([[0.367322, 0.860646, -0.227968],
                   [0.280085, 0.672501, 0.047413],
                   [-0.011820, 0.042940, 0.968881]])


def time_cmap(dv):
    name, (a, b) = dv["time_cmap"], dv["time_cmap_range"]
    return LinearSegmentedColormap.from_list(f"time_{name}",
                                             matplotlib.colormaps[name](np.linspace(a, b, 256)))


# ----------------------------------------------------------------- states

def sample_states(sc, dv):
    """The numbered states, in order along the loop: ``[(name, k)]``."""
    M, (k1, k2) = sc["M"], sc["k_snaps"]
    j, label, dth = sc["j"], sc["branch"], sc["dtheta"]
    tc = sc["theta_c"]["theta_c"]
    j_star = int(round(dv["theta_star_factor"] * tc / dth))
    j_fwd = int(round(dv["forward_point_factor"] * tc / dth))
    nb = dv["before_fold_steps"]

    def first(jj, b, after=0):
        ks = np.nonzero((j == jj) & (label == b) & (np.arange(len(j)) >= after))[0]
        if not len(ks):
            raise RuntimeError(f"no state on branch {b} at theta index {jj}")
        return int(ks[0])

    out = [("start", 0), ("forward", first(j_fwd, "A")), ("theta*_out", first(j_star, "A")),
           ("before_fold_fwd", k1 - nb), ("after_snap_fwd", k1), ("theta_max", M // 4),
           ("theta*_back", first(j_star, "B")), ("before_fold_rev", k2 - nb),
           ("after_snap_rev", k2), ("-theta_max", 3 * M // 4), ("end", M)]
    ks = [k for _, k in out]
    if ks != sorted(ks):
        raise RuntimeError(f"sampled states are not in loop order: {out}")
    return out, j_star * dth


# --------------------------------------------------------------- panel (a)

def landscape_grid(sc):
    js = sorted(sc["landscapes"])
    th = np.array([sc["landscapes"][jj]["theta"] for jj in js])
    E = np.array([sc["landscapes"][jj]["grid_E"] for jj in js])
    return th, sc["s_grid"], E


def clip_level(sc, dv):
    """The contour window (s range) and the clip level of the energy."""
    th, s, E = landscape_grid(sc)
    ws = [w["s"] for o in sc["landscapes"].values() for w in o["wells"]]
    s_lo, s_hi = min(ws) - dv["s_pad"][0], max(ws) + dv["s_pad"][1]
    win = (s >= s_lo) & (s <= s_hi)
    vals = E[:, win][np.isfinite(E[:, win])]
    rule, v = dv["clip"]
    if rule == "percentile":
        clip = float(np.percentile(vals, v))
    elif rule == "saddle_margin":                    # highest saddle + v x (saddle - lowest well)
        sad = max(e["E_eq"] for o in sc["landscapes"].values() for e in o["extrema"]
                  if e["kind"] == "max" and e.get("match"))
        clip = sad + v * (sad - float(vals.min()))
    else:
        raise ValueError(f"draw_v2.clip: unknown rule {rule}")
    return (s_lo, s_hi), clip, float(vals.min())


def outlined(ax, x, y, *, lw, olw, dashes=None, zorder=5, gid):
    """White line with a black outline (outline and fill share the dash pattern)."""
    kw = {} if dashes is None else {"dashes": dashes}
    (a,) = ax.plot(x, y, color="black", lw=lw + 2 * olw, solid_capstyle="round", zorder=zorder,
                   dash_capstyle="butt", **kw)
    (b,) = ax.plot(x, y, color="white", lw=lw, solid_capstyle="round", zorder=zorder + 0.1,
                   dash_capstyle="butt", **kw)
    a.set_gid(f"{gid}_outline")
    b.set_gid(gid)
    return a, b


def arrowhead(ax, p0, p1, *, size_pt, gid, zorder=7):
    arr = FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={size_pt:.2f},head_width={0.45 * size_pt:.2f}",
                          fc="white", ec="black", lw=0.5, zorder=zorder, shrinkA=0, shrinkB=0)
    arr.set_gid(gid)
    ax.add_patch(arr)
    return arr


def text_pe(ax, x, y, s, *, color="white", stroke="black", **kw):
    t = ax.text(x, y, s, color=color, fontsize=kw.pop("fontsize", style.FONT_SIZE), **kw)
    if stroke:
        t.set_path_effects([pe.withStroke(linewidth=STROKE_PT, foreground=stroke)])
    return t


def draw_panel_a(fig, ax, cax, sc, cfg, states, theta_star, tcm):
    dv = cfg["draw_v2"]
    pa = dv["panel_a"]
    th, s, E = landscape_grid(sc)
    (s_lo, s_hi), e_clip, e_min = clip_level(sc, dv)
    lev = np.linspace(e_min, e_clip, dv["n_levels"] + 1)
    TT, SS = np.meshgrid(th, s, indexing="ij")
    cf = ax.contourf(TT, SS, E, levels=lev, cmap="viridis", extend="max", zorder=1)
    cf.set_gid("energy_fill")
    cl = ax.contour(TT, SS, E, levels=lev, colors=[pa["contour_color"]], linewidths=pa["contour_lw_pt"],
                    alpha=pa["contour_alpha"], zorder=1.5)
    cl.set_gid("energy_contours")
    p, lam = sc["path"], sc["lam"]
    th_p, s_p = sc["theta"], p["s"]
    k1, k2 = sc["k_snaps"]
    M = sc["M"]
    for name, a, b in (("A_out", 0, k1), ("B", k1, k2), ("A_back", k2, M + 1)):
        outlined(ax, th_p[a:b], s_p[a:b], lw=pa["loop_lw_pt"], olw=pa["loop_outline_pt"],
                 gid=f"loop_{name}")
    for name, k in (("fwd", k1), ("rev", k2)):          # snaps: dashed, same style
        x = [th_p[k - 1], th_p[k]]
        y = [s_p[k - 1], s_p[k] - np.sign(s_p[k] - s_p[k - 1]) * pa["snap_stop"]]
        outlined(ax, x, y, lw=pa["loop_lw_pt"], olw=pa["loop_outline_pt"], dashes=pa["snap_dashes"],
                 zorder=4, gid=f"snap_{name}")
        arrowhead(ax, (x[0], 0.3 * y[0] + 0.7 * y[1]), (x[1], y[1]), size_pt=pa["arrow_pt"],
                  gid=f"snap_head_{name}")
    for f in pa["direction_arrows"]:                     # direction of travel
        k = int(round(f * M))
        arrowhead(ax, (th_p[k], s_p[k]), (th_p[k + 3], s_p[k + 3]), size_pt=pa["arrow_pt"],
                  gid=f"direction_k{k}")
    for name, key in (("fwd", "theta_c"), ("rev", "theta_c_rev")):   # folds
        t = sc[key]
        (m,) = ax.plot(t["theta_c"], t["s_at_fold"], "o", ms=pa["fold_ms"], mfc="none", mec="black",
                       mew=0.8, zorder=8)
        m.set_gid(f"fold_{name}")
        (h,) = ax.plot(t["theta_c"], t["s_at_fold"], "o", ms=pa["fold_ms"] + 1.2, mfc="none",
                       mec="white", mew=0.5, zorder=7.9)
        h.set_gid(f"fold_{name}_halo")
        off = pa["labels"][f"fold_{name}"]
        tx = text_pe(ax, t["theta_c"] + off[0], t["s_at_fold"] + off[1], "fold", ha=off[2],
                     va="center")
        tx.set_gid(f"label_fold_{name}")
    # theta*: dotted line through the two states (O1)
    ax.axvline(theta_star, color="white", lw=0.6, ls=(0, (1, 1.5)), zorder=3).set_gid("theta_star_line")
    o1 = pa["labels"]["same_theta"]
    t = text_pe(ax, theta_star + o1[0], o1[1], r"same $\theta$, two shapes", ha=o1[2], va="center")
    t.set_gid("label_same_theta")
    # sampled states
    ms = pa["state_ms"]
    for n, (name, k) in enumerate(states, 1):
        if name == "end":
            continue                                     # = start (closure checked)
        (m,) = ax.plot(th_p[k], s_p[k], "o", ms=ms, mfc=tcm(lam[k]), mec="white", mew=0.7, zorder=9,
                       clip_on=False)
        m.set_gid(f"state_{n}")
        dx, dy = pa["number_offsets_pt"].get(name, pa["number_offset_pt"])
        num = f"{n}" if name != "start" else f"1, {len(states)}"
        t = ax.annotate(num, (th_p[k], s_p[k]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=style.FONT_SIZE, color="white", ha="center", va="center", zorder=10)
        t.set_path_effects([pe.withStroke(linewidth=STROKE_PT, foreground="black")])
        t.set_gid(f"state_number_{n}")
    for nm in ("branch_A", "branch_B"):
        x, y = pa["labels"][nm]
        text_pe(ax, x, y, nm.replace("_", " "), ha="center", va="center").set_gid(f"label_{nm}")
    # axes
    ax.set_xlim(-sc["theta_max"], sc["theta_max"])
    ax.set_ylim(s_lo, s_hi)
    ax.set_xticks(pa["theta_ticks"])
    ax.set_yticks(pa["s_ticks"])
    ax.set_xlabel(r"clamp angle $\theta$ (rad)")
    ax.set_ylabel(r"midpoint height $s/L$")
    tc, tr = sc["theta_c"]["theta_c"], sc["theta_c_rev"]["theta_c"]
    fig.canvas.draw()
    ov = fig.add_axes([0, 0, 1, 1])
    ov.set_axis_off()
    W, H = fig.get_size_inches()
    ov.set_xlim(0, W)
    ov.set_ylim(0, H)
    y1 = ax.get_position().y1 * H                   # extra ticks on the top edge: -theta_c, theta*, theta_c
    y_top = y1 + 2.0 * style.PT + 0.015
    for v, key in ((tr, "-theta_c"), (theta_star, "theta*"), (tc, "theta_c")):
        x_in = ax.transData.transform((v, 0.0))[0] / fig.dpi
        ov.plot([x_in, x_in], [y1, y1 + 2.0 * style.PT], color=style.INK, lw=style.LW_AUX,
                solid_capstyle="butt")[0].set_gid(f"top_tick_line_{key}")
        compound_text(ov, x_in, y_top, SYMBOLS[key], ha="center", va="bottom",
                      gid=f"top_tick_{key}")
    cb = fig.colorbar(cf, cax=cax, extend="max", ticks=matplotlib.ticker.MaxNLocator(
        nbins=pa["energy_nbins"], integer=True))
    cb.set_label(r"$E/(EI/L)$")
    cb.outline.set_linewidth(style.LW_AUX)
    cb.ax.tick_params(length=2.0)
    return {"clip": e_clip, "e_min": e_min, "levels": lev.tolist(), "s_window": [s_lo, s_hi]}


# --------------------------------------------------------------- panel (b)

def spread_labels(ys, min_gap):
    """Shift sorted label positions apart by at least ``min_gap`` (keeps the mean)."""
    order = np.argsort(ys)
    y = np.asarray(ys, dtype=float)[order]
    for _ in range(200):
        moved = False
        for i in range(1, len(y)):
            d = y[i] - y[i - 1]
            if d < min_gap:
                c = 0.5 * (min_gap - d)
                y[i - 1] -= c
                y[i] += c
                moved = True
        if not moved:
            break
    out = np.empty_like(y)
    out[order] = y
    return out


def draw_panel_b(fig, axes, sc, cfg, states, tcm):
    """``axes``: one axes (all states) or two (outbound / return)."""
    dv = cfg["draw_v2"]
    pb = dv["panel_b"]
    p, lam = sc["path"], sc["lam"]
    ob = sc["obstacle"]
    groups = [list(range(len(states)))] if len(axes) == 1 else \
        [[i for i, (_, k) in enumerate(states) if k <= sc["M"] // 4],
         [i for i, (_, k) in enumerate(states) if k >= sc["M"] // 4]]
    cl, cw = pb["clamp_m"]
    side_by_side = len(axes) > 1 and abs(axes[0].get_position().y0 - axes[1].get_position().y0) < 1e-6
    for r_i, (ax, idx, title) in enumerate(zip(axes, groups,
                                               pb["row_titles"] if len(axes) > 1 else [None])):
        draw.circle_obstacle(ax, ob["center"], ob["radius"], gid="obstacle")
        mids = []
        for i in idx:
            name, k = states[i]
            if name == "end" and len(axes) == 1:
                continue
            nd = p["nodes"][k]
            draw.polyline(ax, nd, color=tcm(lam[k]), lw=pb["rod_lw_pt"], gid=f"rod_{i + 1}", zorder=3)
            ends = [(nd[-1], nd[-2] - nd[-1], "right")]
            if not mids:                                 # the left clamp is the same for all
                ends.append((nd[0], nd[1] - nd[0], "left"))
            for end, t, side_name in ends:
                draw.clamp_glyph(ax, end, t, length=cl, width=cw, gid=f"clamp_{side_name}_{i + 1}",
                                 zorder=4)
            mids.append((i + 1, nd[len(nd) // 2], name))
        ys = spread_labels([m[1][1] for m in mids], pb["number_gap_m"])
        side = pb["number_dx_m"]
        for (n, mid, name), y in zip(mids, ys):
            num = f"{n}" if name != "start" or len(axes) > 1 else f"1, {len(states)}"
            x = mid[0] + side
            ax.plot([mid[0], x - 0.25 * side], [mid[1], y], color=style.AUX_GRAY, lw=0.3,
                    zorder=2)[0].set_gid(f"leader_{n}")
            t = ax.text(x, y, num, fontsize=style.FONT_SIZE, ha="left", va="center", zorder=6)
            t.set_gid(f"rod_number_{n}")
        ax.set_aspect("equal")
        ax.set_xlim(*pb["xlim_m"])
        ax.set_ylim(*pb["ylim_m"])
        ax.set_xticks(pb["xticks_m"])
        ax.set_yticks(pb["yticks_m"])
        if side_by_side:                             # one row: y labels on the first only
            ax.set_xlabel(r"$x$ (m)")
            if r_i == 0:
                ax.set_ylabel(r"$z$ (m)")
            else:
                ax.tick_params(labelleft=False)
        else:                                        # stacked: x labels on the last only
            ax.set_ylabel(r"$z$ (m)")
            if r_i == len(axes) - 1:
                ax.set_xlabel(r"$x$ (m)")
            else:
                ax.tick_params(labelbottom=False)
        if title:
            t = ax.text(*pb["row_title_xy_m"], title, fontsize=style.FONT_SIZE, ha="right", va="top")
            t.set_gid(f"row_title_{title}")


def time_colorbar(fig, cax, tcm):
    bb = cax.get_position()
    vertical = bb.height * fig.get_size_inches()[1] > bb.width * fig.get_size_inches()[0]
    grad = np.linspace(0, 1, 256)
    im = cax.imshow(grad[::-1, None] if vertical else grad[None, :], aspect="auto", cmap=tcm,
                    extent=[0, 1, 0, 1])
    im.set_gid("time_colorbar")
    if vertical:
        cax.set_xticks([])
        cax.yaxis.tick_right()
        cax.yaxis.set_label_position("right")
        cax.set_yticks([0, 0.5, 1])
        cax.set_ylabel(r"time $\lambda$", labelpad=2.0)
    else:
        cax.set_yticks([])
        cax.set_xticks([0, 0.5, 1])
        t = cax.text(1.04, 0.5, r"time $\lambda$", transform=cax.transAxes, ha="left",
                     va="center", fontsize=style.LABEL_SIZE)    # inline, right of the bar
        t.set_gid("time_colorbar_label")
    cax.tick_params(length=2.0, pad=1.0)
    for sp in cax.spines.values():
        sp.set_linewidth(style.LW_AUX)


# ------------------------------------------------------------------ driver

def axes_in(fig, rect):
    W, H = fig.get_size_inches()
    l, b, w, h = rect
    return fig.add_axes([l / W, b / H, w / W, h / H])


def cvd_previews(png, stem, out_dir=HERE):
    img = Image.open(png).convert("RGB")
    img.convert("L").save(out_dir / f"{stem}_gray.png")
    a = np.asarray(img, dtype=float) / 255.0
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    d = np.clip(lin @ DEUTAN.T, 0, 1)
    srgb = np.where(d <= 0.0031308, 12.92 * d, 1.055 * d ** (1 / 2.4) - 0.055)
    Image.fromarray((srgb * 255 + 0.5).astype(np.uint8)).save(out_dir / f"{stem}_deutan.png")


def render(sc, cfg, layout, ex, stem, draft=None):
    dv = cfg["draw_v2"]
    lo = dv["layouts"][layout]
    tcm = time_cmap(dv)
    states, theta_star = sample_states(sc, dv)
    fig = plt.figure(figsize=tuple(lo["size_in"]))
    ax_a = axes_in(fig, lo["a_rect_in"])
    cax_e = axes_in(fig, lo["energy_cbar_rect_in"])
    info = draw_panel_a(fig, ax_a, cax_e, sc, cfg, states, theta_star, tcm)
    axes_b = [axes_in(fig, r) for r in lo["b_rects_in"]]
    draw_panel_b(fig, axes_b, sc, cfg, states, tcm)
    time_colorbar(fig, axes_in(fig, lo["time_cbar_rect_in"]), tcm)
    W, H = fig.get_size_inches()
    for lab, (x, y) in lo["panel_labels_in"].items():
        t = fig.text(x / W, y / H, lab, fontsize=style.LABEL_SIZE, fontweight="bold", ha="left",
                     va="top")
        t.set_gid(f"panel_label_{lab.strip('()')}")
    if draft is not None:
        fig.savefig(f"{draft}/{stem}.png", dpi=300, facecolor="white")
        plt.close(fig)
        cvd_previews(f"{draft}/{stem}.png", stem, Path(draft))
        return states, theta_star, info, Path(draft) / f"{stem}.png"
    ex.save(fig, stem, variant="axes", background="white",
            data_scale={"layout": layout, "clip_E_over_EI_L": info["clip"],
                        "states_k": [k for _, k in states], "theta_star_rad": theta_star},
            notes="v2: top view of E(s, theta) with the loop; rod snapshots")
    cvd_previews(HERE / f"{stem}.png", stem)
    return states, theta_star, info, HERE / f"{stem}.png"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--config", default=str(C.CONFIG_PATH))
    ap.add_argument("--draft", default=None, metavar="DIR")
    args = ap.parse_args(argv)
    cfg = C.load_cfg(args.config)
    style.apply()
    matplotlib.rcParams["lines.scale_dashes"] = False
    sc = C.load_or_compute_v2(cfg, workers=args.workers)
    ref = C.load_or_compute(cfg)["free"]
    ex = LocalExporter(cfg["figure"]["name"], cfg["draw_v2"]["layouts"]["double"]["size_in"])
    for layout, stem in (("double", "fig_rss_teaser_v2"), ("single", "fig_rss_teaser_v2_single")):
        states, theta_star, info, png = render(sc, cfg, layout, ex, stem, args.draft)
    if args.draft:
        return
    tcm_name = cfg["draw_v2"]["time_cmap"]
    with open(C.DATA_DIR / "v2_states.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["number", "name", "k", "lambda", "theta_rad", "branch", "s_over_L",
                    "E_over_EI_L", "contact_over_EI_L"])
        for n, (name, k) in enumerate(states, 1):
            w.writerow([n, name, k, f"{sc['lam'][k]:.6f}", f"{sc['theta'][k]:.8f}", sc["branch"][k],
                        f"{sc['path']['s'][k]:.8f}", f"{sc['path']['E'][k]:.8f}",
                        f"{sc['path']['contact'][k]:.6e}"])
    summary = {"cache_hash": sc.get("_hash"), "settings": sc.get("_spec"),
               "units": {"s": "L", "E": "EI/L", "theta": "rad"},
               "obstacle_v2": C.summarize(sc), "free_reference": C.summarize(ref),
               "obstacle_m": sc["obstacle"], "theta_star_rad": theta_star,
               "contour": {**info, "clip_rule": cfg["draw_v2"]["clip"]},
               "time_cmap": tcm_name}
    (C.DATA_DIR / "landscape_summary_v2.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    C.print_report({"obstacle": summary["obstacle_v2"], "free": summary["free_reference"]})
    print(f"\nwritten: {', '.join(ex.saved)} in {rel(HERE)}")


if __name__ == "__main__":
    main()
