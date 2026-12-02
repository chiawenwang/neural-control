"""Fig. 8 (fig:accuracy) -- gradient accuracy at the common initializations,
double column (7.16 in).

(a) e_FD: relative error of the directional derivatives of the loss along
    four random unit directions in xi against central finite differences,
    state-based gradient vs. frozen tangent, one column of points per scene,
    five seeds side by side (20 directions per scene and gradient); bars:
    medians over the 20 directions; filled triangles: the frozen tangent has
    the wrong sign.
(b1)-(b4) e_rate: per-rate relative difference ||g_hat_j - g_j|| / ||g_j|| of
    the frozen tangent from the state-based gradient along lambda, one panel
    per scene (S1, S2, P1, P2); thin: the five seeds, thick: median over the
    seeds at each rate; gray band: range of the first peg contact of the
    initial rollouts over the seeds (S2, P2; on S1 and P1 the rod touches the
    pegs from the first step, so there is no band).
The cost panel of the previous version was dropped: the timing is in
Fig. 10 (fig:refinement), (d1)-(d2).
Axis labels are symbols with the unit in parentheses (defined in Sec. VII-B
of the paper); legends are per panel, framed; reference regions are labelled
in the plot.

Data (v2, 2026-12-01; read only): the gradient checks of every seed at the
common initialization of each scene (written by ``scripts/train_shape.py
check`` and ``scripts/train_path.py check``):

    S1, S2 = runs/exp1_S/v2_20261201-0434/checks/S{1,2}/check_S{1,2}_net_s{0..4}.json
    P1, P2 = runs/exp2_P/v2_20261201-0528/checks/P{1,2}/check_P{1,2}_net_s{0..4}.json

The v2 checks compute the per-rate discrepancy with the pegs only (no
``per_rate_no_pegs``). A scene without check files is skipped; a missing seed
is skipped with a message. The numbers quoted in Sec. VII-B are recomputed
and checked at every run (``check_values``); the run fails if one is off.

Style: ``src/tro_style.py`` + project rules "IEEE T-RO figure style": panel
letters 10 pt, labels 8 pt, ticks/legend/annotations 7 pt Times; symbols as
axis labels, no words or formulas; closed axes boxes, ticks inward on all four
sides; framed legend per panel; Okabe-Ito plus marker/line style (grayscale);
editable text in PDF and SVG; nothing outside the page. Colours used here and
in the other result figures: state-based (ours) = blue ``#0072B2``, frozen
tangent = vermilion ``#D55E00``.

Run from anywhere:  python paper_figures/fig08_accuracy/fig08_accuracy.py [out_dir]
Writes fig08_accuracy.{pdf,svg,png} (+ _gray.png) next to this script (or into
out_dir). LaTeX: \\includegraphics[width=\\textwidth]{figures/fig08_accuracy.pdf}
in figure*.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# repository root = first ancestor holding runs/ and src/ (works whether this
# script sits in paper_figures/ or in paper_figures/fig08_accuracy/)
REPO = next(p for p in HERE.parents if (p / "runs").is_dir() and (p / "src").is_dir())
sys.path.insert(0, str(REPO / "src"))

import matplotlib                                          # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                            # noqa: E402
from matplotlib.lines import Line2D                        # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter  # noqa: E402

import tro_style as ts                                     # noqa: E402

# ------------------------------------------------------------------ inputs
RUN_S = "runs/exp1_S/v2_20261201-0434"
RUN_P = "runs/exp2_P/v2_20261201-0528"
#: (paper name, check directory relative to the repository root)
SCENES = [
    ("S1", f"{RUN_S}/checks/S1"),
    ("S2", f"{RUN_S}/checks/S2"),
    ("P1", f"{RUN_P}/checks/P1"),
    ("P2", f"{RUN_P}/checks/P2"),
]
SEEDS = range(5)

# ------------------------------------------------------------------ look
C_STATE, C_PROXY = ts.BLUE, ts.VERMILION
C_CONTACT = "#E3E3E3"          # range of the first contact (light gray band)
LW_DATA, LW_SEED = 1.0, 0.5
SEED_ALPHA = 0.45
MS = 3.0                       # marker size (pt)
FS_LETTER = 10                 # pt, panel letters (a), (b1), ...
LEGEND_GAP = 3.0               # pt

FIG_H = 1.62                   # in, before fit_width (which keeps the aspect)

# layout (inches). The horizontal positions are not fixed: tight_row() measures
# the labels of every panel and fills the 7.16 in so that the gap between the
# drawn content of neighbouring panels is GAP and the outer margin is MARGIN.
Y0, H_AX = 0.30, 1.30          # bottom and height of every axes
MARGIN = 0.02                  # in, left/right of the outermost text
GAP = 0.12                     # in, between the content of (a) and (b)
GAP_B = 0.13                   # in, between the small panels of (b)
WEIGHT_A, WEIGHT_B_EACH = 1.45, 0.80   # share of the axes width

YLIM_A = (1e-12, 1e1)
YLIM_B = (2e-4, 1e1)


def load():
    out = []
    for name, rel in SCENES:
        files = {s: REPO / rel / f"check_{name}_net_s{s}.json" for s in SEEDS}
        seeds = [s for s, f in files.items() if f.exists()]
        if not seeds:
            print(f"[fig08] {name}: no check file in {rel} -- skipped")
            continue
        for s in sorted(set(SEEDS) - set(seeds)):
            print(f"[fig08] {name}: seed {s} missing -- skipped")
        per = []
        for s in seeds:
            d = json.load(open(files[s]))
            pr = d.get("per_rate_pegs") or d["per_rate"]
            onset = pr.get("onset")
            onset = pr["split_at"] if onset is None else onset   # first contact (step)
            dirs = d["dirs"]
            per.append(dict(
                seed=s, onset=int(onset), rel=np.asarray(pr["rel"], float),
                fd=np.array([r["fd"] for r in dirs]),
                state=np.array([r["state"] for r in dirs]),
                proxy=np.array([r["proxy"] for r in dirs]),
                e_state=np.array([r["state_relerr"] for r in dirs]),
                e_proxy=np.array([r["proxy_relerr"] for r in dirs]),
            ))
        M = per[0]["rel"].size
        assert all(p["rel"].size == M for p in per), f"{name}: M differs between seeds"
        sc = dict(name=name, M=M, per=per,
                  onsets=np.array([p["onset"] for p in per]),
                  rel=np.array([p["rel"] for p in per]))           # seeds x M
        out.append(sc)
        e_s = np.concatenate([p["e_state"] for p in per])
        e_p = np.concatenate([p["e_proxy"] for p in per])
        wrong = sum(int(np.sum(p["fd"] * p["proxy"] < 0)) for p in per)
        print(f"[fig08] {name}: {len(per)} seeds, M={M}, onsets {sc['onsets'].tolist()}, "
              f"e_FD state median {np.median(e_s):.2e} (max {e_s.max():.1e}), "
              f"frozen median {np.median(e_p):.3f}, wrong sign {wrong}/{e_p.size}")
    if not out:
        raise SystemExit("no check file found")
    return out


def check_values(S):
    """The numbers of Sec. VII-B (H1), recomputed from the check files."""
    res = []
    by = {s["name"]: s for s in S}

    def chk(name, got, lo, hi):
        res.append((name, got, lo <= got <= hi))

    def seed_medians(sc, key):
        return np.array([np.median(p[key]) for p in by[sc]["per"]])

    if len(by) == 4:
        m = np.concatenate([seed_medians(n, "e_state") for n in by])
        chk("state e_FD, smallest median per (scene, seed)", m.min(), 1.75e-10, 1.85e-10)
        chk("state e_FD, largest median per (scene, seed)", m.max(), 1.65e-7, 1.75e-7)
        allv = np.concatenate([p["e_state"] for s in S for p in s["per"]])
        chk("state e_FD, largest of the 80 directions", allv.max(), 2.45e-7, 2.55e-7)
        chk("state e_FD, number of directions", float(allv.size), 80, 80)
    for n, lo, hi in (("S1", 0.105, 4.0), ("S2", 0.165, 0.76), ("P1", 0.045, 0.37),
                      ("P2", 0.135, 0.78)):
        if n in by:
            m = seed_medians(n, "e_proxy")
            chk(f"{n} frozen e_FD median per seed, min", m.min(), lo - 0.006, lo + 0.006)
            chk(f"{n} frozen e_FD median per seed, max", m.max(), hi - 0.006, hi + 0.006)
    for n, k in (("S1", 6), ("S2", 1), ("P1", 0), ("P2", 2)):
        if n in by:
            w = sum(int(np.sum(p["fd"] * p["proxy"] < 0)) for p in by[n]["per"])
            chk(f"{n} frozen tangent, wrong sign (of 20)", float(w), k, k)
            ws = sum(int(np.sum(p["fd"] * p["state"] < 0)) for p in by[n]["per"])
            chk(f"{n} state-based, wrong sign (of 20)", float(ws), 0, 0)
    # per-rate medians (Sec. VII-B, "Where the sensitivity varies")
    for n, part, lo, hi in (("S1", "after", 0.04, 0.81), ("S2", "after", 0.38, 0.96),
                            ("S2", "before", 0.32, 0.90), ("P1", "after", 0.07, 0.14),
                            ("P2", "before", 0.68, 0.93), ("P2", "after", 0.31, 0.65)):
        if n not in by:
            continue
        v = []
        for p in by[n]["per"]:
            r, k = p["rel"], p["onset"]
            v.append(np.median(r[k:] if part == "after" else r[:k]))
        chk(f"{n} e_rate median {part} first contact, min", min(v), lo - 0.006, lo + 0.006)
        chk(f"{n} e_rate median {part} first contact, max", max(v), hi - 0.006, hi + 0.006)
    for n, lo, hi in (("S2", 6, 19), ("P2", 49, 60)):
        if n in by:
            o = by[n]["onsets"]
            chk(f"{n} first contact, earliest step", float(o.min()), lo, lo)
            chk(f"{n} first contact, latest step", float(o.max()), hi, hi)
    for n in ("S1", "P1"):
        if n in by:
            chk(f"{n} first contact, latest step", float(by[n]["onsets"].max()), 0, 0)
    return res


# ------------------------------------------------------------------ helpers
def letter_at_left(fig, ax, letter):
    """Panel letter, 10 pt, just above the axes; left edge = leftmost text of
    the panel (y label or tick labels); re-placed when ts.save resizes."""
    t = fig.text(0, 0, letter, ha="left", va="bottom", fontsize=FS_LETTER)

    def place():
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        b = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(inv)
        g = 3.0 / 72.0 / fig.get_size_inches()[1]
        t.set_position((b.x0, ax.get_position().y1 + g))

    fig._tro_place = getattr(fig, "_tro_place", []) + [place]
    place()
    return t


def scene_tag(fig, ax, name):
    """Scene name, 7 pt, top right just above the axes, on the baseline of the
    panel letter; re-placed when ts.save resizes."""
    t = fig.text(0, 0, name, ha="right", va="bottom", fontsize=ts.FS_TICK)

    def place():
        p = ax.get_position()
        t.set_position((p.x1, p.y1 + 3.0 / 72.0 / fig.get_size_inches()[1]))

    fig._tro_place = getattr(fig, "_tro_place", []) + [place]
    place()
    return t


def box(ax):
    """Closed axes box: all four spines, ticks inward on all four sides."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
    ax.tick_params(which="both", direction="in", top=True, right=True)


def leader_label(ax, text, xy_text, xy, color, ha="left", va="center"):
    """In-plot label with a thin leader line (0.5 pt, colour of the element,
    no arrowhead) from the edge of the text to the point xy on the element."""
    return ax.annotate(text, xy=xy, xytext=xy_text, fontsize=ts.FS_TICK, color=color,
                       ha=ha, va=va, linespacing=0.95, annotation_clip=False,
                       arrowprops=dict(arrowstyle="-", lw=0.5, color=color,
                                       shrinkA=1.0, shrinkB=0.0))


def framed_legend(ax, handles, **kw):
    """Legend of one panel inside its axes, in a thin black frame."""
    leg = ax.legend(handles=handles, frameon=True, fancybox=False, framealpha=1.0,
                    edgecolor=ts.BLACK, borderpad=0.35, handletextpad=0.4,
                    labelspacing=0.25, handlelength=1.4, borderaxespad=0.4,
                    fontsize=ts.FS_TICK, **kw)
    leg.get_frame().set_linewidth(0.5)
    return leg


def log_axis(ax, lo, hi, every=1):
    """Log y axis on [lo, hi]; labelled ticks every ``every`` decades (counted
    from the top), an unlabelled tick at every other decade."""
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    dec = np.arange(np.ceil(np.log10(lo)), np.floor(np.log10(hi)) + 1)
    major = dec[(dec - dec[-1]) % every == 0]
    ax.yaxis.set_major_locator(FixedLocator(10.0 ** major))
    ax.yaxis.set_minor_locator(FixedLocator(10.0 ** np.setdiff1d(dec, major)))
    ax.yaxis.set_minor_formatter(NullFormatter())


# ------------------------------------------------------------------ panels
def panel_a(ax, S):
    x = np.arange(len(S))
    off = 0.20                                    # state left, frozen tangent right
    seed_dx = np.linspace(-0.12, 0.12, 5)         # one sub-column per seed
    dir_dx = np.array([-0.012, -0.004, 0.004, 0.012])
    for i, s in enumerate(S):
        for p, sdx in zip(s["per"], seed_dx):
            n = p["e_state"].size
            j = sdx + (dir_dx[:n] if n <= dir_dx.size else np.linspace(-0.012, 0.012, n))
            ax.plot(x[i] - off + j, p["e_state"], "o", ms=MS, mfc=C_STATE, mec=C_STATE,
                    mew=0.4, ls="none", zorder=3)
            wrong = p["fd"] * p["proxy"] < 0
            for k in range(n):
                ax.plot(x[i] + off + j[k], p["e_proxy"][k], "^", ms=MS + 0.4, mec=C_PROXY,
                        mew=0.6, mfc=C_PROXY if wrong[k] else "white", ls="none", zorder=3)
        e_s = np.concatenate([p["e_state"] for p in s["per"]])
        e_p = np.concatenate([p["e_proxy"] for p in s["per"]])
        for xc, e, c in ((x[i] - off, e_s, C_STATE), (x[i] + off, e_p, C_PROXY)):
            ax.plot([xc - 0.17, xc + 0.17], [np.median(e)] * 2, color=c, lw=LW_DATA, zorder=4)
    log_axis(ax, *YLIM_A, every=3)
    ax.set_xticks(x, [s["name"] for s in S])
    ax.set_xlim(-0.55, len(S) - 0.45)
    ax.set_ylabel(r"$e_{\mathrm{FD}}$")
    ts.style_2d(ax)
    box(ax)
    ax.tick_params(axis="x", which="both", length=0)
    framed_legend(ax, legend_a(), loc="center", bbox_to_anchor=(0.5, 0.5))


def panel_b(fig, S, h):
    axes = []
    labelled = False
    for i, s in enumerate(S):
        ax = fig.add_axes([0.3 + 0.1 * i, Y0 / h, 0.08, H_AX / h],
                          sharey=axes[0] if axes else None)   # x set by tight_row
        M = s["M"]
        lam = np.arange(1, M + 1) / M                     # rate j is applied in step j
        lo, hi = s["onsets"].min() / M, s["onsets"].max() / M
        if hi > 0:                                        # first contact after the start
            ax.axvspan(lo, max(hi, lo + 0.006), color=C_CONTACT, lw=0, zorder=0)
        R = np.where(s["rel"] > 0, s["rel"], np.nan)      # last rate: exactly 0
        for r in R:
            ax.plot(lam, r, color=C_PROXY, lw=LW_SEED, alpha=SEED_ALPHA, zorder=2)
        with warnings.catch_warnings():                    # last rate: all NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(R, axis=0)
        ax.plot(lam, med, color=C_PROXY, lw=LW_DATA, zorder=3)
        if i == 0:
            log_axis(ax, *YLIM_B, every=2)
            ax.set_ylabel(r"$e_{\mathrm{rate}}$")
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_xlabel(r"$\lambda$", labelpad=1.0)
        ts.style_2d(ax)
        box(ax)
        if hi > 0 and not labelled:                      # label the band once
            leader_label(ax, "first\ncontact", (hi + 0.16, 8.0e-4), (hi, 2.4e-3), ts.GRAY)
            labelled = True
        axes.append(ax)
    return axes


def legend_a():
    return [Line2D([], [], marker="o", ms=MS, mfc=C_STATE, mec=C_STATE, ls="none",
                   label="State-based"),
            Line2D([], [], marker="^", ms=MS + 0.4, mfc="white", mec=C_PROXY, mew=0.6,
                   ls="none", label="Frozen tangent"),
            Line2D([], [], marker="^", ms=MS + 0.4, mfc=C_PROXY, mec=C_PROXY, ls="none",
                   label="Wrong sign")]


# ------------------------------------------------------------------ layout
def tight_row(fig, groups, weights, h, passes=3):
    """Place the axes of each group side by side across the full width.

    ``groups``: lists of axes; the axes of one group are equally wide and
    GAP_B apart. Each pass measures how far the labels of a group reach out
    of its axes, then sizes the axes so that the drawn content of
    neighbouring groups is exactly GAP apart and the row spans
    MARGIN..DBL_W-MARGIN.
    """
    W = ts.DBL_W
    for _ in range(passes):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        dpi = fig.dpi
        over = []
        for g in groups:
            bbs = [a.get_tightbbox(r) for a in g]
            left = min(b.x0 for b in bbs) / dpi
            right = max(b.x1 for b in bbs) / dpi
            a0 = g[0].get_position().x0 * W
            a1 = g[-1].get_position().x1 * W
            over.append((a0 - left, right - a1))
        n_inner = sum(len(g) - 1 for g in groups)
        free = (W - 2 * MARGIN - sum(lo + ro for lo, ro in over)
                - (len(groups) - 1) * GAP - n_inner * GAP_B)
        x = MARGIN
        for g, wt, (lo, ro) in zip(groups, weights, over):
            wg = free * wt / sum(weights)                 # axes width of the group
            wa = (wg - (len(g) - 1) * GAP_B) / len(g)     # width of one axes
            x += lo
            for k, a in enumerate(g):
                a.set_position([(x + k * (wa + GAP_B)) / W, Y0 / h, wa / W, H_AX / h])
            x += wg + ro + GAP
    return over


def main(out_dir=None):
    S = load()
    res = check_values(S)
    for name, v, ok in res:
        print(f"[check] {'pass' if ok else 'FAIL'}  {name}: {v:.4g}")
    bad = [r for r in res if not r[2]]
    if bad:
        raise SystemExit(f"{len(bad)} value check(s) failed")
    out = Path(out_dir) if out_dir else HERE
    with ts.style():
        fig = plt.figure(figsize=(ts.DBL_W, FIG_H))
        h = FIG_H
        ax_a = fig.add_axes([0.05, Y0 / h, 0.2, H_AX / h])
        panel_a(ax_a, S)
        axes_b = panel_b(fig, S, h)
        tight_row(fig, [[ax_a], axes_b], [WEIGHT_A, WEIGHT_B_EACH * len(axes_b)], h)
        letter_at_left(fig, ax_a, "(a)")
        for i, (ax, s) in enumerate(zip(axes_b, S)):
            letter_at_left(fig, ax, f"(b{i + 1})")
            scene_tag(fig, ax, s["name"])
        ts.save(fig, out / "fig08_accuracy", width=ts.DBL_W, gray=True)
        plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
