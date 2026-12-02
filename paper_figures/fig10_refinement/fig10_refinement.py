"""Fig. 10 (fig:refinement) -- homotopy refinement and computational cost, double column.

Grid of 2 rows x 4 columns, columns alternating S1 (terminal) | P1 (trajectory):

  row 1, refinement (5 seeds; thin: seeds, thick: median over seeds)
    (a1) S1, (a2) P1  e_FD of the state-based gradient against central
                      differences (column state_relerr_med_h1e-06; blue, filled
                      circles) and e_ft of the frozen tangent (column bias_rel;
                      vermilion, triangles) versus M = 50, 100, 200, 400
    (b1) S1, (b2) P1  e_Delta, distance of the discrepancy vector at M from that
                      at M = 400 (column vs_M400_bias_rel; M = 400 is the
                      reference and is not plotted), with a dotted slope -1 guide
                      through the median at M = 50
  row 2, cost (seed 0)
    (c1) S1, (c2) P1  peak memory m_peak = tm_peak_total / 2^20 (MiB) of a rollout
                      with its gradient, M = 50 ... 800; gray: rollout without
                      gradient (impl mech)
    (d1) S1, (d2) P1  wall time t_grad = t_grad_median (ms) of the gradient,
                      M = 50 ... 400; gray: equilibrium solves of the rollout
                      (t_mech_median of impl online)
  Implementations: online (state-based) blue filled circle 1.0 pt; reverse
  (state-based) blue open circle 0.7 pt; reverse (frozen tangent) vermilion
  triangle 1.0 pt. On P1 the two reverse implementations coincide: the open
  circle (no fill) is drawn over the triangle, the data are not offset.

Data (read only): runs/exp3_M/v1_20261202-0124/{C_summary,D_memory,E_timing}.csv.
The values quoted in README.md are checked against the CSVs at every run
(``check_values``); the run fails if one of them is off.

Style: project rules "IEEE T-RO figure style" (src/tro_style.py) and the
reference figures fig08_accuracy / fig09_sim_results: Times, panel letters
(a1)... 10 pt, axis labels 8 pt (symbols, unit in parentheses), ticks, legends
and in-plot labels 7 pt; closed axes boxes with inward ticks on all sides; data
curves 1.0 pt, reference curves 0.8 pt, axes and leaders 0.5 pt; Okabe-Ito
colours; framed legends (line + marker only); in-plot labels with leader lines;
no panel titles; readable in grayscale (marker shape and fill, line width);
editable text in PDF and SVG; nothing outside the page.

Run:   python paper_figures/fig10_refinement/fig10_refinement.py [out_dir]
Writes fig10_refinement.{pdf,svg,png} and fig10_refinement_gray.png next to this
script. LaTeX: \\includegraphics[width=\\textwidth]{figures/fig10_refinement.pdf}
in a figure*.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# repository root = first ancestor holding runs/ and src/
REPO = next(p for p in HERE.parents if (p / "runs").is_dir() and (p / "src").is_dir())
sys.path.insert(0, str(REPO / "src"))

import matplotlib                                          # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                            # noqa: E402
from matplotlib.lines import Line2D                        # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator  # noqa: E402

import tro_style as ts                                     # noqa: E402

# ------------------------------------------------------------------ inputs
RUN = REPO / "runs" / "exp3_M" / "v1_20261202-0124"
SCENES = ("S1", "P1")
M_REF = 400                                   # reference of e_Delta

# ------------------------------------------------------------------ look
C_STATE, C_FROZEN, C_REF = ts.BLUE, ts.VERMILION, "#9A9A9A"
C_GUIDE = "#555555"
MS = 3.0                                      # marker size (pt)
MS_OPEN = 3.8                                 # open circle: drawn over the triangle where they coincide
LW, LW_THIN, LW_SEED, LW_GUIDE = 1.0, 0.7, 0.5, 0.8
SEED_ALPHA = 0.5
DOT = (0, (1.0, 1.5))
FS_LETTER = 10
IMPL = {   # implementation -> (label, colour, marker, open marker, line width)
    "online": ("online (state-based)", C_STATE, "o", False, LW),
    "reverse_frozen": ("reverse (frozen tangent)", C_FROZEN, "^", False, LW),
    "reverse_state": ("reverse (state-based)", C_STATE, "o", True, LW_THIN),
}
DRAW_ORDER = ("online", "reverse_frozen", "reverse_state")   # open circle last: on top

# layout (inches, before ts.save fits the width to 7.16 in and keeps the aspect)
FIG_H = 3.52
H_AX = 1.06                                   # height of every axes
Y0_ROW = (2.22, 0.60)                         # bottom of the axes of row 1, row 2
MARGIN = 0.02                                 # left/right of the outermost text
GAP = 0.14                                    # between the drawn content of panels
LEGEND_GAP = 3.0                              # pt, x labels -> legend


# ------------------------------------------------------------------ data
def _read(name):
    with open(RUN / name, newline="") as f:
        return list(csv.DictReader(f))


def load():
    C, D, E = _read("C_summary.csv"), _read("D_memory.csv"), _read("E_timing.csv")
    out = {}
    for sc in SCENES:
        rows = [r for r in C if r["scene"] == sc]
        assert all(r["ok"] == "True" for r in rows), f"{sc}: a refinement rollout failed"
        Ms = sorted({int(r["M"]) for r in rows})
        seeds = sorted({int(r["seed"]) for r in rows})

        def grid(col):
            G = np.full((len(seeds), len(Ms)), np.nan)
            for r in rows:
                G[seeds.index(int(r["seed"])), Ms.index(int(r["M"]))] = float(r[col])
            return G

        d = dict(M=np.array(Ms, float), efd=grid("state_relerr_med_h1e-06"),
                 eft=grid("bias_rel"), edelta=grid("vs_M400_bias_rel"))
        mem = [r for r in D if r["scene"] == sc]
        assert all(r["ok"] == "True" for r in mem), f"{sc}: a memory run failed"
        d["mem"] = {}
        for impl in ("mech",) + DRAW_ORDER:
            rr = sorted((r for r in mem if r["impl"] == impl), key=lambda r: int(r["M"]))
            d["mem"][impl] = (np.array([int(r["M"]) for r in rr], float),
                              np.array([float(r["tm_peak_total"]) for r in rr]) / 2 ** 20)
        tim = [r for r in E if r["scene"] == sc]
        assert all(r["all_ok"] == "True" for r in tim), f"{sc}: a timing run failed"
        d["time"] = {}
        for impl in DRAW_ORDER:
            rr = sorted((r for r in tim if r["impl"] == impl), key=lambda r: int(r["M"]))
            d["time"][impl] = (np.array([int(r["M"]) for r in rr], float),
                               np.array([float(r["t_grad_median"]) for r in rr]) * 1e3)
            if impl == "online":
                d["time"]["mech"] = (d["time"][impl][0],
                                     np.array([float(r["t_mech_median"]) for r in rr]) * 1e3)
        out[sc] = d
    return out


def check_values(S):
    """The values quoted in the README (and the paper), recomputed from the CSVs."""
    res = []

    def chk(name, got, lo, hi):
        res.append((name, got, lo <= got <= hi))

    for sc, ref in (("S1", 0.438), ("P1", 0.161)):
        d = S[sc]
        chk(f"{sc} median e_ft, M=400", np.median(d["eft"][:, -1]), ref - 0.0005, ref + 0.0005)
        med = np.median(d["efd"], axis=0)
        chk(f"{sc} median e_FD, min over M", med.min(), 3e-10, 3e-9)
        chk(f"{sc} median e_FD, max over M", med.max(), 3e-10, 3e-9 + 2e-10)
    for sc, refs in (("S1", (0.112, 0.063, 0.032)), ("P1", (0.095, 0.043, 0.014))):
        med = np.median(S[sc]["edelta"], axis=0)
        for M, ref, v in zip((50, 100, 200), refs, med):
            chk(f"{sc} median e_Delta, M={M}", v, ref - 0.0006, ref + 0.0006)
    for sc in SCENES:
        mem = S[sc]["mem"]
        chk(f"{sc} m_peak online, M=800", mem["online"][1][-1], 1.255, 1.265)
        chk(f"{sc} m_peak reverse_frozen, M=800", mem["reverse_frozen"][1][-1], 96.65, 96.75)
    chk("S1 m_peak reverse_state, M=800", S["S1"]["mem"]["reverse_state"][1][-1], 4.355, 4.365)
    t = S["S1"]["time"]
    for impl, ref in (("online", 8.5), ("reverse_state", 0.8), ("reverse_frozen", 16.2)):
        v = t[impl][1][list(t[impl][0]).index(100)]
        chk(f"S1 t_grad {impl}, M=100 (ms)", v, ref - 0.05, ref + 0.05)
    t = S["P1"]["time"]
    for impl in DRAW_ORDER:
        v = t[impl][1][list(t[impl][0]).index(200)]
        chk(f"P1 t_grad {impl}, M=200 (ms)", v, 32.0, 36.0)
    return res


# ------------------------------------------------------------------ helpers (as in fig09)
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
                       ha=ha, va=va, annotation_clip=False,
                       arrowprops=dict(arrowstyle="-", lw=0.5, color=color,
                                       shrinkA=1.0, shrinkB=0.0))


def framed_legend(ax, handles, **kw):
    """Legend of one panel inside its axes, in a thin black frame."""
    leg = ax.legend(handles=handles, frameon=True, fancybox=False, framealpha=1.0,
                    edgecolor=ts.BLACK, borderpad=0.35, handletextpad=0.4,
                    labelspacing=0.25, handlelength=1.6, borderaxespad=0.4,
                    fontsize=ts.FS_TICK, **kw)
    leg.get_frame().set_linewidth(0.5)
    return leg


def handle(label, color, marker, open_marker, lw):
    """Legend entry: line + marker only."""
    return Line2D([], [], color=color, lw=lw, marker=marker, ms=MS_OPEN if open_marker else MS,
                  mec=color, mew=0.7, mfc="none" if open_marker else color, label=label)


def log_x(ax, ticks):
    """Log-2 x axis with the values of M as tick labels (no minor ticks)."""
    ax.set_xscale("log", base=2)
    ax.set_xlim(ticks[0] / 1.18, ticks[-1] * 1.18)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"$M$")


def log_y(ax, lo, hi, every=1):
    """Log y axis on [lo, hi]; labelled ticks every ``every`` decades, an unlabelled
    tick at every decade."""
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    dec = np.arange(np.ceil(np.log10(lo)), np.floor(np.log10(hi)) + 1)
    major = dec[(dec - dec[-1]) % every == 0]
    ax.yaxis.set_major_locator(FixedLocator(10.0 ** major))
    ax.yaxis.set_minor_locator(FixedLocator(10.0 ** np.setdiff1d(dec, major)))
    ax.yaxis.set_minor_formatter(NullFormatter())


def curve(ax, x, y, color, marker, open_marker=False, lw=LW, z=3, ls="-"):
    ax.plot(x, y, color=color, lw=lw, ls=ls, marker=marker, ms=MS_OPEN if open_marker else MS,
            mec=color, mew=0.7, mfc="none" if open_marker else color, zorder=z, clip_on=True)


def seeds_and_median(ax, x, Y, color, marker, z):
    """Thin line per seed (no markers), thick median over the seeds with markers."""
    for y in Y:
        ax.plot(x, y, color=color, lw=LW_SEED, alpha=SEED_ALPHA, zorder=z - 0.5)
    med = np.median(Y, axis=0)
    curve(ax, x, med, color, marker, z=z)
    return med


# ------------------------------------------------------------------ panels
def panel_err(ax, d, legend):
    x = d["M"]
    seeds_and_median(ax, x, d["efd"], C_STATE, "o", z=4)
    seeds_and_median(ax, x, d["eft"], C_FROZEN, "^", z=4)
    log_x(ax, [50, 100, 200, 400])
    log_y(ax, 1e-11, 10.0, every=3)
    ax.set_ylabel(r"$e_{\mathrm{FD}}$, $e_{\mathrm{ft}}$")
    if legend:
        framed_legend(ax, [handle(r"state-based ($e_{\mathrm{FD}}$)", C_STATE, "o", False, LW),
                           handle(r"frozen tangent ($e_{\mathrm{ft}}$)", C_FROZEN, "^", False, LW)],
                      loc="center", bbox_to_anchor=(0.5, 0.48))


def panel_delta(ax, d):
    keep = d["M"] != M_REF
    x, Y = d["M"][keep], d["edelta"][:, keep]
    med = seeds_and_median(ax, x, Y, C_FROZEN, "^", z=4)
    guide = med[0] * x[0] / x                                # slope -1 through the median at M=50
    ax.plot(x, guide, color=C_GUIDE, lw=LW_GUIDE, ls=DOT, zorder=2)
    log_x(ax, [50, 100, 200])
    log_y(ax, 1e-3, 1.0)
    ax.set_ylabel(r"$e_{\Delta}$")
    xm = np.sqrt(x[0] * x[1])
    leader_label(ax, r"slope $-1$", (x[0] * 0.98, med[0] * x[0] / xm * 0.10),
                 (xm, med[0] * x[0] / xm), C_GUIDE, ha="left", va="top")


def panel_mem(ax, d, label_ref):
    x, y = d["mem"]["mech"]
    ax.plot(x, y, color=C_REF, lw=LW_GUIDE, zorder=2)
    for impl in DRAW_ORDER:
        _, c, mk, op, lw = IMPL[impl]
        xi, yi = d["mem"][impl]
        curve(ax, xi, yi, c, mk, op, lw, z=4 if impl != "reverse_state" else 5)
    log_x(ax, [50, 100, 200, 400, 800])
    log_y(ax, 0.1, 300.0)
    ax.set_ylabel(r"$m_{\mathrm{peak}}$ (MiB)")
    if label_ref:
        k = 3                                                  # M = 400: clear of the markers
        leader_label(ax, "no gradient", (x[k] / 1.6, 0.17), (x[k], y[k] * 0.97),
                     C_REF, ha="center", va="bottom")


def panel_time(ax, d, label_ref):
    x, y = d["time"]["mech"]
    ax.plot(x, y, color=C_REF, lw=LW_GUIDE, zorder=2)
    for impl in DRAW_ORDER:
        _, c, mk, op, lw = IMPL[impl]
        xi, yi = d["time"][impl]
        curve(ax, xi, yi, c, mk, op, lw, z=4 if impl != "reverse_state" else 5)
    log_x(ax, [50, 100, 200, 400])
    log_y(ax, 0.3, 1e4)
    ax.set_ylabel(r"$t_{\mathrm{grad}}$ (ms)")
    if label_ref:
        leader_label(ax, "equilibrium solves", (x[0], y[1] * 4.0), (x[1], y[1]),
                     C_REF, ha="left", va="bottom")


# ------------------------------------------------------------------ layout (as in fig09)
def tight_row(fig, axes, y0, passes=3):
    """Equal-width axes side by side over the full width; the drawn content of
    neighbouring panels is GAP apart and MARGIN from the page edges."""
    W, h = ts.DBL_W, FIG_H
    for _ in range(passes):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        over = []
        for a in axes:
            b = a.get_tightbbox(r)
            p = a.get_position()
            over.append((p.x0 * W - b.x0 / fig.dpi, b.x1 / fig.dpi - p.x1 * W))
        wa = (W - 2 * MARGIN - sum(lo + ro for lo, ro in over) - (len(axes) - 1) * GAP) / len(axes)
        x = MARGIN
        for a, (lo, ro) in zip(axes, over):
            x += lo
            a.set_position([x / W, y0 / h, wa / W, H_AX / h])
            x += wa + ro + GAP


def panel_letters(fig, axes, names, tags):
    """(a1), (a2), ... 10 pt just above each axes, left-aligned with the leftmost
    text of the panel; the scene tag 7 pt at the top right, on the same baseline.
    Re-placed when ts.save resizes the figure."""
    texts = [fig.text(0, 0, f"({n})", ha="left", va="bottom", fontsize=FS_LETTER) for n in names]
    tagt = [fig.text(0, 0, s, ha="right", va="bottom", fontsize=ts.FS_TICK) for s in tags]

    def place():
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        inv = fig.transFigure.inverted()
        g = 3.0 / 72.0 / fig.get_size_inches()[1]
        for t, s, a in zip(texts, tagt, axes):
            b = a.get_tightbbox(r).transformed(inv)
            p = a.get_position()
            t.set_position((b.x0, p.y1 + g))
            s.set_position((p.x1, p.y1 + g))

    fig._tro_place = getattr(fig, "_tro_place", []) + [place]
    place()


def legend_below(fig, axes, handles, ncol):
    """One framed legend centred below a group of axes; re-placed when ts.save
    resizes the figure."""
    from matplotlib.transforms import Bbox
    leg = fig.legend(handles=handles, labels=[x.get_label() for x in handles],
                     loc="upper center", ncol=ncol, frameon=True, fancybox=False,
                     framealpha=1.0, edgecolor=ts.BLACK, borderpad=0.35,
                     handletextpad=0.4, labelspacing=0.25, columnspacing=1.2,
                     handlelength=2.2, fontsize=ts.FS_TICK)
    leg.get_frame().set_linewidth(0.5)

    def place():
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        bb = Bbox.union([a.get_tightbbox(r) for a in axes]).transformed(fig.transFigure.inverted())
        g = LEGEND_GAP / 72.0 / fig.get_size_inches()[1]
        leg.set_bbox_to_anchor((bb.x0, bb.y0 - g, bb.width, 0.0), transform=fig.transFigure)

    fig._tro_place = getattr(fig, "_tro_place", []) + [place]
    place()
    return leg


def main(out_dir=None):
    S = load()
    bad = [r for r in check_values(S) if not r[2]]
    for name, v, ok in check_values(S):
        print(f"[check] {'pass' if ok else 'FAIL'}  {name}: {v:.4g}")
    if bad:
        raise SystemExit(f"{len(bad)} value check(s) failed")
    out = Path(out_dir) if out_dir else HERE
    with ts.style():
        fig = plt.figure(figsize=(ts.DBL_W, FIG_H))
        rows = []
        for y0, kinds in zip(Y0_ROW, (("err", "delta"), ("mem", "time"))):
            row = []
            for kind in kinds:
                for j, sc in enumerate(SCENES):
                    ax = fig.add_axes([0.1, y0 / FIG_H, 0.15, H_AX / FIG_H])
                    d = S[sc]
                    if kind == "err":
                        panel_err(ax, d, legend=(j == 0))
                    elif kind == "delta":
                        panel_delta(ax, d)
                    elif kind == "mem":
                        panel_mem(ax, d, label_ref=(j == 0))
                    else:
                        panel_time(ax, d, label_ref=(j == 0))
                    box(ax)
                    row.append(ax)
            tight_row(fig, row, y0)
            rows.append(row)
        panel_letters(fig, rows[0] + rows[1],
                      ["a1", "a2", "b1", "b2", "c1", "c2", "d1", "d2"], list(SCENES) * 4)
        legend_below(fig, rows[1], [handle(*IMPL[k][:4], IMPL[k][4])
                                    for k in ("online", "reverse_state", "reverse_frozen")],
                     ncol=3)
        ts.save(fig, out / "fig10_refinement", width=ts.DBL_W, gray=True)
        plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
