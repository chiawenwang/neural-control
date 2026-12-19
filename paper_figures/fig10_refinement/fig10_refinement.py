"""Fig. fig:refinement, version of 2026-12-18 (Experiment 3 v3) -- bias and cost, double column.

Row 1  (a1)-(a4)  S1, S2, P1, P2: angle (deg) between the frozen-tangent and the exact gradient of the
                  task loss against the task error, at accepted iterates of the proposed method
                  (A_iterates.csv; one marker per iterate and seed; the stationary points of S2 seed 3,
                  |g| < 1e-9, have no angle and are left out; P1 at rest has angle 0).
Row 2  (b)        e_ft against M at fixed parameters (B_refinement.csv), thin: seeds, thick: median of
                  the seeds that complete the rollout at every M.  S2 starts at M = 100 (at M = 50 two
                  seeds end in the mirrored state).
       (c)        peak memory against M, P1, N = 31.  Online, frozen: gripper at rest (C_memory.csv);
                  BPTT: point of part B, first-order prediction (D_bptt.csv, setting a).
       (d)        peak memory against N at M = 800, P1 at rest (C_memory.csv).
       (e)        time of rollout + gradient against M, P1 (D_bptt.csv, part time, setting a).

Put this file into paper_figures/fig10_refinement/ (it replaces the version for exp3_M/v1) and run
    python paper_figures/fig10_refinement/fig10_refinement.py [out_dir] [--repo PATH]
Style: src/tro_style.py and the rules "IEEE T-RO figure style".
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default=str(HERE))
ap.add_argument("--repo", default=None)
args = ap.parse_args()
REPO = Path(args.repo) if args.repo else next(p for p in HERE.parents if (p / "runs").is_dir() and (p / "src").is_dir())
sys.path.insert(0, str(REPO / "src"))
import matplotlib                                          # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                            # noqa: E402
from matplotlib.lines import Line2D                        # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator  # noqa: E402
import tro_style as ts                                     # noqa: E402

RUN = REPO / "runs" / "exp3_M" / "v3_20261218-1303"
SCENES = ("S1", "S2", "P1", "P2")
OURS, FROZEN, BPTT, REF = ts.BLUE, ts.VERMILION, "#009E73", "#9A9A9A"
MS, MSO = 3.0, 3.6
FIG_H, H1, H2, Y1, Y2 = 3.22, 1.00, 1.06, 2.00, 0.53
MARGIN, GAP = 0.02, 0.13


def read(name):
    with open(RUN / name, newline="") as f:
        return list(csv.DictReader(f))


A, B, C, D = (read(n) for n in ("A_iterates.csv", "B_refinement.csv", "C_memory.csv", "D_bptt.csv"))


def box(ax):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
    ax.tick_params(which="both", direction="in", top=True, right=True)


def logx(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xlim(ticks[0] / 1.2, ticks[-1] * 1.2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())


def logy(ax, lo, hi):
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.yaxis.set_minor_formatter(NullFormatter())


def label(ax, text, at, to, color, ha="left", va="center"):
    ax.annotate(text, xy=to, xytext=at, fontsize=ts.FS_TICK, color=color, ha=ha, va=va,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=color, shrinkA=1, shrinkB=0))


def curve(ax, x, y, c, mk, filled=True, lw=1.0, z=4):
    ax.plot(x, y, color=c, lw=lw, marker=mk, ms=MS if filled else MSO, mec=c, mew=0.7,
            mfc=c if filled else "none", zorder=z)


def mem_c(impl, N=None, M=None):
    r = [(int(q["M"]) if N else int(q["N"]), float(q["tm_peak_total"]) / 2**20) for q in C
         if q["impl"] == impl and (N is None or int(q["N"]) == N) and (M is None or int(q["M"]) == M)]
    return tuple(np.array(v) for v in zip(*sorted(r)))


def dser(part, impl, col):
    r = [(int(q["M"]), float(q[col])) for q in D if q["part"] == part and q["impl"] == impl and q["scene"] == "P1"
         and q["setting"] == "a" and int(q["N"]) == 31]
    return tuple(np.array(v) for v in zip(*sorted(r)))


def panel_a(ax, sc, first):
    pts = [(float(q["rms"]) * 1e3, float(q["angle_deg"])) for q in A
           if q["scene"] == sc and float(q["gnorm_exact"]) > 1e-9]
    x, y = map(np.array, zip(*pts))
    ax.plot(x, y, ls="none", marker="^", ms=MS, mec=FROZEN, mfc="none", mew=0.6, zorder=3)
    ax.axhline(90, color="#555555", lw=0.8, ls=(0, (1, 1.5)), zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(60, 0.03)                       # the optimization runs from left to right
    ax.xaxis.set_major_locator(FixedLocator([10, 1, 0.1]))
    ax.xaxis.set_major_formatter(FixedFormatter(["10", "1", "0.1"]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(-6, 126)
    ax.yaxis.set_major_locator(FixedLocator([0, 45, 90]))
    ax.set_xlabel(r"$e_{\mathrm{task}}$ (mm)")
    ax.set_ylabel(r"$\vartheta_{\mathrm{ft}}$ (deg)")
    if first:
        label(ax, "wrong direction", (40, 112), (6, 90), "#555555")
    return len(x)


def panel_b(ax):
    ends = {}
    for sc, c, mk, fill in (("S1", FROZEN, "^", True), ("S2", FROZEN, "^", False),
                            ("P1", "#555555", "s", True), ("P2", "#555555", "s", False)):
        Ms = (100, 200, 400) if sc == "S2" else (50, 100, 200, 400)
        Y = {}
        for q in B:
            if q["scene"] == sc and q["ok"] == "True" and int(q["M"]) in Ms:
                Y.setdefault(int(q["seed"]), {})[int(q["M"])] = float(q["rel_diff"])
        Y = np.array([[y[m] for m in Ms] for y in Y.values() if len(y) == len(Ms)])
        for y in Y:
            ax.plot(Ms, y, color=c, lw=0.4, alpha=0.5, zorder=2)
        curve(ax, Ms, np.median(Y, 0), c, mk, fill, 1.0 if fill else 0.7, 4 if fill else 5)
        ends[sc] = np.median(Y, 0)
    logx(ax, [50, 100, 200, 400])
    ax.set_ylim(0, 0.95)
    ax.set_xlabel(r"$M$")
    ax.set_ylabel(r"$e_{\mathrm{ft}}$")
    ax.legend(handles=[Line2D([], [], color=c, lw=w, marker=m, ms=MS if f else MSO, mec=c, mew=0.7,
                              mfc=c if f else "none", label=s)
                       for s, c, m, f, w in (("S1", FROZEN, "^", 1, 1.0), ("S2", FROZEN, "^", 0, .7),
                                             ("P1", "#555555", "s", 1, 1.0), ("P2", "#555555", "s", 0, .7))],
              ncol=2, loc="upper center", frameon=True, fancybox=False, framealpha=1, edgecolor="k", borderpad=0.3,
              handletextpad=0.4, labelspacing=0.2, columnspacing=0.9, handlelength=1.6, borderaxespad=0.4,
              fontsize=ts.FS_TICK).get_frame().set_linewidth(0.5)
    return ends


def panel_c(ax):
    ax.plot(*mem_c("mech", N=31), color=REF, lw=0.8, zorder=2)
    curve(ax, *mem_c("online", N=31), OURS, "o")
    curve(ax, *mem_c("reverse_frozen", N=31), FROZEN, "^")
    curve(ax, *dser("memory", "bptt", "peak_MiB"), BPTT, "s")
    curve(ax, *dser("memory", "bptt_iterates", "peak_MiB"), BPTT, "s", False, 0.7)
    logx(ax, [50, 100, 200, 400, 800])
    logy(ax, 0.3, 600)
    ax.set_xlabel(r"$M$")
    ax.set_ylabel(r"$m_{\mathrm{peak}}$ (MiB)")
    x, y = mem_c("mech", N=31)
    label(ax, "no gradient", (95, 0.45), (200, y[2]), "#777777", ha="center")


def panel_d(ax):
    ax.plot(*mem_c("mech", M=800), color=REF, lw=0.8, zorder=2)
    curve(ax, *mem_c("online", M=800), OURS, "o")
    curve(ax, *mem_c("reverse_frozen", M=800), FROZEN, "^")
    logx(ax, [31, 61, 121])
    logy(ax, 0.5, 5000)
    ax.set_xlabel(r"$N$")
    ax.set_ylabel(r"$m_{\mathrm{peak}}$ (MiB)")


def panel_e(ax):
    curve(ax, *dser("time", "online", "time_median_s"), OURS, "o")
    curve(ax, *dser("time", "bptt", "time_median_s"), BPTT, "s")
    curve(ax, *dser("time", "bptt_iterates", "time_median_s"), BPTT, "s", False, 0.7)
    logx(ax, [50, 100, 200, 400])
    ax.set_ylim(0, 9.5)
    ax.set_xlabel(r"$M$")
    ax.set_ylabel(r"$t_{\mathrm{tot}}$ (s)")


def place_row(fig, axes, y0, h):
    W = ts.DBL_W
    for _ in range(3):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        o = []
        for a in axes:
            b, p = a.get_tightbbox(r), a.get_position()
            o.append((p.x0 * W - b.x0 / fig.dpi, b.x1 / fig.dpi - p.x1 * W))
        w = (W - 2 * MARGIN - sum(map(sum, o)) - (len(axes) - 1) * GAP) / len(axes)
        x = MARGIN
        for a, (lo, ro) in zip(axes, o):
            x += lo
            a.set_position([x / W, y0 / FIG_H, w / W, h / FIG_H])
            x += w + ro + GAP


with ts.style():
    fig = plt.figure(figsize=(ts.DBL_W, FIG_H))
    r1 = [fig.add_axes([.1, Y1 / FIG_H, .15, H1 / FIG_H]) for _ in range(4)]
    r2 = [fig.add_axes([.1, Y2 / FIG_H, .15, H2 / FIG_H]) for _ in range(4)]
    n = [panel_a(a, s, i == 0) for i, (a, s) in enumerate(zip(r1, SCENES))]
    print("points", dict(zip(SCENES, n)), {k: np.round(v, 3) for k, v in panel_b(r2[0]).items()})
    panel_c(r2[1]); panel_d(r2[2]); panel_e(r2[3])
    for a in r1 + r2:
        box(a)
    place_row(fig, r1, Y1, H1)
    place_row(fig, r2, Y2, H2)
    h = [Line2D([], [], color=c, lw=w, marker=m, ms=MS if f else MSO, mec=c, mew=.7, mfc=c if f else "none", label=s)
         for s, c, m, f, w in (("state-based, online (proposed)", OURS, "o", 1, 1.0), ("frozen tangent, reverse", FROZEN, "^", 1, 1.0),
                               ("BPTT, stored Hessians", BPTT, "s", 1, 1.0), ("BPTT, reassembled Hessians", BPTT, "s", 0, .7))]
    leg = fig.legend(handles=h, loc="lower center", ncol=4, frameon=True, fancybox=False, framealpha=1, edgecolor="k",
                     borderpad=.35, handletextpad=.4, columnspacing=1.3, handlelength=2.2, fontsize=ts.FS_TICK,
                     bbox_to_anchor=(.5, .004), borderaxespad=0)
    leg.get_frame().set_linewidth(.5)
    fig.canvas.draw()
    r, inv = fig.canvas.get_renderer(), fig.transFigure.inverted()
    for a, t, s in zip(r1 + r2, ("a1", "a2", "a3", "a4", "b", "c", "d", "e"), SCENES + ("", r"P1, $N=31$", r"P1, $M=800$", r"P1, $N=31$")):
        b, p = a.get_tightbbox(r).transformed(inv), a.get_position()
        fig.text(b.x0, p.y1 + 3 / 72 / FIG_H, f"({t})", ha="left", va="bottom", fontsize=10)
        fig.text(p.x1, p.y1 + 3 / 72 / FIG_H, s, ha="right", va="bottom", fontsize=ts.FS_TICK)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for e in ("pdf", "svg"):
        fig.savefig(Path(args.out) / f"fig10_refinement.{e}")
    fig.savefig(Path(args.out) / "fig10_refinement.png", dpi=250)
