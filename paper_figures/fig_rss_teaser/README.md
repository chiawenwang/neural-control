# fig_rss_teaser

Teaser for the RSS paper "Branch-Aware Optimization over the Equilibrium
Landscape of Deformable Linear Objects", single column (3.5 x 2.3 in). It shows
the paper's two observations on one hysteresis loop:

* **O1, history selects the branch**: at the same clamp angle `theta*` the rod
  is on valley A on the way out and on valley B on the way back;
* **O2, each branch is locally smooth**: between the folds the state slides
  continuously along its valley.

Unlike the T-RO teaser (`fig_teaser/`, one-way rotation `theta = lambda
theta_max`, one snap), the right clamp goes `0 -> +theta_max -> -theta_max -> 0`.
The realized path snaps A -> B at the forward fold and B -> A at the reverse
fold.

## Commands

Run from the repository root of this worktree (`~/nc-teaser`), in the
`neural-control` conda env:

```bash
python -m paper_figures.fig_rss_teaser.compute --rollout-only    # folds, loop, snaps (~14 min)
python -m paper_figures.fig_rss_teaser.compute --workers 4       # + landscapes, cached (~1 h 45 min on 4 processes)
python -m paper_figures.fig_rss_teaser.draw                      # figure(s); computes if not cached
python -m paper_figures.fig_rss_teaser.draw --draft <dir>        # unchecked PNG preview (layout work)
```

All numbers are in `config.yaml`. The physics blocks (`sim2d`, `model`,
`homotopy`, `landscape`, `obstacle`) and the commit of the 2D worktree are
hashed into the cache key (`rss-teaser-loop-v1`). The cache is
`cache/rss_teaser_loop_<hash>.pkl` (ignored by git). No T-RO cache is read or
written.

## 2D simulator

The 2D code was removed from `main`. `compute.py` imports it read-only from
a worktree of the tag `before-remove-2d` (`config.yaml: sim2d.repo`,
`git worktree add ~/nc-2d before-remove-2d`): that tag's `src/` goes first on
`sys.path`, and its `paper_figures/common/sim_adapters.py` (`PlanarArch`) is
loaded by file path. `load_sim2d` checks that `config`, `contact`,
`env_factory`, `newton` and `SimulatorEnv_2D` all come from the tag. The
physics functions (`find_theta_c`, `rollout`, `detect_snap`, `landscape_job`,
`validate_extrema`) are ported from that tag's `fig_teaser/landscape_compute.py`.

## What is computed (`compute.py`)

1. Clamped-clamped strip, ends `(1 - eps) L` apart (`eps = 0.1`), gravity
   off: the upper arch (A) and lower arch (B) at `theta = 0`.
2. Forward fold `theta_c` (upper branch, both directions swept, then
   bisection) and reverse fold (lower branch, opposite direction).
   `theta_max = 1.3 theta_c` of the free arch, shared by both scenarios.
3. The loop: `M = 800` warm-started steps in four legs of `M/4`, so
   `|d theta| = theta_max / 200` (the T-RO step) on every leg. Exactly two
   snaps are asserted: A -> B on the way out and B -> A on the way back (each
   checked for leg and sign). Every state gets a branch label. The loop closure
   and the out-and-back agreement on each branch are recorded.
4. `E(s; theta)` on 41 uniform thetas over `[-theta_max, theta_max]`, plus the
   states next to both snaps and `theta*` (46 rows). The midpoint height is
   pinned at `s`, and continuation runs outward from every well at that theta,
   seeded by the loop's A and B states there, so both valleys appear wherever
   they coexist. The curves are merged by lowest energy. Every local minimum is
   released and matched to a stable equilibrium, and every barrier maximum to a
   saddle.

## Results (`data/landscape_summary.json`)

| | free arch | obstacle (main) |
|---|---|---|
| forward fold `theta_c` | +0.559799 rad (+32.07 deg) | +0.559799 rad |
| reverse fold | -0.559799 rad (ratio -1.0000) | -0.559799 rad |
| `theta_max` | 0.727739 rad | 0.727739 rad |
| snap A -> B | step 154 (theta +0.5567 -> +0.5604) | step 154 |
| snap B -> A | step 554 (theta -0.5567 -> -0.5604) | step 554 |
| Newton iterations at the snaps / median | 269, 268 / 3 | 269, 265 / 3 |
| minima matched to equilibria | 80 / 80 | 80 / 80 |
| failed constrained points | 0 of 16080 | 0 of 16080 |
| loop closure (max node distance) | 7e-10 L | **0.092 L** |

**Caveats for the obstacle scenario.**

* The circle (bottom at 0.85 x the free arch amplitude) pushes the upper arch
  sideways. At `theta = 0` there are two mirror-image contact states, A and A'
  (asymmetry 0.092 m). The B -> A snap at the reverse fold lands on A', not A,
  so the rod ends the loop at the mirror image of its start. In
  `(theta, s, E)` both have the same midpoint height and energy, so the
  drawn loop closes, but the rod shapes do not.
* The arch leaves the obstacle before either fold (contact ends at step 110,
  theta ~ 0.40 rad; zero contact energy at both pre-snap states). Both critical angles, the
  fold states and the snaps are those of the free arch, so the contact does not
  create the two branches of this loop.

The free arch closes the loop to 7e-10 L and is the exact, symmetric
version (`fig_rss_teaser_free.*`).

Both scenarios show a crease along `theta = 0` near the barrier: the
constrained landscape (a minimum over all other DOFs) switches between two
mirror S-shaped families there, and the saddle line has a corner at the same
place.

## Outputs (only in this folder)

```
fig_rss_teaser.{pdf,svg,png}         main scenario (draw.scenario), 3.5 x 2.3 in
fig_rss_teaser_gray.png              grayscale check
fig_rss_teaser_free.{pdf,svg,png}    the other scenario (fallback), + _gray.png
manifest.json                        QA record (common/export.py Exporter)
data/loop[_free].csv                 the loop: k, lambda, theta, leg, branch, s, E, ...
data/surface[_free].npz              E(s; theta) on the landscape grid
data/landscape_summary.json          folds, snaps, closure, validation per theta
```

PDF is vector with embedded TrueType fonts and the surface rasterized. SVG
keeps text as `<text>`. PNG is 600 dpi on a white background. QA
(`common/checks.py`) runs on every export: page size, embedded non-Type-3
fonts, no text below 7 pt, nothing past the canvas. Scripted labels such as
`theta_c` and `theta*` are set as separate texts, because mathtext scripts
would be 4.9 pt.

## Figure

(a) `E(s, theta)`: a gray, Lambert-shaded surface with theta (the boundary
condition, not time) running left to right and `s` into the page. The energy
is capped just above the highest saddle (the outer walls climb ~100x higher).
The loop is drawn as balls joined by dashed links, both colored by `lambda`
(colorbar: time along the loop), with arrows beside each valley, curved snap
arrows at both folds, and the saddle line between the two folds. The section
`E(s; theta*)` carries the two enlarged balls ("same angle, two shapes"), and
the return along valley A is labeled "smooth on the branch". Faint sections
every fifth row help the eye read the surface.
(b) The two rods at `theta*`: forward leg (A) and return leg (B), same
scale, with the obstacle. Their midpoint balls match the enlarged balls in (a).

Layout knobs are under `draw:` in `config.yaml` (view, label offsets, panel
rectangles).

---

# v2: top view of the landscape, rod snapshots, one obstacle

```bash
python -m paper_figures.fig_rss_teaser.sweep --workers 4          # obstacle placement, loop only (~20 min)
python -m paper_figures.fig_rss_teaser.compute --v2 --workers 4   # loop + sparse landscape (~30 min)
python -m paper_figures.fig_rss_teaser.draw_v2 [--draft <dir>]    # both layouts + gray / deutan previews
```

## Obstacle placement (`sweep.py`, `data/obstacle_sweep*.csv`)

There is one circle. The rod model, the homotopy (theta_max of the free arch,
same step) and the contact model are unchanged. The circle reaches `depth` x
the free theta = 0 arch height at its x. Conditions: exactly two snaps (A -> B
out, B -> A back), loop closure < 1e-6 L, different shapes at one theta differ
by >= 0.01 L in s, and contact (energy > 0) on the folding branch within
0.05 rad of a fold. Among the candidates that pass, the one with the largest
contact-induced shift of a critical angle is chosen.

* Round 1 (`obstacle_sweep_round1.csv`): above or below, x/l 0.35 / 0.65 /
  0.80, r 0.06 / 0.12 L, depth 0.85. **None passed.** The contact either
  released before the folds (folds unchanged, loop not closed), added a
  contact snap (3 snaps), or removed the fold (0 snaps).
* Round 2 (`obstacle_sweep.csv`): upper left, near the left clamp and away
  from the midpoint (as requested): x/l 0.12 / 0.18 / 0.24, r 0.06 / 0.10 L,
  depth 0.85 / 1.0. 9 of 10 pass. **Chosen: candidate 9** (`obstacle_v2`):
  x = 0.24 l = 0.216 m, r = 0.10 L, tangent to the theta = 0 arch, center
  (0.216, 0.186) m.

| | free arch (reference, v1 cache) | v2 obstacle |
|---|---|---|
| forward fold theta_c | +0.559799 rad (+32.07 deg) | **+0.526351 rad (+30.16 deg)**, contact at the fold |
| reverse fold | -0.559799 rad | -0.559799 rad (no contact on the return branch B) |
| snap A -> B | step 154 (theta +0.5567 -> +0.5604) | step 145 (theta +0.5240 -> +0.5276) |
| snap B -> A | step 554 (theta -0.5567 -> -0.5604) | step 554 |
| loop closure | 7e-10 L | 6e-11 L |
| landscape rows / constrained states | 46 / 16080 | 39 / 7986 |
| minima matched to equilibria, failed points | 80/80, 0 | 72/72, 0 |

The v2 landscape is deliberately sparse (user request, 2026-12-04): 25 uniform
theta rows, plus rows around both folds (+/- 0.04 rad, every 0.02 rad) and
theta = 0, plus both snaps and theta*, for 39 rows; 120 s points. The original
brief asked for >= 61 rows. One barrier maximum (theta = 0.120) is a kink where
two continuation sweeps cross, not a saddle (as in v1).

The contact also creates a third, very shallow stable minimum at s = +0.006 to
+0.025 L for theta in [+0.029, +0.262] rad (matched to stable equilibria,
depth below 0.02 EI/L). It is a shoulder on the barrier, invisible at the
contour levels used. The loop never visits it.

## Figure (`draw_v2.py`)

`fig_rss_teaser_v2.*` is double column, 7.16 x 2.5 in, (a) left and (b) right.
`fig_rss_teaser_v2_single.*` is single column, 3.5 x 3.8 in: (a) on top, then the horizontal time colorbar, then (b) with outbound and return side by side (shared scale; y labels on the left one only).
Each comes with `_gray.png` and `_deutan.png` (Machado 2009 deuteranopia,
severity 1).

* (a) Filled contours of `E(s, theta)` from the computed grid (no
  interpolation), viridis, 20 levels on [2.131, 9.203] EI/L, white contour
  lines 0.3 pt at 35 % opacity. **Clip**: highest validated saddle + 0.1 x
  (highest saddle - lowest well) = 9.203 EI/L; higher values take the top
  color (`extend="max"`). Window: s/L in [-0.2305, 0.2324] (the wells of every
  theta, padded by 0.035 / 0.04 L). Overlays: the loop (white, black outline),
  3 direction arrows, both snaps as dashed arrows, the folds as hollow circles
  with "fold", the dotted line at theta* = 0.262 rad (0.5 theta_c forward), and
  the labels "same theta, two shapes", "branch A" and "branch B". The obstacle
  is not drawn in (a).
* (b) The sampled shapes in x-z (m, equal aspect), colored by lambda, clamps
  at their angles, the obstacle as a gray disk. The panel is split into two
  parts, outbound (states 1-6) and return (6-11), with identical scales
  (stacked in the double-column layout, side by side in the single-column one),
  because superposing all 10 shapes hid the four nearly identical states 1-4
  and their labels.
* Time colormap: `plasma` truncated to [0, 0.85]. It was chosen over
  `magma` [0.15, 0.9] (and `cividis`) by the smallest luminance difference
  between a state marker and the viridis background under it (0.022 vs
  0.004) and the smallest deuteranopia color distance (0.113 vs 0.089).
  Markers have a white edge.

Sampled states (`data/v2_states.csv`; settings `draw_v2.theta_star_factor`,
`forward_point_factor`, `before_fold_steps`):

| # | state | k | lambda | theta (rad) | branch | s/L |
|---|---|---|---|---|---|---|
| 1 | start | 0 | 0.000 | 0.000 | A | +0.190 |
| 2 | forward leg | 36 | 0.045 | +0.131 | A | +0.186 |
| 3 | theta* out | 72 | 0.090 | +0.262 | A | +0.179 |
| 4 | before forward fold | 133 | 0.166 | +0.484 | A | +0.149 |
| 5 | after snap | 145 | 0.181 | +0.528 | B | -0.189 |
| 6 | theta_max | 200 | 0.250 | +0.728 | B | -0.179 |
| 7 | theta* back | 328 | 0.410 | +0.262 | B | -0.195 |
| 8 | before return fold | 542 | 0.678 | -0.517 | B | -0.133 |
| 9 | after return snap | 554 | 0.693 | -0.560 | A | +0.187 |
| 10 | -theta_max | 600 | 0.750 | -0.728 | A | +0.179 |
| 11 | end (= start) | 800 | 1.000 | 0.000 | A | +0.190 |

All numbers are in `config.yaml` (`obstacle_sweep`, `obstacle_v2`,
`landscape_v2`, `draw_v2`). The computed values are in
`data/landscape_summary_v2.json`, `data/v2_states.csv` and
`data/obstacle_sweep.csv`. QA (`common/export.py`): page size, embedded
TrueType fonts, nothing below 7 pt (theta_c / theta* are set as separate
texts), nothing past the canvas.
