# Experiment 4 (global sampling) -- v1_20261204-0713

Batch created at commit ce2e535; the later phases ran at later commits of global-sampling (each run's json has its `repro.git`). Every number below is read from the run files by scripts/exp4_G/exp4_report.py. Solved: final motion admissible and RMS < 2.5 mm; robust: also the 4 replays at relative 1e-6. Descriptor labels: one letter per peg (left, right), a/b = rod above/below the peg, upper case = touching. Target descriptor: BA.

Included: phases A1-A4, A3b (with the Other runs of B5 as its target-sides-first arm), F4, F5, W, G. Excluded: B7 (the margin it used is the start's twist mode, see Margin), B5 on Snap and Same (not part of this report).

## Main table (paper_data/table_main.dat)

Global rows: query descriptor_first, freeze at the last peg-side change, workspace reject (phase G), Other only. Local greedy / L-BFGS: phase W (reject); aimed: no optimization (record). r25: median rollouts to 2.5 mm over the seeds that reached it (global: fine replays + refinement).

| method | workspace | Same_robust | Same_n | Other_robust | Other_n | Snap_robust | Snap_n | Other_chosen_BA | Other_r25_median | Other_r25_n | Other_coarse_steps_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| local_greedy | reject | 5 | 5 | 0 | 5 | 4 | 5 | nan | nan | 0 | nan |
| local_lbfgs | reject | 5 | 5 | 0 | 5 | 3 | 5 | nan | nan | 0 | nan |
| aimed | record | 5 | 5 | 0 | 5 | 5 | 5 | nan | nan | 0 | nan |
| rrt_blind+greedy | reject | nan | 0 | 4 | 5 | nan | 0 | 3 | 6.5 | 4 | 8.66e+03 |
| rrt_blind+lbfgs | reject | nan | 0 | 4 | 5 | nan | 0 | 3 | 29.5 | 4 | 8.66e+03 |
| rrt_aware_sides+greedy | reject | nan | 0 | 3 | 5 | nan | 0 | 5 | 6.48 | 3 | 8.64e+03 |
| rrt_aware_sides+lbfgs | reject | nan | 0 | 3 | 5 | nan | 0 | 5 | 30 | 3 | 8.64e+03 |

Phase G box check: 58 runs with the per-scene box [[0.1, -0.2, 0.08, -1.3, -1.3, -1.3], [0.5, 0.2, 0.475, 1.3, 1.3, 1.3]], 0 with another box, 2 without a refinement (no replayable candidate).

## Local methods (from each scene's 5 initializations)

Methods ending in _wsr: the workspace enforced (L-BFGS --workspace reject, greedy --enforce-workspace, box widened to the start pose and the initialization). Angle excess: the largest excess [rad] of the final motion's yaw (azimuth theta), pitch (elevation phi) and roll (gamma, the code's 'yaw') over the workspace limits.

| scene | method | n | solved | robust | RMS min [mm] | RMS max [mm] | final sides | init end sides | branch kept | median rollouts to 2.5 mm | max yaw excess | max pitch excess | max roll excess |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Same | local_greedy | 5 | 5 | 5 | 5.21e-07 | 5.65e-07 | ba,ba,ba,ba,ba | ba,ba,ba,ba,ba | 5 | 1.21 | 0 | 0 | 0 |
| Same | local_lbfgs | 5 | 5 | 5 | 0.0276 | 0.0489 | ba,ba,ba,ba,ba | ba,ba,ba,ba,ba | 5 | 8 | 0 | 0 | 0 |
| Same | aimed | 5 | 5 | 5 | 6.17e-06 | 6.55e-06 | ba,ba,ba,ba,ba | ba,ba,ba,ba,ba | 5 | 1 | 0 | 0 | 0 |
| Same | local_greedy_wsr | 5 | 5 | 5 | 5.21e-07 | 5.65e-07 | ba,ba,ba,ba,ba | ba,ba,ba,ba,ba | 5 | 1.21 | 0 | 0 | 0 |
| Same | local_lbfgs_wsr | 5 | 5 | 5 | 0.0276 | 0.0489 | ba,ba,ba,ba,ba | ba,ba,ba,ba,ba | 5 | 8 | 0 | 0 | 0 |
| Other | local_greedy | 5 | 0 | 0 | 31 | 31 | bb,bb,bb,bb,bb | bb,bb,bb,bb,bb | 5 | nan | 0 | 0.164 | 2.43 |
| Other | local_lbfgs | 5 | 0 | 0 | 30.9 | 30.9 | bb,bb,bb,bb,bb | bb,bb,bb,bb,bb | 5 | nan | 0 | 0 | 2.47 |
| Other | aimed | 5 | 0 | 0 | 54.1 | 54.1 | bb,bb,bb,bb,bb | bb,bb,bb,bb,bb | 5 | nan | 0 | 0 | 0 |
| Other | local_greedy_wsr | 5 | 0 | 0 | 34.9 | 37.5 | bb,bb,bb,bb,bb | bb,bb,bb,bb,bb | 5 | nan | 0 | 0 | 0 |
| Other | local_lbfgs_wsr | 5 | 0 | 0 | 31.8 | 32.1 | bb,bb,bb,bb,bb | bb,bb,bb,bb,bb | 5 | nan | 0 | 0 | 0 |
| Snap | local_greedy | 5 | 5 | 5 | 3.45e-07 | 2.13 | ba,ba,ba,ba,ba | ba,ba,ba,ba,ba | 5 | 1.24 | 0 | 0.0957 | 0.614 |
| Snap | local_lbfgs | 5 | 5 | 2 | 0.0467 | 0.904 | ba,ba,ba,ba,ba | ba,ba,ba,ba,ba | 5 | 9 | 0 | 0 | 0 |
| Snap | aimed | 5 | 5 | 5 | 6.29e-06 | 6.94e-06 | ba,ba,ba,ba,ba | ba,ba,ba,ba,ba | 5 | 1 | 0 | 0 | 0 |
| Snap | local_greedy_wsr | 5 | 4 | 4 | 3.45e-07 | 6.41 | ba,ba,ba,ba,ba | ba,ba,ba,ba,ba | 5 | 1.24 | 0 | 0.0957 | 0 |
| Snap | local_lbfgs_wsr | 5 | 5 | 3 | 0.0467 | 0.971 | ba,ba,ba,ba,ba | ba,ba,ba,ba,ba | 5 | 9 | 0 | 0 | 0 |

Finite-difference check (rates, seed 0, 4 directions, Newton tol x1e-3):

| scene | state rel. err median | state rel. err max | proxy rel. err median | same branch |
|---|---|---|---|---|
| Same | 2.58e-09 | 7.79e-09 | 1.29 | 4/4 |
| Other | 1.17e-08 | 2.75e-08 | 0.252 | 4/4 |
| Snap | 5.07e-08 | 3.72e-07 | 0.422 | 4/4 |

## No-free-lunch histogram (random network initializations, terminal descriptor)

- start weave (Other/Snap): 200 rollouts; descriptors {'bb': 122, 'failed': 45, 'ba': 9, 'Bb': 9, 'bB': 7, 'Ba': 5, 'ab': 3}; peg sides {'failed': 45, 'bb': 138, 'ba': 14, 'ab': 3}
- start pegs (Same): 200 rollouts; descriptors {'failed': 81, 'ba': 51, 'Ba': 45, 'bA': 14, 'BA': 7, 'Bb': 2}; peg sides {'ba': 117, 'failed': 81, 'bb': 2}

## Global stage

query: sides_first = candidates ending on the target's peg sides first (A3/B5/F), loss_only = ranked by the task loss alone (--loss-only), descriptor_first = on the target's full descriptor first, then its sides (G). refinement sidesfreeze_reject (G): freeze at the last peg-side change, L-BFGS --workspace reject, greedy bounded, box = workspace widened to the start pose. refinement: old = as in A3 (freeze at the last snap: none occurred, so nothing was frozen; greedy unbounded), fixed = --freeze-rule last_change and greedy --enforce-workspace. selection: the aware rules' selection label (full descriptor, or peg sides only in the F5 rebuilds). chosen BA: runs whose chosen candidate's fine replay ends on the exact target descriptor.

| scene | rule | refiner | query | refinement | selection | n | solved | robust | RMS min [mm] | RMS max [mm] | chosen BA | median rollouts to 2.5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Other | rrt_blind | greedy | loss_only | fixed | full | 5 | 1 | 1 | 5.35e-07 | 36.4 | 1 | 6.39 |
| Other | rrt_blind | lbfgs | loss_only | fixed | full | 5 | 3 | 3 | 0.0236 | 34.9 | 1 | 30 |
| Other | kpiece_blind | greedy | loss_only | fixed | full | 5 | 0 | 0 | 33.5 | 41.6 | 0 | nan |
| Other | kpiece_blind | lbfgs | loss_only | fixed | full | 5 | 0 | 0 | 30.9 | 30.9 | 0 | nan |
| Other | kpiece_aware | greedy | loss_only | fixed | full | 5 | 0 | 0 | 32.8 | 37.8 | 0 | nan |
| Other | kpiece_aware | lbfgs | loss_only | fixed | full | 5 | 0 | 0 | 30.9 | 30.9 | 0 | nan |
| Other | rrt_aware | greedy | loss_only | fixed | sides | 5 | 3 | 3 | 5.39e-07 | 28.4 | 2 | 6.48 |
| Other | rrt_aware | lbfgs | loss_only | fixed | sides | 5 | 4 | 4 | 0.0264 | 2.13 | 2 | 30.5 |
| Other | kpiece_aware | greedy | loss_only | fixed | sides | 5 | 0 | 0 | 32.8 | 40.2 | 0 | nan |
| Other | kpiece_aware | lbfgs | loss_only | fixed | sides | 5 | 0 | 0 | 30.9 | 31.3 | 0 | nan |
| Other | rrt_blind | greedy | sides_first | fixed | full | 5 | 2 | 2 | 5.35e-07 | 40.7 | 1 | 6.62 |
| Other | rrt_blind | lbfgs | sides_first | fixed | full | 5 | 4 | 4 | 0.0236 | 37.2 | 1 | 35 |
| Other | kpiece_blind | greedy | sides_first | fixed | full | 5 | 0 | 0 | 37.6 | 54 | 0 | nan |
| Other | kpiece_blind | lbfgs | sides_first | fixed | full | 5 | 0 | 0 | 30.9 | 37.1 | 0 | nan |
| Other | kpiece_aware | greedy | sides_first | fixed | full | 5 | 0 | 0 | 40.2 | 54.2 | 0 | nan |
| Other | kpiece_aware | lbfgs | sides_first | fixed | full | 5 | 1 | 0 | 1.1 | 36.6 | 0 | 88 |
| Other | rrt_aware | greedy | sides_first | fixed | sides | 5 | 3 | 3 | 5.39e-07 | 57.2 | 2 | 6.48 |
| Other | rrt_aware | lbfgs | sides_first | fixed | sides | 5 | 4 | 4 | 0.0264 | 30.9 | 2 | 30.5 |
| Other | kpiece_aware | greedy | sides_first | fixed | sides | 5 | 0 | 0 | 40.8 | 50.4 | 0 | nan |
| Other | kpiece_aware | lbfgs | sides_first | fixed | sides | 5 | 0 | 0 | 30.9 | 37.8 | 0 | nan |
| Other | rrt_blind | greedy | loss_only | fixed_reject | full | 5 | 1 | 1 | 5.35e-07 | 36.4 | 1 | 6.39 |
| Other | rrt_blind | lbfgs | loss_only | fixed_reject | full | 5 | 3 | 3 | 0.0236 | 34.9 | 1 | 30 |
| Other | kpiece_blind | greedy | loss_only | fixed_reject | full | 5 | 0 | 0 | 33.5 | 41.6 | 0 | nan |
| Other | kpiece_blind | lbfgs | loss_only | fixed_reject | full | 5 | 0 | 0 | 31.8 | 32.6 | 0 | nan |
| Other | rrt_blind | greedy | sides_first | fixed_reject | full | 5 | 2 | 2 | 5.35e-07 | 40.7 | 1 | 6.62 |
| Other | rrt_blind | lbfgs | sides_first | fixed_reject | full | 5 | 4 | 4 | 0.0236 | 37.2 | 1 | 35 |
| Other | kpiece_blind | greedy | sides_first | fixed_reject | full | 5 | 0 | 0 | 37.6 | 54 | 0 | nan |
| Other | kpiece_blind | lbfgs | sides_first | fixed_reject | full | 5 | 0 | 0 | 32.3 | 37.1 | 0 | nan |
| Other | rrt_blind | greedy | loss_only | old | full | 5 | 3 | 3 | 5.35e-07 | 34.8 | 1 | 6.39 |
| Other | rrt_blind | lbfgs | loss_only | old | full | 5 | 3 | 3 | 0.0152 | 35.3 | 1 | 29 |
| Other | rrt_aware | greedy | loss_only | old | full | 5 | 1 | 1 | 2.13 | 39.7 | 0 | 6.48 |
| Other | rrt_aware | lbfgs | loss_only | old | full | 5 | 1 | 0 | 0.438 | 34.9 | 0 | 25 |
| Other | kpiece_blind | greedy | loss_only | old | full | 5 | 0 | 0 | 31 | 31 | 0 | nan |
| Other | kpiece_blind | lbfgs | loss_only | old | full | 5 | 0 | 0 | 30.9 | 31.5 | 0 | nan |
| Other | kpiece_aware | greedy | loss_only | old | full | 5 | 0 | 0 | 30.9 | 31 | 0 | nan |
| Other | kpiece_aware | lbfgs | loss_only | old | full | 5 | 0 | 0 | 30.9 | 31.3 | 0 | nan |
| Other | rrt_blind | greedy | sides_first | old | full | 5 | 4 | 4 | 5.35e-07 | 34 | 1 | 6.62 |
| Other | rrt_blind | lbfgs | sides_first | old | full | 5 | 4 | 4 | 0.0152 | 36.9 | 1 | 33 |
| Other | rrt_aware | greedy | sides_first | old | full | 5 | 2 | 2 | 9.79e-07 | 40.3 | 0 | 6.5 |
| Other | rrt_aware | lbfgs | sides_first | old | full | 5 | 2 | 1 | 0.0438 | 37.2 | 0 | 23.5 |
| Other | kpiece_blind | greedy | sides_first | old | full | 5 | 0 | 0 | 35.9 | 54 | 0 | nan |
| Other | kpiece_blind | lbfgs | sides_first | old | full | 5 | 0 | 0 | 30.9 | 37.1 | 0 | nan |
| Other | kpiece_aware | greedy | sides_first | old | full | 5 | 1 | 1 | 5.89e-07 | 37.8 | 0 | 6.69 |
| Other | kpiece_aware | lbfgs | sides_first | old | full | 5 | 0 | 0 | 26.3 | 52.2 | 0 | nan |
| Other | rrt_blind | greedy | descriptor_first | sidesfreeze_reject | full | 5 | 4 | 4 | 5.35e-07 | 40.7 | 3 | 6.5 |
| Other | rrt_blind | lbfgs | descriptor_first | sidesfreeze_reject | full | 5 | 4 | 4 | 0.0203 | 37.2 | 3 | 29.5 |
| Other | rrt_aware | greedy | descriptor_first | sidesfreeze_reject | sides | 5 | 3 | 3 | 5.39e-07 | 32.4 | 5 | 6.48 |
| Other | rrt_aware | lbfgs | descriptor_first | sidesfreeze_reject | sides | 5 | 3 | 3 | 0.0198 | 37.3 | 5 | 30 |
| Other | rrt_blind | greedy | loss_only | sidesfreeze_reject | full | 5 | 1 | 1 | 5.35e-07 | 36.4 | 1 | 6.39 |
| Other | rrt_blind | lbfgs | loss_only | sidesfreeze_reject | full | 5 | 3 | 3 | 0.0236 | 35.3 | 1 | 29 |
| Other | rrt_aware | greedy | loss_only | sidesfreeze_reject | sides | 5 | 3 | 3 | 5.39e-07 | 28.4 | 2 | 6.48 |
| Other | rrt_aware | lbfgs | loss_only | sidesfreeze_reject | sides | 5 | 4 | 4 | 0.0115 | 2.17 | 2 | 29.5 |
| Other | rrt_blind | greedy | sides_first | sidesfreeze_reject | full | 5 | 2 | 2 | 5.35e-07 | 40.7 | 1 | 6.62 |
| Other | rrt_blind | lbfgs | sides_first | sidesfreeze_reject | full | 5 | 4 | 4 | 0.0236 | 37.2 | 1 | 32 |
| Other | rrt_aware | greedy | sides_first | sidesfreeze_reject | sides | 5 | 3 | 3 | 5.39e-07 | 57.2 | 2 | 6.48 |
| Other | rrt_aware | lbfgs | sides_first | sidesfreeze_reject | sides | 5 | 4 | 4 | 0.0115 | 36.2 | 2 | 29.5 |
| Snap | rrt_blind | lbfgs | sides_first | fixed | full | 5 | 4 | 4 | 0.0236 | 37.2 | 1 | 35 |
| Snap | kpiece_blind | lbfgs | sides_first | fixed | full | 5 | 0 | 0 | 30.9 | 37.1 | 0 | nan |
| Snap | kpiece_aware | lbfgs | sides_first | fixed | full | 5 | 1 | 0 | 1.1 | 36.6 | 0 | 88 |
| Snap | rrt_aware | lbfgs | sides_first | fixed | sides | 5 | 4 | 4 | 0.0264 | 30.9 | 2 | 30.5 |
| Snap | kpiece_aware | lbfgs | sides_first | fixed | sides | 5 | 0 | 0 | 30.9 | 37.8 | 0 | nan |
| Snap | rrt_blind | lbfgs | sides_first | old | full | 5 | 4 | 4 | 0.0152 | 36.9 | 1 | 33 |
| Snap | kpiece_aware | lbfgs | sides_first | old | full | 5 | 0 | 0 | 26.3 | 52.2 | 0 | nan |

### Success conditional on the chosen candidate carrying the target descriptor (robust solved)

| scene | rule | refiner | query | refinement | selection | BA & solved | BA & unsolved | no BA & solved | no BA & unsolved |
|---|---|---|---|---|---|---|---|---|---|
| Other | rrt_blind | greedy | loss_only | fixed | full | 1 | 0 | 0 | 4 |
| Other | rrt_blind | lbfgs | loss_only | fixed | full | 1 | 0 | 2 | 2 |
| Other | kpiece_blind | greedy | loss_only | fixed | full | 0 | 0 | 0 | 5 |
| Other | kpiece_blind | lbfgs | loss_only | fixed | full | 0 | 0 | 0 | 5 |
| Other | kpiece_aware | greedy | loss_only | fixed | full | 0 | 0 | 0 | 5 |
| Other | kpiece_aware | lbfgs | loss_only | fixed | full | 0 | 0 | 0 | 5 |
| Other | rrt_aware | greedy | loss_only | fixed | sides | 2 | 0 | 1 | 2 |
| Other | rrt_aware | lbfgs | loss_only | fixed | sides | 2 | 0 | 2 | 1 |
| Other | kpiece_aware | greedy | loss_only | fixed | sides | 0 | 0 | 0 | 5 |
| Other | kpiece_aware | lbfgs | loss_only | fixed | sides | 0 | 0 | 0 | 5 |
| Other | rrt_blind | greedy | sides_first | fixed | full | 1 | 0 | 1 | 3 |
| Other | rrt_blind | lbfgs | sides_first | fixed | full | 1 | 0 | 3 | 1 |
| Other | kpiece_blind | greedy | sides_first | fixed | full | 0 | 0 | 0 | 5 |
| Other | kpiece_blind | lbfgs | sides_first | fixed | full | 0 | 0 | 0 | 5 |
| Other | kpiece_aware | greedy | sides_first | fixed | full | 0 | 0 | 0 | 5 |
| Other | kpiece_aware | lbfgs | sides_first | fixed | full | 0 | 0 | 0 | 5 |
| Other | rrt_aware | greedy | sides_first | fixed | sides | 2 | 0 | 1 | 2 |
| Other | rrt_aware | lbfgs | sides_first | fixed | sides | 2 | 0 | 2 | 1 |
| Other | kpiece_aware | greedy | sides_first | fixed | sides | 0 | 0 | 0 | 5 |
| Other | kpiece_aware | lbfgs | sides_first | fixed | sides | 0 | 0 | 0 | 5 |
| Other | rrt_blind | greedy | loss_only | fixed_reject | full | 1 | 0 | 0 | 4 |
| Other | rrt_blind | lbfgs | loss_only | fixed_reject | full | 1 | 0 | 2 | 2 |
| Other | kpiece_blind | greedy | loss_only | fixed_reject | full | 0 | 0 | 0 | 5 |
| Other | kpiece_blind | lbfgs | loss_only | fixed_reject | full | 0 | 0 | 0 | 5 |
| Other | rrt_blind | greedy | sides_first | fixed_reject | full | 1 | 0 | 1 | 3 |
| Other | rrt_blind | lbfgs | sides_first | fixed_reject | full | 1 | 0 | 3 | 1 |
| Other | kpiece_blind | greedy | sides_first | fixed_reject | full | 0 | 0 | 0 | 5 |
| Other | kpiece_blind | lbfgs | sides_first | fixed_reject | full | 0 | 0 | 0 | 5 |
| Other | rrt_blind | greedy | loss_only | old | full | 1 | 0 | 2 | 2 |
| Other | rrt_blind | lbfgs | loss_only | old | full | 1 | 0 | 2 | 2 |
| Other | rrt_aware | greedy | loss_only | old | full | 0 | 0 | 1 | 4 |
| Other | rrt_aware | lbfgs | loss_only | old | full | 0 | 0 | 0 | 5 |
| Other | kpiece_blind | greedy | loss_only | old | full | 0 | 0 | 0 | 5 |
| Other | kpiece_blind | lbfgs | loss_only | old | full | 0 | 0 | 0 | 5 |
| Other | kpiece_aware | greedy | loss_only | old | full | 0 | 0 | 0 | 5 |
| Other | kpiece_aware | lbfgs | loss_only | old | full | 0 | 0 | 0 | 5 |
| Other | rrt_blind | greedy | sides_first | old | full | 1 | 0 | 3 | 1 |
| Other | rrt_blind | lbfgs | sides_first | old | full | 1 | 0 | 3 | 1 |
| Other | rrt_aware | greedy | sides_first | old | full | 0 | 0 | 2 | 3 |
| Other | rrt_aware | lbfgs | sides_first | old | full | 0 | 0 | 1 | 4 |
| Other | kpiece_blind | greedy | sides_first | old | full | 0 | 0 | 0 | 5 |
| Other | kpiece_blind | lbfgs | sides_first | old | full | 0 | 0 | 0 | 5 |
| Other | kpiece_aware | greedy | sides_first | old | full | 0 | 0 | 1 | 4 |
| Other | kpiece_aware | lbfgs | sides_first | old | full | 0 | 0 | 0 | 5 |
| Other | rrt_blind | greedy | descriptor_first | sidesfreeze_reject | full | 3 | 0 | 1 | 1 |
| Other | rrt_blind | lbfgs | descriptor_first | sidesfreeze_reject | full | 3 | 0 | 1 | 1 |
| Other | rrt_aware | greedy | descriptor_first | sidesfreeze_reject | sides | 3 | 2 | 0 | 0 |
| Other | rrt_aware | lbfgs | descriptor_first | sidesfreeze_reject | sides | 3 | 2 | 0 | 0 |
| Other | rrt_blind | greedy | loss_only | sidesfreeze_reject | full | 1 | 0 | 0 | 4 |
| Other | rrt_blind | lbfgs | loss_only | sidesfreeze_reject | full | 1 | 0 | 2 | 2 |
| Other | rrt_aware | greedy | loss_only | sidesfreeze_reject | sides | 2 | 0 | 1 | 2 |
| Other | rrt_aware | lbfgs | loss_only | sidesfreeze_reject | sides | 2 | 0 | 2 | 1 |
| Other | rrt_blind | greedy | sides_first | sidesfreeze_reject | full | 1 | 0 | 1 | 3 |
| Other | rrt_blind | lbfgs | sides_first | sidesfreeze_reject | full | 1 | 0 | 3 | 1 |
| Other | rrt_aware | greedy | sides_first | sidesfreeze_reject | sides | 2 | 0 | 1 | 2 |
| Other | rrt_aware | lbfgs | sides_first | sidesfreeze_reject | sides | 2 | 0 | 2 | 1 |
| Snap | rrt_blind | lbfgs | sides_first | fixed | full | 1 | 0 | 3 | 1 |
| Snap | kpiece_blind | lbfgs | sides_first | fixed | full | 0 | 0 | 0 | 5 |
| Snap | kpiece_aware | lbfgs | sides_first | fixed | full | 0 | 0 | 0 | 5 |
| Snap | rrt_aware | lbfgs | sides_first | fixed | sides | 2 | 0 | 2 | 1 |
| Snap | kpiece_aware | lbfgs | sides_first | fixed | sides | 0 | 0 | 0 | 5 |
| Snap | rrt_blind | lbfgs | sides_first | old | full | 1 | 0 | 3 | 1 |
| Snap | kpiece_aware | lbfgs | sides_first | old | full | 0 | 0 | 0 | 5 |

All global runs pooled: BA & solved 48, BA & unsolved 4, no BA & solved 55, no BA & unsolved 208.

### Old vs fixed refinement, per seed (final RMS [mm], R = robust solved, chosen-candidate final label)

| scene | rule | refiner | query | variant | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|---|---|---|---|
| Other | rrt_blind | greedy | loss_only | fixed/full | 33.8 (BB) | 5.35e-07 R (BA) | 32.8 (bA) | 6.55 (Ba) | 36.4 (bB) |
| Other | rrt_blind | greedy | loss_only | fixed_reject/full | 33.8 (BB) | 5.35e-07 R (BA) | 32.8 (bA) | 6.55 (Ba) | 36.4 (bB) |
| Other | rrt_blind | greedy | loss_only | old/full | 31 (BB) | 5.35e-07 R (BA) | 6.55e-07 R (bA) | 2.13 R (Ba) | 34.8 (bB) |
| Other | rrt_blind | greedy | loss_only | sidesfreeze_reject/full | 33.8 (BB) | 5.35e-07 R (BA) | 32.8 (bA) | 6.55 (Ba) | 36.4 (bB) |
| Other | rrt_blind | greedy | sides_first | fixed/full | 40.7 (bA) | 5.35e-07 R (BA) | 32.8 (bA) | 6.55 (Ba) | 2.14 R (Ba) |
| Other | rrt_blind | greedy | sides_first | fixed_reject/full | 40.7 (bA) | 5.35e-07 R (BA) | 32.8 (bA) | 6.55 (Ba) | 2.14 R (Ba) |
| Other | rrt_blind | greedy | sides_first | old/full | 34 (bA) | 5.35e-07 R (BA) | 6.55e-07 R (bA) | 2.13 R (Ba) | 2.13 R (Ba) |
| Other | rrt_blind | greedy | sides_first | sidesfreeze_reject/full | 40.7 (bA) | 5.35e-07 R (BA) | 32.8 (bA) | 6.55 (Ba) | 2.14 R (Ba) |
| Other | rrt_blind | lbfgs | loss_only | fixed/full | 30.9 (BB) | 0.0425 R (BA) | 0.036 R (bA) | 0.0236 R (Ba) | 34.9 (bB) |
| Other | rrt_blind | lbfgs | loss_only | fixed_reject/full | 31.7 (BB) | 0.0329 R (BA) | 0.036 R (bA) | 0.0236 R (Ba) | 34.9 (bB) |
| Other | rrt_blind | lbfgs | loss_only | old/full | 31.3 (BB) | 0.05 R (BA) | 0.0152 R (bA) | 0.0308 R (Ba) | 35.3 (bB) |
| Other | rrt_blind | lbfgs | loss_only | sidesfreeze_reject/full | 32.1 (BB) | 0.045 R (BA) | 0.0418 R (bA) | 0.0236 R (Ba) | 35.3 (bB) |
| Other | rrt_blind | lbfgs | sides_first | fixed/full | 37.2 (bA) | 0.0425 R (BA) | 0.036 R (bA) | 0.0236 R (Ba) | 2.13 R (Ba) |
| Other | rrt_blind | lbfgs | sides_first | fixed_reject/full | 37.2 (bA) | 0.0329 R (BA) | 0.036 R (bA) | 0.0236 R (Ba) | 2.15 R (Ba) |
| Other | rrt_blind | lbfgs | sides_first | old/full | 36.9 (bA) | 0.05 R (BA) | 0.0152 R (bA) | 0.0308 R (Ba) | 2.13 R (Ba) |
| Other | rrt_blind | lbfgs | sides_first | sidesfreeze_reject/full | 37.2 (bA) | 0.045 R (BA) | 0.0418 R (bA) | 0.0236 R (Ba) | 2.15 R (Ba) |
| Other | rrt_aware | greedy | loss_only | fixed/sides | 28.4 (bA) | 5.39e-07 R (BA) | 5.86e-07 R (BA) | 2.4 R (Ba) | no candidate |
| Other | rrt_aware | greedy | loss_only | old/full | 31 (BB) | 31 (BB) | 2.13 R (Ba) | 39.7 (bA) | 31 (Bb) |
| Other | rrt_aware | greedy | loss_only | sidesfreeze_reject/sides | 28.4 (bA) | 5.39e-07 R (BA) | 5.86e-07 R (BA) | 2.4 R (Ba) | no candidate |
| Other | rrt_aware | greedy | sides_first | fixed/sides | 28.4 (bA) | 5.39e-07 R (BA) | 5.86e-07 R (BA) | 2.4 R (Ba) | 57.2 (bA) |
| Other | rrt_aware | greedy | sides_first | old/full | 40.3 (bA) | 35 (bA) | 2.13 R (Ba) | 39.7 (bA) | 9.79e-07 R (Ba) |
| Other | rrt_aware | greedy | sides_first | sidesfreeze_reject/sides | 28.4 (bA) | 5.39e-07 R (BA) | 5.86e-07 R (BA) | 2.4 R (Ba) | 57.2 (bA) |
| Other | rrt_aware | lbfgs | loss_only | fixed/sides | 0.0264 R (bA) | 0.0493 R (BA) | 0.0309 R (BA) | 2.13 R (Ba) | no candidate |
| Other | rrt_aware | lbfgs | loss_only | old/full | 30.9 (BB) | 30.9 (BB) | 0.438 (Ba) | 34.9 (bA) | 30.9 (Bb) |
| Other | rrt_aware | lbfgs | loss_only | sidesfreeze_reject/sides | 0.0115 R (bA) | 0.0452 R (BA) | 2.15 R (BA) | 2.17 R (Ba) | no candidate |
| Other | rrt_aware | lbfgs | sides_first | fixed/sides | 0.0264 R (bA) | 0.0493 R (BA) | 0.0309 R (BA) | 2.13 R (Ba) | 30.9 (bA) |
| Other | rrt_aware | lbfgs | sides_first | old/full | 37.2 (bA) | 35.4 (bA) | 0.438 (Ba) | 34.9 (bA) | 0.0438 R (Ba) |
| Other | rrt_aware | lbfgs | sides_first | sidesfreeze_reject/sides | 0.0115 R (bA) | 0.0452 R (BA) | 2.15 R (BA) | 2.17 R (Ba) | 36.2 (bA) |
| Other | kpiece_blind | greedy | loss_only | fixed/full | 41.6 (BB) | 37.2 (bB) | 38.5 (bB) | 33.5 (BB) | 40.4 (bB) |
| Other | kpiece_blind | greedy | loss_only | fixed_reject/full | 41.6 (BB) | 37.2 (bB) | 38.5 (bB) | 33.5 (BB) | 40.4 (bB) |
| Other | kpiece_blind | greedy | loss_only | old/full | 31 (BB) | 31 (bB) | 31 (bB) | 31 (BB) | 31 (bB) |
| Other | kpiece_blind | greedy | sides_first | fixed/full | 54 (bA) | 48.5 (bA) | 40 (bA) | 37.6 (bA) | 42 (bA) |
| Other | kpiece_blind | greedy | sides_first | fixed_reject/full | 54 (bA) | 48.5 (bA) | 40 (bA) | 37.6 (bA) | 42 (bA) |
| Other | kpiece_blind | greedy | sides_first | old/full | 54 (bA) | 37.5 (bA) | 37.7 (bA) | 35.9 (bA) | 38.8 (bA) |
| Other | kpiece_blind | lbfgs | loss_only | fixed/full | 30.9 (BB) | 30.9 (bB) | 30.9 (bB) | 30.9 (BB) | 30.9 (bB) |
| Other | kpiece_blind | lbfgs | loss_only | fixed_reject/full | 32 (BB) | 32.6 (bB) | 32.6 (bB) | 31.8 (BB) | 31.8 (bB) |
| Other | kpiece_blind | lbfgs | loss_only | old/full | 31.5 (BB) | 30.9 (bB) | 30.9 (bB) | 31.3 (BB) | 30.9 (bB) |
| Other | kpiece_blind | lbfgs | sides_first | fixed/full | 30.9 (bA) | 36.3 (bA) | 36.9 (bA) | 36.5 (bA) | 37.1 (bA) |
| Other | kpiece_blind | lbfgs | sides_first | fixed_reject/full | 32.3 (bA) | 36.3 (bA) | 36.9 (bA) | 36.5 (bA) | 37.1 (bA) |
| Other | kpiece_blind | lbfgs | sides_first | old/full | 30.9 (bA) | 31.1 (bA) | 37.1 (bA) | 36.6 (bA) | 37.1 (bA) |
| Other | kpiece_aware | greedy | loss_only | fixed/full | 37.8 (bB) | 32.8 (BB) | 33.6 (BB) | 33.9 (BB) | 34.1 (BB) |
| Other | kpiece_aware | greedy | loss_only | fixed/sides | 40.2 (bB) | 34.8 (BB) | 38 (bB) | 32.8 (Bb) | 36.8 (BB) |
| Other | kpiece_aware | greedy | loss_only | old/full | 30.9 (bB) | 31 (BB) | 31 (BB) | 31 (BB) | 31 (BB) |
| Other | kpiece_aware | greedy | sides_first | fixed/full | 40.2 (bA) | 40.6 (bA) | 54.2 (bA) | 51 (Ba) | 47.1 (bA) |
| Other | kpiece_aware | greedy | sides_first | fixed/sides | 45.1 (bA) | 50.4 (bA) | 42.8 (bA) | 40.8 (bA) | 48.9 (bA) |
| Other | kpiece_aware | greedy | sides_first | old/full | 37.8 (bA) | 34 (bA) | 36.4 (bA) | 5.89e-07 R (Ba) | 31 (bA) |
| Other | kpiece_aware | lbfgs | loss_only | fixed/full | 30.9 (bB) | 30.9 (BB) | 30.9 (BB) | 30.9 (BB) | 30.9 (BB) |
| Other | kpiece_aware | lbfgs | loss_only | fixed/sides | 30.9 (bB) | 30.9 (BB) | 30.9 (bB) | 30.9 (Bb) | 31.3 (BB) |
| Other | kpiece_aware | lbfgs | loss_only | old/full | 30.9 (bB) | 31.1 (BB) | 31.1 (BB) | 30.9 (BB) | 31.3 (BB) |
| Other | kpiece_aware | lbfgs | sides_first | fixed/full | 35.5 (bA) | 36.6 (bA) | 31.8 (bA) | 1.1 (Ba) | 35.5 (bA) |
| Other | kpiece_aware | lbfgs | sides_first | fixed/sides | 30.9 (bA) | 35.4 (bA) | 37.8 (bA) | 37.3 (bA) | 31 (bA) |
| Other | kpiece_aware | lbfgs | sides_first | old/full | 35.2 (bA) | 36.6 (bA) | 52.2 (bA) | 26.3 (Ba) | 35.3 (bA) |
| Snap | rrt_blind | lbfgs | sides_first | fixed/full | 37.2 (bA) | 0.0425 R (BA) | 0.036 R (bA) | 0.0236 R (Ba) | 2.13 R (Ba) |
| Snap | rrt_blind | lbfgs | sides_first | old/full | 36.9 (bA) | 0.05 R (BA) | 0.0152 R (bA) | 0.0308 R (Ba) | 2.13 R (Ba) |
| Snap | kpiece_aware | lbfgs | sides_first | fixed/full | 35.5 (bA) | 36.6 (bA) | 31.8 (bA) | 1.1 (Ba) | 35.5 (bA) |
| Snap | kpiece_aware | lbfgs | sides_first | fixed/sides | 30.9 (bA) | 35.4 (bA) | 37.8 (bA) | 37.3 (bA) | 31 (bA) |
| Snap | kpiece_aware | lbfgs | sides_first | old/full | 35.2 (bA) | 36.6 (bA) | 52.2 (bA) | 26.3 (Ba) | 35.3 (bA) |

## Workspace: record mode (v2 config) vs reject mode, per run

Robust solved per method:

| scene | method | runs record | robust record | runs reject | robust reject |
|---|---|---|---|---|---|
| Same | local_greedy | 5 | 5 | 5 | 5 |
| Same | local_lbfgs | 5 | 5 | 5 | 5 |
| Other | local_greedy | 5 | 0 | 5 | 0 |
| Other | local_lbfgs | 5 | 0 | 5 | 0 |
| Snap | local_greedy | 5 | 5 | 5 | 4 |
| Snap | local_lbfgs | 5 | 2 | 5 | 3 |
| Other | rrt_blind_greedy_fix | 5 | 2 | 5 | 2 |
| Other | rrt_blind_greedy_loss_fix | 5 | 1 | 5 | 1 |
| Other | rrt_blind_lbfgs_fix | 5 | 4 | 5 | 4 |
| Other | rrt_blind_lbfgs_loss_fix | 5 | 3 | 5 | 3 |
| Other | kpiece_blind_greedy_fix | 5 | 0 | 5 | 0 |
| Other | kpiece_blind_greedy_loss_fix | 5 | 0 | 5 | 0 |
| Other | kpiece_blind_lbfgs_fix | 5 | 0 | 5 | 0 |
| Other | kpiece_blind_lbfgs_loss_fix | 5 | 0 | 5 | 0 |

| scene | method | seed | record_rms | record_robust | record_yaw_excess | record_pitch_excess | record_roll_excess | reject_rms | reject_robust | reject_yaw_excess | reject_pitch_excess | reject_roll_excess |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Same | local_greedy | 0 | 5.52e-07 | 1 | 0 | 0 | 0 | 5.52e-07 | 1 | 0 | 0 | 0 |
| Same | local_greedy | 1 | 5.42e-07 | 1 | 0 | 0 | 0 | 5.42e-07 | 1 | 0 | 0 | 0 |
| Same | local_greedy | 2 | 5.21e-07 | 1 | 0 | 0 | 0 | 5.21e-07 | 1 | 0 | 0 | 0 |
| Same | local_greedy | 3 | 5.6e-07 | 1 | 0 | 0 | 0 | 5.6e-07 | 1 | 0 | 0 | 0 |
| Same | local_greedy | 4 | 5.65e-07 | 1 | 0 | 0 | 0 | 5.65e-07 | 1 | 0 | 0 | 0 |
| Same | local_lbfgs | 0 | 0.0308 | 1 | 0 | 0 | 0 | 0.0308 | 1 | 0 | 0 | 0 |
| Same | local_lbfgs | 1 | 0.0276 | 1 | 0 | 0 | 0 | 0.0276 | 1 | 0 | 0 | 0 |
| Same | local_lbfgs | 2 | 0.0489 | 1 | 0 | 0 | 0 | 0.0489 | 1 | 0 | 0 | 0 |
| Same | local_lbfgs | 3 | 0.0467 | 1 | 0 | 0 | 0 | 0.0467 | 1 | 0 | 0 | 0 |
| Same | local_lbfgs | 4 | 0.0482 | 1 | 0 | 0 | 0 | 0.0482 | 1 | 0 | 0 | 0 |
| Other | local_greedy | 0 | 31 | 0 | 0 | 0.164 | 2.43 | 35.9 | 0 | 0 | 0 | 0 |
| Other | local_greedy | 1 | 31 | 0 | 0 | 0.00346 | 2.35 | 37.2 | 0 | 0 | 0 | 0 |
| Other | local_greedy | 2 | 31 | 0 | 0 | 0.155 | 2.41 | 34.9 | 0 | 0 | 0 | 0 |
| Other | local_greedy | 3 | 31 | 0 | 0 | 0.0594 | 2.4 | 36.3 | 0 | 0 | 0 | 0 |
| Other | local_greedy | 4 | 31 | 0 | 0 | 0.0578 | 2.39 | 37.5 | 0 | 0 | 0 | 0 |
| Other | local_lbfgs | 0 | 30.9 | 0 | 0 | 0 | 2.47 | 32 | 0 | 0 | 0 | 0 |
| Other | local_lbfgs | 1 | 30.9 | 0 | 0 | 0 | 2.47 | 32.1 | 0 | 0 | 0 | 0 |
| Other | local_lbfgs | 2 | 30.9 | 0 | 0 | 0 | 2.47 | 31.8 | 0 | 0 | 0 | 0 |
| Other | local_lbfgs | 3 | 30.9 | 0 | 0 | 0 | 2.47 | 31.9 | 0 | 0 | 0 | 0 |
| Other | local_lbfgs | 4 | 30.9 | 0 | 0 | 0 | 2.47 | 31.9 | 0 | 0 | 0 | 0 |
| Snap | local_greedy | 0 | 2.13 | 1 | 0 | 0 | 0.614 | 6.41 | 0 | 0 | 0 | 0 |
| Snap | local_greedy | 1 | 4.99e-07 | 1 | 0 | 0 | 0 | 4.99e-07 | 1 | 0 | 0 | 0 |
| Snap | local_greedy | 2 | 5.32e-07 | 1 | 0 | 0 | 0 | 5.32e-07 | 1 | 0 | 0 | 0 |
| Snap | local_greedy | 3 | 6.71e-07 | 1 | 0 | 0 | 0 | 6.71e-07 | 1 | 0 | 0 | 0 |
| Snap | local_greedy | 4 | 3.45e-07 | 1 | 0 | 0.0957 | 0 | 3.45e-07 | 1 | 0 | 0.0957 | 0 |
| Snap | local_lbfgs | 0 | 0.0481 | 1 | 0 | 0 | 0 | 0.971 | 1 | 0 | 0 | 0 |
| Snap | local_lbfgs | 1 | 0.417 | 0 | 0 | 0 | 0 | 0.417 | 0 | 0 | 0 | 0 |
| Snap | local_lbfgs | 2 | 0.178 | 0 | 0 | 0 | 0 | 0.462 | 1 | 0 | 0 | 0 |
| Snap | local_lbfgs | 3 | 0.0467 | 1 | 0 | 0 | 0 | 0.0467 | 1 | 0 | 0 | 0 |
| Snap | local_lbfgs | 4 | 0.904 | 0 | 0 | 0 | 0 | 0.904 | 0 | 0 | 0 | 0 |
| Other | rrt_blind_greedy_fix | 0 | 40.7 | 0 | 0 | 0 | 0 | 40.7 | 0 | 0 | 0 | 0 |
| Other | rrt_blind_greedy_fix | 1 | 5.35e-07 | 1 | 0 | 0 | 0 | 5.35e-07 | 1 | 0 | 0 | 0 |
| Other | rrt_blind_greedy_fix | 2 | 32.8 | 0 | 0 | 0 | 0 | 32.8 | 0 | 0 | 0 | 0 |
| Other | rrt_blind_greedy_fix | 3 | 6.55 | 0 | 0 | 0 | 0 | 6.55 | 0 | 0 | 0 | 0 |
| Other | rrt_blind_greedy_fix | 4 | 2.14 | 1 | 0 | 0 | 0 | 2.14 | 1 | 0 | 0 | 0 |
| Other | rrt_blind_greedy_loss_fix | 0 | 33.8 | 0 | 0 | 0 | 0 | 33.8 | 0 | 0 | 0 | 0 |
| Other | rrt_blind_greedy_loss_fix | 1 | 5.35e-07 | 1 | 0 | 0 | 0 | 5.35e-07 | 1 | 0 | 0 | 0 |
| Other | rrt_blind_greedy_loss_fix | 2 | 32.8 | 0 | 0 | 0 | 0 | 32.8 | 0 | 0 | 0 | 0 |
| Other | rrt_blind_greedy_loss_fix | 3 | 6.55 | 0 | 0 | 0 | 0 | 6.55 | 0 | 0 | 0 | 0 |
| Other | rrt_blind_greedy_loss_fix | 4 | 36.4 | 0 | 0 | 0 | 0 | 36.4 | 0 | 0 | 0 | 0 |
| Other | rrt_blind_lbfgs_fix | 0 | 37.2 | 0 | 0 | 0 | 0 | 37.2 | 0 | 0 | 0 | 0 |
| Other | rrt_blind_lbfgs_fix | 1 | 0.0425 | 1 | 0 | 0 | 0 | 0.0329 | 1 | 0 | 0 | 0 |
| Other | rrt_blind_lbfgs_fix | 2 | 0.036 | 1 | 0 | 0 | 0 | 0.036 | 1 | 0 | 0 | 0 |
| Other | rrt_blind_lbfgs_fix | 3 | 0.0236 | 1 | 0 | 0 | 0 | 0.0236 | 1 | 0 | 0 | 0 |
| Other | rrt_blind_lbfgs_fix | 4 | 2.13 | 1 | 0 | 0 | 0.233 | 2.15 | 1 | 0 | 0 | 0 |
| Other | rrt_blind_lbfgs_loss_fix | 0 | 30.9 | 0 | 0 | 0 | 2.47 | 31.7 | 0 | 0 | 0 | 0 |
| Other | rrt_blind_lbfgs_loss_fix | 1 | 0.0425 | 1 | 0 | 0 | 0 | 0.0329 | 1 | 0 | 0 | 0 |
| Other | rrt_blind_lbfgs_loss_fix | 2 | 0.036 | 1 | 0 | 0 | 0 | 0.036 | 1 | 0 | 0 | 0 |
| Other | rrt_blind_lbfgs_loss_fix | 3 | 0.0236 | 1 | 0 | 0 | 0 | 0.0236 | 1 | 0 | 0 | 0 |
| Other | rrt_blind_lbfgs_loss_fix | 4 | 34.9 | 0 | 0 | 0 | 0 | 34.9 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_greedy_fix | 0 | 54 | 0 | 0 | 0 | 0 | 54 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_greedy_fix | 1 | 48.5 | 0 | 0 | 0 | 0 | 48.5 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_greedy_fix | 2 | 40 | 0 | 0 | 0 | 0 | 40 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_greedy_fix | 3 | 37.6 | 0 | 0 | 0 | 0 | 37.6 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_greedy_fix | 4 | 42 | 0 | 0 | 0 | 0 | 42 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_greedy_loss_fix | 0 | 41.6 | 0 | 0 | 0 | 0 | 41.6 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_greedy_loss_fix | 1 | 37.2 | 0 | 0 | 0 | 0 | 37.2 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_greedy_loss_fix | 2 | 38.5 | 0 | 0 | 0 | 0 | 38.5 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_greedy_loss_fix | 3 | 33.5 | 0 | 0 | 0 | 0 | 33.5 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_greedy_loss_fix | 4 | 40.4 | 0 | 0 | 0 | 0 | 40.4 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_lbfgs_fix | 0 | 30.9 | 0 | 0 | 0 | 2.47 | 32.3 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_lbfgs_fix | 1 | 36.3 | 0 | 0 | 0 | 0 | 36.3 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_lbfgs_fix | 2 | 36.9 | 0 | 0 | 0 | 0 | 36.9 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_lbfgs_fix | 3 | 36.5 | 0 | 0 | 0 | 0 | 36.5 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_lbfgs_fix | 4 | 37.1 | 0 | 0 | 0 | 0 | 37.1 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_lbfgs_loss_fix | 0 | 30.9 | 0 | 0 | 0 | 2.47 | 32 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_lbfgs_loss_fix | 1 | 30.9 | 0 | 0 | 0 | 2.47 | 32.6 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_lbfgs_loss_fix | 2 | 30.9 | 0 | 0 | 0 | 2.47 | 32.6 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_lbfgs_loss_fix | 3 | 30.9 | 0 | 0 | 0 | 2.47 | 31.8 | 0 | 0 | 0 | 0 |
| Other | kpiece_blind_lbfgs_loss_fix | 4 | 30.9 | 0 | 0 | 0 | 2.47 | 31.8 | 0 | 0 | 0 | 0 |

## Coverage: first extend reaching the target peg sides / the exact target descriptor (per seed)

| rule | selection | first sides (s0..s4) | first BA (s0..s4) | found BA | mean wall [s] | mean coarse steps |
|---|---|---|---|---|---|---|
| rrt_blind | full | 30 11 10 67 47 | — 364 433 337 — | 3/5 | 2.17e+03 | 8.66e+03 |
| rrt_aware | full | 72 42 7 56 28 | — 1200 876 — 387 | 3/5 | 1.74e+03 | 8.11e+03 |
| rrt_aware | sides | 30 11 10 67 47 | 120 559 172 697 1287 | 5/5 | 1.87e+03 | 8.64e+03 |
| kpiece_blind | full | 156 426 130 441 292 | — — — — 1224 | 1/5 | 492 | 9.62e+03 |
| kpiece_aware | full | 310 310 152 136 227 | — — — 769 — | 1/5 | 419 | 8.73e+03 |
| kpiece_aware | sides | 156 426 130 441 292 | — — — — — | 0/5 | 439 | 9.55e+03 |

## Margin (step 1)

- Start state of Snap seed 4 (nv 31): smallest eigenvalues of G_x / (EI/dL^3) ['2.05e-06', '8.07e-06', '1.9e-05', '3.4e-05', '5.31e-05', '7.56e-05']. The lowest mode is 100 % edge twist angles and 0.00251 % node positions, peaked at edges [14, 15, 13, 16, 12]: the rod's lowest torsional mode.
- Along the motion (100 steps, snap at step(s) [76]) the lowest mode keeps overlap >= 0.999 with it and lambda_min(G_x) stays within [1.73e-06, 2.05e-06]: kappa_min of every motion is this twist mode.
- The Schur complement of G_x on the node positions (twist condensed out) carries the fold: on a walk of 56 substeps into the snap, its lambda_min falls from 0.000381 to 7.75e-05 at s = 75.917 and is 0.000322 after the snap (s = 75.933), while lambda_min(G_x) at the same substeps is 1.67e-06 and 2.03e-06 (paper_data/margin_fold_walk_Snap_s4.dat).
- Proposal: margin = lambda_min of that Schur complement (equivalently, the generalized eigenproblem of G_x with the twist DOFs scaled by a length). At committed control steps it is coarse (the fold is crossed inside a step's continuation substeps), so a kappa_min rule would also need the minimum over the substeps, or backward tracking of the mode from a detected snap. B7 is not rerun until confirmed.

## Hypotheses

**H1 (structure).** Runs whose final peg sides equal those their initialization ends on: Same local_greedy 5/5, Same local_lbfgs 5/5, Same aimed 5/5, Same local_greedy_wsr 5/5, Same local_lbfgs_wsr 5/5, Other local_greedy 5/5, Other local_lbfgs 5/5, Other aimed 5/5, Other local_greedy_wsr 5/5, Other local_lbfgs_wsr 5/5, Snap local_greedy 5/5, Snap local_lbfgs 5/5, Snap aimed 5/5, Snap local_greedy_wsr 5/5, Snap local_lbfgs_wsr 5/5.
Random task-independent initializations from the clear start: {'failed': 45, 'bb': 138, 'ba': 14, 'ab': 3} (of 200).

**H2 (necessity).** Robustly solved by the local methods: local_greedy on Other 0/5, local_lbfgs on Other 0/5, local_greedy_wsr on Other 0/5, local_lbfgs_wsr on Other 0/5, local_greedy on Snap 5/5, local_lbfgs on Snap 2/5, local_greedy_wsr on Snap 4/5, local_lbfgs_wsr on Snap 3/5.

**H3 (sufficiency).** Robustly solved on Other after the global stage: rrt_blind+greedy (loss_only, fixed, full) 1/5; rrt_blind+lbfgs (loss_only, fixed, full) 3/5; kpiece_blind+greedy (loss_only, fixed, full) 0/5; kpiece_blind+lbfgs (loss_only, fixed, full) 0/5; kpiece_aware+greedy (loss_only, fixed, full) 0/5; kpiece_aware+lbfgs (loss_only, fixed, full) 0/5; rrt_aware+greedy (loss_only, fixed, sides) 3/5; rrt_aware+lbfgs (loss_only, fixed, sides) 4/5; kpiece_aware+greedy (loss_only, fixed, sides) 0/5; kpiece_aware+lbfgs (loss_only, fixed, sides) 0/5; rrt_blind+greedy (sides_first, fixed, full) 2/5; rrt_blind+lbfgs (sides_first, fixed, full) 4/5; kpiece_blind+greedy (sides_first, fixed, full) 0/5; kpiece_blind+lbfgs (sides_first, fixed, full) 0/5; kpiece_aware+greedy (sides_first, fixed, full) 0/5; kpiece_aware+lbfgs (sides_first, fixed, full) 0/5; rrt_aware+greedy (sides_first, fixed, sides) 3/5; rrt_aware+lbfgs (sides_first, fixed, sides) 4/5; kpiece_aware+greedy (sides_first, fixed, sides) 0/5; kpiece_aware+lbfgs (sides_first, fixed, sides) 0/5; rrt_blind+greedy (loss_only, fixed_reject, full) 1/5; rrt_blind+lbfgs (loss_only, fixed_reject, full) 3/5; kpiece_blind+greedy (loss_only, fixed_reject, full) 0/5; kpiece_blind+lbfgs (loss_only, fixed_reject, full) 0/5; rrt_blind+greedy (sides_first, fixed_reject, full) 2/5; rrt_blind+lbfgs (sides_first, fixed_reject, full) 4/5; kpiece_blind+greedy (sides_first, fixed_reject, full) 0/5; kpiece_blind+lbfgs (sides_first, fixed_reject, full) 0/5; rrt_blind+greedy (loss_only, old, full) 3/5; rrt_blind+lbfgs (loss_only, old, full) 3/5; rrt_aware+greedy (loss_only, old, full) 1/5; rrt_aware+lbfgs (loss_only, old, full) 0/5; kpiece_blind+greedy (loss_only, old, full) 0/5; kpiece_blind+lbfgs (loss_only, old, full) 0/5; kpiece_aware+greedy (loss_only, old, full) 0/5; kpiece_aware+lbfgs (loss_only, old, full) 0/5; rrt_blind+greedy (sides_first, old, full) 4/5; rrt_blind+lbfgs (sides_first, old, full) 4/5; rrt_aware+greedy (sides_first, old, full) 2/5; rrt_aware+lbfgs (sides_first, old, full) 1/5; kpiece_blind+greedy (sides_first, old, full) 0/5; kpiece_blind+lbfgs (sides_first, old, full) 0/5; kpiece_aware+greedy (sides_first, old, full) 1/5; kpiece_aware+lbfgs (sides_first, old, full) 0/5; rrt_blind+greedy (descriptor_first, sidesfreeze_reject, full) 4/5; rrt_blind+lbfgs (descriptor_first, sidesfreeze_reject, full) 4/5; rrt_aware+greedy (descriptor_first, sidesfreeze_reject, sides) 3/5; rrt_aware+lbfgs (descriptor_first, sidesfreeze_reject, sides) 3/5; rrt_blind+greedy (loss_only, sidesfreeze_reject, full) 1/5; rrt_blind+lbfgs (loss_only, sidesfreeze_reject, full) 3/5; rrt_aware+greedy (loss_only, sidesfreeze_reject, sides) 3/5; rrt_aware+lbfgs (loss_only, sidesfreeze_reject, sides) 4/5; rrt_blind+greedy (sides_first, sidesfreeze_reject, full) 2/5; rrt_blind+lbfgs (sides_first, sidesfreeze_reject, full) 4/5; rrt_aware+greedy (sides_first, sidesfreeze_reject, sides) 3/5; rrt_aware+lbfgs (sides_first, sidesfreeze_reject, sides) 4/5.
On Other, pooled over every variant: chosen candidate with the target descriptor -> robust solved 44/48; without it -> 47/232.
Roadmaps reaching the target descriptor: rrt_blind (full) 3/5, rrt_aware (full) 3/5, rrt_aware (sides) 5/5, kpiece_blind (full) 1/5, kpiece_aware (full) 1/5, kpiece_aware (sides) 0/5.
