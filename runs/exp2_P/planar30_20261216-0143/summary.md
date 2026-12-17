# Planar 30 cm path scenes: planar30_20261216-0143

Batch /home/sciarm20/neural-control/runs/exp2_P/planar30_20261216-0143, written 2026-12-16T01:49:15-08:00. Every run measured by rolling its commands out again with the pegs (scripts/exp2_P/planar30.py measure): contact = normal force above 2 % of the rod's weight; gripper–peg = smallest distance of the clamp-edge samples from the peg axis (buffer: < 2 r_p = 30 mm, collision layer: < 16 mm); L_near / L_coll with the config's weights whether or not they were trained on; time = training (or tracker) wall time.

## P1

| run | init RMS / max (mm) | RMS / max (mm) | contact A (λ) | contact B (λ) | F end A/B (N) | snaps | max abs y (mm) | max stretch (%) | max bend (%) | gripper–A/B center min (mm) | in buffer | L_near | L_coll | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| same target without the pegs | — | 0.001 / 0.001 | — | — | — | 0 | 0.000 | 0.001 | 2.0 | 150 / 89 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 4 |
| no-peg plan replayed with the pegs | — | 3.369 / 8.201 | 0.40–1.00 | 0.33–1.00 | 0.06 / 0.03 | 2 | 6.921 | 0.001 | 2.7 | 150 / 89 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | — |
| greedy (cap 0.01) | — | 0.919 / 4.530 | 0.43–1.00 | 0.33–1.00 | 0.06 / 0.05 | 0 | 0.000 | 0.001 | 2.6 | 151 / 95 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 103 |
| ours, hold init, s0 | 35.4 / 60.8 | 18.901 / 33.681 | 0.82–1.00 | 0.59–1.00 | 0.02 / 0.04 | 0 | 0.000 | 0.001 | 1.6 | 193 / 117 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 74 |
| ours, hold init, s1 | 35.4 / 60.8 | 18.801 / 33.692 | 0.81–1.00 | 0.59–1.00 | 0.02 / 0.04 | 0 | 0.000 | 0.001 | 1.6 | 193 / 117 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 70 |
| ours, hold init, s2 | 35.4 / 60.8 | 18.771 / 33.666 | 0.81–1.00 | 0.58–1.00 | 0.02 / 0.04 | 0 | 0.000 | 0.001 | 1.6 | 193 / 117 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 67 |
| ours, hold init, no planar penalty, s0 | 35.4 / 60.8 | 18.901 / 33.681 | 0.82–1.00 | 0.59–1.00 | 0.02 / 0.04 | 0 | 0.000 | 0.001 | 1.6 | 193 / 117 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 74 |
| ours, hold init, no planar penalty, s1 | 35.4 / 60.8 | 18.801 / 33.692 | 0.81–1.00 | 0.59–1.00 | 0.02 / 0.04 | 0 | 0.000 | 0.001 | 1.6 | 193 / 117 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 69 |
| ours, hold init, no planar penalty, s2 | 35.4 / 60.8 | 18.771 / 33.666 | 0.81–1.00 | 0.58–1.00 | 0.02 / 0.04 | 0 | 0.000 | 0.001 | 1.6 | 193 / 117 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 66 |

![P1](figures/P1_planar30.png)

## P2

| run | init RMS / max (mm) | RMS / max (mm) | contact A (λ) | contact B (λ) | F end A/B (N) | snaps | max abs y (mm) | max stretch (%) | max bend (%) | gripper–A/B center min (mm) | in buffer | L_near | L_coll | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ffb design (reachability only) | — | 0.018 / 0.095 | 0.76–1.00 | — | 0.17 / 0.00 | 0 | 0.000 | 0.032 | 3.2 | 60 / 34 | 0.00 / 0.00 | 0.00e+00 | 2.99e-21 | 4 |
| greedy (cap 0.01) | — | 39.825 / 65.736 | — | 0.39–1.00 | 0.00 / 0.00 | 0 | 0.000 | 0.001 | 2.0 | 75 / 16 | 0.00 / 0.67 | 2.70e-06 | 1.26e-04 | 2 |
| ours, thread init, s0 | 30.1 / 62.3 | 9.241 / 21.882 | 0.84–1.00 | — | 13.10 / 0.00 | 0 | 0.000 | 2.083 | 6.9 | 43 / 34 | 0.00 / 0.00 | 0.00e+00 | 3.02e-21 | 96 |
| ours, thread init, s1 | 30.1 / 62.3 | 9.160 / 19.074 | 0.86–1.00 | 0.70–0.88 | 13.38 / 0.00 | 0 | 0.000 | 2.324 | 7.0 | 43 / 23 | 0.00 / 0.17 | 6.67e-08 | 7.42e-12 | 102 |
| ours, thread init, s2 | 30.1 / 62.3 | 9.268 / 19.867 | 0.86–1.00 | 0.66–0.89 | 13.29 / 0.00 | 0 | 0.000 | 2.322 | 7.0 | 43 / 23 | 0.00 / 0.18 | 7.60e-08 | 1.59e-11 | 108 |
| ours, thread init, no planar penalty, s0 | 30.1 / 62.3 | 9.241 / 21.882 | 0.84–1.00 | — | 13.10 / 0.00 | 0 | 0.000 | 2.083 | 6.9 | 43 / 34 | 0.00 / 0.00 | 0.00e+00 | 3.02e-21 | 95 |
| ours, thread init, no buffer penalty, s0 | 30.1 / 62.3 | 9.121 / 21.380 | 0.84–1.00 | — | 14.60 / 0.00 | 0 | 0.000 | 2.309 | 6.9 | 43 / 33 | 0.00 / 0.00 | 0.00e+00 | 4.77e-21 | 101 |
| ours, thread init, no planar / buffer penalty, s0 | 30.1 / 62.3 | 9.121 / 21.380 | 0.84–1.00 | — | 14.60 / 0.00 | 0 | 0.000 | 2.309 | 6.9 | 43 / 33 | 0.00 / 0.00 | 0.00e+00 | 4.77e-21 | 100 |
| ours, hold init, s0 | 54.4 / 85.2 | 14.067 / 18.177 | 0.70–1.00 | — | 8.65 / 0.00 | 0 | 0.000 | 2.585 | 9.1 | 79 / 60 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 88 |

![P2](figures/P2_planar30.png)

Notes:

- greedy: the reference tracker on x, z, phi (path_tracking.track_reference); a step counts as held when no trial beats holding the pose, so its held-step count differs from the reference scripts' (which count only steps with every trial rejected); errors, trajectory and rejections agree.
- P1 reference numbers (analytic arc from the true m0): greedy with the pegs 0.92 / 4.5 mm; the no-peg plan replayed with the pegs 3.4 / 8.2 mm, 2 snaps.
- P2 ffb design: proof that the target is reachable; not an initialization of ours.
