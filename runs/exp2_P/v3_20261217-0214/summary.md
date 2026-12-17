# Planar 30 cm path scenes: v3_20261217-0214 (paper batch)

Batch /home/sciarm20/neural-control/runs/exp2_P/v3_20261217-0214, written 2026-12-17T03:29:40-08:00. Every run measured by rolling its commands out again with the pegs (scripts/exp2_P/planar30.py measure): contact = normal force above 2 % of the rod's weight; gripper–peg = smallest distance of the clamp-edge samples from the peg axis (buffer: < 2 r_p = 30 mm, collision layer: < 16 mm); L_near / L_coll with the config's weights whether or not they were trained on; time = training (or tracker) wall time. Snaps and slips under the config's newton.slip_* rule: a descent is a snap only if its energy drop exceeds 1e-3 mgL or the mid node jumps by more than 0.5 mm; below both it is a slip (accepted, counted); free nodes may leave the plane. Gripper in plane: the controlled end within |y| ≤ 1 mm and |θ|, |yaw| ≤ 0.001 rad at every step (train.max_gripper_out_of_plane; any excursion fails); training moves it in x, z, φ only (train.dofs), so it is 0 by construction. Rod max |y| is reported, not checked.

Experiment 2 of the paper (scripts/exp2_P/exp2_batch.py) on the planar30 scenes: protocol 250 rollouts, 20 infeasible trials, Adam lr 3e-05; solved = admissible, robust and RMS ≤ train.solve_rms; reached stop tolerance = stopped at train.stop_rms (or e_fit + stop_margin).

## P1

Experiment 2 on P1 (from the hold initialization): per method, over the seeds.

| method | runs | solved | robust | reached stop tolerance | median RMS / max (mm) | median rollouts | snap rejections | infeasible (simulated) | gripper collision rejected | smallest min eig J_ff | gripper in plane |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (state, L-BFGS) | 5 | 4 | 4 | 0 | 0.579 / 1.11 | 203 | 84 | 86 | 0 | 1.2e-06 | 5/5 |
| proxy, L-BFGS | 5 | 0 | 1 | 0 | 19.8 / 38.8 | 41 | 83 | 83 | 0 | 7.5e-08 | 5/5 |
| proxy, Adam | 5 | 0 | 0 | 0 | 18.4 / 33 | 76 | 100 | 100 | 0 | 9.6e-07 | 5/5 |
| state, Adam | 5 | 0 | 5 | 0 | 2.12 / 5.25 | 250 | 17 | 17 | 0 | 1.2e-05 | 5/5 |
| direct rates (deterministic: 1 run) | 1 | 1 | 1 | 0 | 0.462 / 1.13 | 250 | 18 | 18 | 0 | 4e-06 | 1/1 |
| end pose, 20 steps (deterministic: 1 run) | 1 | 0 | 1 | 0 | 31.1 / 54.8 | 46 | 20 | 20 | 0 | 3.9e-05 | 1/1 |
| end pose, 60 steps (deterministic: 1 run) | 1 | 0 | 0 | 0 | 22.3 / 42.8 | 73 | 20 | 20 | 0 | 1.2e-05 | 1/1 |
| greedy | 1 | 1 | — | — | 0.919 / 4.53 | 4 | 42 | 44 | — | 6.2e-06 | 1/1 |

Runs below each error line · median rollouts to the first hit:

| method | 3 mm | 1 mm | 0.3 mm | 0.1 mm | 0.05 mm |
|---|---|---|---|---|---|
| ours (state, L-BFGS) | 5/5 · 8 | 4/5 · 21 | 0/5 · — | 0/5 · — | 0/5 · — |
| proxy, L-BFGS | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| proxy, Adam | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| state, Adam | 5/5 · 84 | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| direct rates | 1/1 · 31 | 1/1 · 36 | 0/1 · — | 0/1 · — | 0/1 · — |
| end pose, 20 steps | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| end pose, 60 steps | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |

H1, directional derivatives against central differences (4 directions):

| seed | at | state median rel. err | state max | proxy median rel. err | sign errors state / proxy | proxy vs state per rate, before / after the first contact |
|---|---|---|---|---|---|---|
| 0 | init | 1.5e-09 | 2.1e-09 | 1.5e-09 | 0 / 0 | 1.9e-14 / 1.6e-14 (step 100) |
| 0 | ours' motion | 2.6e-08 | 1.1e-07 | 1.3 | 0 / 1 | 2.8 / 0.4 (step 89) |
| 1 | init | 3.1e-10 | 1.4e-09 | 3.1e-10 | 0 / 0 | 1.9e-14 / 1.6e-14 (step 100) |
| 1 | ours' motion | 1.3e-08 | 3.3e-08 | 0.73 | 0 / 0 | 0.74 / 0.23 (step 88) |
| 2 | init | 6.2e-10 | 7.1e-09 | 6.2e-10 | 0 / 0 | 1.9e-14 / 1.6e-14 (step 100) |
| 2 | ours' motion | 0.0053 | 0.0087 | 5.1e+02 | 0 / 3 | 2.9e+02 / 1.1e+02 (step 71) |
| 3 | init | 7.6e-10 | 3.4e-08 | 7.6e-10 | 0 / 0 | 1.9e-14 / 1.6e-14 (step 100) |
| 3 | ours' motion | 2.8e-07 | 5e-07 | 3.6 | 0 / 2 | 7.1 / 0.37 (step 89) |
| 4 | init | 2.5e-10 | 5.9e-10 | 2.5e-10 | 0 / 0 | 1.9e-14 / 1.6e-14 (step 100) |
| 4 | ours' motion | 0.012 | 0.024 | 1.2e+03 | 0 / 0 | 4.5e+02 / 3.4e+02 (step 89) |

![P1 convergence](figures/P1_paper_convergence.png)

![P1 error](figures/P1_paper_error.png)

Every run:

Tracking, contact, keepout:

| run | init RMS / max (mm) | RMS / max (mm) | contact A (λ) | contact B (λ) | F end A/B (N) | snaps | gripper–A/B center min (mm) | in buffer | L_near | L_coll | updates / rollouts / failed | box: projected / rejected | gripper collision rejected | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| same target without the pegs | — | 0.001 / 0.001 | — | — | — | 0 | 150 / 89 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | — | — | — | 4 |
| no-peg plan replayed with the pegs | — | 3.369 / 8.201 | 0.40–1.00 | 0.33–1.00 | 0.06 / 0.03 | 1 | 150 / 89 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | — | — | — | — |
| greedy (cap 0.01) | — | 0.919 / 4.530 | 0.43–1.00 | 0.33–1.00 | 0.06 / 0.05 | 0 | 151 / 95 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | — | — | — | 110 |
| ours (state, L-BFGS), s0 | 35.4 / 60.8 | 0.578 / 1.050 | 0.45–1.00 | 0.46–1.00 | 0.06 / 0.06 | 0 | 143 / 92 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 141 / 250 / 12 | 104 / 0 | 0 | 626 |
| ours (state, L-BFGS), s1 | 35.4 / 60.8 | 0.604 / 1.184 | 0.45–1.00 | 0.46–1.00 | 0.06 / 0.06 | 0 | 144 / 92 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 89 / 161 / 20 | 21 / 0 | 0 | 414 |
| ours (state, L-BFGS), s2 | 35.4 / 60.8 | 2.366 / 6.706 | 0.43–1.00 | 0.36–1.00 | 0.06 / 0.04 | 0 | 162 / 98 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 3 / 32 / 20 | 0 / 0 | 0 | 122 |
| ours (state, L-BFGS), s3 | 35.4 / 60.8 | 0.579 / 1.063 | 0.45–1.00 | 0.45–1.00 | 0.06 / 0.06 | 0 | 144 / 92 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 107 / 203 / 20 | 70 / 0 | 0 | 547 |
| ours (state, L-BFGS), s4 | 35.4 / 60.8 | 0.575 / 1.111 | 0.45–1.00 | 0.46–1.00 | 0.06 / 0.06 | 0 | 143 / 92 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 140 / 250 / 14 | 173 / 0 | 0 | 639 |
| proxy, L-BFGS, s0 | 35.4 / 60.8 | 19.831 / 38.788 | 0.48–1.00 | 0.38–1.00 | 0.04 / 0.04 | 0 | 177 / 102 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 2 / 81 / 17 | 0 / 0 | 0 | 310 |
| proxy, L-BFGS, s1 | 35.4 / 60.8 | 8.573 / 17.292 | 0.29–1.00 | 0.23–1.00 | 0.05 / 0.01 | 0 | 152 / 102 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 6 / 58 / 20 | 0 / 0 | 0 | 206 |
| proxy, L-BFGS, s2 | 35.4 / 60.8 | 26.115 / 40.555 | 0.25–1.00 | 0.20–1.00 | 0.07 / 0.06 | 0 | 138 / 62 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 1 / 41 / 16 | 0 / 0 | 0 | 199 |
| proxy, L-BFGS, s3 | 35.4 / 60.8 | 17.024 / 34.519 | 0.47–1.00 | 0.36–1.00 | 0.04 / 0.04 | 0 | 177 / 105 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 2 / 34 / 20 | 1 / 0 | 0 | 103 |
| proxy, L-BFGS, s4 | 35.4 / 60.8 | 19.873 / 38.957 | 0.48–1.00 | 0.37–1.00 | 0.04 / 0.04 | 0 | 177 / 102 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 1 / 41 / 10 | 0 / 0 | 0 | 153 |
| proxy, Adam, s0 | 35.4 / 60.8 | 16.886 / 32.542 | 0.46–1.00 | 0.36–1.00 | 0.04 / 0.04 | 0 | 182 / 103 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 57 / 78 / 20 | 0 / 0 | 0 | 205 |
| proxy, Adam, s1 | 35.4 / 60.8 | 18.041 / 34.475 | 0.45–1.00 | 0.36–1.00 | 0.05 / 0.04 | 0 | 180 / 101 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 46 / 67 / 20 | 0 / 0 | 0 | 169 |
| proxy, Adam, s2 | 35.4 / 60.8 | 18.353 / 32.967 | 0.42–1.00 | 0.34–1.00 | 0.05 / 0.04 | 0 | 179 / 99 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 50 / 71 / 20 | 0 / 0 | 0 | 185 |
| proxy, Adam, s3 | 35.4 / 60.8 | 18.516 / 34.439 | 0.42–1.00 | 0.33–1.00 | 0.04 / 0.04 | 0 | 181 / 101 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 55 / 76 / 20 | 0 / 0 | 0 | 200 |
| proxy, Adam, s4 | 35.4 / 60.8 | 18.663 / 31.027 | 0.39–1.00 | 0.31–1.00 | 0.05 / 0.04 | 0 | 176 / 96 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 57 / 78 / 20 | 0 / 0 | 0 | 211 |
| state, Adam, s0 | 35.4 / 60.8 | 2.086 / 5.245 | 0.42–1.00 | 0.35–1.00 | 0.06 / 0.04 | 0 | 167 / 96 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 244 / 250 / 5 | 0 / 0 | 0 | 623 |
| state, Adam, s1 | 35.4 / 60.8 | 2.120 / 5.224 | 0.42–1.00 | 0.35–1.00 | 0.06 / 0.04 | 0 | 168 / 96 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 249 / 250 / 0 | 0 / 0 | 0 | 621 |
| state, Adam, s2 | 35.4 / 60.8 | 2.179 / 5.543 | 0.41–1.00 | 0.35–1.00 | 0.06 / 0.04 | 0 | 167 / 96 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 241 / 250 / 8 | 0 / 0 | 0 | 630 |
| state, Adam, s3 | 35.4 / 60.8 | 2.183 / 5.686 | 0.41–1.00 | 0.35–1.00 | 0.06 / 0.04 | 0 | 168 / 96 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 249 / 250 / 0 | 0 / 0 | 0 | 603 |
| state, Adam, s4 | 35.4 / 60.8 | 1.996 / 5.081 | 0.41–1.00 | 0.35–1.00 | 0.06 / 0.04 | 0 | 167 / 96 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 245 / 250 / 4 | 0 / 0 | 0 | 642 |
| direct rates, s0 | 35.4 / 60.8 | 0.462 / 1.132 | 0.44–1.00 | 0.35–1.00 | 0.07 / 0.06 | 0 | 151 / 91 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | — | 0 / 0 | 0 | 659 |
| end pose, 20 steps, s0 | 35.4 / 60.8 | 31.092 / 54.834 | 0.93–1.00 | 0.93–0.95 | 0.08 / 0.00 | 0 | 92 / 103 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | — | 0 / 0 | 0 | 99 |
| end pose, 60 steps, s0 | 35.4 / 60.8 | 22.285 / 42.758 | 0.76–1.00 | 0.76–0.84 | 0.05 / 0.00 | 0 | 49 / 107 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | — | 12 / 0 | 0 | 202 |

Slips, penetration, stretch, planarity:

| run | slips | slip max ΔE (J) [/ mgL] | slip max mid jump (mm) | max penetration (mm) | max stretch (%) | L_pen | L_stretch | min eig J_ff (step) | L_stab | max bend (%) | rod max abs y (mm) | gripper max abs y (mm) | gripper max abs θ / yaw (rad) | gripper in plane (≤ 1 mm, 0.001 rad) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| same target without the pegs | 0 | — | — | 0.000 | 0.001 | 0.00e+00 | 0.00e+00 | 5.9e-05 (200) | 0.00e+00 | 2.0 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| no-peg plan replayed with the pegs | 1 | 2.7e-07 [8.2e-05] | 0.458 | 0.041 | 0.001 | 0.00e+00 | 0.00e+00 | 1.2e-06 (117) | 6.31e-07 | 2.7 | 6.9e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| greedy (cap 0.01) | 0 | — | — | 0.041 | 0.001 | 0.00e+00 | 0.00e+00 | 6.2e-06 (186) | 0.00e+00 | 2.6 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| ours (state, L-BFGS), s0 | 0 | — | — | 0.043 | 0.001 | 0.00e+00 | 0.00e+00 | 4.1e-06 (200) | 0.00e+00 | 2.7 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| ours (state, L-BFGS), s1 | 0 | — | — | 0.044 | 0.001 | 0.00e+00 | 0.00e+00 | 4.6e-06 (200) | 0.00e+00 | 2.7 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| ours (state, L-BFGS), s2 | 3 | 1.8e-07 [5.5e-05] | 0.439 | 0.033 | 0.001 | 0.00e+00 | 0.00e+00 | 1.2e-06 (150) | 8.20e-07 | 2.5 | 6.6e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| ours (state, L-BFGS), s3 | 0 | — | — | 0.043 | 0.001 | 0.00e+00 | 0.00e+00 | 4.3e-06 (200) | 0.00e+00 | 2.7 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| ours (state, L-BFGS), s4 | 0 | — | — | 0.044 | 0.001 | 0.00e+00 | 0.00e+00 | 4e-06 (200) | 1.19e-12 | 2.7 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, L-BFGS, s0 | 2 | 1.7e-07 [5.1e-05] | 0.467 | 0.029 | 0.001 | 0.00e+00 | 0.00e+00 | 1.1e-06 (113) | 2.68e-07 | 2.1 | 3.3e+01 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, L-BFGS, s1 | 2 | 2.9e-07 [8.6e-05] | 0.424 | 0.031 | 0.001 | 0.00e+00 | 0.00e+00 | 2e-06 (80) | 1.46e-07 | 2.5 | 1.3e+01 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, L-BFGS, s2 | 1 | 8.4e-07 [2.5e-04] | 0.240 | 0.050 | 0.001 | 0.00e+00 | 0.00e+00 | 1.8e-06 (57) | 1.56e-07 | 2.9 | 3.7e+01 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, L-BFGS, s3 | 2 | 1.3e-07 [4.0e-05] | 0.495 | 0.030 | 0.001 | 0.00e+00 | 0.00e+00 | 7.5e-08 (113) | 4.81e-07 | 2.1 | 2.8e+01 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, L-BFGS, s4 | 2 | 1.6e-07 [5.0e-05] | 0.493 | 0.029 | 0.001 | 0.00e+00 | 0.00e+00 | 9.1e-07 (112) | 2.98e-07 | 2.1 | 3.3e+01 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, Adam, s0 | 1 | 1.8e-07 [5.4e-05] | 0.477 | 0.028 | 0.001 | 0.00e+00 | 0.00e+00 | 7.3e-06 (112) | 0.00e+00 | 2.2 | 2.8e+01 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, Adam, s1 | 1 | 2.3e-07 [6.8e-05] | 0.380 | 0.029 | 0.001 | 0.00e+00 | 0.00e+00 | 1e-05 (108) | 0.00e+00 | 2.2 | 3.1e+01 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, Adam, s2 | 1 | 2.6e-07 [7.8e-05] | 0.373 | 0.030 | 0.001 | 0.00e+00 | 0.00e+00 | 9.6e-07 (102) | 2.89e-07 | 2.3 | 3.0e+01 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, Adam, s3 | 1 | 2.3e-07 [6.9e-05] | 0.321 | 0.029 | 0.001 | 0.00e+00 | 0.00e+00 | 4e-06 (102) | 2.87e-11 | 2.2 | 3.0e+01 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, Adam, s4 | 2 | 2.9e-07 [8.7e-05] | 0.357 | 0.031 | 0.001 | 0.00e+00 | 0.00e+00 | 5.7e-06 (94) | 0.00e+00 | 2.4 | 3.0e+01 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| state, Adam, s0 | 0 | — | — | 0.036 | 0.001 | 0.00e+00 | 0.00e+00 | 1.6e-05 (134) | 0.00e+00 | 2.6 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| state, Adam, s1 | 0 | — | — | 0.036 | 0.001 | 0.00e+00 | 0.00e+00 | 1.2e-05 (134) | 0.00e+00 | 2.6 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| state, Adam, s2 | 0 | — | — | 0.035 | 0.001 | 0.00e+00 | 0.00e+00 | 2.4e-05 (134) | 0.00e+00 | 2.6 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| state, Adam, s3 | 0 | — | — | 0.035 | 0.001 | 0.00e+00 | 0.00e+00 | 1.4e-05 (134) | 0.00e+00 | 2.5 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| state, Adam, s4 | 0 | — | — | 0.036 | 0.001 | 0.00e+00 | 0.00e+00 | 2.2e-05 (135) | 0.00e+00 | 2.6 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| direct rates, s0 | 0 | — | — | 0.047 | 0.001 | 0.00e+00 | 0.00e+00 | 4e-06 (197) | 1.63e-13 | 2.7 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| end pose, 20 steps, s0 | 0 | — | — | 0.055 | 0.003 | 0.00e+00 | 0.00e+00 | 3.9e-05 (200) | 0.00e+00 | 3.7 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| end pose, 60 steps, s0 | 1 | 2.5e-06 [7.5e-04] | 0.220 | 0.052 | 0.007 | 0.00e+00 | 0.00e+00 | 1.2e-05 (194) | 0.00e+00 | 4.0 | 2.8e+01 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |

Gripper (box: train.workspace, φ ≤ 1.5; ours clips its commands to it):

| run | end x / z (mm) | end φ (rad) | φ range (rad) | φ at the bound (1.5) | final clipped steps |
|---|---|---|---|---|---|
| same target without the pegs | 157.6 / -24.3 | 0.958 | 0.958 – 1.199 | no | — |
| no-peg plan replayed with the pegs | 157.6 / -24.3 | 0.958 | 0.958 – 1.199 | no | — |
| greedy (cap 0.01) | 168.7 / -22.6 | 1.184 | 1.062 – 1.199 | no | — |
| ours (state, L-BFGS), s0 | 153.3 / -19.9 | 1.472 | 1.206 – 1.500 | yes | phi 86 |
| ours (state, L-BFGS), s1 | 153.4 / -19.6 | 1.480 | 1.205 – 1.500 | yes | phi 57 |
| ours (state, L-BFGS), s2 | 168.2 / -18.9 | 1.032 | 1.032 – 1.199 | no | 0 |
| ours (state, L-BFGS), s3 | 153.6 / -19.8 | 1.469 | 1.206 – 1.500 | yes | phi 86 |
| ours (state, L-BFGS), s4 | 152.1 / -19.3 | 1.500 | 1.205 – 1.500 | yes | phi 119 |
| proxy, L-BFGS, s0 | 184.1 / -24.6 | 1.118 | 1.118 – 1.200 | no | 0 |
| proxy, L-BFGS, s1 | 157.5 / -8.7 | 0.872 | 0.872 – 1.199 | no | 0 |
| proxy, L-BFGS, s2 | 147.2 / -49.9 | 1.034 | 1.034 – 1.199 | no | 0 |
| proxy, L-BFGS, s3 | 183.4 / -20.5 | 1.100 | 1.100 – 1.200 | no | 0 |
| proxy, L-BFGS, s4 | 184.0 / -24.7 | 1.118 | 1.118 – 1.200 | no | 0 |
| proxy, Adam, s0 | 191.3 / -28.0 | 0.905 | 0.905 – 1.199 | no | 0 |
| proxy, Adam, s1 | 189.7 / -30.2 | 0.896 | 0.896 – 1.199 | no | 0 |
| proxy, Adam, s2 | 188.4 / -31.5 | 0.882 | 0.882 – 1.198 | no | 0 |
| proxy, Adam, s3 | 189.9 / -30.0 | 0.895 | 0.895 – 1.198 | no | 0 |
| proxy, Adam, s4 | 186.3 / -33.4 | 0.857 | 0.857 – 1.198 | no | 0 |
| state, Adam, s0 | 177.2 / -27.4 | 0.734 | 0.734 – 1.198 | no | 0 |
| state, Adam, s1 | 177.9 / -28.1 | 0.729 | 0.729 – 1.198 | no | 0 |
| state, Adam, s2 | 177.2 / -27.1 | 0.722 | 0.722 – 1.198 | no | 0 |
| state, Adam, s3 | 178.0 / -27.5 | 0.742 | 0.742 – 1.198 | no | 0 |
| state, Adam, s4 | 176.8 / -27.4 | 0.728 | 0.728 – 1.198 | no | 0 |
| direct rates, s0 | 166.6 / -27.0 | 1.198 | 1.198 – 1.200 | no | 0 |
| end pose, 20 steps, s0 | 93.9 / -7.9 | 0.574 | 0.574 – 1.200 | no | 0 |
| end pose, 60 steps, s0 | 14.0 / 1.6 | 1.500 | 1.200 – 1.500 | yes | phi 8 |

Why training stopped:

- ours (state, L-BFGS), s0: rollout budget (250) used; admissible True, robust True, solved True
- ours (state, L-BFGS), s1: 20 failed rollouts (last: snap at step 198 (descent)); admissible True, robust True, solved True
- ours (state, L-BFGS), s2: 20 failed rollouts (last: snap at step 127 (descent)); admissible True, robust False, solved False
- ours (state, L-BFGS), s3: 20 failed rollouts (last: snap at step 194 (descent)); admissible True, robust True, solved True
- ours (state, L-BFGS), s4: rollout budget (250) used; admissible True, robust True, solved True
- proxy, L-BFGS, s0: line search found no admissible decrease; admissible True, robust False, solved False
- proxy, L-BFGS, s1: 20 failed rollouts (last: snap at step 80 (descent)); admissible True, robust False, solved False
- proxy, L-BFGS, s2: line search found no admissible decrease; admissible True, robust False, solved False
- proxy, L-BFGS, s3: 20 failed rollouts (last: snap at step 105 (descent)); admissible True, robust False, solved False
- proxy, L-BFGS, s4: line search found no admissible decrease; admissible True, robust True, solved False
- proxy, Adam, s0: 20 failed rollouts (last: snap at step 111 (descent)); admissible True, robust False, solved False
- proxy, Adam, s1: 20 failed rollouts (last: snap at step 107 (descent)); admissible True, robust False, solved False
- proxy, Adam, s2: 20 failed rollouts (last: snap at step 99 (descent)); admissible True, robust False, solved False
- proxy, Adam, s3: 20 failed rollouts (last: snap at step 101 (descent)); admissible True, robust False, solved False
- proxy, Adam, s4: 20 failed rollouts (last: snap at step 92 (descent)); admissible True, robust False, solved False
- state, Adam, s0: rollout budget (250) used; admissible True, robust True, solved False
- state, Adam, s1: rollout budget (250) used; admissible True, robust True, solved False
- state, Adam, s2: rollout budget (250) used; admissible True, robust True, solved False
- state, Adam, s3: rollout budget (250) used; admissible True, robust True, solved False
- state, Adam, s4: rollout budget (250) used; admissible True, robust True, solved False

![P1](figures/P1_planar30.png)

![P1 front](figures/P1_front.png) ![P1 y](figures/P1_y.png)

### Slips at nv = 31 and nv = 61 (P1 no-peg plan replayed; greedy)

| P1 run | nv | RMS / max (mm) | snaps | slips | slip max ΔE (J) [/ mgL] | slip max mid jump (mm) | rod max abs y (mm) | held steps | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| no-peg plan replayed | 31 | 3.369 / 8.201 | 1 | 1 | 2.7e-07 [8.2e-05] | 0.458 | 6.9e+00 | — | — |
| no-peg plan replayed | 61 | 7.101 / 16.496 | 0 | 1 | 5.3e-07 [1.6e-04] | 0.230 | 1.6e+01 | — | — |
| greedy | 31 | 0.919 / 4.530 | 0 | 0 | — | — | 0.0e+00 | 15 | 110 |
| greedy | 61 | 0.890 / 3.996 | 0 | 0 | — | — | 0.0e+00 | 14 | 134 |

nv = 61 halves the node spacing (5 mm against the 15 mm peg radius): slips that are the polygonal rod hopping a vertex over a peg get fewer and smaller; a descent that starts an out-of-plane instability is a snap at either resolution (the plane condition).

## P2

Experiment 2 on P2 (from the thread initialization): per method, over the seeds.

| method | runs | solved | robust | reached stop tolerance | median RMS / max (mm) | median rollouts | snap rejections | infeasible (simulated) | gripper collision rejected | smallest min eig J_ff | gripper in plane |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours (state, L-BFGS) | 5 | 5 | 5 | 0 | 0.42 / 0.827 | 250 | 1 | 27 | 49 | 5.5e-05 | 5/5 |
| proxy, L-BFGS | 5 | 0 | 5 | 0 | 9.69 / 21 | 250 | 0 | 17 | 11 | 5.6e-05 | 5/5 |
| proxy, Adam | 5 | 0 | 5 | 0 | 11 / 26.8 | 250 | 0 | 0 | 0 | 5.6e-05 | 5/5 |
| state, Adam | 5 | 0 | 5 | 0 | 10.3 / 22 | 250 | 0 | 0 | 0 | 5.7e-05 | 5/5 |
| direct rates (deterministic: 1 run) | 1 | 1 | 1 | 0 | 0.213 / 2.07 | 250 | 0 | 0 | 0 | 5.6e-05 | 1/1 |
| end pose, 20 steps (deterministic: 1 run) | 1 | 0 | 1 | 0 | 30.1 / 62.3 | 250 | 0 | 0 | 0 | 5.6e-05 | 1/1 |
| end pose, 60 steps (deterministic: 1 run) | 1 | 0 | 1 | 0 | 30.1 / 62.3 | 250 | 0 | 0 | 0 | 5.6e-05 | 1/1 |
| ours, no buffer penalty | 1 | 1 | 1 | 0 | 0.326 / 0.722 | 250 | 0 | 3 | 10 | 5.6e-05 | 1/1 |
| ours, hold init | 1 | 0 | 1 | 0 | 2.51 / 5.82 | 250 | 11 | 16 | 2 | 5e-06 | 1/1 |
| greedy | 1 | 0 | — | — | 39.8 / 65.7 | 4 | 0 | 370 | — | 5.7e-05 | 1/1 |

Runs below each error line · median rollouts to the first hit:

| method | 3 mm | 1 mm | 0.3 mm | 0.1 mm | 0.05 mm |
|---|---|---|---|---|---|
| ours (state, L-BFGS) | 5/5 · 108 | 5/5 · 164 | 1/5 · 234 | 0/5 · — | 0/5 · — |
| proxy, L-BFGS | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| proxy, Adam | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| state, Adam | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| direct rates | 1/1 · 17 | 1/1 · 49 | 1/1 · 159 | 0/1 · — | 0/1 · — |
| end pose, 20 steps | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| end pose, 60 steps | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| ours, no buffer penalty | 1/1 · 93 | 1/1 · 151 | 0/1 · — | 0/1 · — | 0/1 · — |
| ours, hold init | 1/1 · 166 | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |

H1, directional derivatives against central differences (4 directions):

| seed | at | state median rel. err | state max | proxy median rel. err | sign errors state / proxy | proxy vs state per rate, before / after the first contact |
|---|---|---|---|---|---|---|
| 0 | init | 6.3e-10 | 3.7e-09 | 0.15 | 0 / 0 | 0.43 / 8.8e-13 (step 74) |
| 0 | ours' motion | 1.9e-08 | 3.4e-07 | 37 | 0 / 4 | 4.4 / 0.79 (step 148) |
| 1 | init | 7.8e-10 | 2.3e-09 | 0.27 | 0 / 0 | 0.43 / 8.8e-13 (step 74) |
| 1 | ours' motion | 2.3e-09 | 3.3e-09 | 2.4 | 0 / 0 | 2 / 0.54 (step 148) |
| 2 | init | 7.1e-10 | 3.8e-09 | 0.26 | 0 / 0 | 0.43 / 8.8e-13 (step 74) |
| 2 | ours' motion | 1.5e-08 | 3.9e-08 | 2.9 | 0 / 1 | 2.6 / 0.57 (step 148) |
| 3 | init | 9.4e-10 | 1.6e-09 | 0.24 | 0 / 0 | 0.43 / 8.8e-13 (step 74) |
| 3 | ours' motion | 2.9e-08 | 1.3e-07 | 2.1 | 0 / 1 | 1.4 / 0.077 (step 148) |
| 4 | init | 2.2e-10 | 2.5e-09 | 0.41 | 0 / 1 | 0.43 / 8.8e-13 (step 74) |
| 4 | ours' motion | 8.3e-09 | 1.9e-08 | 1.9 | 0 / 2 | 1.2 / 0.57 (step 148) |

![P2 convergence](figures/P2_paper_convergence.png)

![P2 error](figures/P2_paper_error.png)

Every run:

Tracking, contact, keepout:

| run | init RMS / max (mm) | RMS / max (mm) | contact A (λ) | contact B (λ) | F end A/B (N) | snaps | gripper–A/B center min (mm) | in buffer | L_near | L_coll | updates / rollouts / failed | box: projected / rejected | gripper collision rejected | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ffb design (reachability only) | — | 0.018 / 0.095 | 0.76–1.00 | — | 0.17 / 0.00 | 0 | 60 / 34 | 0.00 / 0.00 | 0.00e+00 | 2.99e-21 | — | — | — | 4 |
| greedy (cap 0.01) | — | 39.825 / 65.736 | — | 0.39–1.00 | 0.00 / 0.00 | 0 | 75 / 16 | 0.00 / 0.67 | 2.70e-06 | 1.26e-04 | — | — | — | 2 |
| ours (state, L-BFGS), s0 | 30.1 / 62.3 | 0.420 / 0.827 | 0.74–1.00 | — | 0.18 / 0.00 | 0 | 60 / 27 | 0.00 / 0.06 | 6.42e-09 | 4.37e-15 | 171 / 250 / 4 | 154 / 0 | 12 | 516 |
| ours (state, L-BFGS), s1 | 30.1 / 62.3 | 0.350 / 0.773 | 0.74–1.00 | — | 0.16 / 0.00 | 0 | 60 / 25 | 0.00 / 0.09 | 3.05e-08 | 2.72e-13 | 179 / 250 / 6 | 135 / 0 | 12 | 515 |
| ours (state, L-BFGS), s2 | 30.1 / 62.3 | 0.495 / 1.133 | 0.74–1.00 | — | 0.19 / 0.00 | 0 | 59 / 26 | 0.00 / 0.06 | 8.36e-09 | 1.15e-14 | 175 / 250 / 9 | 123 / 0 | 12 | 528 |
| ours (state, L-BFGS), s3 | 30.1 / 62.3 | 0.260 / 0.663 | 0.74–1.00 | — | 0.15 / 0.00 | 0 | 62 / 28 | 0.00 / 0.07 | 2.45e-09 | 5.76e-16 | 186 / 250 / 4 | 121 / 0 | 5 | 511 |
| ours (state, L-BFGS), s4 | 30.1 / 62.3 | 0.651 / 1.390 | 0.74–1.00 | — | 0.18 / 0.00 | 0 | 57 / 22 | 0.00 / 0.09 | 5.54e-08 | 1.30e-11 | 176 / 250 / 4 | 117 / 0 | 8 | 518 |
| proxy, L-BFGS, s0 | 30.1 / 62.3 | 9.253 / 20.979 | 0.85–1.00 | — | 1.65 / 0.00 | 0 | 42 / 32 | 0.00 / 0.00 | 0.00e+00 | 1.37e-19 | 25 / 250 / 7 | 15 / 0 | 2 | 487 |
| proxy, L-BFGS, s1 | 30.1 / 62.3 | 9.517 / 18.429 | 0.88–1.00 | 0.84–0.89 | 1.65 / 0.00 | 0 | 42 / 29 | 0.00 / 0.07 | 6.22e-10 | 1.28e-16 | 21 / 250 / 3 | 3 / 0 | 2 | 497 |
| proxy, L-BFGS, s2 | 30.1 / 62.3 | 10.084 / 22.946 | 0.88–1.00 | — | 1.66 / 0.00 | 0 | 42 / 40 | 0.00 / 0.00 | 0.00e+00 | 3.38e-26 | 19 / 250 / 3 | 1 / 0 | 2 | 503 |
| proxy, L-BFGS, s3 | 30.1 / 62.3 | 9.889 / 20.512 | 0.88–1.00 | — | 1.64 / 0.00 | 0 | 42 / 35 | 0.00 / 0.00 | 0.00e+00 | 1.04e-21 | 23 / 250 / 3 | 5 / 0 | 2 | 496 |
| proxy, L-BFGS, s4 | 30.1 / 62.3 | 9.690 / 22.110 | 0.87–1.00 | — | 1.64 / 0.00 | 0 | 43 / 35 | 0.00 / 0.00 | 0.00e+00 | 2.69e-22 | 22 / 250 / 1 | 3 / 0 | 3 | 468 |
| proxy, Adam, s0 | 30.1 / 62.3 | 11.007 / 26.811 | 0.88–1.00 | — | 1.61 / 0.00 | 0 | 43 / 42 | 0.00 / 0.00 | 0.00e+00 | 2.15e-28 | 249 / 250 / 0 | 0 / 0 | 0 | 483 |
| proxy, Adam, s1 | 30.1 / 62.3 | 10.995 / 27.029 | 0.87–1.00 | — | 1.63 / 0.00 | 0 | 44 / 43 | 0.00 / 0.00 | 0.00e+00 | 4.40e-29 | 249 / 250 / 0 | 0 / 0 | 0 | 484 |
| proxy, Adam, s2 | 30.1 / 62.3 | 11.010 / 26.956 | 0.88–1.00 | — | 1.59 / 0.00 | 0 | 44 / 42 | 0.00 / 0.00 | 0.00e+00 | 2.42e-28 | 249 / 250 / 0 | 0 / 0 | 0 | 486 |
| proxy, Adam, s3 | 30.1 / 62.3 | 10.855 / 26.435 | 0.88–1.00 | — | 1.58 / 0.00 | 0 | 44 / 42 | 0.00 / 0.00 | 0.00e+00 | 5.46e-28 | 249 / 250 / 0 | 0 / 0 | 0 | 486 |
| proxy, Adam, s4 | 30.1 / 62.3 | 10.805 / 26.308 | 0.88–1.00 | — | 1.55 / 0.00 | 0 | 44 / 42 | 0.00 / 0.00 | 0.00e+00 | 5.28e-28 | 249 / 250 / 0 | 0 / 0 | 0 | 468 |
| state, Adam, s0 | 30.1 / 62.3 | 9.937 / 21.503 | 0.89–1.00 | 0.86–1.00 | 1.47 / 0.13 | 0 | 48 / 24 | 0.00 / 0.23 | 8.03e-08 | 2.26e-12 | 249 / 250 / 0 | 0 / 0 | 0 | 536 |
| state, Adam, s1 | 30.1 / 62.3 | 10.297 / 22.798 | 0.89–1.00 | 0.90–1.00 | 1.18 / 0.06 | 0 | 48 / 27 | 0.00 / 0.18 | 1.57e-08 | 1.18e-14 | 249 / 250 / 0 | 0 / 0 | 0 | 547 |
| state, Adam, s2 | 30.1 / 62.3 | 10.466 / 22.124 | 0.91–1.00 | 0.91–1.00 | 0.49 / 0.04 | 0 | 48 / 25 | 0.00 / 0.22 | 5.61e-08 | 3.94e-13 | 249 / 250 / 0 | 0 / 0 | 0 | 538 |
| state, Adam, s3 | 30.1 / 62.3 | 10.329 / 22.038 | 0.91–1.00 | 0.88–1.00 | 0.62 / 0.03 | 0 | 48 / 26 | 0.00 / 0.20 | 3.65e-08 | 1.11e-13 | 249 / 250 / 0 | 0 / 0 | 0 | 528 |
| state, Adam, s4 | 30.1 / 62.3 | 9.916 / 21.692 | 0.89–1.00 | 0.91–1.00 | 1.23 / 0.09 | 0 | 48 / 25 | 0.00 / 0.20 | 5.04e-08 | 3.73e-13 | 249 / 250 / 0 | 0 / 0 | 0 | 512 |
| direct rates, s0 | 30.1 / 62.3 | 0.213 / 2.070 | 0.74–1.00 | 0.54–1.00 | 0.18 / 0.18 | 0 | 62 / 20 | 0.00 / 0.07 | 4.93e-08 | 1.23e-09 | — | 0 / 0 | 0 | 551 |
| end pose, 20 steps, s0 | 30.1 / 62.3 | 30.121 / 62.304 | 0.38–1.00 | — | 0.17 / 0.00 | 0 | 64 / 31 | 0.00 / 0.00 | 0.00e+00 | 2.39e-18 | — | 0 / 0 | 0 | 477 |
| end pose, 60 steps, s0 | 30.1 / 62.3 | 30.107 / 62.304 | 0.38–1.00 | — | 0.12 / 0.00 | 0 | 64 / 31 | 0.00 / 0.00 | 0.00e+00 | 2.39e-18 | — | 221 / 0 | 0 | 519 |
| ours, no buffer penalty, s0 | 30.1 / 62.3 | 0.326 / 0.722 | 0.74–1.00 | — | 0.18 / 0.00 | 0 | 65 / 21 | 0.00 / 0.20 | 2.33e-07 | 1.69e-09 | 185 / 250 / 3 | 93 / 0 | 10 | 514 |
| ours, hold init, s0 | 54.4 / 85.2 | 2.506 / 5.819 | 0.70–1.00 | 0.93–1.00 | 0.70 / 0.02 | 0 | 80 / 59 | 0.00 / 0.00 | 0.00e+00 | 0.00e+00 | 147 / 250 / 16 | 2 / 0 | 2 | 524 |

Slips, penetration, stretch, planarity:

| run | slips | slip max ΔE (J) [/ mgL] | slip max mid jump (mm) | max penetration (mm) | max stretch (%) | L_pen | L_stretch | min eig J_ff (step) | L_stab | max bend (%) | rod max abs y (mm) | gripper max abs y (mm) | gripper max abs θ / yaw (rad) | gripper in plane (≤ 1 mm, 0.001 rad) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ffb design (reachability only) | 0 | — | — | 0.095 | 0.032 | 0.00e+00 | 0.00e+00 | 5.6e-05 (44) | 0.00e+00 | 3.2 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| greedy (cap 0.01) | 0 | — | — | 0.000 | 0.001 | 0.00e+00 | 0.00e+00 | 5.7e-05 (1) | 0.00e+00 | 2.0 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| ours (state, L-BFGS), s0 | 0 | — | — | 0.099 | 0.033 | 0.00e+00 | 0.00e+00 | 5.5e-05 (42) | 0.00e+00 | 3.2 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| ours (state, L-BFGS), s1 | 0 | — | — | 0.099 | 0.033 | 0.00e+00 | 0.00e+00 | 5.5e-05 (43) | 0.00e+00 | 3.3 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| ours (state, L-BFGS), s2 | 0 | — | — | 0.100 | 0.034 | 0.00e+00 | 0.00e+00 | 5.5e-05 (41) | 0.00e+00 | 3.3 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| ours (state, L-BFGS), s3 | 0 | — | — | 0.099 | 0.034 | 0.00e+00 | 0.00e+00 | 5.6e-05 (43) | 0.00e+00 | 3.3 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| ours (state, L-BFGS), s4 | 0 | — | — | 0.100 | 0.033 | 0.00e+00 | 0.00e+00 | 5.5e-05 (38) | 0.00e+00 | 3.3 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, L-BFGS, s0 | 0 | — | — | 0.322 | 0.300 | 3.64e-07 | 2.37e-10 | 5.6e-05 (43) | 0.00e+00 | 6.3 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, L-BFGS, s1 | 0 | — | — | 0.306 | 0.307 | 2.89e-07 | 3.66e-07 | 5.6e-05 (43) | 0.00e+00 | 6.2 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, L-BFGS, s2 | 0 | — | — | 0.325 | 0.302 | 3.78e-07 | 1.36e-08 | 5.6e-05 (43) | 0.00e+00 | 6.4 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, L-BFGS, s3 | 0 | — | — | 0.315 | 0.303 | 3.18e-07 | 3.01e-08 | 5.6e-05 (43) | 0.00e+00 | 6.3 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, L-BFGS, s4 | 0 | — | — | 0.317 | 0.302 | 3.40e-07 | 1.01e-08 | 5.6e-05 (43) | 0.00e+00 | 6.3 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, Adam, s0 | 0 | — | — | 0.309 | 0.298 | 3.18e-07 | 0.00e+00 | 5.6e-05 (78) | 0.00e+00 | 6.2 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, Adam, s1 | 0 | — | — | 0.312 | 0.300 | 3.30e-07 | 1.67e-10 | 5.6e-05 (78) | 0.00e+00 | 6.3 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, Adam, s2 | 0 | — | — | 0.307 | 0.294 | 3.07e-07 | 0.00e+00 | 5.6e-05 (78) | 0.00e+00 | 6.2 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, Adam, s3 | 0 | — | — | 0.307 | 0.294 | 3.05e-07 | 0.00e+00 | 5.6e-05 (78) | 0.00e+00 | 6.2 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| proxy, Adam, s4 | 0 | — | — | 0.303 | 0.287 | 2.90e-07 | 0.00e+00 | 5.6e-05 (78) | 0.00e+00 | 6.2 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| state, Adam, s0 | 0 | — | — | 0.264 | 0.287 | 1.88e-07 | 0.00e+00 | 5.7e-05 (43) | 0.00e+00 | 5.9 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| state, Adam, s1 | 0 | — | — | 0.238 | 0.231 | 7.46e-08 | 0.00e+00 | 5.7e-05 (43) | 0.00e+00 | 5.7 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| state, Adam, s2 | 0 | — | — | 0.149 | 0.096 | 0.00e+00 | 0.00e+00 | 5.7e-05 (43) | 0.00e+00 | 4.5 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| state, Adam, s3 | 0 | — | — | 0.164 | 0.122 | 1.07e-09 | 0.00e+00 | 5.7e-05 (43) | 0.00e+00 | 4.8 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| state, Adam, s4 | 0 | — | — | 0.243 | 0.241 | 9.39e-08 | 0.00e+00 | 5.7e-05 (43) | 0.00e+00 | 5.7 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| direct rates, s0 | 0 | — | — | 0.113 | 0.032 | 0.00e+00 | 0.00e+00 | 5.6e-05 (43) | 0.00e+00 | 3.9 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| end pose, 20 steps, s0 | 0 | — | — | 0.097 | 0.034 | 0.00e+00 | 0.00e+00 | 5.6e-05 (74) | 0.00e+00 | 3.4 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| end pose, 60 steps, s0 | 0 | — | — | 0.097 | 0.034 | 0.00e+00 | 0.00e+00 | 5.6e-05 (74) | 0.00e+00 | 3.4 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| ours, no buffer penalty, s0 | 0 | — | — | 0.098 | 0.034 | 0.00e+00 | 0.00e+00 | 5.6e-05 (43) | 0.00e+00 | 3.3 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |
| ours, hold init, s0 | 0 | — | — | 0.197 | 0.164 | 2.20e-08 | 0.00e+00 | 5e-06 (139) | 0.00e+00 | 9.5 | 0.0e+00 | 0.0e+00 | 0.0e+00 / 0.0e+00 | yes |

Gripper (box: train.workspace, φ ≤ 1.5; ours clips its commands to it):

| run | end x / z (mm) | end φ (rad) | φ range (rad) | φ at the bound (1.5) | final clipped steps |
|---|---|---|---|---|---|
| ffb design (reachability only) | 161.3 / 64.2 | 1.162 | 1.162 – 1.500 | yes | — |
| greedy (cap 0.01) | 158.2 / -24.6 | 0.993 | 0.993 – 1.200 | no | — |
| ours (state, L-BFGS), s0 | 175.0 / 57.5 | 0.813 | 0.813 – 1.500 | yes | phi 18 |
| ours (state, L-BFGS), s1 | 172.0 / 58.7 | 0.881 | 0.881 – 1.500 | yes | phi 8 |
| ours (state, L-BFGS), s2 | 169.3 / 61.0 | 0.994 | 0.991 – 1.500 | yes | phi 19 |
| ours (state, L-BFGS), s3 | 165.4 / 61.9 | 1.046 | 1.007 – 1.450 | no | 0 |
| ours (state, L-BFGS), s4 | 179.5 / 53.8 | 0.589 | 0.589 – 1.500 | yes | phi 23 |
| proxy, L-BFGS, s0 | 157.0 / 73.9 | 1.465 | 1.206 – 1.497 | no | 0 |
| proxy, L-BFGS, s1 | 170.5 / 67.7 | 1.307 | 1.184 – 1.421 | no | 0 |
| proxy, L-BFGS, s2 | 159.9 / 73.2 | 1.156 | 1.099 – 1.387 | no | 0 |
| proxy, L-BFGS, s3 | 166.2 / 70.2 | 1.205 | 1.125 – 1.397 | no | 0 |
| proxy, L-BFGS, s4 | 164.6 / 71.0 | 1.203 | 1.130 – 1.400 | no | 0 |
| proxy, Adam, s0 | 170.0 / 68.3 | 1.063 | 0.920 – 1.270 | no | 0 |
| proxy, Adam, s1 | 168.2 / 69.2 | 1.117 | 0.945 – 1.283 | no | 0 |
| proxy, Adam, s2 | 169.9 / 68.3 | 1.062 | 0.921 – 1.272 | no | 0 |
| proxy, Adam, s3 | 169.8 / 68.4 | 1.094 | 0.935 – 1.280 | no | 0 |
| proxy, Adam, s4 | 170.5 / 68.0 | 1.058 | 0.918 – 1.273 | no | 0 |
| state, Adam, s0 | 202.5 / 43.4 | 0.321 | 0.321 – 1.199 | no | 0 |
| state, Adam, s1 | 199.0 / 46.8 | 0.447 | 0.446 – 1.200 | no | 0 |
| state, Adam, s2 | 199.3 / 43.1 | 0.369 | 0.369 – 1.199 | no | 0 |
| state, Adam, s3 | 197.3 / 46.5 | 0.491 | 0.480 – 1.200 | no | 0 |
| state, Adam, s4 | 201.0 / 44.4 | 0.342 | 0.342 – 1.199 | no | 0 |
| direct rates, s0 | 198.8 / 37.3 | 1.166 | 1.165 – 1.438 | no | 0 |
| end pose, 20 steps, s0 | 156.0 / 66.3 | 1.094 | 1.094 – 1.450 | no | 0 |
| end pose, 60 steps, s0 | 123.6 / 73.2 | 1.500 | 1.200 – 1.500 | yes | phi 17 |
| ours, no buffer penalty, s0 | 163.7 / 63.4 | 1.119 | 0.939 – 1.377 | no | 0 |
| ours, hold init, s0 | 227.4 / -13.9 | -1.223 | -1.223 – 1.184 | no | 0 |

Why training stopped:

- ours (state, L-BFGS), s0: rollout budget (250) used; admissible True, robust True, solved True
- ours (state, L-BFGS), s1: rollout budget (250) used; admissible True, robust True, solved True
- ours (state, L-BFGS), s2: rollout budget (250) used; admissible True, robust True, solved True
- ours (state, L-BFGS), s3: rollout budget (250) used; admissible True, robust True, solved True
- ours (state, L-BFGS), s4: rollout budget (250) used; admissible True, robust True, solved True
- proxy, L-BFGS, s0: rollout budget (250) used; admissible False, robust True, solved False
- proxy, L-BFGS, s1: rollout budget (250) used; admissible False, robust True, solved False
- proxy, L-BFGS, s2: rollout budget (250) used; admissible False, robust True, solved False
- proxy, L-BFGS, s3: rollout budget (250) used; admissible False, robust True, solved False
- proxy, L-BFGS, s4: rollout budget (250) used; admissible False, robust True, solved False
- proxy, Adam, s0: rollout budget (250) used; admissible False, robust True, solved False
- proxy, Adam, s1: rollout budget (250) used; admissible False, robust True, solved False
- proxy, Adam, s2: rollout budget (250) used; admissible False, robust True, solved False
- proxy, Adam, s3: rollout budget (250) used; admissible False, robust True, solved False
- proxy, Adam, s4: rollout budget (250) used; admissible False, robust True, solved False
- state, Adam, s0: rollout budget (250) used; admissible False, robust True, solved False
- state, Adam, s1: rollout budget (250) used; admissible True, robust True, solved False
- state, Adam, s2: rollout budget (250) used; admissible True, robust True, solved False
- state, Adam, s3: rollout budget (250) used; admissible True, robust True, solved False
- state, Adam, s4: rollout budget (250) used; admissible True, robust True, solved False
- ours, no buffer penalty, s0: rollout budget (250) used; admissible True, robust True, solved True
- ours, hold init, s0: rollout budget (250) used; admissible True, robust True, solved False

![P2](figures/P2_planar30.png)

![P2 front](figures/P2_front.png) ![P2 y](figures/P2_y.png)

Notes:

- greedy: the reference tracker on x, z, phi (path_tracking.track_reference); a step counts as held when no trial beats holding the pose, so its held-step count differs from the reference scripts' (which count only steps with every trial rejected); errors, trajectory and rejections agree.
- Reference numbers under the slip rule (docs/planar30, P1 analytic arc from the true m0): P1 greedy 0.92 / 4.5 mm (15 held, 42 trial snaps rejected); no-peg plan replayed 3.4 / 8.2 mm, 2 snaps (the second was a slip before the plane condition), rod max |y| 6.9 mm; P2 ffb 0.018 / 0.095 mm; P2 greedy 39.8 / 65.7 mm (141 held, 370 trials rejected by the collision layer).
- P2 ffb design: proof that the target is reachable; not an initialization of ours.
- ours: the network's angle rates scaled x10 (train.rate_scale, a preconditioner); planar penalty off; commands clipped to the workspace box (train.workspace: project, the gradient through the clip); box: projected / rejected = trials whose unclipped commands left the box / trials rejected for it; gripper collision rejected = trials whose gripper entered the collision layer, rejected before any simulation (L-BFGS line-search trials); none of these counts toward max_failures, which counts the simulated failures only (snap, Newton, instability, tunneling).
- min eig J_ff: the smallest eigenvalue of the free Hessian (symmetric part) over the steps (0 at a fold). L_stab: the soft stability margin with the config's onset and weight, trained on or not (train.stability_penalty: w dlam sum_k sum over the eigenvalues below the onset of ((onset - lambda) / onset)^2). Robust: the 4 replays of the final motion, each moving the gripper commands by train.robust_command_step.
- Slips: free nodes may leave the plane, so a small descent is a slip whatever its |y| (newton.slip_out_of_plane off): in P1 the rod pressed onto the pegs buckles sideways continuously (energy drop ~1e-7 J, mid node 0.4 mm at the onset), which is a slip, not a snap.
- L_pen / L_stretch: the soft state limits with the config's onsets and weights, trained on or not (train.penetration_penalty: w dlam sum_k sum_pegs,edges max(0, delta - onset)^2, delta the edge's penetration; train.stretch_penalty: the same on each edge's elongation).
