# Experiment 2 · P (path tracking with contact)

- Start None
- End 2026-11-30T17:28:57-08:00
- Commit 1fe054d (dirty)
- Rollout budget 4, infeasible cap 20, stop RMS 0.05 mm, success RMS 2.5 mm, Adam lr 3e-05, snap = infeasible (True)
- Gripper keepout 34 mm (peg + rod radius + 10 mm), penetration above 1 mm rejected.

## Methods

| Scene | Method | Runs | Success | Reached stop tolerance | Median final RMS (mm) | Median rollouts | Snap rejections | Infeasible |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| P1 | state_lbfgs | 1 | 0 | 0 | 2.652 | 4 | 0 | 2 |
| P1 | proxy_lbfgs | 1 | 1 | 0 | 2.352 | 4 | 0 | 2 |
| P1 | proxy_adam | 1 | 0 | 0 | 2.909 | 4 | 0 | 0 |
| P1 | state_adam | 1 | 0 | 0 | 2.795 | 4 | 0 | 0 |
| P1 | rates | 1 | 0 | 0 | 6.452 | 4 | 0 | 0 |
| P1 | tuned20 | 1 | 0 | 0 | 7.187 | 4 | 0 | 0 |
| P1 | tuned60 | 1 | 0 | 0 | 6.768 | 4 | 0 | 0 |
| P1 | greedy | 1 | 1 | 0 | 0.0188 | 4 | 0 | 0 |
| P2 | state_lbfgs | 1 | 0 | 0 | 7.106 | 4 | 0 | 0 |
| P2 | proxy_lbfgs | 1 | 0 | 0 | 7.106 | 4 | 0 | 0 |
| P2 | proxy_adam | 1 | 1 | 0 | 2.067 | 4 | 0 | 0 |
| P2 | state_adam | 1 | 0 | 0 | 2.696 | 4 | 0 | 0 |
| P2 | rates | 1 | 0 | 0 | 7.114 | 4 | 0 | 0 |
| P2 | tuned20 | 1 | 0 | 0 | 6.295 | 4 | 0 | 0 |
| P2 | tuned60 | 1 | 0 | 0 | 5.322 | 4 | 0 | 0 |
| P2 | greedy | 1 | 0 | 0 | 40.27 | 4 | 65 | 112 |

## P1: runs below each absolute error line · median rollouts to the first hit

| Method | 3 mm | 1 mm | 0.3 mm | 0.1 mm | 0.05 mm |
|---|---:|---:|---:|---:|---:|
| state_lbfgs | 1/1 · 4 | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| proxy_lbfgs | 1/1 · 4 | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| proxy_adam | 1/1 · 4 | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| state_adam | 1/1 · 4 | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| rates | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| tuned20 | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| tuned60 | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| greedy | 1/1 · 4 | 1/1 · 4 | 1/1 · 4 | 1/1 · 4 | 1/1 · 4 |

## P2: runs below each absolute error line · median rollouts to the first hit

| Method | 3 mm | 1 mm | 0.3 mm | 0.1 mm | 0.05 mm |
|---|---:|---:|---:|---:|---:|
| state_lbfgs | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| proxy_lbfgs | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| proxy_adam | 1/1 · 3 | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| state_adam | 1/1 · 3 | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| rates | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| tuned20 | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| tuned60 | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| greedy | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |

## P1: individual runs

Reference: contact [[[1, 200]], [[2, 200]]], sides [(-1, -1, []), (1, 1, [])] (per peg: first side, last side, change steps; -1 below, +1 above).

| Method | Seed | Final RMS (mm) | Success | Rollouts | Stop | Peak penetration (mm) | Snap rejections | Infeasible by reason | Contact per peg | Sides match | Right peg at end | Twist flips | End shape vs exp. 1 target (mm) |
|---|---:|---:|---|---:|---|---:|---:|---|---|---|---:|---|---:|
| state_lbfgs | 0 | 2.652 | False | 4 | rollout budget (4) used | 0.0887 | 0 | {"gripper_keepout": 2} | [[[1, 200]], [[3, 200]]] | True | 1 | [] | 4.1 |
| state_lbfgs | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_lbfgs | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_lbfgs | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_lbfgs | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_lbfgs | 0 | 2.352 | True | 4 | rollout budget (4) used | 0.08879 | 0 | {"gripper_keepout": 2} | [[[1, 200]], [[3, 200]]] | True | 1 | [] | 3.59 |
| proxy_lbfgs | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_lbfgs | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_lbfgs | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_lbfgs | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_adam | 0 | 2.909 | False | 4 | rollout budget (4) used | 0.08945 | 0 | {} | [[[1, 200]], [[4, 200]]] | True | 1 | [] | 1.56 |
| proxy_adam | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_adam | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_adam | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_adam | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_adam | 0 | 2.795 | False | 4 | rollout budget (4) used | 0.08946 | 0 | {} | [[[1, 200]], [[3, 200]]] | True | 1 | [] | 1.38 |
| state_adam | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_adam | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_adam | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_adam | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| rates | 0 | 6.452 | False | 4 | rollout budget (4) used | 0.08969 | 0 | {} | [[[1, 200]], [[6, 200]]] | True | 1 | [] | 2.62 |
| rates | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| rates | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| rates | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| rates | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned20 | 0 | 7.187 | False | 4 | rollout budget (4) used | 0.08955 | 0 | {} | [[[1, 200]], [[7, 200]]] | True | 1 | [] | 1.7 |
| tuned20 | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned20 | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned20 | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned20 | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned60 | 0 | 6.768 | False | 4 | rollout budget (4) used | 0.0892 | 0 | {} | [[[1, 200]], [[7, 200]]] | True | 1 | [] | 2.68 |
| tuned60 | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned60 | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned60 | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned60 | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| greedy | 0 | 0.0188 | True | 4.0 | end of the path | 0.08741 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 6.25 |

## P2: individual runs

Reference: contact [[[55, 200]], [[182, 200]]], sides [(-1, -1, []), (-1, 1, [139])] (per peg: first side, last side, change steps; -1 below, +1 above).

| Method | Seed | Final RMS (mm) | Success | Rollouts | Stop | Peak penetration (mm) | Snap rejections | Infeasible by reason | Contact per peg | Sides match | Right peg at end | Twist flips | End shape vs exp. 1 target (mm) |
|---|---:|---:|---|---:|---|---:|---:|---|---|---|---:|---|---:|
| state_lbfgs | 0 | 7.106 | False | 4 | rollout budget (4) used | 0.08924 | 0 | {} | [[[58, 200]], [[182, 200]]] | True | 1 | [] | 11.2 |
| state_lbfgs | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_lbfgs | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_lbfgs | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_lbfgs | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_lbfgs | 0 | 7.106 | False | 4 | rollout budget (4) used | 0.08924 | 0 | {} | [[[58, 200]], [[182, 200]]] | True | 1 | [] | 11.2 |
| proxy_lbfgs | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_lbfgs | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_lbfgs | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_lbfgs | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_adam | 0 | 2.067 | True | 4 | rollout budget (4) used | 0.07768 | 0 | {} | [[[56, 200]], [[183, 200]]] | True | 1 | [] | 1.54 |
| proxy_adam | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_adam | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_adam | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| proxy_adam | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_adam | 0 | 2.696 | False | 4 | rollout budget (4) used | 0.07254 | 0 | {} | [[[56, 200]], [[182, 200]]] | True | 1 | [] | 5.4 |
| state_adam | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_adam | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_adam | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| state_adam | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| rates | 0 | 7.114 | False | 4 | rollout budget (4) used | 0.0893 | 0 | {} | [[[58, 200]], [[182, 200]]] | True | 1 | [] | 9.47 |
| rates | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| rates | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| rates | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| rates | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned20 | 0 | 6.295 | False | 4 | rollout budget (4) used | 0.08441 | 0 | {} | [[[58, 200]], [[182, 200]]] | True | 1 | [] | 3.4 |
| tuned20 | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned20 | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned20 | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned20 | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned60 | 0 | 5.322 | False | 4 | rollout budget (4) used | 0.08041 | 0 | {} | [[[58, 200]], [[182, 200]]] | True | 1 | [] | 4.01 |
| tuned60 | 1 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned60 | 2 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned60 | 3 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| tuned60 | 4 | — | — | — | pending | — | — | {} | — | — | — | — | — |
| greedy | 0 | 40.27 | False | 4.0 | end of the path | 0.02337 | 65 | {"newton": 45, "other": 2, "snap": 65} | [[[55, 200]], []] | False | -1 | [] | 83 |

## H1: directional derivatives against central differences

| Scene | Seed | State median rel. err | State max | Frozen median rel. err | Sign errors (state / frozen) | Commit |
|---|---:|---:|---:|---:|---:|---|
| P1 | 0 | 4.44e-09 | 2.69e-08 | 0.373 | 0/0 | 1fe054d |
| P2 | 0 | 3.04e-09 | 3.12e-09 | 0.626 | 0/0 | 1fe054d |

## Figures

- [Convergence](figures/convergence_rms.png)
- [Mid-node error along λ](figures/midpoint_error_lambda.png)
- [P1_final_shapes_gripper](figures/P1_final_shapes_gripper.png)
- [P2_final_shapes_gripper](figures/P2_final_shapes_gripper.png)

Per-run fields: [logs/summary.csv](logs/summary.csv).
