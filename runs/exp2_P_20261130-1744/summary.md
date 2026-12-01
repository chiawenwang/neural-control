# Experiment 2 · P (path tracking with contact)

- Start 2026-11-30T17:44:28-08:00
- End 2026-11-30T19:10:36-08:00
- Commit 1fe054d (dirty)
- Rollout budget 250, infeasible cap 20, stop RMS 0.05 mm, success RMS 2.5 mm, Adam lr 3e-05, snap = infeasible (True)
- Gripper keepout 34 mm (peg + rod radius + 10 mm), penetration above 1 mm rejected.

## Methods

| Scene | Method | Runs | Success | Reached stop tolerance | Median final RMS (mm) | Median rollouts | Snap rejections | Infeasible |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| P1 | state_lbfgs | 5 | 5 | 5 | 0.04576 | 27 | 0 | 8 |
| P1 | proxy_lbfgs | 5 | 5 | 3 | 0.0498 | 19 | 0 | 8 |
| P1 | proxy_adam | 5 | 5 | 0 | 0.1061 | 250 | 0 | 0 |
| P1 | state_adam | 5 | 5 | 0 | 0.1028 | 250 | 0 | 0 |
| P1 | rates | 5 | 5 | 5 | 0.04914 | 29 | 0 | 0 |
| P1 | tuned20 | 5 | 0 | 0 | 7.464 | 250 | 8 | 8 |
| P1 | tuned60 | 5 | 0 | 0 | 7.244 | 250 | 2 | 2 |
| P1 | greedy | 1 | 1 | 0 | 0.0188 | 4 | 0 | 0 |
| P2 | state_lbfgs | 5 | 5 | 0 | 0.4378 | 250 | 1 | 3 |
| P2 | proxy_lbfgs | 5 | 3 | 0 | 2.138 | 250 | 0 | 11 |
| P2 | proxy_adam | 5 | 3 | 0 | 1.692 | 250 | 0 | 0 |
| P2 | state_adam | 5 | 5 | 0 | 0.5909 | 250 | 0 | 0 |
| P2 | rates | 5 | 5 | 4 | 0.04993 | 102 | 0 | 0 |
| P2 | tuned20 | 5 | 0 | 0 | 7.203 | 250 | 0 | 0 |
| P2 | tuned60 | 5 | 0 | 0 | 6.482 | 250 | 0 | 0 |
| P2 | greedy | 1 | 0 | 0 | 40.5 | 4 | 74 | 86 |

## P1: runs below each absolute error line · median rollouts to the first hit

| Method | 3 mm | 1 mm | 0.3 mm | 0.1 mm | 0.05 mm |
|---|---:|---:|---:|---:|---:|
| state_lbfgs | 5/5 · 6 | 5/5 · 9 | 5/5 · 10 | 5/5 · 19 | 5/5 · 27 |
| proxy_lbfgs | 5/5 · 7 | 5/5 · 9 | 5/5 · 9 | 5/5 · 17 | 3/5 · 18 |
| proxy_adam | 5/5 · 12 | 5/5 · 29 | 5/5 · 77 | 2/5 · 172.5 | 0/5 · — |
| state_adam | 5/5 · 14 | 5/5 · 27 | 5/5 · 86 | 2/5 · 176 | 0/5 · — |
| rates | 5/5 · 5 | 5/5 · 8 | 5/5 · 12 | 5/5 · 20 | 5/5 · 29 |
| tuned20 | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| tuned60 | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| greedy | 1/1 · 4 | 1/1 · 4 | 1/1 · 4 | 1/1 · 4 | 1/1 · 4 |

## P2: runs below each absolute error line · median rollouts to the first hit

| Method | 3 mm | 1 mm | 0.3 mm | 0.1 mm | 0.05 mm |
|---|---:|---:|---:|---:|---:|
| state_lbfgs | 5/5 · 9 | 5/5 · 16 | 0/5 · — | 0/5 · — | 0/5 · — |
| proxy_lbfgs | 3/5 · 7 | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| proxy_adam | 4/5 · 15 | 1/5 · 141 | 0/5 · — | 0/5 · — | 0/5 · — |
| state_adam | 5/5 · 9 | 5/5 · 48 | 0/5 · — | 0/5 · — | 0/5 · — |
| rates | 5/5 · 9 | 5/5 · 13 | 5/5 · 27 | 5/5 · 68 | 4/5 · 97 |
| tuned20 | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| tuned60 | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| greedy | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |

## P1: individual runs

Reference: contact [[[1, 200]], [[2, 200]]], sides [(-1, -1, []), (1, 1, [])] (per peg: first side, last side, change steps; -1 below, +1 above).

| Method | Seed | Final RMS (mm) | Success | Rollouts | Stop | Peak penetration (mm) | Snap rejections | Infeasible by reason | Contact per peg | Sides match | Right peg at end | Twist flips | End shape vs exp. 1 target (mm) |
|---|---:|---:|---|---:|---|---:|---:|---|---|---|---:|---|---:|
| state_lbfgs | 0 | 0.04576 | True | 22 | rms 0.0458 mm <= stop_rms 0.05 mm | 0.08902 | 0 | {"gripper_keepout": 2} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.717 |
| state_lbfgs | 1 | 0.04945 | True | 31 | rms 0.0495 mm <= stop_rms 0.05 mm | 0.08945 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.928 |
| state_lbfgs | 2 | 0.04915 | True | 78 | rms 0.0492 mm <= stop_rms 0.05 mm | 0.0894 | 0 | {"gripper_keepout": 2} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.946 |
| state_lbfgs | 3 | 0.04447 | True | 20 | rms 0.0445 mm <= stop_rms 0.05 mm | 0.08873 | 0 | {"gripper_keepout": 2} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.51 |
| state_lbfgs | 4 | 0.04188 | True | 27 | rms 0.0419 mm <= stop_rms 0.05 mm | 0.08893 | 0 | {"gripper_keepout": 2} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.922 |
| proxy_lbfgs | 0 | 0.04929 | True | 19 | rms 0.0493 mm <= stop_rms 0.05 mm | 0.08905 | 0 | {"gripper_keepout": 2} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.363 |
| proxy_lbfgs | 1 | 0.05953 | True | 89 | line search found no admissible decrease | 0.08952 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 1.52 |
| proxy_lbfgs | 2 | 0.08196 | True | 250 | rollout budget (250) used | 0.08954 | 0 | {"gripper_keepout": 2} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 2.6 |
| proxy_lbfgs | 3 | 0.0498 | True | 16 | rms 0.0498 mm <= stop_rms 0.05 mm | 0.08887 | 0 | {"gripper_keepout": 2} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.345 |
| proxy_lbfgs | 4 | 0.04688 | True | 18 | rms 0.0469 mm <= stop_rms 0.05 mm | 0.08898 | 0 | {"gripper_keepout": 2} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.564 |
| proxy_adam | 0 | 0.05803 | True | 250 | rollout budget (250) used | 0.08916 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.0861 |
| proxy_adam | 1 | 0.1065 | True | 250 | rollout budget (250) used | 0.08944 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 1.6 |
| proxy_adam | 2 | 0.15 | True | 250 | rollout budget (250) used | 0.08949 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 3.1 |
| proxy_adam | 3 | 0.1061 | True | 250 | rollout budget (250) used | 0.08887 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.35 |
| proxy_adam | 4 | 0.07623 | True | 250 | rollout budget (250) used | 0.08903 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.454 |
| state_adam | 0 | 0.05224 | True | 250 | rollout budget (250) used | 0.08912 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.381 |
| state_adam | 1 | 0.1028 | True | 250 | rollout budget (250) used | 0.08937 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 1.59 |
| state_adam | 2 | 0.1395 | True | 250 | rollout budget (250) used | 0.08953 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 2.14 |
| state_adam | 3 | 0.1047 | True | 250 | rollout budget (250) used | 0.08877 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.577 |
| state_adam | 4 | 0.07763 | True | 250 | rollout budget (250) used | 0.08896 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 1 |
| rates | 0 | 0.04678 | True | 18 | rms 0.0468 mm <= stop_rms 0.05 mm | 0.08907 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.402 |
| rates | 1 | 0.04914 | True | 42 | rms 0.0491 mm <= stop_rms 0.05 mm | 0.08954 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 1.53 |
| rates | 2 | 0.04988 | True | 61 | rms 0.0499 mm <= stop_rms 0.05 mm | 0.08953 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 2.99 |
| rates | 3 | 0.04948 | True | 28 | rms 0.0495 mm <= stop_rms 0.05 mm | 0.08885 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.414 |
| rates | 4 | 0.04697 | True | 29 | rms 0.0470 mm <= stop_rms 0.05 mm | 0.08899 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 0.55 |
| tuned20 | 0 | 7.151 | False | 250 | rollout budget (250) used | 0.08637 | 3 | {"snap": 3} | [[[1, 200]], [[7, 200]]] | True | 1 | [] | 20.2 |
| tuned20 | 1 | 8.589 | False | 250 | rollout budget (250) used | 0.08844 | 0 | {} | [[[1, 200]], [[1, 200]]] | True | 1 | [] | 1.89 |
| tuned20 | 2 | 7.464 | False | 250 | rollout budget (250) used | 0.08973 | 1 | {"snap": 1} | [[[1, 200]], [[18, 200]]] | True | 1 | [] | 4.78 |
| tuned20 | 3 | 7.489 | False | 250 | rollout budget (250) used | 0.0888 | 0 | {} | [[[1, 200]], [[16, 199]]] | True | 1 | [181] | 7.17 |
| tuned20 | 4 | 7.362 | False | 250 | rollout budget (250) used | 0.08833 | 4 | {"snap": 4} | [[[1, 200]], [[9, 200]]] | True | 1 | [181] | 12.9 |
| tuned60 | 0 | 6.549 | False | 167 | line search found no admissible decrease | 0.08951 | 0 | {} | [[[1, 200]], [[7, 200]]] | True | 1 | [] | 27.2 |
| tuned60 | 1 | 8.525 | False | 222 | line search found no admissible decrease | 0.09286 | 0 | {} | [[[1, 200]], [[1, 200]]] | True | 1 | [] | 6.81 |
| tuned60 | 2 | 7.257 | False | 250 | rollout budget (250) used | 0.0594 | 2 | {"snap": 2} | [[[1, 200]], [[18, 176]]] | True | 1 | [] | 18.4 |
| tuned60 | 3 | 7.244 | False | 250 | rollout budget (250) used | 0.08813 | 0 | {} | [[[1, 200]], [[16, 200]]] | True | 1 | [] | 23.3 |
| tuned60 | 4 | 6.989 | False | 250 | rollout budget (250) used | 0.08961 | 0 | {} | [[[1, 200]], [[9, 200]]] | True | 1 | [] | 27.1 |
| greedy | 0 | 0.0188 | True | 4.0 | end of the path | 0.08741 | 0 | {} | [[[1, 200]], [[2, 200]]] | True | 1 | [] | 6.25 |

## P2: individual runs

Reference: contact [[[55, 200]], [[182, 200]]], sides [(-1, -1, []), (-1, 1, [139])] (per peg: first side, last side, change steps; -1 below, +1 above).

| Method | Seed | Final RMS (mm) | Success | Rollouts | Stop | Peak penetration (mm) | Snap rejections | Infeasible by reason | Contact per peg | Sides match | Right peg at end | Twist flips | End shape vs exp. 1 target (mm) |
|---|---:|---:|---|---:|---|---:|---:|---|---|---|---:|---|---:|
| state_lbfgs | 0 | 0.3865 | True | 250 | rollout budget (250) used | 0.07435 | 1 | {"snap": 1} | [[[54, 200]], [[182, 200]]] | True | 1 | [] | 3.36 |
| state_lbfgs | 1 | 0.586 | True | 250 | rollout budget (250) used | 0.08032 | 0 | {"gripper_keepout": 1} | [[[54, 200]], [[182, 200]]] | True | 1 | [] | 5.64 |
| state_lbfgs | 2 | 0.4941 | True | 250 | rollout budget (250) used | 0.07888 | 0 | {} | [[[54, 200]], [[182, 200]]] | True | 1 | [] | 5.54 |
| state_lbfgs | 3 | 0.4378 | True | 250 | rollout budget (250) used | 0.07831 | 0 | {} | [[[54, 200]], [[182, 200]]] | True | 1 | [] | 5.69 |
| state_lbfgs | 4 | 0.3329 | True | 250 | rollout budget (250) used | 0.07412 | 0 | {"gripper_keepout": 1} | [[[54, 200]], [[182, 200]]] | True | 1 | [] | 2.54 |
| proxy_lbfgs | 0 | 2.138 | True | 250 | rollout budget (250) used | 0.07445 | 0 | {} | [[[57, 200]], [[182, 200]]] | True | 1 | [] | 2.55 |
| proxy_lbfgs | 1 | 7.72 | False | 67 | line search found no admissible decrease | 0.07793 | 0 | {} | [[[51, 200]], [[185, 200]]] | True | 1 | [] | 14.7 |
| proxy_lbfgs | 2 | 1.468 | True | 250 | rollout budget (250) used | 0.08674 | 0 | {} | [[[52, 200]], [[182, 200]]] | True | 1 | [] | 5.4 |
| proxy_lbfgs | 3 | 5.854 | False | 250 | rollout budget (250) used | 0.08946 | 0 | {"gripper_keepout": 11} | [[[60, 200]], [[181, 200]]] | True | 1 | [] | 9.47 |
| proxy_lbfgs | 4 | 1.577 | True | 42 | line search found no admissible decrease | 0.07384 | 0 | {} | [[[54, 200]], [[183, 200]]] | True | 1 | [] | 3.94 |
| proxy_adam | 0 | 0.6437 | True | 250 | rollout budget (250) used | 0.08413 | 0 | {} | [[[54, 200]], [[182, 200]]] | True | 1 | [] | 2.1 |
| proxy_adam | 1 | 6.516 | False | 250 | rollout budget (250) used | 0.07469 | 0 | {} | [[[52, 200]], [[197, 200]]] | True | 1 | [] | 17.4 |
| proxy_adam | 2 | 1.042 | True | 250 | rollout budget (250) used | 0.08287 | 0 | {} | [[[53, 200]], [[181, 200]]] | True | 1 | [] | 2.25 |
| proxy_adam | 3 | 2.663 | False | 250 | rollout budget (250) used | 0.08535 | 0 | {} | [[[55, 200]], [[187, 200]]] | True | 1 | [] | 4.31 |
| proxy_adam | 4 | 1.692 | True | 250 | rollout budget (250) used | 0.08304 | 0 | {} | [[[54, 200]], [[185, 200]]] | True | 1 | [] | 2.82 |
| state_adam | 0 | 0.4482 | True | 250 | rollout budget (250) used | 0.07806 | 0 | {} | [[[54, 200]], [[182, 200]]] | True | 1 | [] | 0.708 |
| state_adam | 1 | 0.928 | True | 250 | rollout budget (250) used | 0.07353 | 0 | {} | [[[54, 200]], [[182, 200]]] | True | 1 | [] | 3.24 |
| state_adam | 2 | 0.6622 | True | 250 | rollout budget (250) used | 0.08453 | 0 | {} | [[[53, 200]], [[182, 200]]] | True | 1 | [] | 2.17 |
| state_adam | 3 | 0.5909 | True | 250 | rollout budget (250) used | 0.08434 | 0 | {} | [[[54, 200]], [[182, 200]]] | True | 1 | [] | 1.99 |
| state_adam | 4 | 0.4658 | True | 250 | rollout budget (250) used | 0.07545 | 0 | {} | [[[54, 200]], [[182, 200]]] | True | 1 | [] | 0.637 |
| rates | 0 | 0.04932 | True | 81 | rms 0.0493 mm <= stop_rms 0.05 mm | 0.07452 | 0 | {} | [[[55, 200]], [[182, 200]]] | True | 1 | [] | 0.544 |
| rates | 1 | 0.05979 | True | 250 | rollout budget (250) used | 0.07664 | 0 | {} | [[[55, 200]], [[182, 200]]] | True | 1 | [] | 1.01 |
| rates | 2 | 0.04993 | True | 203 | rms 0.0499 mm <= stop_rms 0.05 mm | 0.07763 | 0 | {} | [[[55, 200]], [[182, 200]]] | True | 1 | [] | 1.01 |
| rates | 3 | 0.04939 | True | 92 | rms 0.0494 mm <= stop_rms 0.05 mm | 0.07447 | 0 | {} | [[[55, 200]], [[182, 200]]] | True | 1 | [] | 1.91 |
| rates | 4 | 0.04998 | True | 102 | rms 0.0500 mm <= stop_rms 0.05 mm | 0.07451 | 0 | {} | [[[55, 200]], [[182, 200]]] | True | 1 | [] | 0.539 |
| tuned20 | 0 | 6.143 | False | 250 | rollout budget (250) used | 0.08275 | 0 | {} | [[[58, 200]], [[189, 194]]] | True | 1 | [] | 28.5 |
| tuned20 | 1 | 8.307 | False | 250 | rollout budget (250) used | 0.07062 | 0 | {} | [[[51, 200]], [[185, 200]]] | True | 1 | [] | 2.35 |
| tuned20 | 2 | 5.062 | False | 250 | rollout budget (250) used | 0.07604 | 0 | {} | [[[58, 200]], [[181, 200]]] | True | 1 | [] | 5.82 |
| tuned20 | 3 | 9.038 | False | 250 | rollout budget (250) used | 0.08076 | 0 | {} | [[[60, 200]], [[184, 200]]] | True | 1 | [] | 8.49 |
| tuned20 | 4 | 7.203 | False | 250 | rollout budget (250) used | 0.08597 | 0 | {} | [[[59, 200]], [[189, 199]]] | True | 1 | [] | 17.7 |
| tuned60 | 0 | 4.91 | False | 250 | rollout budget (250) used | 0.08677 | 0 | {} | [[[58, 200]], [[182, 200]]] | True | 1 | [] | 15.3 |
| tuned60 | 1 | 7.59 | False | 150 | line search found no admissible decrease | 0.07276 | 0 | {} | [[[51, 200]], [[183, 200]]] | True | 1 | [] | 27 |
| tuned60 | 2 | 5.033 | False | 250 | rollout budget (250) used | 0.08304 | 0 | {} | [[[58, 200]], [[182, 200]]] | True | 1 | [] | 5.71 |
| tuned60 | 3 | 8.648 | False | 159 | line search found no admissible decrease | 0.08296 | 0 | {} | [[[60, 200]], [[183, 200]]] | True | 1 | [] | 18.4 |
| tuned60 | 4 | 6.482 | False | 250 | rollout budget (250) used | 0.09056 | 0 | {} | [[[59, 200]], [[182, 200]]] | True | 1 | [] | 15.9 |
| greedy | 0 | 40.5 | False | 4.0 | end of the path | 0.02318 | 74 | {"newton": 9, "other": 3, "snap": 74} | [[[55, 200]], []] | False | -1 | [] | 83.5 |

## H1: directional derivatives against central differences

| Scene | Seed | State median rel. err | State max | Frozen median rel. err | Sign errors (state / frozen) | Commit |
|---|---:|---:|---:|---:|---:|---|
| P1 | 0 | 3.79e-09 | 2.78e-08 | 0.373 | 0/0 | 1fe054d |
| P1 | 1 | 2.03e-09 | 3.98e-09 | 0.2 | 0/0 | 1fe054d |
| P1 | 2 | 9.66e-10 | 3.38e-09 | 0.169 | 0/0 | 1fe054d |
| P1 | 3 | 1.81e-10 | 5.09e-10 | 0.318 | 0/0 | 1fe054d |
| P1 | 4 | 9.57e-10 | 1.09e-09 | 0.0488 | 0/0 | 1fe054d |
| P2 | 0 | 1.68e-09 | 5.66e-09 | 0.572 | 0/0 | 1fe054d |
| P2 | 1 | 3.88e-08 | 8.51e-08 | 0.138 | 0/1 | 1fe054d |
| P2 | 2 | 1.68e-07 | 2.53e-07 | 0.78 | 0/1 | 1fe054d |
| P2 | 3 | 5.02e-09 | 3.51e-08 | 0.139 | 0/0 | 1fe054d |
| P2 | 4 | 3.17e-09 | 5.17e-09 | 0.52 | 0/0 | 1fe054d |

## Figures

- [Convergence](figures/convergence_rms.png)
- [Mid-node error along λ](figures/midpoint_error_lambda.png)
- [P1_final_shapes_gripper](figures/P1_final_shapes_gripper.png)
- [P2_final_shapes_gripper](figures/P2_final_shapes_gripper.png)
- [P1_greedy_s0](figures/P1_greedy_s0.gif)
- [P1_state_lbfgs_s0](figures/P1_state_lbfgs_s0.gif)
- [P2_greedy_s0](figures/P2_greedy_s0.gif)
- [P2_state_lbfgs_s0](figures/P2_state_lbfgs_s0.gif)

Per-run fields: [logs/summary.csv](logs/summary.csv).
