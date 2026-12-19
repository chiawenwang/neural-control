# Experiment 1 · S

- Start 2026-12-17T12:17:11-08:00
- End 2026-12-17T13:31:43-08:00
- Commit 1ca59a2
- Settings {"max_rollouts": 250, "max_failures": 20, "workspace": "project", "solve_rms": 0.001, "stop_rms": 5e-05, "stop_margin": 1e-05, "adam": {"lr": 3e-05}}
- Maximum rollouts per run: 250
- Active clamp edge keepout: peg radius + rod radius + 0 mm, as boundary loss (weight 1000, smoothing 1 mm); evaluation requires the clamp edge clear of it.
- Penetration is recorded only. Tunneling rejection remains active.

| Scene | Method | Runs | Solved | Reached tolerance | Median rollouts to tolerance | Median RMS (mm) | Median rollouts | Final snaps | Infeasible | W excursions | Median final keepout clearance (mm) | Runs with an accepted iterate inside the keepout | Min final keepout clearance (mm) | Fragile |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | aimed20 | 5 | 5 | 5 | 1 | 1.157e-08 | 1 | 0 | 0 | 0 | 56 | 0/5 | 54.86 | 0 |
| S1 | aimed60 | 5 | 5 | 5 | 1 | 1.159e-08 | 1 | 0 | 0 | 0 | 56 | 0/5 | 55.97 | 0 |
| S1 | greedy | 1 | 1 | 0 | — | 1.971e-08 | 10.71 | 0 | 5 | 0 | 56 | — | 56 | — |
| S1 | nopegs | 5 | 0 | 0 | — | 6.626 | 209 | 0 | 0 | 0 | 54.6 | 0/5 | 52.29 | 0 |
| S1 | proxy_adam | 5 | 4 | 0 | — | 0.1401 | 250 | 0 | 0 | 0 | 55.88 | 0/5 | 55.37 | 0 |
| S1 | proxy_lbfgs | 5 | 4 | 2 | 79 | 0.138 | 145 | 0 | 16 | 0 | 55.76 | 0/5 | 51.25 | 1 |
| S1 | rates | 5 | 4 | 4 | 43 | 0.04176 | 48 | 0 | 0 | 0 | 56 | 0/5 | 55.68 | 1 |
| S1 | state_adam | 5 | 4 | 0 | — | 0.1819 | 250 | 0 | 0 | 0 | 56 | 0/5 | 55.42 | 0 |
| S1 | state_lbfgs | 5 | 4 | 4 | 21.5 | 0.04754 | 22 | 0 | 5 | 0 | 55.99 | 0/5 | 55.48 | 1 |
| S1 | tuned20 | 5 | 5 | 5 | 36 | 0.04556 | 36 | 0 | 0 | 0 | 56.01 | 0/5 | 54.87 | 0 |
| S1 | tuned60 | 5 | 5 | 5 | 36 | 0.04618 | 36 | 0 | 0 | 0 | 56.01 | 0/5 | 55.98 | 0 |
| S2 | aimed20 | 5 | 5 | 5 | 1 | 1.676e-08 | 1 | 0 | 0 | 0 | 22.72 | 0/5 | 18.49 | 0 |
| S2 | aimed60 | 5 | 5 | 5 | 1 | 2.128e-07 | 1 | 0 | 0 | 0 | 23.55 | 0/5 | 11.82 | 0 |
| S2 | greedy | 1 | 0 | 0 | — | 22.34 | 0.75 | 0 | 8 | 0 | 33.96 | — | 33.96 | — |
| S2 | nopegs | 5 | 0 | 0 | — | 6.626 | 126 | 0 | 0 | 0 | 19.94 | 0/5 | 15.37 | 0 |
| S2 | proxy_adam | 5 | 0 | 0 | — | 4.836 | 250 | 0 | 0 | 0 | 17.92 | 0/5 | 11.34 | 0 |
| S2 | proxy_lbfgs | 5 | 3 | 1 | 182 | 0.595 | 178 | 0 | 8 | 0 | 24.8 | 0/5 | 8.243 | 1 |
| S2 | rates | 5 | 4 | 4 | 36 | 0.04821 | 36 | 0 | 0 | 0 | 23.27 | 0/5 | 6.514 | 1 |
| S2 | state_adam | 5 | 4 | 2 | 102.5 | 0.1226 | 250 | 0 | 0 | 0 | 25.78 | 0/5 | 5.605 | 0 |
| S2 | state_lbfgs | 5 | 3 | 3 | 14 | 0.04536 | 22 | 0 | 3 | 0 | 25.8 | 0/5 | 5.833 | 1 |
| S2 | tuned20 | 5 | 4 | 4 | 35 | 0.04548 | 36 | 0 | 0 | 0 | 22.72 | 0/5 | 18.49 | 0 |
| S2 | tuned60 | 5 | 4 | 4 | 35 | 0.04611 | 36 | 0 | 0 | 0 | 23.55 | 0/5 | 11.95 | 0 |

Common e_fit = 0.000000 mm.

## S1 absolute RMS hits and median first-hit rollout

| Method | 5 mm | 1 mm | 0.3 mm | 0.1 mm | 0.05 mm |
|---|---:|---:|---:|---:|---:|
| aimed20 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 |
| aimed60 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 |
| greedy | 1/1 · 8.67 | 1/1 · 9.33 | 1/1 · 9.6 | 1/1 · 9.75 | 1/1 · 9.78 |
| nopegs | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| proxy_adam | 5/5 · 10 | 4/5 · 48.5 | 4/5 · 108 | 1/5 · 148 | 0/5 · — |
| proxy_lbfgs | 5/5 · 6 | 4/5 · 7.5 | 4/5 · 15.5 | 2/5 · 20 | 2/5 · 79 |
| rates | 5/5 · 6 | 5/5 · 9 | 5/5 · 21 | 5/5 · 40 | 4/5 · 43 |
| state_adam | 4/5 · 7 | 4/5 · 36.5 | 4/5 · 93.5 | 1/5 · 224 | 0/5 · — |
| state_lbfgs | 5/5 · 6 | 5/5 · 8 | 5/5 · 12 | 5/5 · 21 | 4/5 · 21.5 |
| tuned20 | 5/5 · 3 | 5/5 · 6 | 5/5 · 19 | 5/5 · 20 | 5/5 · 36 |
| tuned60 | 5/5 · 3 | 5/5 · 6 | 5/5 · 19 | 5/5 · 20 | 5/5 · 36 |

## S2 absolute RMS hits and median first-hit rollout

| Method | 5 mm | 1 mm | 0.3 mm | 0.1 mm | 0.05 mm |
|---|---:|---:|---:|---:|---:|
| aimed20 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 |
| aimed60 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 |
| greedy | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| nopegs | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| proxy_adam | 5/5 · 7 | 3/5 · 43 | 2/5 · 84 | 0/5 · — | 0/5 · — |
| proxy_lbfgs | 5/5 · 4 | 3/5 · 8 | 1/5 · 8 | 1/5 · 9 | 1/5 · 182 |
| rates | 5/5 · 6 | 5/5 · 11 | 5/5 · 19 | 4/5 · 23 | 4/5 · 36 |
| state_adam | 5/5 · 6 | 4/5 · 30 | 4/5 · 59 | 2/5 · 69.5 | 2/5 · 102.5 |
| state_lbfgs | 5/5 · 5 | 4/5 · 8 | 4/5 · 12.5 | 4/5 · 13.5 | 3/5 · 14 |
| tuned20 | 5/5 · 3 | 4/5 · 11 | 4/5 · 20.5 | 4/5 · 21.5 | 4/5 · 35 |
| tuned60 | 5/5 · 3 | 4/5 · 11 | 4/5 · 20.5 | 4/5 · 21.5 | 4/5 · 35 |

## Individual runs

| Scene | Method | Seed | Status | RMS (mm) | RMS − e_fit (mm) | Solved | Rollouts | Snaps | Infeasible | W violation | Peak penetration (mm) | Gap step | Target-side branch |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| S1 | H1 | 0 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | H1 | 1 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | H1 | 2 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | H1 | 3 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | H1 | 4 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | aimed20 | 0 | completed | 1.157e-08 | 1.157e-08 | True | 1 | 0 | 0 | 0.0 | 0.03255321917006171 | — | — |
| S1 | aimed20 | 1 | completed | 1.142e-08 | 1.142e-08 | True | 1 | 0 | 0 | 0.0 | 0.029674835594028365 | — | — |
| S1 | aimed20 | 2 | completed | 1.16e-08 | 1.16e-08 | True | 1 | 0 | 0 | 0.0 | 0.029695697538110327 | — | — |
| S1 | aimed20 | 3 | completed | 1.154e-08 | 1.154e-08 | True | 1 | 0 | 0 | 0.0 | 0.0302188563222755 | — | — |
| S1 | aimed20 | 4 | completed | 6.784e-08 | 6.784e-08 | True | 1 | 0 | 0 | 0.0 | 0.02987652400185392 | — | — |
| S1 | aimed60 | 0 | completed | 1.063e-08 | 1.063e-08 | True | 1 | 0 | 0 | 0.0 | 0.03255321917006171 | — | — |
| S1 | aimed60 | 1 | completed | 9.323e-07 | 9.323e-07 | True | 1 | 0 | 0 | 0.0 | 0.029674835594028365 | — | — |
| S1 | aimed60 | 2 | completed | 3.886e-09 | 3.886e-09 | True | 1 | 0 | 0 | 0.0 | 0.029816114907325192 | — | — |
| S1 | aimed60 | 3 | completed | 3.791e-08 | 3.791e-08 | True | 1 | 0 | 0 | 0.0 | 0.029627168950493304 | — | — |
| S1 | aimed60 | 4 | completed | 1.159e-08 | 1.159e-08 | True | 1 | 0 | 0 | 0.0 | 0.02987652400185392 | — | — |
| S1 | greedy | 0 | completed | 1.971e-08 | 1.971e-08 | True | 10.71 | 0 | 5 | 0.0 | 0.022614044978476466 | — | — |
| S1 | nopegs | 0 | completed | 14.36 | 14.36 | False | 119 | 0 | 0 | 0.0 | 0.030126755546276696 | — | — |
| S1 | nopegs | 1 | completed | 6.626 | 6.626 | False | 185 | 0 | 0 | 0.0 | 0.028533066907712734 | — | — |
| S1 | nopegs | 2 | completed | 6.626 | 6.626 | False | 247 | 0 | 0 | 0.0 | 0.02587709259111934 | — | — |
| S1 | nopegs | 3 | completed | 14.36 | 14.36 | False | 209 | 0 | 0 | 0.0 | 0.024035564441759333 | — | — |
| S1 | nopegs | 4 | completed | 6.626 | 6.626 | False | 250 | 0 | 0 | 0.0 | 0.02670532418818511 | — | — |
| S1 | proxy_adam | 0 | completed | 0.2007 | 0.2007 | True | 250 | 0 | 0 | 0.0 | 0.03337992788137942 | — | — |
| S1 | proxy_adam | 1 | completed | 0.05604 | 0.05604 | True | 250 | 0 | 0 | 0.0 | 0.03016803797738221 | — | — |
| S1 | proxy_adam | 2 | completed | 0.1401 | 0.1401 | True | 250 | 0 | 0 | 0.0 | 0.030581577438321128 | — | — |
| S1 | proxy_adam | 3 | completed | 1.418 | 1.418 | False | 250 | 0 | 0 | 0.0 | 0.029388403569908378 | — | — |
| S1 | proxy_adam | 4 | completed | 0.1015 | 0.1015 | True | 250 | 0 | 0 | 0.0 | 0.03002169076398234 | — | — |
| S1 | proxy_lbfgs | 0 | completed | 0.197 | 0.197 | True | 250 | 0 | 16 | 0.0 | 0.03309896437551918 | — | — |
| S1 | proxy_lbfgs | 1 | completed | 0.04872 | 0.04872 | True | 145 | 0 | 0 | 0.0 | 0.03029953596254617 | — | — |
| S1 | proxy_lbfgs | 2 | completed | 0.138 | 0.138 | True | 250 | 0 | 0 | 0.0 | 0.029206384232809135 | — | — |
| S1 | proxy_lbfgs | 3 | completed | 3.47 | 3.47 | False | 92 | 0 | 0 | 0.0 | 0.029762893378422473 | — | — |
| S1 | proxy_lbfgs | 4 | completed | 0.04979 | 0.04979 | True | 13 | 0 | 0 | 0.0 | 0.029496701949970755 | — | — |
| S1 | rates | 0 | completed | 0.03813 | 0.03813 | True | 48 | 0 | 0 | 0.0 | 0.0328192046923359 | — | — |
| S1 | rates | 1 | completed | 0.04161 | 0.04161 | True | 36 | 0 | 0 | 0.0 | 0.03013828676251551 | — | — |
| S1 | rates | 2 | completed | 0.04176 | 0.04176 | True | 70 | 0 | 0 | 0.0 | 0.02952080827356776 | — | — |
| S1 | rates | 3 | completed | 0.09518 | 0.09518 | False | 182 | 0 | 0 | 0.0 | 0.027683845731707457 | — | — |
| S1 | rates | 4 | completed | 0.04567 | 0.04567 | True | 38 | 0 | 0 | 0.0 | 0.029319287014363538 | — | — |
| S1 | state_adam | 0 | completed | 0.229 | 0.229 | True | 250 | 0 | 0 | 0.0 | 0.0331775868682993 | — | — |
| S1 | state_adam | 1 | completed | 0.1088 | 0.1088 | True | 250 | 0 | 0 | 0.0 | 0.02995121357146288 | — | — |
| S1 | state_adam | 2 | completed | 0.1819 | 0.1819 | True | 250 | 0 | 0 | 0.0 | 0.028605713339655697 | — | — |
| S1 | state_adam | 3 | completed | 16.01 | 16.01 | False | 250 | 0 | 0 | 0.0 | 0.019616861978540706 | — | — |
| S1 | state_adam | 4 | completed | 0.09077 | 0.09077 | True | 250 | 0 | 0 | 0.0 | 0.029548433471946606 | — | — |
| S1 | state_lbfgs | 0 | completed | 0.04754 | 0.04754 | True | 22 | 0 | 1 | 0.0 | 0.032894844044343424 | — | — |
| S1 | state_lbfgs | 1 | completed | 0.04808 | 0.04808 | True | 21 | 0 | 2 | 0.0 | 0.0301266706356218 | — | — |
| S1 | state_lbfgs | 2 | completed | 0.04062 | 0.04062 | True | 40 | 0 | 1 | 0.0 | 0.029485137034636344 | — | — |
| S1 | state_lbfgs | 3 | completed | 0.06632 | 0.06632 | False | 140 | 0 | 0 | 0.0 | 0.02785981646160479 | — | — |
| S1 | state_lbfgs | 4 | completed | 0.04546 | 0.04546 | True | 15 | 0 | 1 | 0.0 | 0.029332947016832978 | — | — |
| S1 | tuned20 | 0 | completed | 0.04556 | 0.04556 | True | 37 | 0 | 0 | 0.0 | 0.03255321917006171 | — | — |
| S1 | tuned20 | 1 | completed | 0.04549 | 0.04549 | True | 36 | 0 | 0 | 0.0 | 0.029674835594028365 | — | — |
| S1 | tuned20 | 2 | completed | 0.02812 | 0.02812 | True | 70 | 0 | 0 | 0.0 | 0.029695697538110327 | — | — |
| S1 | tuned20 | 3 | completed | 0.04618 | 0.04618 | True | 36 | 0 | 0 | 0.0 | 0.0302188563222755 | — | — |
| S1 | tuned20 | 4 | completed | 0.04649 | 0.04649 | True | 34 | 0 | 0 | 0.0 | 0.02987652400185392 | — | — |
| S1 | tuned60 | 0 | completed | 0.04481 | 0.04481 | True | 36 | 0 | 0 | 0.0 | 0.03255321917006171 | — | — |
| S1 | tuned60 | 1 | completed | 0.04505 | 0.04505 | True | 36 | 0 | 0 | 0.0 | 0.029674835594028365 | — | — |
| S1 | tuned60 | 2 | completed | 0.04883 | 0.04883 | True | 69 | 0 | 0 | 0.0 | 0.029774781852988375 | — | — |
| S1 | tuned60 | 3 | completed | 0.04618 | 0.04618 | True | 36 | 0 | 0 | 0.0 | 0.029676858422176405 | — | — |
| S1 | tuned60 | 4 | completed | 0.04649 | 0.04649 | True | 34 | 0 | 0 | 0.0 | 0.02987652400185392 | — | — |
| S2 | H1 | 0 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | H1 | 1 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | H1 | 2 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | H1 | 3 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | H1 | 4 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | aimed20 | 0 | completed | 1.243e-07 | 1.243e-07 | True | 1 | 0 | 0 | 0.0 | 0.0 | 62 | True |
| S2 | aimed20 | 1 | completed | 1.676e-08 | 1.676e-08 | True | 1 | 0 | 0 | 0.0 | 0.0 | 63 | True |
| S2 | aimed20 | 2 | completed | 6.655e-09 | 6.655e-09 | True | 1 | 0 | 0 | 0.0 | 0.00510961715459099 | 63 | True |
| S2 | aimed20 | 3 | completed | 2.861e-06 | 2.861e-06 | True | 1 | 0 | 0 | 0.0 | 0.0 | 65 | True |
| S2 | aimed20 | 4 | completed | 9.514e-09 | 9.514e-09 | True | 1 | 0 | 0 | 0.0 | 0.0 | 62 | True |
| S2 | aimed60 | 0 | completed | 1.03e-08 | 1.03e-08 | True | 1 | 0 | 0 | 0.0 | 0.0 | 61 | True |
| S2 | aimed60 | 1 | completed | 2.128e-07 | 2.128e-07 | True | 1 | 0 | 0 | 0.0 | 0.0 | 63 | True |
| S2 | aimed60 | 2 | completed | 1.388e-08 | 1.388e-08 | True | 1 | 0 | 0 | 0.0 | 0.00510961715459099 | 62 | True |
| S2 | aimed60 | 3 | completed | 1.53e-06 | 1.53e-06 | True | 1 | 0 | 0 | 0.0 | 0.0 | 63 | True |
| S2 | aimed60 | 4 | completed | 2.523e-07 | 2.523e-07 | True | 1 | 0 | 0 | 0.0 | 0.0 | 62 | True |
| S2 | greedy | 0 | completed | 22.34 | 22.34 | False | 0.75 | 0 | 8 | 0.0 | 0.0 | — | False |
| S2 | nopegs | 0 | completed | 6.626 | 6.626 | False | 122 | 0 | 0 | 0.0 | 0.0 | 61 | True |
| S2 | nopegs | 1 | completed | 6.626 | 6.626 | False | 103 | 0 | 0 | 0.0 | 0.0 | 64 | True |
| S2 | nopegs | 2 | completed | 6.626 | 6.626 | False | 165 | 0 | 0 | 0.0 | 0.0 | 61 | True |
| S2 | nopegs | 3 | completed | 14.36 | 14.36 | False | 126 | 0 | 0 | 0.0 | 0.0 | 62 | True |
| S2 | nopegs | 4 | completed | 14.36 | 14.36 | False | 131 | 0 | 0 | 0.0 | 0.0 | 63 | True |
| S2 | proxy_adam | 0 | completed | 4.836 | 4.836 | False | 250 | 0 | 0 | 0.0 | 0.05653252030611913 | 66 | True |
| S2 | proxy_adam | 1 | completed | 1.263 | 1.263 | False | 250 | 0 | 0 | 0.0 | 0.0 | 63 | True |
| S2 | proxy_adam | 2 | completed | 4.796 | 4.796 | False | 250 | 0 | 0 | 0.0 | 0.018435043826335595 | 65 | True |
| S2 | proxy_adam | 3 | completed | 5.859 | 5.859 | False | 250 | 0 | 0 | 0.0 | 0.023253298406560735 | 68 | True |
| S2 | proxy_adam | 4 | completed | 90.45 | 90.45 | False | 250 | 0 | 0 | 0.0 | 0.0 | 67 | True |
| S2 | proxy_lbfgs | 0 | completed | 1.234 | 1.234 | False | 90 | 0 | 2 | 0.0 | 0.0 | 61 | True |
| S2 | proxy_lbfgs | 1 | completed | 0.595 | 0.595 | True | 250 | 0 | 3 | 0.0 | 0.0 | 64 | True |
| S2 | proxy_lbfgs | 2 | completed | 1.258 | 1.258 | False | 175 | 0 | 2 | 0.0 | 0.004094530877206404 | 62 | True |
| S2 | proxy_lbfgs | 3 | completed | 0.364 | 0.364 | True | 178 | 0 | 1 | 0.0 | 0.0 | 63 | True |
| S2 | proxy_lbfgs | 4 | completed | 0.04153 | 0.04153 | True | 182 | 0 | 0 | 0.0 | 0.0 | 63 | True |
| S2 | rates | 0 | completed | 0.04924 | 0.04924 | True | 36 | 0 | 0 | 0.0 | 0.0 | 61 | True |
| S2 | rates | 1 | completed | 0.04142 | 0.04142 | True | 36 | 0 | 0 | 0.0 | 0.0 | 64 | True |
| S2 | rates | 2 | completed | 0.1056 | 0.1056 | False | 250 | 0 | 0 | 0.0 | 0.009655714764029988 | 61 | True |
| S2 | rates | 3 | completed | 0.04821 | 0.04821 | True | 37 | 0 | 0 | 0.0 | 0.0 | 62 | True |
| S2 | rates | 4 | completed | 0.03448 | 0.03448 | True | 21 | 0 | 0 | 0.0 | 0.0 | 63 | True |
| S2 | state_adam | 0 | completed | 0.04984 | 0.04984 | True | 117 | 0 | 0 | 0.0 | 0.0 | 61 | True |
| S2 | state_adam | 1 | completed | 0.1226 | 0.1226 | True | 250 | 0 | 0 | 0.0 | 0.0 | 64 | True |
| S2 | state_adam | 2 | completed | 0.2176 | 0.2176 | True | 250 | 0 | 0 | 0.0 | 0.008296388669188498 | 61 | True |
| S2 | state_adam | 3 | completed | 1.365 | 1.365 | False | 250 | 0 | 0 | 0.0 | 0.0 | 63 | True |
| S2 | state_adam | 4 | completed | 0.04385 | 0.04385 | True | 88 | 0 | 0 | 0.0 | 0.0 | 63 | True |
| S2 | state_lbfgs | 0 | completed | 0.04536 | 0.04536 | True | 14 | 0 | 1 | 0.0 | 0.0 | 61 | True |
| S2 | state_lbfgs | 1 | completed | 0.03948 | 0.03948 | True | 22 | 0 | 0 | 0.0 | 0.0 | 64 | True |
| S2 | state_lbfgs | 2 | completed | 0.08982 | 0.08982 | False | 250 | 0 | 1 | 0.0 | 0.009585008632857772 | 61 | True |
| S2 | state_lbfgs | 3 | completed | 1.311 | 1.311 | False | 250 | 0 | 1 | 0.0 | 0.0011009340827351777 | 63 | True |
| S2 | state_lbfgs | 4 | completed | 0.01388 | 0.01388 | True | 14 | 0 | 0 | 0.0 | 0.0 | 63 | True |
| S2 | tuned20 | 0 | completed | 0.0497 | 0.0497 | True | 34 | 0 | 0 | 0.0 | 0.0 | 62 | True |
| S2 | tuned20 | 1 | completed | 0.04548 | 0.04548 | True | 36 | 0 | 0 | 0.0 | 0.0 | 63 | True |
| S2 | tuned20 | 2 | completed | 0.04473 | 0.04473 | True | 74 | 0 | 0 | 0.0 | 0.00510961715459099 | 63 | True |
| S2 | tuned20 | 3 | completed | 1.311 | 1.311 | False | 214 | 0 | 0 | 0.0 | 0.0 | 65 | True |
| S2 | tuned20 | 4 | completed | 0.03226 | 0.03226 | True | 19 | 0 | 0 | 0.0 | 0.0 | 62 | True |
| S2 | tuned60 | 0 | completed | 0.04975 | 0.04975 | True | 34 | 0 | 0 | 0.0 | 0.0 | 61 | True |
| S2 | tuned60 | 1 | completed | 0.04551 | 0.04551 | True | 36 | 0 | 0 | 0.0 | 0.0 | 63 | True |
| S2 | tuned60 | 2 | completed | 0.04611 | 0.04611 | True | 80 | 0 | 0 | 0.0 | 0.00510961715459099 | 62 | True |
| S2 | tuned60 | 3 | completed | 1.311 | 1.311 | False | 192 | 0 | 0 | 0.0 | 0.0 | 63 | True |
| S2 | tuned60 | 4 | completed | 0.03226 | 0.03226 | True | 19 | 0 | 0 | 0.0 | 0.0 | 62 | True |

## Run details and figures

[Final topology, stopping reasons and trial failures](logs/individual_topology_and_rejections.csv)

[No-peg training and with-peg evaluation](logs/nopeg_ablation.csv)

[H1 directional derivatives](logs/H1_direction_errors.csv)

| Scene | Seed | Same branch | State median | Frozen median | Signs wrong (state/frozen) |
|---|---:|---:|---:|---:|---:|
| S1 | 0 | 4/4 | 1.42e-09 | 0.975 | 0/0 |
| S1 | 1 | 4/4 | 2.42e-10 | 0.649 | 0/1 |
| S1 | 2 | 4/4 | 1.04e-09 | 0.284 | 0/0 |
| S1 | 3 | 4/4 | 9.11e-10 | 0.473 | 0/0 |
| S1 | 4 | 4/4 | 3.93e-10 | 0.906 | 0/1 |
| S2 | 0 | 4/4 | 1.03e-09 | 0.95 | 0/1 |
| S2 | 1 | 4/4 | 1.33e-09 | 1.04 | 0/0 |
| S2 | 2 | 4/4 | 6.44e-10 | 0.0967 | 0/0 |
| S2 | 3 | 4/4 | 2.61e-09 | 0.704 | 0/2 |
| S2 | 4 | 4/4 | 5.32e-10 | 0.788 | 0/1 |

[Convergence](figures/convergence_rms.png)

- [S1_state_lbfgs_s0_initial_vs_final_clamp](figures/S1_state_lbfgs_s0_initial_vs_final_clamp.png)
- [S1_state_lbfgs_s1_initial_vs_final_clamp](figures/S1_state_lbfgs_s1_initial_vs_final_clamp.png)
- [S1_state_lbfgs_s2_initial_vs_final_clamp](figures/S1_state_lbfgs_s2_initial_vs_final_clamp.png)
- [S1_state_lbfgs_s3_initial_vs_final_clamp](figures/S1_state_lbfgs_s3_initial_vs_final_clamp.png)
- [S1_state_lbfgs_s4_initial_vs_final_clamp](figures/S1_state_lbfgs_s4_initial_vs_final_clamp.png)
- [S2_state_lbfgs_s0_initial_vs_final_clamp](figures/S2_state_lbfgs_s0_initial_vs_final_clamp.png)
- [S2_state_lbfgs_s1_initial_vs_final_clamp](figures/S2_state_lbfgs_s1_initial_vs_final_clamp.png)
- [S2_state_lbfgs_s2_initial_vs_final_clamp](figures/S2_state_lbfgs_s2_initial_vs_final_clamp.png)
- [S2_state_lbfgs_s3_initial_vs_final_clamp](figures/S2_state_lbfgs_s3_initial_vs_final_clamp.png)
- [S2_state_lbfgs_s4_initial_vs_final_clamp](figures/S2_state_lbfgs_s4_initial_vs_final_clamp.png)
- [S1_terminal_s0](figures/S1_terminal_s0.png)
- [S1_terminal_s1](figures/S1_terminal_s1.png)
- [S1_terminal_s2](figures/S1_terminal_s2.png)
- [S1_terminal_s3](figures/S1_terminal_s3.png)
- [S1_terminal_s4](figures/S1_terminal_s4.png)
- [S2_terminal_s0](figures/S2_terminal_s0.png)
- [S2_terminal_s1](figures/S2_terminal_s1.png)
- [S2_terminal_s2](figures/S2_terminal_s2.png)
- [S2_terminal_s3](figures/S2_terminal_s3.png)
- [S2_terminal_s4](figures/S2_terminal_s4.png)

## Review of the results (2026-12-17)

Checked by hand after the batch; the tables above are the batch's own (greedy: after the rerun).

### Unsolved runs of the main methods: why

| Scene | Method | Seed | Final RMS (mm) | Cause |
|---|---|---:|---:|---|
| S1 | state_lbfgs | 3 | 0.066 | fragile: replays land on the mirror branch (85.7 mm) |
| S1 | rates | 3 | 0.095 | fragile: as state_lbfgs s3 (85.7 mm) |
| S1 | proxy_lbfgs | 3 | 3.47 | fragile (all 4 replays 88.5 mm) and above 1 mm |
| S1 | proxy_adam | 3 | 1.42 | budget used, above 1 mm |
| S1 | state_adam | 3 | 16.0 | budget used; commands clipped (y 56 steps, phi 38) |
| S2 | state_lbfgs | 2 | 0.090 | fragile: replays on the mirror branch (85.8 mm) |
| S2 | rates | 2 | 0.106 | fragile: as state_lbfgs s2 |
| S2 | proxy_lbfgs | 2 | 1.26 | fragile (87.3 mm) and above 1 mm |
| S2 | state_lbfgs | 3 | 1.311 | budget used at the workspace bound (y clipped 8 steps) |
| S2 | tuned20 / tuned60 | 3 | 1.311 | the same optimum, y at the bound (10 / 15 steps) |
| S2 | state_adam | 3 | 1.365 | budget used, y at the bound (6 steps) |
| S2 | proxy_lbfgs | 0 | 1.23 | line search stalled |
| S2 | proxy_adam | 0-4 | 1.26-90.4 | budget used; phi at its bound +-1.3 in 3 runs (30-46 steps), s4 on the mirror branch |

**Fragile runs (robust = False).** The rod's out-of-plane bow has two mirror states: the target
bows to one side, and the same commands with the bow on the other side end about 86 mm from
it. Every fragile run passes through y = 0 at the rod's middle node during the motion (S1 at
step 44, S2 at step 35), and which side the bow takes there decides the final shape; the
robustness replays (commands moved by 10 um / 10 urad) flip it. Two kinds:

- S1 (state_lbfgs s3, rates s3): a numerical branch choice. The mid node goes from y = -0.23 /
  +1.3 mm to +8.5 / +7.3 mm in one step; following the same step in 20 substeps, the rod
  passes y = 0 continuously and ends at -7.7 / -6.7 mm. Every state on the way is stable
  (smallest eigenvalue >= 5e-5) and the step has no energy descent, so neither the snap rule
  nor the slip rule sees the jump. The trained motion relies on the coarse step's choice; the
  robustness check rejects it, as it should.
- S2 (state_lbfgs s2, rates s2): physical. The 40-substep path agrees with the single step
  (mid y -0.53 -> +8.13 mm, passing within 0.02 mm of y = 0): the motion crosses the symmetric
  state itself, where a 10 um change of the commands picks the side.

**Seed 3.** Both scenes' hard seed. In S2, three methods (state_lbfgs, tuned20, tuned60) stop at
the same 1.311 mm with the gripper's y on its +-1.5 cm bound: the y limit is what keeps them
above 1 mm (S2's designed motion itself runs at y = +15 mm).

**proxy_adam on S2 (0/5).** The frozen-tangent gradient is far from the true one (H1: proxy
median relative error 0.10-1.04 per seed, state 6e-10-3e-9), and Adam pushes phi into its
+-1.3 bound.

### Greedy: rerun in the workspace box (S1 1/1, S2 0/1)

The first greedy runs failed `in_workspace` only: greedy moved all six gripper coordinates
without the workspace box and wound the yaw up (S1 to -4.5 rad over 447 steps, S2 to -16.7 rad),
while the learned methods project onto the box (in P v3 greedy moved x, z, phi only). Greedy now
keeps the gripper in the same box (src/greedy_control.py `bounds`, set by train_shape greedy;
commit 7e2a2bc), and the two greedy jobs were rerun (13:31; the other 110 kept):

- S1: 357 steps, RMS 3e-8 mm, admissible, solved -- the straight-move scene is solvable greedily.
- S2: stalls after 25 steps at 22.3 mm with the yaw on its bound (-1.3); admissible, not solved.

### aimed20 / aimed60 (5/5, ~1e-8 mm)

The aimed end-pose ablation is given the designed end pose: the target is the equilibrium at that
pose, reached from every initialization without a branch change, so one rollout solves it (as in
v2, where S1 aimed was 5/5 and S2 aimed20 5/5, aimed60 3/5). It is a reference that knows the
answer, not a method.

### nopegs (0/5)

Trained without the pegs and evaluated with them: 6.6 mm (S1 s1, s2, s4; S2 s0-s2) or 14.4 mm
(S1 s0, s3; S2 s3, s4) -- the pegs matter, as intended.

### H1

State gradient against central differences: median relative error 2e-10 to 3e-9 per seed (max
1.7e-8), 4/4 directions on the same branch in every seed; frozen-tangent proxy 0.10-1.04.
