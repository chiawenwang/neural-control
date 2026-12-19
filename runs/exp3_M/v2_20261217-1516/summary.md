# Experiment 3 -- homotopy step count M (v2_20261217-1516)

S1 (terminal, native M=100) and P1 (path, native M=200) of the v3 batches, as their H1 gradient checks; M changes only the step count (lambda in [0,1], dlam=1/M), xi / u0 / start equilibrium / scene fixed (fingerprints compared across M). No training.

- P1 reference: the M=200 reference p(k/200) is kept; other M sample the cubic spline (scipy CubicSpline, not-a-knot) through p(0)=m0 (start mid node) and those points; loss sum_k dlam |x_mid,k - p(lambda_k)|^2, dlam=1/M.
- C: Newton tol x0.001; state = online (Algorithm 1), frozen = reverse; directions of the checks (seed+77). Off-branch: snap steps, per-peg contact onset or final RMS (> 10 h|grad|/(2 rms)) differ from the base rollout.
- D, E: training tolerance, seed 0. E: one process, BLAS threads 1.

## Reproduction of the batch checks (native M, h = 1e-6)

Values (fd, state, frozen) by relative, their errors against fd by absolute difference; tolerance 1e-06, or 0.001 where the batch ran another Python / NumPy (S1: the S v3 batch ran Python 3.13 / NumPy 2.4; the state gradient's error against fd is ~1e-9 in both).

| scene | seed | M | pass | max diff | tolerance |
|---|---|---|---|---|---|
| P1 | 0 | 200 | yes | 0.00e+00 | 1e-06 |
| P1 | 1 | 200 | yes | 0.00e+00 | 1e-06 |
| P1 | 2 | 200 | yes | 0.00e+00 | 1e-06 |
| P1 | 3 | 200 | yes | 0.00e+00 | 1e-06 |
| P1 | 4 | 200 | yes | 0.00e+00 | 1e-06 |
| S1 | 0 | 100 | yes | 5.20e-05 | 0.001 |
| S1 | 1 | 100 | yes | 9.27e-05 | 0.001 |
| S1 | 2 | 100 | yes | 2.95e-06 | 0.001 |
| S1 | 3 | 100 | yes | 3.73e-06 | 0.001 |
| S1 | 4 | 100 | yes | 9.71e-06 | 0.001 |

Failed base rollouts: P1 s2 M50: reverse_state: snap at step 31 (descent); P1 s2 M100: reverse_state: snap at step 63 (descent); P1 s2 M400: reverse_state: unstable at step 254

## C -- refinement (median [min, max] over seeds)

| scene | M | seeds | rms [mm] | snaps | ‖∇̂L−∇L‖/‖∇L‖ | angle [deg] | e_rate median | bound/actual | max ‖D_j−D_k‖ | state rel err (best h) | frozen rel err (1e-6) | bias vs finest M | final max node diff vs finest [mm] | off-branch | max ‖g_online−g_reverse‖/‖g_reverse‖ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | 50 | 4 | 0.615 [0.612, 0.621] | 0 | 0.239 [0.209, 0.256] | 13.5 [11.7, 14.8] | 0.182 [0.162, 0.216] | 7.39e+03 [6.9e+03, 1.01e+04] | 244 [219, 301] | 5.8e-09 [1.0e-09, 1.3e-08] | 0.17 [0.114, 1.85] | 1 [1, 1] | 1.93 [1.77, 2.01] | 3 | 1.1e-12 |
| P1 | 100 | 4 | 0.586 [0.583, 0.601] | 0 | 0.374 [0.312, 1.93] | 13.3 [10.8, 71.2] | 0.29 [0.285, 0.795] | 1.55e+04 [1.21e+04, 1.74e+04] | 539 [497, 656] | 1.8e-08 [1.1e-09, 8.3e-08] | 0.347 [0.18, 1.1] | 1 [1, 1] | 0.83 [0.761, 0.861] | 0 | 2.2e-12 |
| P1 | 200 | 5 | 0.579 [0.575, 2.36] | 0 | 6.05 [0.613, 1.24e+03] | 57.3 [18.1, 131.4] | 1.07 [0.606, 3.56] | 1.64e+04 [8.54e+03, 1.54e+05] | 1.34e+03 [1.19e+03, 3.8e+03] | 2.8e-07 [1.3e-08, 1.2e-02] | 3.58 [0.733, 1.21e+03] | 1 [0.997, 1] | 0.277 [0.254, 0.287] | 16 | 6.2e-08 |
| P1 | 400 | 4 | 0.577 [0.573, 0.608] | 0 | 692 [432, 895] | 150.6 [73.4, 160.1] | 3.57 [3.55, 3.58] | 1.4e+05 [1.05e+05, 3.92e+05] | 3.47e+03 [2.64e+03, 9.6e+03] | 4.5e-04 [3.5e-04, 8.0e-04] | 577 [433, 789] | 0 [0, 0] | 0 [0, 0] | 5 | 2.7e-09 |
| S1 | 50 | 5 | 11.1 [8.96, 13.6] | 0 | 0.449 [0.372, 0.629] | 24.7 [19.2, 35.3] | 0.428 [0.421, 0.568] | 307 [141, 364] | 104 [92.8, 183] | 6.1e-10 [3.6e-10, 7.4e-10] | 0.64 [0.292, 1.01] | 0.0519 [0.0337, 0.186] | 0.635 [0.212, 0.947] | 0 | 6.1e-12 |
| S1 | 100 | 5 | 11.4 [9.16, 13.7] | 0 | 0.476 [0.384, 0.62] | 24.7 [18.9, 35.2] | 0.429 [0.405, 0.566] | 308 [144, 603] | 182 [147, 368] | 6.1e-10 [3.3e-10, 1.4e-09] | 0.649 [0.284, 0.975] | 0.0253 [0.0156, 0.102] | 0.272 [0.0909, 0.434] | 0 | 1.2e-11 |
| S1 | 200 | 5 | 11.5 [9.26, 13.7] | 0 | 0.478 [0.381, 0.618] | 24.8 [18.9, 35.2] | 0.429 [0.405, 0.566] | 276 [139, 603] | 316 [221, 406] | 2.7e-10 [2.0e-10, 1.4e-09] | 0.658 [0.285, 0.97] | 0.00688 [0.00454, 0.0406] | 0.0906 [0.0303, 0.143] | 0 | 8.6e-12 |
| S1 | 400 | 5 | 11.6 [9.32, 13.7] | 0 | 0.478 [0.373, 0.617] | 24.8 [18.8, 35.2] | 0.429 [0.408, 0.566] | 255 [138, 576] | 315 [238, 406] | 8.0e-10 [5.6e-10, 3.1e-09] | 0.663 [0.287, 0.969] | 0 [0, 0] | 0 [0, 0] | 0 | 7.5e-12 |

Bound holds in every run: True; same inputs across M (fingerprints): True

Online vs reverse state gradient, ‖g_online−g_reverse‖/‖g_reverse‖ > 1e-10: **P1 s0 M400: 2.69e-09**; **P1 s2 M200: 6.23e-08**; **P1 s3 M400: 2.54e-09**; **P1 s4 M200: 8.02e-09**; **P1 s4 M400: 3.51e-10**

State-gradient relative error vs central differences, median over directions and seeds, per h:

| scene | M | h=1e-04 | h=1e-05 | h=1e-06 | h=1e-07 | h=1e-08 |
|---|---|---|---|---|---|---|
| P1 | 50 | 1.0e-06 [8.3e-07, 2.1e-06] | 2.1e-08 [9.7e-09, 3.2e-08] | 6.0e-09 [1.0e-09, 2.2e-08] | 7.6e-09 [1.2e-09, 1.8e-08] | 2.0e-08 [2.6e-09, 5.0e-08] |
| P1 | 100 | 4.3e-06 [6.6e-07, 1.1e-05] | 9.7e-08 [6.0e-09, 1.3e-07] | 1.8e-08 [1.1e-09, 9.0e-08] | 1.9e-08 [1.4e-09, 1.0e-07] | 3.9e-08 [1.1e-08, 8.3e-08] |
| P1 | 200 | 4.0e-06 [1.9e-06, 1.1e+00] | 2.5e-07 [2.8e-08, 4.3e-01] | 2.8e-07 [1.3e-08, 1.2e-02] | 2.8e-07 [1.3e-08, 3.1e-02] | 2.9e-07 [3.5e-08, 2.7e+00] |
| P1 | 400 | 8.0e-04 [3.7e-04, 1.4e-03] | 5.1e-04 [3.5e-04, 1.5e-03] | 4.4e-03 [3.3e-03, 7.0e-03] | 4.7e-02 [6.2e-03, 8.6e-02] | 4.5e+00 [1.7e-01, 1.0e+02] |
| S1 | 50 | 1.9e-06 [7.9e-08, 3.7e-06] | 1.9e-08 [7.4e-10, 3.7e-08] | 6.1e-10 [3.6e-10, 1.9e-09] | 4.0e-09 [2.4e-09, 6.4e-09] | 7.1e-08 [6.3e-09, 1.2e-07] |
| S1 | 100 | 1.1e-06 [1.3e-07, 5.1e-06] | 1.1e-08 [1.4e-09, 5.1e-08] | 6.1e-10 [3.3e-10, 2.1e-09] | 6.1e-09 [1.4e-09, 1.2e-08] | 4.3e-08 [1.9e-08, 6.0e-08] |
| S1 | 200 | 1.0e-06 [1.5e-07, 1.9e-05] | 1.0e-08 [1.4e-09, 1.9e-07] | 2.7e-10 [2.0e-10, 2.0e-09] | 5.2e-09 [1.4e-09, 1.0e-08] | 5.2e-08 [1.6e-08, 1.2e-07] |
| S1 | 400 | 9.3e-07 [8.7e-08, 2.3e-05] | 9.1e-09 [9.3e-10, 2.3e-07] | 8.0e-10 [5.6e-10, 3.1e-09] | 5.9e-09 [1.8e-09, 7.1e-09] | 6.6e-08 [1.6e-08, 8.1e-08] |

## Perturbed rollouts off the base branch

- P1 s2 M200 dir 0 h=1e-04: +None -None unstable at step 137 snap at step 127 (descent)
- P1 s2 M200 dir 0 h=1e-05: +None -None snap at step 127 (descent) unstable at step 127
- P1 s2 M200 dir 1 h=1e-04: +None -None  snap at step 127 (descent)
- P1 s2 M200 dir 1 h=1e-05: +None -None snap at step 137 (descent) snap at step 127 (descent)
- P1 s2 M200 dir 1 h=1e-07: +None -None  unstable at step 137
- P1 s2 M200 dir 2 h=1e-04: +None -None snap at step 137 (descent) snap at step 127 (descent)
- P1 s2 M200 dir 2 h=1e-05: +None -None unstable at step 137 snap at step 127 (descent)
- P1 s2 M200 dir 2 h=1e-08: +None -None  unstable at step 127
- P1 s2 M200 dir 3 h=1e-04: +None -None snap at step 127 (descent) snap at step 127 (descent)
- P1 s2 M200 dir 3 h=1e-05: +None -None unstable at step 127 unstable at step 127
- P1 s3 M200 dir 0 h=1e-04: +{'snaps': True, 'onset': False, 'rms': True} -{'snaps': True, 'onset': True, 'rms': True}
- P1 s3 M200 dir 0 h=1e-05: +{'snaps': True, 'onset': False, 'rms': True} -{'snaps': True, 'onset': True, 'rms': True}
- P1 s3 M200 dir 1 h=1e-04: +{'snaps': True, 'onset': False, 'rms': True} -{'snaps': True, 'onset': True, 'rms': True}
- P1 s3 M200 dir 2 h=1e-04: +{'snaps': True, 'onset': False, 'rms': True} -{'snaps': True, 'onset': True, 'rms': True}
- P1 s3 M200 dir 3 h=1e-04: +{'snaps': True, 'onset': True, 'rms': True} -{'snaps': True, 'onset': False, 'rms': True}
- P1 s3 M200 dir 3 h=1e-05: +{'snaps': True, 'onset': True, 'rms': True} -{'snaps': True, 'onset': False, 'rms': True}
- P1 s3 M400 dir 0 h=1e-04: +{'snaps': True, 'onset': False, 'rms': True} -{'snaps': True, 'onset': True, 'rms': True}
- P1 s3 M400 dir 2 h=1e-04: +{'snaps': True, 'onset': False, 'rms': True} -{'snaps': True, 'onset': True, 'rms': True}
- P1 s3 M400 dir 3 h=1e-04: +{'snaps': True, 'onset': True, 'rms': True} -{'snaps': True, 'onset': False, 'rms': True}
- P1 s4 M400 dir 1 h=1e-04: +{'snaps': True, 'onset': True, 'rms': True} -{'snaps': True, 'onset': False, 'rms': True}
- P1 s4 M400 dir 2 h=1e-04: +{'snaps': True, 'onset': False, 'rms': True} -{'snaps': True, 'onset': True, 'rms': True}
- P1 s4 M50 dir 0 h=1e-04: +{'snaps': True, 'onset': False, 'rms': True} -{'snaps': True, 'onset': True, 'rms': True}
- P1 s4 M50 dir 1 h=1e-04: +{'snaps': True, 'onset': False, 'rms': True} -{'snaps': True, 'onset': True, 'rms': True}
- P1 s4 M50 dir 2 h=1e-04: +{'snaps': True, 'onset': True, 'rms': True} -{'snaps': True, 'onset': False, 'rms': True}

## D -- peak memory (seed 0, MiB; tracemalloc, started after the setup)

ru_maxrss is kept only as raw values in D_memory.csv and is not used for conclusions (a process high-water mark, usually already set by the setup's initial approach).

| scene | M | impl | peak (rollout+grad) | above mech | retained after rollout | grad pass above retained | theory |
|---|---|---|---|---|---|---|---|
| P1 | 50 | mech | 0.99 | 0.00 | 0.30 |  | 0.30 |
| P1 | 50 | online | 1.24 | 0.25 | 0.59 |  | 0.55 |
| P1 | 50 | reverse_state | 6.59 | 5.60 | 6.02 | 0.38 | 6.01 |
| P1 | 50 | reverse_frozen | 6.59 | 5.60 | 6.02 | 0.38 | 6.01 |
| P1 | 100 | mech | 1.00 | 0.00 | 0.31 |  | 0.31 |
| P1 | 100 | online | 1.26 | 0.25 | 0.60 |  | 0.55 |
| P1 | 100 | reverse_state | 12.43 | 11.43 | 11.86 | 0.53 | 11.93 |
| P1 | 100 | reverse_frozen | 12.44 | 11.44 | 11.86 | 0.53 | 11.93 |
| P1 | 200 | mech | 1.01 | 0.00 | 0.32 |  | 0.32 |
| P1 | 200 | online | 1.26 | 0.25 | 0.59 |  | 0.55 |
| P1 | 200 | reverse_state | 24.56 | 23.55 | 23.53 | 1.03 | 23.77 |
| P1 | 200 | reverse_frozen | 24.56 | 23.55 | 23.53 | 1.03 | 23.77 |
| P1 | 400 | mech | 1.04 | 0.00 | 0.35 |  | 0.33 |
| P1 | 400 | online | 1.35 | 0.32 | 0.60 |  | 0.55 |
| P1 | 400 | reverse_state | 48.91 | 47.87 | 46.88 | 2.02 | 47.45 |
| P1 | 400 | reverse_frozen | 48.90 | 47.86 | 46.87 | 2.02 | 47.45 |
| P1 | 800 | mech | 1.24 | 0.00 | 0.39 |  | 0.37 |
| P1 | 800 | online | 1.39 | 0.15 | 0.60 |  | 0.55 |
| P1 | 800 | reverse_state | 97.57 | 96.33 | 93.56 | 4.01 | 94.81 |
| P1 | 800 | reverse_frozen | 97.58 | 96.34 | 93.57 | 4.01 | 94.81 |
| S1 | 50 | mech | 0.93 | 0.00 | 0.24 |  | 0.30 |
| S1 | 50 | online | 1.19 | 0.26 | 0.53 |  | 0.55 |
| S1 | 50 | reverse_state | 0.99 | 0.06 | 0.30 | 0.38 | 0.35 |
| S1 | 50 | reverse_frozen | 6.54 | 5.61 | 5.96 | 0.38 | 6.01 |
| S1 | 100 | mech | 0.95 | 0.00 | 0.26 |  | 0.31 |
| S1 | 100 | online | 1.20 | 0.25 | 0.54 |  | 0.55 |
| S1 | 100 | reverse_state | 1.06 | 0.11 | 0.36 | 0.54 | 0.50 |
| S1 | 100 | reverse_frozen | 12.38 | 11.44 | 11.81 | 0.54 | 11.93 |
| S1 | 200 | mech | 0.97 | 0.00 | 0.28 |  | 0.32 |
| S1 | 200 | online | 1.21 | 0.24 | 0.54 |  | 0.55 |
| S1 | 200 | reverse_state | 1.53 | 0.56 | 0.49 | 1.04 | 0.80 |
| S1 | 200 | reverse_frozen | 24.51 | 23.54 | 23.47 | 1.04 | 23.77 |
| S1 | 400 | mech | 0.98 | 0.00 | 0.29 |  | 0.33 |
| S1 | 400 | online | 1.23 | 0.25 | 0.54 |  | 0.55 |
| S1 | 400 | reverse_state | 2.75 | 1.77 | 0.71 | 2.05 | 1.40 |
| S1 | 400 | reverse_frozen | 48.85 | 47.88 | 46.81 | 2.05 | 47.45 |
| S1 | 800 | mech | 1.24 | 0.00 | 0.34 |  | 0.37 |
| S1 | 800 | online | 1.27 | 0.04 | 0.54 |  | 0.55 |
| S1 | 800 | reverse_state | 5.23 | 4.00 | 1.18 | 4.05 | 2.59 |
| S1 | 800 | reverse_frozen | 97.55 | 96.31 | 93.49 | 4.05 | 94.81 |

## E -- timing (seed 0, single process, BLAS threads 1; median [IQR] s)

| scene | M | impl | n | total | mechanics | gradient | Newton it/step | factorizations mech/grad | triangular solves mech/grad | load before/after |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 | 50 | online | 5 | 0.666 [0.015] | 0.641 [0.014] | 0.0250 [0.0006] | 2.94 | 247/0 | 394/100 | 1.88/2.13 |
| P1 | 50 | reverse_state | 5 | 0.672 [0.013] | 0.658 [0.013] | 0.0142 [0.0003] | 2.94 | 247/50 | 394/100 | 1.88/2.13 |
| P1 | 50 | reverse_frozen | 5 | 0.659 [0.015] | 0.646 [0.015] | 0.0141 [0.0002] | 2.94 | 247/50 | 394/100 | 1.88/2.13 |
| P1 | 100 | online | 5 | 1.064 [0.022] | 1.014 [0.021] | 0.0497 [0.0010] | 2.04 | 404/0 | 608/200 | 2.13/2.11 |
| P1 | 100 | reverse_state | 5 | 1.049 [0.010] | 1.021 [0.010] | 0.0284 [0.0003] | 2.04 | 404/100 | 608/200 | 2.13/2.11 |
| P1 | 100 | reverse_frozen | 5 | 1.064 [0.012] | 1.036 [0.012] | 0.0285 [0.0002] | 2.04 | 404/100 | 608/200 | 2.13/2.11 |
| P1 | 200 | online | 5 | 1.840 [0.016] | 1.743 [0.015] | 0.0978 [0.0013] | 1.57 | 714/0 | 1028/400 | 1.49/1.96 |
| P1 | 200 | reverse_state | 5 | 1.817 [0.026] | 1.761 [0.029] | 0.0563 [0.0020] | 1.57 | 714/200 | 1028/400 | 1.49/1.96 |
| P1 | 200 | reverse_frozen | 5 | 1.810 [0.025] | 1.755 [0.021] | 0.0566 [0.0019] | 1.57 | 714/200 | 1028/400 | 1.49/1.96 |
| P1 | 400 | online | 5 | 4.012 [0.014] | 3.360 [0.005] | 0.6527 [0.0025] | 1.48 | 1392/0 | 1984/800 | 2.10/2.35 |
| P1 | 400 | reverse_state | 5 | 3.990 [0.014] | 3.878 [0.016] | 0.1129 [0.0013] | 1.48 | 1392/400 | 1984/800 | 2.10/2.35 |
| P1 | 400 | reverse_frozen | 5 | 3.994 [0.005] | 3.880 [0.002] | 0.1135 [0.0004] | 1.48 | 1392/400 | 1984/800 | 2.10/2.35 |
| S1 | 50 | online | 5 | 0.765 [0.003] | 0.745 [0.003] | 0.0193 [0.0002] | 3.58 | 279/0 | 458/2 | 2.73/2.35 |
| S1 | 50 | reverse_state | 5 | 0.750 [0.007] | 0.744 [0.007] | 0.0060 [0.0001] | 3.58 | 279/1 | 458/2 | 2.73/2.35 |
| S1 | 50 | reverse_frozen | 5 | 0.761 [0.004] | 0.746 [0.002] | 0.0143 [0.0003] | 3.58 | 279/50 | 458/100 | 2.73/2.35 |
| S1 | 100 | online | 5 | 1.299 [0.007] | 1.260 [0.007] | 0.0387 [0.0004] | 2.82 | 482/0 | 764/2 | 2.69/2.73 |
| S1 | 100 | reverse_state | 5 | 1.267 [0.008] | 1.255 [0.008] | 0.0114 [0.0002] | 2.82 | 482/1 | 764/2 | 2.69/2.73 |
| S1 | 100 | reverse_frozen | 5 | 1.295 [0.020] | 1.267 [0.019] | 0.0277 [0.0001] | 2.82 | 482/100 | 764/200 | 2.69/2.73 |
| S1 | 200 | online | 5 | 2.205 [0.014] | 2.129 [0.013] | 0.0760 [0.0007] | 2.18 | 836/0 | 1272/2 | 2.24/1.76 |
| S1 | 200 | reverse_state | 5 | 2.159 [0.008] | 2.137 [0.008] | 0.0232 [0.0005] | 2.18 | 836/1 | 1272/2 | 2.24/1.76 |
| S1 | 200 | reverse_frozen | 5 | 2.200 [0.007] | 2.144 [0.007] | 0.0558 [0.0001] | 2.18 | 836/200 | 1272/400 | 2.24/1.76 |
| S1 | 400 | online | 5 | 3.457 [0.036] | 3.308 [0.035] | 0.1510 [0.0021] | 1.38 | 1350/0 | 1900/2 | 1.79/1.63 |
| S1 | 400 | reverse_state | 5 | 3.394 [0.023] | 3.349 [0.025] | 0.0465 [0.0007] | 1.38 | 1350/1 | 1900/2 | 1.79/1.63 |
| S1 | 400 | reverse_frozen | 5 | 3.462 [0.032] | 3.351 [0.036] | 0.1111 [0.0010] | 1.38 | 1350/400 | 1900/800 | 1.79/1.63 |
