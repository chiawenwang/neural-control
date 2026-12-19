# Experiment 3 v3: performance of the state-based gradient

Parts A (bias along the training), B (refinement in mid-training), C (memory against M and N), D (vanilla BPTT). Inputs: the v3 batches runs/exp1_S/v3_20261217-1217 and runs/exp2_P/v3_20261217-0214, each scene in its batch's interpreter (config/environment.json).

Run with scripts/exp3_M/run_exp3_v3.sh; see scripts/exp3_M/exp3_v3.py for the definitions. `python scripts/exp3_M/exp3_v3.py report --dir <this dir>` rebuilds the CSVs and summary.md.

## Run history

| part | commit | notes |
|---|---|---|
| A.1 training rerun (`train/`) | 7438024 | 20 runs, each scene in its batch's interpreter; accepted iterates identical to the v3 batches (`raw/train_check.json`: max difference 0, same stops) |
| A, B | 8c48363 | |
| C | 82bf190 | one job at a time |
| D accuracy, item 6, memory N = 31, 61 and N = 121 up to M = 200 (a) | 82bf190 | the next job, full BPTT tape at N = 121, M = 200, setting (b), outgrew the RAM (estimated 6-7 GB; M = 100 took 3.4 GB) and froze the machine |
| D, the rest | 07b15c9, `EXP3_TAPE_CAP_GIB=1` | tape capped at 1 GiB (that job is reported as > 1 GiB); 13 accuracy jobs rerun: at the Newton tolerance x1e-3 the last iteration (~1e-12) had been taken for a regularized one (rounding) |
| D timing | 07b15c9 | alone on the machine (load average 1.0-1.4) |

## What the data supports (and what it does not)

- **A.** The frozen tangent is not a small perturbation of the exact gradient where the optimizer uses it:
  relative difference 0.25-0.5 and angles 14-31 deg (medians) at task errors of 10-30 mm, rising again near the
  minimum (S2 0.9 / 57 deg, P1 1.9 / 32 deg, P2 2.4 deg below 1 mm), and 10 points with a negative inner
  product. The exact gradient matches central differences to 1e-10-1e-7 (median) wherever the perturbed
  rollouts stay on the base branch. P1's hold initialization is the control (2.5e-15). Not supported: a relative
  difference at S2 s3's last iterates (the exact gradient is 1.5e-14 there: a stationary point of the box-
  constrained problem, y and yaw of the last command on their bounds; training stalled at 1.31 mm).
- **B.** The bias does not go away with M: P1 s0, s1, s4 0.164-0.175 at every M (distance to M = 400
  0.035 -> 0.005), P2 0.14-0.18 at M = 50 rising to 0.18-0.32 at M = 400, S1 0.37-0.63, S2 0.39-0.56 (M >= 100).
  The bound holds everywhere but is loose (x140-770 on S, x1e3-5e3 on P). Failures stay in the table: P1 s2,
  s3 snap at M = 50, 100 and are unstable at M = 400 (s2) / 200 (s3) under the tighter tolerance; S2 s3, s4 at
  M = 50 end on the mirror out-of-plane branch (mid node y -80 / -58 mm against +65 / +55 mm), so their
  distances to M = 400 compare different branches. Proposition 3: max ||D_k|| saturates once M resolves the
  stiffness dip (e.g. S1 s0 74 -> 347 -> 333 -> 333), except S2 s0 and s3, where it grows 2.9x and 2.3x from
  M = 200 to 400; with one doubling we cannot tell proportional growth from a dip resolved late, so the
  summary lists them as places where Proposition 3 does not apply.
- **C.** Ours (online) stays at 1.2 / 3.2 / 12.2 MiB for N = 31 / 61 / 121 at every M (at most 0.4 / 0.6 / 2.0 MiB
  above the rollout without gradient); the reverse implementations grow linearly, 98 / 368 / 1440 MiB at M = 800,
  within 3 % of the theoretical value.
- **D.** With the paper's solver (a), BPTT through every Newton iteration agrees with ours to 3e-8-6e-6 at the
  training tolerance and 2e-12-9e-8 at x1e-3, where both agree with central differences to ~1e-9. Its tape
  costs 21-28 MiB at M = 50 and 195-213 MiB at M = 800 (N = 31), 1.3 GB at N = 121 (M = 100), against
  1.2-1.4 MiB (26 MiB at N = 121) for ours; reassembling the Hessians in the reverse pass brings it to
  1.7-8 MiB at 1.2x the time of the stored tape. Rollout plus gradient take 2.3-2.5x ours (a) and 2.0-2.2x (b);
  2.4-3.0x with reassembly. Caveats: this BPTT is hand-written NumPy, the Hessian's directional derivative by
  central differences (two extra assemblies per iteration); a step with substeps or a descent is not covered
  (P1 s2, s3 at the point of B, and P1 at N = 61, 121: the motion of the point of B, trained at N = 31,
  needs 64 substeps in one step there), so those runs have memory numbers but no BPTT gradient.
- **D item 6.** In setting (b) at the training tolerance BPTT's gradient on S1 is off by up to 1e45 (seeds 2,
  3; 5e30 at s0, M = 50), while at x1e-3 it agrees with ours to 4e-12-6e-10. The code is not the cause: started
  without prediction, a step takes up to 44 Newton iterations through indefinite Hessians (18 of 44 at step 47),
  each iteration's Jacobian has norm 1e2-1e5 (confirmed against central differences of the iteration map with
  the step length fixed, median relative difference 2e-2: the simulator's J is the Jacobian of the residual
  only at the committed state, 1e-5 off elsewhere), and at the training tolerance the last quadratic iterations
  do not shrink their product back (x2.3e10 in one step). The simulator itself shows no such sensitivity over
  the same 1-3 steps (central differences <= 3e-3 at h = 1e-5, tolerance noise below): the step lengths are not
  constants. So the large number is a property of differentiating a truncated, damped Newton iteration, and
  setting (b) at the training tolerance should not be used as a BPTT gradient in the paper. The pilot's
  reverse formula also assumed a symmetric J (fixed in exp3_bptt.py).
