# Experiment 3: homotopy step count M (C refinement, D memory, E timing)

Scenes S1 and P1 as the H1 gradient checks of their v3 batches (configs, targets, inits of runs/exp1_S/v3_20261217-1217 and runs/exp2_P/v3_20261217-0214; copies in config/).

Run with scripts/exp3_M/run_exp3_v2.sh: `C` (parallel), then `D` (one job at a time), then `E`.

**While E runs, nothing else may run on the machine** (E reports wall times of a single process with OMP/OPENBLAS/MKL threads = 1).

P1 reference: the M=200 reference p(k/200) is kept; other M sample the cubic spline (scipy CubicSpline, not-a-knot) through p(0)=m0 (start mid node) and those points; loss sum_k dlam |x_mid,k - p(lambda_k)|^2, dlam=1/M.

See scripts/exp3_M/exp3_refinement.py for the definitions; `python scripts/exp3_M/exp3_refinement.py report --dir <this dir>` rebuilds the CSVs and summary.md.

## Notes on this batch (2026-12-18)

- Run with `run_exp3_v2.sh all` on 2026-12-17: C and D; E was not started because the launcher took a
  `watch` on `exp1_status.sh` for an experiment (the filter now ignores status scripts). E and the report
  were run on 2026-12-18 with nothing else running (a browser on another core; 16 cores, E single-threaded).
- C was rerun on 2026-12-18 after a fix of the frozen-tangent analysis (`frozen_analysis`): P1's trained
  motions press phi onto its +-1.5 bound, so the workspace projection clips some command components
  (`clipped_entries`), and at M = 400 (and P1 s2, s4 at M = 200) the stability penalty is active
  (`penalty_rows`). The analysis now drops the clipped columns from D_k and includes the penalty rows, as
  the gradient does; the reconstructions match the gradients to ~1e-12 and the bound holds in every run.
  The gradients, directional derivatives and the reproduction are unchanged by the fix.
- Reproduction of the batch checks: S1's v3 batch ran Python 3.13 / NumPy 2.4, this experiment the
  neural-control env (3.14 / 2.5): tolerance 1e-3 there (max 9.3e-5), 1e-6 for P1 (exact).
- P1 is evaluated at ours' trained motion (P v3 H1 `_final` checks): its hold initialization keeps every
  step's sensitivity equal, so the frozen tangent would be exact there.
- P1 s2 (the solution on the buckled branch, 2.37 mm in P v3) fails its base rollout at M = 50, 100
  (snap) and 400 (unstable).
- P1 at M = 400: the stability penalty dominates the gradient; the state gradient against central
  differences is then ~5e-4 (the penalty's derivative is a finite difference of the Hessian, accurate to
  ~1e-4..1e-3), the frozen-tangent bias ~700, and in E the online gradient costs 0.65 s against 0.11 s
  reverse (the penalty's per-DOF Hessian differences). "bias vs finest M" of P1 compares with this M = 400.
