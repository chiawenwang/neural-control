# Experiment 3: homotopy step count M (C refinement, D memory, E timing)

Scenes S1 and P1 as the v2 gradient checks (configs, targets, inits of exp1_S_20261201-0434_v2 and exp2_P_20261201-0528_v2; copies in config/).

Run with scripts/run_exp3_v1.sh: `C` (parallel), then `D` (one job at a time), then `E`.

**While E runs, nothing else may run on the machine** (E reports wall times of a single process with OMP/OPENBLAS/MKL threads = 1).

P1 reference: the M=200 reference p(k/200) is kept; other M sample the cubic spline (scipy CubicSpline, not-a-knot) through p(0)=m0 (start mid node) and those points; loss sum_k dlam |x_mid,k - p(lambda_k)|^2, dlam=1/M.

See scripts/exp3_refinement.py for the definitions; `python scripts/exp3_refinement.py report --dir <this dir>` rebuilds the CSVs and summary.md.
