# Experiment 3 v3: performance of the state-based gradient

Parts A (bias along the training), B (refinement in mid-training), C (memory against M and N), D (vanilla BPTT). Inputs: the v3 batches runs/exp1_S/v3_20261217-1217 and runs/exp2_P/v3_20261217-0214, each scene in its batch's interpreter (config/environment.json).

Run with scripts/exp3_M/run_exp3_v3.sh; see scripts/exp3_M/exp3_v3.py for the definitions. `python scripts/exp3_M/exp3_v3.py report --dir <this dir>` rebuilds the CSVs and summary.md.
