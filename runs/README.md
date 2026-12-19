# runs/ — experiment data

One folder per experiment, one subfolder per input set or batch:
`runs/<experiment>/<version>_<YYYYMMDD-HHMM>/` (the stamp is the batch start, as
in the logs and the paper notes). Paths inside configs, frozen targets, targets
JSON and `scenes.json` are relative to the repository root; logs, run records
(`*.json`, `*.jsonl`, `*.diff`), checks and `raw/` keep the absolute paths of
the time they were written (old → new names: `docs/reorg_path_map.csv`).

The paper (TRO, Sec. VII) uses the **v2** batches of experiments 1 and 2, the
two **v1** batches (keepout-rule ablation: v1 rejects keepout violations, v2
adds a boundary loss) and experiment 3 **v1**.

| Directory | Experiment | Content | Paper | Code commit of the runs | Data committed |
|---|---|---|---|---|---|
| `exp1_S/prepared/` | 1, task S (S1, S2) | frozen inputs: configs, frozen target, S1/S2 targets and 5 shared initializations | input of v1, v2 | — | 1fe054d |
| `exp1_S/v1_20261130-1119/` | 1 | batch v1: gripper keepout as a rejection rule (`train.keepout: reject`) | keepout ablation | 3196e1f (dirty; per-run diff saved) | 563de5b |
| `exp1_S/v2_20261201-0434/` | 1 | batch v2: keepout as a boundary loss (`train.keepout: penalty`), robust evaluation | **main results** (Fig. 8, 9) | df2f40f (dirty; per-run diff saved) | 4218be2, fe1c22d |
| `exp1_S/global_planner_baseline_20261129-1321/` | 1 | S1/S2 from a 70 % straight-line approach (wrong-side initialization); data of the RSS global-planner draft | no (RSS draft) | 3cfb0cf | 3196e1f, 69f2d6e |
| `exp2_P/design/` | 2, task P (P1, P2) | scene design history (B-spline and smooth candidates, yaw follow-up) | source of `prepared` | — | 213b45c |
| `exp2_P/prepared/` | 2 | frozen inputs: configs, `P?_frozen.json`, P1/P2 reference paths and 5 shared initializations | input of v1, v2 | — | 213b45c, 563de5b |
| `exp2_P/v1_20261130-1744/` | 2 | batch v1, keepout as a rejection rule | keepout ablation | 1fe054d (dirty) | 563de5b |
| `exp2_P/v2_20261201-0528/` | 2 | batch v2, keepout as a boundary loss | **main results** (Fig. 8, 9) | df2f40f (dirty) | 4218be2, fe1c22d |
| `exp1_S/prepared_s30/` | 1, task S on the 30 cm cord and the planar30 pegs (S1, S2) | frozen inputs: configs, shared frozen target (S2 candidate c191), targets, 5 initializations per scene, `design.md` | input of v3 | — | 1ca59a2 |
| `exp1_S/v3_20261217-1217/` | 1 | batch v3 on the 30 cm S scenes: 10 methods x 5 seeds, H1 checks, greedy; `review.md` | **v3 data** (replaces the paper's S data) | 1ca59a2 (dirty; per-run diff saved) | 655394e |
| `exp2_P/v3_20261217-0214/` | 2, task P on the planar30 scenes (P1, P2; P1n61 check) | batch v3: the paper's methods, ablations, H1 checks at the init and at ours' motion, greedy | **v3 data** (replaces the paper's P data) | e99f4b7 (dirty; per-run diff saved) | 8c61039 |
| `exp3_M/v1_20261202-0124/` | 3, homotopy step count M on S1, P1 | C refinement, D peak memory, E timing; reads the v2 configs/inits of exp1/exp2 | Fig. 10 | df2f40f (dirty; `config/git.diff`) | ce05a8b |
| `exp3_M/v2_20261217-1516/` | 3, homotopy step count M on S1, P1 of the v3 batches | C refinement, D peak memory, E timing; reads runs/exp1_S/v3_20261217-1217 and runs/exp2_P/v3_20261217-0214 (P1 at ours' trained motion) | v3 data | 2e3db82 (C), a6feb5c (D, E) | 4afbb86 |
| `exp3_M/v3_20261218-1303/` | 3, performance of the state-based gradient on S1, S2, P1, P2 of the v3 batches | A bias along the training (rerun of ours with the iterates), B refinement in mid-training, C memory against M and N, D vanilla BPTT | v3 data | 7438024 (train), 8c48363 (A, B), 82bf190 (C, D), 07b15c9 (D rest, timing) | 4153f42 (A, B), 6d78d40 (C, D) |
| `archive/n31/` | early n31 S1/S2/P1/P2 | targets and initializations of the first nv = 31 scenes | no | — | 57a4811 |

Each batch has `summary.md` (or `README.md` + `summary.md` for exp3), `config/`
(the configs the runs read), `logs/` and one folder per scene.

New batches (launchers print the directory):

| Launcher | New batch |
|---|---|
| `bash scripts/exp1_S/run_exp1.sh` / `run_exp1_v2.sh` | `runs/exp1_S/v1_<stamp>` / `runs/exp1_S/v2_<stamp>` |
| `bash scripts/exp2_P/run_exp2.sh` / `run_exp2_v2.sh` | `runs/exp2_P/v1_<stamp>` / `runs/exp2_P/v2_<stamp>` |
| `bash scripts/exp1_S/run_exp1_s30.sh` (30 cm S scenes) | `runs/exp1_S/v3_<stamp>` |
| `bash scripts/exp2_P/run_planar30.sh --paper` (planar30 P scenes) | `runs/exp2_P/planar30_paper_<stamp>` (v3 was this batch, renamed) |
| `bash scripts/exp3_M/run_exp3_v1.sh all` | `runs/exp3_M/v1_<stamp>` |
| `bash scripts/exp3_M/run_exp3_v2.sh all` (S1, P1 of the v3 batches) | `runs/exp3_M/v2_<stamp>` |
| `bash scripts/exp3_M/run_exp3_v3.sh train`, then `AB`, `C`, `D`, `Dtime` DIR | `runs/exp3_M/v3_<stamp>` |

Removed on 2026-12-02 (still in the git history, tag `pre-reorg-2026-12`):
`exp0_original_2008` (2008 reduced model, 1 m rod), `exp2_P_smoke`,
`pilot_keepout_S2`, `pilot_reject_S2`. The 2026-11-30 cleanup is recorded in
`docs/runs_inventory_20261130/` (`ARCHIVE_INDEX.md`).
Removed on 2026-12-18 before merging planar30 into main (in the git history):
`exp1_S/design_s30/` (preview images of the S scene search, `scripts/exp1_S/design_s30.py search`,
including the rejected first round with peg B at x = 0.204; the chosen design is in
`exp1_S/prepared_s30/design.md` and `configs/task_shape_S30_frozen.json`).
