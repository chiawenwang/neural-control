# Experiment 4 design -- v1_20261204-0713

- Batch created 2026-12-04T07:13:50-08:00 at commit ce2e535; python /home/sciarm20/miniconda3/envs/neural-control/bin/python; inputs runs/exp4_G/prepared (scripts/exp4_G/prepare_exp4.py). Each run records its own commit.
- Scenes (v2 configuration of experiment 1; shared frozen target, M = 100, nv = 31, 250 rollouts, keepout as a boundary loss, train.workspace: record, solved = RMS < 2.5 mm and robust): Same = v2 S1 inits; Snap = v2 S2 inits; Other = baseline S2 inits regenerated against the v2 target.
- Other and Snap share the start, the target and the config: the roadmaps and the global stage do not depend on which of the two they run for.
- Local: rates / state gradient (online) / L-BFGS with --track-branch; greedy after the init (--init-U, --cap 0.005); aimed end pose (window 20, no optimization).
- Global: scripts/train_global.py; coarse rod nv 21 (nv 11 misses the snap-throughs); query: 5 candidates with distinct descriptor sequences, replayed on the fine rod, the best replay on the target sides warm-starts the refiner (L-BFGS budget 250 minus the replays).
- Roadmap parameters per rule: {"kpiece_aware (full)": {"max_pos": 0.05, "max_rot": 0.25, "sub_pos": 0.01, "sub_rot": 0.05, "c_step": 0.02, "min_sub": 0.001, "node_every": 5, "w_rot": 0.2, "cell": 0.04, "p_floor": 0.2, "r_s": 0.06, "stretch": 0.995, "max_extends": 1500, "max_steps": 12000, "seed": 0}, "kpiece_aware (sides)": {"max_pos": 0.05, "max_rot": 0.25, "sub_pos": 0.01, "sub_rot": 0.05, "c_step": 0.02, "min_sub": 0.001, "node_every": 5, "w_rot": 0.2, "cell": 0.04, "p_floor": 0.2, "r_s": 0.06, "stretch": 0.995, "max_extends": 1500, "max_steps": 12000, "seed": 0, "select_desc": "sides"}, "kpiece_blind (full)": {"max_pos": 0.05, "max_rot": 0.25, "sub_pos": 0.01, "sub_rot": 0.05, "c_step": 0.02, "min_sub": 0.001, "node_every": 5, "w_rot": 0.2, "cell": 0.04, "p_floor": 0.2, "r_s": 0.06, "stretch": 0.995, "max_extends": 1500, "max_steps": 12000, "seed": 0}, "rrt_aware (full)": {"max_pos": 0.05, "max_rot": 0.25, "sub_pos": 0.01, "sub_rot": 0.05, "c_step": 0.02, "min_sub": 0.001, "node_every": 5, "w_rot": 0.2, "cell": 0.04, "p_floor": 0.2, "r_s": 0.06, "stretch": 0.995, "max_extends": 1500, "max_steps": 12000, "seed": 0}, "rrt_aware (sides)": {"max_pos": 0.05, "max_rot": 0.25, "sub_pos": 0.01, "sub_rot": 0.05, "c_step": 0.02, "min_sub": 0.001, "node_every": 5, "w_rot": 0.2, "cell": 0.04, "p_floor": 0.2, "r_s": 0.06, "stretch": 0.995, "max_extends": 1500, "max_steps": 12000, "seed": 0, "select_desc": "sides"}, "rrt_blind (full)": {"max_pos": 0.05, "max_rot": 0.25, "sub_pos": 0.01, "sub_rot": 0.05, "c_step": 0.02, "min_sub": 0.001, "node_every": 5, "w_rot": 0.2, "cell": 0.04, "p_floor": 0.2, "r_s": 0.06, "stretch": 0.995, "max_extends": 1500, "max_steps": 12000, "seed": 0}}

## train block of the scene configs

```
  grad_method: state
  optimizer: adam
  param: net
  init: designed
  jac_reg: 0.0
  stop_rms: 5.0e-05
  stop_margin: 1.0e-05
  epochs: 500
  max_rollouts: 250
  max_failures: 20
  solve_rms: 0.0025
  max_penetration: 0.001
  workspace: record
  adam:
    lr: 3.0e-05
  lbfgs:
    history: 10
    c1: 0.0001
    c2: 0.9
    max_ls: 20
    first_step: 0.1
  penetration_limit: 0.001
  keepout: penalty
  keepout_penalty:
    weight: 1000.0
    smoothing: 0.001
    samples:
    - 0.0
    - 0.5
    - 1.0
    offset: 0.0
    hard_margin: 0.0
```
