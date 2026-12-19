# Experiment 1 v3 (30 cm S scenes): prepared inputs

Target: the terminal equilibrium of S2 design candidate c191 (its config: `config/design_candidate_S2_c191.yaml`; `configs/task_shape_S30_frozen.json`), shared by S1 and S2.
S1's start and move: a straight move from a clear start of the S1 start grid to that end pose.

## S1

- designed motion vs target 1.15e-08 mm; onset A/B [8, 15], final force [0.027, 0.026] N, max penetration 0.030 mm, snaps none
- no-peg replay vs target 79.7 mm, straight move 0.0 mm, start vs target 56.0 mm
- smallest free-Hessian eigenvalue 3.705e-05 (step 69), final 5.384e-05; descents 0; gripper max |dy| 5.5 mm

## S2

- designed motion vs target 6.91e-14 mm; onset A/B [32, 87], final force [0.027, 0.026] N, max penetration 0.002 mm, snaps none
- no-peg replay vs target 79.7 mm, straight move 62.4 mm, start vs target 72.0 mm
- smallest free-Hessian eigenvalue 3.572e-05 (step 82), final 5.384e-05; descents 0; gripper max |dy| 15.0 mm

## S1 initializations

| seed | attempt | scale | RMS (mm) |
|---|---|---|---|
| 0 | 0 | 1.5 | 10.91 |
| 1 | 1 | 1 | 9.16 |
| 2 | 3 | 1.5 | 11.90 |
| 3 | 0 | 1.5 | 11.40 |
| 4 | 2 | 1 | 13.66 |

## S2 initializations

| seed | attempt | scale | RMS (mm) |
|---|---|---|---|
| 0 | 7 | 1.5 | 12.11 |
| 1 | 1 | 1 | 9.16 |
| 2 | 3 | 1.5 | 11.90 |
| 3 | 17 | 1.5 | 11.34 |
| 4 | 20 | 1 | 9.37 |

