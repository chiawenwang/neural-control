# Initialization check

## P1

| init | RMS / max (mm) | snaps | max abs y (mm) | stretch (%) | gripper–peg center min (mm) | in buffer | contact (λ) | rod side at end |
|---|---|---|---|---|---|---|---|---|
| hold init | 35.4 / 60.8 | 0 | 0.000 | 0.001 | 217.4 / 143.8 | 0.00 / 0.00 | [None, None] | ['above', 'above'] |

![P1](figures/init_check_P1.png)

## P2

| init | RMS / max (mm) | snaps | max abs y (mm) | stretch (%) | gripper–peg center min (mm) | in buffer | contact (λ) | rod side at end |
|---|---|---|---|---|---|---|---|---|
| thread init | 30.1 / 62.3 | 0 | 0.000 | 0.034 | 64.4 / 30.6 | 0.00 / 0.00 | [[0.38, 1.0], None] | ['below', 'above'] |
| hold init | 54.4 / 85.2 | 0 | 0.000 | 0.001 | 79.0 / 70.2 | 0.00 / 0.00 | [None, None] | ['below', 'below'] |

Requirements of the thread init:

- OK   rms >= 15 mm
- OK   max >= 30 mm
- OK   gripper passes between the pegs
- OK   rod ends below A, through the gap
- OK   gripper outside the collision layer
- OK   no snap
- OK   |y| = 0
- OK   stretch < 0.5 %

![P2](figures/init_check_P2.png)

