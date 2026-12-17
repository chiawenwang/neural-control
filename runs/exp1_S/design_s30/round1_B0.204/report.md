# 30 cm shape scenes: design candidates

## S1: 2 / 240 candidates meet every criterion

Most common failures: {'no_contact_first_fraction': 157, 'required_pegs_touch_at_end': 97, 'start_clearance': 90, 'start_stretch': 48, 'min_contact_steps': 17, 'no_snap': 10}

| cand | onset A/B | contact steps | F end A/B (N) | pen (mm) | no-peg err (mm) | straight-move err (mm) | start->target (mm) | min eig (step) | final eig | descents | max dy (mm) | bend (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c183 | [40, 38] | 62 | 0.05 / 0.08 | 0.048 | 23.7 | 0.0 | 21.5 | 4.82e-05 (96) | 5.04e-05 | 0 (0 snaps at []) | 10.8 | 5.3 |
| c104 | [47, 33] | 67 | 0.04 / 0.10 | 0.062 | 17.0 | 0.0 | 18.5 | 5.15e-05 (84) | 5.18e-05 | 0 (0 snaps at []) | 7.1 | 5.1 |

![S1 c183](S1_c183.png)
![S1 c104](S1_c104.png)


## S2: 98 / 120 candidates meet every criterion

Most common failures: {'no_contact_first_fraction': 13, 'required_pegs_touch_at_end': 10}

### with a snap, as the old S2 (40)

| cand | onset A/B | contact steps | F end A/B (N) | pen (mm) | no-peg err (mm) | straight-move err (mm) | start->target (mm) | min eig (step) | final eig | descents | max dy (mm) | bend (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c023 | [34, 89] | 66 | 0.04 / 0.09 | 0.053 | 26.8 | 37.6 | 69.2 | 4.47e-05 (74) | 5.21e-05 | 2 (1 snaps at [85]) | 15.0 | 4.3 |
| c029 | [33, 83] | 67 | 0.05 / 0.10 | 0.059 | 25.5 | 33.0 | 65.7 | 3.78e-05 (72) | 5.28e-05 | 1 (1 snaps at [77]) | 15.0 | 4.5 |
| c062 | [32, 89] | 68 | 0.04 / 0.07 | 0.042 | 25.0 | 38.5 | 68.2 | 3.20e-05 (71) | 5.14e-05 | 1 (1 snaps at [85]) | 15.0 | 3.9 |
| c118 | [32, 90] | 68 | 0.04 / 0.08 | 0.043 | 24.9 | 38.9 | 69.3 | 3.85e-05 (78) | 5.13e-05 | 1 (1 snaps at [84]) | 15.0 | 3.9 |

![S2 c023](S2_c023.png)
![S2 c029](S2_c029.png)
![S2 c062](S2_c062.png)
![S2 c118](S2_c118.png)


### without a snap (58)

| cand | onset A/B | contact steps | F end A/B (N) | pen (mm) | no-peg err (mm) | straight-move err (mm) | start->target (mm) | min eig (step) | final eig | descents | max dy (mm) | bend (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c007 | [34, 83] | 66 | 0.05 / 0.14 | 0.075 | 43.1 | 44.2 | 66.4 | 3.20e-05 (100) | 3.20e-05 | 0 (0 snaps at []) | 15.0 | 5.4 |
| c053 | [31, 85] | 69 | 0.04 / 0.17 | 0.080 | 40.6 | 45.1 | 71.9 | 3.79e-05 (36) | 4.88e-05 | 0 (0 snaps at []) | 15.0 | 6.1 |
| c027 | [34, 85] | 66 | 0.05 / 0.07 | 0.046 | 33.9 | 35.5 | 61.4 | 4.36e-05 (73) | 5.33e-05 | 0 (0 snaps at []) | 15.0 | 4.3 |
| c089 | [32, 85] | 68 | 0.05 / 0.11 | 0.059 | 32.6 | 36.8 | 63.9 | 4.25e-05 (74) | 4.39e-05 | 0 (0 snaps at []) | 15.0 | 4.6 |

![S2 c007](S2_c007.png)
![S2 c053](S2_c053.png)
![S2 c027](S2_c027.png)
![S2 c089](S2_c089.png)


