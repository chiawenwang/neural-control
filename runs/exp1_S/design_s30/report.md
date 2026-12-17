# 30 cm shape scenes: design candidates

## S1: 4 / 480 candidates meet every criterion

Most common failures: {'start_stretch': 445, 'start_distance': 403, 'no_contact_first_fraction': 391, 'required_pegs_touch_at_end': 191, 'start_bend': 114, 'start_clearance': 21}

| cand | onset A/B | contact steps | F end A/B (N) | pen (mm) | no-peg err (mm) | straight-move err (mm) | start->target (mm) | min eig (step) | final eig | descents | max dy (mm) | bend (%) | chord / L |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c300 | [34, 35] | 66 | 0.04 / 0.04 | 0.029 | 25.9 | 0.0 | 33.4 | 5.26e-05 (57) | 5.41e-05 | 0 (0 snaps at []) | 3.6 | 6.0 | 0.78 |
| c446 | [39, 39] | 61 | 0.04 / 0.04 | 0.026 | 20.1 | 0.0 | 31.7 | 5.45e-05 (79) | 5.48e-05 | 0 (0 snaps at []) | 3.8 | 6.0 | 0.80 |
| c468 | [45, 46] | 55 | 0.04 / 0.03 | 0.023 | 16.4 | 0.0 | 23.4 | 5.38e-05 (97) | 5.41e-05 | 0 (0 snaps at []) | 3.0 | 6.0 | 0.82 |
| c034 | [35, 61] | 65 | 0.03 / 0.02 | 0.001 | 6.4 | 0.0 | 18.6 | 5.50e-05 (98) | 5.50e-05 | 0 (0 snaps at []) | 7.7 | 6.0 | 0.82 |

![S1 c300](S1_c300.png)
![S1 c446](S1_c446.png)
![S1 c468](S1_c468.png)
![S1 c034](S1_c034.png)


## S2: 180 / 240 candidates meet every criterion

Most common failures: {'min_contact_steps': 41, 'no_contact_first_fraction': 19, 'required_pegs_touch_at_end': 1}

### with a snap, as the old S2 (2)

| cand | onset A/B | contact steps | F end A/B (N) | pen (mm) | no-peg err (mm) | straight-move err (mm) | start->target (mm) | min eig (step) | final eig | descents | max dy (mm) | bend (%) | chord / L |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c050 | [33, 86] | 50 | 0.03 / 0.00 | 0.024 | 12.7 | 33.0 | 67.9 | 4.54e-05 (65) | 5.74e-05 | 1 (1 snaps at [99]) | 15.0 | 4.1 | 0.83 |
| c189 | [32, 85] | 51 | 0.03 / 0.01 | 0.025 | 12.8 | 31.8 | 66.9 | 4.03e-05 (75) | 5.69e-05 | 1 (1 snaps at [99]) | 15.0 | 3.9 | 0.84 |

![S2 c050](S2_c050.png)
![S2 c189](S2_c189.png)


### without a snap (178)

| cand | onset A/B | contact steps | F end A/B (N) | pen (mm) | no-peg err (mm) | straight-move err (mm) | start->target (mm) | min eig (step) | final eig | descents | max dy (mm) | bend (%) | chord / L |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c191 | [32, 87] | 50 | 0.03 / 0.03 | 0.002 | 79.7 | 62.4 | 72.0 | 3.57e-05 (82) | 5.38e-05 | 0 (0 snaps at []) | 15.0 | 3.9 | 0.71 |
| c007 | [32, 84] | 51 | 0.03 / 0.02 | 0.000 | 73.2 | 49.2 | 71.5 | 4.29e-05 (65) | 5.08e-05 | 0 (0 snaps at []) | 15.0 | 3.9 | 0.71 |
| c062 | [31, 85] | 53 | 0.04 / 0.05 | 0.010 | 78.2 | 74.3 | 69.6 | 4.02e-05 (100) | 4.02e-05 | 0 (0 snaps at []) | 15.0 | 3.9 | 0.71 |
| c231 | [32, 89] | 54 | 0.03 / 0.02 | 0.000 | 71.0 | 46.1 | 70.7 | 4.45e-05 (74) | 5.16e-05 | 0 (0 snaps at []) | 15.0 | 3.9 | 0.71 |

![S2 c191](S2_c191.png)
![S2 c007](S2_c007.png)
![S2 c062](S2_c062.png)
![S2 c231](S2_c231.png)


