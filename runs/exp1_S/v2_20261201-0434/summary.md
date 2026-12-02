# Experiment 1 · S

- Start 2026-12-01T04:34:55-08:00
- End 2026-12-01T05:35:52-08:00
- Commit df2f40f
- Settings {"max_rollouts": 250, "max_failures": 20, "workspace": "record", "solve_rms": 0.0025, "stop_rms": 5e-05, "stop_margin": 1e-05, "adam": {"lr": 3e-05}}
- Maximum rollouts per run: 250
- Active clamp edge keepout: peg radius + rod radius + 10 mm, as boundary loss (weight 1000, smoothing 1 mm); evaluation requires the clamp edge clear of it.
- Penetration above 1 mm is rejected in training and evaluation. Tunneling rejection remains active.

| Scene | Method | Runs | Solved | Reached tolerance | Median rollouts to tolerance | Median RMS (mm) | Median rollouts | Final snaps | Infeasible | W excursions | Median final keepout clearance (mm) | Runs with an accepted iterate inside the keepout | Min final keepout clearance (mm) | Fragile |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | aimed20 | 5 | 5 | 5 | 1 | 6.244e-06 | 1 | 0 | 0 | 0 | 64.84 | 0/5 | 63.07 | 0 |
| S1 | aimed60 | 5 | 5 | 5 | 1 | 6.257e-06 | 1 | 0 | 0 | 0 | 64.84 | 0/5 | 64.84 | 0 |
| S1 | greedy | 1 | 1 | 0 | — | 2.131 | 2.31 | 0 | 5 | 1 | 63.09 | — | 63.09 | — |
| S1 | nopegs | 5 | 0 | 0 | — | 4.28 | 233 | 0 | 0 | 5 | 61.5 | 0/5 | 23.41 | 0 |
| S1 | proxy_adam | 5 | 5 | 0 | — | 0.7716 | 250 | 0 | 0 | 0 | 64.83 | 0/5 | 62.97 | 0 |
| S1 | proxy_lbfgs | 5 | 5 | 0 | — | 0.4912 | 80 | 0 | 3 | 0 | 65.14 | 0/5 | 62.6 | 0 |
| S1 | rates | 5 | 5 | 5 | 62 | 0.04671 | 62 | 0 | 0 | 0 | 64.84 | 0/5 | 64.79 | 0 |
| S1 | state_adam | 5 | 5 | 0 | — | 0.3579 | 250 | 0 | 0 | 0 | 64.75 | 0/5 | 63.56 | 0 |
| S1 | state_lbfgs | 5 | 5 | 5 | 58 | 0.04323 | 58 | 0 | 3 | 0 | 64.83 | 1/5 | 64.76 | 0 |
| S1 | tuned20 | 5 | 5 | 5 | 64 | 0.04348 | 64 | 0 | 0 | 0 | 64.81 | 0/5 | 63.07 | 0 |
| S1 | tuned60 | 5 | 5 | 5 | 64 | 0.03698 | 64 | 0 | 0 | 0 | 64.83 | 0/5 | 64.82 | 0 |
| S2 | aimed20 | 5 | 5 | 5 | 1 | 6.556e-06 | 1 | 1 | 0 | 5 | 19.78 | 0/5 | 2.006 | 0 |
| S2 | aimed60 | 5 | 3 | 3 | 1 | 6.648e-06 | 1 | 0 | 1 | 5 | 6.159 | 0/5 | -15.61 | 0 |
| S2 | greedy | 1 | 0 | 0 | — | 30.99 | 10.02 | 0 | 180 | 1 | 30.69 | — | 30.69 | — |
| S2 | nopegs | 5 | 0 | 0 | — | 27.54 | 250 | 0 | 0 | 5 | -13.24 | 0/5 | -32.61 | 1 |
| S2 | proxy_adam | 5 | 3 | 0 | — | 2.187 | 250 | 1 | 0 | 5 | 3.142 | 4/5 | 2.467 | 1 |
| S2 | proxy_lbfgs | 5 | 3 | 0 | — | 1.733 | 246 | 1 | 14 | 5 | 3.42 | 4/5 | 2.461 | 1 |
| S2 | rates | 5 | 2 | 2 | 68.5 | 0.1781 | 250 | 2 | 14 | 5 | 19.39 | 3/5 | 8.428 | 3 |
| S2 | state_adam | 5 | 4 | 0 | — | 1.34 | 250 | 1 | 0 | 5 | 5.294 | 3/5 | 2.921 | 1 |
| S2 | state_lbfgs | 5 | 3 | 4 | 124.5 | 0.04979 | 97 | 1 | 17 | 5 | 20.47 | 3/5 | 4.059 | 2 |
| S2 | tuned20 | 5 | 5 | 5 | 66 | 0.04565 | 66 | 1 | 0 | 5 | 19.78 | 0/5 | 2.006 | 0 |
| S2 | tuned60 | 5 | 3 | 3 | 44 | 0.04847 | 65 | 1 | 1 | 5 | 6.113 | 2/5 | 0.2157 | 1 |

Common e_fit = 0.000000 mm.

## S1 absolute RMS hits and median first-hit rollout

| Method | 5 mm | 1 mm | 0.3 mm | 0.1 mm | 0.05 mm |
|---|---:|---:|---:|---:|---:|
| aimed20 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 |
| aimed60 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 |
| greedy | 1/1 · 1.5 | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| nopegs | 5/5 · 233 | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| proxy_adam | 5/5 · 27 | 3/5 · 45 | 1/5 · 97 | 0/5 · — | 0/5 · — |
| proxy_lbfgs | 5/5 · 8 | 4/5 · 13 | 1/5 · 10 | 0/5 · — | 0/5 · — |
| rates | 5/5 · 8 | 5/5 · 12 | 5/5 · 24 | 5/5 · 38 | 5/5 · 62 |
| state_adam | 5/5 · 24 | 5/5 · 46 | 2/5 · 88.5 | 1/5 · 149 | 0/5 · — |
| state_lbfgs | 5/5 · 7 | 5/5 · 10 | 5/5 · 21 | 5/5 · 40 | 5/5 · 58 |
| tuned20 | 5/5 · 5 | 5/5 · 8 | 5/5 · 25 | 5/5 · 41 | 5/5 · 64 |
| tuned60 | 5/5 · 5 | 5/5 · 8 | 5/5 · 25 | 5/5 · 41 | 5/5 · 64 |

## S2 absolute RMS hits and median first-hit rollout

| Method | 5 mm | 1 mm | 0.3 mm | 0.1 mm | 0.05 mm |
|---|---:|---:|---:|---:|---:|
| aimed20 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 |
| aimed60 | 3/5 · 1 | 3/5 · 1 | 3/5 · 1 | 3/5 · 1 | 3/5 · 1 |
| greedy | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| nopegs | 1/5 · 183 | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| proxy_adam | 5/5 · 33 | 1/5 · 44 | 0/5 · — | 0/5 · — | 0/5 · — |
| proxy_lbfgs | 5/5 · 32 | 1/5 · 16 | 0/5 · — | 0/5 · — | 0/5 · — |
| rates | 5/5 · 9 | 5/5 · 51 | 3/5 · 55 | 2/5 · 64.5 | 2/5 · 68.5 |
| state_adam | 5/5 · 22 | 2/5 · 99 | 0/5 · — | 0/5 · — | 0/5 · — |
| state_lbfgs | 5/5 · 8 | 4/5 · 26.5 | 4/5 · 45.5 | 4/5 · 118.5 | 4/5 · 124.5 |
| tuned20 | 5/5 · 5 | 5/5 · 23 | 5/5 · 30 | 5/5 · 65 | 5/5 · 66 |
| tuned60 | 4/5 · 5 | 4/5 · 23 | 3/5 · 26 | 3/5 · 41 | 3/5 · 44 |

## Individual runs

| Scene | Method | Seed | Status | RMS (mm) | RMS − e_fit (mm) | Solved | Rollouts | Snaps | Infeasible | W violation | Peak penetration (mm) | Gap step | Target-side branch |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| S1 | H1 | 0 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | H1 | 1 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | H1 | 2 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | H1 | 3 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | H1 | 4 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | aimed20 | 0 | completed | 6.242e-06 | 6.242e-06 | True | 1 | 0 | 0 | 0.0 | 0.08782220365874394 | — | — |
| S1 | aimed20 | 1 | completed | 6.545e-06 | 6.545e-06 | True | 1 | 0 | 0 | 0.0 | 0.08996220364217503 | — | — |
| S1 | aimed20 | 2 | completed | 6.244e-06 | 6.244e-06 | True | 1 | 0 | 0 | 0.0 | 0.08744648643507422 | — | — |
| S1 | aimed20 | 3 | completed | 6.244e-06 | 6.244e-06 | True | 1 | 0 | 0 | 0.0 | 0.09299923497995896 | — | — |
| S1 | aimed20 | 4 | completed | 6.172e-06 | 6.172e-06 | True | 1 | 0 | 0 | 0.0 | 0.0898660088475417 | — | — |
| S1 | aimed60 | 0 | completed | 6.257e-06 | 6.257e-06 | True | 1 | 0 | 0 | 0.0 | 0.08978213260132234 | — | — |
| S1 | aimed60 | 1 | completed | 6.245e-06 | 6.245e-06 | True | 1 | 0 | 0 | 0.0 | 0.08959512828578264 | — | — |
| S1 | aimed60 | 2 | completed | 6.406e-06 | 6.406e-06 | True | 1 | 0 | 0 | 0.0 | 0.08903876104785283 | — | — |
| S1 | aimed60 | 3 | completed | 8.202e-06 | 8.202e-06 | True | 1 | 0 | 0 | 0.0 | 0.08986720699272546 | — | — |
| S1 | aimed60 | 4 | completed | 6.241e-06 | 6.241e-06 | True | 1 | 0 | 0 | 0.0 | 0.08980312028309886 | — | — |
| S1 | greedy | 0 | completed | 2.131 | 2.131 | True | 2.31 | 0 | 5 | 0.21062285892569688 | 0.08314706118153076 | — | — |
| S1 | nopegs | 0 | completed | 4.28 | 4.28 | False | 250 | 0 | 0 | 4.96560911010627 | 0.174913932550598 | — | — |
| S1 | nopegs | 1 | completed | 4.28 | 4.28 | False | 149 | 0 | 0 | 8.107172608056533 | 0.05022842617082024 | — | — |
| S1 | nopegs | 2 | completed | 4.28 | 4.28 | False | 233 | 0 | 0 | 4.965541792275114 | 0.0347307297787966 | — | — |
| S1 | nopegs | 3 | completed | 4.28 | 4.28 | False | 250 | 0 | 0 | 8.10716043468883 | 0.03473132031908341 | — | — |
| S1 | nopegs | 4 | completed | 4.28 | 4.28 | False | 203 | 0 | 0 | 8.107168146189112 | 0.034731456688325696 | — | — |
| S1 | proxy_adam | 0 | completed | 1.313 | 1.313 | True | 250 | 0 | 0 | 0.0 | 0.09625284806837053 | — | — |
| S1 | proxy_adam | 1 | completed | 0.4187 | 0.4187 | True | 250 | 0 | 0 | 0.0 | 0.08893349963998848 | — | — |
| S1 | proxy_adam | 2 | completed | 0.7716 | 0.7716 | True | 250 | 0 | 0 | 0.0 | 0.08843723339510556 | — | — |
| S1 | proxy_adam | 3 | completed | 0.2646 | 0.2646 | True | 250 | 0 | 0 | 0.0 | 0.09007307565307016 | — | — |
| S1 | proxy_adam | 4 | completed | 1.543 | 1.543 | True | 250 | 0 | 0 | 0.0 | 0.0880885762204707 | — | — |
| S1 | proxy_lbfgs | 0 | completed | 1.312 | 1.312 | True | 250 | 0 | 2 | 0.0 | 0.09345127508214937 | — | — |
| S1 | proxy_lbfgs | 1 | completed | 0.5313 | 0.5313 | True | 250 | 0 | 0 | 0.0 | 0.08850742720506108 | — | — |
| S1 | proxy_lbfgs | 2 | completed | 0.4663 | 0.4663 | True | 78 | 0 | 1 | 0.0 | 0.08884436741042959 | — | — |
| S1 | proxy_lbfgs | 3 | completed | 0.253 | 0.253 | True | 50 | 0 | 0 | 0.0 | 0.09018862039860201 | — | — |
| S1 | proxy_lbfgs | 4 | completed | 0.4912 | 0.4912 | True | 80 | 0 | 0 | 0.0 | 0.08949176377788873 | — | — |
| S1 | rates | 0 | completed | 0.03082 | 0.03082 | True | 62 | 0 | 0 | 0.0 | 0.09502086146730496 | — | — |
| S1 | rates | 1 | completed | 0.02763 | 0.02763 | True | 46 | 0 | 0 | 0.0 | 0.08937821179658828 | — | — |
| S1 | rates | 2 | completed | 0.04894 | 0.04894 | True | 67 | 0 | 0 | 0.0 | 0.08923130844477531 | — | — |
| S1 | rates | 3 | completed | 0.04671 | 0.04671 | True | 69 | 0 | 0 | 0.0 | 0.08958172718671886 | — | — |
| S1 | rates | 4 | completed | 0.0482 | 0.0482 | True | 59 | 0 | 0 | 0.0 | 0.0899767699896227 | — | — |
| S1 | state_adam | 0 | completed | 0.7079 | 0.7079 | True | 250 | 0 | 0 | 0.0 | 0.09835618533710067 | — | — |
| S1 | state_adam | 1 | completed | 0.4198 | 0.4198 | True | 250 | 0 | 0 | 0.0 | 0.08891073130873339 | — | — |
| S1 | state_adam | 2 | completed | 0.2537 | 0.2537 | True | 250 | 0 | 0 | 0.0 | 0.0892036682106287 | — | — |
| S1 | state_adam | 3 | completed | 0.0901 | 0.0901 | True | 250 | 0 | 0 | 0.0 | 0.08950350789316622 | — | — |
| S1 | state_adam | 4 | completed | 0.3579 | 0.3579 | True | 250 | 0 | 0 | 0.0 | 0.08925782964414389 | — | — |
| S1 | state_lbfgs | 0 | completed | 0.04384 | 0.04384 | True | 42 | 0 | 1 | 0.0 | 0.09628630331245946 | — | — |
| S1 | state_lbfgs | 1 | completed | 0.04043 | 0.04043 | True | 50 | 0 | 0 | 0.0 | 0.08927939718849157 | — | — |
| S1 | state_lbfgs | 2 | completed | 0.04323 | 0.04323 | True | 58 | 0 | 0 | 0.0 | 0.08943599204610381 | — | — |
| S1 | state_lbfgs | 3 | completed | 0.04724 | 0.04724 | True | 61 | 0 | 0 | 0.0 | 0.08970682595427909 | — | — |
| S1 | state_lbfgs | 4 | completed | 0.03592 | 0.03592 | True | 63 | 0 | 2 | 0.0 | 0.08999493598780758 | — | — |
| S1 | tuned20 | 0 | completed | 0.03715 | 0.03715 | True | 62 | 0 | 0 | 0.0 | 0.08791080103932869 | — | — |
| S1 | tuned20 | 1 | completed | 0.04519 | 0.04519 | True | 43 | 0 | 0 | 0.0 | 0.08993272685825157 | — | — |
| S1 | tuned20 | 2 | completed | 0.03521 | 0.03521 | True | 74 | 0 | 0 | 0.0 | 0.08735018615404697 | — | — |
| S1 | tuned20 | 3 | completed | 0.0499 | 0.0499 | True | 74 | 0 | 0 | 0.0 | 0.09299923497995896 | — | — |
| S1 | tuned20 | 4 | completed | 0.04348 | 0.04348 | True | 64 | 0 | 0 | 0.0 | 0.08991163490099444 | — | — |
| S1 | tuned60 | 0 | completed | 0.03657 | 0.03657 | True | 60 | 0 | 0 | 0.0 | 0.0902151949415779 | — | — |
| S1 | tuned60 | 1 | completed | 0.0347 | 0.0347 | True | 44 | 0 | 0 | 0.0 | 0.08957099684252928 | — | — |
| S1 | tuned60 | 2 | completed | 0.03698 | 0.03698 | True | 72 | 0 | 0 | 0.0 | 0.08891892010014918 | — | — |
| S1 | tuned60 | 3 | completed | 0.04797 | 0.04797 | True | 71 | 0 | 0 | 0.0 | 0.08981910394945808 | — | — |
| S1 | tuned60 | 4 | completed | 0.04084 | 0.04084 | True | 64 | 0 | 0 | 0.0 | 0.08980158998787152 | — | — |
| S2 | H1 | 0 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | H1 | 1 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | H1 | 2 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | H1 | 3 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | H1 | 4 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | aimed20 | 0 | completed | 6.396e-06 | 6.396e-06 | True | 1 | 0 | 0 | 0.01864416629992191 | 0.07767918786838468 | 52 | True |
| S2 | aimed20 | 1 | completed | 6.289e-06 | 6.289e-06 | True | 1 | 0 | 0 | 0.01787781751238729 | 0.08042375089232362 | 53 | True |
| S2 | aimed20 | 2 | completed | 6.94e-06 | 6.94e-06 | True | 1 | 0 | 0 | 0.05704641932445148 | 0.08095252589566948 | 58 | True |
| S2 | aimed20 | 3 | completed | 6.775e-06 | 6.775e-06 | True | 1 | 0 | 0 | 0.01824515508034026 | 0.0795591183495939 | 49 | True |
| S2 | aimed20 | 4 | completed | 6.556e-06 | 6.556e-06 | True | 1 | 1 | 0 | 0.01749480700233276 | 0.07974201503214637 | 47 | True |
| S2 | aimed60 | 0 | completed | 6.991e-06 | 6.991e-06 | True | 1 | 0 | 0 | 0.01864416629992191 | 0.12998746399462205 | 54 | True |
| S2 | aimed60 | 1 | completed | 6.079e-06 | 6.079e-06 | True | 1 | 0 | 0 | 0.01787781751238729 | 0.07999598154722135 | 54 | True |
| S2 | aimed60 | 2 | completed | — | — | False | 0 | 0 | 1 | 0.05042157691027743 | 0.0 | — | — |
| S2 | aimed60 | 3 | completed | 6.305e-06 | 6.305e-06 | True | 1 | 0 | 0 | 0.01824515508034026 | 0.07936360427578809 | 49 | True |
| S2 | aimed60 | 4 | completed | 67.55 | 67.55 | False | 1 | 0 | 0 | 0.01749480700233276 | 0.10730002548488618 | 47 | True |
| S2 | greedy | 0 | completed | 30.99 | 30.99 | False | 10.02 | 0 | 180 | 2.3766261929190318 | 0.03741728431427144 | — | False |
| S2 | nopegs | 0 | completed | 50.81 | 50.81 | False | 250 | 0 | 0 | 8.107173005880387 | 0.352790348561987 | — | False |
| S2 | nopegs | 1 | completed | 4.28 | 4.28 | False | 183 | 0 | 0 | 8.107173027790974 | 0.06090305172657892 | 55 | True |
| S2 | nopegs | 2 | completed | — | — | False | 250 | 0 | 0 | 8.107173022426979 | 0.0 | — | — |
| S2 | nopegs | 3 | completed | — | — | False | 250 | 0 | 0 | 4.965580614755709 | 0.0 | — | — |
| S2 | nopegs | 4 | completed | — | — | False | 250 | 0 | 0 | 8.107173426187318 | 0.0 | — | — |
| S2 | proxy_adam | 0 | completed | 1.643 | 1.643 | True | 250 | 0 | 0 | 0.018817442865357678 | 0.14030739082906626 | 55 | True |
| S2 | proxy_adam | 1 | completed | 1.237 | 1.237 | False | 250 | 0 | 0 | 0.018012724925681928 | 0.08341166325027613 | 55 | True |
| S2 | proxy_adam | 2 | completed | 2.187 | 2.187 | True | 250 | 0 | 0 | 0.05259188841552259 | 0.08463641854286261 | 53 | True |
| S2 | proxy_adam | 3 | completed | 2.318 | 2.318 | True | 250 | 0 | 0 | 0.018865198600480526 | 0.11355777108636514 | 54 | True |
| S2 | proxy_adam | 4 | completed | 3.23 | 3.23 | False | 250 | 1 | 0 | 0.17865270567530134 | 0.16305473444519838 | 54 | True |
| S2 | proxy_lbfgs | 0 | completed | 1.818 | 1.818 | True | 236 | 0 | 5 | 0.018969665206835573 | 0.14931828826761362 | 55 | True |
| S2 | proxy_lbfgs | 1 | completed | 1.304 | 1.304 | False | 246 | 0 | 0 | 0.017820454822382384 | 0.08362897756631835 | 54 | True |
| S2 | proxy_lbfgs | 2 | completed | 3.899 | 3.899 | False | 250 | 0 | 4 | 0.04319683111604106 | 0.08110875215128904 | 55 | True |
| S2 | proxy_lbfgs | 3 | completed | 0.812 | 0.812 | True | 250 | 0 | 3 | 0.018450304780080667 | 0.08021772547176995 | 51 | True |
| S2 | proxy_lbfgs | 4 | completed | 1.733 | 1.733 | True | 77 | 1 | 2 | 0.0992815716965385 | 0.10030441037554155 | 49 | True |
| S2 | rates | 0 | completed | 0.04814 | 0.04814 | True | 108 | 0 | 5 | 0.07055872605926453 | 0.07614259103379956 | 48 | True |
| S2 | rates | 1 | completed | 0.4169 | 0.4169 | False | 250 | 0 | 0 | 0.01802402141922005 | 0.0782873446955358 | 55 | True |
| S2 | rates | 2 | completed | 0.1781 | 0.1781 | False | 250 | 1 | 9 | 0.054968949617367355 | 0.07849248872214207 | 58 | True |
| S2 | rates | 3 | completed | 0.04666 | 0.04666 | True | 29 | 0 | 0 | 0.018293128511093562 | 0.07790014658639113 | 65 | True |
| S2 | rates | 4 | completed | 0.9036 | 0.9036 | False | 250 | 1 | 0 | 0.017567405393013005 | 0.08795674760685157 | 48 | True |
| S2 | state_adam | 0 | completed | 1.34 | 1.34 | True | 250 | 0 | 0 | 0.0188382526374513 | 0.1472642094947768 | 55 | True |
| S2 | state_adam | 1 | completed | 0.9403 | 0.9403 | False | 250 | 0 | 0 | 0.017950159711159777 | 0.0809446098580073 | 55 | True |
| S2 | state_adam | 2 | completed | 2.172 | 2.172 | True | 250 | 0 | 0 | 0.04631712453162404 | 0.08439007633496975 | 55 | True |
| S2 | state_adam | 3 | completed | 0.5698 | 0.5698 | True | 250 | 0 | 0 | 0.018035026209175006 | 0.08011400370363381 | 49 | True |
| S2 | state_adam | 4 | completed | 2.071 | 2.071 | True | 250 | 1 | 0 | 0.06475399403767512 | 0.08480914553876326 | 47 | True |
| S2 | state_lbfgs | 0 | completed | 0.04388 | 0.04388 | True | 152 | 0 | 4 | 0.019764507882961885 | 0.07988936430197713 | 56 | True |
| S2 | state_lbfgs | 1 | completed | 0.04982 | 0.04982 | False | 97 | 0 | 1 | 0.01795796059079098 | 0.08024445363784619 | 55 | True |
| S2 | state_lbfgs | 2 | completed | 0.03657 | 0.03657 | True | 162 | 0 | 7 | 0.05261863235928288 | 0.08782477561703958 | 38 | True |
| S2 | state_lbfgs | 3 | completed | 0.04979 | 0.04979 | True | 32 | 0 | 5 | 0.02846240950001422 | 0.07548070109403282 | 51 | True |
| S2 | state_lbfgs | 4 | completed | 1.19 | 1.19 | False | 82 | 1 | 0 | 0.017550047209362 | 0.0899819620273426 | 47 | True |
| S2 | tuned20 | 0 | completed | 0.0332 | 0.0332 | True | 77 | 0 | 0 | 0.01864416629992191 | 0.07763905956567618 | 52 | True |
| S2 | tuned20 | 1 | completed | 0.04828 | 0.04828 | True | 44 | 0 | 0 | 0.01787781751238729 | 0.08022691721173286 | 53 | True |
| S2 | tuned20 | 2 | completed | 0.04546 | 0.04546 | True | 75 | 0 | 0 | 0.05704641932445148 | 0.08095847661473976 | 58 | True |
| S2 | tuned20 | 3 | completed | 0.04851 | 0.04851 | True | 39 | 0 | 0 | 0.01824515508034026 | 0.07951484376892554 | 49 | True |
| S2 | tuned20 | 4 | completed | 0.04565 | 0.04565 | True | 66 | 1 | 0 | 0.01749480700233276 | 0.07966867931387053 | 47 | True |
| S2 | tuned60 | 0 | completed | 0.03967 | 0.03967 | True | 65 | 0 | 0 | 0.01864416629992191 | 0.129822973880811 | 54 | True |
| S2 | tuned60 | 1 | completed | 0.04829 | 0.04829 | True | 44 | 0 | 0 | 0.01787781751238729 | 0.07966474343359259 | 54 | True |
| S2 | tuned60 | 2 | completed | 7.985 | 7.985 | False | 186 | 0 | 1 | 1.2416438860399774 | 0.14872953672392594 | 58 | True |
| S2 | tuned60 | 3 | completed | 0.04847 | 0.04847 | True | 40 | 0 | 0 | 0.01824515508034026 | 0.07910248846749318 | 49 | True |
| S2 | tuned60 | 4 | completed | 0.6751 | 0.6751 | False | 229 | 1 | 0 | 0.01749480700233276 | 0.08684405322171435 | 47 | True |

## Run details and figures

[Final topology, stopping reasons and trial failures](logs/individual_topology_and_rejections.csv)

[No-peg training and with-peg evaluation](logs/nopeg_ablation.csv)

[H1 directional derivatives](logs/H1_direction_errors.csv)

| Scene | Seed | Same branch | State median | Frozen median | Signs wrong (state/frozen) |
|---|---:|---:|---:|---:|---:|
| S1 | 0 | 4/4 | 1.32e-09 | 0.577 | 0/0 |
| S1 | 1 | 4/4 | 6.97e-10 | 0.109 | 0/1 |
| S1 | 2 | 4/4 | 1.04e-09 | 1.72 | 0/2 |
| S1 | 3 | 4/4 | 3.04e-09 | 4 | 0/2 |
| S1 | 4 | 4/4 | 5.83e-10 | 0.943 | 0/1 |
| S2 | 0 | 4/4 | 2.61e-09 | 0.327 | 0/0 |
| S2 | 1 | 4/4 | 4.03e-09 | 0.166 | 0/0 |
| S2 | 2 | 4/4 | 1.33e-08 | 0.548 | 0/0 |
| S2 | 3 | 4/4 | 1.66e-09 | 0.592 | 0/0 |
| S2 | 4 | 4/4 | 2.02e-09 | 0.759 | 0/1 |

[Convergence](figures/convergence_rms.png)

- [S1_state_lbfgs_s0_initial_vs_final_clamp](figures/S1_state_lbfgs_s0_initial_vs_final_clamp.png)
- [S1_state_lbfgs_s1_initial_vs_final_clamp](figures/S1_state_lbfgs_s1_initial_vs_final_clamp.png)
- [S1_state_lbfgs_s2_initial_vs_final_clamp](figures/S1_state_lbfgs_s2_initial_vs_final_clamp.png)
- [S1_state_lbfgs_s3_initial_vs_final_clamp](figures/S1_state_lbfgs_s3_initial_vs_final_clamp.png)
- [S1_state_lbfgs_s4_initial_vs_final_clamp](figures/S1_state_lbfgs_s4_initial_vs_final_clamp.png)
- [S2_state_lbfgs_s0_initial_vs_final_clamp](figures/S2_state_lbfgs_s0_initial_vs_final_clamp.png)
- [S2_state_lbfgs_s1_initial_vs_final_clamp](figures/S2_state_lbfgs_s1_initial_vs_final_clamp.png)
- [S2_state_lbfgs_s2_initial_vs_final_clamp](figures/S2_state_lbfgs_s2_initial_vs_final_clamp.png)
- [S2_state_lbfgs_s3_initial_vs_final_clamp](figures/S2_state_lbfgs_s3_initial_vs_final_clamp.png)
- [S2_state_lbfgs_s4_initial_vs_final_clamp](figures/S2_state_lbfgs_s4_initial_vs_final_clamp.png)
- [S1_terminal_s0](figures/S1_terminal_s0.png)
- [S1_terminal_s1](figures/S1_terminal_s1.png)
- [S1_terminal_s2](figures/S1_terminal_s2.png)
- [S1_terminal_s3](figures/S1_terminal_s3.png)
- [S1_terminal_s4](figures/S1_terminal_s4.png)
- [S2_terminal_s0](figures/S2_terminal_s0.png)
- [S2_terminal_s1](figures/S2_terminal_s1.png)
- [S2_terminal_s2](figures/S2_terminal_s2.png)
- [S2_terminal_s3](figures/S2_terminal_s3.png)
- [S2_terminal_s4](figures/S2_terminal_s4.png)
