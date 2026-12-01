# Experiment 1 · S

- Start 2026-11-30T11:19:30-08:00
- End 2026-11-30T12:00:02-08:00
- Commit 3196e1f
- Settings {"max_rollouts": 250, "max_failures": 20, "workspace": "record", "solve_rms": 0.0025, "stop_rms": 5e-05, "stop_margin": 1e-05, "adam": {"lr": 3e-05}}
- Maximum rollouts per run: 250
- Active clamp edge keepout: peg radius + rod radius + 10 mm.
- Penetration above 1 mm is rejected in training and evaluation. Tunneling rejection remains active.

| Scene | Method | Runs | Solved | Reached tolerance | Median rollouts to tolerance | Median RMS (mm) | Median rollouts | Final snaps | Infeasible | W excursions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | aimed20 | 5 | 5 | 5 | 1 | 6.244e-06 | 1 | 0 | 0 | 0 |
| S1 | aimed60 | 5 | 5 | 5 | 1 | 6.257e-06 | 1 | 0 | 0 | 0 |
| S1 | greedy | 1 | 1 | 0 | — | 2.131 | 2.31 | 0 | 5 | 1 |
| S1 | nopegs | 5 | 0 | 0 | — | 4.28 | 233 | 0 | 0 | 5 |
| S1 | proxy_adam | 5 | 5 | 0 | — | 0.7716 | 250 | 0 | 0 | 0 |
| S1 | proxy_lbfgs | 5 | 5 | 0 | — | 0.4876 | 158 | 0 | 3 | 0 |
| S1 | rates | 5 | 5 | 5 | 62 | 0.04671 | 62 | 0 | 0 | 0 |
| S1 | state_adam | 5 | 5 | 0 | — | 0.3579 | 250 | 0 | 0 | 0 |
| S1 | state_lbfgs | 5 | 5 | 5 | 51 | 0.04488 | 51 | 0 | 4 | 0 |
| S1 | tuned20 | 5 | 5 | 5 | 64 | 0.04348 | 64 | 0 | 0 | 0 |
| S1 | tuned60 | 5 | 5 | 5 | 64 | 0.03698 | 64 | 0 | 0 | 0 |
| S2 | aimed20 | 5 | 5 | 5 | 1 | 6.556e-06 | 1 | 1 | 0 | 5 |
| S2 | aimed60 | 5 | 3 | 3 | 1 | 6.648e-06 | 1 | 0 | 1 | 5 |
| S2 | greedy | 1 | 0 | 0 | — | 30.99 | 7.74 | 0 | 121 | 1 |
| S2 | nopegs | 5 | 0 | 0 | — | 27.54 | 250 | 0 | 0 | 5 |
| S2 | proxy_adam | 5 | 1 | 0 | — | 12 | 7 | 1 | 80 | 5 |
| S2 | proxy_lbfgs | 5 | 2 | 0 | — | 4.254 | 18 | 1 | 63 | 5 |
| S2 | rates | 5 | 3 | 0 | — | 1.927 | 22 | 1 | 60 | 5 |
| S2 | state_adam | 5 | 2 | 0 | — | 2.515 | 16 | 1 | 60 | 5 |
| S2 | state_lbfgs | 5 | 2 | 1 | 47 | 4.053 | 18 | 1 | 61 | 5 |
| S2 | tuned20 | 5 | 5 | 5 | 66 | 0.04551 | 66 | 1 | 0 | 5 |
| S2 | tuned60 | 5 | 3 | 3 | 44 | 0.04836 | 44 | 0 | 21 | 5 |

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
| state_lbfgs | 5/5 · 7 | 5/5 · 9 | 5/5 · 21 | 5/5 · 38 | 5/5 · 51 |
| tuned20 | 5/5 · 5 | 5/5 · 8 | 5/5 · 25 | 5/5 · 41 | 5/5 · 64 |
| tuned60 | 5/5 · 5 | 5/5 · 8 | 5/5 · 25 | 5/5 · 41 | 5/5 · 64 |

## S2 absolute RMS hits and median first-hit rollout

| Method | 5 mm | 1 mm | 0.3 mm | 0.1 mm | 0.05 mm |
|---|---:|---:|---:|---:|---:|
| aimed20 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 | 5/5 · 1 |
| aimed60 | 3/5 · 1 | 3/5 · 1 | 3/5 · 1 | 3/5 · 1 | 3/5 · 1 |
| greedy | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — | 0/1 · — |
| nopegs | 1/5 · 183 | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| proxy_adam | 1/5 · 40 | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| proxy_lbfgs | 3/5 · 32 | 0/5 · — | 0/5 · — | 0/5 · — | 0/5 · — |
| rates | 3/5 · 9 | 2/5 · 47.5 | 0/5 · — | 0/5 · — | 0/5 · — |
| state_adam | 3/5 · 13 | 1/5 · 143 | 0/5 · — | 0/5 · — | 0/5 · — |
| state_lbfgs | 4/5 · 5.5 | 1/5 · 19 | 1/5 · 37 | 1/5 · 41 | 1/5 · 47 |
| tuned20 | 5/5 · 5 | 5/5 · 23 | 5/5 · 30 | 5/5 · 65 | 5/5 · 66 |
| tuned60 | 4/5 · 5 | 4/5 · 24 | 3/5 · 32 | 3/5 · 41 | 3/5 · 44 |

## Individual runs

| Scene | Method | Seed | Status | RMS (mm) | RMS − e_fit (mm) | Solved | Rollouts | Snaps | Infeasible | W violation | Peak penetration (mm) | Gap step | Target-side branch |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| S1 | H1 | 0 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | H1 | 1 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | H1 | 2 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | H1 | 3 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | H1 | 4 | completed | — | — | — | — | — | — | — | — | — | — |
| S1 | aimed20 | 0 | completed | 6.242e-06 | 6.242e-06 | True | 1 | 0 | 0 | 0.0 | 0.08782220365875087 | — | — |
| S1 | aimed20 | 1 | completed | 6.545e-06 | 6.545e-06 | True | 1 | 0 | 0 | 0.0 | 0.08996220364212992 | — | — |
| S1 | aimed20 | 2 | completed | 6.244e-06 | 6.244e-06 | True | 1 | 0 | 0 | 0.0 | 0.08744648643502564 | — | — |
| S1 | aimed20 | 3 | completed | 6.244e-06 | 6.244e-06 | True | 1 | 0 | 0 | 0.0 | 0.0929992349799312 | — | — |
| S1 | aimed20 | 4 | completed | 6.172e-06 | 6.172e-06 | True | 1 | 0 | 0 | 0.0 | 0.08986600884759027 | — | — |
| S1 | aimed60 | 0 | completed | 6.257e-06 | 6.257e-06 | True | 1 | 0 | 0 | 0.0 | 0.08978213260129458 | — | — |
| S1 | aimed60 | 1 | completed | 6.245e-06 | 6.245e-06 | True | 1 | 0 | 0 | 0.0 | 0.08959512828576183 | — | — |
| S1 | aimed60 | 2 | completed | 6.406e-06 | 6.406e-06 | True | 1 | 0 | 0 | 0.0 | 0.0890387610478563 | — | — |
| S1 | aimed60 | 3 | completed | 8.202e-06 | 8.202e-06 | True | 1 | 0 | 0 | 0.0 | 0.08986720699279138 | — | — |
| S1 | aimed60 | 4 | completed | 6.241e-06 | 6.241e-06 | True | 1 | 0 | 0 | 0.0 | 0.0898031202831058 | — | — |
| S1 | greedy | 0 | completed | 2.131 | 2.131 | True | 2.31 | 0 | 5 | 0.21062285892569688 | 0.08314706118153076 | — | — |
| S1 | nopegs | 0 | completed | 4.28 | 4.28 | False | 250 | 0 | 0 | 4.965609110106274 | 0.17491393255061535 | — | — |
| S1 | nopegs | 1 | completed | 4.28 | 4.28 | False | 149 | 0 | 0 | 8.10717260805653 | 0.05022842617081677 | — | — |
| S1 | nopegs | 2 | completed | 4.28 | 4.28 | False | 233 | 0 | 0 | 4.965541792275113 | 0.0347307297787966 | — | — |
| S1 | nopegs | 3 | completed | 4.28 | 4.28 | False | 250 | 0 | 0 | 8.107160434688828 | 0.03473132031909382 | — | — |
| S1 | nopegs | 4 | completed | 4.28 | 4.28 | False | 203 | 0 | 0 | 8.107168146189116 | 0.03473145668830835 | — | — |
| S1 | proxy_adam | 0 | completed | 1.313 | 1.313 | True | 250 | 0 | 0 | 0.0 | 0.09625284806837053 | — | — |
| S1 | proxy_adam | 1 | completed | 0.4187 | 0.4187 | True | 250 | 0 | 0 | 0.0 | 0.08893349963998848 | — | — |
| S1 | proxy_adam | 2 | completed | 0.7716 | 0.7716 | True | 250 | 0 | 0 | 0.0 | 0.08843723339510556 | — | — |
| S1 | proxy_adam | 3 | completed | 0.2646 | 0.2646 | True | 250 | 0 | 0 | 0.0 | 0.09007307565307016 | — | — |
| S1 | proxy_adam | 4 | completed | 1.543 | 1.543 | True | 250 | 0 | 0 | 0.0 | 0.0880885762204707 | — | — |
| S1 | proxy_lbfgs | 0 | completed | 1.312 | 1.312 | True | 250 | 0 | 2 | 0.0 | 0.09345127508214937 | — | — |
| S1 | proxy_lbfgs | 1 | completed | 0.5313 | 0.5313 | True | 250 | 0 | 0 | 0.0 | 0.08850745615560443 | — | — |
| S1 | proxy_lbfgs | 2 | completed | 0.4663 | 0.4663 | True | 78 | 0 | 1 | 0.0 | 0.08884436741042959 | — | — |
| S1 | proxy_lbfgs | 3 | completed | 0.253 | 0.253 | True | 50 | 0 | 0 | 0.0 | 0.09018862039860201 | — | — |
| S1 | proxy_lbfgs | 4 | completed | 0.4876 | 0.4876 | True | 158 | 0 | 0 | 0.0 | 0.08948800872408957 | — | — |
| S1 | rates | 0 | completed | 0.03082 | 0.03082 | True | 62 | 0 | 0 | 0.0 | 0.09502086146730149 | — | — |
| S1 | rates | 1 | completed | 0.02763 | 0.02763 | True | 46 | 0 | 0 | 0.0 | 0.08937821179658828 | — | — |
| S1 | rates | 2 | completed | 0.04894 | 0.04894 | True | 67 | 0 | 0 | 0.0 | 0.08923130844474061 | — | — |
| S1 | rates | 3 | completed | 0.04671 | 0.04671 | True | 69 | 0 | 0 | 0.0 | 0.0895817271866807 | — | — |
| S1 | rates | 4 | completed | 0.0482 | 0.0482 | True | 59 | 0 | 0 | 0.0 | 0.08997676998961229 | — | — |
| S1 | state_adam | 0 | completed | 0.7079 | 0.7079 | True | 250 | 0 | 0 | 0.0 | 0.09835618533710067 | — | — |
| S1 | state_adam | 1 | completed | 0.4198 | 0.4198 | True | 250 | 0 | 0 | 0.0 | 0.08891073130873339 | — | — |
| S1 | state_adam | 2 | completed | 0.2537 | 0.2537 | True | 250 | 0 | 0 | 0.0 | 0.08920366821061829 | — | — |
| S1 | state_adam | 3 | completed | 0.0901 | 0.0901 | True | 250 | 0 | 0 | 0.0 | 0.08950350789316622 | — | — |
| S1 | state_adam | 4 | completed | 0.3579 | 0.3579 | True | 250 | 0 | 0 | 0.0 | 0.08925782964415083 | — | — |
| S1 | state_lbfgs | 0 | completed | 0.04488 | 0.04488 | True | 41 | 0 | 1 | 0.0 | 0.09636715534501114 | — | — |
| S1 | state_lbfgs | 1 | completed | 0.04043 | 0.04043 | True | 50 | 0 | 0 | 0.0 | 0.08927939720325753 | — | — |
| S1 | state_lbfgs | 2 | completed | 0.04323 | 0.04323 | True | 58 | 0 | 0 | 0.0 | 0.08943599204610381 | — | — |
| S1 | state_lbfgs | 3 | completed | 0.04724 | 0.04724 | True | 61 | 0 | 0 | 0.0 | 0.08970682595426521 | — | — |
| S1 | state_lbfgs | 4 | completed | 0.04822 | 0.04822 | True | 51 | 0 | 3 | 0.0 | 0.09014185872373986 | — | — |
| S1 | tuned20 | 0 | completed | 0.03715 | 0.03715 | True | 62 | 0 | 0 | 0.0 | 0.08791080103934257 | — | — |
| S1 | tuned20 | 1 | completed | 0.04519 | 0.04519 | True | 43 | 0 | 0 | 0.0 | 0.08993272685824463 | — | — |
| S1 | tuned20 | 2 | completed | 0.03521 | 0.03521 | True | 74 | 0 | 0 | 0.0 | 0.08735018615400533 | — | — |
| S1 | tuned20 | 3 | completed | 0.0499 | 0.0499 | True | 74 | 0 | 0 | 0.0 | 0.0929992349799312 | — | — |
| S1 | tuned20 | 4 | completed | 0.04348 | 0.04348 | True | 64 | 0 | 0 | 0.0 | 0.08991163490099444 | — | — |
| S1 | tuned60 | 0 | completed | 0.03657 | 0.03657 | True | 60 | 0 | 0 | 0.0 | 0.0902151949415432 | — | — |
| S1 | tuned60 | 1 | completed | 0.0347 | 0.0347 | True | 44 | 0 | 0 | 0.0 | 0.08957099684250153 | — | — |
| S1 | tuned60 | 2 | completed | 0.03698 | 0.03698 | True | 72 | 0 | 0 | 0.0 | 0.08891892010011795 | — | — |
| S1 | tuned60 | 3 | completed | 0.04797 | 0.04797 | True | 71 | 0 | 0 | 0.0 | 0.08981910394945808 | — | — |
| S1 | tuned60 | 4 | completed | 0.04084 | 0.04084 | True | 64 | 0 | 0 | 0.0 | 0.0898015899878507 | — | — |
| S2 | H1 | 0 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | H1 | 1 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | H1 | 2 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | H1 | 3 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | H1 | 4 | completed | — | — | — | — | — | — | — | — | — | — |
| S2 | aimed20 | 0 | completed | 6.396e-06 | 6.396e-06 | True | 1 | 0 | 0 | 0.01864416629992191 | 0.07767918786836733 | 52 | True |
| S2 | aimed20 | 1 | completed | 6.289e-06 | 6.289e-06 | True | 1 | 0 | 0 | 0.01787781751238729 | 0.08042375089226117 | 53 | True |
| S2 | aimed20 | 2 | completed | 6.94e-06 | 6.94e-06 | True | 1 | 0 | 0 | 0.05704641932445148 | 0.08095252589566948 | 58 | True |
| S2 | aimed20 | 3 | completed | 6.775e-06 | 6.775e-06 | True | 1 | 0 | 0 | 0.01824515508034026 | 0.07955911834958349 | 49 | True |
| S2 | aimed20 | 4 | completed | 6.556e-06 | 6.556e-06 | True | 1 | 1 | 0 | 0.01749480700233276 | 0.07974201503212555 | 47 | True |
| S2 | aimed60 | 0 | completed | 6.991e-06 | 6.991e-06 | True | 1 | 0 | 0 | 0.01864416629992191 | 0.12998746399459082 | 54 | True |
| S2 | aimed60 | 1 | completed | 6.079e-06 | 6.079e-06 | True | 1 | 0 | 0 | 0.01787781751238729 | 0.07999598154722135 | 54 | True |
| S2 | aimed60 | 2 | completed | — | — | False | 0 | 0 | 1 | 0.050421576910277266 | 0.0 | — | — |
| S2 | aimed60 | 3 | completed | 6.305e-06 | 6.305e-06 | True | 1 | 0 | 0 | 0.01824515508034026 | 0.07936360427582972 | 49 | True |
| S2 | aimed60 | 4 | completed | 67.55 | 67.55 | False | 1 | 0 | 0 | 0.01749480700233276 | 0.10730002548488618 | 47 | True |
| S2 | greedy | 0 | completed | 30.99 | 30.99 | False | 7.74 | 0 | 121 | 2.359096151875729 | 0.0 | — | False |
| S2 | nopegs | 0 | completed | 50.81 | 50.81 | False | 250 | 0 | 0 | 8.10717300588039 | 0.35279034856201125 | — | False |
| S2 | nopegs | 1 | completed | 4.28 | 4.28 | False | 183 | 0 | 0 | 8.107173027790976 | 0.06090305172657892 | 55 | True |
| S2 | nopegs | 2 | completed | — | — | False | 250 | 0 | 0 | 8.107173022426988 | 0.0 | — | — |
| S2 | nopegs | 3 | completed | — | — | False | 250 | 0 | 0 | 4.965580614755709 | 0.0 | — | — |
| S2 | nopegs | 4 | completed | — | — | False | 250 | 0 | 0 | 8.107173426187321 | 0.0 | — | — |
| S2 | proxy_adam | 0 | completed | 12 | 12 | False | 7 | 0 | 20 | 0.019006743578145274 | 0.1881730296908364 | 56 | True |
| S2 | proxy_adam | 1 | completed | 1.237 | 1.237 | True | 250 | 0 | 0 | 0.018012724925681955 | 0.08341166325023797 | 55 | True |
| S2 | proxy_adam | 2 | completed | 22.3 | 22.3 | False | 1 | 0 | 20 | 0.05745124819862013 | 0.0796400607474268 | 58 | True |
| S2 | proxy_adam | 3 | completed | 7.087 | 7.087 | False | 4 | 0 | 20 | 0.0184469507394779 | 0.07802778648990927 | 51 | True |
| S2 | proxy_adam | 4 | completed | 28.32 | 28.32 | False | 7 | 1 | 20 | 0.11168693673294405 | 0.35617804750929727 | 51 | True |
| S2 | proxy_lbfgs | 0 | completed | 4.254 | 4.254 | False | 18 | 0 | 20 | 0.019080882534317903 | 0.18242611606508058 | 56 | True |
| S2 | proxy_lbfgs | 1 | completed | 1.304 | 1.304 | True | 250 | 0 | 0 | 0.01782045482237883 | 0.08362897756630447 | 54 | True |
| S2 | proxy_lbfgs | 2 | completed | 16.8 | 16.8 | False | 9 | 0 | 20 | 0.052045551871463425 | 0.08002548441881155 | 58 | True |
| S2 | proxy_lbfgs | 3 | completed | 5.247 | 5.247 | False | 13 | 0 | 20 | 0.018292752604146645 | 0.08043179572926953 | 50 | True |
| S2 | proxy_lbfgs | 4 | completed | 1.759 | 1.759 | True | 86 | 1 | 3 | 0.09930169962651081 | 0.10033124263756493 | 49 | True |
| S2 | rates | 0 | completed | 1.927 | 1.927 | True | 22 | 0 | 20 | 0.01911320904820349 | 0.18017756142104518 | 57 | True |
| S2 | rates | 1 | completed | 0.4169 | 0.4169 | True | 250 | 0 | 0 | 0.01802402141920033 | 0.07828734469143492 | 55 | True |
| S2 | rates | 2 | completed | 19.17 | 19.17 | False | 12 | 0 | 20 | 0.05534926773818516 | 0.07965993627419982 | 58 | True |
| S2 | rates | 3 | completed | 5.235 | 5.235 | False | 15 | 0 | 20 | 0.018266566675259596 | 0.08206927082817991 | 49 | True |
| S2 | rates | 4 | completed | 0.9036 | 0.9036 | True | 250 | 1 | 0 | 0.017567405393013005 | 0.08795674760684463 | 48 | True |
| S2 | state_adam | 0 | completed | 2.515 | 2.515 | False | 16 | 0 | 20 | 0.019047012265382912 | 0.17760666207191841 | 56 | True |
| S2 | state_adam | 1 | completed | 0.9403 | 0.9403 | True | 250 | 0 | 0 | 0.017950159711159777 | 0.08094460985801424 | 55 | True |
| S2 | state_adam | 2 | completed | 22.3 | 22.3 | False | 1 | 0 | 20 | 0.05745124819862013 | 0.0796400607474268 | 58 | True |
| S2 | state_adam | 3 | completed | 6.364 | 6.364 | False | 4 | 0 | 20 | 0.018187382746439815 | 0.0786225797745517 | 49 | True |
| S2 | state_adam | 4 | completed | 2.071 | 2.071 | True | 250 | 1 | 0 | 0.0647539940375883 | 0.0848091455388604 | 47 | True |
| S2 | state_lbfgs | 0 | completed | 4.053 | 4.053 | False | 18 | 0 | 20 | 0.01909147227896102 | 0.18461830382561495 | 56 | True |
| S2 | state_lbfgs | 1 | completed | 0.04747 | 0.04747 | True | 47 | 0 | 1 | 0.01795785696729782 | 0.0801577762175737 | 55 | True |
| S2 | state_lbfgs | 2 | completed | 19.73 | 19.73 | False | 14 | 0 | 20 | 0.056294536712846066 | 0.08024151607620086 | 58 | True |
| S2 | state_lbfgs | 3 | completed | 4.464 | 4.464 | False | 10 | 0 | 20 | 0.018199936218297325 | 0.0815453642356058 | 49 | True |
| S2 | state_lbfgs | 4 | completed | 1.19 | 1.19 | True | 82 | 1 | 0 | 0.01755004720939654 | 0.08998196202777975 | 47 | True |
| S2 | tuned20 | 0 | completed | 0.0332 | 0.0332 | True | 77 | 0 | 0 | 0.01864416629992191 | 0.07763905956568312 | 52 | True |
| S2 | tuned20 | 1 | completed | 0.04828 | 0.04828 | True | 44 | 0 | 0 | 0.01787781751238729 | 0.0802269172117398 | 53 | True |
| S2 | tuned20 | 2 | completed | 0.04546 | 0.04546 | True | 75 | 0 | 0 | 0.05704641932445148 | 0.08095847660053238 | 58 | True |
| S2 | tuned20 | 3 | completed | 0.04851 | 0.04851 | True | 39 | 0 | 0 | 0.01824515508034026 | 0.07951484376890472 | 49 | True |
| S2 | tuned20 | 4 | completed | 0.04551 | 0.04551 | True | 66 | 1 | 0 | 0.01749480700233276 | 0.07966908829954919 | 47 | True |
| S2 | tuned60 | 0 | completed | 0.04804 | 0.04804 | True | 83 | 0 | 1 | 0.01864416629992191 | 0.12983168301166845 | 54 | True |
| S2 | tuned60 | 1 | completed | 0.04829 | 0.04829 | True | 44 | 0 | 0 | 0.01787781751238729 | 0.0796647434335579 | 54 | True |
| S2 | tuned60 | 2 | completed | 18.24 | 18.24 | False | 10 | 0 | 20 | 0.056063972498287984 | 0.08022452438233643 | 58 | True |
| S2 | tuned60 | 3 | completed | 0.04836 | 0.04836 | True | 37 | 0 | 0 | 0.01824515508034026 | 0.0790810496283205 | 49 | True |
| S2 | tuned60 | 4 | completed | 70.88 | 70.88 | False | 209 | 0 | 0 | 0.01749480700233276 | 0.11309478880737467 | 47 | True |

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
