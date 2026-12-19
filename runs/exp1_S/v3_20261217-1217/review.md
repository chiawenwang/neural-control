## Review of the results (2026-12-17)

Checked by hand after the batch; the tables above are the batch's own (greedy: after the rerun).

### Unsolved runs of the main methods: why

| Scene | Method | Seed | Final RMS (mm) | Cause |
|---|---|---:|---:|---|
| S1 | state_lbfgs | 3 | 0.066 | fragile: replays land on the mirror branch (85.7 mm) |
| S1 | rates | 3 | 0.095 | fragile: as state_lbfgs s3 (85.7 mm) |
| S1 | proxy_lbfgs | 3 | 3.47 | fragile (all 4 replays 88.5 mm) and above 1 mm |
| S1 | proxy_adam | 3 | 1.42 | budget used, above 1 mm |
| S1 | state_adam | 3 | 16.0 | budget used; commands clipped (y 56 steps, phi 38) |
| S2 | state_lbfgs | 2 | 0.090 | fragile: replays on the mirror branch (85.8 mm) |
| S2 | rates | 2 | 0.106 | fragile: as state_lbfgs s2 |
| S2 | proxy_lbfgs | 2 | 1.26 | fragile (87.3 mm) and above 1 mm |
| S2 | state_lbfgs | 3 | 1.311 | budget used at the workspace bound (y clipped 8 steps) |
| S2 | tuned20 / tuned60 | 3 | 1.311 | the same optimum, y at the bound (10 / 15 steps) |
| S2 | state_adam | 3 | 1.365 | budget used, y at the bound (6 steps) |
| S2 | proxy_lbfgs | 0 | 1.23 | line search stalled |
| S2 | proxy_adam | 0-4 | 1.26-90.4 | budget used; phi at its bound +-1.3 in 3 runs (30-46 steps), s4 on the mirror branch |

**Fragile runs (robust = False).** The rod's out-of-plane bow has two mirror states: the target
bows to one side, and the same commands with the bow on the other side end about 86 mm from
it. Every fragile run passes through y = 0 at the rod's middle node during the motion (S1 at
step 44, S2 at step 35), and which side the bow takes there decides the final shape; the
robustness replays (commands moved by 10 um / 10 urad) flip it. Two kinds:

- S1 (state_lbfgs s3, rates s3): a numerical branch choice. The mid node goes from y = -0.23 /
  +1.3 mm to +8.5 / +7.3 mm in one step; following the same step in 20 substeps, the rod
  passes y = 0 continuously and ends at -7.7 / -6.7 mm. Every state on the way is stable
  (smallest eigenvalue >= 5e-5) and the step has no energy descent, so neither the snap rule
  nor the slip rule sees the jump. The trained motion relies on the coarse step's choice; the
  robustness check rejects it, as it should.
- S2 (state_lbfgs s2, rates s2): physical. The 40-substep path agrees with the single step
  (mid y -0.53 -> +8.13 mm, passing within 0.02 mm of y = 0): the motion crosses the symmetric
  state itself, where a 10 um change of the commands picks the side.

**Seed 3.** Both scenes' hard seed. In S2, three methods (state_lbfgs, tuned20, tuned60) stop at
the same 1.311 mm with the gripper's y on its +-1.5 cm bound: the y limit is what keeps them
above 1 mm (S2's designed motion itself runs at y = +15 mm).

**proxy_adam on S2 (0/5).** The frozen-tangent gradient is far from the true one (H1: proxy
median relative error 0.10-1.04 per seed, state 6e-10-3e-9), and Adam pushes phi into its
+-1.3 bound.

### Greedy: rerun in the workspace box (S1 1/1, S2 0/1)

The first greedy runs failed `in_workspace` only: greedy moved all six gripper coordinates
without the workspace box and wound the yaw up (S1 to -4.5 rad over 447 steps, S2 to -16.7 rad),
while the learned methods project onto the box (in P v3 greedy moved x, z, phi only). Greedy now
keeps the gripper in the same box (src/greedy_control.py `bounds`, set by train_shape greedy;
commit 7e2a2bc), and the two greedy jobs were rerun (13:31; the other 110 kept):

- S1: 357 steps, RMS 3e-8 mm, admissible, solved -- the straight-move scene is solvable greedily.
- S2: stalls after 25 steps at 22.3 mm with the yaw on its bound (-1.3); admissible, not solved.

### aimed20 / aimed60 (5/5, ~1e-8 mm)

The aimed end-pose ablation is given the designed end pose: the target is the equilibrium at that
pose, reached from every initialization without a branch change, so one rollout solves it (as in
v2, where S1 aimed was 5/5 and S2 aimed20 5/5, aimed60 3/5). It is a reference that knows the
answer, not a method.

### nopegs (0/5)

Trained without the pegs and evaluated with them: 6.6 mm (S1 s1, s2, s4; S2 s0-s2) or 14.4 mm
(S1 s0, s3; S2 s3, s4) -- the pegs matter, as intended.

### H1

State gradient against central differences: median relative error 2e-10 to 3e-9 per seed (max
1.7e-8), 4/4 directions on the same branch in every seed; frozen-tangent proxy 0.10-1.04.
