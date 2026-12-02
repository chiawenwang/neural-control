# Neural Control: Manipulating DLOs by Shaping Their Energy Landscape

This repository implements quasi-static simulation and control of deformable
linear objects using NumPy and SciPy. Start with the standalone DER demo to
see a clamped rod bend, twist, and interact with a peg.

## 1. Discrete elastic rod (DER)

Same formulation as the [MAE 263F DER code](https://github.com/StructuresComp/mae-263F/tree/main/src/der).

- **DOFs.** $N$ nodes and $N-1$ edge angles, stored positions first: $q = [\,x_0,\dots,x_{N-1}\mid\theta^0,\dots,\theta^{N-2}\,]$.
- **Frames.** Reference frame per edge carried by *time-parallel transport* (state: $a_1$, reference twist, end offsets); material frame $m_1, m_2$ = reference frame rotated by $\theta^j$.
- **Energy** $E = E_s + E_b + E_t + E_c$ under gravity:
  - stretching $\tfrac{EA}{2}\sum_j \bar e_j(|e^j|/\bar e_j - 1)^2$;
  - bending $\tfrac{EI}{2\bar\ell_i}\sum_i\|\kappa_i - \bar\kappa_i\|^2$, $\kappa_i = (\tfrac12\kappa b\cdot(m_2^{e}+m_2^{f}),\,-\tfrac12\kappa b\cdot(m_1^{e}+m_1^{f}))$;
  - twisting $\tfrac{GJ}{2\bar\ell_i}\sum_i(\theta^i-\theta^{i-1}+\psi_i^{\mathrm{ref}})^2$, with Panetta et al. (2019) Hessian correction;
  - contact: edge-sampled squared-softplus penalty on the signed clearance to cylindrical pegs (smooth, frictionless).
- **Boundary.** Each clamp prescribes two end nodes and the end-edge angle. Gripper pose $u=(p,\alpha,\beta,\gamma)$: position, azimuth, elevation, roll; $R = R_z(\alpha)R_y(-\beta)R_x(\gamma)$. The Euler chart is singular at $|\beta|=\pi/2$ (warning near it, error at it).
- **Quasi-static stepping.** Each step solves $\nabla_x E = F_{\mathrm{ext}}$ by globalized Newton, warm-started (optionally first-order predicted), with continuation substeps, a Cholesky stability check, and energy descent at folds (snap-through). The frame state is committed only on accepted states and rolled back on failure.

### DER simulation demo

This simulation-only demo compares a quasi-static 3D discrete elastic rod
with and without smooth peg contact. It shows bending and twist and records
any snap-through detected by the continuation solver. It uses no neural
controller or trajectory optimization.

The two clamps start at the same height, 0.465 m apart on a 0.5 m rod.
Both point down into the span, giving the rod a pronounced sag in the
`x–z` plane. The right clamp holds its position
while its tangent and material frame rotate together through 180° about
`+x`. The tangent sweeps a cone from downward through sideways to upward.
A horizontal peg along `y` sits directly above the sag at midspan, with its
axis 44 mm below the clamp plane. The dashed curve traces the right tangent
tip, and the short purple arrows show the rod's material directors.

```bash
conda env create -f requirement.yml
conda activate neural-control
python media/scripts/make_demo_der_rotation.py
python media/scripts/make_demo_der_rotation.py --direction -1 --steps 90 --span-ratio 0.95 \
    --no-gif --out media/demo_der/reverse
```

The default run takes 180 steps and about 35 seconds on a CPU. Use
`--span-ratio` to change clamp separation
as a fraction of rod length and `--peg-height` to set the peg axis height in
metres relative to the clamp plane. `--frames` selects the exported progress
fractions and `--fps` sets GIF playback speed.

- `media/demo_der/{with_peg,no_peg}/` (not tracked by git) contains each case's `rollout.gif`,
  `frame_*.png`, and `traj.npz`. The archive stores equilibrated node
  positions, edge angles, material directors, energy terms, signed surface
  clearance, contact force, and solver diagnostics. If a step fails, the
  archive keeps the completed equilibria and records the failure.
- `comparison.gif` synchronizes the two cases, `comparison_keyframes.png`
  shows the same progress values in two rows, and `comparison_peg_axis.png`
  projects the keyframes onto the `x–z` plane along the peg axis. `energy.png`
  compares energy terms and marks any snap-through steps.

In the default run the rod initially sags 85 mm below the clamps. Smooth
contact reaches the reporting threshold at step 78, with a minimum signed
surface clearance of +0.025 mm. Both rollouts converge through 180° without
snap-through.

![Synchronized DER rotation with and without a peg](img/demo_der/comparison.gif)

![Five DER rotation keyframes for each contact condition](img/demo_der/comparison_keyframes.png)

![The same keyframes projected along the peg axis onto the x-z plane](img/demo_der/comparison_peg_axis.png)

## 2. Neural Control

Neural Control optimizes gripper motions through the DER simulator. The
rollout history selects an equilibrium branch, and local implicit
differentiation gives the sensitivity on the selected branch. A terminal
objective needs one adjoint solve at the final equilibrium. The online
implementation reuses the solver's Cholesky factors.

- **Trajectory.** Pose rates $\dot u(\lambda;\xi)$, integrated as $u_k = u_{k-1} + \Delta\lambda\,\dot u(\lambda_{k-1};\xi)$. Parameterizations: MLP $1\!-\!64\!-\!64\!-\!6$ (tanh), direct rates, or end-pose offset.
- **Objectives.** Terminal shape (snap-through admitted) or trajectory tracking of the midpoint (snap-through rejected).
- **Gradient.** At each loss-bearing step $k$: $G_{x,k}\eta_k = a_k$, $\pi_k = -B_k^\top G_{z,k}^\top\eta_k$, $\nabla_\xi L = \sum_k w_k J_k^\top \pi_k$. Accumulated **online** during the forward rollout (`train.grad_impl: online`, default); a reverse implementation and the frozen-tangent baseline are kept for comparison.
- **Optimizer.** L-BFGS with strong-Wolfe line search (Armijo fallback) on full rollouts. A trial is infeasible if it leaves the workspace, fails to reach a stable equilibrium, tunnels through a peg, or (trajectory objectives) snaps through. Adam is available for comparison.

### Training and checks

```bash
# correctness checks (run after any change)
python scripts/checks/check_twist.py
python scripts/checks/check_continuation.py
python scripts/checks/check_adjoint.py

# one training run (proposed method)
python scripts/train_shape.py train --config configs/task_shape_pegs_3d.yaml \
    --out runs/archive/n31/S1 --target S1 --seed 0 \
    --param net --grad-method state --optimizer lbfgs
```

Use `--grad-method proxy --grad-impl reverse` for the frozen-tangent baseline.

The paper experiments run as batches with one launcher each (see
`runs/README.md` for the batches the paper uses):

```bash
bash scripts/exp1_S/run_exp1_v2.sh --plan    # experiment 1, task S (S1, S2): list the jobs
bash scripts/exp2_P/run_exp2_v2.sh --plan    # experiment 2, task P (P1, P2): list the jobs
bash scripts/exp3_M/run_exp3_v1.sh all       # experiment 3, homotopy step count M: starts the batch in tmux
```

## Repository layout

```
configs/
  default.yaml               global defaults (rod, solver, contact, training)
  task_shape_pegs_3d.yaml    S1  terminal shape, two pegs
  task_shape_weave_3d.yaml   S2  terminal shape, branch selection (snap-through)
  task_path_peg_3d.yaml      P1  midpoint path, one peg
  task_path_pegs2_3d.yaml    P2  midpoint path, two pegs (anticipation)
  example_3d.yaml            small scene used by the checks
src/
  energy.py                  rod energies (2010 DER) and frame state
  rodframes.py               parallel transport, reference twist, gripper frames
  SimulatorEnv_3D.py         environment; pose -> boundary map and its Jacobian
  newton.py                  Newton solver, stability check (Cholesky), energy descent
  continuation.py            quasi-static stepping, substeps, snap-through
  contact.py                 smooth peg contact
  implicit_grad_tools.py     adjoint pulls; reverse state-based / frozen-tangent gradients
  traj_opt.py                parameterizations, objectives, online gradient, L-BFGS / Adam
  greedy_control.py          one-step greedy baseline (S)
  path_tracking.py           reference tracker: greedy baseline (P), designed motions
  regular_targets.py         regular targets (arc, S curve, line, arc path) fitted to designed results
  env_factory.py, config.py  config loading, env and peg construction
  utils.py, runlog.py        plotting, run logging
scripts/
  train_shape.py             S tasks: targets, train, greedy, jobs, verify, report
  train_path.py              P tasks: targets, inits, train, greedy, jobs, verify, report
  plot_shape_initialization.py, load_run.py   modules the other scripts import
  exp1_S/                    experiment 1 (S1, S2): launchers, batch supervisor, report, inputs
  exp2_P/                    experiment 2 (P1, P2): launchers, batch supervisor, report, inputs
  exp3_M/                    experiment 3: homotopy step count M (refinement, memory, timing)
  checks/
    check_twist.py           rod model and boundary map vs MAE 263F and finite differences
    check_continuation.py    stepping, stability, snap-through
    check_adjoint.py         gradients vs finite differences; online vs reverse
    check_peg_contact.py, check_targets.py   contact derivatives; target reachability
    fixtures/                frozen scene configs the checks use
paper_figures/               paper figures: one folder per figure (script + exports), common/
media/                       slide animations: scripts/ and one folder per topic
img/                         README images
runs/                        experiment data by experiment and version (index: runs/README.md)
docs/                        reorganization plan and report, the 2026-11-30 cleanup inventory
```

## References

- M. Bergou et al., *Discrete Elastic Rods*, SIGGRAPH 2008; *Discrete Viscous Threads*, SIGGRAPH 2010.
- J. Panetta et al., *X-Shells*, SIGGRAPH 2019 (Hessian correction).
- MAE 263F, [src/der](https://github.com/StructuresComp/mae-263F/tree/main/src/der) (reference DER implementation).
- D. Tong et al., *Neural Control: Adjoint Learning Through Equilibrium Constraints*, ICML 2026.
