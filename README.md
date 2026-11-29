# Neural Control: Manipulating DLOs by Shaping Their Energy Landscape

Gradient-based trajectory optimization for quasi-static manipulation of deformable linear objects (DLOs). A gripper moves one end of an elastic rod; the rod settles into a local energy minimum selected by the history of the motion, possibly after snap-through; contact with rigid pegs enters the same energy. The method computes the **exact gradient of the whole rollout** by local implicit differentiation of each loss-bearing equilibrium and optimizes the gripper trajectory with L-BFGS.

Pure NumPy/SciPy, no PyTorch.

## Main ideas and advantages

**Key observation.** History selects the equilibrium branch; on a selected regular branch, each equilibrium is a local function of the current boundary alone. The sequential problem therefore reduces to one implicit differentiation per loss-bearing step, coupled only through the pose Jacobian of the trajectory.

| | State-based adjoint (this repo) | Frozen tangent (prior work) |
|---|---|---|
| Gradient | Exact for the discrete rollout, also across earlier snap-through (terminal objectives) | Biased: credit assigned with the sensitivity of the wrong step; bias does not vanish as the homotopy is refined |
| Third derivatives / solver differentiation | None | None |
| Adjoint solves | 1 per loss-bearing step (**1** for a terminal objective) | M, always |
| Factorization | Reuses the Cholesky factor of the stability check | Refactors |
| Memory | Independent of the horizon M (online) | Stores every Hessian |

Verified against central finite differences of full rollouts to ~1e-9 relative error, with contact, substeps and snap-through (`scripts/check_adjoint.py`).

## Rod model: 3D discrete elastic rod (Bergou et al. 2010)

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

## Control optimization

- **Trajectory.** Pose rates $\dot u(\lambda;\xi)$, integrated as $u_k = u_{k-1} + \Delta\lambda\,\dot u(\lambda_{k-1};\xi)$. Parameterizations: MLP $1\!-\!64\!-\!64\!-\!6$ (tanh), direct rates, or end-pose offset.
- **Objectives.** Terminal shape (snap-through admitted) or trajectory tracking of the midpoint (snap-through rejected).
- **Gradient.** At each loss-bearing step $k$: $G_{x,k}\eta_k = a_k$, $\pi_k = -B_k^\top G_{z,k}^\top\eta_k$, $\nabla_\xi L = \sum_k w_k J_k^\top \pi_k$. Accumulated **online** during the forward rollout (`train.grad_impl: online`, default); a reverse implementation and the frozen-tangent baseline are kept for comparison.
- **Optimizer.** L-BFGS with strong-Wolfe line search (Armijo fallback) on full rollouts. A trial is infeasible if it leaves the workspace, fails to reach a stable equilibrium, tunnels through a peg, or (trajectory objectives) snaps through. Adam is available for comparison.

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
  load_run.py                load a saved run, diagnostic figure
  run_shape_batch.sh, run_path_batch.sh   batch runs (6 in parallel)
  check_twist.py             rod model and boundary map vs MAE 263F and finite differences
  check_continuation.py      stepping, stability, snap-through
  check_adjoint.py           gradients vs finite differences; online vs reverse
  fixtures/                  frozen scene configs the checks use
paper_figures/               figure scripts for the paper
runs/                        run outputs (only runs/n31/*/targets and inits are tracked)
```

## Usage

```bash
conda env create -f requirement.yml

# correctness checks (run after any change)
python scripts/check_twist.py
python scripts/check_continuation.py
python scripts/check_adjoint.py

# one training run (proposed method)
python scripts/train_shape.py train --config configs/task_shape_pegs_3d.yaml \
    --out runs/n31/S1 --target S1 --seed 0 \
    --param net --grad-method state --optimizer lbfgs
```

Use `--grad-method proxy --grad-impl reverse` for the frozen-tangent baseline.

## References

- M. Bergou et al., *Discrete Elastic Rods*, SIGGRAPH 2008; *Discrete Viscous Threads*, SIGGRAPH 2010.
- J. Panetta et al., *X-Shells*, SIGGRAPH 2019 (Hessian correction).
- MAE 263F, [src/der](https://github.com/StructuresComp/mae-263F/tree/main/src/der) (reference DER implementation).
- D. Tong et al., *Neural Control: Adjoint Learning Through Equilibrium Constraints*, ICML 2026.