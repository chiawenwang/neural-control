"""Implicit (adjoint) gradients of quasi-static equilibria, NumPy only.

The boundary map ``d(q_b)/d(u)`` is ``SimulatorEnv_3D.boundary_jacobian``; the
per-step pull :func:`step_pull` is the one piece every gradient method shares
(the reverse implementation :func:`multistep_adjoint_gradient`, and the online
accumulation to come).
"""
import warnings

import numpy as np

from SimulatorEnv_3D import boundary_jacobian


def implicit_final_control_grad(J, free_index, fixed_index, a_free, control_6d, deltaL,
                                 dim=3, twist=False):
    """Single-step implicit gradient ``dL/du`` (12,) of a loss on the final
    equilibrium: :func:`step_pull` with no regularization.  ``dim`` and
    ``twist`` are accepted for old callers and ignored (3D, always twisting)."""
    return step_pull(J, free_index, fixed_index, a_free, control_6d, deltaL)


def step_pull(J, free_index, fixed_index, a_k, u_k, deltaL, jac_reg=0.0, factor=None):
    """``pi_k = B(u_k)^T S_k^T a_k``, shape (12,): step k's loss source pulled onto its pose.

    ``J`` is step k's symmetric equilibrium Hessian (what the stepping
    returns), ``S_k = -J_ff^{-1} J_fb`` its sensitivity of the free DOFs to
    the clamped ones, ``a_k`` a vector over the free DOFs (``dL/dq_free`` for
    the state method, the accumulated future sources for the frozen tangent),
    ``u_k`` the 12D pose the step was solved under, and ``B`` the boundary map
    :func:`SimulatorEnv_3D.boundary_jacobian` (``deltaL`` selects it).  One
    adjoint solve with ``J_ff``, no ``S`` formed.  Pure NumPy.

    ``factor`` (a :class:`newton.CholeskyFactor` of this ``J_ff``, the step's
    stability check): the solve is two triangular solves with it, nothing is
    factored (the online gradient).  None: :func:`adjoint_pull` factors
    ``J_ff`` itself (the reverse implementation).
    """
    if factor is None:
        g_qb = adjoint_pull(J, free_index, fixed_index, a_k, jac_reg)
    else:
        if jac_reg:
            raise ValueError("a stored factor is of J_ff itself; jac_reg must be 0 with it")
        N_ADJOINT_SOLVES[0] += 1
        g_qb = -(J[np.ix_(free_index, fixed_index)].T @ factor.solve(a_k))
    return boundary_jacobian(u_k, deltaL).T @ g_qb


def local_dxf_dxb(J, free_index, fixed_index, jac_reg=0.0):
    """
    Single-step implicit sensitivity dq_free/dq_b (determined purely by that
    step's equilibrium Jacobian, near the current equilibrium point).

    From the implicit function theorem applied to the equilibrium residual
    r_f(q_f, q_b) = 0:
        J_ff @ dq_f + J_fb @ dq_b = 0
        => dq_f/dq_b = -J_ff^{-1} @ J_fb

    Returns:
      dxf_dxb : shape (n_free, 4*dim)
    """
    J_ff = J[np.ix_(free_index, free_index)]
    J_fb = J[np.ix_(free_index, fixed_index)]
    if jac_reg:
        J_ff = J_ff + jac_reg * np.eye(J_ff.shape[0], dtype=J_ff.dtype)
    try:
        dxf_dxb = -np.linalg.solve(J_ff, J_fb)
    except np.linalg.LinAlgError:
        dxf_dxb = -np.linalg.lstsq(J_ff, J_fb, rcond=None)[0]
    return dxf_dxb


#: The multi-step adjoint gradients ``train.grad_method`` selects between (see
#: :func:`multistep_adjoint_gradient`); the first is the default.
GRAD_METHODS = ("state", "proxy")


def multistep_adjoint_gradient(u_seq, J_list, free_index, fixed_index, deltaL,
                                a_free_per_step, jac_reg=0.0, dim=3, twist=False,
                                *, grad_method):
    """
    Per-step adjoint vectors of a T-step quasi-static rollout, for either
    gradient method (``train.grad_method``).

    This is the *reverse* implementation (paper Sec. IV-C, (ii)): the rollout
    keeps the Hessians it needs and the pulls are made after it ends, from
    the back.  It stays as the reference the online accumulation is checked
    against and compared with (cost, memory); both use :func:`step_pull`.

    Notation, for the steps k = 0..T-1:
      - r_k   the rate the policy outputs; the executed command is
              u_k = u_{k-1} + dlam * r_k (traj_opt.commands)
      - B_k   d(q_b)/d(u) at u_k (``SimulatorEnv_3D.boundary_jacobian``,
              computed from u_k when needed, never stored)
      - S_k   dq_free/dq_b = -J_ff^{-1} J_fb at step k's equilibrium,
              applied through one adjoint solve (:func:`step_pull`)
      - a_k   dL/dq_free_k; zero on a step that carries no loss term

    Both methods take the same forward pass (the states the warm-started
    Newton solves actually reached), solve with each step's own Jacobian, and
    give a lower-triangular dL/dr_j summed from the back.  They differ only in
    which step's S projects a later step's loss, and so in what the result is
    attached to:

    ``state`` -- exact; the default
        On one equilibrium branch the state depends only on the current
        boundary, q_k = X(q_b,k), so each a_k is projected by its own S_k::

            p_k = B_k^T S_k^T a_k                     (row k of the result)

        p_k is dL/du_k.  Attached to the executed command u_k, autograd's pass
        back through the integration sums it onto every earlier rate,
        dL/dr_j = dlam * sum_{k>=j} p_k.  No third derivatives appear, and on
        the branch the rollout followed this is the exact gradient.  A step
        with a_k = 0 needs no solve, so a terminal loss costs one.

    ``proxy`` -- frozen tangent
        Differentiate q_free = q_free(0) + int S B r dlam and drop the term in
        dS/dtheta (it needs the energy's third derivative).  The future
        losses are summed in state space first and projected by the S of the
        step where the control was applied::

            A_j = a_j + A_{j+1},   A_T = 0
            q_j = B_j^T S_j^T A_j                     (row j of the result)

        dL/dr_j = dlam * q_j, so q_j belongs on the *rate* r_j: attached to
        u_j, autograd would sum the future losses a second time.  It treats
        the state as remembering a perturbation perfectly
        (dq_{k+1}/dq_k = I), which is exact only while S stays constant along
        the path; finer steps do not make the error go away.  It is the
        backward recursion of the original submission code
        (adjoint_RHC_any_node.py), which put it on the network's rate output.

    Parameters
    ----------
    u_seq : np.ndarray, shape (T, n_u)
        The actual accumulated (absolute) control applied at each step:
        [x_l,y_l,z_l,th_l,ph_l,yaw_l, x_r,y_r,z_r,th_r,ph_r,yaw_r] (n_u=12).
    J_list : list[np.ndarray], length T
        The symmetric equilibrium Hessian the stepping returned at each step
        (only the steps with a nonzero source are read).
    free_index, fixed_index : np.ndarray
        Free / boundary DOF indices (consistent with the environment).
    deltaL : float
        Discretization length of the rod.
    a_free_per_step : np.ndarray, shape (T, n_free)
        Gradient of step k's loss w.r.t. that step's free DOFs, dL_k/dq_free_k;
        rows are zero for steps with no attached loss term (e.g. the
        point-to-point task only has a loss at the final step).
    jac_reg : float
        Shift ``jac_reg * I`` added to ``J_ff``; 0 (the paper's) for the exact
        gradient.
    dim, twist :
        Accepted for old callers and ignored: the rod is 3D and always
        twisting, so the pose is 12D and the boundary has 14 DOFs.
    grad_method : str
        ``state`` or ``proxy`` (:data:`GRAD_METHODS`).  Required, so a caller
        cannot fall back on a default without saying so.

    Returns
    -------
    g_seq : np.ndarray, shape (T, n_u)
        ``state``: p_k = dL/du_k, for the executed commands.
        ``proxy``: q_j, for the rates (dL/dr_j = dlam * q_j).
    """
    if grad_method not in GRAD_METHODS:
        raise ValueError(f"grad_method must be one of {GRAD_METHODS}, got {grad_method!r}")
    accumulate = grad_method == "proxy"
    u_seq = np.asarray(u_seq, dtype=float)
    a_free_per_step = np.asarray(a_free_per_step, dtype=float)
    T, nu = u_seq.shape

    g_seq = np.zeros((T, nu), dtype=float)
    A = np.zeros(len(free_index), dtype=float)

    for i in range(T - 1, -1, -1):
        A = (A if accumulate else 0.0) + a_free_per_step[i]     # proxy: A_i; state: a_i
        if not A.any():                     # S_i^T 0 = 0: nothing to solve for
            continue

        g_seq[i] = step_pull(J_list[i], free_index, fixed_index, A, u_seq[i], deltaL, jac_reg)

    return g_seq


#: How many adjoint solves :func:`adjoint_pull` has made (H1 cost bookkeeping).
N_ADJOINT_SOLVES = [0]
#: How many of them fell back to LU because ``J_ff`` was not positive definite.
N_ADJOINT_FALLBACKS = [0]


def adjoint_pull(J, free_index, fixed_index, a_free, jac_reg=0.0):
    """``dL/dq_b = S^T a = -J_fb^T eta`` with ``J_ff eta = a``.

    ``J`` is the symmetric Hessian of the total potential at the realized
    equilibrium (what the stepping returns), positive definite over the free
    DOFs at a stable one, so the solve uses its Cholesky factor.  A state
    where that fails is unstable -- the rollout should have rejected it -- and
    the solve falls back to LU, counted in :data:`N_ADJOINT_FALLBACKS` and
    warned about once; a singular ``J_ff`` raises ``LinAlgError``.
    ``jac_reg`` adds ``jac_reg * I`` to ``J_ff``; keep it 0 for the exact
    gradient.
    """
    from scipy.linalg import cho_factor, cho_solve, LinAlgError
    from newton import COUNTERS
    J_ff = J[np.ix_(free_index, free_index)]
    J_fb = J[np.ix_(free_index, fixed_index)]
    if jac_reg:
        J_ff = J_ff + jac_reg * np.eye(J_ff.shape[0], dtype=J_ff.dtype)
    N_ADJOINT_SOLVES[0] += 1
    COUNTERS["adjoint_factorizations"] += 1
    try:
        cf = cho_factor(J_ff, lower=True, check_finite=False)
        COUNTERS["adjoint_triangular_solves"] += 2
        eta = cho_solve(cf, a_free, check_finite=False)
    except LinAlgError:
        N_ADJOINT_FALLBACKS[0] += 1
        if N_ADJOINT_FALLBACKS[0] == 1:
            warnings.warn("adjoint_pull: J_ff is not positive definite (an unstable state); "
                          "solving with LU instead of Cholesky. Counted in N_ADJOINT_FALLBACKS.",
                          stacklevel=2)
        eta = np.linalg.solve(J_ff, a_free)          # LinAlgError if singular
    return -(J_fb.T @ eta)
