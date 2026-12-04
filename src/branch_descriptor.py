"""Equilibrium-branch labels of the rod against the pegs.

A quasi-static rollout ends on one equilibrium branch, and which one is a
discrete fact about the rod and the pegs: on which side of every peg the rod
passes, and whether it touches it.  :func:`descriptor` gives that label for a
state ``q``::

    descriptor(env, q) = ((side_0, contact_0), (side_1, contact_1), ...)

one pair per peg (``traj_opt.pegs_of`` order; the pegs' axes are parallel to
y).  ``side`` is the sign of the vertical (z) offset of the rod from the peg
axis at the rod point closest to that axis in the peg's x-z plane (+1 above,
-1 below); ``contact`` is whether the rod surface's smallest clearance is below
``contact_tol`` (default: the contact report's own threshold, 3 times the
contact model's smoothing length).  The label does not depend on the number of
nodes, so a coarse planning rod and the fine rod are labelled alike.

:func:`margin` is the stability margin of an equilibrium, the smallest
eigenvalue of the free-DOF Hessian ``G_x`` relative to ``EI / deltaL^3``
(:func:`dlo_rrt.min_stiffness_eig`), and :func:`sequence` the run-length
compressed descriptors along a motion.  :class:`TrackingEvaluator` is the
trajectory optimizer's evaluator with both recorded for every evaluation.
"""
from __future__ import annotations

import numpy as np

import traj_opt as T


def closest_point_xz(X, center):
    """The point of the polyline ``X`` (n, 3) closest to the axis through ``center`` (x, z)
    along y, measured in the x-z plane: ``(point (3,), distance)``."""
    X = np.asarray(X, dtype=float)
    c = np.asarray(center, dtype=float)
    a, b = X[:-1], X[1:]
    A, D = a[:, [0, 2]] - c, (b - a)[:, [0, 2]]
    dd = np.sum(D * D, axis=1)
    t = np.where(dd > 1e-24, np.clip(-np.sum(A * D, axis=1) / np.maximum(dd, 1e-300), 0.0, 1.0), 0.0)
    d = np.linalg.norm(A + t[:, None] * D, axis=1)
    i = int(np.argmin(d))
    return a[i] + t[i] * (b[i] - a[i]), float(d[i])


def contact_tolerance(peg):
    """Default ``contact_tol`` [m]: the contact report's touching threshold (3 delta)."""
    return 3.0 * float(peg.eps)


def descriptor(env, q, contact_tol=None):
    """The branch label of ``q``: per peg ``(side, contact)`` (see the module docstring)."""
    X = env.positions(q)
    out = []
    for peg in T.pegs_of(env):
        p, _ = closest_point_xz(X, (peg.cx, peg.cz))
        side = 1 if p[2] - peg.cz >= 0.0 else -1
        tol = contact_tolerance(peg) if contact_tol is None else float(contact_tol)
        contact = bool(peg.report(q)["min_clearance"] < tol)
        out.append((side, contact))
    return tuple(out)


def winding(env, q):
    """Per peg, the angle [turns] the rod polyline sweeps around the peg axis (x-z plane);
    optional finer label (a rod wrapped once around a peg has |winding| near 1)."""
    X = env.positions(q)
    out = []
    for peg in T.pegs_of(env):
        a = np.arctan2(X[:, 2] - peg.cz, X[:, 0] - peg.cx)
        out.append(float(np.sum((np.diff(a) + np.pi) % (2 * np.pi) - np.pi) / (2 * np.pi)))
    return out


def sides(desc):
    """The sides alone of a descriptor."""
    return tuple(s for s, _ in desc)


def label(desc):
    """Compact text of a descriptor: per peg ``a``/``b`` (above/below), upper case when touching."""
    return "".join(("a" if s > 0 else "b").upper() if c else ("a" if s > 0 else "b") for s, c in desc)


def sequence(descs):
    """Run-length compression of a list of descriptors (consecutive repeats dropped)."""
    out = []
    for d in descs:
        if not out or out[-1] != d:
            out.append(d)
    return out


def motion_sequence(env, q_list, q0=None, contact_tol=None):
    """The compressed descriptor sequence of the states ``q_list`` (preceded by ``q0``)."""
    qs = ([q0] if q0 is not None else []) + list(q_list)
    return sequence([descriptor(env, q, contact_tol) for q in qs])


def stiffness_margin(env, J):
    """Smallest eigenvalue of the free block of ``J`` over ``EI / deltaL^3``."""
    f = env.free_index
    G = J[np.ix_(f, f)]
    return float(np.linalg.eigvalsh(0.5 * (G + G.T))[0]) / (env.EI / env.deltaL ** 3)


def schur_margin(env, J):
    """Smallest eigenvalue of the Schur complement of the free block of ``J`` on the node
    positions (the twist angles condensed out), over ``EI / deltaL^3``.  Unlike
    :func:`stiffness_margin`, whose minimum is the rod's lowest torsional mode (twist angles in
    rad against positions in m), this one goes to zero at a fold of the shape."""
    f = env.free_index
    G = J[np.ix_(f, f)]
    G = 0.5 * (G + G.T)
    ip, it = np.flatnonzero(f < env.n_pos), np.flatnonzero(f >= env.n_pos)
    S = G[np.ix_(ip, ip)] - G[np.ix_(ip, it)] @ np.linalg.solve(G[np.ix_(it, it)], G[np.ix_(it, ip)])
    return float(np.linalg.eigvalsh(0.5 * (S + S.T))[0]) / (env.EI / env.deltaL ** 3)


def margin(env, q, u):
    """The stability margin of the equilibrium ``q`` under the pose ``u``: smallest eigenvalue
    of the free-DOF Hessian ``G_x`` (relative to ``EI / deltaL^3``, as
    :func:`dlo_rrt.min_stiffness_eig`).  The Hessian is the solver's at ``q`` (one
    Newton solve from ``q``, which is already converged); the environment is left as it was."""
    state = env.get_state()
    frame = env.energy.get_frame_state()
    try:
        node = env._control_node_from_pose(np.asarray(u, dtype=float))
        _, _, J, _ = env._solve(np.asarray(q, dtype=float), node, False)
    finally:
        env.energy.set_frame_state(frame)
        env.set_state(state)
    return stiffness_margin(env, J)


class TrackingEvaluator(T.Evaluator):
    """:class:`traj_opt.Evaluator` that also logs, for every admissible evaluation, the
    compressed descriptor sequence of its motion (``desc_seq``, from the settled start)
    and the smallest stability margin along it (``kappa_min``, recorded by the rollout
    when ``env.kappa_track`` is set).  Optimization and budgets are unchanged."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log["desc_seq"] = []
        self.log["kappa_min"] = []
        self.log["kappa_schur_min"] = []

    def _record(self, ev):
        res = ev["res"]
        seq, kmin, ksch = None, None, None
        if res.get("ok") and res.get("q_list"):
            seq = [label(d) for d in motion_sequence(self.env, res["q_list"], self.checkpoint["q"])]
            kmin = res.get("min_kappa")
            ksch = res.get("min_kappa_schur")
        self.log["desc_seq"].append(seq)
        self.log["kappa_min"].append(kmin)
        self.log["kappa_schur_min"].append(ksch)
        super()._record(ev)
