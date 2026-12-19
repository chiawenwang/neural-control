# -*- coding: utf-8 -*-
"""
Contact mechanics for the elastic rod simulation.

Penalty-energy approach:
    E_c = 0.5 * k_contact * max(0, r - dist)^2

where dist is the distance from a rod node to the obstacle center.
E_c → ∞ as penetration grows; E_c = 0 when the node is outside.

PegObstacle is the edge-based counterpart: a smooth penalty on the clearance
from a rigid cylinder, sampled along the edges (the whole-rod interface
``rod_contact`` that get_contact_forces looks for).
"""
import numpy as np


class SphereObstacle:
    """Rigid spherical obstacle that interacts with the rod's nodes via contact forces.

    When a node penetrates the sphere (dist < radius), a repulsive force along
    the outward normal pushes it back out; the force Jacobian is what the
    Newton solver needs::

        E_c = 0.5 * k_contact * max(0, radius - dist)^2
        F_c = k_contact * phi * n        (phi = radius - dist,  n = outward normal)
        J_c = k_contact * [ (phi/dist)·I  -  (1 + phi/dist)·n⊗n ]

    ``k_contact`` is the penalty stiffness; tune it to ~10–100× EI/L^2.
    """

    def __init__(self, cx, cy, cz, radius, k_contact=1e7):
        self.cx = cx
        self.cy = cy
        self.cz = cz
        self.radius = radius
        self.k_contact = k_contact

    @property
    def center(self):
        return np.array([self.cx, self.cy, self.cz], dtype=float)

    def move_to(self, cx, cy, cz):
        """Translate the obstacle center to (cx, cy, cz)."""
        self.cx = cx
        self.cy = cy
        self.cz = cz

    def node_energy(self, xk, yk, zk):
        """``E_c = 0.5 * k * max(0, radius - dist)^2`` of one node.

        The energy the force and Jacobian differentiate; the energy descent of
        the snap rule (src/newton.py: minimize_potential) needs the value
        itself, which is the total potential's contact term.
        """
        d = np.array([xk - self.cx, yk - self.cy, zk - self.cz], dtype=float)
        phi = self.radius - float(np.linalg.norm(d))
        return 0.5 * self.k_contact * phi * phi if phi > 0.0 else 0.0

    def node_contact(self, xk, yk, zk):
        """Contact force (3,) and force Jacobian (3, 3) for a single rod node."""
        d = np.array([xk - self.cx, yk - self.cy, zk - self.cz], dtype=float)
        dist = float(np.linalg.norm(d))

        # Degenerate case: node exactly at center
        if dist < 1e-10:
            return np.array([self.k_contact * self.radius, 0.0, 0.0]), np.zeros((3, 3))

        phi = self.radius - dist  # > 0 means penetration (inside obstacle)
        if phi <= 0.0:
            return np.zeros(3), np.zeros((3, 3))

        n = d / dist  # unit outward normal (center -> node)
        F = self.k_contact * phi * n

        pn = phi / dist
        J = self.k_contact * (pn * np.eye(3) - (1.0 + pn) * np.outer(n, n))

        return F, J


class PegObstacleNode:
    """LEGACY node-based peg (``peg.model: node``): kept to reproduce runs made
    before 2026-11-24.  It is NOT the contact model of the paper (Sec. VI-B):
    the penalty is a one-sided quadratic on the nodes only (C1, its Hessian
    jumps at contact onset), and the clearance ignores the rod radius.  Use
    :class:`PegObstacle` (the default).

    Rigid peg: a cylinder parallel to y, 3D only (a capsule at its two ends).

    Seen in the x-z plane it is a disc of ``radius`` at ``(cx, cz)``; along the
    axis it spans ``cy +- half_length``.  A node's distance is taken to the
    axis *segment*, so the penalty is :class:`SphereObstacle`'s with the nearest
    axis point in place of the center::

        d = p - (cx, clip(y, cy-h, cy+h), cz),   E_c = 0.5 k max(0, radius - |d|)^2
        F_c = k phi n,    J_c = J_sphere(d) @ P

    ``P = diag(1, 0, 1)`` while the node is within the axis range (the nearest
    point follows y), the identity outside it.  Contact is node-based, so keep
    ``radius`` above the node spacing or an edge can pass between two nodes.
    """

    def __init__(self, cx, cy, cz, radius, half_length, k_contact=1e7):
        self.cx, self.cy, self.cz = cx, cy, cz
        self.radius = radius
        self.half_length = half_length
        self.k_contact = k_contact

    def _offset(self, xk, yk, zk):
        """``d`` (3,) from the nearest axis point and whether the node is inside the y range."""
        yc = min(max(yk, self.cy - self.half_length), self.cy + self.half_length)
        return np.array([xk - self.cx, yk - yc, zk - self.cz], dtype=float), yc == yk

    def bounds(self):
        """``(lo, hi)`` corners of the box around the peg."""
        c = np.array([self.cx, self.cy, self.cz], dtype=float)
        e = np.array([self.radius, self.radius + self.half_length, self.radius])
        return c - e, c + e

    def node_energy(self, xk, yk, zk):
        d, _ = self._offset(xk, yk, zk)
        phi = self.radius - float(np.linalg.norm(d))
        return 0.5 * self.k_contact * phi * phi if phi > 0.0 else 0.0

    def node_contact(self, xk, yk, zk):
        """Contact force (3,) and force Jacobian (3, 3) for a single rod node."""
        d, inside = self._offset(xk, yk, zk)
        dist = float(np.linalg.norm(d))
        if dist < 1e-10:                       # on the axis: push out along +z
            return np.array([0.0, 0.0, self.k_contact * self.radius]), np.zeros((3, 3))
        phi = self.radius - dist
        if phi <= 0.0:
            return np.zeros(3), np.zeros((3, 3))
        n = d / dist
        pn = phi / dist
        J = self.k_contact * (pn * np.eye(3) - (1.0 + pn) * np.outer(n, n))
        if inside:
            J[:, 1] = 0.0
        return self.k_contact * phi * n, J

    def draw_surface(self, ax, alpha=0.35, color="steelblue"):
        """Translucent cylinder on a 3D axes; returns the artists."""
        th = np.linspace(0.0, 2 * np.pi, 32)
        ys = np.linspace(self.cy - self.half_length, self.cy + self.half_length, 2)
        T, Y = np.meshgrid(th, ys)
        surf = ax.plot_surface(self.cx + self.radius * np.cos(T), Y,
                               self.cz + self.radius * np.sin(T), color=color, alpha=alpha,
                               linewidth=0, shade=True)
        return [surf]


def _edge_samples(nv, deltaL, m):
    """Quadrature points of the edges: ``(edge, fraction, weight)``.

    ``m`` points per edge at fractions 0, 1/m, ..., (m-1)/m, plus the last
    node; trapezoidal rest-length weights, so ``sum(weight) = rod length``.
    """
    frac = np.tile(np.arange(m) / m, nv - 1)
    edge = np.repeat(np.arange(nv - 1), m)
    edge = np.append(edge, nv - 2)
    frac = np.append(frac, 1.0)
    w = np.full(edge.size, deltaL / m)
    w[0] *= 0.5
    w[-1] *= 0.5
    return edge, frac, w


class PegObstacle:
    """Rigid peg, a cylinder with its axis along y (3D) -- the contact model of
    the paper, Sec. VI-B, eqs. (contact:energy)-(contact:peg).

    Edge-based smooth penalty after the implicit contact model (Choi et al.
    2021, Tong et al. 2023): on every edge ``(x_j, x_{j+1})`` the quadrature
    points ``p = (1-s) x_j + s x_{j+1}`` carry rest-length weights ``w``, and::

        E_c = sum_p  w * k_c / 2 * h(d(p))^2,     h(d) = delta * log(1 + exp(-d / delta))
        d(p) = |(I - a a^T)(p - c)| - (radius + rod_radius)

    ``d`` is the signed clearance of the rod *surface* (rod radius included),
    positive outside.  ``k_c`` [N/m^2] is a stiffness per unit rod length,
    ``delta`` [m] the smoothing length; the penalty tends to the one-sided
    quadratic ``k_c/2 * max(0, -d)^2`` as ``delta -> 0``.  E_c is C-infinity
    wherever no sample point is on the axis, so Assumption 1 holds.

    The peg is finite, ``cy +- half_length`` along y; beyond its ends the
    distance is taken to the end point of the axis (a capsule).  That cap is
    only C1 where it meets the cylinder; :meth:`report` flags a contact there
    (``end_contact``), which the experiments must not have.

    The whole-rod interface (``rod_contact``, ``compute_contact_energy``) is
    what :func:`get_contact_forces` / :func:`get_contact_energy` use.
    """

    D = 3

    def __init__(self, cx, cy, cz, radius, half_length, rod_radius, nv, deltaL,
                 k_contact=1.0e7, smoothing=1.0e-4, samples_per_edge=4, active_cutoff=30.0):
        self.cx, self.cy, self.cz = float(cx), float(cy), float(cz)
        self.radius = float(radius)
        self.half_length = float(half_length)
        self.r_rod = float(rod_radius)
        self.r_eff = self.radius + self.r_rod
        self.nv = int(nv)
        self.deltaL = float(deltaL)
        self.k_contact = float(k_contact)
        self.eps = float(smoothing)
        if self.eps <= 0.0:
            raise ValueError(f"peg.smoothing must be > 0 (got {smoothing})")
        self.samples_per_edge = int(samples_per_edge)
        self.active_cutoff = float(active_cutoff)
        self.s_edge, self.s_frac, self.s_w = _edge_samples(self.nv, self.deltaL,
                                                           self.samples_per_edge)

    # ------------------------------------------------------------ geometry

    @property
    def center(self):
        return np.array([self.cx, self.cy, self.cz], dtype=float)

    def sample_points(self, q, m=None):
        """Quadrature points ``(n, 3)``; ``m`` points per edge instead of the model's."""
        X = np.asarray(q[:3 * self.nv], dtype=float).reshape(self.nv, 3)
        if m is None:
            e, f = self.s_edge, self.s_frac
        else:
            e, f, _ = _edge_samples(self.nv, self.deltaL, m)
        return (1.0 - f)[:, None] * X[e] + f[:, None] * X[e + 1]

    def compute_signed_clearance(self, P, derivs=0):
        """``d`` of points ``P`` (n, 3), and with ``derivs`` its gradient / Hessian."""
        P = np.atleast_2d(np.asarray(P, dtype=float))
        n = P.shape[0]
        y = P[:, 1]
        yc = np.clip(y, self.cy - self.half_length, self.cy + self.half_length)
        v = P - np.column_stack([np.full(n, self.cx), yc, np.full(n, self.cz)])
        rho = np.linalg.norm(v, axis=1)
        d = rho - self.r_eff
        if not derivs:
            return d
        ok = rho > 1e-14
        nrm = np.zeros_like(v)
        nrm[ok] = v[ok] / rho[ok, None]
        if derivs == 1:
            return d, nrm
        inside = (y > self.cy - self.half_length) & (y < self.cy + self.half_length)
        proj = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        proj[inside, 1, 1] = 0.0                      # I - a a^T, a = e_y
        H = np.zeros((n, 3, 3))
        H[ok] = (proj[ok] - nrm[ok, :, None] * nrm[ok, None, :]) / rho[ok, None, None]
        return d, nrm, H

    # ------------------------------------------------------------ penalty

    def _penalty(self, d):
        """``h(d)``, ``h'(d)``, ``h''(d)`` of the softplus gap."""
        z = -d / self.eps
        h = self.eps * np.logaddexp(0.0, z)
        sig = 0.5 * (1.0 + np.tanh(0.5 * z))           # (1 + e^{d/delta})^{-1}, overflow-free
        return h, -sig, sig * (1.0 - sig) / self.eps

    def _active(self, q):
        S = self.sample_points(q)
        d = self.compute_signed_clearance(S)
        return S, np.nonzero(d < self.active_cutoff * self.eps)[0]

    def compute_contact_energy(self, q):
        """``E_c(q)`` [J]."""
        h = self._penalty(self.compute_signed_clearance(self.sample_points(q)))[0]
        return 0.5 * self.k_contact * float(self.s_w @ (h * h))

    def _scatter_vec(self, idx, vec):
        out = np.zeros((self.nv, 3))
        e, f = self.s_edge[idx], self.s_frac[idx]
        np.add.at(out, e, (1.0 - f)[:, None] * vec)
        np.add.at(out, e + 1, f[:, None] * vec)
        return out.reshape(-1)

    def contact_gradient_hessian(self, q, want_hess=True):
        """``dE_c/dq`` and ``d2E_c/dq2`` over the ``3 nv`` position DOFs."""
        S, idx = self._active(q)
        n3 = 3 * self.nv
        if idx.size == 0:
            return np.zeros(n3), (np.zeros((n3, n3)) if want_hess else None)
        if want_hess:
            d, Gd, Hd = self.compute_signed_clearance(S[idx], derivs=2)
        else:
            d, Gd = self.compute_signed_clearance(S[idx], derivs=1)
        h, dh, d2h = self._penalty(d)
        kw = self.k_contact * self.s_w[idx]
        a = kw * h * dh                                   # dE/dd  (= w phi')
        grad = self._scatter_vec(idx, a[:, None] * Gd)
        if not want_hess:
            return grad, None
        b = kw * (dh * dh + h * d2h)                      # d2E/dd2 (= w phi'')
        Hs = b[:, None, None] * Gd[:, :, None] * Gd[:, None, :] + a[:, None, None] * Hd
        e, f = self.s_edge[idx], self.s_frac[idx]
        H = np.zeros((n3, n3))
        c3 = np.arange(3)
        for na, ca in ((e, 1.0 - f), (e + 1, f)):
            rows = 3 * na[:, None] + c3[None, :]
            for nb, cb in ((e, 1.0 - f), (e + 1, f)):
                cols = 3 * nb[:, None] + c3[None, :]
                np.add.at(H, (rows[:, :, None], cols[:, None, :]), (ca * cb)[:, None, None] * Hs)
        return grad, H

    def rod_contact(self, q, want_jac=True):
        """Whole-rod hook of :func:`get_contact_forces`: ``(F_c, J_c) = (-grad, -Hess)``."""
        grad, H = self.contact_gradient_hessian(q, want_hess=want_jac)
        return -grad, (None if H is None else -H)

    # ------------------------------------------------------------ diagnostics

    def report(self, q, dense_samples=16, threshold=None):
        """Geometric contact report of the rod ``q`` (positions first).

        ``min_clearance`` / ``max_penetration`` [m] of the rod surface, from
        ``dense_samples`` points per edge (the geometric value, independent
        of the quadrature of the energy); ``edge_clearance`` (nv-1,) the
        smallest clearance per edge; ``touching_edges`` the edges closer than
        ``threshold`` (default 3 delta); ``force`` [N] the total normal force
        of the penalty, ``sum_p w k_c h sigma``; ``end_contact`` whether a
        touching point lies beyond the ends of the axis (on a cap).
        """
        thr = 3.0 * self.eps if threshold is None else float(threshold)
        m = int(dense_samples)
        e, _, _ = _edge_samples(self.nv, self.deltaL, m)
        P = self.sample_points(q, m=m)
        d = self.compute_signed_clearance(P)
        edge_clear = np.full(self.nv - 1, np.inf)
        np.minimum.at(edge_clear, e, d)
        touch = d < thr
        beyond = (P[:, 1] <= self.cy - self.half_length) | (P[:, 1] >= self.cy + self.half_length)
        S = self.sample_points(q)
        ds = self.compute_signed_clearance(S)
        h, dh, _ = self._penalty(ds)
        force = float(np.sum(self.s_w * self.k_contact * h * (-dh)))
        return {"min_clearance": float(d.min()),
                "max_penetration": float(max(0.0, -d.min())),
                "edge_clearance": edge_clear,
                "touching_edges": edge_clear < thr,
                "n_touching": int(touch.sum()),
                "force": force,
                "end_contact": bool(np.any(touch & beyond))}

    def crossed(self, q_prev, q_new):
        """Whether moving the rod from ``q_prev`` to ``q_new`` passes it THROUGH the peg.

        The penalty acts on states only, so one large step (a Newton step, a
        predictor, a descent step) can carry part of the rod across the peg.
        Every quadrature point's straight segment from its old to its new
        position is tested against the solid core (axis distance < radius,
        rod radius not included, within the axis range).  Reliable for
        displacements small against the radius, which the solvers enforce
        with ``newton.max_node_step``.
        """
        a = self.sample_points(q_prev)
        b = self.sample_points(q_new)
        c = np.array([self.cx, self.cz])
        A, B = a[:, [0, 2]] - c, b[:, [0, 2]] - c
        D = B - A
        dd = np.sum(D * D, 1)
        t = np.where(dd > 1e-18, np.clip(-np.sum(A * D, 1) / np.maximum(dd, 1e-300), 0.0, 1.0), 0.0)
        P = A + t[:, None] * D
        y = a[:, 1] + t * (b[:, 1] - a[:, 1])
        return bool(np.any((np.linalg.norm(P, axis=1) < self.radius)
                           & (np.abs(y - self.cy) <= self.half_length)))

    def bounds(self):
        """``(lo, hi)`` corners of the box around the peg."""
        c = self.center
        e = np.array([self.radius, self.radius + self.half_length, self.radius])
        return c - e, c + e

    def draw_surface(self, ax, alpha=0.35, color="steelblue"):
        """Translucent cylinder on a 3D axes; returns the artists."""
        th = np.linspace(0.0, 2 * np.pi, 32)
        ys = np.linspace(self.cy - self.half_length, self.cy + self.half_length, 2)
        T, Y = np.meshgrid(th, ys)
        surf = ax.plot_surface(self.cx + self.radius * np.cos(T), Y,
                               self.cz + self.radius * np.sin(T), color=color, alpha=alpha,
                               linewidth=0, shade=True)
        return [surf]


def _clamp_edge_distance_sq(u, centers, deltaL):
    """Squared x-z distance (M, n) of each command's active clamped edge -- the
    segment from ``p = (x, z)`` back by ``deltaL`` along the tangent's x-z
    projection ``(cos th cos ph, sin ph)`` -- to each peg axis ``centers`` (n, 2)."""
    th, ph = u[:, -3], u[:, -2]
    axis = np.column_stack((np.cos(th) * np.cos(ph), np.sin(ph)))
    edge = -deltaL * axis
    offset = u[:, None, [-6, -4]] - centers[None, :, :]
    denom = np.maximum(np.sum(edge * edge, axis=1), 1e-30)
    t = np.clip(-np.sum(offset * edge[:, None, :], axis=-1) / denom[:, None], 0, 1)
    return np.sum((offset + t[..., None] * edge[:, None, :])**2, axis=-1)


def gripper_keepout(env, controls, rule=None):
    """Return the first control index whose active clamped edge enters keepout.

    ``rule`` ``(centers (n, 2), limits (n,))``; default ``env.gripper_keepout``."""
    rule = getattr(env, "gripper_keepout", None) if rule is None else rule
    if rule is None:
        return None
    centers, limits = rule
    u = np.asarray(controls, dtype=float)
    if not u.size:
        return None
    distance_sq = _clamp_edge_distance_sq(u, centers, env.deltaL)
    hits = np.flatnonzero(np.any(distance_sq <= limits**2, axis=1))
    return int(hits[0]) if hits.size else None


def keepout_clearance(env, controls, rule=None):
    """Smallest clearance [m] of the active clamped edge from the keepout over all
    commands and pegs: edge-to-axis distance minus the limit, the geometry of
    :func:`gripper_keepout` (which hits exactly where this is <= 0).  None
    without a rule (default ``env.gripper_keepout``) or commands."""
    rule = getattr(env, "gripper_keepout", None) if rule is None else rule
    u = np.asarray(controls, dtype=float)
    if rule is None or not u.size:
        return None
    centers, limits = rule
    return float((np.sqrt(_clamp_edge_distance_sq(u, centers, env.deltaL)) - limits).min())


#: Samples farther than this many ``eps`` outside the penalty radius carry no
#: penalty (h < 1e-13 eps there), as PegObstacle's active set.
KEEPOUT_ACTIVE_CUTOFF = 30.0


def keepout_penalty(u6, centers, radii, deltaL, eps, samples=(0.0, 0.5, 1.0), offset=0.0):
    """Smooth keepout penalty of one pose of the active gripper: ``(value, grad (6,), dmin)``.

    ``u6 = (x, y, z, alpha, beta, gamma)``; the clamped edge is sampled at
    ``p_s = (x, z) - s deltaL (cos alpha cos beta, sin beta)`` for ``s`` in
    ``samples`` (the x-z projection of the edge of :func:`gripper_keepout`),
    and against each peg axis ``c_o`` (``centers`` (n, 2), keepout radius
    ``radii`` (n,))::

        d_so  = |p_s - c_o| - (r_o + offset)
        value = sum_{s,o} 0.5 h(d_so)^2,   h(d) = eps log(1 + exp(-d / eps))

    the softplus gap of PegObstacle._penalty (zero for d >=
    ``KEEPOUT_ACTIVE_CUTOFF`` eps).  ``dvalue/dd = -h sigma``,
    ``sigma = 1 / (1 + exp(d / eps))``, and ``dp_s/du`` has the columns
    x ``(1, 0)``, z ``(0, 1)``, alpha ``s deltaL (sin alpha cos beta, 0)``,
    beta ``s deltaL (cos alpha sin beta, -cos beta)``; y and gamma do not
    enter.  ``dmin`` is the smallest ``d_so + offset``, the samples' clearance
    of the keepout radius itself.  The weight and ``dlam`` are the caller's.
    """
    u = np.asarray(u6, dtype=float)
    D, r = _edge_sample_offsets(u, centers, deltaL, samples)
    clear = r - np.asarray(radii, dtype=float)[None, :]
    d = clear - offset
    active = d < KEEPOUT_ACTIVE_CUTOFF * eps
    h = np.where(active, eps * np.logaddexp(0.0, -d / eps), 0.0)
    sig = 1.0 / (1.0 + np.exp(np.clip(d / eps, -700.0, 700.0)))
    dv_dp = (-h * sig / np.maximum(r, 1e-300))[..., None] * D                  # dvalue/dp_s per peg
    grad = _edge_sample_grad(u, dv_dp.sum(axis=1), deltaL, samples)
    return float(0.5 * np.sum(h * h)), grad, float(clear.min())


def keepout_near_penalty(u6, centers, radii, deltaL, factor=2.0, samples=(0.0, 0.5, 1.0)):
    """Buffer layer around the pegs, one pose of the active gripper: ``(value, grad (6,), dist (n,))``.

    The edge samples ``p_s`` of :func:`keepout_penalty`, at distance
    ``d_so = |p_s - c_o|`` from the axis of peg ``o`` (radius ``r_o``)::

        value = sum_o mean_s  ((f r_o - d_so) / r_o)^2   for d_so < f r_o (else 0)

    zero with zero slope at ``d = f r_o``, 1 at the peg surface; the quadratic
    continues inside, so the layer stays smooth where the collision layer
    takes over.  ``dvalue/dd = -2 (f r_o - d) / r_o^2``.  ``dist`` is each
    peg's smallest sample distance from its axis.  The weight and ``dlam``
    are the caller's.
    """
    u = np.asarray(u6, dtype=float)
    D, r = _edge_sample_offsets(u, centers, deltaL, samples)
    rp = np.asarray(radii, dtype=float)[None, :]
    gap = np.maximum(float(factor) * rp - r, 0.0) / rp                          # (S, n)
    n_s = len(samples)
    dv_dr = -2.0 * gap / rp / n_s
    dv_dp = (dv_dr / np.maximum(r, 1e-300))[..., None] * D
    grad = _edge_sample_grad(u, dv_dp.sum(axis=1), deltaL, samples)
    return float(np.sum(gap * gap) / n_s), grad, r.min(axis=0)


def _edge_sample_offsets(u, centers, deltaL, samples):
    """Offsets ``D`` (S, n, 2) of the clamped edge's x-z samples from the peg axes, and their norms."""
    ca, sa, cb, sb = np.cos(u[3]), np.sin(u[3]), np.cos(u[4]), np.sin(u[4])
    sL = np.asarray(samples, dtype=float) * deltaL
    P = np.array([u[0], u[2]])[None, :] - sL[:, None] * np.array([ca * cb, sb])[None, :]
    D = P[:, None, :] - np.asarray(centers, dtype=float)[None, :, :]
    return D, np.linalg.norm(D, axis=-1)


def _edge_sample_grad(u, gp, deltaL, samples):
    """Chain ``dvalue/dp_s`` (S, 2) of the edge samples to the pose (6,): x, z, alpha and beta enter."""
    ca, sa, cb, sb = np.cos(u[3]), np.sin(u[3]), np.cos(u[4]), np.sin(u[4])
    sL = np.asarray(samples, dtype=float) * deltaL
    grad = np.zeros(6)
    grad[0], grad[2] = gp[:, 0].sum(), gp[:, 1].sum()
    grad[3] = float(np.sum(gp[:, 0] * sL * sa * cb))
    grad[4] = float(np.sum(gp[:, 0] * sL * ca * sb - gp[:, 1] * sL * cb))
    return grad


def any_crossed(obstacles, q_prev, q_new):
    """Whether a step from ``q_prev`` to ``q_new`` passes the rod through any obstacle
    that can tell (``crossed``; the pegs)."""
    return any(o.crossed(q_prev, q_new) for o in obstacles if hasattr(o, "crossed"))


def step_cap_factor(dq_pos, max_node_step):
    """Largest factor in (0, 1] keeping every node's move ``|factor * dq|`` within
    ``max_node_step`` (None or 0: no cap)."""
    if not max_node_step:
        return 1.0
    d = np.asarray(dq_pos, dtype=float).reshape(-1, 3)
    m = float(np.linalg.norm(d, axis=1).max()) if d.size else 0.0
    return 1.0 if m <= max_node_step else float(max_node_step) / m


def get_contact_forces(q, obstacles, forces_only=False, n_pos=None):
    """
    Aggregate contact force vector and Jacobian matrix from all obstacles.

    Parameters
    ----------
    q         : ndarray (3*N + ...,) – DOF vector [x0, y0, z0, x1, y1, z1, … | angles]
    obstacles : list of node obstacles (SphereObstacle, PegObstacleNode) and/or
                whole-rod obstacles such as PegObstacle (anything with ``rod_contact``)
    forces_only : bool – return just Fc, skipping the (3N, 3N) Jacobian.
                  Used by the Newton line search, which only needs the residual.
    n_pos     : int or None – how many leading entries of q are positions.
                The twisting rod appends per-edge angles after them; contact
                acts on the nodes only, so everything past n_pos stays zero.

    Returns
    -------
    Fc : ndarray (ndof,)       – total contact force
    Jc : ndarray (ndof, ndof)  – total contact force Jacobian (unless forces_only)
    """
    ndof = q.size
    npos = ndof if n_pos is None else int(n_pos)
    N = npos // 3
    Fc = np.zeros(ndof)

    # Obstacles that see the whole rod (edges, not just nodes) expose
    # rod_contact(q) -> (F, J) instead of a per-node node_contact.
    rod_obs = [o for o in obstacles if hasattr(o, "rod_contact")]
    node_obs = [o for o in obstacles if not hasattr(o, "rod_contact")]

    if forces_only:
        for obs in rod_obs:
            Fc[:npos] += obs.rod_contact(q[:npos], want_jac=False)[0]
        for obs in node_obs:
            for k in range(N):
                a = 3 * k
                Fc[a:a + 3] += obs.node_contact(*q[a:a + 3])[0]
        return Fc

    Jc = np.zeros((ndof, ndof))
    for obs in rod_obs:
        F_rod, J_rod = obs.rod_contact(q[:npos])
        Fc[:npos] += F_rod
        Jc[:npos, :npos] += J_rod
    for obs in node_obs:
        for k in range(N):
            a = 3 * k
            F_node, J_node = obs.node_contact(*q[a:a + 3])
            Fc[a:a + 3] += F_node
            Jc[a:a + 3, a:a + 3] += J_node

    return Fc, Jc


def get_contact_energy(q, obstacles, n_pos=None):
    """Total contact energy ``E_c(q)`` of all obstacles, the value whose
    derivatives :func:`get_contact_forces` returns.

    Whole-rod obstacles expose ``compute_contact_energy(q)`` (PegObstacle), node
    obstacles ``node_energy(*p)``.  Used by the total potential the snap rule
    descends (src/newton.py: total_potential).
    """
    q = np.asarray(q, dtype=float)
    npos = q.size if n_pos is None else int(n_pos)
    N = npos // 3
    E = 0.0
    for obs in obstacles:
        if hasattr(obs, "rod_contact"):
            E += float(obs.compute_contact_energy(q[:npos]))
        else:
            for k in range(N):
                a = 3 * k
                E += float(obs.node_energy(*q[a:a + 3]))
    return E
