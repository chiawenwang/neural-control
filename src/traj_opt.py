# -*- coding: utf-8 -*-
"""Trajectory optimization on full rollouts: Adam and L-BFGS, terminal and trajectory objectives.

This is the optimizer side of the shape-formation experiment
(scripts/train_shape.py, terminal objective) and of path tracking
(scripts/train_path.py, trajectory objective; see ``Objective``), written against a flat parameter vector ``xi`` so
that the same code trains

    * ``NetRates``    the network of the paper (1-64-64-n_u, tanh), float64,
                      ``xi`` = its weights (NumPy, PyTorch's layout and init), and
    * ``DirectRates`` no network, ``xi`` = the rates themselves (the "direct
                      rates" baseline; numpy only).

One evaluation of ``xi`` is one full rollout of the quasi-static simulator
from the checkpointed initial equilibrium, the terminal loss, and its exact
state-based gradient (paper eq. (terminal): one adjoint solve at the final
step), or the frozen-tangent proxy for the baseline.  Both optimizers follow
the RSS protocol:

``adam``   fixed learning rate, every update taken (no line search).
``lbfgs``  limited-memory BFGS (Liu & Nocedal 1989): two-loop recursion,
           strong-Wolfe line search on full rollouts.

Stopping (whichever comes first): the shape RMS of an admissible rollout
reaches ``stop_rms`` | ``max_iters`` updates | ``max_rollouts`` rollouts
(every rollout counts, failed ones and line-search trials included) |
``max_failures`` failed rollouts | the optimizer cannot make progress.

A *failed* rollout is one the physics or the task rejects: a Newton failure at
the finest subdivision, a step that ends on an unstable equilibrium, an
exception from the model (e.g. a vertical gripper tangent), or -- with
``workspace="reject"`` -- a command outside the workspace box (detected
before simulating, so it costs no rollout).  The snap rule is the
objective's (paper Sec. III-C): for a terminal objective a snap-through is
admitted; for a trajectory objective (``reject_snap=True``) a step flagged
as a snap-through (descent or displacement indicator, src/continuation.py)
makes the rollout infeasible -- it stops there, like a Newton failure.
Adam reverts to the last admissible iterate and
takes its next step from there; L-BFGS treats the trial as ``f = +inf`` (the
line search shortens the step).
"""
from __future__ import annotations

import json
import time

import numpy as np

import newton
from implicit_grad_tools import multistep_adjoint_gradient, step_pull, N_ADJOINT_SOLVES
from SimulatorEnv_3D import boundary_jacobian

OPTIMIZERS = ("adam", "lbfgs", "none")
#: How the state gradient is computed: ``reverse`` after the rollout from the
#: kept Hessians (multistep_adjoint_gradient), ``online`` during it
#: (:class:`OnlineGradient`, paper Sec. IV-D / Algorithm 1).
GRAD_IMPLS = ("reverse", "online")
PARAMETERIZATIONS = ("net", "rates", "endpose")


class StopTraining(Exception):
    """Raised by the evaluator when a budget or the threshold ends the run."""


# ===================================================================== parameterizations

class DirectRates:
    """``xi`` = the rates r_k of the controlled gripper, ``(M, k)`` flattened."""

    kind = "rates"

    def __init__(self, M, k):
        self.M, self.k = int(M), int(k)
        self.P = self.M * self.k

    def rates(self, xi):
        return np.asarray(xi, dtype=float).reshape(self.M, self.k)

    def vjp(self, xi, G):
        """``dL/dxi`` from ``G = dL/dr`` (M, k)."""
        return np.asarray(G, dtype=float).reshape(-1).copy()

    def rate_at(self, xi, k):
        """The rate of step k alone."""
        return np.asarray(xi, dtype=float)[k * self.k:(k + 1) * self.k]

    def from_rates(self, R):
        """The ``xi`` whose rates are ``R`` -- exact for this parameterization."""
        return np.asarray(R, dtype=float).reshape(-1).copy(), {"fit_rms_pose": 0.0}


class NetRates:
    """The network of the paper, ``lambda -> rate``: 1-hidden-hidden-k, tanh, float64.

    Written in NumPy (forward pass and its vector-Jacobian product by hand).
    Three dense layers ``1 -> h -> h -> k`` with tanh after the first two;
    ``xi = [W1 (h,1), b1, W2 (h,h), b2, W3 (k,h), b3]``, each weight matrix
    row-major (output index first), and every weight and bias of a layer with
    ``fan_in`` inputs drawn from U(-1/sqrt(fan_in), 1/sqrt(fan_in)) by
    ``numpy.random.default_rng(seed)``.  The input of the rate of step k
    (k = 0..M-1) is ``lambda = k / M``: the rate is integrated into the
    command before the step is solved (:func:`commands`).

    ``scale`` (k,): the rate is ``scale * network(lambda)`` (``train.rate_scale``;
    None = 1).  A rescaling of the output, i.e. a diagonal preconditioner of
    the parameters: the commands it can represent and the problem are the
    same, but a unit step in the last layer moves e.g. the angles 10x more.
    """

    kind = "net"

    def __init__(self, M, k, hidden=64, seed=0, scale=None):
        self.M, self.k, self.h = int(M), int(k), int(hidden)
        self.scale = None if scale is None else np.asarray(scale, dtype=float).reshape(self.k)
        h = self.h
        self.shapes = [(h, 1), (h,), (h, h), (h,), (k, h), (k,)]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.P = int(sum(self.sizes))
        rng = np.random.default_rng(int(seed))
        parts = []
        for (shape, fan_in) in zip(self.shapes, (1, 1, h, h, h, h)):
            b = 1.0 / np.sqrt(fan_in)
            parts.append(rng.uniform(-b, b, size=shape).reshape(-1))
        self._xi = np.concatenate(parts)
        self.lam = (np.arange(self.M, dtype=float) / self.M)[:, None]

    def get(self):
        return self._xi.copy()

    def unpack(self, xi):
        xi = np.asarray(xi, dtype=float)
        out, i = [], 0
        for shape, n in zip(self.shapes, self.sizes):
            out.append(xi[i:i + n].reshape(shape))
            i += n
        return out

    def _forward(self, xi):
        W1, b1, W2, b2, W3, b3 = self.unpack(xi)
        h1 = np.tanh(self.lam @ W1.T + b1)
        h2 = np.tanh(h1 @ W2.T + b2)
        return h1, h2, h2 @ W3.T + b3

    def _scaled(self, r):
        return r if self.scale is None else r * self.scale

    def rates(self, xi):
        return self._scaled(self._forward(xi)[2])

    def _forward_one(self, xi, k):
        W1, b1, W2, b2, W3, b3 = self.unpack(xi)
        lam = k / self.M
        h1 = np.tanh(W1[:, 0] * lam + b1)
        h2 = np.tanh(W2 @ h1 + b2)
        return lam, (W1, b1, W2, b2, W3, b3), h1, h2, W3 @ h2 + b3

    def rate_at(self, xi, k):
        """The rate of step k alone (input ``lambda = k / M``); O(P) work, no M-sized array."""
        return self._scaled(self._forward_one(xi, k)[4])

    def rate_jacobian(self, xi, k):
        """``d r(lambda_k) / d xi``, shape (k, P): the network's Jacobian at one input."""
        lam, (W1, b1, W2, b2, W3, b3), h1, h2, _ = self._forward_one(xi, k)
        nk, h = self.k, self.h
        D2 = W3 * (1.0 - h2 * h2)[None, :]            # d r / d z2      (k, h)
        D1 = (D2 @ W2) * (1.0 - h1 * h1)[None, :]     # d r / d z1      (k, h)
        eye = np.eye(nk)
        parts = [
            (D1 * lam).reshape(nk, h),                                    # W1 (h, 1)
            D1,                                                           # b1
            (D2[:, :, None] * h1[None, None, :]).reshape(nk, h * h),      # W2 (h, h)
            D2,                                                           # b2
            (eye[:, :, None] * h2[None, None, :]).reshape(nk, nk * h),    # W3 (k, h)
            eye,                                                          # b3
        ]
        J = np.concatenate(parts, axis=1)
        return J if self.scale is None else self.scale[:, None] * J

    def vjp(self, xi, G):
        """``dL/dxi`` from ``G = dL/d(rates)`` (M, k): backpropagation through the MLP."""
        W1, b1, W2, b2, W3, b3 = self.unpack(xi)
        h1, h2, _ = self._forward(xi)
        G = self._scaled(np.asarray(G, dtype=float))
        dW3, db3 = G.T @ h2, G.sum(0)
        dz2 = (G @ W3) * (1.0 - h2 * h2)
        dW2, db2 = dz2.T @ h1, dz2.sum(0)
        dz1 = (dz2 @ W2) * (1.0 - h1 * h1)
        dW1, db1 = dz1.T @ self.lam, dz1.sum(0)
        return np.concatenate([a.reshape(-1) for a in (dW1, db1, dW2, db2, dW3, db3)])

    def from_rates(self, R, maxiter=20000):
        """Fit the network so that its *integrated* command reproduces ``R``'s.

        The loss is on the pose offsets
        ``dlam * cumsum(rates)``, not on the rates, so that errors do not pile
        up along the path; scaled per control so that metres and radians
        weigh alike.  L-BFGS-B (scipy) from this network's initial weights.
        Returns ``(xi, info)``; ``fit_rms_pose`` is the RMS pose error.
        """
        from scipy.optimize import minimize
        R = np.asarray(R, dtype=float)
        dlam = 1.0 / self.M
        tgt = dlam * np.cumsum(R, axis=0)
        scale = np.maximum(np.abs(tgt).max(axis=0), 1e-3)
        n = tgt.size

        def fun(xi):
            C = (dlam * np.cumsum(self.rates(xi), axis=0) - tgt) / scale
            dC = 2.0 * C / scale / n
            G = dlam * np.cumsum(dC[::-1], axis=0)[::-1]
            return float(np.sum(C * C) / n), self.vjp(xi, G)

        res = minimize(fun, self._xi, jac=True, method="L-BFGS-B",
                       options={"maxiter": maxiter, "maxfun": 2 * maxiter, "ftol": 1e-20,
                                "gtol": 1e-14, "maxcor": 30})
        xi = res.x
        err = dlam * np.cumsum(self.rates(xi), axis=0) - tgt
        return xi.copy(), {"fit_rms_pose": float(np.sqrt(np.mean(err ** 2))),
                           "fit_max_pos": float(np.abs(err[:, :3]).max()),
                           "fit_max_ang": float(np.abs(err[:, 3:]).max()),
                           "fit_iters": int(res.nit)}

    def from_piecewise_rates(self, R):
        """Initialize the same trainable MLP on sampled, piecewise-smooth rates.

        Fast tanh features encode rate jumps between samples. Smooth features
        represent the initial perturbation, with a least-squares output layer.
        """
        R = np.asarray(R, dtype=float)
        lam = self.lam[:, 0]
        jumps = np.linalg.norm(np.diff(R, axis=0), axis=1)
        if not len(jumps):
            return self.from_rates(R)
        knots = np.flatnonzero(jumps > max(0.025, 12 * np.median(jumps)))
        if len(knots) + 36 > self.h:
            return self.from_rates(R)
        centers = np.r_[0.5 * (lam[knots] + lam[knots + 1]),
                        np.tile(np.linspace(-0.2, 1.2, 12), 3)]
        gains = np.r_[np.full(len(knots), 40.0 * self.M), np.repeat([2.0, 4.0, 7.0], 12)]
        xi = self.get()
        W1, b1, W2, b2, W3, b3 = self.unpack(xi)
        channels = np.arange(len(gains))
        W1[channels, 0] = gains
        b1[channels] = -gains * centers
        W2[channels] = 0
        W2[channels, channels] = 1
        b2[channels] = 0
        features = np.tanh(np.tanh(self.lam * gains - gains * centers))
        coefficients = np.linalg.lstsq(np.c_[features, np.ones(self.M)],
                                       R if self.scale is None else R / self.scale, rcond=1e-13)[0]
        W3[:] = 0
        W3[:, channels] = coefficients[:-1].T
        b3[:] = coefficients[-1]
        error = np.cumsum(self.rates(xi) - R, axis=0) / self.M
        if np.max(np.abs(error)) > 1e-8:
            return self.from_rates(R)
        return xi, {"fit_rms_pose": float(np.sqrt(np.mean(error**2))),
                    "fit_max_pos": float(np.abs(error[:, :3]).max()),
                    "fit_max_ang": float(np.abs(error[:, 3:]).max()),
                    "fit_iters": 0, "fit_method": "piecewise_tanh_least_squares",
                    "fit_rate_jump_steps": (knots + 1).tolist()}


class EndPose:
    """The "end pose only" baseline: a base trajectory with its final pose moved.

    ``xi`` (k,) is an offset of the gripper pose, ramped in linearly over the
    last ``window`` steps of the base commands ``U_base`` (M, n_u)::

        u_k = u_base,k + w_k * xi,   w_k = clip((k + 1 - (M - window)) / window, 0, 1)

    so the first ``M - window`` steps are those of the base trajectory and
    the final pose is ``u_base,M + xi``.  Rates follow by differencing (with
    ``u_{-1} = u0``), so the evaluator and both gradients apply unchanged.
    """

    kind = "endpose"

    def __init__(self, M, k, U_base, u0, window):
        self.M, self.k, self.window = int(M), int(k), int(window)
        if not 1 <= self.window <= self.M:
            raise ValueError(f"window must be in 1..{self.M}, got {window}")
        self.P = self.k
        self.k_end = len(u0) - self.k
        self.U_base = np.asarray(U_base, dtype=float)
        self.u0 = np.asarray(u0, dtype=float)
        idx = np.arange(1, self.M + 1)
        self.w = np.clip((idx - (self.M - self.window)) / self.window, 0.0, 1.0)
        self.dw = np.diff(np.concatenate([[0.0], self.w])) * self.M       # (w_k - w_{k-1}) / dlam
        V = np.vstack([self.u0[None, :], self.U_base])[:, self.k_end:]
        self.R_base = np.diff(V, axis=0) * self.M

    def rates(self, xi):
        return self.R_base + self.dw[:, None] * np.asarray(xi, dtype=float)[None, :]

    def vjp(self, xi, G):
        return (self.dw[:, None] * np.asarray(G, dtype=float)).sum(axis=0)

    def rate_at(self, xi, k):
        return self.R_base[k] + self.dw[k] * np.asarray(xi, dtype=float)

    def rate_jacobian(self, xi, k):
        return self.dw[k] * np.eye(self.k)

    def aimed(self, u_end):
        """The offset that puts the final pose at ``u_end`` (gripper part)."""
        return np.asarray(u_end, dtype=float)[self.k_end:] - self.U_base[-1, self.k_end:]


class MaskedRates:
    """A parameterization whose rates are 0 outside ``mask`` (``train.dofs``: the planar
    scenes move the gripper in x, z, phi only, as the trackers do, so the controlled end
    stays in the plane by construction).  The rates, their Jacobian and the
    vector-Jacobian product are the wrapped ones times the mask, so a masked component
    never moves and has no gradient; everything else is the wrapped parameterization's."""

    def __init__(self, inner, mask):
        self.inner, self.mask = inner, np.asarray(mask, dtype=float)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def rates(self, xi):
        return self.inner.rates(xi) * self.mask

    def rate_at(self, xi, k):
        return self.inner.rate_at(xi, k) * self.mask

    def rate_jacobian(self, xi, k):
        return self.inner.rate_jacobian(xi, k) * self.mask[:, None]

    def vjp(self, xi, G):
        return self.inner.vjp(xi, np.asarray(G, dtype=float) * self.mask)


def masked(param, mask):
    """``param`` restricted to ``mask`` (k,) of bools; ``param`` itself when nothing is masked."""
    return param if mask is None or np.all(mask) else MaskedRates(param, mask)


def make_parameterization(kind, M, k, hidden=64, seed=0, U_base=None, u0=None, window=20, rate_scale=None,
                          mask=None):
    if kind == "rates":
        return masked(DirectRates(M, k), mask)
    if kind == "net":
        return masked(NetRates(M, k, hidden=hidden, seed=seed, scale=rate_scale_vector(rate_scale, k)), mask)
    if kind == "endpose":
        return masked(EndPose(M, k, U_base, u0, window), mask)
    raise ValueError(f"parameterization must be one of {PARAMETERIZATIONS}, got {kind!r}")


def rate_scale_vector(spec, k):
    """``train.rate_scale`` as a (k,) vector or None: null; a list of k numbers; or a
    mapping ``{position: a, angle: b}`` (the end's x, y, z / theta, phi, yaw; default 1)."""
    if spec is None:
        return None
    if isinstance(spec, dict):
        bad = set(spec) - {"position", "angle"}
        if bad:
            raise ValueError(f"train.rate_scale takes position / angle, got {sorted(bad)}")
        v = np.repeat([float(spec.get("position", 1.0)), float(spec.get("angle", 1.0))], 3)
    else:
        v = np.asarray(spec, dtype=float).reshape(-1)
    if v.size != k or not np.all(v > 0):
        raise ValueError(f"train.rate_scale must give {k} positive numbers, got {spec!r}")
    return v


# ===================================================================== rollout

def commands(u0, R, k_end, dlam):
    """Absolute commands ``U`` (M, n_u): ``u_k = u0 + dlam * sum_{i<=k} r_i`` on the gripper."""
    U = np.repeat(np.asarray(u0, float)[None, :], len(R), axis=0)
    U[:, k_end:] += dlam * np.cumsum(R, axis=0)
    return U


def commands_running(u0, param, xi, k_end, dlam, M, bounds=None):
    """The commands of :func:`commands` made one step at a time, ``u_k = u_{k-1} + dlam r_k``
    with ``r_k = param.rate_at(xi, k)``: the arithmetic of :class:`OnlineGradient` (its
    commands bit for bit), which differs from :func:`commands` (cumsum of ``param.rates``)
    by rounding.  The evaluation of an online run replays these.  ``bounds``: each
    command projected onto the workspace box (:func:`project_commands`)."""
    U = np.empty((int(M), len(u0)))
    u = np.asarray(u0, dtype=float).copy()
    for k in range(int(M)):
        u[k_end:] += dlam * param.rate_at(xi, k)
        U[k] = u
    return U if bounds is None else project_commands(U, k_end, bounds)[0]


def project_commands(U, k_end, bounds):
    """``(U_p, free)``: the gripper commands clipped to the workspace box ``(lo, hi)``
    (``train.workspace: project``), and ``free`` (M, k) True where a component is
    inside (its gradient passes; a clipped one has none).  The projection is per
    command: the commands themselves still integrate the rates unclipped, so a
    component comes back from the bound as soon as its unclipped value does."""
    U = np.asarray(U, dtype=float)
    lo, hi = bounds
    V = U[:, k_end:]
    Up = U.copy()
    Up[:, k_end:] = np.clip(V, lo, hi)
    return Up, (V >= lo) & (V <= hi)


class BoundaryPenalty:
    """The gripper keepout as a boundary loss (``train.keepout: penalty``).

    Per step k, on the active gripper's pose ``u_k`` (its 6 controls)::

        l_b(u_k) = mu dlam sum_{s,o} 0.5 h(d_so(u_k))^2      (contact.keepout_penalty)

    and ``L_bnd = sum_k l_b(u_k)`` joins the task loss, ``L = L_task + L_bnd``.
    It depends on the commands only, not on the rod, so its gradient is the
    same for every ``grad_method``::

        dL_bnd/dr_j = dlam sum_{k>=j} dl_b/du_k

    ``__call__(u6)`` returns ``(l_b, dl_b/du (6,), dmin)``, ``dmin`` the
    samples' clearance of the keepout radius [m] (negative inside).
    """

    def __init__(self, centers, radii, deltaL, eps, weight, dlam, samples=(0.0, 0.5, 1.0), offset=0.0):
        self.centers, self.radii = np.asarray(centers, dtype=float), np.asarray(radii, dtype=float)
        self.deltaL, self.eps, self.offset = float(deltaL), float(eps), float(offset)
        self.samples = tuple(float(s) for s in samples)
        self.weight, self.dlam = float(weight), float(dlam)

    def __call__(self, u6):
        from contact import keepout_penalty
        v, g, dmin = keepout_penalty(u6, self.centers, self.radii, self.deltaL, self.eps,
                                     self.samples, self.offset)
        c = self.weight * self.dlam
        return c * v, c * g, dmin

    def sequence(self, V):
        """``(L_bnd, B (M, 6), dmin)`` of the gripper commands ``V`` (M, 6); row k of B is dl_b/du_k."""
        L, dmin = 0.0, np.inf
        B = np.zeros((len(V), 6))
        for k, v in enumerate(V):
            lb, B[k], d = self(v)
            L += lb
            dmin = min(dmin, d)
        return L, B, dmin


class NearPenalty(BoundaryPenalty):
    """The buffer layer of the keepout (``train.keepout_penalty.near``), per step k::

        l_near(u_k) = w_near dlam sum_o mean_s ((f r_o - d_so) / r_o)^2,  d_so < f r_o

    (contact.keepout_near_penalty; ``radii`` are the peg radii r_o themselves).
    The interface of :class:`BoundaryPenalty`; its ``dmin`` is inf (the
    collision layer's clearance is the one reported).
    """

    def __init__(self, centers, radii, deltaL, factor, weight, dlam, samples=(0.0, 0.5, 1.0)):
        super().__init__(centers, radii, deltaL, 1.0, weight, dlam, samples)
        self.factor = float(factor)

    def __call__(self, u6):
        from contact import keepout_near_penalty
        v, g, _ = keepout_near_penalty(u6, self.centers, self.radii, self.deltaL, self.factor, self.samples)
        c = self.weight * self.dlam
        return c * v, c * g, np.inf

    def report(self, V):
        """Per peg over the gripper commands ``V`` (M, 6): the smallest edge-sample distance
        from the axis [m] and the fraction of steps with a sample inside ``f r_o``."""
        from contact import keepout_near_penalty
        dist = np.array([keepout_near_penalty(v, self.centers, self.radii, self.deltaL, self.factor,
                                              self.samples)[2] for v in np.asarray(V)])
        inside = dist < self.factor * self.radii[None, :]
        return {"min_center_distance": dist.min(axis=0).tolist(),
                "near_fraction": inside.mean(axis=0).tolist()}


class PlanarPenalty:
    """Soft planarity of the active gripper (``train.planar_penalty``), per step k::

        l_plane(u_k) = dlam [w_y (y_k - y_0)^2 + w_tilt ((th_k - th_0)^2 + (psi_k - psi_0)^2)
                             + w_phi (phi_k - phi_0)^2]

    about its start pose ``u_ref`` (6,); commands only, so the gradient
    ``2 dlam w (u_k - u_ref)`` joins dL/du_k directly (no adjoint).  The
    interface of :class:`BoundaryPenalty` (``dmin`` inf).
    """

    def __init__(self, u_ref, w_y, w_tilt, w_phi, dlam):
        self.u_ref = np.asarray(u_ref, dtype=float).reshape(6)
        self.w = np.array([0.0, float(w_y), 0.0, float(w_tilt), float(w_phi), float(w_tilt)])
        self.dlam = float(dlam)

    def __call__(self, u6):
        d = np.asarray(u6, dtype=float) - self.u_ref
        return float(self.dlam * np.sum(self.w * d * d)), 2.0 * self.dlam * self.w * d, np.inf

    sequence = BoundaryPenalty.sequence


class CommandPenalty:
    """A sum of command-only losses, ``L_add = sum of terms`` (paper eq. 14), with the
    interface of :class:`BoundaryPenalty`: the keepout's collision layer, its
    buffer layer and the planarity (``terms`` a dict name -> term; None entries are
    dropped).  ``dmin`` is the collision layer's.  ``parts(V)`` gives each term's
    share over the commands ``V``."""

    def __init__(self, terms):
        self.terms = {k: t for k, t in terms.items() if t is not None}

    def __call__(self, u6):
        L, g, dmin = 0.0, np.zeros(6), np.inf
        for t in self.terms.values():
            lt, gt, dt = t(u6)
            L, g, dmin = L + lt, g + gt, min(dmin, dt)
        return L, g, dmin

    sequence = BoundaryPenalty.sequence

    def parts(self, V):
        return {k: float(t.sequence(np.asarray(V))[0]) for k, t in self.terms.items()}


def edge_stretch(X, deltaL):
    """Largest edge elongation ``|e| / deltaL - 1`` of the node array ``X`` (n, 3)."""
    return float(np.max(np.linalg.norm(np.diff(X, axis=0), axis=1)) / deltaL - 1.0)


def workspace_violation(U, k_end, bounds):
    """Largest amount by which a gripper command leaves the box (0 inside; None: no box)."""
    if bounds is None:
        return 0.0
    lo, hi = bounds
    V = U[:, k_end:]
    return float(np.max(np.maximum(V - hi, 0.0) + np.maximum(lo - V, 0.0)))


def pegs_of(env):
    return [o for o in env.obstacles if hasattr(o, "report")]


def tunneled(peg, q_prev, q_new):
    """Whether the rod passed through ``peg`` between two committed states
    (contact.PegObstacle.crossed); the solvers already prevent it step by
    step with ``newton.max_node_step``, this is the final guard."""
    return peg.crossed(q_prev, q_new)


def self_clearance(X, r_rod, skip=2):
    """Smallest surface-to-surface distance between non-neighbouring edges of the rod.

    ``X`` (nv, 3) node positions; edges i and j with ``|i - j| > skip`` are
    compared (closer ones share a node or bend smoothly into each other).
    Self-contact is not modeled, so a negative value means the rod passes
    through itself and the state is not physical.
    """
    P0, P1 = X[:-1], X[1:]
    n = len(P0)
    I, J = np.triu_indices(n, k=skip + 1)
    a0, a1, b0, b1 = P0[I], P1[I], P0[J], P1[J]
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    A = np.sum(d1 * d1, 1); E = np.sum(d2 * d2, 1); F = np.sum(d2 * r, 1)
    C = np.sum(d1 * r, 1); B = np.sum(d1 * d2, 1)
    den = A * E - B * B
    s = np.where(den > 1e-14, np.clip((B * F - C * E) / np.maximum(den, 1e-300), 0, 1), 0.0)
    t = (B * s + F) / E
    t = np.clip(t, 0, 1)
    s = np.clip((B * t - C) / A, 0, 1)
    t = np.clip((B * s + F) / E, 0, 1)
    d = np.linalg.norm(a0 + d1 * s[:, None] - b0 - d2 * t[:, None], axis=1)
    return float(d.min() - 2.0 * r_rod) if d.size else np.inf


def rollout(env, checkpoint, U, keep_J="last", record=False, reject_snap=False,
            on_step=None, keep_q="all", stability_margin=None, min_eig=False):
    """Execute the commands ``U`` from ``checkpoint``; stop at the first failed step.

    ``U`` is an (M, n_u) array, or any sequence with ``len`` whose items are
    asked for in order (the online gradient computes each command when it is
    needed, :class:`OnlineGradient`).
    ``keep_J``: ``last`` keeps the equilibrium Hessian of the final step only
    (all a terminal state gradient needs), ``all`` keeps every step's (the
    frozen-tangent proxy needs them), ``none`` keeps none (online).
    ``keep_q``: ``all`` keeps every step's state in ``q_list``, ``last`` only
    the final one (online without recording).
    ``on_step(k, info, u_k)`` is called for every step that passed every check
    -- the step's committed result, after substeps, snaps and rollbacks; a
    failed step does not reach it.  ``record`` adds the per-step arrays the
    figures and the analysis need (states, commands, frame state, contact
    per peg and edge, energies; see ``REC_KEYS``).  Whatever ``record`` is,
    the result carries the O(1) diagnostics of every step: the largest
    per-step change of the frame state's ``alpha_ref`` and ``refTwist_ref``
    (the 2 pi branch choice), the energy descents (``descents``), and for a
    failed step the solver's own reason (``step_reason``,
    ``descent_failed``).  Recording only reads the committed state; it never
    changes what is computed.
    ``reject_snap``: a step flagged as a snap-through fails the rollout
    (trajectory objectives: the rod must stay on the initial branch).
    ``stability_margin`` (``train.stability_margin``): a step whose free
    Hessian ``J_ff`` has an eigenvalue below it (Cholesky of ``J_ff - mu I``
    fails) fails the rollout -- the state is stable but too close to a fold,
    where a tiny change of the commands can make the rod jump without a
    descent.  ``min_eig``: report the smallest eigenvalue of ``J_ff`` over the
    steps (``min_stiffness_eig``, its step ``min_stiffness_step``, 1-based).
    Slip lookahead (``newton.slip_lookahead_steps`` / ``slip_lookahead_deviation``):
    after a step with a slip (a descent below ``newton.slip_*``), the slip step
    and the next ``slip_lookahead_steps`` are compared with the rod moved on
    by its trend before the slip, ``X_{k-1} + (j + 1) (X_{k-1} - X_{k-2})``;
    a node farther than ``slip_lookahead_deviation`` [m] from it makes the
    slip a snap at its own step (``slip_snaps``; with ``reject_snap`` the
    rollout fails where the deviation is found).
    Returns a dict; ``ok`` is False with ``reason`` on a failed rollout.
    """
    env.set_state(checkpoint)
    M = len(U)
    pegs = pegs_of(env)
    nseg = env.nv - 1
    out = {"ok": True, "reason": "", "steps": 0, "J_list": [] if keep_J == "none" else [None] * M,
           "snaps": 0, "snap_steps": [], "slips": 0, "max_slip_energy": 0.0, "max_slip_mid_jump": 0.0,
           "max_substeps": 0, "newton_iterations": 0, "unstable": 0, "max_penetration": 0.0,
           "max_strain": 0.0, "max_stretch": 0.0, "max_out_of_plane": 0.0,
           "max_abs_twist": 0.0, "end_contact": False,
           "min_self_clearance": np.inf,
           "onset": [None] * len(pegs), "q_list": []}
    out.update(max_dalpha_ref=0.0, max_drefTwist=0.0, descents=0, descent_failed=0, step_reason="")
    ncfg = getattr(env, "newton_cfg", None) or {}
    look_steps, look_dev = ncfg.get("slip_lookahead_steps"), ncfg.get("slip_lookahead_deviation")
    lookahead = look_steps is not None and look_dev is not None
    if lookahead:
        look_steps, look_dev = int(look_steps), float(look_dev)
        X_prev = env.positions(checkpoint["q"])
        X_prev2 = X_prev                          # no trend before the first step
        watches = []                              # (slip step, X_{k-1}, X_{k-1} - X_{k-2})
        out.update(slip_snaps=0, slip_snap_steps=[], max_slip_deviation=0.0)
    if min_eig:
        out.update(min_stiffness_eig=np.inf, min_stiffness_step=None)
    fi = env.free_index
    energy = env.energy
    frame_prev = _frame_diag(energy)
    if record:
        nu = int(getattr(env, "control_size", 12))      # not U[0]: online commands are made in order
        ne = getattr(energy, "ne", nseg)
        out["rec"] = {"min_clearance": np.full((M, len(pegs)), np.nan),
                      "force": np.full((M, len(pegs)), np.nan),
                      "touching": np.zeros((M, len(pegs), nseg), dtype=bool),
                      "snap": np.zeros(M, dtype=bool), "substeps": np.zeros(M, dtype=int),
                      "twist": np.full(M, np.nan),
                      "u": np.full((M, nu), np.nan),
                      "a1_ref": np.full((M, ne, 3), np.nan),
                      "refTwist_ref": np.full((M, env.nv), np.nan),
                      "alpha_ref": np.full((M, 2), np.nan),
                      "stable": np.zeros(M, dtype=np.int8),
                      "newton_iterations": np.zeros(M, dtype=int),
                      "snap_by": np.zeros(M, dtype=np.int8),
                      "descent_iterations": np.zeros(M, dtype=int),
                      "descent_energy_drop": np.zeros(M),
                      "penetration": np.full((M, len(pegs)), np.nan),
                      "energy_elastic": np.full(M, np.nan), "energy_contact": np.full(M, np.nan),
                      "energy_gravity": np.full(M, np.nan),
                      "strain": np.full(M, np.nan), "self_clearance": np.full(M, np.nan)}
    # train.keepout: reject -- a clamp edge in the keepout (env.gripper_keepout) makes the
    # commands infeasible; penalty -- the keepout is a loss (env.keepout_penalty) and only
    # env.gripper_collision (peg + rod radius + hard_margin, or None) is rejected
    penalty = getattr(env, "keepout_penalty", None) is not None
    rule = getattr(env, "gripper_collision" if penalty else "gripper_keepout", None)
    if rule is not None:
        from contact import gripper_keepout
        commands_to_check = U.preview_commands() if isinstance(U, OnlineGradient) else U
        hit = gripper_keepout(env, commands_to_check, rule=rule)
        if hit is not None:
            out.update(ok=False, reason="gripper_collision" if penalty else "gripper_keepout",
                       skipped=True, step_reason=f"active clamp edge at control step {hit + 1}")
            return out
    keepout_reporting = getattr(env, "gripper_keepout", None) is not None
    penetration_limit = getattr(env, "penetration_limit", None)
    penetration_pegs = getattr(env, "penetration_pegs", pegs)
    for k in range(M):
        u_k = U[k]
        try:
            _, _, info = env.step(u_k)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError) as exc:
            out.update(ok=False, reason=f"error at step {k}: {type(exc).__name__}: {exc}"[:160])
            break
        out["steps"] = k + 1
        out["newton_iterations"] += int(info.get("newton_iterations", 0) or 0)
        out["max_substeps"] = max(out["max_substeps"], int(info.get("substeps", 1) or 1))
        if not info["converged"]:
            out.update(ok=False, reason=f"newton_failed at step {k}")
            _failed_step(out, info)
            break
        if info.get("stable") is False:
            out["unstable"] += 1
            out.update(ok=False, reason=f"unstable at step {k}")
            _failed_step(out, info)
            break
        frame_now = _frame_diag(energy)
        if frame_prev is not None and frame_now is not None:
            out["max_dalpha_ref"] = max(out["max_dalpha_ref"],
                                        float(np.abs(frame_now[0] - frame_prev[0]).max()))
            out["max_drefTwist"] = max(out["max_drefTwist"],
                                       float(np.abs(frame_now[1] - frame_prev[1]).max()))
        frame_prev = frame_now
        descents = [s for s in (info.get("snaps") or []) if s.get("kind") == "descent"]
        out["descents"] += len(descents)
        for s in info.get("slips") or []:          # descents below newton.slip_*: accepted, counted
            out["slips"] += 1
            out["max_slip_energy"] = max(out["max_slip_energy"], float(s.get("energy_drop", 0.0)))
            out["max_slip_mid_jump"] = max(out["max_slip_mid_jump"], float(s.get("mid_jump", 0.0)))
        q = info["q"]
        q_prev = out["q_list"][-1] if out["q_list"] else checkpoint["q"]
        hit = [j for j, peg in enumerate(pegs) if tunneled(peg, q_prev, q)]
        if hit:
            out.update(ok=False, reason=f"tunneled through peg {hit} at step {k}")
            break
        reports = [peg.report(q) for peg in penetration_pegs] if penetration_limit is not None else None
        if reports:
            j, worst = max(enumerate(reports), key=lambda item: item[1]["max_penetration"])
            depth = worst["max_penetration"]
            if depth > penetration_limit:
                out.update(ok=False, reason="penetration_over_limit",
                           max_penetration=max(depth, out["max_penetration"]),
                           step_reason=f"step {k + 1}, peg {j}, penetration {depth:.9g} m")
                break
        if info.get("snap"):
            out["snaps"] += 1
            out["snap_steps"].append(k)
            if reject_snap:
                out.update(ok=False, reason=f"snap at step {k} ({info.get('snap_by')})")
                break
        if lookahead:
            X_now = env.positions(q)
            if info.get("slips"):
                watches.append((k, X_prev, X_prev - X_prev2))
            found = None
            for w in list(watches):
                k0, base, trend = w
                dev = float(np.linalg.norm(X_now - (base + (k - k0 + 1) * trend), axis=1).max())
                out["max_slip_deviation"] = max(out["max_slip_deviation"], dev)
                if dev > look_dev:
                    watches.remove(w)
                    out["snaps"] += 1
                    out["snap_steps"].append(k0)
                    out["slip_snaps"] += 1
                    out["slip_snap_steps"].append(k0)
                    if record:
                        out["rec"]["snap"][k0] = True
                    found = found or (k0, dev)
                elif k - k0 >= look_steps:
                    watches.remove(w)
            if found is not None and reject_snap:
                out.update(ok=False, reason=f"snap at step {found[0]} (slip lookahead: node "
                                            f"{found[1] * 1e3:.2f} mm off its trend at step {k})")
                break
            X_prev2, X_prev = X_prev, X_now
        if (stability_margin or min_eig) and info.get("J") is not None:
            J_ff = info["J"][np.ix_(fi, fi)]
            J_ff = 0.5 * (J_ff + J_ff.T)
            if min_eig:
                lam = float(np.linalg.eigvalsh(J_ff)[0])
                if lam < out["min_stiffness_eig"]:
                    out.update(min_stiffness_eig=lam, min_stiffness_step=k + 1)
            if stability_margin:
                try:
                    np.linalg.cholesky(J_ff - float(stability_margin) * np.eye(len(fi)))
                except np.linalg.LinAlgError:
                    out.update(ok=False, reason=f"stability margin at step {k}",
                               step_reason=f"step {k + 1}: an eigenvalue of J_ff below {stability_margin:g}")
                    break
        if keep_q == "all" or not out["q_list"]:
            out["q_list"].append(q)
        else:
            out["q_list"][-1] = q
        if keep_J == "all" or (keep_J == "last" and k == M - 1):
            out["J_list"][k] = info["J"]
        if on_step is not None:
            on_step(k, info, u_k)
        X = env.positions(q)
        strain = np.abs(np.linalg.norm(np.diff(X, axis=0), axis=1) / env.deltaL - 1.0).max()
        out["max_strain"] = max(out["max_strain"], float(strain))
        out["max_stretch"] = max(out["max_stretch"], edge_stretch(X, env.deltaL))
        out["max_out_of_plane"] = max(out["max_out_of_plane"], float(np.abs(X[:, 1]).max()))
        clear = self_clearance(X, getattr(env, "R_outer", 0.0))
        out["min_self_clearance"] = min(out["min_self_clearance"], clear)
        Phi = float(env.energy.total_twist(q))       # theta^{ne-1} - theta^0 + sum refTwist
        out["max_abs_twist"] = max(out["max_abs_twist"], abs(Phi))
        for j, peg in enumerate(pegs):
            rep = reports[j] if reports is not None else peg.report(q)
            if keepout_reporting:
                for key, value in (("peak_force_state", "force"),
                                   ("peak_penetration_state", "max_penetration")):
                    previous = out.get(key)
                    if rep[value] > (previous[value] if previous else 0.0):
                        edge = int(np.argmin(rep["edge_clearance"]))
                        out[key] = {"step": k + 1, "peg": j, "force": rep["force"],
                                    "max_penetration": rep["max_penetration"],
                                    "deepest_edge": edge, "edges_from_active_clamp": nseg - 1 - edge}
            out["max_penetration"] = max(out["max_penetration"], rep["max_penetration"])
            out["end_contact"] = out["end_contact"] or rep["end_contact"]
            if out["onset"][j] is None and rep["touching_edges"].any():
                out["onset"][j] = k
            if record:
                out["rec"]["min_clearance"][k, j] = rep["min_clearance"]
                out["rec"]["force"][k, j] = rep["force"]
                out["rec"]["touching"][k, j] = rep["touching_edges"]
                out["rec"]["penetration"][k, j] = rep["max_penetration"]
        if record:
            rec = out["rec"]
            rec["snap"][k] = bool(info.get("snap"))
            rec["substeps"][k] = int(info.get("substeps", 1) or 1)
            rec["twist"][k] = Phi
            rec["u"][k] = u_k
            if frame_now is not None:
                rec["alpha_ref"][k], rec["refTwist_ref"][k] = frame_now
                rec["a1_ref"][k] = energy.a1_ref
            rec["stable"][k] = {True: 1, False: -1}.get(info.get("stable"), 0)
            rec["newton_iterations"][k] = int(info.get("newton_iterations", 0) or 0)
            rec["snap_by"][k] = SNAP_BY_CODES.get(info.get("snap_by"), 0)
            rec["descent_iterations"][k] = sum(int(s.get("iterations", 0)) for s in descents)
            rec["descent_energy_drop"][k] = sum(float(s.get("energy_drop", 0.0)) for s in descents)
            rec["energy_elastic"][k], rec["energy_contact"][k], rec["energy_gravity"][k] = \
                _energies(env, q)
            rec["strain"][k] = strain
            rec["self_clearance"][k] = clear
    if out["ok"] and pegs:
        reps = [p.report(out["q_list"][-1]) for p in pegs]
        out["final_touching"] = [bool(r["touching_edges"].any()) for r in reps]
        out["final_force"] = [r["force"] for r in reps]
    return out


#: ``rec["snap_by"]`` codes of :func:`rollout` (continuation's ``snap_by``).
SNAP_BY_CODES = {None: 0, "descent": 1, "displacement": 2, "both": 3}


def _frame_diag(energy):
    """``(alpha_ref, refTwist_ref)`` of the frame state (copies), or None without one."""
    a, r = getattr(energy, "alpha_ref", None), getattr(energy, "refTwist_ref", None)
    if a is None or r is None:
        return None
    return np.array(a, dtype=float), np.array(r, dtype=float)


def _failed_step(out, info):
    """The solver's reason of a failed step; an energy descent that did not finish is counted."""
    out["step_reason"] = str(info.get("reason") or (info.get("newton") or {}).get("reason", ""))[:200]
    out["descent_failed"] = int("energy descent" in out["step_reason"])


def _energies(env, q):
    """``(elastic, contact, gravity)`` energies of ``q``; their sum is the potential Newton minimizes."""
    from contact import get_contact_energy
    E_el = float(env.energy.energy(q))
    E_c = float(get_contact_energy(q, env.obstacles, n_pos=env.n_pos))
    return E_el, E_c, float(-env.W @ q)


def free_nodes(env):
    """Indices of the nodes whose three position DOFs are all free."""
    free = set(env.free_index.tolist())
    return np.array([i for i in range(env.nv) if all(3 * i + c in free for c in range(3))])


def terminal_loss(env, q, target_shape, nodes):
    """``L = mean_i |x_i - x_i*|^2`` over the free nodes, and ``dL/dq_free``."""
    X = env.positions(q)
    d = X[nodes] - target_shape[nodes]
    L = float(np.mean(np.sum(d * d, axis=1)))
    full = np.zeros(env.n_dof)
    for i, row in zip(nodes, d):
        full[3 * i:3 * i + 3] = 2.0 / len(nodes) * row
    return L, full[env.free_index], X


class TerminalShape:
    """Terminal objective of task S: ``L = mean_i |x_i(1) - x_i*|^2`` over ``nodes``."""

    per_step = False

    def __init__(self, target_shape, nodes):
        self.target, self.nodes = np.asarray(target_shape, float), np.asarray(nodes)

    def __call__(self, env, res, dlam):
        """``(L, A, extra)``: the loss, ``A`` (M, n_free) the rows dL/dq_free_k, and what to keep."""
        M = len(res["J_list"])
        L, a_last, X = terminal_loss(env, res["q_list"][-1], self.target, self.nodes)
        A = np.zeros((M, len(env.free_index)))
        A[-1] = a_last
        return L, A, {"shape": X}

    def step_terms(self, env, k, q, M, dlam, record=True):
        """Step k's share of the objective for the online gradient:
        ``(loss_k, w_k a_k over the free DOFs or None, extra)`` -- only the
        last step carries a term (``w_M = 1``)."""
        if k < M - 1:
            return 0.0, None, {}
        L, a, X = terminal_loss(env, q, self.target, self.nodes)
        return L, a, {"shape": X}


class MidTracking:
    """Trajectory objective of task P: ``L = sum_k dlam |x_node,k - p_k|^2``, k = 1..M.

    ``ref`` (M, 3): row k-1 is the reference ``p(lambda_k)`` of step k.  With
    ``dlam = 1/M`` the loss is the mean squared tracking error, so
    ``sqrt(L)`` is the tracking RMS over the steps.  Every step carries a
    term, so the state-based gradient takes one adjoint solve per step
    (paper eq. (costate); ``K = M`` in Table complexity).
    """

    per_step = True

    def __init__(self, ref, node):
        self.ref, self.node = np.asarray(ref, float), int(node)

    def __call__(self, env, res, dlam):
        Q = res["q_list"]
        M = len(Q)
        mids = np.array([env.positions(q)[self.node] for q in Q])
        d = mids - self.ref[:M]
        L = float(dlam * np.sum(d * d))
        full = np.zeros((M, env.n_dof))
        full[:, 3 * self.node:3 * self.node + 3] = 2.0 * dlam * d
        return L, full[:, env.free_index], {"mids": mids, "err": np.linalg.norm(d, axis=1)}

    def step_terms(self, env, k, q, M, dlam, record=True):
        """Step k's share for the online gradient: ``dlam |x_node,k - p_k|^2``
        and ``w_k a_k = 2 dlam (x_node,k - p_k)`` on the node's free DOFs (the
        rows of :meth:`__call__`).  ``extra`` has the mid node and its error
        when ``record``."""
        mid = env.positions(q)[self.node]
        d = mid - self.ref[k]
        full = np.zeros(env.n_dof)
        full[3 * self.node:3 * self.node + 3] = 2.0 * dlam * d
        extra = {"mid": mid, "err": float(np.linalg.norm(d))} if record else {}
        return float(dlam * (d @ d)), full[env.free_index], extra


class StatePenalty:
    """Soft limits on the rod's states (``train.penetration_penalty``,
    ``train.stretch_penalty``), each ``h(g) = max(0, g - g0)^2`` above its
    onset ``g0`` (value and slope 0 there)::

        L_pen     = dlam sum_k w_pen sum_pegs sum_i h(delta_i(q_k))
        L_stretch = dlam sum_k w_str sum_i h(eps_i(q_k))

    ``delta_i`` the penetration of edge i's surface into a peg at the edge's
    point closest to the axis (axis distance in xz minus ``radius + r_rod``,
    the cylinder of contact.PegObstacle; exact per edge, where the contact's
    quadrature points can miss up to ~0.05 mm between them), ``eps_i =
    |e_i| / deltaL - 1`` the elongation of edge i.  Functions of the state: their gradient over the
    free DOFs takes the task's adjoint solves (rows added to ``A``, or to
    ``w_k a_k`` online).  Unlike the mid node they also see the clamped nodes
    (the edges at the clamps), which the pose sets directly: that part,
    ``d``, joins the command gradient as ``B(u_k)^T d_k``.
    ``penetration`` / ``stretch``: ``{onset, weight}`` or None (off).
    """

    def __init__(self, pegs, nv, deltaL, penetration=None, stretch=None):
        self.pegs, self.nv, self.deltaL = list(pegs), int(nv), float(deltaL)
        self.terms = {name: (float(s["onset"]), float(s["weight"]))
                      for name, s in (("pen", penetration), ("stretch", stretch)) if s is not None}
        if "pen" in self.terms and not all(hasattr(p, "r_eff") for p in self.pegs):
            raise ValueError("penetration_penalty needs cylinder pegs along y (contact.PegObstacle)")

    def state_terms(self, q):
        """``({name: sum h}, {name: d sum h / dx})`` over the ``3 nv`` positions, unweighted."""
        val, grad = {}, {}
        X = np.asarray(q[:3 * self.nv], dtype=float).reshape(self.nv, 3)
        if "pen" in self.terms:
            g0 = self.terms["pen"][0]
            v, G = 0.0, np.zeros((self.nv, 3))
            xz = [0, 2]
            for peg in self.pegs:
                a = X[:-1, xz] - [peg.cx, peg.cz]
                e = X[1:, xz] - X[:-1, xz]
                t = np.clip(-np.sum(a * e, 1) / np.maximum(np.sum(e * e, 1), 1e-300), 0.0, 1.0)
                r = a + t[:, None] * e                                 # axis -> closest point
                rho = np.linalg.norm(r, axis=1)
                ex = np.maximum(peg.r_eff - rho - g0, 0.0)
                if not ex.any():
                    continue
                v += float(ex @ ex)
                f = (-2.0 * ex / np.maximum(rho, 1e-300))[:, None] * r  # dh/dr (t fixed: envelope)
                G[:-1, xz] += (1.0 - t)[:, None] * f
                G[1:, xz] += t[:, None] * f
            val["pen"], grad["pen"] = v, G.reshape(-1)
        if "stretch" in self.terms:
            g0 = self.terms["stretch"][0]
            E = np.diff(X, axis=0)
            n = np.linalg.norm(E, axis=1)
            ex = np.maximum(n / self.deltaL - 1.0 - g0, 0.0)
            t = (2.0 * ex / (self.deltaL * n))[:, None] * E          # d h_i / d x_{i+1}
            G = np.zeros((self.nv, 3))
            G[1:] += t
            G[:-1] -= t
            val["stretch"], grad["stretch"] = float(ex @ ex), G.reshape(-1)
        return val, grad

    def step_terms(self, env, q, dlam):
        """Step k's share: ``({name: dlam w sum h}, its gradient over the free DOFs, over the fixed)``."""
        val, grad = self.state_terms(q)
        full = np.zeros(env.n_dof)
        parts = {}
        for name, (_, w) in self.terms.items():
            parts[name] = dlam * w * val[name]
            full[:3 * self.nv] += dlam * w * grad[name]
        return parts, full[env.free_index], full[env.fixed_index]

    def __call__(self, env, Q, dlam):
        """Over the states ``Q``: ``({name: L}, A, D)``, ``A`` (M, n_free) the rows to add to the
        task's, ``D`` (M, n_fixed) the direct part on the clamped DOFs."""
        parts = dict.fromkeys(self.terms, 0.0)
        A = np.zeros((len(Q), len(env.free_index)))
        D = np.zeros((len(Q), len(env.fixed_index)))
        for k, q in enumerate(Q):
            p, A[k], D[k] = self.step_terms(env, q, dlam)
            for name, v in p.items():
                parts[name] += v
        return parts, A, D

    @staticmethod
    def direct(D, U, deltaL):
        """``B(u_k)^T d_k`` for every step: (M, 12)."""
        return np.array([boundary_jacobian(u, deltaL).T @ d if np.any(d) else np.zeros(len(u))
                         for u, d in zip(U, D)])


class StabilityPenalty:
    """Soft stability margin (``train.stability_penalty``): per step k, every
    eigenvalue of the free Hessian below the onset counts::

        L_stab = w dlam sum_k sum_{i: lambda_i < onset} ((onset - lambda_i) / onset)^2

    ``lambda_i`` the eigenvalues of the symmetric part of ``J_ff`` (``J`` is
    not exactly symmetric: the carried frames).  A sum over the whole spectrum
    below the onset, not the smallest eigenvalue alone: in-plane and
    out-of-plane modes take turns at the bottom, and a symmetric spectral
    function stays differentiable where they cross.  Value and slope are 0 at
    the onset.  Each step is first screened by a Cholesky factorization of
    ``sym(J_ff) - onset I``; only when it fails are the eigenpairs below the
    onset computed (LAPACK, selected by value, not the whole spectrum).

    Gradient: ``d lambda_i / dq_j = v_i^T (dJ_ff / dq_j) v_i`` for every DOF j
    (free and clamped), by central differences of the assembled Hessian, one
    pair of assemblies per DOF serving every mode of the step (2 n_dof
    assemblies, ~0.5 s at nv = 31, only on a step with an eigenvalue below the
    onset).  The one-direction shortcut ``(J(q + h w) - J(q - h w))^T w / 2h``
    would need ``J`` to be exactly the Jacobian of the residual; the assembled
    DER Hessian is not (its asymmetric part, ~0.02 N/m in the position rows),
    and along twist-heavy directions that shortcut is off by up to 10 %.  The
    free part goes through the state adjoint, the clamped part into the
    command gradient as ``B(u_k)^T d_k`` (as :class:`StatePenalty`).
    """

    def __init__(self, onset, weight, h=1.0e-5):
        self.onset, self.weight, self.h = float(onset), float(weight), float(h)

    def modes(self, J_ff):
        """``(lambda, V)``: the eigenpairs of ``sym(J_ff)`` below the onset (empty if none)."""
        from scipy.linalg import eigh
        A = 0.5 * (J_ff + J_ff.T)
        try:
            np.linalg.cholesky(A - self.onset * np.eye(len(A)))
            return np.zeros(0), np.zeros((len(A), 0))
        except np.linalg.LinAlgError:
            pass
        return eigh(A, subset_by_value=(-np.inf, self.onset))

    def value(self, J_ff):
        """``sum_i h(lambda_i)``, unweighted."""
        lam = self.modes(J_ff)[0]
        return float(np.sum(((self.onset - lam) / self.onset) ** 2))

    def terms(self, J, q, free_index, hess):
        """``(sum_i h, d sum_i h / dq over every DOF, lambda)``, unweighted; ``hess(x)`` the
        full Hessian at ``x`` (the model ``J`` came from)."""
        lam, V = self.modes(J[np.ix_(free_index, free_index)])
        grad = np.zeros(len(q))
        if lam.size:
            c = -2.0 * (self.onset - lam) / self.onset ** 2          # d h / d lambda_i
            ix = np.ix_(free_index, free_index)
            for j in range(len(q)):
                e = np.zeros(len(q))
                e[j] = self.h
                dJ = hess(q + e)[ix] - hess(q - e)[ix]
                grad[j] = c @ np.einsum("ai,ab,bi->i", V, dJ, V) / (2.0 * self.h)
        return float(np.sum(((self.onset - lam) / self.onset) ** 2)), grad, lam

    def step_terms(self, env, q, J, dlam):
        """Step k's share: ``(dlam w sum h, its gradient over the free DOFs, over the fixed)``."""
        from newton import _grad_and_hessian
        hess = lambda x: _grad_and_hessian(x, env.energy, env.W, env.obstacles, env.n_pos)[1]  # noqa: E731
        v, g, _ = self.terms(J, np.asarray(q, dtype=float), env.free_index, hess)
        c = dlam * self.weight
        return c * v, c * g[env.free_index], c * g[env.fixed_index]


def stability_penalty(train_cfg):
    """:class:`StabilityPenalty` of ``train.stability_penalty``, or None."""
    s = train_cfg.get("stability_penalty") or {}
    if not s or not s.get("enabled", True) or not s.get("weight"):
        return None
    return StabilityPenalty(s["onset"], s["weight"], s.get("fd_step", 1.0e-5))


def state_penalty(env, train_cfg):
    """:class:`StatePenalty` of ``train.penetration_penalty`` / ``train.stretch_penalty``, or None."""
    spec = {}
    for key, name in (("penetration_penalty", "penetration"), ("stretch_penalty", "stretch")):
        s = train_cfg.get(key) or {}
        if s.get("enabled", True) and s.get("weight"):
            spec[name] = s
    return StatePenalty(pegs_of(env), env.nv, env.deltaL, **spec) if spec else None


# ===================================================================== online gradient

class OnlineGradient:
    """The state gradient accumulated during the rollout (paper Sec. IV-D, Algorithm 1).

    Used as the command sequence of :func:`rollout` (``len`` and in-order
    items) and as its ``on_step``.  Command k is computed when the rollout
    asks for it, ``u_k = u_{k-1} + dlam r_k`` with ``r_k`` from the
    parameterization at step k alone, and with it the pose Jacobian
    ``J_k = J_{k-1} + dlam dr_k/dxi`` (eq. (6); not for direct rates).  After
    step k is accepted, its loss term is added to ``L`` and, when it carries
    a source ``w_k a_k``, the pull ``pi_k`` is made with the stability check's
    Cholesky factor of that step (:func:`implicit_grad_tools.step_pull`; no
    factorization) and accumulated (eq. (21))::

        zeta_k = zeta_{k-1} + w_k pi_k^T J_k                (network, end pose)
        Pi_k   = Pi_{k-1}   + w_k pi_k                      (direct rates)

    so that ``dL/dxi = zeta_M``, or ``dL/dr_j = dlam (Pi_M - Pi_{j-1})``.
    A ``boundary`` (:class:`BoundaryPenalty`) adds its term when command k is
    made, ``L_bnd += l_b(u_k)`` and, with ``g_k = dl_b/du_k``, ``zeta += g_k J_k``
    or ``Pi_run += g_k`` (before step k's ``Pi_k`` is stored).  A
    ``state_penalty`` (:class:`StatePenalty`) adds its step terms to the
    objective's source ``w_k a_k`` (one pull for both), its clamped-DOF part
    as ``B(u_k)^T d_k`` next to the pull, and its values to ``L_state``.
    ``bounds`` (``train.workspace: project``): command k is the unclipped
    ``u_k`` clipped to the box, ``J_k`` stays the unclipped one, and every
    term of step k (pull, direct part, boundary) is masked by ``free_k``
    (the clip's derivative, 0 on a clipped component).
    Between steps only ``u_k``, ``J_k``, ``zeta`` (or ``Pi``) and the current
    step's equilibrium and factor are held; ``record=False`` keeps nothing
    that grows with M except the direct rates' ``Pi`` (M x k, the size of
    the gradient itself).  ``uid_log`` records (when recording), per step
    with a source, the uid of the factor the pull used.
    """

    def __init__(self, env, param, xi, u0, k_end, objective, dlam, M, record=True, boundary=None,
                 state_penalty=None, bounds=None, stability_penalty=None):
        self.env, self.param, self.xi = env, param, np.asarray(xi, dtype=float)
        self.u0, self.k_end = np.asarray(u0, dtype=float), int(k_end)
        self.objective, self.dlam, self.M, self.record = objective, float(dlam), int(M), record
        self.prefix = getattr(param, "kind", "") == "rates"
        P = param.P
        self.J = None if self.prefix else np.zeros((param.k, P))
        self.zeta = np.zeros(P)
        self.Pi_run = np.zeros(param.k)
        self.Pi = []
        self.L = 0.0
        self.boundary = boundary
        self.L_bnd, self.min_keepout = 0.0, np.inf
        self.state_penalty = state_penalty
        self.L_state = {} if state_penalty is None else dict.fromkeys(state_penalty.terms, 0.0)
        self.stability_penalty = stability_penalty
        if stability_penalty is not None:
            self.L_state["stab"] = 0.0
        self.bounds = bounds
        self._free = None                     # step k's clip mask (bounds), from __getitem__ to __call__
        self.extra = {}
        self.uid_log = []
        self.U = [] if record else None       # the commands, only when recording
        self.t_grad = 0.0                     # time spent on the gradient's own work
        self._next = 0
        self._u = self.u0.copy()

    def __len__(self):
        return self.M

    def preview_commands(self):
        """All the commands at once, without rolling out (:func:`commands_running`, the same arithmetic)."""
        return commands_running(self.u0, self.param, self.xi, self.k_end, self.dlam, self.M, self.bounds)

    def __getitem__(self, k):
        if k != self._next:
            raise IndexError(f"OnlineGradient: command {k} asked for out of order (next is {self._next})")
        self._next += 1
        u = self._u.copy()
        u[self.k_end:] += self.dlam * self.param.rate_at(self.xi, k)
        if not self.prefix:
            t = time.perf_counter()
            self.J += self.dlam * self.param.rate_jacobian(self.xi, k)
            self.t_grad += time.perf_counter() - t
        self._u = u                              # unclipped: the next command integrates from it
        if self.bounds is not None:
            v = u[self.k_end:]
            self._free = (v >= self.bounds[0]) & (v <= self.bounds[1])
            u = u.copy()
            u[self.k_end:] = np.clip(v, *self.bounds)
        if self.boundary is not None:            # after J: J_k already includes step k
            t = time.perf_counter()
            lb, gb, dmin = self.boundary(u[self.k_end:])
            self.L_bnd += lb
            self.min_keepout = min(self.min_keepout, dmin)
            if self._free is not None:
                gb = gb * self._free
            if self.prefix:
                self.Pi_run = self.Pi_run + gb
            else:
                self.zeta += gb @ self.J
            self.t_grad += time.perf_counter() - t
        if self.record:
            self.U.append(u)
        return u

    def __call__(self, k, info, u_k):
        t = time.perf_counter()
        try:
            self._accumulate(k, info, u_k)
        finally:
            self.t_grad += time.perf_counter() - t

    def _accumulate(self, k, info, u_k):
        env = self.env
        L_k, wa, extra = self.objective.step_terms(env, k, info["q"], self.M, self.dlam,
                                                   record=self.record)
        self.L += L_k
        for key, v in extra.items():
            if key == "shape" or self.record:
                self.extra.setdefault(key, []).append(v)
        direct = None
        if self.state_penalty is not None:
            parts, ap, direct = self.state_penalty.step_terms(env, info["q"], self.dlam)
            for name, v in parts.items():
                self.L_state[name] += v
            wa = ap if wa is None else wa + ap
        if self.stability_penalty is not None:
            ls, sa, sd = self.stability_penalty.step_terms(env, info["q"], info["J"], self.dlam)
            self.L_state["stab"] += ls
            if ls:
                wa = sa if wa is None else wa + sa
                direct = sd if direct is None else direct + sd
        if direct is not None and np.any(direct):
            pi = (boundary_jacobian(u_k, env.deltaL).T @ direct)[self.k_end:]
            if self._free is not None:
                pi = pi * self._free
            if self.prefix:
                self.Pi_run = self.Pi_run + pi
            else:
                self.zeta += pi @ self.J
        if wa is not None and np.any(wa):
            factor = info.get("factor")
            if factor is None:
                raise np.linalg.LinAlgError(
                    f"step {k}: no stability-check factor (the online gradient needs "
                    f"newton.stability_check: true and a stable state)")
            pi = step_pull(info["J"], env.free_index, env.fixed_index, wa, u_k, env.deltaL,
                           factor=factor)[self.k_end:]
            if self._free is not None:
                pi = pi * self._free
            if self.record:
                self.uid_log.append((k, factor.uid))
            if self.prefix:
                self.Pi_run = self.Pi_run + pi
            else:
                self.zeta += pi @ self.J
        if self.prefix:
            self.Pi.append(self.Pi_run.copy())

    def gradient(self):
        """``dL/dxi`` after the last step."""
        if not self.prefix:
            return self.zeta.copy()
        Pi = np.asarray(self.Pi)
        before = np.vstack([np.zeros((1, Pi.shape[1])), Pi[:-1]])          # Pi_{j-1}
        G = self.dlam * (Pi[-1][None, :] - before)
        return (G * getattr(self.param, "mask", 1.0)).reshape(-1)

    def extras(self):
        """The objective's extra quantities, in the shape ``__call__`` gives them."""
        out = {}
        if "shape" in self.extra:
            out["shape"] = self.extra["shape"][-1]
        if "mid" in self.extra:
            out["mids"] = np.asarray(self.extra["mid"])
            out["err"] = np.asarray(self.extra["err"])
        if self.state_penalty is not None or self.stability_penalty is not None:
            out["state_parts"] = dict(self.L_state)
        return out


def _stream_workspace_violation(param, xi, u0, k_end, dlam, M, bounds):
    """:func:`workspace_violation` of the commands, computed one at a time (no M-sized array)."""
    if bounds is None:
        return 0.0
    lo, hi = bounds
    u = np.asarray(u0, dtype=float)[k_end:].copy()
    worst = 0.0
    for k in range(M):
        u = u + dlam * param.rate_at(xi, k)
        worst = max(worst, float(np.max(np.maximum(u - hi, 0.0) + np.maximum(lo - u, 0.0))))
    return worst


# ===================================================================== evaluator

class Evaluator:
    """``xi -> (loss, dL/dxi)`` by full rollouts, with every budget and the log.

    Raises :class:`StopTraining` when a budget is exhausted or the threshold
    is reached; ``self.stop`` then says why, and ``self.best`` /
    ``self.threshold_eval`` keep the evaluations needed for the result.

    With a ``boundary`` (:class:`BoundaryPenalty`, ``train.keepout: penalty``)
    the optimizers see ``loss = L_task + L_bnd`` and its gradient, and the
    best evaluation is the lowest of that; ``rms = sqrt(L_task)`` stays the
    task error.  ``min_keepout`` is the boundary loss's sample clearance,
    ``min_keepout_edge`` the clamp edge's (contact.keepout_clearance, every
    admissible evaluation); the threshold also needs the edge clear of
    ``env.gripper_keepout`` at every command (contact.gripper_keepout, the
    evaluation's ``keepout_clear``), checked only once ``rms <= stop_rms``.

    ``workspace``: ``reject`` makes a command outside the box an infeasible
    trial (no rollout); ``project`` clips the commands to the box
    (:func:`project_commands`) and rolls out those, the gradient masked by the
    clip (``ws_projected``: how far the unclipped ones went); ``record``
    rolls out the commands as they are.  ``count_ws_failures=False``: a
    rejected trial is counted in ``n_ws_rejected``, not in ``n_failures``
    (``max_failures``); ``n_ws_projected`` counts the projected ones.
    ``count_collision_failures=False``: likewise a trial whose gripper enters
    the collision layer (or the keepout), rejected before any simulation, is
    counted in ``n_collision_rejected`` only -- ``max_failures`` then counts
    the simulated failures (snap, Newton, instability, tunneling, ...).
    ``stability_margin``: a trial with a step closer to a fold than that is
    infeasible (:func:`rollout`).
    ``keep_xi``: ``xi_log[idx]`` keeps the parameters of every evaluation
    (recording only; off by default).
    """

    LOG_KEYS = ("loss", "rms", "loss_task", "loss_bnd", "min_keepout", "min_keepout_edge", "gnorm", "ok",
                "reason", "time", "rollouts", "snaps", "max_substeps", "newton_iterations", "max_penetration",
                "max_strain", "max_stretch", "max_out_of_plane", "slips", "loss_pen", "loss_stretch", "loss_stab",
                "max_abs_twist", "min_self_clearance", "ws_violation", "ws_projected", "end_contact", "onset",
                "final_touching",
                "final_force", "kind", "steps", "t_total", "t_mech", "t_grad", "counters",
                "max_dalpha_ref", "max_drefTwist", "descents", "descent_failed", "step_reason",
                "peak_force_state", "peak_penetration_state")

    def __init__(self, env, checkpoint, param, u0, k_end, target_shape=None, nodes=None, *,
                 grad_method="state", jac_reg=0.0, ws_bounds=None, workspace="reject",
                 stop_rms=0.0, max_rollouts=500, max_failures=20, verbose=True, tag="",
                 objective=None, reject_snap=False, grad_impl="reverse", online_record=True,
                 log_path=None, boundary=None, state_penalty=None, count_ws_failures=True,
                 stability_margin=None, stability_penalty=None, count_collision_failures=True,
                 keep_xi=False):
        if grad_impl not in GRAD_IMPLS:
            raise ValueError(f"grad_impl must be one of {GRAD_IMPLS}, got {grad_impl!r}")
        if grad_impl == "online":
            if grad_method != "state":
                raise ValueError("grad_impl: online computes the state gradient only (grad_method: state)")
            if not (getattr(env, "newton_cfg", {}) or {}).get("stability_check", False):
                raise ValueError("grad_impl: online needs newton.stability_check: true -- every "
                                 "accepted state is factored by the stability check, and that "
                                 "factor is the adjoint's")
        self.grad_impl, self.online_record = grad_impl, bool(online_record)
        self.env, self.checkpoint, self.param = env, checkpoint, param
        self.u0, self.k_end = np.asarray(u0, float), int(k_end)
        self.M = env.Nsteps
        self.dlam = 1.0 / self.M
        self.target, self.nodes = target_shape, nodes
        # the task loss: terminal shape (S) unless an objective is given (P: MidTracking)
        self.objective = objective if objective is not None else TerminalShape(target_shape, nodes)
        self.reject_snap = bool(reject_snap)
        self.boundary = boundary
        self.state_penalty = state_penalty
        self.grad_method, self.jac_reg = grad_method, float(jac_reg)
        self.ws_bounds, self.workspace = ws_bounds, workspace
        if workspace == "project" and ws_bounds is None:
            raise ValueError("workspace: project needs the workspace box")
        self.count_ws_failures = bool(count_ws_failures)
        self.stability_margin = stability_margin
        self.stability_penalty = stability_penalty
        self.n_ws_rejected = self.n_ws_projected = 0
        self.count_collision_failures = bool(count_collision_failures)
        self.n_collision_rejected = 0
        self.stop_rms = float(stop_rms)
        self.max_rollouts, self.max_failures = int(max_rollouts), int(max_failures)
        self.verbose, self.tag = verbose, tag
        self.n_rollouts = self.n_failures = self.n_evals = 0
        self.t0 = time.time()
        self.log = {k: [] for k in self.LOG_KEYS}
        self.stop = None
        self.best = None                 # lowest-loss admissible evaluation
        self.threshold_eval = None
        self.grad_time = []
        # keep_xi: the parameters of every evaluation, by its index (experiment 3: the accepted iterates)
        self.xi_log = {} if keep_xi else None
        # recording only: what the optimizer is evaluating (init / ls / step),
        # and a JSON-lines file with one record per evaluation and per iterate
        self.kind = "eval"
        self.log_path = log_path
        if log_path is not None:
            open(log_path, "w").close()

    def write_log(self, rec):
        """Append one record to ``log_path`` (flushed at once; nothing without a path)."""
        if self.log_path is None:
            return
        with open(self.log_path, "a") as f:
            f.write(json.dumps(_jsonable(rec)) + "\n")

    # -------------------------------------------------------------- core
    def rollout_xi(self, xi, record=False):
        R = self.param.rates(xi)
        U = commands(self.u0, R, self.k_end, self.dlam)
        ws = workspace_violation(U, self.k_end, self.ws_bounds)
        if self.workspace == "reject" and ws > 1e-12:
            return U, {"ok": False, "reason": f"workspace (+{ws:.3g})", "skipped": True,
                       "ws_violation": ws, "steps": 0}
        free = None
        if self.workspace == "project" and ws > 0.0:
            U, free = project_commands(U, self.k_end, self.ws_bounds)
        keep = "all" if (self.grad_method == "proxy" or self.objective.per_step) else "last"
        # the stability penalty during the rollout: each step's Hessians under that step's frames
        stab = None if self.stability_penalty is None else {"L": 0.0, "A": {}, "D": {}}

        def collect(k, info, u_k):
            ls, sa, sd = self.stability_penalty.step_terms(self.env, info["q"], info["J"], self.dlam)
            stab["L"] += ls
            if ls:
                stab["A"][k], stab["D"][k] = sa, sd
        res = rollout(self.env, self.checkpoint, U, keep_J=keep, record=record,
                      reject_snap=self.reject_snap, stability_margin=self.stability_margin,
                      on_step=None if stab is None else collect)
        if stab is not None:
            res["stab"] = stab
        if self.workspace == "project":
            res.update(ws_violation=0.0, ws_projected=ws, ws_free=free)
        else:
            res["ws_violation"] = ws
        return U, res

    def gradient(self, xi, U, res):
        """``dL/dxi`` of an admissible rollout (state or proxy)."""
        t = time.time()
        L, a, extra = self.objective(self.env, res, self.dlam)
        D = None
        if self.state_penalty is not None:        # its rows join the task's: the same adjoint solves
            parts, A, D = self.state_penalty(self.env, res["q_list"], self.dlam)
            a = a + A
            extra = dict(extra, state_parts=parts)
        if self.stability_penalty is not None:    # rows made during the rollout (rollout_xi)
            stab = res["stab"]
            a = np.array(a, dtype=float, copy=True)
            D = np.zeros((len(a), len(self.env.fixed_index))) if D is None else D
            for k, row in stab["A"].items():
                a[k] += row
                D[k] += stab["D"][k]
            extra = dict(extra, state_parts=dict(extra.get("state_parts", {}), stab=stab["L"]))
        g_seq = multistep_adjoint_gradient(
            U, res["J_list"], self.env.free_index, self.env.fixed_index, self.env.deltaL, a,
            jac_reg=self.jac_reg, grad_method=self.grad_method)
        g_seq = g_seq[:, self.k_end:]
        free = res.get("ws_free")                 # workspace: project -- the clip's derivative
        if free is not None:
            g_seq = g_seq * free
        if self.grad_method == "state":           # dL/dr_j = dlam * sum_{k>=j} p_k
            G = self.dlam * np.cumsum(g_seq[::-1], axis=0)[::-1]
        else:                                     # proxy: dL/dr_j = dlam * q_j
            G = self.dlam * g_seq
        if D is not None:                         # the clamped nodes' part, dL/du_k directly (both methods)
            Dm = StatePenalty.direct(D, U, self.env.deltaL)[:, self.k_end:]
            if free is not None:
                Dm = Dm * free
            G = G + self.dlam * np.cumsum(Dm[::-1], axis=0)[::-1]
        if self.boundary is not None:             # no mechanics: dlam * sum_{k>=j} dl_b/du_k for both
            L_b, B, dmin = self.boundary.sequence(U[:, self.k_end:])
            if free is not None:
                B = B * free
            G = G + self.dlam * np.cumsum(B[::-1], axis=0)[::-1]
            extra = dict(extra, loss_bnd=L_b, min_keepout=dmin)
        g = self.param.vjp(xi, G)
        self.grad_time.append(time.time() - t)
        return L, g, extra

    def rollout_online(self, xi, record=None):
        """The rollout with the online state gradient: ``(acc, res)``.

        Commands are made step by step (:class:`OnlineGradient`); the
        workspace is checked first by a pass that keeps no M-sized array, so a
        command outside it costs no rollout, as with :meth:`rollout_xi`.
        ``record`` (default ``online_record``): keep the states and the
        objective's per-step quantities; False keeps nothing that grows with M.
        """
        record = self.online_record if record is None else bool(record)
        ws = _stream_workspace_violation(self.param, xi, self.u0, self.k_end, self.dlam, self.M,
                                         self.ws_bounds)
        acc = OnlineGradient(self.env, self.param, xi, self.u0, self.k_end, self.objective,
                             self.dlam, self.M, record=record, boundary=self.boundary,
                             state_penalty=self.state_penalty,
                             bounds=self.ws_bounds if self.workspace == "project" and ws > 0.0 else None,
                             stability_penalty=self.stability_penalty)
        if self.workspace == "reject" and ws > 1e-12:
            return acc, {"ok": False, "reason": f"workspace (+{ws:.3g})", "skipped": True,
                         "ws_violation": ws, "steps": 0}
        res = rollout(self.env, self.checkpoint, acc, keep_J="none", record=record,
                      reject_snap=self.reject_snap, on_step=acc,
                      keep_q="all" if record else "last", stability_margin=self.stability_margin)
        if self.workspace == "project":
            res.update(ws_violation=0.0, ws_projected=ws)
        else:
            res["ws_violation"] = ws
        return acc, res

    def __call__(self, xi):
        """One evaluation: ``(ok, loss, grad, info)``; may raise StopTraining.

        A ``LinAlgError`` from the adjoint (or, online, from inside the
        rollout's accumulation) makes the evaluation an infeasible trial, as a
        failed rollout (paper Sec. IV-D); training goes on.
        """
        if self.n_rollouts >= self.max_rollouts:
            self._halt(f"rollout budget ({self.max_rollouts}) used")
        xi = np.asarray(xi, dtype=float).copy()
        acc = None
        t_start = time.perf_counter()
        counters0 = dict(newton.COUNTERS)
        n_grad = len(self.grad_time)
        try:
            if self.grad_impl == "online":
                acc, res = self.rollout_online(xi)
                U = None
            else:
                U, res = self.rollout_xi(xi)
        except np.linalg.LinAlgError as exc:
            U, res = None, {"ok": False, "reason": f"adjoint: {exc}"[:160], "steps": 0}
        if not res.get("skipped"):
            self.n_rollouts += 1
        if res.get("ws_projected", 0.0) > 0.0:
            self.n_ws_projected += 1
        ws_rejected = bool(res.get("skipped")) and res["reason"].startswith("workspace")
        col_rejected = bool(res.get("skipped")) and res["reason"] in ("gripper_collision", "gripper_keepout")
        uncounted = ((ws_rejected and not self.count_ws_failures)
                     or (col_rejected and not self.count_collision_failures))
        self.n_evals += 1
        ev = {"xi": xi, "U": U, "ok": res["ok"], "reason": res["reason"], "loss": np.inf,
              "g": None, "rms": np.nan, "res": res, "idx": self.n_evals - 1,
              "loss_task": np.nan, "loss_bnd": np.nan, "min_keepout": np.nan, "min_keepout_edge": np.nan,
              "loss_pen": np.nan, "loss_stretch": np.nan, "loss_stab": np.nan}
        if self.xi_log is not None:
            self.xi_log[ev["idx"]] = xi
        if res["ok"]:
            try:
                if acc is not None:
                    L, g, extra = acc.L, acc.gradient(), acc.extras()
                    if self.boundary is not None:
                        extra.update(loss_bnd=acc.L_bnd, min_keepout=acc.min_keepout)
                    self.grad_time.append(acc.t_grad)
                    if acc.U is not None:
                        ev["U"] = U = np.asarray(acc.U)
                else:
                    L, g, extra = self.gradient(xi, U, res)
            except np.linalg.LinAlgError as exc:
                res["ok"], res["reason"] = False, f"adjoint: {exc}"[:160]
                ev.update(ok=False, reason=res["reason"])
        if res["ok"]:
            L_bnd, dmin = extra.pop("loss_bnd", 0.0), extra.pop("min_keepout", np.inf)
            parts = extra.pop("state_parts", {})
            total = L + sum(parts.values()) + (L_bnd if self.boundary is not None else 0.0)
            ev.update(loss=total, loss_task=L, loss_bnd=L_bnd, min_keepout=dmin, g=g,
                      rms=float(np.sqrt(L)), loss_pen=parts.get("pen", np.nan),
                      loss_stretch=parts.get("stretch", np.nan), loss_stab=parts.get("stab", np.nan), **extra)
            if self.boundary is not None:            # the commands: reverse U, online acc.U or a preview
                from contact import keepout_clearance
                cmds = U if U is not None else acc.preview_commands()
                edge = keepout_clearance(self.env, cmds)
                ev["min_keepout_edge"] = np.nan if edge is None else edge
            if self.best is None or total < self.best["loss"]:
                self.best = ev
        else:
            self.n_ws_rejected += ws_rejected
            self.n_collision_rejected += col_rejected
            if not uncounted:
                self.n_failures += 1
        t_grad = float(sum(self.grad_time[n_grad:]))
        ev["timing"] = {"t_total": time.perf_counter() - t_start, "t_grad": t_grad}
        ev["counters"] = {k: v - counters0.get(k, 0) for k, v in newton.COUNTERS.items()}
        self._record(ev)
        if not res["ok"] and not uncounted and self.n_failures >= self.max_failures:
            self._halt(f"{self.n_failures} failed rollouts (last: {res['reason']})")
        clear = True
        if res["ok"] and self.boundary is not None and ev["rms"] <= self.stop_rms:
            from contact import gripper_keepout
            clear = gripper_keepout(self.env, cmds) is None
        if res["ok"] and ev["rms"] <= self.stop_rms and clear:
            self.threshold_eval = ev
            self._halt(f"rms {ev['rms'] * 1e3:.4f} mm <= stop_rms {self.stop_rms * 1e3:g} mm")
        return ev

    def _halt(self, why):
        self.stop = why
        raise StopTraining(why)

    def _record(self, ev):
        res = ev["res"]
        lg = self.log
        lg["loss"].append(ev["loss"])
        lg["rms"].append(ev["rms"])
        for k in ("loss_task", "loss_bnd", "min_keepout", "min_keepout_edge", "loss_pen", "loss_stretch", "loss_stab"):
            lg[k].append(ev[k])
        lg["gnorm"].append(np.nan if ev["g"] is None else float(np.linalg.norm(ev["g"])))
        lg["ok"].append(bool(ev["ok"]))
        lg["reason"].append(ev["reason"])
        lg["time"].append(time.time() - self.t0)
        lg["rollouts"].append(self.n_rollouts)
        for k in ("snaps", "max_substeps", "newton_iterations", "max_penetration", "max_strain",
                  "max_stretch", "max_out_of_plane", "slips",
                  "max_abs_twist", "min_self_clearance", "ws_violation", "ws_projected", "end_contact"):
            lg[k].append(res.get(k, np.nan))
        lg["onset"].append([(-1 if o is None else o) for o in res.get("onset", [])])
        lg["final_touching"].append(res.get("final_touching", []))
        lg["final_force"].append(res.get("final_force", []))
        tm = ev["timing"]
        lg["kind"].append(self.kind)
        lg["steps"].append(int(res.get("steps", 0)))
        lg["t_total"].append(tm["t_total"])
        lg["t_grad"].append(tm["t_grad"])
        lg["t_mech"].append(tm["t_total"] - tm["t_grad"])
        lg["counters"].append(ev["counters"])
        for k in ("max_dalpha_ref", "max_drefTwist", "descents", "descent_failed"):
            lg[k].append(res.get(k, np.nan))
        lg["step_reason"].append(res.get("step_reason", ""))
        for name in ("peak_force_state", "peak_penetration_state"):
            lg[name].append(res.get(name))
        self.write_log({"type": "eval", "idx": ev["idx"], **{k: v[-1] for k, v in lg.items()}})


# ===================================================================== optimizers

def run_adam(ev_fn, xi0, lr, max_iters, betas=(0.9, 0.999), eps=1e-8, log_every=10, tag=""):
    """Adam at a fixed rate, every admissible update taken.

    A failed rollout is not an iterate: the parameters go back to the last
    admissible ones and the next step is taken from there (with the moments
    updated once more by that iterate's gradient).  Returns the list of
    accepted iterates (dicts with ``eval``) -- iterate 0 is the start.
    """
    b1, b2 = betas
    ev_fn.kind = "init"
    cur = ev_fn(xi0)
    if not cur["ok"]:
        ev_fn._halt(f"the initial rollout failed ({cur['reason']})")
    m = np.zeros_like(cur["xi"])
    v = np.zeros_like(cur["xi"])
    t = 0
    iters = ev_fn.iters
    iters.append({"eval": cur["idx"], "loss": cur["loss"], "rms": cur["rms"],
                  "gnorm": float(np.linalg.norm(cur["g"]))})
    _log_iter(ev_fn, iters[-1])
    ev_fn.current = cur
    ev_fn.kind = "step"
    while len(iters) - 1 < max_iters:
        g = cur["g"]
        t += 1
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        step = -lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        trial = ev_fn(cur["xi"] + step)
        if trial["ok"]:
            cur = trial
            ev_fn.current = cur
            iters.append({"eval": cur["idx"], "loss": cur["loss"], "rms": cur["rms"],
                          "gnorm": float(np.linalg.norm(cur["g"])), "step_norm": float(np.linalg.norm(step)),
                          "adam_t": t})
            _log_iter(ev_fn, iters[-1])
            n = len(iters) - 1
            if n % log_every == 0:
                _say(ev_fn, tag, n, cur)
        else:
            _say(ev_fn, tag, len(iters) - 1, trial, failed=True)
    ev_fn.stop = ev_fn.stop or f"iteration cap ({max_iters}) reached"
    return iters


def run_lbfgs(ev_fn, xi0, max_iters, history=10, c1=1e-4, c2=0.9, max_ls=20,
              first_step=0.1, log_every=1, tag=""):
    """L-BFGS with a strong-Wolfe line search on full rollouts.

    Direction: two-loop recursion over the last ``history`` pairs, initial
    Hessian ``(s.y / y.y) I``; ``-g`` when the memory is empty or the result
    is not a descent direction.  Step: 1, except on an empty memory, where
    the first trial moves ``xi`` by ``first_step`` (norm).  Line search:
    Nocedal & Wright Alg. 3.5/3.6 with cubic interpolation; a failed rollout
    counts as ``f = +inf`` (an upper bracket).  A pair is stored only if
    ``s.y > 0``.  If the search ends without a Wolfe point, the best Armijo
    point is taken if there is one; otherwise the memory is cleared and the
    search retried along ``-g`` once, and the run stops if that fails too.
    """
    ev_fn.kind = "init"
    cur = ev_fn(xi0)
    if not cur["ok"]:
        ev_fn._halt(f"the initial rollout failed ({cur['reason']})")
    S, Y = [], []
    iters = ev_fn.iters
    iters.append({"eval": cur["idx"], "loss": cur["loss"], "rms": cur["rms"], "alpha": None,
                  "ls_evals": 0, "gnorm": float(np.linalg.norm(cur["g"]))})
    _log_iter(ev_fn, iters[-1])
    ev_fn.current = cur
    ev_fn.kind = "ls"
    retried = False
    while len(iters) - 1 < max_iters:
        g = cur["g"]
        d = -_two_loop(g, S, Y)
        mem, reset = len(S), False
        gamma = float((S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])) if S else None
        if not S or g @ d >= 0.0:
            reset = bool(S)
            d = -g
            S, Y = [], []
        a0 = 1.0 if S else min(1.0, first_step / max(np.linalg.norm(d), 1e-300))
        n_before = ev_fn.n_evals
        new = _wolfe_search(ev_fn, cur, d, a0, c1, c2, max_ls)
        if new is None:
            if S and not retried:
                S, Y, retried = [], [], True
                continue
            ev_fn.stop = "line search found no admissible decrease"
            break
        retried_now, retried = retried, False
        s = new["xi"] - cur["xi"]
        y = new["g"] - g
        if s @ y > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
            S.append(s)
            Y.append(y)
            if len(S) > history:
                S.pop(0)
                Y.pop(0)
        stored = len(S) > 0 and S[-1] is s
        cur = new
        ev_fn.current = cur
        iters.append({"eval": cur["idx"],
                      "loss": cur["loss"], "rms": cur["rms"], "alpha": new["alpha"],
                      "ls_evals": ev_fn.n_evals - n_before,
                      "gnorm": float(np.linalg.norm(cur["g"])), "step_norm": float(np.linalg.norm(s)),
                      "dir_norm": float(np.linalg.norm(d)), "slope": float(g @ d),
                      "memory": mem, "gamma": gamma, "reset_to_steepest": reset,
                      "retried_after_failure": retried_now, "sy": float(s @ y), "pair_stored": stored})
        _log_iter(ev_fn, iters[-1])
        if (len(iters) - 1) % log_every == 0:
            _say(ev_fn, tag, len(iters) - 1, cur, extra=f"alpha={new['alpha']:.3g} "
                                                          f"ls={ev_fn.n_evals - n_before}")
    if ev_fn.stop is None:
        ev_fn.stop = f"iteration cap ({max_iters}) reached"
    return iters


def _two_loop(g, S, Y):
    q = g.copy()
    alphas = []
    for s, y in zip(reversed(S), reversed(Y)):
        rho = 1.0 / (y @ s)
        a = rho * (s @ q)
        alphas.append((rho, a))
        q -= a * y
    if S:
        q *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
    for (s, y), (rho, a) in zip(zip(S, Y), reversed(alphas)):
        b = rho * (y @ q)
        q += (a - b) * s
    return q


def _wolfe_search(ev_fn, cur, d, a0, c1, c2, max_ls):
    """Strong-Wolfe search along ``d`` from ``cur``; returns the accepted eval (with ``alpha``) or None."""
    f0, dphi0 = cur["loss"], float(cur["g"] @ d)
    if not dphi0 < 0:
        return None
    best_armijo = [None]

    def phi(a):
        e = ev_fn(cur["xi"] + a * d)
        ev_fn.last_eval = e
        e["alpha"] = a
        if e["ok"]:
            e["dphi"] = float(e["g"] @ d)
            if e["loss"] <= f0 + c1 * a * dphi0 and (best_armijo[0] is None
                                                       or e["loss"] < best_armijo[0]["loss"]):
                best_armijo[0] = e
        return e

    def zoom(lo, hi, n):
        while n < max_ls:
            a_lo, a_hi = lo["alpha"], hi["alpha"]
            a = _interp(lo, hi)
            e = phi(a)
            n += 1
            if (not e["ok"]) or e["loss"] > f0 + c1 * a * dphi0 or e["loss"] >= lo["loss"]:
                hi = e
            else:
                if abs(e["dphi"]) <= -c2 * dphi0:
                    return e
                if e["dphi"] * (a_hi - a_lo) >= 0:
                    hi = lo
                lo = e
            if abs(hi["alpha"] - lo["alpha"]) < 1e-12 * max(1.0, lo["alpha"]):
                break
        return best_armijo[0]

    prev = {"alpha": 0.0, "loss": f0, "dphi": dphi0, "ok": True}
    a = a0
    for i in range(max_ls):
        e = phi(a)
        if (not e["ok"]) or e["loss"] > f0 + c1 * a * dphi0 or (i > 0 and e["loss"] >= prev["loss"]):
            return zoom(prev, e, i + 1)
        if abs(e["dphi"]) <= -c2 * dphi0:
            return e
        if e["dphi"] >= 0:
            return zoom(e, prev, i + 1)
        prev, a = e, 2.0 * a
    return best_armijo[0]


def _interp(lo, hi):
    """Trial step in the bracket: cubic interpolation if both ends are finite, else bisection."""
    a, b = lo["alpha"], hi["alpha"]
    mid = 0.5 * (a + b)
    if not (hi.get("ok") and np.isfinite(hi["loss"]) and "dphi" in hi and "dphi" in lo):
        return mid
    fa, fb, da, db = lo["loss"], hi["loss"], lo["dphi"], hi["dphi"]
    d1 = da + db - 3 * (fa - fb) / (a - b)
    disc = d1 * d1 - da * db
    if disc < 0:
        return mid
    d2 = np.sign(b - a) * np.sqrt(disc)
    t = b - (b - a) * (db + d2 - d1) / (db - da + 2 * d2)
    lo_, hi_ = min(a, b), max(a, b)
    width = hi_ - lo_
    if not np.isfinite(t) or t < lo_ + 0.1 * width or t > hi_ - 0.1 * width:
        return mid
    return float(t)


def _jsonable(v):
    """NumPy scalars and arrays as plain JSON values; non-finite floats as None."""
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_jsonable(x) for x in (v.tolist() if isinstance(v, np.ndarray) else v)]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v) if np.isfinite(v) else None
    return v if (v is None or isinstance(v, str)) else str(v)


def _log_iter(ev_fn, it):
    """An accepted iterate, to the evaluator's JSON-lines log."""
    ev_fn.write_log({"type": "iter", "iter": len(ev_fn.iters) - 1, **it})


def _say(ev_fn, tag, it, e, failed=False, extra=""):
    if not ev_fn.verbose:
        return
    if failed:
        print(f"[{tag} it {it:03d}] FAILED rollout ({e['reason']}); failures {ev_fn.n_failures}"
              f"/{ev_fn.max_failures}, rollouts {ev_fn.n_rollouts}"
              + (f", out of the box {ev_fn.n_ws_rejected} (not counted)"
                 if not getattr(ev_fn, "count_ws_failures", True) else "")
              + (f", gripper collision {ev_fn.n_collision_rejected} (not counted)"
                 if not getattr(ev_fn, "count_collision_failures", True) else ""), flush=True)
        return
    if getattr(ev_fn, "boundary", None) is not None:
        extra = (f"L_bnd={e['loss_bnd']:.3g} keepout={e['min_keepout'] * 1e3:+.2f} mm "
                 f"(edge {e['min_keepout_edge'] * 1e3:+.2f} mm)  " + extra)
    if getattr(ev_fn, "workspace", None) == "project":
        extra = (f"box: projected +{e['res'].get('ws_projected', 0.0):.2g} "
                 f"({ev_fn.n_ws_projected} trials)  " + extra)
    if getattr(ev_fn, "stability_penalty", None) is not None:
        extra = f"L_stab={e['loss_stab']:.3g}  " + extra
    if getattr(ev_fn, "state_penalty", None) is not None:
        extra = (f"L_pen={e['loss_pen']:.3g} L_stretch={e['loss_stretch']:.3g} "
                 f"stretch={e['res'].get('max_stretch', np.nan) * 100:.2f} %  " + extra)
    print(f"[{tag} it {it:03d}] rms={e['rms'] * 1e3:8.3f} mm  rollouts={ev_fn.n_rollouts}  "
          f"snaps={e['res']['snaps']}  pen={e['res']['max_penetration'] * 1e3:.3f} mm  "
          f"t={time.time() - ev_fn.t0:7.1f}s  {extra}", flush=True)


def save_iterates(path, ev_fn, iters):
    """``xi`` of the accepted iterates (an Evaluator with ``keep_xi``), with their eval index, loss, rms."""
    np.savez_compressed(path, xi=np.array([ev_fn.xi_log[it["eval"]] for it in iters]),
                        eval=np.array([it["eval"] for it in iters], int),
                        loss=np.array([it["loss"] for it in iters], float),
                        rms=np.array([it["rms"] for it in iters], float))


def optimize(ev_fn, xi0, optimizer, max_iters, opt_cfg, tag=""):
    """Run ``optimizer`` and return ``(iters, final_eval)``; never raises StopTraining.

    ``final_eval``: the evaluation that reached ``stop_rms`` if any, else the
    optimizer's current (last accepted) iterate.
    """
    ev_fn.current = None
    ev_fn.last_eval = None
    ev_fn.iters = []
    try:
        if optimizer == "adam":
            run_adam(ev_fn, xi0, float(opt_cfg.get("lr", 1e-3)), max_iters,
                             log_every=int(opt_cfg.get("log_every", 10)), tag=tag)
        elif optimizer == "none":                # evaluate the start only (e.g. end pose, aimed)
            ev_fn.kind = "init"
            cur = ev_fn(xi0)
            ev_fn.current = cur if cur["ok"] else None
            ev_fn.iters.append({"eval": cur["idx"], "loss": cur["loss"], "rms": cur["rms"]})
            _log_iter(ev_fn, ev_fn.iters[-1])
            ev_fn.stop = "no optimization (evaluation only)" if cur["ok"] else f"failed: {cur['reason']}"
        elif optimizer == "lbfgs":
            run_lbfgs(ev_fn, xi0, max_iters, history=int(opt_cfg.get("history", 10)),
                              c1=float(opt_cfg.get("c1", 1e-4)), c2=float(opt_cfg.get("c2", 0.9)),
                              max_ls=int(opt_cfg.get("max_ls", 20)),
                              first_step=float(opt_cfg.get("first_step", 0.1)), tag=tag)
        else:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {optimizer!r}")
    except StopTraining:
        pass
    final = ev_fn.threshold_eval or ev_fn.current
    return ev_fn.iters, final
