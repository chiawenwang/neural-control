# -*- coding: utf-8 -*-
"""Pluggable elastic-energy models for the rod simulator.

The simulator solves a quasi-static equilibrium every step (see ``objfun_3d``
in SimulatorEnv_3D.py).  The *only* place the material model enters that solve is
the elastic term::

    F_elastic, J_elastic = energy.force_and_jacobian(q)

Everything else (Newton loop, contact, gravity, boundary conditions, the
adjoint gradient) is independent of which energy is used.  This module defines
the interface for that one call.

Adding your own energy
----------------------
1. Subclass :class:`RodEnergy`, implement ``gradient`` and ``hessian``.
2. Register it with ``@register_energy("my_name")``.
3. In your YAML config set ``energy.custom: true`` and ``energy.type: my_name``.

Sign convention (IMPORTANT)
---------------------------
``gradient``/``hessian`` return the derivatives of the ENERGY::

    gradient(q) = dE/dq        hessian(q) = d2E/dq2

``force_and_jacobian`` negates them, because the Newton solver works with
forces::

    F = -dE/dq                 J = -d2E/dq2

Getting this backwards makes the Newton solve diverge or converge to a
maximum.  Run :meth:`RodEnergy.check_gradients` on any new subclass.
"""
from __future__ import annotations

import numpy as np


############################
# Base class
############################

class RodEnergy:
    """Common interface for every rod elastic-energy model."""

    #: Human-readable name, used in log output.
    name = "base"

    #: Whether the model carries twist DOFs (and so needs material frames).
    #: Twist-free models leave the DOF vector as pure positions; a twisting
    #: model also sets ``n_twist``, how many angles it appends to them.
    has_twist = False

    #: The DOF vector q is laid out node-major, ``q = [x0, y0, z0, x1, y1, z1, ...]``,
    #: then any angles (the rod is 3D).

    # ---------- to be implemented by subclasses ----------

    def energy(self, q: np.ndarray) -> float:
        """Total elastic energy E(q).  Optional: only used by check_gradients."""
        raise NotImplementedError(f"{type(self).__name__}.energy() not implemented")

    def gradient(self, q: np.ndarray) -> np.ndarray:
        """dE/dq, shape (n_dof,)."""
        raise NotImplementedError(f"{type(self).__name__}.gradient() not implemented")

    def hessian(self, q: np.ndarray) -> np.ndarray:
        """d2E/dq2, shape (n_dof, n_dof).

        Must be the EXACT second derivative, not a quasi-Newton approximation:
        this matrix is reused by the adjoint gradient (implicit_grad_tools.py).
        An approximate Hessian still lets Newton converge but silently corrupts
        the training gradient.
        """
        raise NotImplementedError(f"{type(self).__name__}.hessian() not implemented")

    @property
    def stiffness_scale(self) -> float:
        """Characteristic stiffness, used only to size the Newton tolerance
        (``tol = stiffness_scale / L**2 * 1e-3``)."""
        raise NotImplementedError(
            f"{type(self).__name__}.stiffness_scale not implemented")

    # ---------- provided by the base class ----------

    def force_and_jacobian(self, q: np.ndarray):
        """The single method ``objfun`` calls.  Returns ``(F, J) = (-dE/dq, -d2E/dq2)``."""
        return -self.gradient(q), -self.hessian(q)

    def force(self, q: np.ndarray) -> np.ndarray:
        """``-dE/dq`` alone.

        The Newton line search (src/newton.py) evaluates the residual many
        times per iteration but never needs the Hessian, which dominates the
        assembly cost.  Override this when the gradient is genuinely cheaper
        than ``force_and_jacobian``.
        """
        return -self.gradient(q)

    def check_gradients(self, q: np.ndarray, eps: float = 1e-6, verbose: bool = True):
        """Finite-difference self-check.  Run this before wiring a new subclass in.

        Verifies ``J == dF/dq`` (always), and ``F == -dE/dq`` when ``energy()``
        is implemented.  Returns a dict of relative errors.
        """
        q = np.asarray(q, dtype=float)
        F0, J0 = self.force_and_jacobian(q)

        J_fd = np.zeros_like(J0)
        for i in range(q.size):
            dq = np.zeros_like(q)
            dq[i] = eps
            F_plus, _ = self.force_and_jacobian(q + dq)
            F_minus, _ = self.force_and_jacobian(q - dq)
            J_fd[:, i] = (F_plus - F_minus) / (2.0 * eps)

        scale = max(np.abs(J0).max(), 1e-30)
        errors = {"hessian_rel_err": float(np.abs(J0 - J_fd).max() / scale)}

        try:
            g_fd = np.zeros_like(q)
            for i in range(q.size):
                dq = np.zeros_like(q)
                dq[i] = eps
                g_fd[i] = (self.energy(q + dq) - self.energy(q - dq)) / (2.0 * eps)
            gscale = max(np.abs(F0).max(), 1e-30)
            errors["gradient_rel_err"] = float(np.abs(-F0 - g_fd).max() / gscale)
        except NotImplementedError:
            errors["gradient_rel_err"] = None

        if verbose:
            print(f"[check_gradients] {self.name}: {errors}")
        return errors


############################
# Registry
############################

ENERGY_REGISTRY = {}


def register_energy(name: str):
    """Class decorator: make an energy selectable via ``energy.type: <name>``."""
    def _wrap(cls):
        ENERGY_REGISTRY[name] = cls
        cls.name = name
        return cls
    return _wrap


############################
# Built-in: 3D DER with torsion (reference frames carried in time)
############################
#
# The three stencils below are ported line by line from the MAE 263F appendix
# (github.com/StructuresComp/mae-263F, appendix/gradEs_hessEs.py,
# gradEb_hessEb.py, gradEt_hessEt.py at commit 7d4a4b1; M. Khalid Jawed,
# UCLA), including its Panetta et al. 2019 correction of the bending and
# twisting Hessians.  Each returns the gradient and Hessian of the ENERGY of one
# stencil over its local DOFs; the bending/twisting ones are ordered
# ``[node0 (3), theta_e, node1 (3), theta_f, node2 (3)]`` as in 263F.  The only
# change is ``need_hess``, which returns before the Hessian is built.

def _dot_stencils(a, b):
    return np.sum(a * b, axis=-1)


def _cross_stencils(a, b):
    ax, ay, az = a.T
    bx, by, bz = b.T
    return np.column_stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx))


def _outer_stencils(a, b):
    return a[:, :, None] * b[:, None, :]


def _transpose_stencils(a):
    return a.swapaxes(-1, -2)


def _hat_stencils(v):
    x, y, z = v.T
    m = np.zeros((len(v), 3, 3))
    m[:, 0, 1], m[:, 0, 2], m[:, 1, 2] = -z, y, -x
    m[:, 1, 0], m[:, 2, 0], m[:, 2, 1] = z, -y, x
    return m


def _stretch_grad_hess(node0, node1, l_k, EA, need_hess=True):
    """Batched gradients and Hessians of each edge, in 263F order."""
    edge = node1 - node0
    edgeLen = np.linalg.norm(edge, axis=-1)
    tangent = edge / edgeLen[..., None]
    epsX = edgeLen / l_k - 1
    dF_unit = EA * tangent * epsX[..., None]
    dF = np.zeros((len(node0), 6))
    dF[:, 0:3] = -dF_unit
    dF[:, 3:6] = dF_unit
    if not need_hess:
        return dF, None

    M = (EA * ((1 / l_k - 1 / edgeLen)[..., None, None] * np.eye(3)
        + (1 / edgeLen)[..., None, None] * _outer_stencils(edge, edge) / (edgeLen ** 2)[..., None, None]))
    dJ = np.zeros((len(node0), 6, 6))
    dJ[:, 0:3, 0:3] = M
    dJ[:, 3:6, 3:6] = M
    dJ[:, 0:3, 3:6] = -M
    dJ[:, 3:6, 0:3] = -M
    return dF, dJ


def _curvature(node0, node1, node2, m1e, m2e, m1f, m2f):
    """``(kappa1, kappa2)`` at the turning node; 263F ``computekappa``."""
    t0 = (node1 - node0) / np.linalg.norm(node1 - node0)
    t1 = (node2 - node1) / np.linalg.norm(node2 - node1)
    kb = 2.0 * np.cross(t0, t1) / (1.0 + np.dot(t0, t1))
    return np.array([0.5 * np.dot(kb, m2e + m2f), -0.5 * np.dot(kb, m1e + m1f)])


def _bend_grad_hess(node0, node1, node2, m1e, m2e, m1f, m2f, kappaBar, l_k,
                    EI1, EI2, need_hess=True):
    """Batched gradients and Hessians per bending stencil; 263F
    ``gradEb_hessEb`` (Panetta 2019 correction)."""

    gradKappa = np.zeros((len(node0), 11, 2))

    ee = node1 - node0
    ef = node2 - node1
    norm_e = np.linalg.norm(ee, axis=-1)
    norm_f = np.linalg.norm(ef, axis=-1)
    te = ee / norm_e[..., None]
    tf = ef / norm_f[..., None]

    # Curvature binormal
    kb = 2.0 * _cross_stencils(te, tf) / (1.0 + _dot_stencils(te, tf))[..., None]
    chi = 1.0 + _dot_stencils(te, tf)
    tilde_t = (te + tf) / chi[..., None]
    tilde_d1 = (m1e + m1f) / chi[..., None]
    tilde_d2 = (m2e + m2f) / chi[..., None]

    # Curvatures
    kappa1 = 0.5 * _dot_stencils(kb, m2e + m2f)
    kappa2 = -0.5 * _dot_stencils(kb, m1e + m1f)

    Dkappa1De = (1.0 / norm_e)[..., None] * ((-kappa1)[..., None] * tilde_t + _cross_stencils(tf, tilde_d2))
    Dkappa1Df = (1.0 / norm_f)[..., None] * ((-kappa1)[..., None] * tilde_t - _cross_stencils(te, tilde_d2))
    Dkappa2De = (1.0 / norm_e)[..., None] * ((-kappa2)[..., None] * tilde_t - _cross_stencils(tf, tilde_d1))
    Dkappa2Df = (1.0 / norm_f)[..., None] * ((-kappa2)[..., None] * tilde_t + _cross_stencils(te, tilde_d1))
    gradKappa[:, 0:3, 0] = -Dkappa1De
    gradKappa[:, 4:7, 0] = Dkappa1De - Dkappa1Df
    gradKappa[:, 8:11, 0] = Dkappa1Df
    gradKappa[:, 0:3, 1] = -Dkappa2De
    gradKappa[:, 4:7, 1] = Dkappa2De - Dkappa2Df
    gradKappa[:, 8:11, 1] = Dkappa2Df
    gradKappa[:, 3, 0] = -0.5 * _dot_stencils(kb, m1e)
    gradKappa[:, 7, 0] = -0.5 * _dot_stencils(kb, m1f)
    gradKappa[:, 3, 1] = -0.5 * _dot_stencils(kb, m2e)
    gradKappa[:, 7, 1] = -0.5 * _dot_stencils(kb, m2f)

    # Gradient of Eb
    dkappaVector = np.stack([kappa1, kappa2], axis=-1) - kappaBar
    gradKappa_1 = gradKappa[:, :, 0]
    gradKappa_2 = gradKappa[:, :, 1]
    dE_dKappa1 = EI1 / l_k * dkappaVector[:, 0]
    dE_dKappa2 = EI2 / l_k * dkappaVector[:, 1]
    dF = dE_dKappa1[..., None] * gradKappa_1 + dE_dKappa2[..., None] * gradKappa_2
    if not need_hess:
        return dF, None

    # Hessian of the two curvatures
    DDkappa1 = np.zeros((len(node0), 11, 11))
    DDkappa2 = np.zeros((len(node0), 11, 11))

    norm2_e = norm_e ** 2
    norm2_f = norm_f ** 2

    tt_o_tt = _outer_stencils(tilde_t, tilde_t)
    tmp = _cross_stencils(tf, tilde_d2)
    tf_c_d2t_o_tt = _outer_stencils(tmp, tilde_t)
    tt_o_tf_c_d2t = _transpose_stencils(tf_c_d2t_o_tt)
    kb_o_d2e = _outer_stencils(kb, m2e)
    te_o_te = _outer_stencils(te, te)
    Id3 = np.eye(3)

    D2kappa1De2 = ((1.0 / norm2_e)[..., None, None] * ((2 * kappa1)[..., None, None] * tt_o_tt
        - tf_c_d2t_o_tt
        - tt_o_tf_c_d2t)
        - (kappa1 / (chi * norm2_e))[..., None, None] * (Id3
        - te_o_te)
        + (1.0 / (2.0 * norm2_e))[..., None, None] * kb_o_d2e)

    tmp = _cross_stencils(te, tilde_d2)
    te_c_d2t_o_tt = _outer_stencils(tmp, tilde_t)
    tt_o_te_c_d2t = _transpose_stencils(te_c_d2t_o_tt)
    kb_o_d2f = _outer_stencils(kb, m2f)
    tf_o_tf = _outer_stencils(tf, tf)

    D2kappa1Df2 = ((1.0 / norm2_f)[..., None, None] * ((2 * kappa1)[..., None, None] * tt_o_tt
        + te_c_d2t_o_tt
        + tt_o_te_c_d2t)
        - (kappa1 / (chi * norm2_f))[..., None, None] * (Id3
        - tf_o_tf)
        + (1.0 / (2.0 * norm2_f))[..., None, None] * kb_o_d2f)

    te_o_tf = _outer_stencils(te, tf)
    D2kappa1DfDe = ((-kappa1 / (chi * norm_e * norm_f))[..., None, None] * (Id3
        + te_o_tf)
        + (1.0 / (norm_e * norm_f))[..., None, None] * ((2 * kappa1)[..., None, None] * tt_o_tt
        - tf_c_d2t_o_tt
        + tt_o_te_c_d2t
        - _hat_stencils(tilde_d2)))
    D2kappa1DeDf = _transpose_stencils(D2kappa1DfDe)

    tmp = _cross_stencils(tf, tilde_d1)
    tf_c_d1t_o_tt = _outer_stencils(tmp, tilde_t)
    tt_o_tf_c_d1t = _transpose_stencils(tf_c_d1t_o_tt)
    kb_o_d1e = _outer_stencils(kb, m1e)

    D2kappa2De2 = ((1.0 / norm2_e)[..., None, None] * ((2.0 * kappa2)[..., None, None] * tt_o_tt
        + tf_c_d1t_o_tt
        + tt_o_tf_c_d1t)
        - (kappa2 / (chi * norm2_e))[..., None, None] * (Id3
        - te_o_te)
        - (1.0 / (2.0 * norm2_e))[..., None, None] * kb_o_d1e)

    tmp = _cross_stencils(te, tilde_d1)
    te_c_d1t_o_tt = _outer_stencils(tmp, tilde_t)
    tt_o_te_c_d1t = _transpose_stencils(te_c_d1t_o_tt)
    kb_o_d1f = _outer_stencils(kb, m1f)

    D2kappa2Df2 = ((1.0 / norm2_f)[..., None, None] * ((2 * kappa2)[..., None, None] * tt_o_tt
        - te_c_d1t_o_tt
        - tt_o_te_c_d1t)
        - (kappa2 / (chi * norm2_f))[..., None, None] * (Id3
        - tf_o_tf)
        - (1.0 / (2.0 * norm2_f))[..., None, None] * kb_o_d1f)

    D2kappa2DfDe = ((-kappa2 / (chi * norm_e * norm_f))[..., None, None] * (Id3
        + te_o_tf)
        + (1.0 / (norm_e * norm_f))[..., None, None] * ((2 * kappa2)[..., None, None] * tt_o_tt
        + tf_c_d1t_o_tt
        - tt_o_te_c_d1t
        + _hat_stencils(tilde_d1)))
    D2kappa2DeDf = _transpose_stencils(D2kappa2DfDe)

    D2kappa1Dthetae2 = -0.5 * _dot_stencils(kb, m2e)
    D2kappa1Dthetaf2 = -0.5 * _dot_stencils(kb, m2f)
    D2kappa2Dthetae2 = 0.5 * _dot_stencils(kb, m1e)
    D2kappa2Dthetaf2 = 0.5 * _dot_stencils(kb, m1f)

    D2kappa1DeDthetae = ((1.0 / norm_e)[..., None] * ((0.5 * _dot_stencils(kb, m1e))[..., None] * tilde_t
        - (1.0 / chi)[..., None] * _cross_stencils(tf, m1e)))
    D2kappa1DeDthetaf = ((1.0 / norm_e)[..., None] * ((0.5 * _dot_stencils(kb, m1f))[..., None] * tilde_t
        - (1.0 / chi)[..., None] * _cross_stencils(tf, m1f)))
    D2kappa1DfDthetae = ((1.0 / norm_f)[..., None] * ((0.5 * _dot_stencils(kb, m1e))[..., None] * tilde_t
        + (1.0 / chi)[..., None] * _cross_stencils(te, m1e)))
    D2kappa1DfDthetaf = ((1.0 / norm_f)[..., None] * ((0.5 * _dot_stencils(kb, m1f))[..., None] * tilde_t
        + (1.0 / chi)[..., None] * _cross_stencils(te, m1f)))
    D2kappa2DeDthetae = ((1.0 / norm_e)[..., None] * ((0.5 * _dot_stencils(kb, m2e))[..., None] * tilde_t
        - (1.0 / chi)[..., None] * _cross_stencils(tf, m2e)))
    D2kappa2DeDthetaf = ((1.0 / norm_e)[..., None] * ((0.5 * _dot_stencils(kb, m2f))[..., None] * tilde_t
        - (1.0 / chi)[..., None] * _cross_stencils(tf, m2f)))
    D2kappa2DfDthetae = ((1.0 / norm_f)[..., None] * ((0.5 * _dot_stencils(kb, m2e))[..., None] * tilde_t
        + (1.0 / chi)[..., None] * _cross_stencils(te, m2e)))
    D2kappa2DfDthetaf = ((1.0 / norm_f)[..., None] * ((0.5 * _dot_stencils(kb, m2f))[..., None] * tilde_t
        + (1.0 / chi)[..., None] * _cross_stencils(te, m2f)))

    for DD, De2, DfDe, DeDf, Df2, Dte2, Dtf2, DeDte, DfDte, DeDtf, DfDtf in (
        (DDkappa1, D2kappa1De2, D2kappa1DfDe, D2kappa1DeDf, D2kappa1Df2,
         D2kappa1Dthetae2, D2kappa1Dthetaf2, D2kappa1DeDthetae, D2kappa1DfDthetae,
         D2kappa1DeDthetaf, D2kappa1DfDthetaf),
        (DDkappa2, D2kappa2De2, D2kappa2DfDe, D2kappa2DeDf, D2kappa2Df2,
         D2kappa2Dthetae2, D2kappa2Dthetaf2, D2kappa2DeDthetae, D2kappa2DfDthetae,
         D2kappa2DeDthetaf, D2kappa2DfDthetaf),
    ):
        DD[:, 0:3, 0:3] = De2
        DD[:, 0:3, 4:7] = -De2 + DfDe
        DD[:, 0:3, 8:11] = -DfDe
        DD[:, 4:7, 0:3] = -De2 + DeDf
        DD[:, 4:7, 4:7] = De2 - DeDf - DfDe + Df2
        DD[:, 4:7, 8:11] = DfDe - Df2
        DD[:, 8:11, 0:3] = -DeDf
        DD[:, 8:11, 4:7] = DeDf - Df2
        DD[:, 8:11, 8:11] = Df2
        DD[:, 3, 3] = Dte2
        DD[:, 7, 7] = Dtf2
        DD[:, 0:3, 3] = -DeDte
        DD[:, 4:7, 3] = DeDte - DfDte
        DD[:, 8:11, 3] = DfDte
        DD[:, 3, 0:3] = DD[:, 0:3, 3]
        DD[:, 3, 4:7] = DD[:, 4:7, 3]
        DD[:, 3, 8:11] = DD[:, 8:11, 3]
        DD[:, 0:3, 7] = -DeDtf
        DD[:, 4:7, 7] = DeDtf - DfDtf
        DD[:, 8:11, 7] = DfDtf
        DD[:, 7, 0:3] = DD[:, 0:3, 7]
        DD[:, 7, 4:7] = DD[:, 4:7, 7]
        DD[:, 7, 8:11] = DD[:, 8:11, 7]

    # Hessian of Eb
    d2E_dKappa11 = EI1 / l_k
    d2E_dKappa22 = EI2 / l_k
    dJ = (dE_dKappa1[..., None, None] * DDkappa1
        + dE_dKappa2[..., None, None] * DDkappa2
        + d2E_dKappa11[..., None, None] * _outer_stencils(gradKappa_1, gradKappa_1)
        + d2E_dKappa22[..., None, None] * _outer_stencils(gradKappa_2, gradKappa_2))
    return dF, dJ


def _twist_grad_hess(node0, node1, node2, theta_e, theta_f, refTwist, twistBar,
                     l_k, GJ, need_hess=True):
    """Batched gradients and Hessians per twisting stencil; 263F
    ``gradEt_hessEt_panetta``."""

    gradTwist = np.zeros((len(node0), 11))
    ee = node1 - node0
    ef = node2 - node1
    norm_e = np.linalg.norm(ee, axis=-1)
    norm_f = np.linalg.norm(ef, axis=-1)
    norm2_e = norm_e ** 2
    norm2_f = norm_f ** 2
    te = ee / norm_e[..., None]
    tf = ef / norm_f[..., None]

    # Curvature binormal
    kb = 2.0 * _cross_stencils(te, tf) / (1.0 + _dot_stencils(te, tf))[..., None]

    # Gradient of twist wrt DOFs
    gradTwist[:, 0:3] = (-0.5 / norm_e)[..., None] * kb
    gradTwist[:, 8:11] = (0.5 / norm_f)[..., None] * kb
    gradTwist[:, 4:7] = -(gradTwist[:, 0:3] + gradTwist[:, 8:11])
    gradTwist[:, 3] = -1
    gradTwist[:, 7] = 1

    integratedTwist = theta_f - theta_e + refTwist - twistBar
    dE_dTau = GJ / l_k * integratedTwist
    dF = dE_dTau[..., None] * gradTwist
    if not need_hess:
        return dF, None

    chi = 1.0 + _dot_stencils(te, tf)
    tilde_t = (te + tf) / chi[..., None]

    # Hessian of twist wrt DOFs (Panetta 2019).  D2mDfDe is d2m / de^i de^{i-1}.
    D2mDe2 = ((-0.5 / norm2_e)[..., None, None] * (_outer_stencils(kb, te + tilde_t)
        + (2.0 / chi)[..., None, None] * _hat_stencils(tf)))
    D2mDf2 = ((-0.5 / norm2_f)[..., None, None] * (_outer_stencils(kb, tf + tilde_t)
        - (2.0 / chi)[..., None, None] * _hat_stencils(te)))
    D2mDfDe = ((0.5 / (norm_e * norm_f))[..., None, None] * ((2.0 / chi)[..., None, None] * _hat_stencils(te)
        - _outer_stencils(kb, tilde_t)))
    D2mDeDf = ((0.5 / (norm_e * norm_f))[..., None, None] * ((-2.0 / chi)[..., None, None] * _hat_stencils(tf)
        - _outer_stencils(kb, tilde_t)))

    DDtwist = np.zeros((len(node0), 11, 11))
    DDtwist[:, 0:3, 0:3] = D2mDe2
    DDtwist[:, 0:3, 4:7] = -D2mDe2 + D2mDfDe
    DDtwist[:, 4:7, 0:3] = -D2mDe2 + D2mDeDf
    DDtwist[:, 4:7, 4:7] = D2mDe2 - (D2mDeDf + D2mDfDe) + D2mDf2
    DDtwist[:, 0:3, 8:11] = -D2mDfDe
    DDtwist[:, 8:11, 0:3] = -D2mDeDf
    DDtwist[:, 8:11, 4:7] = D2mDeDf - D2mDf2
    DDtwist[:, 4:7, 8:11] = D2mDfDe - D2mDf2
    DDtwist[:, 8:11, 8:11] = D2mDf2

    d2E_dTau2 = GJ / l_k
    dJ = dE_dTau[..., None, None] * DDtwist + d2E_dTau2[..., None, None] * _outer_stencils(gradTwist, gradTwist)
    return dF, dJ


@register_energy("der3d_twist")
class DERElasticEnergy3DTwist(RodEnergy):
    """3D Discrete Elastic Rod with torsion -- the MAE 263F model.

    Stretching, bending and twisting exactly as in 263F ``getFs``, ``getFb`` and
    ``getFt``, with one material angle per edge and reference frames carried in
    time (see :mod:`rodframes`).  The DOF vector is 263F's, permuted so the
    positions come first and every ``q[:n_pos]`` in the codebase still means
    the centreline::

        q = [ x0 y0 z0 ... x_{nv-1} y_{nv-1} z_{nv-1} | theta^0 ... theta^{ne-1} ]
            \\________________ 3 * nv positions _______/ \\___ ne edge angles ___/

    Energy, summed over edges ``c`` and interior nodes ``i``::

        E_s = sum_c (EA l_c / 2) (|e^c| / l_c - 1)^2
        E_b = sum_i (EI / 2 lv_i) |kappa_i - kappaBar_i|^2
              kappa_i = ( kb.(m2^{i-1} + m2^i) / 2,  -kb.(m1^{i-1} + m1^i) / 2 )
        E_t = sum_i (GJ / 2 lv_i) (theta^i - theta^{i-1} + refTwist_i - twistBar_i)^2

    with ``l_c`` the rest edge lengths, ``lv_i`` the rest Voronoi lengths and
    ``kappaBar`` the curvature of the rest shape, all set by :meth:`reset_frame`.

    Frame state
    -----------
    The material frame depends on the reference frame, which is carried from
    the last accepted state, so the energy is a function of ``q`` *and* that
    state: ``(q_ref, a1_ref, refTwist_ref)``.  Every evaluation transports
    ``a1_ref`` in time from ``q_ref`` to ``q`` and resolves the reference twist
    against ``refTwist_ref`` (as 263F's ``objfun`` does at every Newton
    iterate), without changing the state.  :meth:`commit` makes ``q`` the new
    accepted state; it does not change the energy at ``q``.

    The state also holds ``alpha_ref``, the angle at each clamped end from the
    end edge's ``a1`` to the gripper's yaw director at the last accepted
    state.  :meth:`boundary_theta` resolves the end angle on the 2 pi branch
    nearest it, so the clamped angles stay continuous however far the
    reference frame drifts against the gripper.

    Hessian
    -------
    :meth:`hessian` is 263F's (Panetta-corrected) matrix, which is not
    symmetric.  The gradient formulas treat the reference frame as moving with
    ``q`` by parallel transport from ``q`` itself, which is exact only at
    ``q = q_ref``; there the symmetric part of the matrix is the true second
    derivative of the energy (checked by ``scripts/check_twist.py``).
    Symmetrising it is left to the callers.
    """

    has_twist = True

    def __init__(self, EI: float, EA: float, deltaL: float, nv: int,
                 GJ: float = None, poisson: float = 0.3, **_ignored):
        self.EI = EI
        self.EA = EA
        self.deltaL = deltaL
        self.nv = int(nv)
        self.ne = self.nv - 1
        #: Twist DOFs behind the positions in ``q``: one material angle per edge.
        self.n_twist = self.ne
        # Circular cross-section: J = 2I and G = E / (2(1+nu)), so GJ = EI/(1+nu).
        self.GJ = float(EI / (1.0 + poisson)) if GJ is None else float(GJ)

        # Global DOF indices of each bending/twisting stencil, in 263F's local
        # order [node0, theta_e, node1, theta_f, node2], for interior node c.
        np_ = 3 * self.nv
        self._idx_s = 3 * np.arange(self.ne)[:, None] + np.arange(6)
        self._idx_bt = np.array([
            [3 * c - 3, 3 * c - 2, 3 * c - 1, np_ + c - 1,
             3 * c, 3 * c + 1, 3 * c + 2, np_ + c,
             3 * c + 3, 3 * c + 4, 3 * c + 5]
            for c in range(1, self.ne)
        ]).reshape(-1, 11)

        # Rest geometry and frame state: set by reset_frame().
        self.refLen = self.voronoiRefLen = self.kappaBar = self.twistBar = None
        self.q_ref = self.a1_ref = self.refTwist_ref = self.alpha_ref = None

    #: ``end -> (index into alpha_ref, edge)``, filled in by reset_frame.
    _ends = None

    # ---------- layout helpers ----------

    @property
    def n_pos(self) -> int:
        """Number of position DOFs; the edge angles follow them in ``q``."""
        return 3 * self.nv

    @property
    def n_dof(self) -> int:
        return 3 * self.nv + self.n_twist

    def split(self, q):
        """``q -> (positions (nv, 3), theta (ne,))``."""
        q = np.asarray(q, dtype=float)
        return q[:self.n_pos].reshape(-1, 3), q[self.n_pos:]

    # ---------- frame state ----------

    def reset_frame(self, rest_nodes):
        """Start from the rest shape ``rest_nodes`` (nv, 3), with every theta = 0.

        Sets the rest edge and Voronoi lengths and ``kappaBar`` from it, and the
        reference frame by parallel transport along the rod, seeded with the
        left gripper's yaw reference.  The reference twist is then zero.
        """
        from rodframes import gripper_director, space_parallel, tangents
        pos = np.asarray(rest_nodes, dtype=float).reshape(-1, 3).copy()
        if pos.shape[0] != self.nv:
            raise ValueError(f"reset_frame: {pos.shape[0]} nodes, expected {self.nv}")

        self.refLen = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        self.voronoiRefLen = np.empty(self.nv)
        self.voronoiRefLen[0] = 0.5 * self.refLen[0]
        self.voronoiRefLen[-1] = 0.5 * self.refLen[-1]
        self.voronoiRefLen[1:-1] = 0.5 * (self.refLen[:-1] + self.refLen[1:])

        a1, a2 = space_parallel(gripper_director(tangents(pos)[0]), pos)
        # theta = 0, so the material frame is the reference frame.
        self.kappaBar = np.zeros((self.nv, 2))
        for c in range(1, self.ne):
            self.kappaBar[c] = _curvature(pos[c - 1], pos[c], pos[c + 1],
                                          a1[c - 1], a2[c - 1], a1[c], a2[c])
        self.twistBar = np.zeros(self.nv)

        self.q_ref = pos
        self.a1_ref = a1
        self.refTwist_ref = np.zeros(self.nv)
        # The rest shape has no gripper angles: its yaw directors are those of
        # its end tangents, which the angles would give for |phi| < pi/2.
        self._ends = {"left": (0, 0), "right": (1, self.ne - 1)}
        self.alpha_ref = np.zeros(2)
        self.alpha_ref = self._end_alphas(pos, a1, None)

    def _end_alphas(self, pos, a1, directors):
        """Lifted angle from ``a1`` to the yaw director at both end edges."""
        from rodframes import gripper_director, signed_angle, tangents
        t = tangents(pos)
        out = np.empty(2)
        for end, (k, edge) in self._ends.items():
            g = gripper_director(t[edge]) if directors is None else directors[k]
            out[k] = self._lift(k, signed_angle(a1[edge], g, t[edge]))
        return out

    def _lift(self, k, alpha):
        """``alpha`` moved by a multiple of 2 pi to the branch nearest ``alpha_ref[k]``."""
        ref = self.alpha_ref[k]
        return float(alpha) + 2.0 * np.pi * round((ref - float(alpha)) / (2.0 * np.pi))

    def boundary_theta(self, end, t_end, g_end, yaw):
        """The clamped material angle of end ``end`` ("left" or "right").

        ``yaw`` plus the angle from the end edge's ``a1``, carried in time to
        the tangent ``t_end``, to the gripper's yaw director ``g_end`` (the
        caller computes it from the gripper's angles), lifted to the branch
        nearest the accepted state's.
        """
        from rodframes import parallel_transport, signed_angle
        if self.q_ref is None:
            raise RuntimeError("DERElasticEnergy3DTwist: call reset_frame(rest_nodes) first")
        k, edge = self._ends[end]
        t_ref = self.q_ref[edge + 1] - self.q_ref[edge]
        t_ref = t_ref / np.linalg.norm(t_ref)
        t = np.asarray(t_end, dtype=float)
        t = t / np.linalg.norm(t)
        # The same operations as rodframes.time_parallel, for one edge.
        u = parallel_transport(self.a1_ref[edge], t_ref, t)
        u = u - np.dot(u, t) * t
        u = u / np.linalg.norm(u)
        return float(yaw) + self._lift(k, signed_angle(u, g_end, t))

    def frames(self, q):
        """``(a1, a2, refTwist, m1, m2)`` at ``q``, carried from the accepted state."""
        from rodframes import time_parallel, reference_twist, material_directors, tangents
        if self.q_ref is None:
            raise RuntimeError("DERElasticEnergy3DTwist: call reset_frame(rest_nodes) first")
        pos, theta = self.split(q)
        a1, a2 = time_parallel(self.a1_ref, self.q_ref, pos)
        ref = reference_twist(a1, tangents(pos), self.refTwist_ref)
        m1, m2 = material_directors(a1, a2, theta)
        return a1, a2, ref, m1, m2

    def commit(self, q, directors=None):
        """Make ``q`` the accepted state the frames are carried from.

        ``directors`` = ``(g_left, g_right)``, the grippers' yaw directors at
        ``q``, as :meth:`boundary_theta` was given them; the environment passes
        the ones its control's angles give.  None (no gripper angles at hand):
        :func:`rodframes.gripper_director` of the end tangents, which is the
        same for ``|phi| < pi/2``.
        """
        a1, _, ref, _, _ = self.frames(q)
        pos = self.split(q)[0].copy()
        self.alpha_ref = self._end_alphas(pos, a1, directors)
        self.q_ref = pos
        self.a1_ref = a1
        self.refTwist_ref = ref

    def get_frame_state(self):
        return {"q_ref": self.q_ref.copy(), "a1_ref": self.a1_ref.copy(),
                "refTwist_ref": self.refTwist_ref.copy(),
                "alpha_ref": self.alpha_ref.copy()}

    def set_frame_state(self, state):
        self.q_ref = np.array(state["q_ref"], dtype=float)
        self.a1_ref = np.array(state["a1_ref"], dtype=float)
        self.refTwist_ref = np.array(state["refTwist_ref"], dtype=float)
        self.alpha_ref = np.array(state["alpha_ref"], dtype=float)

    # ---------- diagnostics ----------

    def total_twist(self, q):
        """The rod's total twist, the sum of the integrated twists, in radians."""
        _, theta = self.split(q)
        ref = self.frames(q)[2]
        return float(theta[-1] - theta[0] + np.sum(ref[1:-1] - self.twistBar[1:-1]))

    # ---------- RodEnergy interface ----------

    def energy_components(self, q):
        """Return the elastic potential split into stretch, bend and twist (J)."""
        _, stretch, bend, twist = self._elastic_energies(q)
        return {"stretch": float(stretch), "bend": float(bend), "twist": float(twist)}

    def _elastic_energies(self, q):
        pos, theta = self.split(q)
        _, _, ref, m1, m2 = self.frames(q)
        edges = np.diff(pos, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        t = edges / lengths[:, None]
        stretch_terms = 0.5 * self.EA * self.refLen * (lengths / self.refLen - 1.0)**2
        stretch = np.cumsum(stretch_terms)[-1]
        kb = 2.0 * _cross_stencils(t[:-1], t[1:]) / (1.0 + _dot_stencils(t[:-1], t[1:]))[:, None]
        curvature = np.column_stack((
            0.5 * _dot_stencils(kb, m2[:-1] + m2[1:]),
            -0.5 * _dot_stencils(kb, m1[:-1] + m1[1:]),
        ))
        dk = curvature - self.kappaBar[1:-1]
        length = self.voronoiRefLen[1:-1]
        bend = 0.5 * self.EI / length * _dot_stencils(dk, dk)
        tau = np.diff(theta) + ref[1:-1] - self.twistBar[1:-1]
        twist = 0.5 * self.GJ / length * tau**2
        # Energy descent compares the potential at the precision floor.
        # Retain the original sequential, interleaved addition order.
        terms = np.column_stack((bend, twist)).ravel()
        total = np.cumsum(np.r_[stretch, terms])[-1]
        return total, stretch, bend.sum(), twist.sum()

    def energy(self, q):
        return float(self._elastic_energies(q)[0])

    def _assemble(self, q, need_hess):
        """``(dE/dq, d2E/dq2 or None)``, assembled stencil by stencil as in 263F."""
        pos, theta = self.split(q)
        _, _, ref, m1, m2 = self.frames(q)
        nd = self.n_dof
        g = np.zeros(nd)
        H = np.zeros((nd, nd)) if need_hess else None

        edges = self._idx_s
        joints = self._idx_bt
        dFs, dJs = _stretch_grad_hess(pos[:-1], pos[1:], self.refLen, self.EA, need_hess)
        length = self.voronoiRefLen[1:-1]
        dFb, dJb = _bend_grad_hess(pos[:-2], pos[1:-1], pos[2:],
                                  m1[:-1], m2[:-1], m1[1:], m2[1:],
                                  self.kappaBar[1:-1], length, self.EI, self.EI, need_hess)
        dFt, dJt = _twist_grad_hess(pos[:-2], pos[1:-1], pos[2:],
                                   theta[:-1], theta[1:], ref[1:-1], self.twistBar[1:-1],
                                   length, self.GJ, need_hess)
        np.add.at(g, edges, dFs)
        np.add.at(g, joints, dFb + dFt)
        if need_hess:
            np.add.at(H, (edges[:, :, None], edges[:, None, :]), dJs)
            np.add.at(H, (joints[:, :, None], joints[:, None, :]), dJb + dJt)
        return g, H

    def gradient(self, q):
        return self._assemble(q, need_hess=False)[0]

    def hessian(self, q):
        return self._assemble(q, need_hess=True)[1]

    def force_and_jacobian(self, q):
        g, H = self._assemble(q, need_hess=True)
        return -g, -H

    @property
    def stiffness_scale(self):
        return self.EI


############################
# Factory
############################

def build_energy(energy_cfg, *, EI: float, EA: float, deltaL: float, nv: int,
                 poisson: float = 0.3) -> RodEnergy:
    """Build the energy model selected by the ``energy:`` block of the config.

    ``energy_cfg`` may be None or a dict like::

        energy:
          custom: false          # false -> the built-in model for this rod
          type: null             # only consulted when custom is true;
                                 # null means "the built-in one"
          params: {}             # extra kwargs forwarded to the subclass

    The built-in model is ``der3d_twist`` (the rod is 3D and always carries
    torsion); ``type`` does not change that.

    With ``custom: false`` (the default) ``type`` is never read at all, so
    leaving it ``null`` is honest: naming a model there would suggest it is in
    use when it is not.  With ``custom: true`` it selects a registered class,
    ``null`` still meaning the built-in default, and the choice is checked
    against torsion, which the environment's frame state needs, so a
    mismatched model is rejected rather than
    silently misused.
    """
    cfg = dict(energy_cfg or {})
    default_cls, default_name = DERElasticEnergy3DTwist, "der3d_twist"

    if not cfg.get("custom", False):
        return default_cls(EI=EI, EA=EA, deltaL=deltaL, nv=nv,
                           poisson=poisson)

    # `or` rather than a dict default: an explicit `type: null` should mean
    # "the built-in default", not None.
    type_name = cfg.get("type") or default_name
    if type_name not in ENERGY_REGISTRY:
        raise KeyError(
            f"Unknown energy type {type_name!r}. "
            f"Registered: {sorted(ENERGY_REGISTRY)}. "
            f"Use @register_energy('{type_name}') on your subclass."
        )

    cls = ENERGY_REGISTRY[type_name]
    if not getattr(cls, "has_twist", False):
        raise ValueError(
            f"energy.type={type_name!r} carries no torsion, but the rod always does "
            f"(the environment's frame state needs it). Twist-capable: "
            f"{sorted(k for k, v in ENERGY_REGISTRY.items() if getattr(v, 'has_twist', False))}."
        )

    params = dict(cfg.get("params") or {})
    return cls(EI=EI, EA=EA, deltaL=deltaL, nv=nv, poisson=poisson, **params)
