# -*- coding: utf-8 -*-
"""Regular targets: the designed result fitted by a regular curve (paper Appendix C).

A target is built in two steps (scripts/train_shape.py / train_path.py
``targets``): a designed gripper motion is rolled out, and its result -- the
final rod shape (task S) or the mid node's trajectory (task P) -- is fitted by
a regular curve, which becomes the target.  ``e_fit``, the RMS residual of the
fit in the task's own metric (free nodes for S, steps k = 1..M for P), is
therefore the task error of the designed motion against the regular target:
an upper bound of the error a trajectory can reach on that branch.

Shapes (S): the curve is sampled at equal arc length, one sample per node
(node i at arc length i h from the curve's start, h fitted)::

    arc       one circular arc (C shape)
    s_curve   two tangent-continuous circular arcs of opposite curvature in one
              plane (S shape)

Paths (P): the curve is traversed at constant speed in lambda (row k-1 is
``p(lambda_k)``, ``lambda_k = k / M``)::

    line      p_k = a + lambda_k d
    arc       p_k = c + R (cos(phi_0 + phi_1 lambda_k) e_1 + sin(...) e_2)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SHAPE_KINDS = ("arc", "s_curve")
PATH_KINDS = ("line", "arc")


def _frame(rotvec):
    R = Rotation.from_rotvec(rotvec).as_matrix()
    return R[:, 0], R[:, 1], R[:, 2]


def _rotvec(e1, e2):
    e1 = e1 / np.linalg.norm(e1)
    e2 = e2 - (e2 @ e1) * e1
    e2 /= np.linalg.norm(e2)
    return Rotation.from_matrix(np.column_stack([e1, e2, np.cross(e1, e2)])).as_rotvec()


def _circumcircle(a, b, c):
    """Centre, radius, in-plane basis (e1 towards ``a``) and the angle of ``c`` of the circle through three points."""
    ab, ac = b - a, c - a
    w = np.cross(ab, ac)
    cen = a + (np.cross(w, ab) * (ac @ ac) + np.cross(ac, w) * (ab @ ab)) / (2.0 * (w @ w))
    R = float(np.linalg.norm(a - cen))
    e1 = (a - cen) / R
    e2 = np.cross(w / np.linalg.norm(w), e1)
    ang = float(np.arctan2((c - cen) @ e2, (c - cen) @ e1)) % (2 * np.pi)
    return cen, R, e1, e2, ang


# ------------------------------------------------------------------ shapes

def arc_nodes(p, n):
    """``n`` points of the arc ``p = (c[3], rotvec[3], R, phi0, dphi)``, node i at phi0 + i dphi."""
    e1, e2, _ = _frame(p[3:6])
    ang = p[7] + p[8] * np.arange(n)
    return p[0:3] + p[6] * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)


def s_curve_nodes(p, n):
    """``n`` points of the S curve ``p = (p0[3], rotvec[3], k1, k2, s_split, h)``.

    From ``p0`` along the in-plane tangent ``e1`` with curvature ``k1`` (towards
    ``e2``) up to arc length ``s_split``, then ``k2``; node i at arc length i h.
    """
    e1, e2, _ = _frame(p[3:6])
    k1, k2, ss, h = p[6], p[7], p[8], p[9]
    s = h * np.arange(n)

    def piece(s, k, th0):
        if abs(k) < 1e-9:
            return s * np.cos(th0), s * np.sin(th0)
        return (np.sin(th0 + k * s) - np.sin(th0)) / k, (np.cos(th0) - np.cos(th0 + k * s)) / k

    a1 = np.minimum(s, ss)
    u1, v1 = piece(a1, k1, 0.0)
    u2, v2 = piece(np.maximum(s - ss, 0.0), k2, k1 * ss)
    u, v = u1 + u2, v1 + v2
    return p[0:3] + u[:, None] * e1 + v[:, None] * e2


def _fit(model, X, nodes, starts):
    best = None
    for p0 in starts:
        r = least_squares(lambda p: (model(p, len(X))[nodes] - X[nodes]).ravel(), p0, x_scale="jac",
                          max_nfev=20000)
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def fit_shape(kind, X, nodes):
    """Fit the regular shape ``kind`` to the node positions ``X`` (n, 3) on ``nodes``.

    Returns ``dict(target (n, 3), params, e_fit, e_max)``: the curve's samples
    at every node (the clamped ones included), and the residual's RMS / max over
    ``nodes``.
    """
    X = np.asarray(X, dtype=float)
    n = len(X)
    nodes = np.asarray(nodes)
    h0 = float(np.mean(np.linalg.norm(np.diff(X, axis=0), axis=1)))
    if kind == "arc":
        cen, R, e1, e2, ang = _circumcircle(X[0], X[n // 2], X[-1])
        p0 = np.concatenate([cen, _rotvec(e1, e2), [R, 0.0, ang / (n - 1)]])
        p = _fit(arc_nodes, X, nodes, [p0])
        target = arc_nodes(p, n)
    elif kind == "s_curve":
        t0 = X[1] - X[0]
        _, _, Vt = np.linalg.svd(X - X.mean(0))
        nrm = Vt[2]
        e2 = np.cross(nrm, t0)
        e2 /= np.linalg.norm(e2)
        L = h0 * (n - 1)
        # signed curvature of each half from the turning of the tangent
        T = np.diff(X, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        ang = np.unwrap(np.arctan2(T @ e2, T @ (t0 / np.linalg.norm(t0))))
        half = len(ang) // 2
        k1 = (ang[half] - ang[0]) / (0.5 * L)
        k2 = (ang[-1] - ang[half]) / (0.5 * L)
        starts = [np.concatenate([X[0], _rotvec(t0, e2), [k1, k2, f * L, h0]]) for f in (0.3, 0.5, 0.7)]
        p = _fit(s_curve_nodes, X, nodes, starts)
        target = s_curve_nodes(p, n)
    else:
        raise ValueError(f"regular shape must be one of {SHAPE_KINDS}, got {kind!r}")
    e = np.linalg.norm(target[nodes] - X[nodes], axis=1)
    return {"target": target, "params": p.tolist(), "e_fit": float(np.sqrt(np.mean(e ** 2))),
            "e_max": float(e.max())}


# ------------------------------------------------------------------ paths

def arc_path(p, lam):
    """``p = (c[3], rotvec[3], R, phi0, phi1)`` at the parameters ``lam``."""
    e1, e2, _ = _frame(p[3:6])
    ang = p[7] + p[8] * np.asarray(lam)
    return p[0:3] + p[6] * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)


def fit_path(kind, P):
    """Fit the regular path ``kind`` to the rows ``P`` (M, 3), row k-1 at ``lambda_k = k / M``.

    Returns ``dict(ref (M, 3), params, e_fit, e_max)``; ``e_fit`` is the RMS over
    the M rows -- the tracking RMS of ``P`` against ``ref``.
    """
    P = np.asarray(P, dtype=float)
    M = len(P)
    lam = np.arange(1, M + 1) / M
    if kind == "line":
        A = np.column_stack([np.ones(M), lam])
        coef, *_ = np.linalg.lstsq(A, P, rcond=None)
        ref = A @ coef
        params = {"a": coef[0].tolist(), "d": coef[1].tolist()}
    elif kind == "arc":
        cen, R, e1, e2, ang = _circumcircle(P[0], P[M // 2], P[-1])
        if ang > np.pi:                          # go the short way from P[0] to P[-1]
            e2, ang = -e2, 2 * np.pi - ang
        lam0, lam1 = lam[0], lam[-1]
        phi1 = ang / (lam1 - lam0)
        p0 = np.concatenate([cen, _rotvec(e1, e2), [R, -phi1 * lam0, phi1]])
        r = least_squares(lambda p: (arc_path(p, lam) - P).ravel(), p0, x_scale="jac", max_nfev=20000)
        ref = arc_path(r.x, lam)
        params = r.x.tolist()
    else:
        raise ValueError(f"regular path must be one of {PATH_KINDS}, got {kind!r}")
    e = np.linalg.norm(ref - P, axis=1)
    return {"ref": ref, "params": params, "e_fit": float(np.sqrt(np.mean(e ** 2))), "e_max": float(e.max())}


# ------------------------------------------------------------------ strain

def bend_strain(X, r):
    """Bending strain ``r |kappa_i|`` at the interior nodes of ``X`` (n, 3): (n - 2,).

    ``kappa_i = |kb_i| / l_i`` with the discrete curvature binormal
    ``kb_i = 2 t_{i-1} x t_i / (1 + t_{i-1} . t_i)`` and the Voronoi length
    ``l_i = (|e_{i-1}| + |e_i|) / 2`` (Bergou et al.).
    """
    e = np.diff(np.asarray(X, dtype=float), axis=0)
    l = np.linalg.norm(e, axis=1)
    t = e / l[:, None]
    kb = 2.0 * np.cross(t[:-1], t[1:]) / (1.0 + np.sum(t[:-1] * t[1:], axis=1))[:, None]
    return r * np.linalg.norm(kb, axis=1) / (0.5 * (l[:-1] + l[1:]))


def strain_history(positions, r):
    """Per step: the largest bending strain and its node, over a sequence of node arrays.

    Returns ``dict(per_step (M,), node (M,), max, step, at_node)``.
    """
    S = np.array([bend_strain(X, r) for X in positions])
    per = S.max(axis=1)
    node = S.argmax(axis=1) + 1
    k = int(per.argmax())
    return {"per_step": per, "node": node, "max": float(per[k]), "step": k, "at_node": int(node[k])}
