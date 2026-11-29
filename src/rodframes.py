# -*- coding: utf-8 -*-
"""Reference and material frames of the 3D rod with torsion.

The frames follow the Discrete Elastic Rods implementation of MAE 263F
(github.com/StructuresComp/mae-263F, ``src/der/der_functions.py``), i.e. the
time-parallel reference frames of Bergou et al., *Discrete Viscous Threads*:

* **Reference frame.**  Every edge ``i`` carries its own adapted frame
  ``(a1^i, a2^i, t^i)``.  At reset it is built by parallel transport *along the
  rod* (:func:`space_parallel`), seeded on the first edge with the gripper's
  yaw reference :func:`gripper_director`.  After that it is carried *in time*:
  when the centreline moves from the last accepted state to a new one, each
  edge's ``a1`` is parallel transported from its old tangent to its new one
  (:func:`time_parallel`).  The frame is therefore state, owned by the energy
  (``energy.DERElasticEnergy3DTwist``), which keeps the accepted state and
  rebuilds the frame from it at every evaluation.
* **Reference twist.**  Neighbouring reference frames are not parallel
  transports of each other any more; the mismatch at interior node ``i`` is
  the reference twist ``refTwist_i`` (:func:`reference_twist`), added to the
  local twist ``theta^i - theta^{i-1}``.  It is resolved against the previous
  value so it is continuous across +-pi.
* **Material frame.**  Edge ``i``'s material frame is its reference frame
  rotated by the edge's own angle ``theta^i`` about the tangent
  (:func:`material_directors`).  The angles are degrees of freedom, one per
  edge, behind the positions in ``q``.

Where the gripper's yaw is measured from
----------------------------------------
A yaw command is an angle of the wrist, measured from a frame that depends on
the gripper's own orientation: :func:`gripper_director` is that reference
direction for an end tangent, the horizontal unit vector perpendicular to it,
``n(t) = normalize(e_z x t) = (-sin th, cos th, 0)`` (``+y`` for the straight
rest pose).  With the gripper frame ``R = Rz(th) Ry(-ph) Rx(yaw) = [t m1 m2]``
it is ``m1 = R e_y`` at ``yaw = 0`` (the paper's convention), and
``m2 = t x m1``.  It seeds the reference frame at reset, so ``theta^0 = yaw``
there.
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-12

#: Axis the gripper's yaw reference is built from; also the chart axis of the
#: (azimuth, elevation) control angles, and so singular for an end edge along
#: it.  z-up, matching SimulatorEnv_3D's gravity convention.
_UP = np.array([0.0, 0.0, 1.0])


# --------------------------------------------------------------- primitives

def _cross3(a, b):
    """``np.cross`` of two 3-vectors, written out.

    The same products in the same order as numpy's, so the same bits, without
    numpy's axis handling -- which made ``np.cross`` about half the cost of a
    rollout (it is called per node and per Newton iteration).  1-D 3-vectors
    only; batched callers keep ``np.cross``.
    """
    a0, a1, a2 = float(a[0]), float(a[1]), float(a[2])
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


def hat(v):
    """Skew-symmetric matrix with ``hat(v) @ w == cross(v, w)``."""
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


def parallel_transport(u, t_from, t_to):
    """Carry ``u`` from the frame adapted to ``t_from`` onto ``t_to``.

    This is the rotation about ``t_from x t_to`` taking one tangent to the
    other; it is the unique rotation doing so that adds no twist about the
    tangent, which is what makes the Bishop frame twist-free.
    """
    b = _cross3(t_from, t_to)
    nb = np.linalg.norm(b)
    if nb < _EPS:                      # tangents (anti)parallel: nothing to do
        return np.asarray(u, dtype=float).copy()
    b = b / nb
    # Re-orthogonalize against both tangents; cheap insurance against drift.
    b = b - np.dot(b, t_from) * t_from
    b = b / max(np.linalg.norm(b), _EPS)
    b = b - np.dot(b, t_to) * t_to
    b = b / max(np.linalg.norm(b), _EPS)
    n_from = _cross3(t_from, b)
    n_to = _cross3(t_to, b)
    return np.dot(u, t_from) * t_to + np.dot(u, n_from) * n_to + np.dot(u, b) * b


def signed_angle(u, v, n):
    """Angle from ``u`` to ``v``, signed by the reference normal ``n``."""
    w = _cross3(u, v)
    angle = np.arctan2(np.linalg.norm(w), float(np.dot(u, v)))
    return -angle if float(np.dot(n, w)) < 0.0 else angle


def tangents(pos):
    """Unit tangents of every edge of the polyline ``pos`` of shape (nv, 3)."""
    e = pos[1:] - pos[:-1]
    n = np.linalg.norm(e, axis=1)
    return e / np.maximum(n, _EPS)[:, None]


# ------------------------------------------------- the gripper's yaw reference

def gripper_director(t):
    """Unit vector perpendicular to ``t``, the zero of that end's yaw (``m1`` at yaw 0).

    ``normalize(z x t)``: the horizontal direction perpendicular to the
    tangent, ``(-sin th, cos th, 0)`` for azimuth ``th``; for the straight rest
    pose (``t = +x``) it is ``+y``.  Equal to ``gripper_rotation(th, ph) e_y``
    for ``|ph| < pi/2``.  Singular for a vertical tangent, where the control's
    own elevation angle is singular too.
    """
    t = np.asarray(t, dtype=float)
    a = _cross3(_UP, t)
    na = np.linalg.norm(a)
    if na < _EPS:
        raise ValueError("gripper_director: tangent is vertical, the yaw "
                         "reference (and the control's elevation angle) is "
                         "singular there")
    return a / na


def gripper_rotation(theta, phi, yaw=0.0):
    """The gripper's orientation ``R = Rz(theta) Ry(-phi) Rx(yaw) = [t m1 m2]``, shape (3, 3).

    ``R e_x`` is the end tangent (azimuth ``theta``, elevation ``phi``), ``R e_y``
    the material director ``m1`` the gripper holds, and ``R e_z = t x m1``.  At
    ``yaw = 0``, ``R e_y`` equals :func:`gripper_director` of the tangent
    whenever ``|phi| < pi/2``; unlike that function of the tangent alone, it is
    smooth in the angles at a vertical tangent too.
    """
    ct, st = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(phi), np.sin(phi)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cy, -sy], [0.0, sy, cy]])
    return Rz @ Ry @ Rx


# ------------------------------------------------------- the reference frame

def rotate_axis_angle(v, z, theta):
    """``v`` rotated by ``theta`` about the unit axis ``z`` (Rodrigues)."""
    if theta == 0:
        return v
    c, s = np.cos(theta), np.sin(theta)
    return c * v + s * _cross3(z, v) + float(np.dot(z, v)) * (1.0 - c) * z


def space_parallel(a1_first, pos):
    """``(a1, a2)`` of every edge, by parallel transport along the rod.

    ``a1`` on the first edge is ``a1_first``; every later edge gets the
    previous one transported across the node between them.  Used once, at
    reset, to start the reference frame.
    """
    t = tangents(np.asarray(pos, dtype=float))
    a1 = np.empty_like(t)
    a2 = np.empty_like(t)
    u = np.asarray(a1_first, dtype=float)
    a1[0] = u
    a2[0] = _cross3(t[0], u)
    for c in range(1, len(t)):
        u = parallel_transport(u, t[c - 1], t[c])
        u = u - np.dot(u, t[c]) * t[c]
        u = u / np.linalg.norm(u)
        a1[c] = u
        a2[c] = _cross3(t[c], u)
    return a1, a2


def time_parallel(a1_old, pos_old, pos):
    """``(a1, a2)`` carried in time from the centreline ``pos_old`` to ``pos``.

    Each edge's ``a1`` is parallel transported from that edge's old tangent to
    its new one -- no information passes between edges.
    """
    t_old = tangents(np.asarray(pos_old, dtype=float))
    t = tangents(np.asarray(pos, dtype=float))
    a1 = _parallel_transport_batch(a1_old, t_old, t)
    a1 -= _dot_batch(a1, t) * t
    a1 /= np.linalg.norm(a1, axis=1, keepdims=True)
    return a1, np.cross(t, a1)


def _dot_batch(a, b):
    return np.sum(a * b, axis=1, keepdims=True)


def _parallel_transport_batch(u, t_from, t_to):
    b = np.cross(t_from, t_to)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    b /= np.maximum(nb, _EPS)
    b -= _dot_batch(b, t_from) * t_from
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), _EPS)
    b -= _dot_batch(b, t_to) * t_to
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), _EPS)
    n_from, n_to = np.cross(t_from, b), np.cross(t_to, b)
    transported = _dot_batch(u, t_from) * t_to + _dot_batch(u, n_from) * n_to + _dot_batch(u, b) * b
    return np.where(nb < _EPS, u, transported)


def reference_twist(a1, t, guess):
    """Reference twist at every node, shape ``(nv,)``; the end entries are 0.

    At interior node ``c`` it is the angle from ``a1^{c-1}`` transported across
    the node to ``a1^c``, about ``t^c``, resolved on the 2 pi branch nearest
    ``guess[c]``.  Returns a new array: ``guess`` is left untouched.
    """
    ref = np.array(guess, dtype=float, copy=True)
    axis = t[1:]
    ut = _parallel_transport_batch(a1[:-1], t[:-1], axis)
    angle = ref[1:-1, None]
    c, s = np.cos(angle), np.sin(angle)
    ut = c * ut + s * np.cross(axis, ut) + _dot_batch(axis, ut) * (1.0 - c) * axis
    cross = np.cross(ut, a1[1:])
    correction = np.arctan2(np.linalg.norm(cross, axis=1), _dot_batch(ut, a1[1:])[:, 0])
    ref[1:-1] += np.where(_dot_batch(axis, cross)[:, 0] < 0.0, -correction, correction)
    return ref


def material_directors(a1, a2, theta):
    """``(m1, m2)``: the reference frame rotated by ``theta`` about each tangent."""
    c = np.cos(theta)[:, None]
    s = np.sin(theta)[:, None]
    return c * a1 + s * a2, -s * a1 + c * a2
