# -*- coding: utf-8 -*-
"""Task P (path tracking): reference paths and the one-step reference tracker.

Reference path.  The mid node follows ``p(lambda)``, anchored at its position
``m0`` in the initial equilibrium; step ``k`` (k = 1..M, ``lambda_k = k/M``)
targets ``p(lambda_k)``.  ``reference_path`` returns the rows ``p(lambda_1)``
.. ``p(lambda_M)`` (shape (M, 3)), the same targets as
env_factory.make_target_trajectory(``sine_xz``).

Reference tracker.  A one-step horizon with the exact per-step sensitivity
(paper Sec. VII-A, "Greedy"): at the equilibrium of step k-1 the implicit
function theorem gives the mid node's sensitivity to the gripper pose,
``G = dx_mid/du`` (3 x n_u, greedy_control.shape_sensitivity, the same
single-step sensitivity the adjoint uses), and the increment is the damped
least-squares (Levenberg-Marquardt) step towards ``p(lambda_k)``::

    du = W G_W^T (G_W G_W^T + (mu s_max)^2 I)^{-1} e,   G_W = G W,
    W = diag(1, 1, 1, 1/a, 1/a, 1/a)        (a = angle_scale [m per rad])

bounded by the step cap (the inf-norm of ``du / W``, i.e. metres, with
angles counted as ``a`` metres per radian; the designed motion uses
``max_step``, the greedy baseline the largest step of our solutions).  Each
trial length ``alpha * du`` is a real quasi-static step from the previous
equilibrium; a trial that fails (Newton, unstable, model error), leaves the
workspace, puts the active clamp edge into a peg's keepout
(``env.gripper_keepout``, the replay's rule), passes through a peg, or -- the
task's rule -- is flagged as a snap-through, is rejected.  The trial with the lowest error at step k is
kept; if none is admissible, or none is better than holding the pose, the
pose is held.  Exactly M steps are taken, so the result is a command
sequence of the horizon (M, n_u), which replays to the same states.

It serves twice: ``designed=True`` (cap ``max_step``) gives the designed
motion that shows the path is reachable -- the common initialization is a
perturbation of it, as the designed motion of a shape target in S -- and,
with the cap of our solutions, the greedy baseline.  ``dofs`` restricts it to
some pose components (the planar scenes: x, z, phi), and ``max_stretch`` /
``max_out_of_plane`` reject a trial that stretches the rod or leaves its
plane (the rod would otherwise be lengthened to reach an unreachable point).

Feedforward + feedback (``build: ffb``, :func:`ffb_track`): the designed
motion is a given gripper path (:func:`gripper_path`) plus, per step, the
same damped least-squares correction of the mid node's predicted error,
kept from step to step.
"""
from __future__ import annotations

import time

import numpy as np

from contact import gripper_keepout
from greedy_control import shape_sensitivity

PATH_KINDS = ("sine_xz", "line", "arc")
ARC_TIMINGS = ("const", "dwell_minjerk")
#: The gripper's pose components, in the order of its controls.
POSE_NAMES = ("x", "y", "z", "theta", "phi", "yaw")


def min_jerk(t):
    """``10 t^3 - 15 t^4 + 6 t^5`` on t clipped to [0, 1]."""
    t = np.clip(t, 0.0, 1.0)
    return t ** 3 * (10.0 - 15.0 * t + 6.0 * t * t)


def arc_progress(spec, lam):
    """The share ``s(lambda)`` of the sweep of an arc about ``center`` (``timing``)."""
    timing = spec.get("timing", "const")
    if timing == "const":
        return lam
    if timing == "dwell_minjerk":
        la, lb = (float(v) for v in spec["dwell"])
        if not 0.0 <= la < lb <= 1.0:
            raise ValueError(f"dwell must be 0 <= la < lb <= 1, got {spec['dwell']}")
        return min_jerk((lam - la) / (lb - la))
    raise ValueError(f"arc timing must be one of {ARC_TIMINGS}, got {timing!r}")


def reference_path(spec, m0, M):
    """Rows ``p(lambda_k)``, k = 1..M, of the path ``spec`` anchored at ``m0``: (M, 3).

    ``kind: sine_xz``: ``m0 + (dx t, dy t, amp sin(2 pi periods t))``;
    ``kind: line``:    ``m0 + t (end - m0)`` (``end`` absolute, or ``d`` an offset);
    ``kind: arc``:     the circular arc from ``m0`` to ``m0 + chord`` whose midpoint lies
    ``sagitta`` off the chord's midpoint along ``bulge`` (made perpendicular to the
    chord), at constant speed in t;
    ``kind: arc`` with ``center: [cx, cz]``: the arc about that center in the x-z
    plane through ``m0`` (``R = |m0 - center|``), its angle ``atan2(z - cz, x - cx)``
    swept by ``sweep_deg`` (positive from +x towards +z) as ``s(t)``
    (:func:`arc_progress`: ``timing: const`` or ``dwell_minjerk``).
    """
    kind = spec.get("kind", "sine_xz")
    m0 = np.asarray(m0, dtype=float).reshape(3)
    t = (np.arange(1, M + 1) / M)[:, None]
    if kind == "sine_xz":
        d = np.array([float(spec["dx"]), float(spec["dy"]), 0.0])
        P = m0 + t * d
        P[:, 2] += float(spec["amp"]) * np.sin(2 * np.pi * float(spec.get("periods", 0.5)) * t[:, 0])
        return P
    if kind == "line":
        end = np.asarray(spec["end"], float) if "end" in spec else m0 + np.asarray(spec["d"], float)
        return m0 + t * (end - m0)
    if kind == "arc" and "center" in spec:
        cx, cz = (float(v) for v in spec["center"])
        R = float(np.hypot(m0[0] - cx, m0[2] - cz))
        a = np.arctan2(m0[2] - cz, m0[0] - cx) + np.radians(float(spec["sweep_deg"])) * arc_progress(spec, t[:, 0])
        return np.column_stack([cx + R * np.cos(a), np.full(M, m0[1]), cz + R * np.sin(a)])
    if kind == "arc":
        c = np.asarray(spec["chord"], float)
        L = float(np.linalg.norm(c))
        e1 = c / L
        b = np.asarray(spec["bulge"], float)
        b = b - (b @ e1) * e1
        b /= np.linalg.norm(b)
        sag = float(spec["sagitta"])
        R = (0.25 * L * L + sag * sag) / (2.0 * sag)
        half = np.arcsin(0.5 * L / R) if sag <= R else np.pi - np.arcsin(0.5 * L / R)
        cen = m0 + 0.5 * c + (sag - R) * b
        ang = -half + 2.0 * half * t[:, 0]
        return cen + R * (np.sin(ang)[:, None] * e1 + np.cos(ang)[:, None] * b)
    raise ValueError(f"path kind must be one of {PATH_KINDS}, got {kind!r}")


def describe(spec):
    if "via" in spec:
        return f"mid-node path of a designed motion through {len(spec['via'])} via points"
    if spec.get("kind") == "arc" and "center" in spec:
        return (f"circular arc about {spec['center']} (x-z), sweep {spec['sweep_deg']} deg, "
                f"timing {spec.get('timing', 'const')}" + (f" {spec['dwell']}" if spec.get("dwell") else ""))
    if spec.get("kind") == "arc":
        return f"circular arc: chord {spec['chord']} m, sagitta {spec['sagitta']} m towards {spec['bulge']}"
    if spec.get("kind", "sine_xz") == "sine_xz":
        return (f"half sine: dx {spec['dx']:+.3f} m, dy {spec['dy']:+.3f} m, z amp {spec['amp']:.3f} m "
                f"({spec.get('periods', 0.5)} periods)")
    return f"straight line to {spec.get('end', spec.get('d'))}"


def mid_sensitivity(env, J, u, k_end, node):
    """``dx_node/du_gripper`` (3, n_u - k_end) at the equilibrium with Jacobian ``J``."""
    cols = np.arange(k_end, len(u))
    G = shape_sensitivity(env, J, u, cols)
    return G[3 * node:3 * node + 3]


def angle_schedule(spec, M):
    """Prescribed gripper angles over u0, (M, 3) for steps k = 1..M: ``lambda end + sin(pi lambda) bump``.

    ``spec = {end: [dtheta, dphi, dyaw], bump: [...]}`` (radians), as the
    common initialization's perturbation; for designed motions only.
    """
    lam = (np.arange(1, M + 1) / M)[:, None]
    end = np.asarray(spec.get("end", [0.0, 0.0, 0.0]), float)
    bump = np.asarray(spec.get("bump", [0.0, 0.0, 0.0]), float)
    return lam * end + np.sin(np.pi * lam) * bump


def dof_mask(dofs, k=6):
    """Boolean mask (k,) of the gripper components named in ``dofs`` (None: all)."""
    if dofs is None:
        return np.ones(k, dtype=bool)
    bad = [d for d in dofs if d not in POSE_NAMES]
    if bad:
        raise ValueError(f"unknown pose component(s) {bad}; use {POSE_NAMES}")
    return np.array([n in dofs for n in POSE_NAMES[:k]])


def state_violation(env, q, max_stretch=None, max_out_of_plane=None):
    """``"stretch"`` or ``"out_of_plane"`` when the state ``q`` exceeds that limit, else None."""
    if max_stretch is None and max_out_of_plane is None:
        return None
    from traj_opt import edge_stretch
    X = env.positions(q)
    if max_stretch is not None and edge_stretch(X, env.deltaL) > max_stretch:
        return "stretch"
    if max_out_of_plane is not None and np.abs(X[:, 1]).max() > max_out_of_plane:
        return "out_of_plane"
    return None


def track_reference(env, checkpoint, u0, ref, node, *, cap, damping=0.03, angle_scale=0.2,
                    alphas=(1.0, 0.5, 0.25), ws_bounds=None, reject_snap=True, pegs=(),
                    log=None, log_every=25, angles=None, dofs=None, max_stretch=None,
                    max_out_of_plane=None):
    """Follow ``ref`` (M, 3) with the mid node ``node``, one quasi-static step per row.

    ``angles`` (M, 3), only for designed motions: the gripper's angles over u0
    are prescribed per step (:func:`angle_schedule`) and the tracker moves the
    position alone, its target corrected by the angles' predicted effect --
    the redundant pose freedom the path does not fix is used as the design
    says.  None (the greedy baseline): all six pose components are tracked,
    or those named in ``dofs`` (the others' columns of G are zeroed).
    ``max_stretch`` / ``max_out_of_plane``: a trial (or the hold) whose state
    exceeds either is rejected (:func:`state_violation`).
    ``cap``: bound on ``max |du / W|`` per step (see the module docstring).
    ``ws_bounds``: ``(lo, hi)`` of the gripper's controls, or None; a trial
    is clipped into the box (the clipped pose is what is executed).
    Returns a dict: ``U`` (M, n_u) commands, ``q_list``, per-step ``err``,
    ``alpha`` (0 = held), ``held``, ``rejected`` counts, ``ok`` (all M
    steps committed) and ``time``.  ``env`` is left in the final state.
    """
    t0 = time.time()
    u = np.asarray(u0, dtype=float).copy()
    k_end = len(u) // 2
    k = len(u) - k_end
    W = np.ones(k)
    W[3:] = 1.0 / float(angle_scale)
    env.set_state(checkpoint)
    J = env._last_J
    if J is None:
        raise RuntimeError("the checkpoint has no equilibrium Jacobian (settle the start first)")
    M = len(ref)
    U, q_list, err, alpha_used = [], [], [], []
    rej = {"newton": 0, "unstable": 0, "error": 0, "snap": 0, "tunnel": 0, "gripper_keepout": 0,
           "stretch": 0, "out_of_plane": 0, "workspace_clip": 0}
    free = dof_mask(dofs, k)
    held = 0
    q_prev = np.asarray(checkpoint["q"]).copy()
    ok = True
    for j in range(M):
        st = env.get_state()
        x = env.positions(q_prev)[node]
        e = np.asarray(ref[j], float) - x
        G = mid_sensitivity(env, J, u, k_end, node) * W[None, :]
        G[:, ~free] = 0.0
        base = u
        if angles is not None:
            # the angles are set by the schedule; the positions correct for their effect
            base = u.copy()
            base[k_end + 3:] = np.asarray(u0, float)[k_end + 3:] + angles[j]
            e = e - G[:, 3:] @ ((base - u)[k_end + 3:] / W[3:])
            G = G.copy()
            G[:, 3:] = 0.0
        smax = max(np.linalg.svd(G, compute_uv=False)[0], 1e-12)
        d = G.T @ np.linalg.solve(G @ G.T + (float(damping) * smax) ** 2 * np.eye(3), e)
        big = np.max(np.abs(d))
        if big > cap:
            d *= cap / big
        du = W * d
        best = None
        for a in alphas:
            env.set_state(st)
            un = base.copy()
            un[k_end:] += a * du
            if ws_bounds is not None:
                c = np.clip(un[k_end:], ws_bounds[0], ws_bounds[1])
                rej["workspace_clip"] += bool(np.any(c != un[k_end:]))
                un[k_end:] = c
            if gripper_keepout(env, un[None, :]) is not None:
                rej["gripper_keepout"] += 1
                continue
            try:
                _, _, info = env.step(un)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError):
                rej["error"] += 1
                continue
            if not info["converged"]:
                rej["newton"] += 1
                continue
            if info.get("stable") is False:
                rej["unstable"] += 1
                continue
            if reject_snap and info.get("snap"):
                rej["snap"] += 1
                continue
            if any(p.crossed(q_prev, info["q"]) for p in pegs):
                rej["tunnel"] += 1
                continue
            bad = state_violation(env, info["q"], max_stretch, max_out_of_plane)
            if bad:
                rej[bad] += 1
                continue
            ej = float(np.linalg.norm(env.positions(info["q"])[node] - ref[j]))
            if best is None or ej < best[0]:
                best = (ej, un, env.get_state(), info, a)
        # hold the pose when no trial is admissible or none beats holding
        env.set_state(st)
        try:
            _, _, hinfo = env.step(base.copy())
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError):
            hinfo = {"converged": False}
        h_ok = bool(hinfo.get("converged") and hinfo.get("stable") is not False
                    and not (reject_snap and hinfo.get("snap"))
                    and gripper_keepout(env, base[None, :]) is None
                    and state_violation(env, hinfo["q"], max_stretch, max_out_of_plane) is None)
        if h_ok:
            eh = float(np.linalg.norm(env.positions(hinfo["q"])[node] - ref[j]))
            if best is None or eh <= best[0]:
                best = (eh, base.copy(), env.get_state(), hinfo, 0.0)
        if best is None:
            ok = False
            env.set_state(st)
            if log:
                log(f"  tracker: no admissible step (not even holding) at step {j}")
            break
        ej, u, s_new, info, a = best
        env.set_state(s_new)
        held += a == 0.0
        J = info["J"]
        q_prev = np.asarray(info["q"]).copy()
        U.append(u.copy())
        q_list.append(q_prev)
        err.append(ej)
        alpha_used.append(a)
        if log and (j + 1) % log_every == 0:
            log(f"  step {j + 1:4d}/{M}  error {ej * 1e3:6.2f} mm  alpha {a:.2f}  "
                f"u {np.round(u[k_end:], 3)}  {time.time() - t0:.0f}s")
    err = np.asarray(err)
    return {"U": np.asarray(U), "q_list": q_list, "err": err, "alpha": np.asarray(alpha_used),
            "held": int(held), "rejected": rej, "ok": bool(ok and len(U) == M), "steps": len(U),
            "rms": float(np.sqrt(np.mean(err ** 2))) if len(err) else np.inf,
            "max": float(err.max()) if len(err) else np.inf, "time": time.time() - t0}


def gripper_path(points, M):
    """Rows k = 1..M of a gripper path through ``points`` (rows of pose components):
    the clamped cubic spline in the normalized chord length of the first two
    columns (the x-z positions), sampled uniformly in that parameter at k/M."""
    from scipy.interpolate import CubicSpline
    P = np.asarray(points, dtype=float)
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))])
    return CubicSpline(d / d[-1], P, bc_type="clamped")(np.arange(1, M + 1) / M)


def ffb_track(env, checkpoint, u0, ref, node, u_des, *, cap, damping=0.03, angle_scale=0.1,
              alphas=(1.0, 0.5, 0.25), ws_bounds=None, reject_snap=True, pegs=(), dofs=None,
              max_stretch=None, max_out_of_plane=None, log=None, log_every=25):
    """Feedforward ``u_des`` (M, n_u - k_end: the gripper's commands per step) plus feedback onto ``ref``.

    Step j starts from ``base = u_des[j] + c``, ``c`` the correction carried so
    far (the previous command minus its feedforward), clipped into ``ws_bounds``.
    The mid node's predicted error after the feedforward, ``e = p_j - x -
    G (base - u)``, gives the damped least-squares correction of
    :func:`track_reference` on the ``dofs`` columns, bounded by ``cap`` (inf-norm
    of ``du / W``), tried at the lengths ``alphas``.  A trial is rejected as in
    :func:`track_reference` (Newton, unstable, error, snap, peg crossing,
    gripper keepout, ``max_stretch``, ``max_out_of_plane``); the lowest error is
    kept.  With every trial rejected the step takes ``base`` itself
    (``held``); if that fails too, the motion stops (``ok`` False).  Returns
    the dict of :func:`track_reference`.
    """
    t0 = time.time()
    u = np.asarray(u0, dtype=float).copy()
    k_end = len(u) // 2
    k = len(u) - k_end
    W = np.ones(k)
    W[3:] = 1.0 / float(angle_scale)
    free = dof_mask(dofs, k)
    u_des = np.asarray(u_des, dtype=float)
    env.set_state(checkpoint)
    J = env._last_J
    if J is None:
        raise RuntimeError("the checkpoint has no equilibrium Jacobian (settle the start first)")
    M = len(ref)
    U, q_list, err, alpha_used = [], [], [], []
    rej = {"newton": 0, "unstable": 0, "error": 0, "snap": 0, "tunnel": 0, "gripper_keepout": 0,
           "stretch": 0, "out_of_plane": 0}
    held = 0
    q_prev = np.asarray(checkpoint["q"]).copy()
    ok = True

    def trial(un):
        """``(info, None)`` of an admissible step to ``un`` from the current state, or ``(None, reason)``."""
        if gripper_keepout(env, un[None, :]) is not None:
            return None, "gripper_keepout"
        try:
            _, _, info = env.step(un)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError):
            return None, "error"
        if not info["converged"]:
            return None, "newton"
        if info.get("stable") is False:
            return None, "unstable"
        if reject_snap and info.get("snap"):
            return None, "snap"
        if any(p.crossed(q_prev, info["q"]) for p in pegs):
            return None, "tunnel"
        bad = state_violation(env, info["q"], max_stretch, max_out_of_plane)
        return (None, bad) if bad else (info, None)

    for j in range(M):
        st = env.get_state()
        x = env.positions(q_prev)[node]
        G = mid_sensitivity(env, J, u, k_end, node) * W[None, :]
        G[:, ~free] = 0.0
        base = u.copy()
        base[k_end:] = u_des[j] + (u[k_end:] - (u_des[j - 1] if j else np.asarray(u0, float)[k_end:]))
        if ws_bounds is not None:
            base[k_end:] = np.clip(base[k_end:], ws_bounds[0], ws_bounds[1])
        e = np.asarray(ref[j], float) - x - G @ ((base - u)[k_end:] / W)
        smax = max(np.linalg.svd(G, compute_uv=False)[0], 1e-12)
        d = G.T @ np.linalg.solve(G @ G.T + (float(damping) * smax) ** 2 * np.eye(3), e)
        big = np.max(np.abs(d))
        if big > cap:
            d *= cap / big
        best = None
        for a in alphas:
            env.set_state(st)
            un = base.copy()
            un[k_end:] += a * W * d
            if ws_bounds is not None:
                un[k_end:] = np.clip(un[k_end:], ws_bounds[0], ws_bounds[1])
            info, why = trial(un)
            if info is None:
                rej[why] += 1
                continue
            ej = float(np.linalg.norm(env.positions(info["q"])[node] - ref[j]))
            if best is None or ej < best[0]:
                best = (ej, un, env.get_state(), info, a)
        if best is None:
            env.set_state(st)
            try:
                _, _, info = env.step(base.copy())
            except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError):
                info = {"converged": False}
            if not info["converged"] or info.get("stable") is False:
                ok = False
                env.set_state(st)
                if log:
                    log(f"  ffb: no admissible step (not even the feedforward) at step {j}")
                break
            held += 1
            best = (float(np.linalg.norm(env.positions(info["q"])[node] - ref[j])), base.copy(),
                    env.get_state(), info, 0.0)
        ej, u, s_new, info, a = best
        env.set_state(s_new)
        J = info["J"]
        q_prev = np.asarray(info["q"]).copy()
        U.append(u.copy())
        q_list.append(q_prev)
        err.append(ej)
        alpha_used.append(a)
        if log and (j + 1) % log_every == 0:
            log(f"  ffb step {j + 1:4d}/{M}  error {ej * 1e3:6.3f} mm  alpha {a:.2f}  "
                f"u {np.round(u[k_end:], 3)}  {time.time() - t0:.0f}s")
    err = np.asarray(err)
    return {"U": np.asarray(U), "q_list": q_list, "err": err, "alpha": np.asarray(alpha_used),
            "held": int(held), "rejected": rej, "ok": bool(ok and len(U) == M), "steps": len(U),
            "rms": float(np.sqrt(np.mean(err ** 2))) if len(err) else np.inf,
            "max": float(err.max()) if len(err) else np.inf, "time": time.time() - t0}
