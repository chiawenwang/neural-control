# -*- coding: utf-8 -*-
"""Quasi-static stepping that follows the boundary path (paper, Sec. III-A).

The equilibrium simulator (SimulatorEnv_3D) calls
:func:`quasistatic_step` for every command.  What it adds to a plain Newton
solve is the three assumptions the state-based gradient rests on:

1. **Continuation.**  The realized branch should depend on the *continuous*
   boundary path, not on how many control steps it is cut into.  A step from
   the previous pose ``u_prev`` to the commanded ``u`` is solved from the
   previous equilibrium; if Newton does not converge, or converges to an
   unstable point, the step is cut into 2, 4, 8, ... (up to
   ``newton.max_substeps``) substeps, each warm-started from the last.  The
   substeps interpolate the *pose* ``u`` linearly and map every intermediate
   pose through ``Gamma = env._control_node_from_pose`` -- interpolating the
   clamped nodes directly would change the length of the clamped edge.

2. **Stability.**  Every converged solve, main step and substep alike, is
   checked with a Cholesky factorization of ``J_ff`` (:func:`newton.factor_free`),
   so each state the rollout keeps is a strict local minimum of the energy
   under its boundary (Assumption 2).  A failed check triggers the
   subdivision above.

3. **Snap-through.**  When even the finest substep has no stable equilibrium
   near the last one, the boundary path has crossed a fold.  The rod then
   falls into the neighbouring valley: the potential ``E + E_c - W.q`` under
   the failed substep's boundary is descended from the last stable state
   (:func:`newton.minimize_potential`, the overdamped limit), and the
   remaining substeps continue from the minimum it reaches.  The step is
   marked ``snap`` and records the energy drop and the largest node
   displacement.  Because the descent is deterministic and the landing valley
   is stable, a small change of the trajectory parameters lands in the same
   valley (Assumption 3), which is what makes the gradient across a snap
   well defined.

   A fold crossed with a small step is often resolved by Newton itself: from
   the last state before the fold it converges straight to the stable
   equilibrium in the next valley, and the stability check passes.  That is
   the same snap, so it is flagged by the paper's displacement indicator
   (eq. 23): a step whose free nodes move by more than ``snap_disp_ratio``
   times the boundary nodes plus ``snap_disp_eps`` rod lengths is a jump.
   On the paths checked, a steep but continuous response (the onset of
   buckling) moves the free nodes at most ~13 times the boundary and under
   0.03 m per step, a flip of the arch 90-470 times and 0.4-0.6 m, with the
   same landing valley for 25 to 200 control steps.

   **Slips.**  With ``newton.slip_energy`` / ``newton.slip_mid_jump`` set, a
   descent counts as a snap only if its energy drop exceeds ``slip_energy``
   times m g L (rod weight times length) or the mid node moves by more than
   ``slip_mid_jump`` rod lengths during it; below both it is a *slip* (mostly the
   polygonal rod hopping a vertex over a peg, energy drops of 1e-7 J): the
   step is accepted as it is and the slip reported in ``slips``.  With
   ``newton.slip_out_of_plane`` set too, a descent after which some node is
   farther than that (x rod length) from the plane y = 0 -- right after the
   descent or at the end of its step -- is a snap however small: a small
   descent can be the onset of an out-of-plane instability.  Unset (the
   default) every descent is a snap, as before.

The three are switched by ``newton.continuation``, ``newton.stability_check``
and ``newton.snap_rule``; with all of them off a step is the single Newton
solve it used to be, bit for bit.  The returned ``J`` is always the Jacobian
at the state the step ends in, after substeps and snaps, since that is what
the adjoint consumes.

Frame state
-----------
The twisting rod's reference frame is carried in time from the last accepted
state (energy.DERElasticEnergy3DTwist), so the stepping keeps it in step with
the path it accepts.  A step snapshots the frame first and restores it before
every attempt (the main solve, the predictor fallback, each subdivision, the
descent) and on failure; a converged solve is accepted by committing the frame
at its state, once (:func:`_accept`), and each substep's boundary is built in
the frame the previous substep committed.  The energy descent commits at every
accepted iterate.  Committing changes neither the energy nor its derivatives
at the committed state -- they depend on the frame only through its values
there -- so the Jacobian the solve returned is kept; only its symmetric part,
which is the Hessian of the energy at the committed state, is passed on.
"""
from __future__ import annotations

import numpy as np

from newton import factor_free, minimize_potential, total_potential


def node_displacements(env, q_old, q_new):
    """Largest node displacement of the free nodes and of the clamped nodes."""
    n_pos = int(getattr(env, "n_pos", None) or q_old.size)
    P0 = np.asarray(q_old, dtype=float)[:n_pos].reshape(-1, 3)
    P1 = np.asarray(q_new, dtype=float)[:n_pos].reshape(-1, 3)
    d = np.linalg.norm(P1 - P0, axis=1)
    clamped = np.zeros(P0.shape[0], dtype=bool)
    clamped[np.unique(env.fixed_index[env.fixed_index < n_pos] // 3)] = True
    d_free = float(d[~clamped].max()) if (~clamped).any() else 0.0
    d_bound = float(d[clamped].max()) if clamped.any() else 0.0
    return d_free, d_bound


def _mid_jump(env, q_from, q_to):
    """Displacement of the mid node between two states."""
    a = 3 * int(getattr(env, "mid_node", 0))
    return float(np.linalg.norm(np.asarray(q_to, dtype=float)[a:a + 3] - np.asarray(q_from, dtype=float)[a:a + 3]))


def _max_abs_y(env, q):
    """Largest distance of a node from the plane y = 0."""
    n_pos = int(getattr(env, "n_pos", None) or 3 * int(env.nv))
    return float(np.max(np.abs(np.asarray(q, dtype=float)[1:n_pos:3])))


def split_slips(env, snaps, q_end=None):
    """``(snaps, slips)``: the descents below both ``newton.slip_energy`` (x m g L) and
    ``newton.slip_mid_jump`` (x rod length), and, with ``newton.slip_out_of_plane``
    (x rod length) set, with every node that close to y = 0 right after the descent
    (``max_abs_y``) and in ``q_end`` (the step's state), are slips; the others, and
    every snap when neither of the first two is set, stay snaps."""
    cfg = env.newton_cfg
    e_rel, m_rel = cfg.get("slip_energy"), cfg.get("slip_mid_jump")
    if e_rel is None and m_rel is None:
        return snaps, []
    n_pos = int(getattr(env, "n_pos", None) or env.W.size)
    mgL = float(np.linalg.norm(env.W[:n_pos].reshape(-1, 3).sum(axis=0))) * float(env.rod_length)
    e_max = np.inf if e_rel is None else float(e_rel) * mgL
    m_max = np.inf if m_rel is None else float(m_rel) * float(env.rod_length)
    y_rel = cfg.get("slip_out_of_plane")
    y_max = np.inf if y_rel is None else float(y_rel) * float(env.rod_length)
    y_end = 0.0 if q_end is None or y_rel is None else _max_abs_y(env, q_end)
    real, slips = [], []
    for s in snaps:
        small = (s.get("kind") == "descent" and s.get("energy_drop", np.inf) <= e_max
                 and s.get("mid_jump", np.inf) <= m_max
                 and max(s.get("max_abs_y", 0.0), y_end) <= y_max)
        (slips if small else real).append(s)
    return real, slips


def _stability(flag, J, free_index, check):
    """``(stable, factor)``: the Cholesky test of ``J_ff`` and, when it passes,
    its factor (:class:`newton.CholeskyFactor`), kept for the step's adjoint
    and the next step's predictor.  ``(None, None)`` when the check is off."""
    if flag < 0:
        return False, None
    if not check:
        return None, None
    factor = factor_free(J, free_index)
    return factor is not None, factor


def _accept(env, q, u, J):
    """Accept the converged state ``q`` of pose ``u``: commit the frame there
    (yaw directors from ``u``'s angles), and return ``J``'s symmetric part."""
    env.energy.commit(q, directors=env._yaw_directors(u))
    return 0.5 * (J + J.T)


def _descend(env, q_from, control_node, u):
    """Energy descent under ``control_node`` (pose ``u``) from the free DOFs of ``q_from``.

    The frame is committed at the start and at every accepted iterate, with
    the yaw directors of ``u``: the end tangents and directors are fixed
    during the descent, so ``alpha_ref`` takes the value ``control_node`` was
    built with at the first commit and keeps it (to rounding).  Returns the
    symmetric Hessian at the end point, which was assembled after its commit,
    and in ``info["factor"]`` the Cholesky factor of its free block (one
    scipy factorization of exactly that matrix, so that it is the factor the
    stability check would make; None when the descent failed).
    """
    cfg = env.newton_cfg
    dirs = env._yaw_directors(u)
    q_start = env._apply_boundary(q_from, control_node)
    q, flag, J, info = minimize_potential(
        q_start,
        energy=env.energy,
        W=env.W,
        free_index=env.free_index,
        tol=env.tol,
        obstacles=env.obstacles,
        n_pos=getattr(env, "n_pos", None),
        max_iter=int(cfg.get("snap_max_iter", 500)),
        kick=float(cfg.get("snap_kick", 1.0e-3)),
        max_node_step=cfg.get("max_node_step"),
        on_accept=lambda qq: env.energy.commit(qq, directors=dirs),
        verbose=bool(cfg.get("verbose", False)),
    )
    J = 0.5 * (J + J.T)
    info["factor"] = factor_free(J, env.free_index) if flag > 0 else None
    if flag > 0 and info["factor"] is None:          # the descent's own check passed
        flag = -1
        info["reason"] = "end point not positive definite"
    return q, flag, J, info


def _follow_path(env, u_from, u_to, n, check, allow_snap):
    """Solve the ``n`` substeps of the straight pose path ``u_from -> u_to``.

    Each substep is warm-started from the previous one and, with ``check``,
    accepted only if stable.  A substep without a stable equilibrium ends the
    path (``ok=False``) unless ``allow_snap``: then the potential is descended
    from the last stable state under that substep's boundary and the path
    continues from the minimum reached.

    Every accepted substep commits the frame (:func:`_accept`), so the next
    substep's boundary is built in it; a rejected one goes back to the frame
    of the last accepted substep before the descent.  Expects the frame of
    ``env.q`` (the caller restores it).
    """
    q = env.q
    st_prev = env.energy.get_frame_state()
    iterations = 0
    snaps = []
    last = None
    for j in range(1, n + 1):
        u_j = u_from + (j / n) * (u_to - u_from)
        node_j = env._control_node_from_pose(u_j)
        q_new, flag, J, ninfo = env._solve(q, node_j, False)
        iterations += int(ninfo["iterations"])
        if flag > 0:
            J = _accept(env, q_new, u_j, J)
        stable, factor = _stability(flag, J, env.free_index, check)
        if flag < 0 or stable is False:
            env.energy.set_frame_state(st_prev)
            if not allow_snap:
                return {"ok": False, "iterations": iterations, "fail_at": j, "snaps": snaps,
                        "reason": "newton failed" if flag < 0 else "unstable"}
            q_new, flag, J, dinfo = _descend(env, q, node_j, u_j)
            iterations += int(dinfo["iterations"])
            snaps.append({"kind": "descent", "substep": j, "of": n,
                          "energy_drop": dinfo["energy_drop"], "mid_jump": _mid_jump(env, q, q_new),
                          "max_abs_y": _max_abs_y(env, q_new),
                          "max_displacement": dinfo["max_displacement"],
                          "iterations": dinfo["iterations"],
                          "kicks": dinfo["n_kicks"], "energy_trace": dinfo["energy_trace"]})
            if flag < 0:
                return {"ok": False, "iterations": iterations, "fail_at": j, "snaps": snaps,
                        "reason": "energy descent: " + dinfo["reason"]}
            ninfo, factor = dinfo, dinfo["factor"]
        q = q_new
        st_prev = env.energy.get_frame_state()
        last = (q, J, ninfo, factor)
    q, J, ninfo, factor = last
    return {"ok": True, "q": q, "J": J, "newton": ninfo, "iterations": iterations,
            "snaps": snaps, "reason": "", "factor": factor}


def tangent_prediction(env, control_node):
    """First-order predictor of the next equilibrium (``newton.predictor: tangent``).

    ``x_f ~ x_f,prev + S dx_b`` with ``S = -J_ff^{-1} J_fb`` at the committed
    equilibrium (its Hessian ``env._last_J`` and the Cholesky factor of its
    free block ``env._last_factor``, both kept by the environment; the factor
    is the stability check's, so nothing is factored here), i.e.
    the interior follows the boundary along the tangent of the branch instead
    of staying where it was.  Returns the plain warm start ``env.q`` when no
    Hessian is available for the current state.  Newton then converges to the
    same equilibrium of the branch from a closer start.
    """
    J = getattr(env, "_last_J", None)
    if J is None:
        return env.q
    free, fixed = env.free_index, env.fixed_index
    xb_new = control_node
    dxb = np.asarray(xb_new, dtype=float) - env.q[fixed]
    J_fb = J[np.ix_(free, fixed)]
    factor = getattr(env, "_last_factor", None)
    if factor is None:
        # No stored factor for this J (e.g. a state restored without one).
        from newton import COUNTERS
        COUNTERS["predictor_factorizations"] += 1
        factor = factor_free(J, free)
        COUNTERS["stability_factorizations"] -= 1     # counted as the predictor's
        if factor is None:                             # not SPD: no prediction
            return env.q
    dxf = -factor.solve(J_fb @ dxb, kind="predictor")
    q = env.q.copy()
    q[free] += dxf
    q[fixed] = xb_new
    # Near a fold S is large and the linear prediction can throw the rod far
    # -- across a peg, onto a state the penalty cannot push back from. No
    # prediction then: Newton starts from the previous equilibrium.
    cap = (getattr(env, "newton_cfg", {}) or {}).get("max_node_step")
    from contact import any_crossed, step_cap_factor
    npos = int(getattr(env, "n_pos", q.size))
    if cap and step_cap_factor((q - env.q)[:npos], 2.0 * float(cap)) < 1.0:
        return env.q
    if any_crossed(env.obstacles, env.q, q):
        return env.q
    return q


def quasistatic_step(env, control, use_inertia=False):
    """Equilibrium at ``Gamma(control)``, reached along the pose path from ``env.u_prev``.

    Returns a dict with ``q``, ``flag`` (1 converged, -1 not), ``factor``
    (the stability check's Cholesky factor of ``J_ff`` at ``q``; None when the
    check is off or did not pass), ``J`` (the
    Jacobian at ``q``), ``newton`` (the final solve's diagnostics),
    ``substeps``, ``newton_iterations`` (summed over every solve the step
    made), ``stable`` (True / False, or None when the check is off),
    ``snap`` with ``snap_by`` (``descent``, ``displacement`` or ``both``)
    and the list ``snaps`` of descents and jumps, and the step's largest
    free-node and clamped-node displacements.  The environment's state is
    not touched; the caller commits the result -- except the rod's frame,
    which is left committed at the returned state when it converged
    (``flag > 0``) and restored to the step's start when it did not.
    """
    cfg = env.newton_cfg
    quasi = not use_inertia
    check = quasi and bool(cfg.get("stability_check", False))
    cont = quasi and bool(cfg.get("continuation", False))
    snap = quasi and bool(cfg.get("snap_rule", False))
    max_sub = int(cfg.get("max_substeps", 0))
    control = np.asarray(control, dtype=float)

    def finish(out):
        """Add the displacement indicator and settle the snap flag."""
        q_old = env.q
        d_free, d_bound = node_displacements(env, q_old, out["q"]) if out["flag"] > 0 else (0.0, 0.0)
        out["max_displacement"] = d_free
        out["boundary_displacement"] = d_bound
        out["snaps"], out["slips"] = split_slips(env, out["snaps"],
                                                 q_end=out["q"] if out["flag"] > 0 else None)
        by = "descent" if out["snaps"] else None
        if snap and out["flag"] > 0 and out["stable"] is not False:
            kappa = float(cfg.get("snap_disp_ratio", 10.0))
            eps = float(cfg.get("snap_disp_eps", 0.05)) * float(getattr(env, "rod_length", 1.0))
            if d_free > kappa * d_bound + eps:
                by = "both" if by else "displacement"
                if not out["snaps"]:
                    # Pi(q_old) under the frame committed at the new state:
                    # carrying each edge's director t_old -> t_new -> t_old
                    # gives it back, so this is Pi(q_old) as it was (to rounding).
                    kw = dict(energy=env.energy, W=env.W, obstacles=env.obstacles,
                              n_pos=getattr(env, "n_pos", None))
                    out["snaps"] = [{"kind": "jump", "substep": None, "of": None,
                                     "energy_drop": (total_potential(q_old, **kw)
                                                     - total_potential(out["q"], **kw)),
                                     "max_displacement": d_free,
                                     "boundary_displacement": d_bound,
                                     "iterations": out["newton_iterations"], "kicks": 0}]
        out["snap"] = by is not None
        out["snap_by"] = by
        return out

    snapshot = env.energy.get_frame_state()

    def restore():
        env.energy.set_frame_state(snapshot)

    node = env._control_node_from_pose(control)
    q_start = env.q
    pred = quasi and cfg.get("predictor", "none") == "tangent"
    if pred:
        q_start = tangent_prediction(env, node)
    q1, flag1, J1, ninfo1 = env._solve(q_start, node, use_inertia)
    if flag1 > 0:
        J1 = _accept(env, q1, control, J1)
    stable1, factor1 = _stability(flag1, J1, env.free_index, check)
    if pred and q_start is not env.q and not (flag1 > 0 and stable1 is not False):
        # The predicted start did not give a stable equilibrium: fall back to
        # the plain warm start before subdividing, so the predictor can only
        # save iterations, never change what the stepping does otherwise.
        restore()
        it0 = int(ninfo1["iterations"])
        q1, flag1, J1, ninfo1 = env._solve(env.q, node, use_inertia)
        ninfo1 = dict(ninfo1, iterations=int(ninfo1["iterations"]) + it0)
        if flag1 > 0:
            J1 = _accept(env, q1, control, J1)
        stable1, factor1 = _stability(flag1, J1, env.free_index, check)
    out = {"q": q1, "flag": flag1, "J": J1, "newton": ninfo1, "substeps": 1,
           "newton_iterations": int(ninfo1["iterations"]), "stable": stable1,
           "snap": False, "snaps": [], "reason": ninfo1.get("reason", ""),
           "factor": factor1}
    if flag1 > 0 and stable1 is not False:
        return finish(out)

    iterations = out["newton_iterations"]
    u_prev = getattr(env, "u_prev", None)
    if cont and u_prev is not None and max_sub >= 2:
        n = 2
        early = snap and bool(cfg.get("early_snap", False))
        failures = []
        tried_early = False
        while n <= max_sub:
            finest = 2 * n > max_sub
            restore()
            r = _follow_path(env, np.asarray(u_prev, dtype=float), control, n, check,
                             snap and finest)
            iterations += r["iterations"]
            if r["ok"]:
                return finish({"q": r["q"], "flag": 1, "J": r["J"], "newton": r["newton"],
                               "substeps": n, "newton_iterations": iterations,
                               "stable": True if check else None,
                               "snap": bool(r["snaps"]), "snaps": r["snaps"], "reason": "",
                               "factor": r["factor"]})
            out["reason"] = f"substeps {n}: {r['reason']} at substep {r['fail_at']}"
            if early and not finest and not tried_early:
                location = r["fail_at"] / n
                failures.append((location, r["reason"]))
                # Three refinements failed for the same reason within one
                # current subinterval, measured in fractions of this pose step.
                if len(failures) >= 3 and all(
                    reason == r["reason"] and abs(at - location) <= 1.0 / n
                    for at, reason in failures[-3:]
                ):
                    tried_early = True
                    # Keep the production descent mesh and its warm starts.
                    # Start that pass now, before trying intermediate meshes.
                    fine_n = n
                    while 2 * fine_n <= max_sub:
                        fine_n *= 2
                    if fine_n > 2 * n:
                        restore()
                        trial = _follow_path(env, np.asarray(u_prev, dtype=float), control, fine_n, check, True)
                        iterations += trial["iterations"]
                        if trial["ok"]:
                            return finish({"q": trial["q"], "flag": 1, "J": trial["J"],
                                           "newton": trial["newton"], "substeps": fine_n,
                                           "newton_iterations": iterations, "stable": True if check else None,
                                           "snap": bool(trial["snaps"]), "snaps": trial["snaps"], "reason": "",
                                           "factor": trial["factor"]})
            n *= 2
    elif snap:
        restore()
        q, flag, J, dinfo = _descend(env, env.q, node, control)
        iterations += int(dinfo["iterations"])
        if flag > 0:
            s = {"kind": "descent", "substep": 1, "of": 1, "energy_drop": dinfo["energy_drop"],
                 "mid_jump": _mid_jump(env, env.q, q), "max_abs_y": _max_abs_y(env, q),
                 "max_displacement": dinfo["max_displacement"],
                 "iterations": dinfo["iterations"], "kicks": dinfo["n_kicks"],
                 "energy_trace": dinfo["energy_trace"]}
            return finish({"q": q, "flag": 1, "J": J, "newton": dinfo, "substeps": 1,
                           "newton_iterations": iterations, "stable": True, "snap": True,
                           "snaps": [s], "reason": "", "factor": dinfo["factor"]})
        out["reason"] = "energy descent: " + dinfo["reason"]

    # Nothing better was found: the main solve's result is returned (converged
    # but unstable, or not converged).  Its frame is the snapshot's, carried
    # to q1 when it converged -- the same single commit as above.
    restore()
    if flag1 > 0:
        env.energy.commit(q1, directors=env._yaw_directors(control))
    out["newton_iterations"] = iterations
    return finish(out)
