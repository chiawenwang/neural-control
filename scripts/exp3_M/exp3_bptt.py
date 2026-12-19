"""Vanilla BPTT through every Newton iteration (experiment 3 v3, part D), from bptt_reference.py.

The forward pass is the simulator's own: newton.solve_equilibrium, with two hooks added to a copy of
its source, records every iterate of every solve (``Tape``), and env.step is wrapped to group the
solves by step.  The reverse pass differentiates the truncated Newton map

    x_{i+1} = x_i - alpha_i J_ff(x_i, b)^{-1} f(x_i, b)          (line-search step alpha_i: a constant)

through all iterations of all M steps, and the start of each step:

    newton.predictor: tangent   x_0 = x_{k-1} - J_ff(q_{k-1})^{-1} J_fb(q_{k-1}) (b_k - b_{k-1})
    newton.predictor: none      x_0 = x_{k-1}

with J the Jacobian of the residual (``-J_el - J_contact``) and its derivative along a direction d by
central differences of the assembled J (step 1e-6 of max |d|).  J is not symmetric away from the
committed state (the frames are transported from it; the stepping symmetrizes J only where it
commits), so only the symmetry of f's mixed second derivatives is used:
mu^T (dJ[e]) d = e^T (dJ[d])^T mu.  The predictor's J is sym(J), whose derivative term is
e^T ((dJ[d])^T mu + (dJ[mu])^T d) / 2.  (bptt_reference.py used (dJ[d]) mu, exact only for a
symmetric J: agreement 1e-7 with the prediction, where every solve takes a few small iterations
near the committed state, and errors of percents per iteration far from it.)  The reference frames are constants of the step, as in the
state-based gradient.  The adjoint of the boundary DOFs b_k goes to the commands through
boundary_jacobian, the workspace clip and the network, as in traj_opt.Evaluator.

``store_hessians=True``: the tape holds (q, J, f) of every iterate (vanilla BPTT); False: only q (and
the step's frame), J and f are assembled again in the reverse pass (memory traded for time).

Covered: a step whose result is its last solve -- a single solve, or the plain warm start after a
rejected prediction (the first solve's result is discarded, so it has no derivative).  Not covered
(the run is reported as such, without a gradient): a step with substeps, a descent, any other
number of solves, a final state other than its last solve's, or a regularized Newton iteration
(direction not J_ff^{-1} f).
"""
import inspect

import numpy as np

import newton
import traj_opt as T
from contact import get_contact_forces
from SimulatorEnv_3D import boundary_jacobian

DIRH_STEP = 1e-6
#: the tape's bytes are capped (a full tape at N = 121 without the prediction outgrew the machine's RAM);
#: past the cap the rollout stops with TapeLimit and the run is reported as needing more than the cap
TAPE_CAP_BYTES = int(float(__import__("os").environ.get("EXP3_TAPE_CAP_GIB", "3")) * 2 ** 30)


class TapeLimit(MemoryError):
    """The tape outgrew TAPE_CAP_BYTES (a MemoryError: traj_opt.rollout does not catch it)."""
REG_TOL = 1e-6               # |s - alpha J^-1 f| / |s| above this: regularized (below: rounding of tiny steps)


class Tape:
    def __init__(self, store_hessians=True, cap=None):
        self.store_hessians = bool(store_hessians)
        self.cap = TAPE_CAP_BYTES if cap is None else int(cap)
        self.nbytes = 0
        self.active = False
        self.solves = []                     # {"frame", "its": [(q, J, f)] or [(q,)]}
        self.steps = []                      # per env.step: first solve, count, substeps, snaps

    def item(self, q, J, f):
        it = (q.copy(), J, f.copy()) if self.store_hessians else (q.copy(),)
        self.nbytes += sum(a.nbytes for a in it)
        if self.nbytes > self.cap:
            raise TapeLimit(f"tape over {self.cap / 2 ** 30:g} GiB at solve {len(self.solves)}")
        return it


_TAPE = [None]


def _open(energy, q, J, f):
    t = _TAPE[0]
    if t is not None and t.active:
        t.solves.append({"frame": energy.get_frame_state(), "its": [t.item(q, J, f)]})


def _add(q, J, f):
    t = _TAPE[0]
    if t is not None and t.active:
        t.solves[-1]["its"].append(t.item(q, J, f))


def _recording_solver():
    src = inspect.getsource(newton.solve_equilibrium)
    a, b = "    f, J = residual(q, True)\n    r =", "        f, J = residual(q, True)\n        r ="
    if src.count(a) != 1 or src.count(b) != 1:
        raise RuntimeError("newton.solve_equilibrium changed: the tape hooks do not apply")
    src = src.replace(a, "    f, J = residual(q, True); _bptt_open(energy, q, J, f)\n    r =")
    src = src.replace(b, "        f, J = residual(q, True); _bptt_add(q, J, f)\n        r =")
    ns = dict(newton.__dict__, _bptt_open=_open, _bptt_add=_add)
    exec(compile(src, newton.__file__, "exec"), ns)
    return ns["solve_equilibrium"]


ORIG = newton.solve_equilibrium
REC = _recording_solver()


def _use(fn):
    import sys
    for m in list(sys.modules.values()):
        if getattr(m, "solve_equilibrium", None) in (ORIG, REC) and m is not newton:
            m.solve_equilibrium = fn


def hessian_residual(env, q):
    """``(J, f)`` of the equilibrium residual at ``q`` under the current frame (no inertia)."""
    F_el, J_el = env.energy.force_and_jacobian(q)
    Fc, Jc = get_contact_forces(q, env.obstacles, n_pos=env.n_pos)
    return -J_el - Jc, -F_el - Fc - env.W


def dir_hessian(env, q, d):
    """d/dt J(q + t d) at t = 0, central differences."""
    s = float(np.abs(d).max())
    if s == 0.0:
        return np.zeros((q.size, q.size))
    h = DIRH_STEP * d / s
    return (hessian_residual(env, q + h)[0] - hessian_residual(env, q - h)[0]) / (2 * DIRH_STEP) * s


def commands(sc, xi):
    U = T.commands(sc.S["u0"], sc.param.rates(xi), sc.S["k_end"], sc.dlam)
    if sc.project:
        U, free = T.project_commands(U, sc.S["k_end"], sc.S["ws"])[:2]
        return U, free
    return U, None


def forward(sc, xi, store_hessians=True):
    """The rollout with the tape: ``(res, U, free_mask, tape)``."""
    env = sc.env
    U, free = commands(sc, xi)
    tape = Tape(store_hessians)
    step = env.step

    def taped_step(control, *a, **kw):
        rec = {"first": len(tape.solves)}
        if not tape.steps:                   # the start's Hessian (a checkpoint's) and state, for step 0's prediction
            rec.update(J_prev=env._last_J, q_prev=env.q.copy())
        out = step(control, *a, **kw)
        info = out[2]
        rec.update(n=len(tape.solves) - rec["first"], substeps=int(info["substeps"]), snaps=len(info["snaps"]),
                   converged=bool(info["converged"]))
        tape.steps.append(rec)
        return out
    _TAPE[0] = tape
    env.step = taped_step
    _use(REC)
    tape.active = True
    try:
        res = T.rollout(env, sc.cp, U, keep_J="none", keep_q="all", reject_snap=sc.reject_snap)
    finally:
        tape.active = False
        _use(ORIG)
        del env.step
        _TAPE[0] = None
    return res, U, free, tape


def coverage(env, tape, res):
    """``[(step, reason)]`` of the steps the reverse pass does not cover."""
    fr = env.free_index
    bad = []
    for k, st in enumerate(tape.steps[:len(res["q_list"])]):
        if st["substeps"] != 1:
            bad.append((k, f"{st['substeps']} substeps"))
        if st["snaps"]:
            bad.append((k, "descent"))
        if st["n"] == 0 or st["n"] > 2:
            bad.append((k, f"{st['n']} solves"))
            continue
        last = tape.solves[st["first"] + st["n"] - 1]["its"]
        if not np.array_equal(last[-1][0], res["q_list"][k]):
            bad.append((k, "final state is not the last solve's"))
        if st["n"] == 2:
            q_prev = res["q_list"][k - 1] if k > 0 else tape.steps[0]["q_prev"]
            if not np.array_equal(last[0][0][fr], q_prev[fr]):
                bad.append((k, "2 solves, the second not from the previous equilibrium"))
    return bad


def newton_step(J, f, s, fr, q=None):
    """``(alpha, c, ok)`` of the iteration ``s = x_i - x_{i+1} = alpha (J_ff + c I)^{-1} f``.

    c = 0 (no regularization) when ``s`` is parallel to J_ff^{-1} f; else (c, alpha) by least
    squares from ``J_ff s + c s = alpha f``; ``ok`` False when neither fits to REG_TOL."""
    Jff = J[np.ix_(fr, fr)]
    dq = np.linalg.solve(Jff, f[fr])
    al = float(s @ dq / (dq @ dq))
    # a last step of 1e-12 is a difference of states of 1e-1: its rounding (~eps |q|) is part of the misfit
    rounding = 0.0 if q is None else 64 * np.finfo(float).eps * np.linalg.norm(q[fr])
    if np.linalg.norm(s - al * dq) <= REG_TOL * max(np.linalg.norm(s), 1e-300) + rounding:
        return al, 0.0, True
    A = np.column_stack([s, -f[fr]])
    (c, al), *_ = np.linalg.lstsq(A, -Jff @ s, rcond=None)
    ok = np.linalg.norm(Jff @ s + c * s - al * f[fr]) <= REG_TOL * max(np.linalg.norm(Jff @ s), 1e-300)
    return float(al), float(c), bool(ok)


def back_iteration(env, q, J, f, al, c, la):
    """The adjoint of the iterate before one Newton iteration, given the one after (free DOFs)."""
    fr = env.free_index
    A = J[np.ix_(fr, fr)] + c * np.eye(len(fr)) if c else J[np.ix_(fr, fr)]
    dq = np.linalg.solve(A, f[fr])
    mu = np.linalg.solve(A.T, la)
    d = np.zeros(q.size)
    d[fr] = dq
    v = dir_hessian(env, q, d)[fr, :].T @ mu
    return (1.0 - al) * la + al * c * mu + al * v[fr]


def back_step(env, tape, res, k, la, za):
    """The adjoint through step k: from (adjoint of x_k, of b_k) to (adjoint of x_{k-1}, of b_k, of b_{k-1}).

    Returns ``(la, za, zn, regularized, unfit)``."""
    fr, fx = env.free_index, env.fixed_index
    n = env.q.size
    full = tape.store_hessians
    st = tape.steps[k]
    solve = tape.solves[st["first"] + st["n"] - 1]
    env.energy.set_frame_state(solve["frame"])
    its = solve["its"]
    regularized = unfit = 0
    for i in range(len(its) - 2, -1, -1):
        q = its[i][0]
        J, f = (its[i][1], its[i][2]) if full else hessian_residual(env, q)
        al, c, ok = newton_step(J, f, q[fr] - its[i + 1][0][fr], fr, q)
        regularized += c != 0.0
        unfit += not ok
        A = J[np.ix_(fr, fr)] + c * np.eye(len(fr)) if c else J[np.ix_(fr, fr)]
        dq = np.linalg.solve(A, f[fr])
        mu = np.linalg.solve(A.T, la)
        d = np.zeros(n)
        d[fr] = dq
        v = dir_hessian(env, q, d)[fr, :].T @ mu         # mu^T (dJ[e]) d = e^T (dJ[d])^T mu
        za = za - al * (J[np.ix_(fr, fx)].T @ mu) + al * v[fx]
        la = (1.0 - al) * la + al * c * mu + al * v[fr]
    zn = np.zeros(len(fx))
    qp = res["q_list"][k - 1] if k > 0 else tape.steps[0]["q_prev"]
    d = its[0][0] - qp
    if np.abs(d[fr]).max() > 0:              # the predicted start (frame: the one committed at qp)
        if k == 0:
            Jp = tape.steps[0]["J_prev"]
        elif full:
            Jp = tape.solves[tape.steps[k - 1]["first"] + tape.steps[k - 1]["n"] - 1]["its"][-1][1]
        else:
            Jp = hessian_residual(env, qp)[0]
        Jp = 0.5 * (Jp + Jp.T)
        mu = np.linalg.solve(Jp[np.ix_(fr, fr)], la)
        mu_ = np.zeros(n)
        mu_[fr] = mu
        # the predictor uses sym(J): mu^T sym(dJ[e]) d = e^T ((dJ[d])^T mu + (dJ[mu])^T d) / 2
        v = 0.5 * (dir_hessian(env, qp, d).T @ mu_ + dir_hessian(env, qp, mu_).T @ d)
        za = za - Jp[np.ix_(fr, fx)].T @ mu
        zn = zn + Jp[np.ix_(fr, fx)].T @ mu - v[fx]
        la = la - v[fr]
    return la, za, zn, regularized, unfit


def reverse(sc, xi, res, U, free, tape):
    """The BPTT gradient ``(g, info)``; ``g`` None when a step is not covered."""
    env, M, dlam, k_end = sc.env, sc.M, sc.dlam, sc.S["k_end"]
    fr, fx = env.free_index, env.fixed_index
    info = {"not_covered": coverage(env, tape, res)}
    info["newton_iterations"] = sum(len(s["its"]) - 1 for s in tape.solves)
    info["solves"] = len(tape.solves)
    info["fallback_steps"] = sum(st["n"] == 2 for st in tape.steps)
    if info["not_covered"]:
        return None, info
    frame0 = env.energy.get_frame_state()
    gu = np.zeros((M, U.shape[1] - k_end))
    lam = np.zeros(len(fr))
    zn = np.zeros(len(fx))
    carry, src, regularized, unfit = np.zeros(M), np.zeros(M), 0, []
    for k in range(M - 1, -1, -1):
        a = sc.objective.step_terms(env, k, res["q_list"][k], M, dlam, record=False)[1]
        src[k] = 0.0 if a is None else float(np.linalg.norm(a))
        la = lam + (0.0 if a is None else a)
        lam, za, zn, r_, u_ = back_step(env, tape, res, k, la, zn.copy())
        regularized += r_
        if u_:
            unfit.append(k)
        carry[k] = np.linalg.norm(lam)               # passed from step k to step k-1 (k = 0: to the start)
        gu[k] = boundary_jacobian(U[k], env.deltaL)[:, k_end:].T @ za
    env.energy.set_frame_state(frame0)
    info.update(regularized_iterations=regularized, carry=carry, source=src,
                carry_max=float(carry[1:].max()) if M > 1 else 0.0,
                carry_median=float(np.median(carry[1:])) if M > 1 else 0.0, source_max=float(src.max()))
    if unfit:
        info["not_covered"] = [(k, "Newton iteration neither plain nor regularized") for k in unfit]
        return None, info
    if free is not None:
        gu = gu * np.asarray(free)
    return sc.param.vjp(xi, dlam * T_revcumsum(gu)), info


def segment_check(sc, xi, k0, nseg, hs=(1e-4, 1e-5, 1e-6, 1e-7), seed=0):
    """The truncated Newton maps of steps k0 .. k0+nseg-1 against central differences.

    A unit functional c of x_{k1} (k1 = k0+nseg-1) is pulled back to x_{k0-1} by the BPTT steps
    (``la``); the simulator is restarted at the state before step k0 with its free DOFs moved by
    +-h v (the predictor's Hessian assembled at the moved state, the frame kept) and steps k0..k1
    are taken again: (c.x_{k1}(+h) - c.x_{k1}(-h)) / 2h against la.v, for a unit v."""
    env = sc.env
    res, U, free, tape = forward(sc, xi, True)
    if not res["ok"] or coverage(env, tape, res):
        return {"ok": False, "reason": res.get("reason") or str(coverage(env, tape, res)[:3])}
    fr, fx = env.free_index, env.fixed_index
    rng = np.random.default_rng(seed)
    c = rng.standard_normal(len(fr))
    c /= np.linalg.norm(c)
    v = rng.standard_normal(len(fr))
    v /= np.linalg.norm(v)
    k1 = k0 + nseg - 1
    la, za = c.copy(), np.zeros(len(fx))
    per_step = []
    for k in range(k1, k0 - 1, -1):
        n0 = np.linalg.norm(la)
        la, _, _, _, _ = back_step(env, tape, res, k, la, za)
        per_step.append({"step": k, "growth": float(np.linalg.norm(la) / n0),
                         "iterations": len(tape.solves[tape.steps[k]["first"] + tape.steps[k]["n"] - 1]["its"]) - 1})
    # the state before step k0
    env.set_state(sc.cp)
    for k in range(k0):
        env.step(U[k])
    st = env.get_state()
    rows = []
    for h in hs:
        val = []
        for sgn in (1.0, -1.0):
            env.set_state(st)
            q = env.q.copy()
            q[fr] += sgn * h * v
            env.q = q
            if env._last_J is not None:
                J = hessian_residual(env, q)[0]
                env._last_J, env._last_factor = 0.5 * (J + J.T), None
            for k in range(k0, k1 + 1):
                env.step(U[k])
            val.append(float(c @ env.q[fr]))
        fd = (val[0] - val[1]) / (2 * h)
        rows.append({"h": h, "fd": fd, "bptt": float(la @ v), "rel": abs(la @ v - fd) / max(abs(fd), 1e-300)})
    return {"ok": True, "k0": k0, "nseg": nseg, "bptt_norm": float(np.linalg.norm(la)), "per_step": per_step,
            "rows": rows}


def T_revcumsum(X):
    return np.cumsum(X[::-1], axis=0)[::-1]


def bptt(sc, xi, store_hessians=True):
    """Rollout with the tape and the reverse pass: ``(g, res, info)``."""
    res, U, free, tape = forward(sc, xi, store_hessians)
    if not res["ok"]:
        return None, res, {"not_covered": [], "reason": res["reason"]}
    g, info = reverse(sc, xi, res, U, free, tape)
    return g, res, info
