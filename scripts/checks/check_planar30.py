"""Checks of the planar 30 cm path scenes' additions (configs/task_path_P*_planar30.yaml).

Run after touching src/path_tracking.py (arc about a center, dwell timing,
gripper path), src/contact.py (keepout layers) or src/traj_opt.py (command
penalties)::

    python scripts/checks/check_planar30.py

1. ``kind: arc`` with ``center``: R = |m0 - center| on every row, the sweep,
   constant speed (const), m0 held before la and the end after lb, minimum
   jerk between (dwell_minjerk); the chord form is unchanged.
2. The gripper spline passes its points, clamped at both ends.
3. The buffer layer: zero value and slope at d = f r_p, 1 at the surface, and
   its gradient against central differences; the collision layer's gradient
   (refactored) too, and the ratio of the two layers at 1 mm penetration.
4. The planar penalty and the command loss (CommandPenalty) against central
   differences, through the network: the reverse sum ``dlam sum_{k>=j} dl/du_k``
   (traj_opt.Evaluator.gradient) and the online accumulation
   (traj_opt.OnlineGradient) both against central differences in xi.
5. Edge stretch and out-of-plane rejection (path_tracking.state_violation).
6. ``train.rate_scale`` (NetRates ``scale``, angles x10): the rates, their
   Jacobian and the vector-Jacobian product are the unscaled network's times
   the scale, the vjp against central differences, the exact fit of a
   piecewise rate profile; check 4 again through the scaled network; and a
   whole P1 rollout (configs/task_path_P1_planar30.yaml, pegs touched): the
   state gradient, reverse and online, along 4 random directions against
   central differences of the trajectory loss (h = 1e-6, Newton tol x1e-3).
7. The slip rule (continuation.split_slips): a descent below both
   thresholds is a slip, above either a snap; no thresholds, all snaps;
   with ``slip_out_of_plane``, a node beyond 1 mm of y = 0 after the descent
   or at the end of its step makes it a snap.
8. The soft state limits (traj_opt.StatePenalty, ``train.penetration_penalty``
   / ``train.stretch_penalty``): value and slope 0 at the onset; their
   gradient in the node positions against central differences; and on the
   P1 rollout of 6c (onsets at 0.5 / 0.6 of its largest penetration / stretch, so
   both act; the target its own mid node path, so only the penalties pull)
   the state gradient, reverse and online, against central differences.
9. ``train.workspace: project`` (traj_opt.project_commands): the commands
   clipped to a box that cuts x and phi over half the P1 motion of 6c, the
   online commands equal to the reverse ones, and the state gradient through
   the clip, reverse and online, against central differences.
10. ``train.stability_margin``: the rollout's smallest eigenvalue of J_ff
   against eigvalsh, a margin just below it passes and just above fails at
   the first step below; ``train.robust_command_step``: the replay step
   moves the gripper commands by the asked amount.
11. ``train.stability_penalty`` (traj_opt.StabilityPenalty): on a synthetic
   Hessian J(q) (not symmetric, not a Jacobian), the gradient of the spectral sum
   against central differences with two low eigenvalues separated, nearly
   crossing, degenerate, and one at the onset; on the P1 rollout of 6c (onset
   1.5 x its smallest eigenvalue) L_stab against the full spectrum, and the
   state gradient of the penalty alone, reverse and online, against central
   differences (asserted below 1e-3: the eigenvalues' rounding limits the
   reference; online and reverse agree below 1e-6).
Relative errors are printed and asserted below 1e-6 unless said otherwise.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import path_tracking as PT  # noqa: E402
import traj_opt as T  # noqa: E402
from contact import keepout_near_penalty, keepout_penalty  # noqa: E402

TOL = 1e-6
rng = np.random.default_rng(0)


def rel(a, b):
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def fd_grad(f, x, h=1e-7):
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def check_arc():
    M, m0 = 200, np.array([0.11, 0.0, -0.0875])
    lam = np.arange(1, M + 1) / M
    P = PT.reference_path({"kind": "arc", "center": [0.0, 0.0], "sweep_deg": -25.0}, m0, M)
    R = np.hypot(P[:, 0], P[:, 2])
    a = np.unwrap(np.arctan2(P[:, 2], P[:, 0]))
    a0 = np.arctan2(m0[2], m0[0])
    assert np.abs(R - np.hypot(m0[0], m0[2])).max() < 1e-12 and np.abs(P[:, 1]).max() == 0.0
    assert abs(np.degrees(a[-1] - a0) + 25.0) < 1e-9
    assert np.abs(np.diff(np.concatenate([[a0], a]), 1) - np.radians(-25.0) / M).max() < 1e-12
    spec = {"kind": "arc", "center": [-0.0745, 0.0201], "sweep_deg": 24.5, "timing": "dwell_minjerk",
            "dwell": [0.098, 0.917]}
    m0 = np.array([0.0485, 0.0, -0.1386])
    P = PT.reference_path(spec, m0, M)
    c = np.array(spec["center"])
    s = (np.unwrap(np.arctan2(P[:, 2] - c[1], P[:, 0] - c[0])) - np.arctan2(m0[2] - c[1], m0[0] - c[0])) / np.radians(24.5)
    assert np.abs(P[lam <= 0.098] - m0).max() < 1e-12
    assert np.abs(s[lam >= 0.917] - 1.0).max() < 1e-12 and np.all(np.diff(s) >= -1e-15)
    t = (lam - 0.098) / (0.917 - 0.098)
    inside = (t > 0) & (t < 1)
    assert np.abs(s[inside] - (10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5)[inside]).max() < 1e-12
    h = 1e-6
    assert abs(PT.min_jerk(h) / h) < 1e-9 and abs((1 - PT.min_jerk(1 - h)) / h) < 1e-9
    legacy = PT.reference_path({"kind": "arc", "chord": [-0.06, -0.05, 0.0], "bulge": [0.453, -0.543, 0.707],
                                "sagitta": 0.015}, np.zeros(3), M)
    assert np.abs(legacy[-1] - [-0.06, -0.05, 0.0]).max() < 1e-12
    print("1. arc about a center (const, dwell_minjerk) and the chord form: OK")


def check_gripper_path():
    pts = np.array([[0.16, -0.08, 1.2], [0.14, -0.05, 1.35], [0.128, 0.0, 1.45], [0.128, 0.07, 1.45],
                    [0.17, 0.06, 1.2]])
    M = 2000
    G = PT.gripper_path(pts, M)
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))]) / \
        np.sum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))
    for knot, p in zip(d[1:], pts[1:]):
        k = int(round(knot * M)) - 1
        assert np.abs(G[k] - p).max() < 5e-3, (knot, G[k], p)
    assert np.abs(G[-1] - pts[-1]).max() < 1e-12
    assert np.abs(G[0] - pts[0]).max() < 1e-5 and np.abs(G[-1] - G[-2]).max() < 1e-5   # clamped ends
    print("2. gripper spline through its points, clamped: OK")


def check_keepout_layers():
    centers, rp, dL = np.array([[0.08, -0.069], [0.165, -0.01]]), np.array([0.015, 0.015]), 0.01
    # one sample at the gripper, straight below peg B at distance d from its axis
    for d, want in ((0.030, 0.0), (0.015, 1.0), (0.0225, 0.25)):
        u = np.array([0.165, 0.0, -0.01 - d, 0.0, 1.2, 0.0])
        v, g, dist = keepout_near_penalty(u, centers, rp, dL, 2.0, samples=(0.0,))
        assert abs(v - want) < 1e-12 and abs(dist[1] - d) < 1e-12, (d, v)
    u = np.array([0.165, 0.0, -0.04, 0.0, 1.2, 0.0])
    assert np.abs(keepout_near_penalty(u, centers, rp, dL, 2.0, samples=(0.0,))[1]).max() < 1e-12
    worst = 0.0
    for _ in range(20):
        u = np.array([rng.uniform(0.1, 0.2), rng.normal(), rng.uniform(-0.05, 0.03), rng.uniform(-0.5, 0.5),
                      rng.uniform(0.8, 1.45), rng.normal()])
        for f in (lambda x: keepout_near_penalty(x, centers, rp, dL, 2.0)[:2],
                  lambda x: keepout_penalty(x, centers, rp + 0.001, dL, 1e-3)[:2]):
            v, g = f(u)
            if not np.any(g):
                continue
            worst = max(worst, rel(g, fd_grad(lambda x: f(x)[0], u)))
    assert worst < TOL, worst
    # 1 mm penetration of the collision radius (one sample) against the buffer at the surface
    u = np.array([0.165, 0.0, -0.01 - 0.015, 0.0, 1.2, 0.0])
    col = 1e3 * keepout_penalty(u, centers, rp + 0.001, dL, 1e-3, samples=(0.0,))[0]
    print(f"3. keepout layers: values and onset OK, gradients rel. err {worst:.1e}; collision layer at 1 mm "
          f"penetration / buffer at the surface = {col / 1e-5:.0f}")


def check_command_penalty(scale=None):
    M, k = 50, 6
    centers, rp, dL = np.array([[0.08, -0.069], [0.165, -0.01]]), np.array([0.015, 0.015]), 0.01
    u0 = np.array([0, 0, 0, 0, -1.2, 0, 0.16, 0.0, -0.035, 0.0, 1.2, 0.0])
    pen = T.CommandPenalty({
        "collision": T.BoundaryPenalty(centers, rp + 0.001, dL, 1e-3, 1e3, 1.0 / M),
        "near": T.NearPenalty(centers, rp, dL, 2.0, 1e-5, 1.0 / M),
        "plane": T.PlanarPenalty(u0[6:], 1.0, 0.04, 0.01, 1.0 / M)})
    v = u0[6:] + rng.normal(size=6) * [0.003, 0.01, 0.003, 0.1, 0.1, 0.1]
    l, g, _ = pen(v)
    e = rel(g, fd_grad(lambda x: pen(x)[0], v))
    assert e < TOL and abs(l - sum(t(v)[0] for t in pen.terms.values())) < 1e-18, e
    param = T.NetRates(M, k, hidden=8, seed=1, scale=scale)
    xi = param.get() + 0.3 * rng.normal(size=param.P)
    dlam = 1.0 / M

    def L(x):
        return pen.sequence(T.commands(u0, param.rates(x), 6, dlam)[:, 6:])[0]
    _, B, _ = pen.sequence(T.commands(u0, param.rates(xi), 6, dlam)[:, 6:])
    g_rev = param.vjp(xi, dlam * np.cumsum(B[::-1], axis=0)[::-1])
    acc = T.OnlineGradient(None, param, xi, u0, 6, None, dlam, M, boundary=pen)
    for j in range(M):
        acc[j]
    dirs = rng.normal(size=(4, param.P))
    worst = 0.0
    for dvec in dirs:
        dvec /= np.linalg.norm(dvec)
        h = 1e-5
        fd = (L(xi + h * dvec) - L(xi - h * dvec)) / (2 * h)
        worst = max(worst, abs(g_rev @ dvec - fd) / max(abs(fd), 1e-300), abs(acc.zeta @ dvec - fd) / max(abs(fd), 1e-300))
    assert abs(acc.L_bnd - L(xi)) < 1e-15 * max(1.0, L(xi)) + 1e-18
    assert worst < 1e-5, worst
    print(f"{'6b' if scale is not None else '4.'} command loss (collision + near + plane)"
          f"{', rate_scale ' + str(np.asarray(scale).tolist()) if scale is not None else ''}: dl/du rel. err {e:.1e}; "
          f"dL/dxi reverse and online against central differences: rel. err {worst:.1e}")


def check_state_limits():
    class Env:
        deltaL = 0.01

        @staticmethod
        def positions(q):
            return q
    X = np.zeros((31, 3))
    X[:, 0] = np.arange(31) * 0.01
    assert PT.state_violation(Env, X, 0.005, 0.015) is None
    Y = X.copy()
    Y[10:, 0] += 0.0001                        # one edge 1 % longer
    assert abs(T.edge_stretch(Y, 0.01) - 0.01) < 1e-12 and PT.state_violation(Env, Y, 0.005, None) == "stretch"
    Y = X.copy()
    Y[15, 1] = 0.02
    assert PT.state_violation(Env, Y, None, 0.015) == "out_of_plane"
    assert PT.state_violation(Env, Y, None, None) is None
    m = PT.dof_mask(["x", "z", "phi"])
    assert m.tolist() == [True, False, True, False, True, False]
    print("5. stretch / out-of-plane rejection and the dof mask: OK")


SCALE = np.array([1.0, 1.0, 1.0, 10.0, 10.0, 10.0])


def check_rate_scale_network():
    M, k = 40, 6
    assert np.array_equal(T.rate_scale_vector({"position": 1.0, "angle": 10.0}, k), SCALE)
    assert T.rate_scale_vector(None, k) is None
    plain, scaled = T.NetRates(M, k, hidden=8, seed=3), T.NetRates(M, k, hidden=8, seed=3, scale=SCALE)
    xi = plain.get() + 0.3 * rng.normal(size=plain.P)
    G = rng.normal(size=(M, k))
    assert np.allclose(scaled.rates(xi), plain.rates(xi) * SCALE, rtol=1e-15, atol=0)
    assert np.allclose(scaled.rate_at(xi, 7), plain.rate_at(xi, 7) * SCALE, rtol=1e-15, atol=0)
    assert np.allclose(scaled.rate_jacobian(xi, 7), SCALE[:, None] * plain.rate_jacobian(xi, 7), rtol=1e-15, atol=0)
    assert np.allclose(scaled.vjp(xi, G), plain.vjp(xi, G * SCALE), rtol=1e-13, atol=0)
    g = scaled.vjp(xi, G)
    e_vjp = rel(g, fd_grad(lambda x: float(np.sum(G * scaled.rates(x))), xi, h=1e-6))
    Gk = np.zeros((M, k))
    Gk[7] = G[7]
    e_jac = rel(scaled.vjp(xi, Gk), G[7] @ scaled.rate_jacobian(xi, 7))
    R = np.zeros((M, k))
    R[: M // 2] = [0.02, 0.0, 0.05, 0.0, 0.4, 0.0]        # a polyline: rates, then a hold
    wide = T.NetRates(M, k, hidden=64, seed=3, scale=SCALE)      # 64: room for the jump features
    xi_fit, fit = wide.from_piecewise_rates(R)
    e_fit = float(np.abs(np.cumsum(wide.rates(xi_fit) - R, axis=0) / M).max())
    assert e_vjp < TOL and e_jac < 1e-12 and e_fit < 1e-8, (e_vjp, e_jac, e_fit)
    print(f"6a. rate_scale {SCALE.tolist()}: rates / Jacobian / vjp = unscaled x scale; vjp vs central "
          f"differences rel. err {e_vjp:.1e}; vjp vs Jacobian {e_jac:.1e}; piecewise fit {e_fit:.1e} m")


def p1_rollout():
    """The P1 scene (Newton tol x1e-3), the scaled network at a motion that
    puts the rod on both pegs, its rollout and a target it misses by 5 mm."""
    import warnings
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import train_path as TP
    warnings.simplefilter("ignore", UserWarning)
    cfg = TP.experiment_config(Path(__file__).resolve().parents[2] / "configs" / "task_path_P1_planar30.yaml")
    env, cp = TP.make_env(cfg)
    env.tol *= 1e-3
    u0 = TP.initial_control(cfg)
    M = env.Nsteps
    param = T.make_parameterization("net", M, 6, hidden=64, seed=0, rate_scale=cfg.train.rate_scale)
    assert np.array_equal(param.scale, SCALE)
    R = np.zeros((M, 6))
    R[:, [0, 2, 4]] = [-0.04, -0.03, -0.12]             # left, down, turning: the rod onto the pegs
    xi0, _ = param.from_piecewise_rates(R)
    xi0 = xi0 + 1e-3 * np.random.default_rng(0).normal(size=param.P)
    U = T.commands(u0, param.rates(xi0), 6, 1.0 / M)
    res = T.rollout(env, cp, U, keep_J="none", keep_q="all")
    assert res["ok"], res["reason"]
    mids = np.array([env.positions(q)[env.mid_node] for q in res["q_list"]])
    ref = mids + np.array([0.004, 0.0, -0.003])          # a target the rollout misses by 5 mm
    return env, cp, u0, param, xi0, res, T.MidTracking(ref, env.mid_node)


def fd_rollout(ev, xi0, base, loss, h=1e-6, n=4):
    """Largest ``|g.d - fd| / |g|`` of the reverse (``base``) and online gradients
    along ``n`` random directions, ``fd`` the central difference of ``loss(res)``."""
    g_r = base["g"]
    on = T.Evaluator(ev.env, ev.checkpoint, ev.param, ev.u0, ev.k_end, objective=ev.objective,
                     grad_method="state", grad_impl="online", ws_bounds=ev.ws_bounds, workspace=ev.workspace,
                     reject_snap=True, stop_rms=-1, max_rollouts=10 ** 6, max_failures=10 ** 6, verbose=False,
                     state_penalty=ev.state_penalty, stability_penalty=ev.stability_penalty)
    e_o = on(xi0)
    if ev.workspace == "project":                  # the online commands are the projected ones too
        assert np.abs(e_o["U"] - base["U"]).max() < 1e-12
    g_o = e_o["g"]
    worst = 0.0
    d_rng = np.random.default_rng(1)
    for _ in range(n):
        d = d_rng.normal(size=ev.param.P)
        d /= np.linalg.norm(d)
        L = []
        for sgn in (1, -1):
            _, r = ev.rollout_xi(xi0 + sgn * h * d)
            assert r["ok"] and r["snap_steps"] == base["res"]["snap_steps"], r["reason"]
            L.append(loss(r))
        fd = (L[0] - L[1]) / (2 * h)
        worst = max(worst, abs(g_r @ d - fd) / np.linalg.norm(g_r), abs(g_o @ d - fd) / np.linalg.norm(g_o))
    return worst, np.linalg.norm(g_o - g_r) / np.linalg.norm(g_r)


def check_rate_scale_rollout():
    env, cp, u0, param, xi0, _, obj = p1_rollout()

    def mk(impl):
        return T.Evaluator(env, cp, param, u0, 6, objective=obj, grad_method="state", grad_impl=impl,
                           ws_bounds=None, reject_snap=True, max_rollouts=10 ** 6, max_failures=10 ** 6,
                           verbose=False)
    ev = mk("reverse")
    base = ev(xi0)
    assert base["ok"], base["reason"]
    touched = [o is not None for o in base["res"]["onset"]]
    worst, gap = fd_rollout(ev, xi0, base, lambda r: ev.objective(env, r, ev.dlam)[0])
    assert worst < TOL, worst
    print(f"6c. P1 rollout, rate_scale {SCALE.tolist()} (pegs touched {touched}, slips {base['res']['slips']}): "
          f"state gradient, reverse and online, vs central differences: max |g.d - fd| / |g| = {worst:.1e}; "
          f"|g_online - g_reverse| / |g| = {gap:.1e}")


def check_state_penalty():
    env, cp, u0, param, xi0, res, _ = p1_rollout()
    pegs = T.pegs_of(env)
    # the onsets at half the rollout's largest penetration and stretch, so both terms act
    pen = max(max(p.report(q)["max_penetration"] for p in pegs) for q in res["q_list"])
    eps = max(T.edge_stretch(env.positions(q), env.deltaL) for q in res["q_list"])
    assert pen > 0 and eps > 0, (pen, eps)
    # (0.6 of the stretch: at 0.5 an edge of the test state sits 5e-10 from the onset, inside the
    # central difference's reach; the kink of h is a test artifact there)
    sp = T.StatePenalty(pegs, env.nv, env.deltaL, penetration={"onset": 0.5 * pen, "weight": 1000.0},
                        stretch={"onset": 0.6 * eps, "weight": 1000.0})
    # h at the onset: value and slope 0 (C1), quadratic above
    one = T.StatePenalty([], 2, 1.0, stretch={"onset": 3e-3, "weight": 1.0})
    h = lambda e: one.state_terms(np.array([0, 0, 0, 1.0 + e, 0, 0]))  # noqa: E731
    v0, g0 = h(3e-3)
    v1, _ = h(3e-3 + 1e-4)
    assert v0["stretch"] < 1e-30 and np.abs(g0["stretch"]).max() < 1e-12 and abs(v1["stretch"] - 1e-8) < 1e-15
    # each term's gradient in the node positions against central differences, at its largest state
    errs, sums = [], []
    for name in ("pen", "stretch"):
        k = int(np.argmax([sp.state_terms(q)[0][name] for q in res["q_list"]]))
        q = np.asarray(res["q_list"][k], dtype=float)
        val, grad = sp.state_terms(q)
        assert val[name] > 0, name
        f = lambda x: sp.state_terms(np.concatenate([x, q[3 * env.nv:]]))[0][name]  # noqa: E731
        errs.append(rel(grad[name], fd_grad(f, q[:3 * env.nv], h=1e-9)))
        sums.append(f"{name} {val[name]:.1e} at step {k + 1}")
    assert max(errs) < TOL, errs
    # through the network, the penalties alone: the target is the rollout's own mid node path
    # (task loss and gradient 0 at xi0), reverse and online
    mids = np.array([env.positions(q)[env.mid_node] for q in res["q_list"]])
    ev = T.Evaluator(env, cp, param, u0, 6, objective=T.MidTracking(mids, env.mid_node), grad_method="state",
                     ws_bounds=None, reject_snap=True, stop_rms=-1, max_rollouts=10 ** 6, max_failures=10 ** 6,
                     verbose=False, state_penalty=sp)
    base = ev(xi0)
    assert base["ok"], base["reason"]

    def total(r):
        return ev.objective(env, r, ev.dlam)[0] + sum(sp(env, r["q_list"], ev.dlam)[0].values())
    assert abs(total(base["res"]) - base["loss"]) <= 1e-12 * base["loss"]
    worst, gap = fd_rollout(ev, xi0, base, total)
    assert worst < TOL, worst
    print(f"8. state penalties (onsets {0.5 * pen * 1e3:.3f} mm / {0.6 * eps * 100:.5f} %, weights 1000): "
          f"C1 at the onset; sum h {', '.join(sums)}, dh/dx vs central "
          f"differences rel. err {max(errs):.1e}; P1 rollout (L_task {base['loss_task']:.2e}, L_pen "
          f"{base['loss_pen']:.2e}, L_stretch {base['loss_stretch']:.2e}): state gradient, reverse and online, "
          f"vs central differences: max |g.d - fd| / |g| = {worst:.1e}; |g_online - g_reverse| / |g| = {gap:.1e}")


def check_projection():
    env, cp, u0, param, xi0, res, obj = p1_rollout()
    U = T.commands(u0, param.rates(xi0), 6, 1.0 / env.Nsteps)
    V = U[:, 6:]
    # a box that clips x and phi over the second half of the motion (both decrease)
    lo, hi = np.full(6, -np.inf), np.full(6, np.inf)
    lo[0] = 0.5 * (V[0, 0] + V[-1, 0])
    lo[4] = 0.5 * (V[0, 4] + V[-1, 4])
    assert min(np.abs(V[:, 0] - lo[0]).min(), np.abs(V[:, 4] - lo[4]).min()) > 1e-5    # no step on the kink
    Up, free = T.project_commands(U, 6, (lo, hi))
    n_clip = int((~free).sum())
    assert n_clip > 100 and Up[:, 6:][:, [0, 4]].min(axis=0).tolist() == [lo[0], lo[4]]
    ev = T.Evaluator(env, cp, param, u0, 6, objective=obj, grad_method="state", ws_bounds=(lo, hi),
                     workspace="project", reject_snap=True, stop_rms=-1, max_rollouts=10 ** 6,
                     max_failures=10 ** 6, verbose=False)
    base = ev(xi0)
    assert base["ok"], base["reason"]
    assert np.abs(base["U"] - Up).max() == 0.0 and base["res"]["ws_projected"] > 0
    worst, gap = fd_rollout(ev, xi0, base, lambda r: ev.objective(env, r, ev.dlam)[0])
    assert worst < TOL, worst
    print(f"9. workspace projection: {n_clip} clipped components (x and phi, second half), the rollout of the "
          f"clipped commands; state gradient through the clip, reverse and online, vs central differences: "
          f"max |g.d - fd| / |g| = {worst:.1e}; |g_online - g_reverse| / |g| = {gap:.1e}")


def check_margin_and_robust_step():
    import train_path as TP
    env, cp, u0, param, xi0, res, _ = p1_rollout()
    U = T.commands(u0, param.rates(xi0), 6, 1.0 / env.Nsteps)
    fi = env.free_index
    lam = []
    r = T.rollout(env, cp, U, keep_J="none", min_eig=True,
                  on_step=lambda k, info, u: lam.append(np.linalg.eigvalsh(info["J"][np.ix_(fi, fi)])[0]))
    k = int(np.argmin(lam))
    assert r["min_stiffness_eig"] == lam[k] and r["min_stiffness_step"] == k + 1
    above = T.rollout(env, cp, U, keep_J="none", stability_margin=0.99 * lam[k])
    below = T.rollout(env, cp, U, keep_J="none", stability_margin=1.01 * lam[k])
    first = int(np.flatnonzero(np.array(lam) < 1.01 * lam[k])[0])
    assert above["ok"] and not below["ok"] and below["reason"] == f"stability margin at step {first}"
    # the robustness step: the commands move by the asked amount
    S = {"u0": u0, "param": param, "k_end": 6, "M": env.Nsteps}
    d = np.random.default_rng(3).normal(size=param.P)
    d /= np.linalg.norm(d)
    eps = TP.command_step_eps(S, xi0, 1e-5)(d)
    moved = np.abs(TP.commands_of(S, xi0 + eps * d) - TP.commands_of(S, xi0))[:, 6:].max()
    assert abs(moved / 1e-5 - 1.0) < 1e-3, moved
    print(f"10. stability margin: smallest eigenvalue of J_ff {lam[k]:.3g} at step {k + 1} (eigvalsh); a margin "
          f"1 % below it passes, 1 % above fails at step {first + 1}; robustness step: the commands move "
          f"{moved * 1e6:.4f} um / urad for 10 (eps {eps:.3g})")


def check_stability_penalty():
    # (a) a synthetic Hessian J(q) = M + C q, not symmetric and not the Jacobian of anything (as the
    # rod's assembled J), the eigenvalues those of sym(J_ff); cases: separated, near-crossing,
    # degenerate, one at the onset
    n, onset = 7, 4e-6
    free = np.arange(1, n)                                  # DOF 0 plays a clamped one
    r = np.random.default_rng(5)
    Q = np.linalg.qr(r.normal(size=(n - 1, n - 1)))[0]
    C = 2e-7 * r.normal(size=(n, n, n))
    asym = 1e-8 * r.normal(size=(n, n))
    sp = T.StabilityPenalty(onset, 1.0)
    errs = {}
    for case, low in (("separated", (1e-6, 2.5e-6)), ("near-crossing", (2e-6, 2.000002e-6)),
                      ("degenerate", (2e-6, 2e-6)), ("at the onset", (2e-6, onset))):
        M = np.zeros((n, n))
        M[np.ix_(free, free)] = Q @ np.diag([*low, 1e-5, 2e-5, 4e-5, 8e-5]) @ Q.T
        M[0, 0] = 1e-3
        M = M + asym - np.diag(np.diag(asym))

        def hess(x):
            return M + C @ x
        q = np.zeros(n)
        val, grad, lam = sp.terms(hess(q), q, free, hess)
        f = lambda x: sp.value(hess(x)[np.ix_(free, free)])  # noqa: E731
        fd = fd_grad(f, q, h=1e-6)
        errs[case] = rel(grad, fd) if np.any(fd) else float(np.abs(grad).max())
    assert max(errs.values()) < 1e-6, errs
    # (b) the screening: no eigenvalue below the onset, nothing computed; the eigenpairs below it otherwise
    env, cp, u0, param, xi0, res, _ = p1_rollout()
    fi = env.free_index
    lam = []
    T.rollout(env, cp, T.commands(u0, param.rates(xi0), 6, 1.0 / env.Nsteps), keep_J="none",
              on_step=lambda k, info, u: lam.append(np.linalg.eigvalsh(
                  0.5 * (info["J"][np.ix_(fi, fi)] + info["J"][np.ix_(fi, fi)].T))))
    lam = np.array(lam)
    on = 1.5 * lam[:, 0].min()                              # a few steps and modes below it
    sp = T.StabilityPenalty(on, 1e-4)
    n_act = int((lam < on).sum())
    # (c) through the network, the penalty alone (the target the rollout's own mid node path), reverse and online
    mids = np.array([env.positions(q)[env.mid_node] for q in res["q_list"]])
    ev = T.Evaluator(env, cp, param, u0, 6, objective=T.MidTracking(mids, env.mid_node), grad_method="state",
                     ws_bounds=None, reject_snap=True, stop_rms=-1, max_rollouts=10 ** 6, max_failures=10 ** 6,
                     verbose=False, stability_penalty=sp)
    base = ev(xi0)
    assert base["ok"] and base["loss_stab"] > 0, base["reason"]
    v_direct = 1e-4 / env.Nsteps * float(np.sum(((on - lam[lam < on]) / on) ** 2))
    assert abs(base["loss_stab"] - v_direct) <= 1e-6 * v_direct, (base["loss_stab"], v_direct)  # eig precision
    # the reference is the limit here: the eigenvalues of J (entries to 6e4 N/m) carry ~1e-10 of rounding,
    # so a central difference of L_stab through rollouts is good to ~1e-3 at best (h = 1e-5; 1e-6 and 1e-7
    # scatter by 1 and 10 %; a 100x tighter Newton tolerance does not change that) -- (a) is the 1e-6 test
    worst, gap = fd_rollout(ev, xi0, base, lambda r: ev.objective(env, r, ev.dlam)[0] + r["stab"]["L"], h=1e-5)
    assert worst < 1e-3 and gap < 1e-6, (worst, gap)
    print("11. stability penalty: synthetic J (not symmetric, not a Jacobian), d sum h / dq vs central differences: "
          + ", ".join(f"{k} {v:.1e}" for k, v in errs.items())
          + f"; P1 rollout (onset {on:.3g}, {n_act} eigenvalues below it over the steps, L_stab "
          f"{base['loss_stab']:.3g} = the full spectrum's): state gradient, reverse and online, vs central "
          f"differences (h 1e-5, the reference good to ~1e-3): max |g.d - fd| / |g| = {worst:.1e}; "
          f"|g_online - g_reverse| / |g| = {gap:.1e}")


def check_slip_rule():
    from continuation import split_slips

    class Env:
        newton_cfg = {"slip_energy": 1e-3, "slip_mid_jump": 0.5e-3 / 0.3}
        rod_length = 0.3
        n_pos = 6
        W = np.array([0, 0, -1.0, 0, 0, -1.0])            # m g = 2 N: m g L = 0.6 J
    small = {"kind": "descent", "energy_drop": 5e-4, "mid_jump": 4e-4}
    big_e = {"kind": "descent", "energy_drop": 7e-4, "mid_jump": 1e-4}
    big_m = {"kind": "descent", "energy_drop": 1e-6, "mid_jump": 6e-4}
    jump = {"kind": "jump", "energy_drop": 0.0}
    snaps, slips = split_slips(Env, [small, big_e, big_m, jump])
    assert slips == [small] and snaps == [big_e, big_m, jump]
    # the plane condition: |y| > 1 mm right after the descent or at the end of the step makes a snap
    Env.newton_cfg = {"slip_energy": 1e-3, "slip_mid_jump": 0.5e-3 / 0.3, "slip_out_of_plane": 1e-3 / 0.3}
    flat, lifted = dict(small, max_abs_y=5e-4), dict(small, max_abs_y=2e-3)
    q_flat, q_up = np.array([0, 0, 0, 0, 5e-4, 0.0]), np.array([0, 0, 0, 0, 3e-3, 0.0])
    assert split_slips(Env, [flat, lifted], q_end=q_flat) == ([lifted], [flat])
    assert split_slips(Env, [flat], q_end=q_up) == ([flat], [])
    Env.newton_cfg = {}
    assert split_slips(Env, [small]) == ([small], [])
    print("7. slip rule: below both thresholds a slip, above either a snap, none set all snaps; "
          "with the plane condition a node beyond 1 mm of y = 0 (after the descent or at the step's end) "
          "makes it a snap: OK")


if __name__ == "__main__":
    check_arc()
    check_gripper_path()
    check_keepout_layers()
    check_command_penalty()
    check_state_limits()
    check_rate_scale_network()
    check_command_penalty(SCALE)
    check_slip_rule()
    check_rate_scale_rollout()
    check_state_penalty()
    check_projection()
    check_margin_and_robust_step()
    check_stability_penalty()
    print("all checks passed")
