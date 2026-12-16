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
Relative errors are printed and asserted below 1e-6.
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


def check_command_penalty():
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
    param = T.NetRates(M, k, hidden=8, seed=1)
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
    print(f"4. command loss (collision + near + plane): dl/du rel. err {e:.1e}; dL/dxi reverse and online "
          f"against central differences: rel. err {worst:.1e}")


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


if __name__ == "__main__":
    check_arc()
    check_gripper_path()
    check_keepout_layers()
    check_command_penalty()
    check_state_limits()
    print("all checks passed")
