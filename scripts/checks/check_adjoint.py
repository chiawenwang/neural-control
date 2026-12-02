"""Validate the adjoint gradients of the trajectory optimizer (src/traj_opt.py).

Run this after touching src/implicit_grad_tools.py, the boundary map
(SimulatorEnv_3D.boundary_jacobian / pose_to_boundary) or the stepping::

    python scripts/checks/check_adjoint.py [--quick]

NumPy only.  Checks, in order:
  a. boundary_jacobian(u) against finite differences of pose_to_boundary, at
     a committed state, both ends, end elevations ~0, ~0.5 and ~-0.5 rad
  b. one step from an equilibrium with slack: dx_free/du = S B against
     central differences of the re-solved equilibrium, all 12 columns (at the
     settled start the ends are one rod length apart -- a taut sagging rod,
     whose response to x_r goes like sqrt(slack), so the differences' own
     truncation error would be ~1e-5 there)
  c. whole rollouts (paper Sec. VII-B): the directional derivative g . d of
     the state-based gradient along 4 random unit directions d against the
     central difference of the rollout loss, h = 1e-6, Newton tolerance
     tightened 1e-3, the perturbed rollouts on the same branch:
       - task_shape_pegs_3d, terminal shape, DirectRates
       - task_shape_pegs_3d, terminal shape, NetRates (1-64-64-6 tanh; covers
         NetRates.vjp)
       - task_path_peg_3d, trajectory objective (MidTracking), DirectRates
     The frozen-tangent proxy is reported, not asserted.
  d. the state gradient across the quasi-static stepping (paper Prop. 1),
     terminal objective, example_3d (nv = 21): one rollout whose steps
     the stepping subdivides (Newton capped at 10 iterations; no snap), and one
     that turns the end tangent of a buckled arch down so the arch snaps
     through mid-rollout.  (The old check_grad_method substep case -- compress
     0.3 m in 3 steps, cap 40 -- now snaps at a fold where a 1e-6 change of the
     motion makes the step fail, so it cannot serve as a branch check.)  The perturbed rollouts must end on
     the base rollout's final branch; where they snap may move and is reported.
  e. adjoint solves under a terminal objective: one for the state method, M
     for the proxy
  f. the proxy entry by entry against B_j^T S_j^T (a_j + ... + a_M) assembled
     with S_j = -J_ff^{-1} J_fb formed explicitly (terminal and trajectory
     objectives), to the round-off of the problem, eps * cond(J_ff)

The online gradient (train.grad_impl: online; paper Sec. IV-D, Algorithm 1):
  c, d also compare the online gradient with the same central differences
  g. Experiment A: online against reverse on the same parameters and start --
     loss, every step's state and command, snap flags, feasibility, gradient:
     terminal and trajectory objectives, without contact and with pegs, a
     terminal objective with a mid-rollout snap, NetRates and DirectRates
  h. Experiment B: the work counters of both implementations on the same
     rollouts (online: no adjoint factorization, no predictor factorization);
     the adjoint uses each step's own stability-check factor (same uid), and
     that factor is of the step's returned J_ff (|L L^T - J_ff| / |J_ff|) for
     main solves, subdivided steps and energy descents
  i. Experiment D (report only): tracemalloc peak memory of both
     implementations for M = 50, 100, 200 (online without recording)

The keepout penalty (train.keepout: penalty):
  j. contact.keepout_penalty against central differences (h = 1e-7) at 20
     poses, and against gripper_keepout (a sample inside => a hit; how far the
     samples' clearance exceeds the clamp edge's); then whole rollouts as in
     c. with a BoundaryPenalty whose radius the straight move grazes (1 eps
     inside): g . d of L_task + L_bnd, reverse and online, against central
     differences (NetRates, DirectRates, EndPose; terminal and trajectory),
     and the boundary part of the gradient, proxy against state; and the
     threshold: no stop while the final clamp edge is inside the keepout with
     every sample outside it, a stop once the edge is clear (reverse, online)

Removed with the pipe task (2026-11-28): the one-clamped-end pipe scene, whose
state gradient was off from the converged central differences by 1.4e-4
relative; the cause was not found.

The motions are straight moves of the right gripper (r_k = du for every
step), so the rollouts touch the pegs; each target is the result
of a 5 % longer move, so the loss is not zero.  Nothing depends on stored
target files.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]          # scripts/checks/ -> repository root
sys.path.insert(0, str(_ROOT / 'src'))

from blas_threads import limit_blas_threads
limit_blas_threads()

import numpy as np

import traj_opt as T
from config import load_config
from env_factory import build_env, reset_env, initial_control
from SimulatorEnv_3D import SimulatorEnv_3D, boundary_jacobian

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--quick", action="store_true", help="2 directions instead of 4")
args = ap.parse_args()
warnings.simplefilter("ignore", UserWarning)

TOL_FD = 1e-7          # state vs central differences of the rollout, relative
H_FD = 1e-6            # step along a unit direction
TOL_FACTOR = 1e-3      # Newton tolerance tightening
N_DIR = 2 if args.quick else 4

results = []


def report(name, err, tol):
    ok = err < tol
    results.append(ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {name:62s} {err:.3e}  (tol {tol:g})")


def rel(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


NEWTON_ON = dict(load_config().newton)
NEWTON_ON["initial_equilibrium"] = False
ROD = dict(nv=15, rod_length=1.0, R_outer=0.003, r_inner=0.0, E_al=2e9, rho_al=1200,
           max_newton_iter=2000)


def pose(p_l, a_l, p_r, a_r):
    return np.array(list(p_l) + list(a_l) + list(p_r) + list(a_r), dtype=float)


def drive(env, u_from, u_to, n):
    ok = True
    for j in range(1, n + 1):
        _, _, info = env.step(u_from + (j / n) * (u_to - u_from))
        ok &= bool(info["converged"]) and info["stable"] is not False
    return ok


# ------------------------------------------------------------------ a
print("\na. boundary_jacobian(u) vs finite differences of pose_to_boundary (committed state)")
for ph in (0.0, 0.5, -0.5):
    env = SimulatorEnv_3D(**ROD, newton_cfg=NEWTON_ON)
    env.reset()
    u = pose([0, 0, 0], [0.2, ph, 0.3], [0.85, 0.1, 0.05], [0.4, -ph, -0.5])
    ok = drive(env, env._rest_control(), u, 8)
    B = boundary_jacobian(u, env.deltaL)
    h = 1e-7
    Bf = np.stack([(env._control_node_from_pose(u + h * e) - env._control_node_from_pose(u - h * e))
                   / (2 * h) for e in np.eye(12)], 1)
    print(f"       ph_l = {ph:+.1f}, ph_r = {-ph:+.1f} (reached and committed: {ok}); "
          f"theta rows: dth/dth_l {Bf[12, 3]:+.9f} (sin {np.sin(ph):+.9f}), "
          f"dth/dth_r {Bf[13, 9]:+.9f} (sin {np.sin(-ph):+.9f})")
    report(f"ph = {ph:+.1f}: position rows (12 x 12)", float(np.abs(B[:12] - Bf[:12]).max()), 1e-6)
    report(f"ph = {ph:+.1f}: theta rows (2 x 12)", float(np.abs(B[12:] - Bf[12:]).max()), 1e-6)

# ------------------------------------------------------------------ b
print("\nb. one step from an equilibrium with slack: dx_free/du = S B vs re-solved central differences")
cfg = load_config(_ROOT / "configs" / "example_3d.yaml")
cfg["workspace"]["enabled"] = False
env = build_env(cfg)
reset_env(env, cfg)
env.tol *= TOL_FACTOR
u0 = initial_control(cfg)
env.settle(u0)
ub = u0.copy()
ub[6:12] += [-0.1, 0.05, 0.05, 0.2, 0.1, 0.3]
drive(env, u0, ub, 5)
info = {"stable": env._last_J is not None}
st = env.get_state()
J = env._last_J
fr, fx = env.free_index, env.fixed_index
S = -np.linalg.solve(J[np.ix_(fr, fr)], J[np.ix_(fr, fx)])
G = S @ boundary_jacobian(ub, env.deltaL)
Gf = np.zeros_like(G)
h = 1e-5
for i in range(12):
    q = []
    for sgn in (1, -1):
        env.set_state(st)
        _, _, inf = env.step(ub + sgn * h * np.eye(12)[i])
        q.append(inf["q"][fr])
    Gf[:, i] = (q[0] - q[1]) / (2 * h)
pos = fr < env.n_pos
print(f"       example_3d, nv = {env.nv}, right end moved by {ub[6:12] - u0[6:12]} from u0 "
      f"(stable {info['stable']}); h = {h:g}; |dx/du| max {np.abs(G).max():.3e}")
report("position rows, all 12 columns", rel(G[pos], Gf[pos]), 1e-6)
report("theta rows, all 12 columns", rel(G[~pos], Gf[~pos]), 1e-6)
report("left-end columns (0-5)", rel(G[:, :6], Gf[:, :6]), 1e-6)
report("right-end columns (6-11)", rel(G[:, 6:], Gf[:, 6:]), 1e-6)


# ------------------------------------------------------------------ c / d
#: Frozen scene configs of c. and g. (configs/ as of commit 03dcaf3): the checks do not
#: follow the task configs, which change with the scene design.
FIXTURES = _ROOT / "scripts" / "checks" / "fixtures"


def scene(config):
    """Environment settled at the config's initial control: ``(cfg, env, checkpoint, u0)``;
    ``config`` is a frozen copy in scripts/checks/fixtures/."""
    cfg = load_config(FIXTURES / config)
    cfg["workspace"]["enabled"] = False
    env = build_env(cfg)
    reset_env(env, cfg)
    env.tol *= TOL_FACTOR
    u0 = initial_control(cfg)
    info = env.settle(u0)
    if not info["converged"] or info["stable"] is False:
        raise RuntimeError(f"{config}: no stable equilibrium at u0")
    return cfg, env, env.get_state(), u0


def straight_rates(M, du):
    return np.tile(np.asarray(du, dtype=float), (M, 1))


def final_state(env, cp, u0, R, reject_snap=False):
    U = T.commands(u0, R, 6, 1.0 / len(R))
    res = T.rollout(env, cp, U, keep_J="last", reject_snap=reject_snap)
    if not res["ok"]:
        raise RuntimeError(f"target rollout failed: {res['reason']}")
    return res


def gradient_check(tag, env, cp, u0, param, xi0, objective, reject_snap, proxy=True, contact=None):
    """g . d of the state (and proxy) gradient against central differences of the loss."""
    t0 = time.time()
    mk = lambda gm: T.Evaluator(env, cp, param, u0, 6, objective=objective, grad_method=gm,  # noqa: E731
                                jac_reg=0.0, ws_bounds=None, reject_snap=reject_snap,
                                max_rollouts=10 ** 6, max_failures=10 ** 6, verbose=False)
    ev_s = mk("state")
    base = ev_s(xi0)
    if not base["ok"]:
        raise RuntimeError(f"{tag}: base rollout failed: {base['reason']}")
    res0 = base["res"]
    g_s = base["g"]
    g_o = T.Evaluator(env, cp, param, u0, 6, objective=objective, grad_method="state",
                      grad_impl="online", ws_bounds=None, reject_snap=reject_snap,
                      max_rollouts=10 ** 6, max_failures=10 ** 6, verbose=False)(xi0)["g"]
    g_p = mk("proxy")(xi0)["g"] if proxy else None
    X0 = env.positions(res0["q_list"][-1])
    print(f"       {tag}: M = {len(res0['q_list'])}, nv = {env.nv}, L = {base['loss']:.6e}, "
          f"snaps at {res0['snap_steps'] or 'none'}, max substeps {res0['max_substeps']}, "
          f"|g| = {np.linalg.norm(g_s):.3e}" + (f", contact: {contact(res0)}" if contact else ""))

    rng = np.random.default_rng(1)
    e_g, e_f, ep_g, ep_f, eo_g, eo_f, same = [], [], [], [], [], [], True
    for j in range(N_DIR):
        d = rng.normal(size=xi0.size)
        d /= np.linalg.norm(d)
        L = []
        for sgn in (1, -1):
            U, res = ev_s.rollout_xi(xi0 + sgn * H_FD * d)
            if not res["ok"]:
                raise RuntimeError(f"{tag}: perturbed rollout failed: {res['reason']}")
            same &= (res["snap_steps"] == res0["snap_steps"]
                     and float(np.abs(env.positions(res["q_list"][-1]) - X0).max()) < 1e-4)
            L.append(ev_s.objective(env, res, ev_s.dlam)[0])
        fd = (L[0] - L[1]) / (2 * H_FD)
        gd_s = float(g_s @ d)
        e_g.append(abs(gd_s - fd) / np.linalg.norm(g_s))
        eo_g.append(abs(float(g_o @ d) - fd) / np.linalg.norm(g_o))
        # the |fd| measure only where fd is not small against |g| (as in d.)
        big = abs(fd) >= 1e-2 * np.linalg.norm(g_s)
        if big:
            e_f.append(abs(gd_s - fd) / abs(fd))
            eo_f.append(abs(float(g_o @ d) - fd) / abs(fd))
        line = f"         d{j}: fd {fd:+.10e}   state {gd_s:+.10e}"
        if proxy:
            gd_p = float(g_p @ d)
            ep_g.append(abs(gd_p - fd) / np.linalg.norm(g_p))
            ep_f.append(abs(gd_p - fd) / max(abs(fd), 1e-300))
            line += f"   proxy {gd_p:+.10e}"
        print(line + ("" if big else "  (|fd| < 0.01 |g|: not asserted)"))
    report(f"{tag}: perturbed rollouts on the base branch", 0.0 if same else 1.0, 0.5)
    report(f"{tag}: state  max |g.d - fd| / |g|", max(e_g), TOL_FD)
    report(f"{tag}: state  max |g.d - fd| / |fd| (|fd| >= 0.01 |g|)", max(e_f) if e_f else 0.0, TOL_FD)
    report(f"{tag}: online max |g.d - fd| / |g|", max(eo_g), TOL_FD)
    report(f"{tag}: online max |g.d - fd| / |fd| (|fd| >= 0.01 |g|)", max(eo_f) if eo_f else 0.0, TOL_FD)
    print(f"         online vs reverse: |g_online - g_reverse| / |g_reverse| = "
          f"{np.linalg.norm(g_o - g_s) / np.linalg.norm(g_s):.3e}")
    if proxy:
        print(f"         proxy (reported only): max |g.d - fd| / |g| = {max(ep_g):.3e}, "
              f"max |g.d - fd| / |fd| = {max(ep_f):.3e}, |g_proxy - g_state| / |g_state| = "
              f"{np.linalg.norm(g_p - g_s) / np.linalg.norm(g_s):.3e}")
    print(f"         ({time.time() - t0:.0f} s)")


print("\nc. whole rollouts: directional derivatives vs central differences "
      f"({N_DIR} directions, h = {H_FD:g}, Newton tol x{TOL_FACTOR:g})")

# -- task_shape_pegs_3d, terminal shape
cfg, env, cp, u0 = scene("task_shape_pegs_3d.yaml")
M = env.Nsteps
du = np.array(cfg.task.shape_targets.P1.du, dtype=float)
R0 = straight_rates(M, du)
tgt = env.positions(final_state(env, cp, u0, 1.05 * R0)["q_list"][-1])
obj = T.TerminalShape(tgt, T.free_nodes(env))
pegs = T.pegs_of(env)
touch = lambda res: [int(o) if o is not None else None for o in res["onset"]]   # noqa: E731
contact_pegs = lambda res: f"first touch at steps {touch(res)}"                # noqa: E731
param = T.DirectRates(M, 6)
gradient_check("pegs / terminal / DirectRates", env, cp, u0, param, param.from_rates(R0)[0], obj,
               False, contact=contact_pegs)
net = T.NetRates(M, 6, hidden=64, seed=0)
xi_net, fit = net.from_rates(R0)
print(f"       NetRates fitted to the straight move: {fit}")
gradient_check("pegs / terminal / NetRates", env, cp, u0, net, xi_net, obj, False,
               contact=contact_pegs)

# -- task_path_peg_3d, trajectory objective
cfg, env, cp, u0 = scene("task_path_peg_3d.yaml")
M = env.Nsteps
du = np.array([-0.125, -0.12, 0.0, 0.0, 0.0, 0.0])
R0 = straight_rates(M, du)
res_t = final_state(env, cp, u0, 1.05 * R0, reject_snap=True)
ref = np.array([env.positions(q)[env.mid_node] for q in res_t["q_list"]])
gradient_check("path / trajectory / DirectRates", env, cp, u0, T.DirectRates(M, 6),
               R0.reshape(-1), T.MidTracking(ref, env.mid_node), True, contact=contact_pegs)


# ------------------------------------------------------------------ d / e / f
import implicit_grad_tools as igt                                        # noqa: E402


def example_scene(M, pre=None, n_pre=20, tight=1e-5):
    """example_3d (nv = 21, an M-step horizon) settled at u0, then ``pre``
    (right-end increment) in n_pre steps.

    The horizon has to be M: traj_opt.Evaluator integrates the rates with
    dlam = 1 / env.Nsteps.  The Newton tolerance is tightened 1e-5 here: at
    1e-3 the snap case's +-h rollouts can fail at the fold instead of snapping.
    """
    cfg = load_config(_ROOT / "configs" / "example_3d.yaml")
    cfg["workspace"]["enabled"] = False
    cfg["rod"]["nv"] = 21
    cfg["rod"]["total_time"] = M * cfg["rod"]["dt"]
    env = build_env(cfg)
    reset_env(env, cfg)
    env.tol *= tight
    u0 = initial_control(cfg)
    env.settle(u0)
    if pre is not None:
        u1 = u0.copy()
        u1[6:] += pre
        if not drive(env, u0, u1, n_pre):
            raise RuntimeError("pre-motion failed")
        u0 = u1
    return env, env.get_state(), u0


def branch_check(tag, env, cp, u0, M, rates, cap=None):
    """State gradient vs central differences on a scripted terminal-objective rollout."""
    t0 = time.time()
    if cap is not None:
        env.max_newton_iter = cap
    R0 = np.tile(np.asarray(rates, float), (M, 1))
    U = T.commands(u0, 1.02 * R0, 6, 1.0 / M)
    res_t = T.rollout(env, cp, U)
    if not res_t["ok"]:
        raise RuntimeError(f"{tag}: target rollout failed: {res_t['reason']}")
    obj = T.TerminalShape(env.positions(res_t["q_list"][-1]), T.free_nodes(env))
    param = T.DirectRates(M, 6)
    ev = T.Evaluator(env, cp, param, u0, 6, objective=obj, grad_method="state", jac_reg=0.0,
                     ws_bounds=None, max_rollouts=10 ** 6, max_failures=10 ** 6, verbose=False)
    xi0 = R0.reshape(-1)
    U0, res0 = ev.rollout_xi(xi0, record=True)
    base = ev(xi0)
    g = base["g"]
    g_o = T.Evaluator(env, cp, param, u0, 6, objective=obj, grad_method="state", grad_impl="online",
                      jac_reg=0.0, ws_bounds=None, max_rollouts=10 ** 6, max_failures=10 ** 6,
                      verbose=False)(xi0)["g"]
    X0 = env.positions(res0["q_list"][-1])
    print(f"       {tag}: M = {M}, substeps per step {res0['rec']['substeps'].tolist()}, snaps at "
          f"{res0['snap_steps'] or 'none'}, L = {base['loss']:.4e}, |g| = {np.linalg.norm(g):.3e}")
    rng = np.random.default_rng(2)
    e_g, e_f, same, snaps, skipped, eo_g, eo_f = [], [], True, [], [], [], []
    j = draws = 0
    while j < N_DIR and draws < 3 * N_DIR:
        draws += 1
        d = rng.normal(size=xi0.size)
        d /= np.linalg.norm(d)
        L, pair = [], []
        for sgn in (1, -1):
            _, res = ev.rollout_xi(xi0 + sgn * H_FD * d, record=True)
            if not res["ok"]:
                break
            pair.append(res)
        if len(pair) < 2:
            # A perturbed rollout the stepping rejects has no finite difference
            # on this branch: skip the direction, say why, draw another.
            skipped.append(res["reason"])
            print(f"         draw {draws}: skipped, a perturbed rollout failed ({res['reason']})")
            continue
        for res in pair:
            same &= float(np.abs(env.positions(res["q_list"][-1]) - X0).max()) < 1e-4
            snaps.append(res["snap_steps"])
            L.append(ev.objective(env, res, ev.dlam)[0])
        fd = (L[0] - L[1]) / (2 * H_FD)
        e_g.append(abs(g @ d - fd) / np.linalg.norm(g))
        eo_g.append(abs(g_o @ d - fd) / np.linalg.norm(g_o))
        if abs(fd) >= 1e-2 * np.linalg.norm(g):
            e_f.append(abs(g @ d - fd) / abs(fd))
            eo_f.append(abs(g_o @ d - fd) / abs(fd))
        print(f"         d{j}: fd {fd:+.10e}   state {g @ d:+.10e}   |g.d - fd| / |fd| "
              f"{abs(g @ d - fd) / max(abs(fd), 1e-300):.2e}"
              + ("" if abs(fd) >= 1e-2 * np.linalg.norm(g) else "  (|fd| < 0.01 |g|: not asserted)"))
        j += 1
    print(f"         snap steps of the perturbed rollouts: {snaps}; directions skipped: {len(skipped)} of {draws}")
    report(f"{tag}: {N_DIR} directions with both perturbed rollouts admissible", abs(j - N_DIR), 0.5)
    report(f"{tag}: perturbed rollouts end on the base's final branch", 0.0 if same else 1.0, 0.5)
    report(f"{tag}: state  max |g.d - fd| / |g|", max(e_g), TOL_FD)
    report(f"{tag}: state  max |g.d - fd| / |fd| (|fd| >= 0.01 |g|)", max(e_f) if e_f else 0.0, TOL_FD)
    report(f"{tag}: online max |g.d - fd| / |g|", max(eo_g), TOL_FD)
    report(f"{tag}: online max |g.d - fd| / |fd| (|fd| >= 0.01 |g|)", max(eo_f) if eo_f else 0.0, TOL_FD)
    print(f"         online vs reverse: |g_online - g_reverse| / |g_reverse| = "
          f"{np.linalg.norm(g_o - g) / np.linalg.norm(g):.3e}")
    print(f"         ({time.time() - t0:.0f} s)")
    return res0


print("\nd. the state gradient across subdivided steps and across a snap-through (terminal objective)")
env, cp, u0 = example_scene(3, pre=np.array([-0.15, 0, 0, 0, 0, 0]))
res_sub = branch_check("substeps (after 0.15 m compression: x -0.1, z +0.05, phi +0.3 per step, "
                       "Newton capped at 10)", env, cp, u0, 3, [-0.1 * 3, 0, 0.05 * 3, 0, 0.3 * 3, 0],
                       cap=10)
report("substeps: the stepping subdivided at least one step",
       0.0 if res_sub["rec"]["substeps"].max() > 1 else 1.0, 0.5)
env, cp, u0 = example_scene(8, pre=np.array([-0.3, 0, 0, 0, 0, 0]))
res_snap = branch_check("snap (arch x_r = 0.7, end tangent turned to phi = -1.5 in 8 steps)",
                        env, cp, u0, 8, [0, 0, 0, 0, -1.5 * 8, 0])
report("snap: a snap-through happened mid-rollout",
       0.0 if res_snap["snap_steps"] and res_snap["snap_steps"][0] < 7 else 1.0, 0.5)

print("\ne. adjoint solves under a terminal objective: state 1, proxy M")
M = 8
env, cp, u0 = example_scene(M)
R0 = np.tile([-0.1 * 8, 0.05 * 8, 0.05 * 8, 0.2 * 8, 0.1 * 8, 0.3 * 8], (M, 1)) / 8
obj = T.TerminalShape(env.positions(T.rollout(env, cp, T.commands(u0, 1.02 * R0, 6, 1 / M))["q_list"][-1]),
                      T.free_nodes(env))
counts = {}
for gm in ("state", "proxy"):
    ev = T.Evaluator(env, cp, T.DirectRates(M, 6), u0, 6, objective=obj, grad_method=gm, jac_reg=0.0,
                     ws_bounds=None, max_rollouts=10 ** 6, max_failures=10 ** 6, verbose=False)
    U, res = ev.rollout_xi(R0.reshape(-1))
    n0 = igt.N_ADJOINT_SOLVES[0]
    ev.gradient(R0.reshape(-1), U, res)
    counts[gm] = igt.N_ADJOINT_SOLVES[0] - n0
print(f"       M = {M}: state {counts['state']} solve(s), proxy {counts['proxy']}")
report("state: one adjoint solve", abs(counts["state"] - 1), 0.5)
report(f"proxy: M = {M} adjoint solves", abs(counts["proxy"] - M), 0.5)

print("\nf. proxy vs B_j^T S_j^T (a_j + ... + a_M) with S_j formed explicitly")
ref = np.array([env.positions(q)[env.mid_node] for q in
                T.rollout(env, cp, T.commands(u0, 1.02 * R0, 6, 1 / M))["q_list"]])
for name, objective in (("terminal", obj), ("trajectory", T.MidTracking(ref, env.mid_node))):
    ev = T.Evaluator(env, cp, T.DirectRates(M, 6), u0, 6, objective=objective, grad_method="proxy",
                     jac_reg=0.0, ws_bounds=None, max_rollouts=10 ** 6, max_failures=10 ** 6,
                     verbose=False)
    U, res = ev.rollout_xi(R0.reshape(-1))
    _, a, _ = objective(env, res, ev.dlam)
    fr, fx = env.free_index, env.fixed_index
    g_seq = igt.multistep_adjoint_gradient(U, res["J_list"], fr, fx, env.deltaL, a, grad_method="proxy")
    hand = np.zeros_like(g_seq)
    cond = 0.0
    for j in range(M):
        J = res["J_list"][j]
        S = -np.linalg.inv(J[np.ix_(fr, fr)]) @ J[np.ix_(fr, fx)]
        hand[j] = boundary_jacobian(U[j], env.deltaL).T @ (S.T @ a[j:].sum(axis=0))
        cond = max(cond, float(np.linalg.cond(J[np.ix_(fr, fr)])))
    # Cholesky solves against an explicit inverse: they agree to the round-off
    # of the problem, eps * cond(J_ff) (~2e-8 for this twisting soft strip).
    tol_f = np.finfo(float).eps * cond
    print(f"       {name}: max cond(J_ff) over the steps {cond:.2e} -> tolerance eps * cond = {tol_f:.1e}")
    report(f"{name}: proxy rows vs the explicit formula, entry by entry", rel(g_seq, hand), tol_f)


# ------------------------------------------------------------------ g / h / i
import newton                                                            # noqa: E402
import continuation as cont                                              # noqa: E402

TOL_IMPL = 1e-7        # online vs reverse gradient: rounding (states differ by ~1e-15)


def compare_impls(tag, env, cp, u0, param, xi, obj, reject_snap=False):
    """Experiment A on one case: both implementations, same parameters and start."""
    out = {}
    for impl in ("reverse", "online"):
        ev = T.Evaluator(env, cp, param, u0, 6, objective=obj, grad_method="state", grad_impl=impl,
                         ws_bounds=None, reject_snap=reject_snap, max_rollouts=10 ** 6,
                         max_failures=10 ** 6, verbose=False)
        newton.reset_counters()
        out[impl] = (ev(xi), dict(newton.COUNTERS))
    (er, cr), (eo, co) = out["reverse"], out["online"]
    report(f"{tag}: same feasibility ({er['ok']} / {eo['ok']})", 0.0 if er["ok"] == eo["ok"] else 1.0, 0.5)
    if er["ok"] and eo["ok"]:
        Qr, Qo = np.asarray(er["res"]["q_list"]), np.asarray(eo["res"]["q_list"])
        dq = float(np.abs(Qr - Qo).max())
        dU = float(np.abs(er["U"] - eo["U"]).max())
        dg = float(np.linalg.norm(er["g"] - eo["g"]) / np.linalg.norm(er["g"]))
        dL = abs(er["loss"] - eo["loss"]) / abs(er["loss"])
        print(f"       {tag}: M = {len(Qr)}, snaps {er['res']['snap_steps'] or 'none'} / "
              f"{eo['res']['snap_steps'] or 'none'}; states bitwise equal: {np.array_equal(Qr, Qo)} "
              f"(max |dq| {dq:.2e}), commands max |du| {dU:.2e}, |dL|/L {dL:.2e}")
        report(f"{tag}: same snap steps", 0.0 if er["res"]["snap_steps"] == eo["res"]["snap_steps"] else 1.0, 0.5)
        report(f"{tag}: |dL| / L", dL, 1e-10)
        report(f"{tag}: |g_online - g_reverse| / |g_reverse|", dg, TOL_IMPL)
    print(f"       counters  reverse {cr}\n                 online  {co}")
    report(f"{tag}: online makes no adjoint factorization", co["adjoint_factorizations"], 0.5)
    report(f"{tag}: no predictor factorization (both)",
           co["predictor_factorizations"] + cr["predictor_factorizations"], 0.5)
    return out


print("\ng. Experiment A: online vs reverse (same parameters, same start)")
M = 10
env, cp, u0 = example_scene(M)
R0 = np.tile([-0.1, 0.05, 0.05, 0.2, 0.1, 0.3], (M, 1))
res_t = T.rollout(env, cp, T.commands(u0, 1.02 * R0, 6, 1 / M))
term = T.TerminalShape(env.positions(res_t["q_list"][-1]), T.free_nodes(env))
traj = T.MidTracking(np.array([env.positions(q)[env.mid_node] for q in res_t["q_list"]]), env.mid_node)
net = T.NetRates(M, 6, hidden=64, seed=0)
xi_n = net.from_rates(R0, maxiter=3000)[0]
compare_impls("no contact / terminal / NetRates", env, cp, u0, net, xi_n, term)
compare_impls("no contact / trajectory / DirectRates", env, cp, u0, T.DirectRates(M, 6), R0.reshape(-1), traj)
compare_impls("no contact / trajectory / NetRates", env, cp, u0, net, xi_n, traj)

cfg, env, cp, u0 = scene("task_shape_pegs_3d.yaml")
M = env.Nsteps
R0 = straight_rates(M, np.array(cfg.task.shape_targets.P1.du, dtype=float))
term = T.TerminalShape(env.positions(final_state(env, cp, u0, 1.05 * R0)["q_list"][-1]), T.free_nodes(env))
net = T.NetRates(M, 6, hidden=64, seed=0)
compare_impls("pegs / terminal / DirectRates", env, cp, u0, T.DirectRates(M, 6), R0.reshape(-1), term)
compare_impls("pegs / terminal / NetRates", env, cp, u0, net, net.from_rates(R0, maxiter=3000)[0], term)

cfg, env, cp, u0 = scene("task_path_peg_3d.yaml")
M = env.Nsteps
R0 = straight_rates(M, np.array([-0.125, -0.12, 0.0, 0.0, 0.0, 0.0]))
res_t = final_state(env, cp, u0, 1.05 * R0, reject_snap=True)
traj = T.MidTracking(np.array([env.positions(q)[env.mid_node] for q in res_t["q_list"]]), env.mid_node)
net = T.NetRates(M, 6, hidden=64, seed=0)
compare_impls("path / trajectory / DirectRates", env, cp, u0, T.DirectRates(M, 6), R0.reshape(-1), traj, True)
compare_impls("path / trajectory / NetRates", env, cp, u0, net, net.from_rates(R0, maxiter=3000)[0], traj, True)

M = 8
env, cp, u0 = example_scene(M, pre=np.array([-0.3, 0, 0, 0, 0, 0]))
R0 = np.tile([0, 0, 0, 0, -1.5 * M, 0], (M, 1)).astype(float)
term = T.TerminalShape(env.positions(T.rollout(env, cp, T.commands(u0, 1.02 * R0, 6, 1 / M))["q_list"][-1]),
                       T.free_nodes(env))
snapcase = compare_impls("snap mid-rollout / terminal / DirectRates", env, cp, u0, T.DirectRates(M, 6),
                         R0.reshape(-1), term)
report("snap case: a snap happened", 0.0 if snapcase["reverse"][0]["res"]["snap_steps"] else 1.0, 0.5)


print("\nh. Experiment B: the adjoint's factor is the step's stability-check factor of the step's J_ff")


class Probe(T.OnlineGradient):
    """The online accumulator, recording per step the factor's origin, uid and residual."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rows = []

    def __call__(self, k, info, u_k):
        f, J, fr = info["factor"], info["J"], self.env.free_index
        J_ff = J[np.ix_(fr, fr)]
        L = f.L
        err = float(np.linalg.norm(L @ L.T - J_ff) / np.linalg.norm(J_ff))
        last = info["snaps"][-1] if info["snaps"] else None
        kind = ("descent" if last and last["kind"] == "descent" and last["substep"] == last["of"]
                else "substeps" if info["substeps"] > 1 else "main")
        n = len(self.uid_log)
        super().__call__(k, info, u_k)
        used = self.uid_log[-1][1] if len(self.uid_log) > n else None
        self.rows.append((k, kind, err, f.uid, used))


def probe_run(tag, env, cp, u0, M, rates, cap=None):
    if cap is not None:
        env.max_newton_iter = cap
    R0 = np.tile(np.asarray(rates, float), (M, 1))
    ref = np.array([env.positions(q)[env.mid_node] for q in
                    T.rollout(env, cp, T.commands(u0, 1.02 * R0, 6, 1 / M))["q_list"]])
    acc = Probe(env, T.DirectRates(M, 6), R0.reshape(-1), u0, 6, T.MidTracking(ref, env.mid_node),
                1.0 / M, M, record=True)
    newton.reset_counters()
    res = T.rollout(env, cp, acc, keep_J="none", on_step=acc)
    kinds = {}
    for k, kind, err, uid, used in acc.rows:
        kinds.setdefault(kind, []).append((err, uid == used))
    print(f"       {tag}: ok {res['ok']}, snaps at {res.get('snap_steps') or 'none'}; "
          f"counters {dict(newton.COUNTERS)}")
    for kind, v in kinds.items():
        print(f"         {kind:8s}: {len(v)} steps, max |L L^T - J_ff| / |J_ff| {max(e for e, _ in v):.2e}, "
              f"adjoint used the step's own factor: {all(u for _, u in v)}")
        report(f"{tag} / {kind}: |L L^T - J_ff| / |J_ff|", max(e for e, _ in v), 1e-13)
        report(f"{tag} / {kind}: the pull used the step's factor (uid)", 0.0 if all(u for _, u in v) else 1.0, 0.5)
    report(f"{tag}: online made no adjoint factorization", newton.COUNTERS["adjoint_factorizations"], 0.5)
    return kinds


env, cp, u0 = example_scene(3, pre=np.array([-0.15, 0, 0, 0, 0, 0]))
k_sub = probe_run("subdivided steps (cap 10)", env, cp, u0, 3, [-0.3, 0, 0.15, 0, 0.9, 0], cap=10)
env, cp, u0 = example_scene(8, pre=np.array([-0.3, 0, 0, 0, 0, 0]))
k_snap = probe_run("arch flip, trajectory objective", env, cp, u0, 8, [0, 0, 0, 0, -12, 0])
report("main-solve steps were covered", 0.0 if "main" in k_snap else 1.0, 0.5)
report("subdivided steps were covered", 0.0 if "substeps" in k_sub else 1.0, 0.5)
# A descent's own factor: the flip done in one descent, checked directly.
env, cp, u0 = example_scene(8, pre=np.array([-0.3, 0, 0, 0, 0, 0]))
u_flip = u0.copy()
u_flip[10] = -1.5
newton.reset_counters()
q_d, flag_d, J_d, dinfo = cont._descend(env, env.q, env._control_node_from_pose(u_flip), u_flip)
fr = env.free_index
J_ff = J_d[np.ix_(fr, fr)]
L = dinfo["factor"].L if dinfo["factor"] is not None else None
err_d = float(np.linalg.norm(L @ L.T - J_ff) / np.linalg.norm(J_ff)) if L is not None else np.inf
print(f"       one energy descent to the flipped arch: converged {flag_d > 0} in {dinfo['iterations']} "
      f"iterations; its factor's |L L^T - J_ff| / |J_ff| = {err_d:.2e}; counters {dict(newton.COUNTERS)}")
report("descent: |L L^T - J_ff| / |J_ff| of the returned J", err_d, 1e-13)


print("\ni. Experiment D (report only): tracemalloc peak of one evaluation (rollout + gradient)")
import tracemalloc                                                      # noqa: E402


def peak_of(fn):
    tracemalloc.start()
    fn()
    _, pk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return pk


print(f"       {'M':>5s}  {'objective / param':28s} {'reverse':>12s} {'online':>12s}   (KiB, nv = 15)")
for M in (50, 100, 200):
    cfg = load_config(_ROOT / "configs" / "example_3d.yaml")
    cfg["workspace"]["enabled"] = False
    cfg["rod"]["nv"] = 15
    cfg["rod"]["total_time"] = M * cfg["rod"]["dt"]
    env = build_env(cfg)
    reset_env(env, cfg)
    u0 = initial_control(cfg)
    env.settle(u0)
    cp = env.get_state()
    R0 = np.tile([-0.1, 0.05, 0.05, 0.2, 0.1, 0.3], (M, 1))
    res_t = T.rollout(env, cp, T.commands(u0, 1.02 * R0, 6, 1 / M))
    term = T.TerminalShape(env.positions(res_t["q_list"][-1]), T.free_nodes(env))
    traj = T.MidTracking(np.array([env.positions(q)[env.mid_node] for q in res_t["q_list"]]), env.mid_node)
    net = T.NetRates(M, 6, hidden=64, seed=0)
    xi_n = net.from_rates(R0, maxiter=500)[0]
    for name, param, xi, obj in (("terminal / NetRates", net, xi_n, term),
                                 ("trajectory / DirectRates", T.DirectRates(M, 6), R0.reshape(-1), traj),
                                 ("trajectory / NetRates", net, xi_n, traj)):
        pk = {}
        for impl in ("reverse", "online"):
            ev = T.Evaluator(env, cp, param, u0, 6, objective=obj, grad_impl=impl, online_record=False,
                             ws_bounds=None, max_rollouts=10 ** 6, max_failures=10 ** 6, verbose=False)
            ev(xi)                                        # warm-up
            pk[impl] = peak_of(lambda: ev(xi))
        print(f"       {M:5d}  {name:28s} {pk['reverse'] / 1024:12.1f} {pk['online'] / 1024:12.1f}")

# ------------------------------------------------------------------ j
from contact import keepout_penalty, gripper_keepout                     # noqa: E402

print("\nj. keepout penalty (train.keepout: penalty; contact.keepout_penalty, traj_opt.BoundaryPenalty)")
# j1: the penalty alone, at S2's pegs (axes (x, z), keepout radius peg + rod + 10 mm, nv = 31)
KC = np.array([[0.10422403, 0.31138904], [0.34051855, 0.18858113]])
KR = np.full(2, 0.034)
KL, KEPS = 0.5 / 30, 1e-3


class _Rule:
    deltaL, gripper_keepout = KL, (KC, KR)


def keepout_poses(rng, n, near):
    """``n`` right-gripper poses (6,): ``near`` ones with the gripper within 10 eps of a keepout circle."""
    U = np.zeros((n, 6))
    for i in range(n):
        if near:
            o, phi = rng.integers(2), rng.uniform(0, 2 * np.pi)
            rad = KR[o] + rng.uniform(-10, 10) * KEPS
            U[i, [0, 2]] = KC[o] + rad * np.array([np.cos(phi), np.sin(phi)])
        else:
            U[i, [0, 2]] = rng.uniform([0.0, 0.05], [0.5, 0.5])
        U[i, 1], U[i, 3:] = rng.uniform(-0.2, 0.2), rng.uniform(-1.2, 1.2, 3)
    return U


rng = np.random.default_rng(3)
U20 = np.vstack([keepout_poses(rng, 10, True), keepout_poses(rng, 10, False)])
errs, active = [], 0
for u in U20:
    v, g, dmin = keepout_penalty(u, KC, KR, KL, KEPS)
    fd = np.array([(keepout_penalty(u + 1e-7 * e, KC, KR, KL, KEPS)[0]
                    - keepout_penalty(u - 1e-7 * e, KC, KR, KL, KEPS)[0]) / 2e-7 for e in np.eye(6)])
    if np.abs(g).max() > 0:
        active += 1
        errs.append(float(np.abs(fd - g).max() / np.abs(g).max()))
print(f"       20 poses (10 within 10 eps of a keepout circle), {active} with the penalty active; "
      f"central differences h = 1e-7")
report("keepout_penalty: max |grad - fd|_inf / |grad|_inf (active poses)", max(errs), 1e-6)
report("keepout_penalty: y and yaw do not enter", float(max(abs(keepout_penalty(u, KC, KR, KL, KEPS)[1][[1, 5]]).max()
                                                         for u in U20)), 1e-300)
# a sample inside (d < 0) implies the clamp edge (segment) inside: gripper_keepout hits; the converse
# can fail where the edge's closest point lies between samples, by at most ~ (deltaL / 4)^2 / (2 r)
Ubig = keepout_poses(np.random.default_rng(4), 20000, True)
dmins = np.array([keepout_penalty(u, KC, KR, KL, KEPS)[2] for u in Ubig])
hits = np.array([gripper_keepout(_Rule, u[None, :]) is not None for u in Ubig])
from contact import keepout_clearance                                    # noqa: E402
seg = np.array([keepout_clearance(_Rule, u[None, :]) for u in Ubig])
wrong = np.flatnonzero((dmins < 0) & ~hits)
missed = np.flatnonzero(hits & (dmins >= 0))
print(f"       20000 near poses: {int((dmins < 0).sum())} with a sample inside, {int(hits.sum())} "
      f"gripper_keepout hits; sample inside but no hit: {len(wrong)}; hit with every sample outside "
      f"(the converse fails): {len(missed)}" + (f", max sample-minus-edge clearance there "
                                                f"{1e3 * float((dmins - seg)[missed].max()):.3f} mm" if len(missed) else ""))
for i in missed[:5]:
    print(f"         e.g. u = {np.round(Ubig[i], 4).tolist()}: samples {1e3 * dmins[i]:+.4f} mm, "
          f"edge {1e3 * seg[i]:+.4f} mm")
edge = np.abs(seg) < 1e-3
print(f"       sample-minus-edge clearance: max {1e3 * float((dmins - seg).max()):.3f} mm over all poses "
      f"(edge up to {-1e3 * seg.min():.1f} mm inside), {1e3 * float((dmins - seg)[edge].max()):.3f} mm over "
      f"the {int(edge.sum())} with the edge within 1 mm of the keepout; bound there (deltaL / 4)^2 / (2 r) = "
      f"{1e3 * (KL / 4) ** 2 / (2 * (KR[0] - 1e-3)):.3f} mm")
report("sample inside => gripper_keepout hit (counterexamples)", float(len(wrong)), 0.5)
report("sample - edge clearance, edge within 1 mm of the keepout [m]", float((dmins - seg)[edge].max()), 3e-4)


def keepout_check(tag, env, cp, u0, param, xi0, objective, reject_snap):
    """Total loss L_task + L_bnd: g . d against central differences, reverse and online;
    the boundary part of the gradient, state against proxy."""
    t0 = time.time()
    U0 = T.commands(u0, param.rates(xi0), 6, 1.0 / env.Nsteps)
    V = U0[:, 6:]
    # keepout radius 1 eps beyond the closest approach of the samples: the motion grazes it
    near = np.array([[np.linalg.norm(np.array([v[0], v[2]]) - s * env.deltaL * np.array(
        [np.cos(v[3]) * np.cos(v[4]), np.sin(v[4])]) - c) for s in (0.0, 0.5, 1.0) for v in V]
        for c in KC_scene(env)]).min(axis=1)
    bnd = T.BoundaryPenalty(KC_scene(env), near + KEPS, env.deltaL, KEPS, 1e3, 1.0 / env.Nsteps)
    mk = lambda gm, impl="reverse", b=bnd: T.Evaluator(  # noqa: E731
        env, cp, param, u0, 6, objective=objective, grad_method=gm, grad_impl=impl, jac_reg=0.0,
        ws_bounds=None, reject_snap=reject_snap, max_rollouts=10 ** 6, max_failures=10 ** 6,
        verbose=False, boundary=b)
    ev_s = mk("state")
    base = ev_s(xi0)
    if not base["ok"]:
        raise RuntimeError(f"{tag}: base rollout failed: {base['reason']}")
    on = mk("state", "online")(xi0)
    g_s, g_o = base["g"], on["g"]
    n_act = int(sum(bnd(v)[0] > 0 for v in V))
    print(f"       {tag}: M = {env.Nsteps}, L_task = {base['loss_task']:.6e}, L_bnd = {base['loss_bnd']:.6e} "
          f"(online {on['loss_bnd']:.6e}), min keepout {1e3 * base['min_keepout']:+.3f} mm, penalty on "
          f"{n_act}/{len(V)} steps, |g| = {np.linalg.norm(g_s):.3e}")
    # online makes the commands by a running sum, reverse by cumsum: they differ by rounding
    report(f"{tag}: online L_bnd = reverse L_bnd (rel)", abs(on["loss_bnd"] - base["loss_bnd"]) / base["loss_bnd"], 1e-10)
    X0 = env.positions(base["res"]["q_list"][-1])
    rng = np.random.default_rng(5)
    e_s, e_o, same = [], [], True
    for j in range(N_DIR):
        d = rng.normal(size=xi0.size)
        d /= np.linalg.norm(d)
        L = []
        for sgn in (1, -1):
            e = ev_s(xi0 + sgn * H_FD * d)
            if not e["ok"]:
                raise RuntimeError(f"{tag}: perturbed rollout failed: {e['reason']}")
            same &= (e["res"]["snap_steps"] == base["res"]["snap_steps"]
                     and float(np.abs(env.positions(e["res"]["q_list"][-1]) - X0).max()) < 1e-4)
            L.append(e["loss"])
        fd = (L[0] - L[1]) / (2 * H_FD)
        e_s.append(abs(float(g_s @ d) - fd) / np.linalg.norm(g_s))
        e_o.append(abs(float(g_o @ d) - fd) / np.linalg.norm(g_o))
        print(f"         d{j}: fd {fd:+.10e}   reverse {float(g_s @ d):+.10e}   online {float(g_o @ d):+.10e}")
    report(f"{tag}: perturbed rollouts on the base branch", 0.0 if same else 1.0, 0.5)
    report(f"{tag}: reverse max |g.d - fd| / |g| (L_task + L_bnd)", max(e_s), TOL_FD)
    report(f"{tag}: online  max |g.d - fd| / |g| (L_task + L_bnd)", max(e_o), TOL_FD)
    # the boundary part: with minus without the penalty, state and proxy
    part = {"state": g_s - mk("state", b=None)(xi0)["g"],
            "proxy": mk("proxy")(xi0)["g"] - mk("proxy", b=None)(xi0)["g"]}
    dp = float(np.linalg.norm(part["proxy"] - part["state"]) / np.linalg.norm(part["state"]))
    print(f"         boundary part |g_bnd| = {np.linalg.norm(part['state']):.3e}; "
          f"|g_bnd,proxy - g_bnd,state| / |g_bnd,state| = {dp:.3e}   ({time.time() - t0:.0f} s)")
    report(f"{tag}: boundary part, proxy = state (rel)", dp, 1e-9)


def KC_scene(env):
    return np.array([[p.cx, p.cz] for p in T.pegs_of(env)])


cfg, env, cp, u0 = scene("task_shape_pegs_3d.yaml")
M = env.Nsteps
R0 = straight_rates(M, np.array(cfg.task.shape_targets.P1.du, dtype=float))
obj = T.TerminalShape(env.positions(final_state(env, cp, u0, 1.05 * R0)["q_list"][-1]), T.free_nodes(env))
keepout_check("pegs / terminal / DirectRates", env, cp, u0, T.DirectRates(M, 6), R0.reshape(-1), obj, False)
net = T.NetRates(M, 6, hidden=64, seed=0)
keepout_check("pegs / terminal / NetRates", env, cp, u0, net, net.from_rates(R0)[0], obj, False)
endpose = T.EndPose(M, 6, T.commands(u0, R0, 6, 1.0 / M), u0, M)
keepout_check("pegs / terminal / EndPose (window M)", env, cp, u0, endpose, np.zeros(6), obj, False)
cfg, env, cp, u0 = scene("task_path_peg_3d.yaml")
M = env.Nsteps
R0 = straight_rates(M, np.array([-0.125, -0.12, 0.0, 0.0, 0.0, 0.0]))
res_t = final_state(env, cp, u0, 1.05 * R0, reject_snap=True)
traj = T.MidTracking(np.array([env.positions(q)[env.mid_node] for q in res_t["q_list"]]), env.mid_node)
keepout_check("path / trajectory / DirectRates", env, cp, u0, T.DirectRates(M, 6), R0.reshape(-1), traj, True)

# the threshold needs the clamp edge clear of env.gripper_keepout (the evaluation's keepout_clear):
# a keepout circle the final edge enters between its samples (samples outside) must not stop
cfg, env, cp, u0 = scene("task_shape_pegs_3d.yaml")
M = env.Nsteps
R0 = straight_rates(M, np.array(cfg.task.shape_targets.P1.du, dtype=float))
U0 = T.commands(u0, R0, 6, 1.0 / M)
x, _, z, a_, b_ = U0[-1, 6:11]
txz = np.array([np.cos(a_) * np.cos(b_), np.sin(b_)])
nrm = np.array([-txz[1], txz[0]]) / np.linalg.norm(txz)
D, foot = 0.034, np.array([x, z]) - 0.25 * env.deltaL * txz          # the edge's closest point at s = 1/4
gap = np.hypot(D, 0.25 * env.deltaL * np.linalg.norm(txz)) - D      # samples s = 0, 1/2 that much farther
for sgn in (1, -1):                       # the side where no other command comes closer
    C = (foot + sgn * D * nrm)[None, :]
    samples = min(keepout_penalty(u, C, [D], env.deltaL, KEPS)[2] for u in U0[:, 6:])
    if samples > 0.5 * gap and keepout_clearance(env, U0, rule=(C, np.array([D]))) > -1e-12:
        break
else:
    raise RuntimeError("stop rule: no keepout circle the final edge alone enters")
obj = T.TerminalShape(env.positions(final_state(env, cp, u0, 1.05 * R0)["q_list"][-1]), T.free_nodes(env))
lim = np.array([D + 0.5 * gap])
env.gripper_keepout, env.gripper_collision = (C, lim), None
stops = {}
for label, limit in (("edge inside, samples outside", lim), ("edge clear", np.array([D - 1e-4]))):
    env.gripper_keepout = (C, limit)
    env.keepout_penalty = T.BoundaryPenalty(C, limit, env.deltaL, KEPS, 1e3, 1.0 / M)
    for impl in ("reverse", "online"):
        ev = T.Evaluator(env, cp, T.DirectRates(M, 6), u0, 6, objective=obj, grad_impl=impl, ws_bounds=None,
                         stop_rms=1.0, max_rollouts=10 ** 6, max_failures=10 ** 6, verbose=False,
                         boundary=env.keepout_penalty)
        try:
            e = ev(R0.reshape(-1))
            stopped = False
        except T.StopTraining:
            e, stopped = ev.threshold_eval, True
        e = e or {"min_keepout": np.nan, "min_keepout_edge": np.nan, "U": None}
        stops[label, impl] = stopped
        hit = gripper_keepout(env, U0)
        print(f"       stop rule, {label} ({impl}): rms <= stop_rms; samples {1e3 * e['min_keepout']:+.4f} mm, "
              f"edge {1e3 * e['min_keepout_edge']:+.4f} mm, keepout_clear {hit is None}; stopped {stopped}")
del env.keepout_penalty
report("stop rule: no stop with the edge inside and the samples outside",
       float(stops["edge inside, samples outside", "reverse"] or stops["edge inside, samples outside", "online"]), 0.5)
report("stop rule: stops with the edge clear", float(not (stops["edge clear", "reverse"]
                                                         and stops["edge clear", "online"])), 0.5)

print("\n" + "=" * 72)
print(f"{sum(results)}/{len(results)} checks passed"
      f"{'' if all(results) else '  <-- SOMETHING IS WRONG'}")
sys.exit(0 if all(results) else 1)
