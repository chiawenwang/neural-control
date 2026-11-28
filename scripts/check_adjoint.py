"""Validate the adjoint gradients of the trajectory optimizer (src/traj_opt.py).

Run this after touching src/implicit_grad_tools.py, the boundary map
(SimulatorEnv_3D.boundary_jacobian / pose_to_boundary) or the stepping::

    python scripts/check_adjoint.py [--quick]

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

Not checked: the one-clamped-end pipe task (task_90deg_pipe_3d_deep, grasp_mode
right).  Its state gradient was off from the converged central differences by
1.4e-4 relative (2026-11-28; contact derivatives and the step's J verified
correct, cause not found); that task is set aside for now.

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

_ROOT = Path(__file__).resolve().parent.parent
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
cfg = load_config(_ROOT / "configs" / "example_3d_twist.yaml")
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
G = S @ boundary_jacobian(ub, env.deltaL, env.boundary_rows)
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
print(f"       example_3d_twist, nv = {env.nv}, right end moved by {ub[6:12] - u0[6:12]} from u0 "
      f"(stable {info['stable']}); h = {h:g}; |dx/du| max {np.abs(G).max():.3e}")
report("position rows, all 12 columns", rel(G[pos], Gf[pos]), 1e-6)
report("theta rows, all 12 columns", rel(G[~pos], Gf[~pos]), 1e-6)
report("left-end columns (0-5)", rel(G[:, :6], Gf[:, :6]), 1e-6)
report("right-end columns (6-11)", rel(G[:, 6:], Gf[:, 6:]), 1e-6)


# ------------------------------------------------------------------ c / d
def scene(config):
    """Environment settled at the config's initial control: ``(cfg, env, checkpoint, u0)``."""
    cfg = load_config(_ROOT / "configs" / config)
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
    g_p = mk("proxy")(xi0)["g"] if proxy else None
    X0 = env.positions(res0["q_list"][-1])
    print(f"       {tag}: M = {len(res0['q_list'])}, nv = {env.nv}, L = {base['loss']:.6e}, "
          f"snaps at {res0['snap_steps'] or 'none'}, max substeps {res0['max_substeps']}, "
          f"|g| = {np.linalg.norm(g_s):.3e}" + (f", contact: {contact(res0)}" if contact else ""))

    rng = np.random.default_rng(1)
    e_g, e_f, ep_g, ep_f, same = [], [], [], [], True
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
        e_f.append(abs(gd_s - fd) / max(abs(fd), 1e-300))
        line = f"         d{j}: fd {fd:+.10e}   state {gd_s:+.10e}"
        if proxy:
            gd_p = float(g_p @ d)
            ep_g.append(abs(gd_p - fd) / np.linalg.norm(g_p))
            ep_f.append(abs(gd_p - fd) / max(abs(fd), 1e-300))
            line += f"   proxy {gd_p:+.10e}"
        print(line)
    report(f"{tag}: perturbed rollouts on the base branch", 0.0 if same else 1.0, 0.5)
    report(f"{tag}: state  max |g.d - fd| / |g|", max(e_g), TOL_FD)
    report(f"{tag}: state  max |g.d - fd| / |fd|", max(e_f), TOL_FD)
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

print("\n" + "=" * 72)
print(f"{sum(results)}/{len(results)} checks passed"
      f"{'' if all(results) else '  <-- SOMETHING IS WRONG'}")
sys.exit(0 if all(results) else 1)
