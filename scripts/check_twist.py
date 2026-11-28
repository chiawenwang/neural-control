"""Validate the torsion model (``der3d_twist``) against MAE 263F.

Run this after touching src/rodframes.py or the twist energy::

    python scripts/check_twist.py [--ref263f PATH]

``PATH`` is a clone of github.com/StructuresComp/mae-263F (default
``../mae-263F`` next to this repository); its ``src/der/der_functions.py`` is
the reference the energy is compared with.

The test rod has a curved, non-planar rest shape (so kappaBar and the rest
lengths are non-trivial), an accepted state ``q_ref`` away from the rest shape,
and is evaluated at ``q != q_ref``, so the time-parallel transport and the
reference twist are exercised.

Checks, in order:
  a. force and Jacobian vs 263F getFs + getFb + getFt (after the DOF permutation)
  b. reference frame and reference twist vs 263F computeTimeParallel + getRefTwist
     (and the reset frame vs computeSpaceParallel)
  c. after commit, the gradient vs central differences of the energy at q = q_ref
  d. at q = q_ref, the symmetric part 0.5 (H + H^T) vs second differences of the
     energy (H itself is not symmetric; its antisymmetric part is reported)
  e. the energy at q is unchanged by commit(q)

The environment and its boundary (SimulatorEnv_3D, continuation and snap off):
  2a. straight rod, equal yaws: zero free residual (no gravity), zero twist energy
  2b. right yaw 0 -> 4 pi in steps of pi/8: end angles continuous, Newton converges
  2c. pose_to_boundary's 14 x 12 Jacobian vs finite differences, both ends
  2d. rigid-motion invariance of the energy, and a closed loop of one end
  2e. elevation limits: one warning per end past ph_warn_deg, error within ph_eps;
      task_shape_pegs_3d's near-vertical left gripper runs and warns once
  2f. total mass = rho A L
  2g. an old 5-value-pose config builds and steps
"""
import argparse
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / 'src'))

from blas_threads import limit_blas_threads
limit_blas_threads()

import numpy as np

from energy import DERElasticEnergy3DTwist
from rodframes import gripper_director, tangents

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--ref263f", default=str(_ROOT.parent / "mae-263F"),
                help="clone of github.com/StructuresComp/mae-263F")
args = ap.parse_args()
ref_dir = Path(args.ref263f) / "src" / "der"
if not (ref_dir / "der_functions.py").exists():
    sys.exit(f"263F reference not found: {ref_dir / 'der_functions.py'} "
             f"(clone github.com/StructuresComp/mae-263F and pass --ref263f)")
os.environ.setdefault("MPLBACKEND", "Agg")      # der_functions imports pyplot
sys.path.insert(0, str(ref_dir))
import der_functions as R                         # noqa: E402

TOL_EXACT = 1e-12    # same arithmetic, different code: rounding only
TOL_GRAD = 1e-6      # analytic vs central differences
TOL_HESS = 1e-4      # vs second differences, whose own truncation floor is ~1e-6

results = []


def report(name, err, tol):
    ok = err < tol
    results.append(ok)
    print(f"  [{'ok ' if ok else 'FAIL'}] {name:56s} {err:.3e}  (tol {tol:g})")


def rel(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


# ------------------------------------------------------------------ the rod
rng = np.random.default_rng(7)
nv = 8
ne = nv - 1
EI, EA = 1.0, 20.0          # comparable stretch and bend/twist entries in H
s = np.linspace(0.0, 1.0, nv)
rest = np.stack([s, 0.1 * np.sin(np.pi * s), 0.05 * s ** 2], 1)

e = DERElasticEnergy3DTwist(EI=EI, EA=EA, deltaL=1.0 / ne, nv=nv)
e.reset_frame(rest)
n_pos = e.n_pos

# Accepted state away from the rest shape, then the evaluation point.
q1 = np.concatenate([(rest + 0.03 * rng.normal(size=rest.shape)).reshape(-1),
                     0.5 * rng.normal(size=ne)])
e.commit(q1)
q2 = q1 + np.concatenate([0.02 * rng.normal(size=n_pos), 0.3 * rng.normal(size=ne)])

# 263F layout: x[4c:4c+3] = node c, x[4c+3] = theta^c.  q_ours = x[perm].
perm = np.concatenate([np.array([4 * c, 4 * c + 1, 4 * c + 2]) for c in range(nv)]
                      + [4 * np.arange(ne) + 3])


def to263(q):
    x = np.zeros(4 * nv - 1)
    x[perm] = q
    return x


# ------------------------------------------------- b. frames (checked first)
print("\nb. reference frame and reference twist vs 263F")
a1_s, a2_s = R.computeSpaceParallel(gripper_director(tangents(rest)[0]),
                                    to263(np.concatenate([rest.reshape(-1), np.zeros(ne)])))
from rodframes import space_parallel                                    # noqa: E402
a1_o, a2_o = space_parallel(gripper_director(tangents(rest)[0]), rest)
report("reset frame (a1, a2) vs computeSpaceParallel",
       max(rel(a1_o, a1_s), rel(a2_o, a2_s)), TOL_EXACT)

state = e.get_frame_state()
x2 = to263(q2)
a1_R, a2_R = R.computeTimeParallel(state["a1_ref"].copy(),
                                   to263(np.concatenate([state["q_ref"].reshape(-1),
                                                         np.zeros(ne)])), x2)
tan_R = R.computeTangent(x2)
ref_R = R.getRefTwist(a1_R, tan_R, state["refTwist_ref"].copy())
a1, a2, ref, m1, m2 = e.frames(q2)
report("a1 vs computeTimeParallel", rel(a1, a1_R), TOL_EXACT)
report("a2 vs computeTimeParallel", rel(a2, a2_R), TOL_EXACT)
report("refTwist vs getRefTwist", rel(ref, ref_R), TOL_EXACT)
report("frame state untouched by evaluation",
       float(np.abs(e.get_frame_state()["refTwist_ref"] - state["refTwist_ref"]).max()),
       1e-300)
print(f"       max |refTwist| = {np.abs(ref).max():.3e} rad")

# ------------------------------------------------------- a. force, Jacobian
print("\na. force and Jacobian vs 263F getFs + getFb + getFt")
m1_R, m2_R = R.computeMaterialDirectors(a1_R, a2_R, x2[3::4])
kappaBar_R = R.getKappa(to263(np.concatenate([rest.reshape(-1), np.zeros(ne)])),
                        a1_s, a2_s)
refLen = np.linalg.norm(np.diff(rest, axis=0), axis=1)
vor = np.r_[0.5 * refLen[0], 0.5 * (refLen[:-1] + refLen[1:]), 0.5 * refLen[-1]]
Fs, Js = R.getFs(x2, EA, refLen)
Fb, Jb = R.getFb(x2, m1_R, m2_R, kappaBar_R, EI, vor)
Ft, Jt = R.getFt(x2, ref_R, np.zeros(nv), e.GJ, vor)
F_R = (Fs + Fb + Ft)[perm]
J_R = (Js + Jb + Jt)[np.ix_(perm, perm)]
F, J = e.force_and_jacobian(q2)
report("kappaBar vs getKappa (rest shape)", rel(e.kappaBar, kappaBar_R), TOL_EXACT)
report("force F = -dE/dq", rel(F, F_R), TOL_EXACT)
report("Jacobian J = -d2E/dq2 (as is, non-symmetric)", rel(J, J_R), TOL_EXACT)
print(f"       |kappaBar|max = {np.abs(e.kappaBar).max():.3e};  DOFs = {e.n_dof} = 3*nv + ne")

# ------------------------------------------------------------- e. commit
print("\ne. commit(q) leaves the energy at q unchanged")
E_before = e.energy(q2)
e.commit(q2)
E_after = e.energy(q2)
report("|E_after - E_before| / |E|", abs(E_after - E_before) / abs(E_before), TOL_EXACT)

# --------------------------------------------- c. gradient at q = q_ref
print("\nc. gradient vs central differences of the energy, at q = q_ref")
g = e.gradient(q2)
eps = 1e-6
g_fd = np.zeros_like(g)
for k in range(q2.size):
    d = np.zeros_like(q2); d[k] = eps
    g_fd[k] = (e.energy(q2 + d) - e.energy(q2 - d)) / (2 * eps)
report("dE/dq", rel(g, g_fd), TOL_GRAD)
report("dE/dq, position rows", rel(g[:n_pos], g_fd[:n_pos]), TOL_GRAD)
report("dE/dq, theta rows", rel(g[n_pos:], g_fd[n_pos:]), TOL_GRAD)

# ----------------------------------------------- d. Hessian at q = q_ref
print("\nd. symmetric part of the Hessian vs second differences, at q = q_ref")
H = e.hessian(q2)
Hsym = 0.5 * (H + H.T)
h2 = 1e-4
n = q2.size
H_fd = np.zeros((n, n))
for a in range(n):
    da = np.zeros(n); da[a] = h2
    for b in range(a, n):
        db = np.zeros(n); db[b] = h2
        H_fd[a, b] = H_fd[b, a] = (
            e.energy(q2 + da + db) - e.energy(q2 + da - db)
            - e.energy(q2 - da + db) + e.energy(q2 - da - db)) / (4 * h2 * h2)
report("0.5 (H + H^T)", rel(Hsym, H_fd), TOL_HESS)
report("0.5 (H + H^T), theta-theta block",
       rel(Hsym[n_pos:, n_pos:], H_fd[n_pos:, n_pos:]), TOL_HESS)
report("0.5 (H + H^T), position-theta block",
       rel(Hsym[:n_pos, n_pos:], H_fd[:n_pos, n_pos:]), TOL_HESS)
print(f"       for scale: H itself vs second differences   {rel(H, H_fd):.3e}"
      f"   |H - H^T| / |H| = {np.abs(H - H.T).max() / np.abs(H).max():.3e}")


# =================================================== 2. environment / boundary
import warnings                                                          # noqa: E402

from SimulatorEnv_3D import SimulatorEnv_3D                              # noqa: E402
from rodframes import gripper_rotation, signed_angle                     # noqa: E402

ROD = dict(nv=15, rod_length=1.0, R_outer=0.003, r_inner=0.0, E_al=2e9, rho_al=1200,
           max_newton_iter=2000)


def make_env(gravity=(0.0, 0.0, 0.0), tight=True, **kw):
    """Continuation, stability check and snap rule are off (empty newton_cfg)."""
    env = SimulatorEnv_3D(**{**ROD, **kw}, gravity=gravity)
    if tight:
        env.tol *= 1e-6
    env.reset()
    return env


def twist_energy(env, q):
    """Sum of the twisting terms alone."""
    e = env.energy
    _, theta = e.split(q)
    ref = e.frames(q)[2]
    tau = theta[1:] - theta[:-1] + ref[1:-1] - e.twistBar[1:-1]
    return float(np.sum(0.5 * e.GJ / e.voronoiRefLen[1:-1] * tau ** 2))


def drive(env, u_from, u_to, n):
    """n steps along the straight pose path; returns (all converged, last info)."""
    ok, info = True, None
    for j in range(1, n + 1):
        _, _, info = env.step(u_from + (j / n) * (u_to - u_from))
        ok &= bool(info["converged"])
    return ok, info


def pose(p_l, a_l, p_r, a_r):
    return np.array(list(p_l) + list(a_l) + list(p_r) + list(a_r), dtype=float)


# ------------------------------------------------------------------ 2a
print("\n2a. straight rod, both yaws equal: free residual (no gravity), twist energy")
for y0 in (0.0, 0.7, -2.5):
    env = make_env()
    env.reset(init_yaw=y0)
    u = env._rest_control(y0)
    q = env._apply_boundary(env.q, env._control_node_from_pose(u))
    r = -env.energy.gradient(q)
    free = np.zeros(env.n_dof, dtype=bool); free[env.free_index] = True
    # Positions: the stretching force is EA (|e|/l - 1), so rounding of |e|
    # (~1e-16) leaves ~1e-16 EA -- measure against EA, not EI / L^2.
    report(f"yaw = {y0:+.1f}: |free position residual| / EA",
           float(np.abs(r[:env.n_pos][free[:env.n_pos]]).max() / env.EA), 1e-14)
    report(f"yaw = {y0:+.1f}: |free theta residual| / (GJ / L)",
           float(np.abs(r[env.n_pos:][free[env.n_pos:]]).max() / (env.energy.GJ / env.rod_length)),
           1e-14)
    report(f"yaw = {y0:+.1f}: twist energy / (GJ / L)",
           twist_energy(env, q) / (env.energy.GJ / env.rod_length), 1e-20)
    _, _, info = env.step(u)
    report(f"yaw = {y0:+.1f}: one step converges, rod stays put",
           0.0 if info["converged"] else 1.0, 0.5)

# ------------------------------------------------------------------ 2b
print("\n2b. right yaw 0 -> 4 pi in steps of pi/8, with end compression")


def yaw_sweep(compress):
    env = make_env(gravity=(0.0, 0.0, -9.81), tight=False)
    u = env._rest_control()
    u[6] -= compress
    ok = drive(env, env._rest_control(), u, 4)[0]
    n_pos, ne = env.n_pos, env.nv - 1
    th_prev = env.q[n_pos:].copy()
    worst_jump, worst_left = 0.0, 0.0
    for k in range(32):
        u[11] += np.pi / 8
        _, _, info = env.step(u)
        ok &= bool(info["converged"])
        th = env.q[n_pos:]
        worst_jump = max(worst_jump, abs((th[-1] - th_prev[-1]) - np.pi / 8))
        worst_left = max(worst_left, abs(th[0] - th_prev[0]))
        th_prev = th.copy()
    ref = env.energy.frames(env.q)[2]
    from newton import is_stable
    J = -env.energy.hessian(env.q)
    print(f"       final state stable (Cholesky of the symmetric part): {is_stable(J, env.free_index)}")
    return env, ok, worst_jump, worst_left, th, ref


for compress in (0.01, 0.0):
    env, ok, jump, left, th, ref = yaw_sweep(compress)
    print(f"       compression {compress:.2f} m: all 36 steps converged: {ok}")
    if ok or compress == 0.0:
        break
report("Newton converged on every step", 0.0 if ok else 1.0, 0.5)
report("max |d theta^{ne-1} - d yaw| per step (no 2 pi jump)", jump, 0.1)
report("max |d theta^0| per step (left end held)", left, 0.1)
print(f"       final theta^(ne-1) - theta^0 = {th[-1] - th[0]:+.6f} rad"
      f"   sum refTwist = {np.sum(ref):+.6f} rad"
      f"   total = {th[-1] - th[0] + np.sum(ref):+.6f}  (4 pi = {4 * np.pi:.6f})")

# ------------------------------------------------------------------ 2c
print("\n2c. pose_to_boundary d(q_b)/d(u) vs finite differences")
env = make_env(gravity=(0.0, 0.0, -9.81), tight=False)
u0 = pose([0.0, 0.0, 0.0], [0.3, -0.2, 0.7], [0.8, 0.25, 0.1], [0.9, 0.4, -0.6])
ok, _ = drive(env, env._rest_control(), u0, 10)
print(f"       committed at u0 (10 steps, converged: {ok})")


def fd_jac(env, u, h=1e-7):
    G = lambda v: env._control_node_from_pose(v)                      # noqa: E731
    return np.stack([(G(u + h * np.eye(12)[i]) - G(u - h * np.eye(12)[i])) / (2 * h)
                     for i in range(12)], 1)


B = env.pose_to_boundary(u0, need_jac=True)[2]
Bf = fd_jac(env, u0)
report("position rows (12 x 12), both ends", float(np.abs(B[:12] - Bf[:12]).max()), TOL_GRAD)
report("theta rows at the committed pose", float(np.abs(B[12:] - Bf[12:]).max()), TOL_GRAD)
for row, name, (th_i, ph_i, yaw_i) in ((12, "left ", (3, 4, 5)), (13, "right", (9, 10, 11))):
    print(f"       {name}: FD dtheta/dyaw = {Bf[row, yaw_i]:+.9f}   dtheta/dth = {Bf[row, th_i]:+.9f}"
          f" (sin ph = {np.sin(u0[ph_i]):+.9f})   dtheta/dph = {Bf[row, ph_i]:+.2e}")
u_off = u0 + np.array([0, 0, 0, 0.2, -0.15, 0, 0, 0, 0, -0.2, 0.15, 0])
Boff = env.pose_to_boundary(u_off, need_jac=True)[2]
print(f"       for reference, 0.2 rad away from the committed tangent (no commit):"
      f" theta rows off by {np.abs(Boff[12:] - fd_jac(env, u_off)[12:]).max():.3e}")

# ------------------------------------------------------------------ 2d
print("\n2d. rigid-motion invariance (no gravity, no contact)")
env = make_env()
u_b = pose([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.8, 0.15, 0.1], [0.5, 0.3, 1.2])
ok, _ = drive(env, env._rest_control(), u_b, 8)
E0 = env.energy.energy(env.q)
st0 = env.get_state()
print(f"       bent, twisted start: E = {E0:.6e} J, total twist {env.energy.total_twist(env.q):+.4f} rad,"
      f" twist energy {twist_energy(env, env.q):.3e} J (converged: {ok})")

alpha = 0.4
u = u_b.copy(); u[5] += alpha; u[11] += alpha
_, _, info = env.step(u)
report(f"both yaws + {alpha}: |dE| / E", abs(env.energy.energy(env.q) - E0) / E0, 1e-8)

env.set_state(st0)
Rz = gripper_rotation(0.5, 0.0)
u = u_b.copy(); u[0:3] = Rz @ u_b[0:3]; u[6:9] = Rz @ u_b[6:9]; u[3] += 0.5; u[9] += 0.5
ok = drive(env, u_b, u, 5)[0]
report("both ends rotated 0.5 rad about z (5 steps): |dE| / E",
       abs(env.energy.energy(env.q) - E0) / E0, 1e-8)


def tilted(u, R, yaw_prev):
    """The pose u carried rigidly by R: position, tangent and the yaw that keeps m1 = R m1."""
    out = u.copy()
    for off in (0, 6):
        p, th, ph, yaw = u[off:off + 3], u[off + 3], u[off + 4], u[off + 5]
        G = gripper_rotation(th, ph, yaw)
        t, m1 = R @ G[:, 0], R @ G[:, 2]
        th2, ph2 = np.arctan2(t[1], t[0]), np.arcsin(np.clip(t[2], -1, 1))
        g2 = gripper_rotation(th2, ph2)[:, 2]
        y2 = signed_angle(g2, m1, t)
        y2 += 2 * np.pi * round((yaw_prev[off // 6] - y2) / (2 * np.pi))
        out[off:off + 6] = np.r_[R @ p, th2, ph2, y2]
    return out


env.set_state(st0)
worst, all_ok = 0.0, True
for k in range(1, 4):
    beta = np.radians(20.0 * k)
    Ry = np.array([[np.cos(beta), 0, np.sin(beta)], [0, 1, 0], [-np.sin(beta), 0, np.cos(beta)]])
    u = tilted(u_b, Ry, (env.u_prev[5], env.u_prev[11]))
    _, _, info = env.step(u)
    all_ok &= bool(info["converged"])
    dE = abs(env.energy.energy(env.q) - E0) / E0
    worst = max(worst, dE)
    print(f"       tilt {20 * k:2d} deg about y: |dE| / E = {dE:.3e}, converged {info['converged']},"
          f" yaw_l {u[5]:+.4f} yaw_r {u[11]:+.4f}")
report("tilt about a horizontal axis, 3 x 20 deg: max |dE| / E", worst, 1e-8)
report("tilt: Newton converged every step", 0.0 if all_ok else 1.0, 0.5)

env.set_state(st0)
Phi0 = env.energy.total_twist(env.q)
loop_ok = True
for k in range(1, 17):
    s_ = 2 * np.pi * k / 16
    u = u_b.copy(); u[9] += 0.3 * np.sin(s_); u[10] += 0.3 * (1 - np.cos(s_))
    _, _, info = env.step(u)
    loop_ok &= bool(info["converged"])
Phi1 = env.energy.total_twist(env.q)
print(f"       right gripper tangent around a closed loop (16 steps, converged {loop_ok}):"
      f" total twist {Phi0:+.9f} -> {Phi1:+.9f}; alpha_ref moved"
      f" {env.energy.alpha_ref[1] - st0['frame']['alpha_ref'][1]:+.4f} rad")
report("closed loop: total twist returns", abs(Phi1 - Phi0), 1e-7)
report("closed loop: energy returns |dE| / E", abs(env.energy.energy(env.q) - E0) / E0, 1e-8)

# ------------------------------------------------------------------ 2e
print("\n2e. elevation limits")
env = make_env()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    u = pose([0, 0, 0], [0.0, np.radians(85.0), 0.0], [1.0, 0, 0], [0, 0, 0])
    env.pose_to_boundary(u)
    env.pose_to_boundary(u)
    env.reset()
    env.pose_to_boundary(u)
n_warn = sum("ph_warn_deg" in str(x.message) for x in w)
report("ph = 85 deg, three calls and a reset: warnings - 1", abs(n_warn - 1), 0.5)
try:
    env.pose_to_boundary(pose([0, 0, 0], [0.0, np.pi / 2 - 5e-7, 0.0], [1.0, 0, 0], [0, 0, 0]))
    raised = False
except ValueError:
    raised = True
report("|pi/2 - ph| = 5e-7 < ph_eps raises", 0.0 if raised else 1.0, 0.5)

from config import load_config                                           # noqa: E402
from env_factory import build_env, initial_control, reset_env           # noqa: E402

cfg = load_config(_ROOT / "configs" / "task_shape_pegs_3d.yaml")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    env = build_env(cfg)
    reset_env(env, cfg)
    u0 = initial_control(cfg)
    ok = drive(env, env.u_prev.copy(), u0, 20)[0]
    u1 = u0.copy(); u1[6:9] += [-0.03, -0.03, -0.02]
    ok &= drive(env, u0, u1, 5)[0]
n_warn = sum("ph_warn_deg" in str(x.message) for x in w)
pos = env.positions()
t0 = (pos[1] - pos[0]) / np.linalg.norm(pos[1] - pos[0])
print(f"       task_shape_pegs_3d (nv={env.nv}, left ph = {u0[4]}): 25 steps converged {ok};"
      f" left edge tangent z = {t0[2]:.9f}; theta^0 = {env.q[env.n_pos]:+.6f};"
      f" E = {env.energy.energy(env.q):.4e} J; warnings {n_warn}")
report("task_shape_pegs_3d left pose: all steps converge", 0.0 if ok else 1.0, 0.5)
report("task_shape_pegs_3d left pose: warnings - 1", abs(n_warn - 1), 0.5)

# ------------------------------------------------------------------ 2f
print("\n2f. mass")
env = make_env()
m_total = env.m[:env.n_pos].sum() / 3
m_exact = 1200 * np.pi * 0.003 ** 2 * 1.0
report("sum of node masses vs rho A L", abs(m_total - m_exact) / m_exact, 1e-14)

# ------------------------------------------------------------------ 2g
print("\n2g. old 5-value-pose config (task_90deg_pipe_3d_deep: grasp right, rod.twist: false)")
cfg = load_config(_ROOT / "configs" / "task_90deg_pipe_3d_deep.yaml")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    env = build_env(cfg)
    reset_env(env, cfg)
u0 = initial_control(cfg)
print(f"       u0 = {u0.tolist()}  ({len(cfg.start.u_right_3d)} values per end in the config);"
      f" n_dof = {env.n_dof}; fixed = {env.fixed_index.tolist()}")
print(f"       warnings: {[str(x.message) for x in w]}")
th0_free = env.n_pos in env.free_index
ok = True
for k in range(1, 4):
    u10 = np.r_[u0[0:5], u0[6:11]]                 # the old 10D layout
    u10[5] -= 0.01 * k
    _, _, info = env.step(u10)
    ok &= bool(info["converged"])
report("builds; theta^0 free, theta^(ne-1) clamped", 0.0 if th0_free else 1.0, 0.5)
report("three 10D steps converge", 0.0 if ok else 1.0, 0.5)
print(f"       theta^0 after 3 steps = {env.q[env.n_pos]:+.3e}, tip node 0 = {env.positions()[0].round(4)}")

print("\n" + "=" * 72)
print(f"{sum(results)}/{len(results)} checks passed"
      f"{'' if all(results) else '  <-- SOMETHING IS WRONG'}")
sys.exit(0 if all(results) else 1)
