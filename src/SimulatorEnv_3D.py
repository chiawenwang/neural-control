# -*- coding: utf-8 -*-
"""3D elastic-rod simulation environment.

API: ``reset`` / ``step`` / ``settle`` / ``get_state`` / ``set_state`` /
``render``.

=====================  ==========================================
DOF vector ``q``       ``3*nv + ne``  [x0,y0,z0,… | θ^0…θ^{ne-1}]
control ``u``          12  [x,y,z,th,ph,yaw] per end
boundary DOFs ``q_b``  14  (2 nodes + 1 angle per end)
elastic energy         ``der3d_twist``
obstacles              ``SphereObstacle``, ``PegObstacle``, ``LPipe3D``
=====================  ==========================================

The rod always carries torsion: one material angle per edge behind the
positions, with reference frames carried in time (energy.DERElasticEnergy3DTwist,
src/rodframes.py).  A 5-value pose per end (no yaw) is accepted and gets
``yaw = 0``.

End-effector pose
-----------------
Each end is clamped: its position *and* its tangent direction are prescribed.
The tangent takes two angles, so each end's pose starts ``(x, y, z, theta,
phi)``::

    d(theta, phi) = ( cos(phi) * cos(theta),
                      cos(phi) * sin(theta),
                      sin(phi) )

``theta`` is the azimuth in the x-y plane and ``phi`` the elevation out of it.
The two clamped nodes at each end are then::

    node_0     = (x_l, y_l, z_l)
    node_1     = node_0 + deltaL * d(th_l, ph_l)
    node_{n-2} = node_{n-1} - deltaL * d(th_r, ph_r)
    node_{n-1} = (x_r, y_r, z_r)

The sixth control of each end, ``yaw``, spins the gripper about that tangent;
it sets the end edge's material angle (see :meth:`SimulatorEnv_3D.pose_to_boundary`,
the one place the pose is turned into boundary DOFs).

Gravity
-------
``gravity`` is a full 3-vector and defaults to ``(0, 0, -9.81)``: z is up, the
usual convention and the one a real manipulator works in.
"""
import warnings

import numpy as np
import matplotlib.pyplot as plt

from contact import get_contact_forces
from continuation import quasistatic_step
from energy import build_energy
from newton import solve_equilibrium
from rodframes import gripper_rotation

############################


def tangent_from_angles(theta, phi):
    """Unit tangent for azimuth ``theta`` and elevation ``phi``."""
    cp = np.cos(phi)
    return np.array([cp * np.cos(theta), cp * np.sin(theta), np.sin(phi)], dtype=float)


def boundary_jacobian(u, deltaL, rows=None):
    """``d(q_b)/d(u)``, shape (14, 12), of :meth:`SimulatorEnv_3D.pose_to_boundary`.

    A function of the 12D pose ``u`` and the rod's edge length alone -- no frame
    state.  Position rows: ``node_1 = p_l + dL t_l``, ``node_{n-2} = p_r - dL t_r``
    with ``t = (cos ph cos th, cos ph sin th, sin ph)``.  Angle rows (each end):
    ``dtheta/dyaw = 1``, ``dtheta/dth = sin(ph)`` (how fast the yaw reference
    ``R(th, ph) e_z`` spins about ``t`` as the gripper turns), ``dtheta/dph = 0``;
    exact at the accepted state's end tangents, where the frame was committed,
    which is where the adjoint evaluates it.  ``rows`` keeps the clamped rows
    only (the environment's ``boundary_rows``; None = both ends).
    """
    u = np.asarray(u, dtype=float).reshape(-1)
    if u.size != 12:
        raise ValueError(f"boundary_jacobian needs the 12D pose, got {u.size} values")

    def dt(th, ph):
        """d t / d th, d t / d ph."""
        ct, st, cp, sp = np.cos(th), np.sin(th), np.cos(ph), np.sin(ph)
        return np.array([-cp * st, cp * ct, 0.0]), np.array([-sp * ct, -sp * st, cp])

    th_l, ph_l, th_r, ph_r = u[3], u[4], u[9], u[10]
    B = np.zeros((14, 12))
    I3 = np.eye(3)
    B[0:3, 0:3] = I3
    B[3:6, 0:3] = I3
    d_th, d_ph = dt(th_l, ph_l)
    B[3:6, 3] = deltaL * d_th
    B[3:6, 4] = deltaL * d_ph
    B[6:9, 6:9] = I3
    B[9:12, 6:9] = I3
    d_th, d_ph = dt(th_r, ph_r)
    B[6:9, 9] = -deltaL * d_th
    B[6:9, 10] = -deltaL * d_ph
    B[12, 3], B[12, 5] = np.sin(ph_l), 1.0
    B[13, 9], B[13, 11] = np.sin(ph_r), 1.0
    return B if rows is None else B[rows]


def objfun_3d(q_old, u_old, dt, tol, maximum_iter,
              m, mMat, energy, W, deltaL, free_index,
              control_node=None,
              use_inertia=False,
              obstacles=None,
              newton_cfg=None,
              fixed_index=None,
              n_pos=None,
              boundary_rows=None):
    """Single-step implicit (quasi-static) equilibrium solve.

    Thin wrapper around :func:`newton.solve_equilibrium`: it only applies the
    clamped boundary DOFs and hands the rest to the shared globalized Newton
    solver. ``newton_cfg`` is the ``newton:`` block of the YAML config.
    ``boundary_rows`` picks the clamped entries of ``control_node`` (the right
    end only, for ``grasp_mode: right``); None clamps both ends.
    """
    if control_node is None:
        raise ValueError("Control node position must be provided.")

    q_start = q_old.copy()
    # `control_node` is listed in exactly `fixed_index`'s order (12 clamped
    # positions + the two end edges' material angles), so one scatter does it.
    q_start[fixed_index] = control_node if boundary_rows is None else control_node[boundary_rows]

    cfg = dict(newton_cfg or {})
    q_new, flag, J, info = solve_equilibrium(
        q_start,
        energy=energy,
        W=W,
        free_index=free_index,
        dim=3,
        tol=tol,
        obstacles=obstacles or [],
        n_pos=n_pos,
        max_iter=maximum_iter,
        q_old=q_old,
        u_old=u_old,
        dt=dt,
        m=m,
        mMat=mMat,
        use_inertia=use_inertia,
        line_search=cfg.get("line_search", True),
        max_backtrack=cfg.get("max_backtrack", 12),
        nonmonotone_memory=cfg.get("nonmonotone_memory", 8),
        reg=cfg.get("reg", 0.0),
        max_node_step=cfg.get("max_node_step"),
    )
    return q_new, flag, J, info


############################
# SimulatorEnv_3D
############################

class SimulatorEnv_3D:
    """
    A standardized 3D elastic-rod simulation environment:
      - Control input: (x, y, z, theta, phi, yaw) for each end, given externally.
      - State: internal rod node positions q, velocity u, current time ctime, etc.
      - Interface: reset(), step(control), render()
    """

    #: Spatial dimension — lets generic code branch without isinstance checks.
    dim = 3

    def __init__(self,
                 nv=51,
                 dt=0.01,
                 rod_length=1.0,
                 total_time=10.0,
                 R_outer=0.013,
                 r_inner=0.011,
                 E_al=70e9,
                 rho_al=2700,
                 max_newton_iter=1000,
                 save_history=False,
                 gravity=(0.0, 0.0, -9.81),
                 twist=None,
                 poisson=0.3,
                 energy_cfg=None,
                 energy=None,
                 newton_cfg=None,
                 warn_on_newton_failure=False,
                 grasp_mode="both",
                 ph_warn_deg=80.0,
                 ph_eps=1.0e-6):
        self.nv = nv
        self.dt = dt
        self.rod_length = rod_length
        self.total_time = total_time
        self.R_outer = R_outer
        self.r_inner = r_inner
        self.E_al = E_al
        self.rho_al = rho_al
        self.max_newton_iter = max_newton_iter
        self.save_history = save_history
        self.gravity = np.asarray(gravity, dtype=float)
        #: The 3D rod always twists; the attribute stays for code that asks.
        #: ``twist`` is accepted for old callers, and False is ignored.
        if twist is not None and not twist:
            warnings.warn("SimulatorEnv_3D: twist=False is ignored, the 3D rod always "
                          "carries torsion", stacklevel=2)
        self.twist = True
        #: Elevation limits of the gripper (the yaw director's chart is singular
        #: at a vertical tangent): warn once per end beyond ph_warn_deg, refuse
        #: within ph_eps rad of vertical.
        self.ph_warn_deg = float(ph_warn_deg)
        self.ph_eps = float(ph_eps)
        self._ph_warned = [False, False]
        self.poisson = float(poisson)
        # Newton solver options (the `newton:` block of the YAML config) and
        # a running count of steps whose equilibrium solve did not converge.
        self.newton_cfg = dict(newton_cfg or {})
        self.warn_on_newton_failure = warn_on_newton_failure
        self.n_newton_failures = 0
        # Steps that ended on an unstable equilibrium, and steps in which the
        # rod snapped through a fold (see src/continuation.py).
        self.n_unstable = 0
        self.n_snaps = 0

        # Cross-section and material parameters
        self.I_sec = np.pi * (R_outer ** 4 - r_inner ** 4) / 4
        self.A_sec = np.pi * (R_outer ** 2 - r_inner ** 2)
        self.EI = E_al * self.I_sec
        self.EA = E_al * self.A_sec

        # Spatial discretization
        self.deltaL = rod_length / (nv - 1)

        # Elastic energy model. Defaults to the built-in 3D DER; `energy_cfg`
        # is the `energy:` block of the YAML config, and `energy` lets a caller
        # inject a RodEnergy instance directly (overrides energy_cfg).
        self.energy = energy if energy is not None else build_energy(
            energy_cfg, EI=self.EI, EA=self.EA, deltaL=self.deltaL, nv=nv, dim=3,
            poisson=self.poisson)

        # Node coordinates (initially a straight rod along +x)
        self.nodes = np.zeros((nv, 3))
        self.nodes[:, 0] = np.arange(nv) * self.deltaL

        # DOF layout: positions first, then one material angle per edge.
        self.n_pos = 3 * nv
        self.n_twist = int(self.energy.n_twist)
        self.n_dof = self.n_pos + self.n_twist

        # Mass, as in MAE 263F: each edge's mass dm is split between its two
        # nodes (so the end nodes carry dm/2), and each edge angle has the
        # polar inertia of the tube segment, dm (R^2 + r^2) / 2.
        dm = self.A_sec * rod_length * rho_al / (nv - 1)
        self.m_node = dm
        m_nodes = np.full(nv, dm)
        m_nodes[0] = m_nodes[-1] = 0.5 * dm
        self.m = np.zeros(self.n_dof)
        self.m[:self.n_pos] = np.repeat(m_nodes, 3)
        self.m[self.n_pos:] = 0.5 * dm * (R_outer ** 2 + r_inner ** 2)
        self.mMat = np.diag(self.m)

        # Gravity (external load vector W, per DOF); it does no work on twist.
        self.W = np.zeros(self.n_dof)
        self.W[:self.n_pos] = (m_nodes[:, None] * self.gravity[None, :]).reshape(-1)

        # Newton iteration tolerance
        self.tol = self.energy.stiffness_scale / rod_length ** 2 * 1e-3

        # Constrained DOFs: at each gripped end its two nodes and its edge's
        # material angle, in the order of the 14 boundary DOFs
        # [node_0, node_1, node_{n-2}, node_{n-1}, theta^0, theta^{ne-1}].
        #   both  -> both ends clamped (the original setup)
        #   right -> only the right end is gripped; the left end is free, so
        #            node 0 is a tip that moves only through the rod's response
        #            (the pipe task), and theta^0 is a free DOF.
        # boundary_rows picks the clamped entries of the 14D control_node,
        # i.e. the rows of d(q_b)/d(u) the adjoint must use; None = all.
        self.grasp_mode = grasp_mode
        th_l, th_r = self.n_pos, self.n_pos + self.n_twist - 1
        if grasp_mode == "both":
            clamped = [np.arange(0, 6), np.arange(3 * nv - 6, 3 * nv), [th_l], [th_r]]
            self.boundary_rows = None
        elif grasp_mode == "right":
            clamped = [np.arange(3 * nv - 6, 3 * nv), [th_r]]
            self.boundary_rows = np.r_[6:12, 13]
        else:
            raise ValueError(f"grasp_mode must be 'both' or 'right', got {grasp_mode!r}")
        self.fixed_index = np.concatenate(clamped)
        self.free_index = np.setdiff1d(np.arange(self.n_dof), self.fixed_index)

        # Mid-node index
        self.mid_node = nv // 2

        # Total number of steps
        self.Nsteps = int(round(total_time / dt))

        self.dlamda = 1 / self.Nsteps

        self.obstacles = []
        # Rigid environment geometry (contact.LPipe3D), kept for diagnostics
        # and drawing even when its contact force is off; only what is in
        # self.obstacles acts on the rod.
        self.pipe = None

        # State variables (initialized in reset())
        self.q = None
        self.u = None
        self.ctime = None
        self.current_step = None
        self.lamda = None
        #: The pose the current state was solved under: the start of the pose
        #: path the next step follows (src/continuation.py).
        self.u_prev = None

        # History log (optional)
        self.history = {
            "error": [],
            "control": [],
            "midx": [],
            "midy": [],
            "midz": [],
        }

    # ---------- obstacle management ----------

    def add_obstacle(self, obstacle):
        """Add a rigid spherical obstacle (see contact.SphereObstacle)."""
        self.obstacles.append(obstacle)

    def remove_obstacle(self, obstacle):
        """Remove a specific obstacle from the simulation."""
        self.obstacles.remove(obstacle)

    def clear_obstacles(self):
        """Remove all obstacles."""
        self.obstacles.clear()

    # ---------- inner tools ----------

    @property
    def control_size(self) -> int:
        """Length of the control vector: 12, ``[x, y, z, th, ph, yaw]`` per end."""
        return 12

    def _check_elevation(self, end, ph):
        """Refuse a gripper within ``ph_eps`` of vertical; warn once per end past ``ph_warn_deg``."""
        dist = float(np.arcsin(min(abs(np.cos(ph)), 1.0)))     # |pi/2 - |ph||, any branch
        name = ("left", "right")[end]
        if dist < self.ph_eps:
            raise ValueError(
                f"{name} gripper elevation ph = {ph:.9g} is within {self.ph_eps:g} rad of "
                f"vertical, where the yaw reference is singular (env.ph_eps)")
        if dist < np.pi / 2 - np.radians(self.ph_warn_deg) and not self._ph_warned[end]:
            self._ph_warned[end] = True
            warnings.warn(
                f"{name} gripper elevation |ph| = {np.degrees(abs(ph)):.3f} deg exceeds "
                f"{self.ph_warn_deg:g} deg (env.ph_warn_deg): theta and yaw approach the same "
                f"rotation there. Warned once per end.", stacklevel=3)

    def pose_to_boundary(self, control_vec, need_jac=False):
        """The clamped boundary DOFs of an end-effector pose -- the one place it is computed.

        Returns ``(nodes (12,), theta_b (2,), B)`` with ``B = d(q_b)/d(u)`` of
        shape ``(14, 12)`` when ``need_jac``, else None; ``q_b`` is
        ``[nodes, theta_b]``, ordered like the environment's clamped DOFs.

        Convention, per end: the gripper's orientation is::

            R = Rz(th) Ry(-ph) Rx(yaw)          (rodframes.gripper_rotation)

        Its x axis ``t = R e_x`` is the tangent of the clamped edge -- at the
        right end it points out of the rod -- and its z axis at ``yaw = 0``,
        ``g = R(th, ph) e_z``, is the yaw reference: ``m1 = g`` at ``yaw = 0``
        (``= gripper_director(t)`` for ``|ph| < pi/2``).  The clamped nodes
        are::

            node_1     = p_l + dL t_l          node_{n-2} = p_r - dL t_r

        and the clamped material angle of each end edge is
        ``energy.boundary_theta(end, t, g, yaw)``: ``yaw`` plus the angle from
        that edge's reference director, carried in time to ``t``, to ``g``.
        ``g`` comes from the angles, never back from ``t``.

        ``B`` is :func:`boundary_jacobian` (angle rows ``dtheta/dyaw = 1``,
        ``dtheta/dth = sin(ph)``, ``dtheta/dph = 0``).  They are exact at the
        accepted state's end tangent, where the frame was last committed; away
        from it the carried director adds a term of the order of the angle
        between the two tangents.

        A 10-value pose (no yaw) is padded with ``yaw = 0``.
        """
        u = self._check_control(control_vec)
        dL = self.deltaL
        ends = []
        for k, off in ((0, 0), (1, 6)):
            p, th, ph, yaw = u[off:off + 3], u[off + 3], u[off + 4], u[off + 5]
            if self.grasp_mode == "both" or k == 1:
                self._check_elevation(k, ph)
            R = gripper_rotation(th, ph)
            ends.append((p, th, ph, yaw, R[:, 0], R[:, 2]))
        (p_l, th_l, ph_l, yaw_l, t_l, g_l), (p_r, th_r, ph_r, yaw_r, t_r, g_r) = ends

        nodes = np.concatenate([p_l, p_l + dL * t_l, p_r - dL * t_r, p_r])
        theta_b = np.array([self.energy.boundary_theta("left", t_l, g_l, yaw_l),
                            self.energy.boundary_theta("right", t_r, g_r, yaw_r)])
        if not need_jac:
            return nodes, theta_b, None
        return nodes, theta_b, boundary_jacobian(u, dL)

    def _control_node_from_pose(self, control_vec):
        """The 14 boundary DOFs ``[node_0, node_1, node_{n-2}, node_{n-1}, theta^0, theta^{ne-1}]``.

        See :meth:`pose_to_boundary`, which this only concatenates.
        """
        nodes, theta_b, _ = self.pose_to_boundary(control_vec)
        return np.concatenate([nodes, theta_b])

    def _yaw_directors(self, control_vec):
        """``(g_l, g_r)``: the grippers' yaw references ``R(th, ph) e_z`` for a pose."""
        u = self._check_control(control_vec)
        return (gripper_rotation(u[3], u[4])[:, 2], gripper_rotation(u[9], u[10])[:, 2])

    def _rest_control(self, yaw=0.0):
        """The pose that clamps the undeformed straight rod where reset() puts it."""
        n0, n1 = self.nodes[0], self.nodes[-1]
        return np.array([n0[0], n0[1], n0[2], 0.0, 0.0, yaw,
                         n1[0], n1[1], n1[2], 0.0, 0.0, yaw], dtype=float)

    def _apply_boundary(self, q, control_node):
        """A copy of ``q`` with the clamped DOFs set to ``control_node``."""
        q_new = np.asarray(q, dtype=float).copy()
        q_new[self.fixed_index] = (control_node if self.boundary_rows is None
                                   else control_node[self.boundary_rows])
        return q_new

    def _solve(self, q_old, control_node, use_inertia=False):
        """One equilibrium solve at ``control_node``, warm-started from ``q_old``."""
        return objfun_3d(
            q_old=q_old,
            u_old=self.u,
            dt=self.dt,
            tol=self.tol,
            maximum_iter=self.max_newton_iter,
            m=self.m,
            mMat=self.mMat,
            energy=self.energy,
            W=self.W,
            deltaL=self.deltaL,
            free_index=self.free_index,
            control_node=control_node,
            use_inertia=use_inertia,
            obstacles=self.obstacles,
            newton_cfg=self.newton_cfg,
            fixed_index=self.fixed_index,
            n_pos=self.n_pos,
            boundary_rows=self.boundary_rows,
        )

    def positions(self, q=None):
        """The node positions as an ``(nv, 3)`` array.

        The DOF vector also carries the per-edge angles, so this is the safe
        way to get coordinates out of ``q`` (plain ``reshape(-1, 3)`` is not).
        """
        q = self.q if q is None else q
        return np.asarray(q, dtype=float)[:self.n_pos].reshape(-1, 3)

    def twist_angles(self, q=None):
        """The material angle of every edge, ``(theta^0, ..., theta^{ne-1})``."""
        q = self.q if q is None else q
        return np.asarray(q, dtype=float)[self.n_pos:]

    def _get_midpoint(self):
        """Returns the current midpoint coordinates (midx, midy, midz)."""
        a = 3 * self.mid_node
        return self.q[a], self.q[a + 1], self.q[a + 2]

    def _get_observation(self):
        """The observation contains only the midpoint coordinates."""
        midx, midy, midz = self._get_midpoint()
        return {
            "time": self.ctime,
            "midx": midx,
            "midy": midy,
            "midz": midz,
        }

    # ---------- API ----------

    def reset(self,
              init_x=None,
              init_y=None,
              init_z=None,
              init_theta=None,
              init_phi=None,
              init_yaw=None):
        """
        Resets the environment and returns the initial observation.
        The initial control value only affects the control applied on the
        first step; by default the end is at (rod_length, 0, 0, 0, 0).
        """
        if init_x is None:
            init_x = self.rod_length
        if init_y is None:
            init_y = 0.0
        if init_z is None:
            init_z = 0.0
        if init_theta is None:
            init_theta = 0.0
        if init_phi is None:
            init_phi = 0.0
        if init_yaw is None:
            init_yaw = 0.0

        self.q = np.zeros(self.n_dof)
        self.q[:self.n_pos] = self.nodes.reshape(-1)
        # Reference frame of the straight rod, seeded with the left gripper's
        # yaw reference; every edge at the same angle is an untwisted rod.
        self.energy.reset_frame(self.nodes)
        self.q[self.n_pos:] = init_yaw

        self.u = np.zeros_like(self.q)
        self._last_J = None
        self.ctime = 0.0
        self.current_step = 0
        self.lamda = 0.0
        # The straight rod is what the pose below clamps: the first step's
        # continuation starts from it.
        self.u_prev = self._rest_control(init_yaw)

        # Clear history
        if self.save_history:
            for k in self.history:
                self.history[k] = []

        # No integration step is taken in reset(); just return the current observation.
        return self._get_observation()

    def _check_control(self, control):
        """The 12D control; a 10D one (a pose without yaw per end) gets ``yaw = 0``."""
        control = np.asarray(control, dtype=float).flatten()
        if control.shape[0] == 10:
            control = np.insert(control, [5, 10], 0.0)
        if control.shape[0] != self.control_size:
            raise ValueError(
                "control must be a 12D vector [x_l, y_l, z_l, th_l, ph_l, yaw_l, "
                "x_r, y_r, z_r, th_r, ph_r, yaw_r] (or 10D without the yaws)")
        return control

    def _commit(self, control, res):
        """Bookkeeping shared by step() and settle(): counters, warnings, info."""
        flag, ninfo = res["flag"], res["newton"]
        if flag < 0:
            self.n_newton_failures += 1
            if self.warn_on_newton_failure:
                print(f"[newton] step {self.current_step}: {res['reason'] or ninfo.get('reason', '')} "
                      f"(residual {ninfo['residual']:.3e} vs tol {self.tol:.3e}, "
                      f"{res['newton_iterations']} iters)")
        if res["stable"] is False:
            self.n_unstable += 1
        if res["snap"]:
            self.n_snaps += 1
        self.u_prev = control.copy()
        # Hessian of the committed equilibrium, for newton.predictor: tangent
        # (continuation.tangent_prediction); only when it is a stable one.
        self._last_J = res["J"] if (flag > 0 and res["stable"] is not False) else None
        # Boundary DOFs of the step.  A converged step left the frame committed
        # at res["q"] (continuation._accept, once); a failed one left it at the
        # step's start, but the environment adopts res["q"] anyway, and the
        # frame has to match env.q.
        control_node = self._control_node_from_pose(control)
        if flag < 0:
            self.energy.commit(res["q"], directors=self._yaw_directors(control))
        return {
            "converged": (flag > 0),
            "control": control,
            "J": res["J"],
            "free_index": self.free_index.copy(),
            "fixed_index": self.fixed_index.copy(),
            "control_node": control_node,           # clamped boundary DOFs
            "newton": ninfo,
            # continuation / stability / snap diagnostics (src/continuation.py)
            "substeps": res["substeps"],
            "newton_iterations": res["newton_iterations"],
            "stable": res["stable"],
            "snap": res["snap"],
            "snap_by": res.get("snap_by"),
            "snaps": res["snaps"],
            "max_displacement": res.get("max_displacement", 0.0),
            "boundary_displacement": res.get("boundary_displacement", 0.0),
            "reason": res["reason"],
        }

    def settle(self, control):
        """Bring the rod to equilibrium at ``control`` without advancing the horizon.

        Used before a rollout starts, so that its first step leaves from an
        equilibrium under the initial command rather than from the undeformed
        rod (``newton.initial_equilibrium``).  The pose path from the state's
        previous pose to ``control`` is followed by continuation, exactly as a
        step would; the step counter, time and lambda stay where they are and
        the velocity is reset.  Returns the same ``info`` as :meth:`step`.
        """
        control = self._check_control(control)
        res = quasistatic_step(self, control, use_inertia=False)
        info = self._commit(control, res)
        self.q = res["q"]
        self.u = np.zeros_like(self.q)
        info["q"] = self.q.copy()
        info["u"] = self.u.copy()
        return info

    def step(self, control, use_inertia=False):
        """
        Single simulation step.
          control: 12D vector [x_l, y_l, z_l, th_l, ph_l, yaw_l, x_r, ..., yaw_r]
                   (10D without the yaws is padded with yaw = 0)
        Returns:
          obs, done, info
        """
        control = self._check_control(control)

        res = quasistatic_step(self, control, use_inertia=use_inertia)
        q_new, flag = res["q"], res["flag"]
        info = self._commit(control, res)

        # Update velocity and time
        u_new = (q_new - self.q) / self.dt
        self.q = q_new
        self.u = u_new
        self.ctime += self.dt
        self.current_step += 1
        self.lamda = self.current_step * self.dlamda

        # Observation and status
        obs = self._get_observation()
        done = (self.current_step >= self.Nsteps) or (flag < 0)

        info["q"] = self.q.copy()
        info["u"] = self.u.copy()

        # Save history
        if self.save_history:
            self.history["control"].append(control.copy())
            self.history["midx"].append(obs["midx"])
            self.history["midy"].append(obs["midy"])
            self.history["midz"].append(obs["midz"])

        return obs, done, info

    # ---------- RHC state checkpointing ----------

    def get_state(self):
        """Snapshot the current simulator state (used to warm-start RHC segments)."""
        state = {
            "q": self.q.copy(),
            "u": self.u.copy(),
            "ctime": self.ctime,
            "current_step": self.current_step,
            "lamda": self.lamda,
            "u_prev": None if self.u_prev is None else self.u_prev.copy(),
            "last_J": None if getattr(self, "_last_J", None) is None else self._last_J.copy(),
            "frame": self.energy.get_frame_state(),
        }
        return state

    def set_state(self, state):
        """Restore a state previously returned by get_state()."""
        self.q = state["q"].copy()
        self.u = state["u"].copy()
        self.ctime = state["ctime"]
        self.current_step = state["current_step"]
        self.lamda = state["lamda"]
        u_prev = state.get("u_prev")
        self.u_prev = None if u_prev is None else np.asarray(u_prev, dtype=float).copy()
        J = state.get("last_J")
        self._last_J = None if J is None else np.asarray(J, dtype=float).copy()
        self.energy.set_frame_state(state["frame"])

    def render(self, saveimg=False, show=True,
               xlim=None, ylim=None, zlim=None):
        """Visualizes the current rod shape in a 3D axes."""
        pts = self.positions()
        midx, midy, midz = self._get_midpoint()

        if not getattr(self, "_render_initialized", False):
            self.fig = plt.figure()
            self.ax = self.fig.add_subplot(111, projection="3d")
            self._render_initialized = True
            plt.ion()

        ax = self.ax
        ax.cla()
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], 'ko-', markersize=3, label="rod")
        ax.plot([midx], [midy], [midz], 'ro', markersize=8, label="midpoint")

        for obs in self.obstacles:
            _plot_sphere(ax, obs.cx, obs.cy, obs.cz, obs.radius)

        ax.set_title(f"t = {self.ctime:.3f}s")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        L = self.rod_length
        ax.set_xlim(*(xlim if xlim else (-0.2, L + 0.3)))
        ax.set_ylim(*(ylim if ylim else (-0.6 * L, 0.6 * L)))
        ax.set_zlim(*(zlim if zlim else (-0.6 * L, 0.6 * L)))
        try:
            ax.set_box_aspect((1, 1, 1))
        except AttributeError:      # matplotlib < 3.3
            pass
        ax.legend()

        if saveimg:
            plt.savefig(f'imgs/render3d_{self.ctime:.3f}.png')
            print(f"Saved image: imgs/render3d_{self.ctime:.3f}.png")

        if show:
            plt.pause(0.01)


def _plot_sphere(ax, cx, cy, cz, radius, n=16):
    """Draw a translucent sphere (obstacle) on a 3D axes."""
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    xs = cx + radius * np.outer(np.cos(u), np.sin(v))
    ys = cy + radius * np.outer(np.sin(u), np.sin(v))
    zs = cz + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(xs, ys, zs, color='steelblue', alpha=0.4, linewidth=0)


if __name__ == "__main__":
    # =========================================================
    # Demo: sweep the right end out of the x-y plane, so the rod
    # deforms in all three dimensions.
    # =========================================================
    L = 1.0
    T = 2.0

    env = SimulatorEnv_3D(nv=21, dt=0.01, rod_length=L, total_time=T,
                          R_outer=0.003, r_inner=0.0,
                          E_al=2e9, rho_al=1200, save_history=True)
    obs = env.reset()

    done = False
    while not done:
        lam = env.current_step / env.Nsteps
        control = np.array([
            0.0, 0.0, 0.0, 0.0, 0.0,                    # left end: clamped at origin
            L - 0.15 * lam, 0.0, 0.35 * np.sin(np.pi * lam),  # right end position
            0.0, 0.6 * lam,                              # right end tangent angles
        ])
        obs, done, info = env.step(control)

    print("Final midpoint:", env._get_midpoint())
    print("Converged:", info["converged"])
