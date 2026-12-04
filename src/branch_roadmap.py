"""Branch-labelled roadmap of stable equilibria for the global stage (exp4).

A directed roadmap on a coarse rod (``nv`` 21: an 11-node rod gets the peg sides
right but misses the snap-throughs and contacts of the 31-node scenes, see
runs/exp4_G/.../design.md).  Every node is a stable equilibrium reached from its
parent by quasi-static stepping, and carries its branch label
(:func:`branch_descriptor.descriptor`) and stability margin ``kappa``
(:func:`branch_descriptor.stiffness_margin`).  The roadmap does not depend on the
task: it is grown from the scene's settled start and queried afterwards
(:func:`query`) for any target shape.

``extend(node, u_target)`` moves the gripper along the straight pose path toward
``u_target``, at most ``max_pos`` / ``max_rot`` per call, in substeps no larger than
``sub_pos`` / ``sub_rot`` and no larger than ``c_step * (kappa / kappa_start)**2``
(pose metric; the margin relative to the start's, since its scale depends on nv),
each one ``dlo_rrt.stable_step`` -- ``env.step`` with continuation, the stability
check and the snap rule (src/continuation.py: bisection down to
``newton.max_substeps`` and the energy descent at a fold), plus the nudge off an
unstable equilibrium.  A substep flagged as a snap-through becomes a **snap arc**:
a node at the last state before it and one at the landing equilibrium.  A node is
added every ``node_every`` substeps and at the end.  A substep that fails (no
stable equilibrium, a pose outside the box or overstretched, the clamp edge in the
pegs' keepout, the rod through a peg or through itself) ends the extension.

Selection rules (one planner, the same budget of ``extend`` calls and coarse steps):

``rrt_blind``     uniform pose sample, nearest node in the pose metric (``w_rot``);
``rrt_aware``     a descriptor drawn uniformly among the discovered ones, then the
                  nearest node with that descriptor;
``kpiece_blind``  cells = gripper-position grid (``cell``); an occupied cell with weight
                  ``1 / (1 + expansions)``, or with probability ``p_floor`` uniformly;
                  a node uniform in the cell; a pose in the ball ``r_s`` around it;
``kpiece_aware``  the same with cells = (descriptor, position cell).

With ``select_desc: sides`` the aware rules use the peg sides alone as the selection label
(the full descriptor is still recorded and reported).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import pickle
import time

import numpy as np

import branch_descriptor as BD
from contact import _clamp_edge_distance_sq
from dlo_rrt import stable_step, resample_path, path_length
import traj_opt as T

RULES = ("rrt_blind", "rrt_aware", "kpiece_blind", "kpiece_aware")
ARCS = ("root", "continuation", "snap")


@dataclass
class RoadmapParams:
    max_pos: float = 0.05           # [m] gripper translation per extend call
    max_rot: float = 0.25           # [rad] gripper rotation per extend call
    sub_pos: float = 0.01           # [m] translation per quasi-static substep
    sub_rot: float = 0.05           # [rad] rotation per substep
    c_step: float = 0.02            # substep (pose metric) <= c_step * (kappa / kappa_start)^2
    min_sub: float = 1.0e-3         # floor of that rule (pose metric)
    node_every: int = 5             # substeps between nodes
    w_rot: float = 0.2              # [m/rad] rotation weight of the pose metric
    cell: float = 0.04              # [m] KPIECE position cell
    p_floor: float = 0.2            # KPIECE: uniform choice among occupied cells
    r_s: float = 0.06               # KPIECE: sample ball radius (pose metric)
    stretch: float = 0.995          # gripper distance <= stretch * rod length
    max_extends: int = 1500         # budget: extend calls
    max_steps: int = 12000          # budget: coarse quasi-static steps
    seed: int = 0
    select_desc: str = "full"       # aware rules select by the full descriptor or the peg sides alone


@dataclass
class Node:
    u: np.ndarray                   # full 12-D control
    state: dict                     # env.get_state() at the equilibrium (no Cholesky factor)
    X: np.ndarray                   # node positions (nv, 3)
    desc: tuple                     # branch_descriptor.descriptor
    kappa: float                    # stability margin at the node
    parent: int
    arc: str                        # root | continuation | snap
    commands: np.ndarray            # the substep commands from the parent (n, 12)
    arc_seq: list = field(default_factory=list)    # compressed descriptors along the arc
    arc_kmin: float = np.inf        # smallest margin along the arc (its end included)
    arc_len: float = 0.0            # pose-metric length of the arc


class BranchRoadmap:
    """The roadmap on ``env`` (coarse rod, at the settled start ``start_state``, pose ``u0``)."""

    def __init__(self, env, u0, start_state, rule, params: RoadmapParams | None = None, *,
                 box=None, ang_lim=None, keepout=None, target_desc=None):
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
        self.env, self.rule = env, rule
        self.p = params or RoadmapParams()
        self.u0 = np.asarray(u0, dtype=float)
        self.k = len(self.u0) // 2
        self.rng = np.random.default_rng(self.p.seed)
        self.box = (np.asarray(box[0], float), np.asarray(box[1], float))
        self.ang_lim = (np.asarray(ang_lim[0], float), np.asarray(ang_lim[1], float))
        self.keepout = keepout                      # (centers (n, 2), limits (n,), deltaL)
        self.target_desc = target_desc              # for the log only
        self.nodes: list[Node] = []
        self.cells: dict = {}
        self.expansions: dict = {}
        self.steps = 0
        self.n_extends = 0
        self.failures: dict = {}
        self.log = {k: [] for k in ("iter", "nodes", "n_desc", "found_target", "found_sides", "steps", "wall")}
        self.first_found = None
        self.first_found_sides = None                # the target's peg sides, contacts aside
        self.t0 = time.time()
        info_state = dict(start_state)
        info_state["last_factor"] = None
        env.set_state(info_state)
        q = env.q.copy()
        kap = BD.margin(env, q, self.u0)
        # the margin's scale depends on the discretization (~ (deltaL / L)^4 in units of
        # EI / deltaL^3), so the step rule uses it relative to the start's
        self.kappa0 = max(kap, 1e-300)
        d = BD.descriptor(env, q)
        self._add(Node(u=self.u0.copy(), state=self._state(), X=env.positions(q).copy(), desc=d, kappa=kap,
                       parent=-1, arc="root", commands=np.zeros((0, len(self.u0))), arc_seq=[d], arc_kmin=kap))

    # ------------------------------------------------------------ geometry
    def _right(self, u):
        return u[self.k:2 * self.k]

    def _delta(self, ua, ub):
        ra, rb = self._right(ua), self._right(ub)
        return float(np.linalg.norm(rb[:3] - ra[:3])), float(np.linalg.norm(rb[3:] - ra[3:]))

    def pose_dist(self, ua, ub):
        dp, da = self._delta(ua, ub)
        return dp + self.p.w_rot * da

    def valid(self, u):
        """Why ``u`` is not allowed (a string), or None: box, angle limits, stretch, keepout."""
        r = self._right(u)
        if np.any(r[:3] < self.box[0]) or np.any(r[:3] > self.box[1]):
            return "box"
        if np.any(r[3:] < self.ang_lim[0]) or np.any(r[3:] > self.ang_lim[1]):
            return "angles"
        if np.linalg.norm(r[:3] - u[:3]) > self.p.stretch * self.env.rod_length:
            return "stretch"
        if self.keepout is not None:
            centers, limits, dl = self.keepout
            if np.any(_clamp_edge_distance_sq(np.asarray(u, float)[None, :], centers, dl) <= limits ** 2):
                return "keepout"
        return None

    def sample_pose(self):
        while True:
            u = self.u0.copy()
            r = u[self.k:2 * self.k]
            r[:3] = self.rng.uniform(self.box[0], self.box[1])
            r[3:] = self.rng.uniform(self.ang_lim[0], self.ang_lim[1])
            if self.valid(u) is None:
                return u

    def sample_ball(self, u_c):
        """A valid pose uniformly in the pose-metric ball ``r_s`` around ``u_c`` (100 tries, else None)."""
        for _ in range(100):
            v = self.rng.standard_normal(2 * 3)
            v *= self.rng.random() ** (1.0 / 6) / np.linalg.norm(v)
            u = u_c.copy()
            r = u[self.k:2 * self.k]
            r[:3] += self.p.r_s * v[:3]
            r[3:] += self.p.r_s / self.p.w_rot * v[3:]
            if self.valid(u) is None:
                return u
        return None

    # ---------------------------------------------------------- roadmap
    def _state(self):
        st = self.env.get_state()
        st["last_factor"] = None            # rebuilt on use; keeps a loaded roadmap identical
        return st

    def cell_of(self, node):
        c = tuple(np.floor(self._right(node.u)[:3] / self.p.cell).astype(int).tolist())
        return (self.select_key(node.desc), c) if self.rule == "kpiece_aware" else c

    def select_key(self, desc):
        """The label the aware rules select by: the descriptor, or (``select_desc: sides``) the
        peg sides alone -- the contact flag flickers under light contact."""
        return BD.sides(desc) if self.p.select_desc == "sides" else desc

    def _add(self, node):
        i = len(self.nodes)
        self.nodes.append(node)
        self.cells.setdefault(self.cell_of(node), []).append(i)
        if (self.first_found is None and self.target_desc is not None and node.desc == self.target_desc):
            self.first_found = self.n_extends
        if (self.first_found_sides is None and self.target_desc is not None
                and BD.sides(node.desc) == BD.sides(self.target_desc)):
            self.first_found_sides = self.n_extends
        return i

    def descriptors(self):
        return sorted({n.desc for n in self.nodes})

    def _fail(self, why):
        self.failures[why] = self.failures.get(why, 0) + 1

    def extend(self, i, u_target):
        """Grow from node ``i`` toward ``u_target``; the indices of the new nodes."""
        p, env = self.p, self.env
        node = self.nodes[i]
        u_from = node.u.copy()
        dp, da = self._delta(u_from, u_target)
        s = min(1.0, p.max_pos / max(dp, 1e-12), p.max_rot / max(da, 1e-12))
        u_end = u_from + s * (np.asarray(u_target, float) - u_from)
        dp, da = dp * s, da * s
        length = dp + p.w_rot * da
        if length < 1e-6:
            return []
        env.set_state(node.state)
        parent, new = i, []
        cmds, seq, kmin, arc_len = [], [node.desc], node.kappa, 0.0
        kap, desc, u_prev, t, since = node.kappa, node.desc, u_from, 0.0, 0
        prev_state = node.state
        while t < 1.0 - 1e-12 and self.steps < p.max_steps:
            h = max(min(p.sub_pos + p.w_rot * p.sub_rot, p.c_step * (max(kap, 0.0) / self.kappa0) ** 2), p.min_sub)
            dt = min(p.sub_pos / max(dp, 1e-12), p.sub_rot / max(da, 1e-12), h / length)
            t_new = min(1.0, t + dt)
            u = u_from + t_new * (u_end - u_from)
            why = self.valid(u)
            if why:
                self._fail(why)
                break
            q_prev = env.q.copy()
            info = stable_step(env, u)
            self.steps += 1
            if not info.get("stable"):
                self._fail("unstable" if info.get("converged") else "newton")
                env.set_state(prev_state)
                break
            q = info["q"]
            if any(peg.crossed(q_prev, q) for peg in T.pegs_of(env)):
                self._fail("tunnel")
                env.set_state(prev_state)
                break
            X = env.positions(q)
            if T.self_clearance(X, env.R_outer) < 0.0:
                self._fail("self_contact")
                env.set_state(prev_state)
                break
            kap_new = BD.stiffness_margin(env, info["J"])
            d = BD.descriptor(env, q)
            step_len = self.pose_dist(u_prev, u)
            if info.get("snap"):
                if cmds:                                   # the continuation arc up to the fold
                    parent = self._add(Node(u=u_prev.copy(), state=prev_state, X=env.positions(q_prev).copy(),
                                            desc=desc, kappa=kap, parent=parent, arc="continuation",
                                            commands=np.array(cmds), arc_seq=BD.sequence(seq), arc_kmin=kmin,
                                            arc_len=arc_len))
                    new.append(parent)
                parent = self._add(Node(u=u.copy(), state=self._state(), X=X.copy(), desc=d, kappa=kap_new,
                                        parent=parent, arc="snap", commands=np.array([u]),
                                        arc_seq=BD.sequence([desc, d]), arc_kmin=kap_new, arc_len=step_len))
                new.append(parent)
                cmds, seq, kmin, arc_len, since = [], [d], np.inf, 0.0, 0
            else:
                cmds.append(u.copy())
                seq.append(d)
                kmin = min(kmin, kap_new)
                arc_len += step_len
                since += 1
            kap, desc, u_prev, t = kap_new, d, u.copy(), t_new
            prev_state = self._state()
            if since >= p.node_every:
                parent = self._add(Node(u=u.copy(), state=prev_state, X=X.copy(), desc=d, kappa=kap,
                                        parent=parent, arc="continuation", commands=np.array(cmds),
                                        arc_seq=BD.sequence(seq), arc_kmin=kmin, arc_len=arc_len))
                new.append(parent)
                cmds, seq, kmin, arc_len, since = [], [d], np.inf, 0.0, 0
        if cmds:
            parent = self._add(Node(u=u_prev.copy(), state=prev_state, X=env.positions().copy(), desc=desc,
                                    kappa=kap, parent=parent, arc="continuation", commands=np.array(cmds),
                                    arc_seq=BD.sequence(seq), arc_kmin=kmin, arc_len=arc_len))
            new.append(parent)
        return new

    # ---------------------------------------------------------- selection
    def _nearest(self, u, among=None):
        idx = np.arange(len(self.nodes)) if among is None else np.asarray(among)
        R = np.array([self._right(self.nodes[j].u) for j in idx])
        r = self._right(u)
        d = np.linalg.norm(R[:, :3] - r[:3], axis=1) + self.p.w_rot * np.linalg.norm(R[:, 3:] - r[3:], axis=1)
        return int(idx[int(np.argmin(d))])

    def select(self):
        """``(node index, pose to extend toward, cell or None)`` by the rule."""
        if self.rule.startswith("rrt"):
            u = self.sample_pose()
            if self.rule == "rrt_blind":
                return self._nearest(u), u, None
            ds = sorted({self.select_key(n.desc) for n in self.nodes})
            d = ds[int(self.rng.integers(len(ds)))]
            return self._nearest(u, [j for j, n in enumerate(self.nodes) if self.select_key(n.desc) == d]), u, None
        keys = list(self.cells)
        if self.rng.random() < self.p.p_floor:
            c = keys[int(self.rng.integers(len(keys)))]
        else:
            w = np.array([1.0 / (1.0 + self.expansions.get(c, 0)) for c in keys])
            c = keys[int(self.rng.choice(len(keys), p=w / w.sum()))]
        members = self.cells[c]
        i = members[int(self.rng.integers(len(members)))]
        return i, self.sample_ball(self.nodes[i].u), c

    def grow(self, log_every=50, verbose=True):
        """Extend until a budget runs out; the per-iteration log is in ``self.log``."""
        p = self.p
        while self.n_extends < p.max_extends and self.steps < p.max_steps:
            i, u, c = self.select()
            self.n_extends += 1
            if c is not None:
                self.expansions[c] = self.expansions.get(c, 0) + 1
            if u is not None:
                self.extend(i, u)
            found = self.first_found is not None
            for k, v in (("iter", self.n_extends), ("nodes", len(self.nodes)), ("n_desc", len(self.descriptors())),
                         ("found_target", found), ("found_sides", self.first_found_sides is not None),
                         ("steps", self.steps), ("wall", time.time() - self.t0)):
                self.log[k].append(v)
            if verbose and (self.n_extends % log_every == 0):
                print(f"[{self.rule} s{p.seed}] it {self.n_extends}: {len(self.nodes)} nodes, "
                      f"{len(self.descriptors())} descriptors {[BD.label(d) for d in self.descriptors()]}, "
                      f"target found at {self.first_found} (sides {self.first_found_sides}), {self.steps} steps, {time.time() - self.t0:.0f}s",
                      flush=True)
        return self

    # ---------------------------------------------------------- paths
    def path(self, i):
        """Node indices from the root to ``i``."""
        out = []
        while i >= 0:
            out.append(i)
            i = self.nodes[i].parent
        return out[::-1]

    def path_record(self, i):
        """Waypoints (the start and every substep command), the compressed descriptor
        sequence, the snap waypoints, length and smallest margin of the path to ``i``."""
        idx = self.path(i)
        W, seq, snaps, kmin, length = [self.u0.copy()], [], [], np.inf, 0.0
        for j in idx:
            n = self.nodes[j]
            if n.arc == "snap":
                snaps.append(len(W))                       # index of the waypoint the snap lands at
            W.extend(list(n.commands))
            seq.extend(n.arc_seq)
            kmin = min(kmin, n.arc_kmin)
            length += n.arc_len
        return {"node": int(i), "waypoints": np.array(W), "desc_seq": BD.sequence(seq), "snap_waypoints": snaps,
                "length": float(length), "kappa_min": float(kmin), "n_nodes": len(idx)}

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"rule": self.rule, "params": asdict(self.p), "u0": self.u0, "nodes": self.nodes,
                         "box": self.box, "ang_lim": self.ang_lim, "keepout": self.keepout,
                         "target_desc": self.target_desc, "log": self.log, "first_found": self.first_found,
                         "first_found_sides": self.first_found_sides,
                         "steps": self.steps, "n_extends": self.n_extends, "failures": self.failures,
                         "wall": time.time() - self.t0}, f)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def prolong(X_coarse, nv_fine):
    """Coarse node positions linearly interpolated (in the node parameter) to ``nv_fine`` nodes."""
    X = np.asarray(X_coarse, dtype=float)
    s_c = np.linspace(0.0, 1.0, len(X))
    s_f = np.linspace(0.0, 1.0, nv_fine)
    return np.column_stack([np.interp(s_f, s_c, X[:, c]) for c in range(3)])


def query(rm, target_shape, nodes_fine, n_c=5, M=100, c_kappa=1e-3, loss_slack=1.1, target_sides=None,
          target_desc=None):
    """Candidate motions of the roadmap ``rm`` (a :class:`BranchRoadmap` or a loaded dict) for a target.

    Every node is ranked by the task loss of its prolongated state (coarse -> fine,
    :func:`prolong`) over the fine free nodes.  Nodes are grouped by the descriptor
    sequence of their path; in each group the path cost ``length + c_kappa / kappa_min``
    picks among the nodes within ``loss_slack`` times the group's best loss, and the
    ``n_c`` groups with the lowest loss are returned, best first, each with its
    ``M`` resampled commands (dlo_rrt.resample_path) and the last step that is part of
    a snap arc (``snap_step``, -1 when the path has none).

    ``target_sides`` (the peg sides of the target shape, :func:`branch_descriptor.sides`):
    groups whose path ends on those sides come first, the rest by loss after them.  The
    target's label is a property of the target shape alone; ranking by loss alone puts
    nodes of a wrong branch first whenever they are closer in RMS (exp4 Other: four
    below-both-pegs groups at 40-43 mm ahead of the target-side one at 43.6 mm).
    ``target_desc`` (the target's full descriptor): groups whose path ends on it come before
    those that only match its sides (query mode descriptor_first).
    """
    get = (lambda k: getattr(rm, k)) if not isinstance(rm, dict) else (lambda k: rm[k])
    nodes = get("nodes")
    p = get("params") if isinstance(rm, dict) else asdict(rm.p)
    tool = rm if not isinstance(rm, dict) else _Paths(nodes, get("u0"))
    nf = len(target_shape)
    loss = np.array([np.mean(np.sum((prolong(n.X, nf)[nodes_fine] - target_shape[nodes_fine]) ** 2, axis=1))
                     for n in nodes])
    groups = {}
    for i in np.argsort(loss):
        rec = tool.path_record(int(i))
        key = tuple(BD.label(d) for d in rec["desc_seq"])
        groups.setdefault(key, []).append((float(loss[i]), rec))
    picks = []
    for key, items in groups.items():
        best = items[0][0]
        ok = [r for L, r in items if L <= loss_slack * best + 1e-15]
        rec = min(ok, key=lambda r: r["length"] + c_kappa / max(r["kappa_min"], 1e-12))
        rec["loss"] = float(loss[rec["node"]])
        rec["rms"] = float(np.sqrt(rec["loss"]))
        rec["desc_labels"] = list(key)
        rec["cost"] = rec["length"] + c_kappa / max(rec["kappa_min"], 1e-12)
        rec["target_sides"] = target_sides is not None and BD.sides(rec["desc_seq"][-1]) == tuple(target_sides)
        rec["target_desc"] = target_desc is not None and rec["desc_seq"][-1] == tuple(target_desc)
        picks.append(rec)
    picks.sort(key=lambda r: (not r["target_desc"], not r["target_sides"], r["loss"]))
    out = []
    k = len(get("u0")) // 2
    for rec in picks[:n_c]:
        W = rec["waypoints"]
        U = resample_path(W, M, k, 3, p["w_rot"])
        s_w = path_length(W, k, 3, p["w_rot"])
        s_q = s_w[-1] * np.arange(1, M + 1) / M
        snap_step = -1
        if rec["snap_waypoints"]:
            s_snap = s_w[max(rec["snap_waypoints"])]
            snap_step = int(np.searchsorted(s_q, s_snap - 1e-12))
        rec.update(U=U, snap_step=min(snap_step, M - 1))
        out.append(rec)
    return out


class _Paths:
    """:meth:`BranchRoadmap.path_record` for a loaded roadmap."""

    def __init__(self, nodes, u0):
        self.nodes, self.u0 = nodes, np.asarray(u0, float)

    path = BranchRoadmap.path
    path_record = BranchRoadmap.path_record
