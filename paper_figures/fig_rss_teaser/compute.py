"""RSS teaser physics: a hysteresis loop of the clamped arch and ``E(s; theta)``.

    python -m paper_figures.fig_rss_teaser.compute [--force] [--workers 4] [--rollout-only]

Ported from ``paper_figures/fig_teaser/landscape_compute.py`` of the git tag
``before-remove-2d`` (the T-RO teaser). The 2D simulator is imported read-only
from a worktree of that tag (``config.yaml: sim2d.repo``): its ``src/`` and its
``paper_figures/common/sim_adapters.py`` (``PlanarArch``).

Setup as in the T-RO teaser: ``SimulatorEnv_2D``, both ends clamped
``(1 - eps) L`` apart, a bistable arch. Here the right clamp goes forward and
back, ``theta: 0 -> +theta_max -> -theta_max -> 0`` (four legs of ``M/4``
equal steps), so the realized path is a closed hysteresis loop:

1. both arches at ``theta = 0``; the forward fold ``theta_c`` (upper branch,
   sweep both ways + bisection) and the reverse fold (lower branch, opposite
   direction); ``theta_max = 1.3 theta_c`` of the free arch, shared by both
   scenarios;
2. the realized loop from the upper arch (branch A), warm-started; exactly two
   snaps are asserted (A -> B on the way out, B -> A on the way back); every
   state is labeled by its branch (between the snaps: B), the loop closure and
   the out-and-back agreement on each branch are measured;
3. ``E(s; theta)`` on a theta grid over ``[-theta_max, theta_max]``: the
   midpoint y pinned at ``s``, continuation outward from every well of that
   theta -- the A and B states of the loop there, so both valleys appear
   wherever they coexist -- merged by the lowest energy; every local extremum
   is released and matched to an unconstrained equilibrium.

Energies in ``EI/L``, ``s`` in ``L``, angles in rad.
"""
from __future__ import annotations

import paper_figures  # noqa: F401  (BLAS threads; puts this worktree's src/ on sys.path)

import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "config.yaml"
CACHE_DIR = HERE / "cache"
DATA_DIR = HERE / "data"
CACHE_VERSION = "rss-teaser-loop-v1"
CACHE_VERSION_V2 = "rss-teaser-loop-obstacle-v2"
#: modules of the 2D tag's src/ that sim_adapters uses; each must load from there
SIM2D_MODULES = ("config", "contact", "env_factory", "newton", "SimulatorEnv_2D")

sa = None                                # the tag's sim_adapters, see load_sim2d()


def load_cfg(path=CONFIG_PATH):
    return yaml.safe_load(Path(path).read_text())


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------- setup

def load_sim2d(repo):
    """Import ``sim_adapters`` (and through it ``src/``) of the 2D tag worktree.

    Its ``src/`` goes first on ``sys.path``, ahead of this worktree's; the
    modules it needs must not have been imported from elsewhere already."""
    global sa
    if sa is not None:
        return sa
    repo = Path(repo).expanduser().resolve()
    src = repo / "src"
    for name in SIM2D_MODULES:
        m = sys.modules.get(name)
        if m is not None and not str(getattr(m, "__file__", "")).startswith(str(src)):
            raise RuntimeError(f"module {name} already imported from {m.__file__}, not {src}")
    if str(src) in sys.path:
        sys.path.remove(str(src))
    sys.path.insert(0, str(src))
    spec = importlib.util.spec_from_file_location(
        "nc2d_sim_adapters", repo / "paper_figures" / "common" / "sim_adapters.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod             # dataclasses look the module up
    spec.loader.exec_module(mod)
    for name in SIM2D_MODULES:
        f = str(sys.modules[name].__file__)
        if not f.startswith(str(src)):
            raise RuntimeError(f"{name} loaded from {f}, not from {src}")
    sa = mod
    return sa


def sim2d_commit(repo) -> str:
    out = subprocess.run(["git", "-C", str(Path(repo).expanduser()), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def physics_spec(cfg):
    """The settings the computation depends on (hashed into the cache key)."""
    lcfg = {k: v for k, v in cfg["landscape"].items() if k != "workers"}
    return {"version": CACHE_VERSION, "sim2d": cfg["sim2d"],
            "sim2d_commit": sim2d_commit(cfg["sim2d"]["repo"]), "model": cfg["model"],
            "homotopy": cfg["homotopy"], "landscape": lcfg, "obstacle": cfg["obstacle"]}


def spec_hash(spec) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def build_arch(model, obstacle=None):
    obs = []
    if obstacle is not None:
        obs = [sa.make_circle(obstacle["center"], obstacle["radius"], obstacle["k_contact"])]
    return sa.PlanarArch(material=model["material"], nv=model["nv"], length=model["length"],
                         eps=model["eps"], gravity=model["gravity"],
                         max_iter=model["newton_max_iter"], obstacles=obs,
                         kick_amp=model["kick_amp"],
                         descent_max_iter=model["descent_max_iter"])


# --------------------------------------------------------------- branches

def initial_branches(arch):
    """Upper (A) and lower (B) arches at theta_r = 0 from ``+/- A sin^2`` guesses."""
    out = {}
    for name, sign in (("upper", +1), ("lower", -1)):
        q0, amp = arch.initial_guess(sign)
        r = arch.solve(q0, 0.0)
        if not r.ok or r.min_eig <= 0.0:
            raise RuntimeError(f"{name} arch did not converge to a stable state "
                               f"(ok={r.ok}, min_eig={r.min_eig})")
        y = arch.nodes(r.q)[:, 1]
        out[name] = {"q": r.q, "s": arch.s_of(r.q), "iterations": r.iterations,
                     "min_eig": r.min_eig, "guess_amplitude": amp,
                     "asymmetry": float(np.abs(y - y[::-1]).max()),
                     "E": arch.total_energy(r.q) / arch.E_unit}
        log(f"  {name} arch: s = {out[name]['s']:+.5f} L, E = {out[name]['E']:.4f} EI/L, "
            f"{r.iterations} Newton iterations, min eig {r.min_eig:.3e}, "
            f"asymmetry {out[name]['asymmetry']:.1e} m")
    return out


def find_theta_c(arch, q0, h, direction=None, label="upper"):
    """Rotation direction and critical angle at which the branch through ``q0`` ends.

    Both directions are swept; the one whose branch ends first is chosen,
    unless ``direction`` (+1 / -1) is imposed.
    """
    step, jump = h["sweep_step"], h["jump_tol"] * arch.L
    found = {}
    for d in (+1, -1):
        q, s_prev, th_prev = q0, arch.s_of(q0), 0.0
        found[d] = None
        for i in range(1, int(round(h["sweep_limit"] / step)) + 1):
            th = d * i * step
            r = arch.solve(q, th, kicks=0, fallback=False)
            if not r.ok or abs(arch.s_of(r.q) - s_prev) > jump:
                found[d] = (th_prev, th, q)
                break
            q, s_prev, th_prev = r.q, arch.s_of(r.q), th
        log(f"  sweep {label} {'+' if d > 0 else '-'}: " +
            (f"branch ends between {found[d][0]:+.3f} and {found[d][1]:+.3f} rad"
             if found[d] else f"no snap up to {d * h['sweep_limit']:+.3f} rad"))
    snapping = {d: b for d, b in found.items() if b is not None}
    if direction is not None:
        snapping = {d: b for d, b in snapping.items() if d == direction}
    if not snapping:
        raise RuntimeError(f"no rotation direction ends the {label} branch"
                           + (f" in direction {direction:+d}" if direction else ""))
    d = min(snapping, key=lambda k: abs(snapping[k][1]))
    th_a, th_b, q_a = snapping[d]
    out = bisect_fold(arch, q_a, th_a, th_b, h, label)
    out.update({"direction": int(d),
                "no_snap": [int(k) for k, b in found.items() if b is None],
                "other_direction_branch_end": {int(k): [float(b[0]), float(b[1])]
                                               for k, b in found.items() if b is not None and k != d}})
    return out


def bisect_fold(arch, q_a, th_a, th_b, h, label="branch"):
    """Critical angle between ``th_a`` (the branch exists, state ``q_a``) and
    ``th_b`` (it does not: no solve, or a jump in s), by bisection."""
    jump = h["jump_tol"] * arch.L
    s_a = arch.s_of(q_a)
    n_bis = 0
    while abs(th_b - th_a) > h["bisection_tol"]:
        th_m = 0.5 * (th_a + th_b)
        r = arch.solve(q_a, th_m, max_iter=50, kicks=0, fallback=False)
        n_bis += 1
        if r.ok and abs(arch.s_of(r.q) - s_a) < jump:
            th_a, q_a, s_a = th_m, r.q, arch.s_of(r.q)
        else:
            th_b = th_m
    r = arch.solve(q_a, th_a, max_iter=50, kicks=0, fallback=False)
    out = {"branch": label, "theta_c": float(th_a), "theta_c_bracket": [float(th_a), float(th_b)],
           "s_at_fold": arch.s_of(r.q), "min_eig_at_fold": float(r.min_eig),
           "E_at_fold": arch.total_energy(r.q) / arch.E_unit, "nodes_at_fold": arch.nodes(r.q),
           "contact_at_fold": arch.contact_energy(r.q) / arch.E_unit,
           "kappa_at_fold": arch.schur_curvature(r.J) * arch.L ** 3 / arch.env.EI,
           "bisection_steps": n_bis}
    log(f"  {label} branch: theta_c = {th_a:+.6f} rad ({np.degrees(th_a):+.3f} deg), bracket "
        f"width {abs(th_b - th_a):.1e}, {n_bis} bisection steps; at the fold s = "
        f"{out['s_at_fold']:+.4f}, min eig {out['min_eig_at_fold']:.3e}")
    return out


def loop_schedule(theta_max, M, direction=+1):
    """``theta_k``, k = 0..M: 0 -> d theta_max -> -d theta_max -> 0 in four legs of
    ``M/4`` equal steps. Also the integer grid index ``j_k`` (``theta_k = j_k
    theta_max / (M/4)``) and the leg (0..3) of each step."""
    if M % 4:
        raise ValueError(f"homotopy.steps = {M} is not divisible by 4")
    q = M // 4
    j = np.concatenate([np.arange(0, q + 1), np.arange(q - 1, -q - 1, -1), np.arange(-q + 1, 1)])
    leg = np.minimum(np.maximum(np.arange(M + 1) - 1, 0) // q, 3)
    return direction * j * theta_max / q, direction * j, leg


def rollout(arch, q_start, thetas, label):
    """Warm-started quasi-static path; every state stable (see ``PlanarArch.solve``)."""
    rec = {k: [] for k in ("s", "E", "E_el", "iterations", "first_attempt", "attempts",
                           "min_eig", "kappa", "nodes", "contact")}
    q = q_start
    t0 = time.time()
    for k, th in enumerate(thetas):
        r = arch.solve(q, th)
        if not r.ok:
            raise RuntimeError(f"{label}: step {k} (theta {th:.5f}) did not converge: {r.attempts}")
        q = r.q
        rec["s"].append(arch.s_of(q))
        rec["E"].append(arch.total_energy(q) / arch.E_unit)
        rec["E_el"].append(arch.elastic_energy(q) / arch.E_unit)
        rec["iterations"].append(r.iterations)
        rec["first_attempt"].append(r.attempts[0][1])
        rec["attempts"].append("+".join(a[0] for a in r.attempts))
        rec["min_eig"].append(r.min_eig)
        rec["kappa"].append(arch.schur_curvature(r.J) * arch.L ** 3 / arch.env.EI)
        rec["nodes"].append(arch.nodes(q).copy())
        rec["contact"].append(arch.contact_energy(q) / arch.E_unit)
    out = {k: (np.array(v) if k != "attempts" else v) for k, v in rec.items()}
    log(f"  {label}: {len(thetas)} states in {time.time() - t0:.1f} s, "
        f"Newton iterations median {np.median(out['iterations']):.0f}, max {out['iterations'].max()}")
    return out


def detect_snap(path, h, L):
    ds = np.abs(np.diff(path["s"]))
    its = path["iterations"][1:]
    med_ds, med_it = float(np.median(ds)), float(np.median(its))
    jump = (ds > h["snap_ratio"] * med_ds) & (ds > h["snap_min_jump"] * L)
    spike = its > h["snap_ratio"] * max(med_it, 1.0)
    steps = np.nonzero(jump | spike)[0] + 1
    return steps, {"median_ds": med_ds, "median_iterations": med_it,
                   "jump_steps": (np.nonzero(jump)[0] + 1).tolist(),
                   "spike_steps": (np.nonzero(spike)[0] + 1).tolist()}


# -------------------------------------------------------------- landscape

_ARCH = {}


def _worker_arch(model, obstacle):
    key = json.dumps([model, obstacle], sort_keys=True, default=float)
    if key not in _ARCH:
        _ARCH[key] = build_arch(model, obstacle)
    return _ARCH[key]


def _predict(arch, q, s0, J, s1):
    """First-order continuation predictor in s, from the constrained Jacobian."""
    cf = arch.free_pinned
    q1 = q.copy()
    q1[arch.pin] = s1
    try:
        dq = -np.linalg.solve(J[np.ix_(cf, cf)], J[cf, arch.pin]) * (s1 - s0)
    except np.linalg.LinAlgError:
        return q1
    if np.abs(dq).max() < 0.05 * arch.L:
        q1[cf] += dq
    return q1


def landscape_job(job):
    """``E(s; theta)`` at one theta: sweeps from each well, merged, validated."""
    arch = _worker_arch(job["model"], job["obstacle"])
    th, grid = job["theta"], np.asarray(job["s_grid"])
    pts, fails, wells = [], [], []
    t0 = time.time()
    for wi, (branch, qw) in enumerate(zip(job["well_branches"], job["wells"])):
        r0 = arch.solve(qw, th)
        sw = arch.s_of(r0.q)
        wells.append({"branch": branch, "s": sw, "E": arch.total_energy(r0.q) / arch.E_unit,
                      "min_eig": r0.min_eig, "q": r0.q,
                      "ds_from_seed": abs(sw - arch.s_of(qw)) / arch.L})
        pts.append(dict(i=-1, s=sw, E=wells[-1]["E"], dEds=0.0, eig=r0.min_eig, its=0,
                        well=wi, dir=0, q=r0.q))
        for d in (+1, -1):
            idx = np.nonzero(grid > sw + 1e-12)[0] if d > 0 else np.nonzero(grid < sw - 1e-12)[0][::-1]
            q_prev, s_prev, J_prev = r0.q, sw, r0.J
            for i in idx:
                s = float(grid[i])
                r = arch.solve(_predict(arch, q_prev, s_prev, J_prev, s), th, s=s,
                               max_iter=job["max_iter"])
                if not r.ok:
                    fails.append({"s": s, "well": wi, "dir": d, "attempts": r.attempts})
                    continue
                f = arch.residual(r.q)
                pts.append(dict(i=int(i), s=s, E=arch.total_energy(r.q) / arch.E_unit,
                                dEds=float(f[arch.pin] / arch.F_unit), eig=r.min_eig,
                                its=r.iterations, well=wi, dir=d, q=r.q))
                q_prev, s_prev, J_prev = r.q, s, r.J

    # merge: lowest energy per grid point, plus the wells themselves
    best = {}
    for p in pts:
        if p["i"] >= 0 and (p["i"] not in best or p["E"] < best[p["i"]]["E"]):
            best[p["i"]] = p
    grid_E = np.full(len(grid), np.nan)
    for i, p in best.items():
        grid_E[i] = p["E"]
    curve = sorted(list(best.values()) + [p for p in pts if p["i"] < 0], key=lambda p: p["s"])

    extrema = validate_extrema(arch, th, curve, job["match_tol"])
    by_well = {}
    for p in pts:
        by_well.setdefault(f"{p['well']}{'+' if p['dir'] >= 0 else '-'}", []).append(
            (p["s"], p["E"], p["dEds"]))
    return {
        "j": job["j"], "theta": th,
        "grid_E": grid_E,
        "curve_s": np.array([p["s"] for p in curve]),
        "curve_E": np.array([p["E"] for p in curve]),
        "curve_dEds": np.array([p["dEds"] for p in curve]),
        "curve_eig": np.array([p["eig"] for p in curve]),
        "curve_src": np.array([p["well"] * 10 + p["dir"] for p in curve]),
        "curve_is_well": np.array([p["i"] < 0 for p in curve]),
        "wells": [{k: v for k, v in w.items() if k != "q"} for w in wells],
        "sweeps": {k: np.array(sorted(v)) for k, v in by_well.items()},
        "extrema": extrema,
        "n_fail": len(fails),
        "fails": [{"s": f["s"], "well": f["well"], "dir": f["dir"]} for f in fails],
        "n_points": len(pts),
        "seconds": time.time() - t0,
    }


def validate_extrema(arch, th, curve, tol):
    """Release every interior local min / max of the merged curve and match it
    to an unconstrained equilibrium (stable for minima, a saddle for maxima)."""
    E = np.array([p["E"] for p in curve])
    out = []
    for i in range(1, len(curve) - 1):
        is_min = E[i] < E[i - 1] and E[i] <= E[i + 1]
        is_max = E[i] > E[i - 1] and E[i] >= E[i + 1]
        if not (is_min or is_max):
            continue
        p = curve[i]
        if is_min:
            r = arch.solve(p["q"], th)
        else:
            r = arch.solve(p["q"], th, kicks=0, fallback=False)
        rec = {"kind": "min" if is_min else "max", "s": p["s"], "E": p["E"],
               "is_well_point": p["i"] < 0, "converged": bool(r.ok)}
        if r.ok:
            s_eq, E_eq = arch.s_of(r.q), arch.total_energy(r.q) / arch.E_unit
            # a maximum that is a crossing of two continuation branches is a kink,
            # not a stationary point: the slope does not change sign smoothly there
            same_branch = (curve[i - 1]["well"], curve[i - 1]["dir"]) == (p["well"], p["dir"]) \
                == (curve[i + 1]["well"], curve[i + 1]["dir"])
            rec.update({"s_eq": s_eq, "E_eq": E_eq, "min_eig_eq": r.min_eig,
                        "ds": abs(s_eq - p["s"]) / arch.L, "dE": abs(E_eq - p["E"]),
                        "smooth": bool(same_branch or p["i"] < 0)})
            rec["match"] = bool(rec["ds"] <= tol[0] and rec["dE"] <= tol[1]
                                and (r.min_eig > 0) == is_min)
        else:
            rec["match"] = False
        out.append(rec)
    return out


# ------------------------------------------------------------------ driver

def branch_labels(n_states, k_snaps):
    """``A`` before the first snap and after the second, ``B`` between them."""
    lab = np.array(["A"] * n_states)
    lab[k_snaps[0]:k_snaps[1]] = "B"
    return lab


def visit_spread(path, j, label, L):
    """Max node distance between states of one branch visited at the same theta
    (out and back on a branch, and the loop's start vs its end), in L."""
    worst = {"A": 0.0, "B": 0.0}
    groups = {}
    for k in range(len(j)):
        groups.setdefault((int(j[k]), label[k]), []).append(k)
    for (jj, b), ks in groups.items():
        if len(ks) > 1:
            X = path["nodes"][ks]
            worst[b] = max(worst[b], float(np.abs(X - X[0]).max()) / L)
    return worst


def scenario(cfg, name, obstacle, theta_max=None, s_max=None, direction=None, lc=None,
             theta_star_factor=None):
    """Folds, the realized loop and the landscape jobs of one scenario
    (``lc``: the landscape block, default ``cfg["landscape"]``)."""
    log(f"[{name}] building the arch" + (f" with obstacle {obstacle}" if obstacle else ""))
    arch = build_arch(cfg["model"], obstacle)
    h, lc = cfg["homotopy"], lc or cfg["landscape"]
    if theta_star_factor is None:
        theta_star_factor = cfg["draw"]["theta_star_factor"]
    res = {"name": name, "obstacle": obstacle}
    if obstacle is not None:
        q_test = arch.initial_guess(+1)[0]
        q_test[1::2] *= 1.25           # push nodes into the circle for a contact check
        res["contact_fd_error"] = sa.check_contact_energy(arch.obstacles, q_test)
        log(f"  contact energy vs src/contact.py forces: max rel error {res['contact_fd_error']:.2e}")
    res["branches"] = initial_branches(arch)
    res["theta_c"] = find_theta_c(arch, res["branches"]["upper"]["q"], h, direction, "upper")
    d = res["theta_c"]["direction"]
    res["theta_c_rev"] = find_theta_c(arch, res["branches"]["lower"]["q"], h, -d, "lower")
    if theta_max is None:
        theta_max = h["theta_max_factor"] * abs(res["theta_c"]["theta_c"])
    theta_max = float(abs(theta_max))
    for key in ("theta_c", "theta_c_rev"):
        if abs(res[key]["theta_c"]) >= theta_max:
            raise RuntimeError(f"[{name}] |{key}| = {abs(res[key]['theta_c']):.4f} >= theta_max "
                               f"= {theta_max:.4f}: that fold is never reached")
    res["theta_max"] = theta_max
    M = h["steps"]
    thetas, j, leg = loop_schedule(theta_max, M, d)
    lam = np.arange(M + 1) / M
    res.update({"lam": lam, "theta": thetas, "j": j, "leg": leg, "M": M,
                "dtheta": theta_max / (M // 4), "direction": d})
    log(f"  theta_max = {theta_max:.6f} rad; loop 0 -> {d * theta_max:+.4f} -> {-d * theta_max:+.4f}"
        f" -> 0 over {M} steps of {res['dtheta']:.5f} rad")
    res["path"] = p = rollout(arch, res["branches"]["upper"]["q"], thetas, "realized loop")
    steps, info = detect_snap(p, h, arch.L)
    res["snap_detection"] = info
    if len(steps) != h["n_snaps"]:
        raise RuntimeError(f"[{name}] expected exactly {h['n_snaps']} snaps, found steps "
                           f"{steps.tolist()} ({info})")
    k1, k2 = (int(k) for k in steps)
    if not (leg[k1] in (0, 1) and leg[k2] in (2, 3) and np.sign(p["s"][k1]) != np.sign(p["s"][k1 - 1])
            and np.sign(p["s"][k2]) != np.sign(p["s"][k2 - 1])):
        raise RuntimeError(f"[{name}] snaps at steps {k1}, {k2} are not A->B on the way out and "
                           f"B->A on the way back (legs {leg[k1]}, {leg[k2]})")
    res["k_snaps"] = [k1, k2]
    for k in (k1, k2):
        log(f"  snap at step {k}: theta {thetas[k - 1]:+.4f} -> {thetas[k]:+.4f} rad (lambda "
            f"{lam[k]:.4f}), s {p['s'][k - 1]:+.4f} -> {p['s'][k]:+.4f}, Newton iterations "
            f"{p['iterations'][k]} ({p['attempts'][k]}) vs median {info['median_iterations']:.0f}; "
            f"min eig before {p['min_eig'][k - 1]:.3e}")
    res["branch"] = label = branch_labels(M + 1, res["k_snaps"])
    res["visit_spread"] = visit_spread(p, j, label, arch.L)
    res["closure"] = float(np.abs(p["nodes"][-1] - p["nodes"][0]).max()) / arch.L
    log(f"  same branch, same theta, different visit: max node distance A {res['visit_spread']['A']:.2e} L, "
        f"B {res['visit_spread']['B']:.2e} L; loop closure {res['closure']:.2e} L")
    # theta grid of the landscape (step-grid indices): uniform + both snaps + theta*
    # + the refinement windows (around the folds and theta = 0)
    q = M // 4
    jg = {int(v) for v in np.round(np.linspace(-q, q, lc["n_theta"]))}
    for k in (k1, k2):
        jg |= {int(j[k - 1]), int(j[k])}
    jg.add(int(round(theta_star_factor * res["theta_c"]["theta_c"] / res["dtheta"])))
    centers = {"fold_fwd": res["theta_c"]["theta_c"], "fold_rev": res["theta_c_rev"]["theta_c"],
               "zero": 0.0}
    for rf in lc.get("refine", []):
        c, hw, st = centers[rf["at"]], rf["half_width_rad"], rf["step_rad"]
        for t in np.arange(c - hw, c + hw + 1e-12, st):
            jg.add(int(np.clip(round(t / res["dtheta"]), -q, q)))
    res["j_grid"] = sorted(jg)
    if s_max is None:                  # 1.2 x the arch amplitude (shared by both scenarios)
        s_max = lc["s_max_factor"] * abs(res["branches"]["upper"]["s"])
    res["s_grid"] = np.linspace(-s_max, s_max, lc["n_s"])
    jobs = []
    for jj in res["j_grid"]:
        wells, wb = [], []
        for b in ("A", "B"):
            ks = np.nonzero((j == jj) & (label == b))[0]
            if len(ks):
                wells.append(p["nodes"][ks[0]].reshape(-1))
                wb.append(b)
        if not wells:
            raise RuntimeError(f"[{name}] no loop state at theta index {jj}")
        jobs.append({"scenario": name, "j": jj, "theta": float(jj * res["dtheta"]),
                     "wells": wells, "well_branches": wb, "s_grid": res["s_grid"],
                     "model": cfg["model"], "obstacle": obstacle, "max_iter": lc["max_iter"],
                     "match_tol": lc["min_match_tol"]})
    return arch, res, jobs


def compute(cfg, workers=None, rollout_only=False):
    """Both scenarios; returns ``{name: result}``."""
    load_sim2d(cfg["sim2d"]["repo"])
    t0 = time.time()
    arch, free, jobs = scenario(cfg, "free", None)
    results = {"free": free}
    all_jobs = list(jobs)
    ob = cfg["obstacle"]
    if ob.get("enabled", False):
        A0 = free["branches"]["upper"]["s"]
        spec = {"center": [ob["center_x"] * arch.ell, ob["bottom"] * A0 + ob["radius"] * arch.L],
                "radius": ob["radius"] * arch.L, "k_contact": ob["k_contact"]}
        _, obst, jobs = scenario(cfg, "obstacle", spec, theta_max=free["theta_max"],
                                 s_max=float(free["s_grid"][-1]), direction=free["direction"])
        results["obstacle"] = obst
        all_jobs += jobs
    if rollout_only:
        return results
    n = workers or cfg["landscape"].get("workers", 1)
    n = max(1, min(int(n), 4, len(all_jobs), mp.cpu_count()))
    log(f"landscapes: {len(all_jobs)} theta values on {n} processes")
    t1 = time.time()
    if n > 1:
        with mp.get_context("fork").Pool(n) as pool:
            outs = pool.map(landscape_job, all_jobs, chunksize=1)
    else:
        outs = [landscape_job(jb) for jb in all_jobs]
    for jb, o in zip(all_jobs, outs):
        results[jb["scenario"]].setdefault("landscapes", {})[o["j"]] = o
    for name, res in results.items():
        ls = res["landscapes"]
        n_fail = sum(o["n_fail"] for o in ls.values())
        n_pts = sum(o["n_points"] for o in ls.values())
        log(f"  [{name}] {len(ls)} landscapes, {n_pts} constrained states, {n_fail} failed points "
            f"(dropped), {sum(o['seconds'] for o in ls.values()):.0f} s CPU")
    log(f"computation done in {time.time() - t0:.0f} s (landscapes {time.time() - t1:.0f} s)")
    return results


def place_obstacle(spec, depth, k_contact, arch_free, q_upper_free):
    """One circle ``spec = (side, x / clamp distance, radius / L[, depth])`` in meters: it
    reaches ``depth`` x the height of the free theta = 0 arch at its x (above:
    its lowest point; below: its highest point, at minus that height)."""
    side, xf, rad, *rest = spec
    depth = rest[0] if rest else depth
    x = xf * arch_free.ell
    nd = arch_free.nodes(q_upper_free)
    y_arch = float(np.interp(x, nd[:, 0], nd[:, 1]))
    r = rad * arch_free.L
    sign = {"above": 1.0, "below": -1.0}[side]
    return {"center": [float(x), float(sign * (depth * y_arch + r))], "radius": float(r),
            "k_contact": float(k_contact)}


def physics_spec_v2(cfg):
    lcfg = {k: v for k, v in cfg["landscape_v2"].items() if k != "workers"}
    return {"version": CACHE_VERSION_V2, "sim2d": cfg["sim2d"],
            "sim2d_commit": sim2d_commit(cfg["sim2d"]["repo"]), "model": cfg["model"],
            "homotopy": cfg["homotopy"], "landscape": lcfg, "obstacle": cfg["obstacle_v2"],
            "theta_star_factor": cfg["draw_v2"]["theta_star_factor"]}


def compute_v2(cfg, ref, workers=None):
    """The v2 obstacle scenario (``obstacle_v2``, one circle) on the
    ``landscape_v2`` grid; theta_max, direction and s range of the free arch
    ``ref`` (the v1 cache)."""
    load_sim2d(cfg["sim2d"]["repo"])
    t0 = time.time()
    ov = cfg["obstacle_v2"]
    free = build_arch(cfg["model"])
    spec = place_obstacle((ov["side"], ov["x_frac"], ov["radius"]), ov["depth"], ov["k_contact"],
                          free, ref["branches"]["upper"]["q"])
    _, res, jobs = scenario(cfg, "obstacle_v2", spec, theta_max=ref["theta_max"],
                            s_max=float(ref["s_grid"][-1]), direction=ref["direction"],
                            lc=cfg["landscape_v2"],
                            theta_star_factor=cfg["draw_v2"]["theta_star_factor"])
    n = max(1, min(int(workers or cfg["landscape_v2"]["workers"]), 4, len(jobs)))
    log(f"landscapes: {len(jobs)} theta values on {n} processes")
    with mp.get_context("fork").Pool(n) as pool:
        outs = pool.map(landscape_job, jobs, chunksize=1)
    res["landscapes"] = {o["j"]: o for o in outs}
    log(f"  {len(outs)} landscapes, {sum(o['n_points'] for o in outs)} constrained states, "
        f"{sum(o['n_fail'] for o in outs)} failed points (dropped), "
        f"{sum(o['seconds'] for o in outs):.0f} s CPU; done in {time.time() - t0:.0f} s")
    return res


def load_or_compute_v2(cfg, force=False, workers=None):
    spec = physics_spec_v2(cfg)
    path = CACHE_DIR / f"rss_teaser_loop_obstacle_v2_{spec_hash(spec)}.pkl"
    if path.exists() and not force:
        log(f"cached computation: {path}")
        with open(path, "rb") as f:
            return pickle.load(f)
    res = compute_v2(cfg, load_or_compute(cfg)["free"], workers)
    res["_hash"], res["_spec"] = path.stem.rsplit("_", 1)[-1], spec
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(res, f)
    log(f"cached to {path}")
    return res


def cache_path(cfg):
    spec = physics_spec(cfg)
    return CACHE_DIR / f"rss_teaser_loop_{spec_hash(spec)}.pkl", spec


def load_or_compute(cfg, force=False, workers=None):
    path, spec = cache_path(cfg)
    if path.exists() and not force:
        log(f"cached computation: {path}")
        with open(path, "rb") as f:
            return pickle.load(f)
    res = compute(cfg, workers)
    res["_hash"], res["_spec"] = path.stem.rsplit("_", 1)[-1], spec
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(res, f)
    log(f"cached to {path}")
    return res


# ----------------------------------------------------------------- summary

def summarize(sc):
    """Numbers for the report and landscape_summary.json."""
    p, lam, th = sc["path"], sc["lam"], sc["theta"]
    tc, tr = sc["theta_c"], sc["theta_c_rev"]

    def fold(t):
        return {"theta_c_rad": t["theta_c"], "theta_c_deg": float(np.degrees(t["theta_c"])),
                "bracket_rad": t["theta_c_bracket"], "s_at_fold": t["s_at_fold"],
                "E_at_fold": t["E_at_fold"], "min_eig_at_fold": t["min_eig_at_fold"],
                "kappa_at_fold": t["kappa_at_fold"], "directions_without_snap": t["no_snap"]}

    out = {
        "theta_c_forward": fold(tc), "theta_c_reverse": fold(tr),
        "reverse_over_forward": tr["theta_c"] / tc["theta_c"],
        "theta_max_rad": sc["theta_max"], "theta_max_over_theta_c": sc["theta_max"] / abs(tc["theta_c"]),
        "steps": sc["M"], "dtheta_rad": sc["dtheta"],
        "snaps": [], "snap_detection": sc["snap_detection"],
        "newton_iterations_median": float(np.median(p["iterations"][1:])),
        "newton_iterations_max_elsewhere": int(np.max(np.delete(p["iterations"][1:],
                                                                [k - 1 for k in sc["k_snaps"]]))),
        "same_branch_revisit_max_node_distance_L": sc["visit_spread"],
        "loop_closure_max_node_distance_L": sc["closure"],
        "min_eig_along_loop": float(np.min(p["min_eig"])),
        "branches": {n: {kk: v for kk, v in b.items() if kk != "q"}
                     for n, b in sc["branches"].items()},
    }
    for k, kind in zip(sc["k_snaps"], ("A->B (forward leg)", "B->A (return leg)")):
        out["snaps"].append({
            "kind": kind, "k": k, "lambda": float(lam[k]),
            "theta_before_after_rad": [float(th[k - 1]), float(th[k])],
            "s_before_after": [float(p["s"][k - 1]), float(p["s"][k])],
            "E_before_after": [float(p["E"][k - 1]), float(p["E"][k])],
            "newton_iterations": int(p["iterations"][k]), "attempts": p["attempts"][k],
            "min_eig_before": float(p["min_eig"][k - 1])})
    if "contact_fd_error" in sc:
        out["contact_energy_fd_rel_error"] = sc["contact_fd_error"]
        out["contact_energy_max_along_loop"] = float(np.max(p["contact"]))
    if "landscapes" not in sc:
        return out
    val = []
    for jj in sorted(sc["landscapes"]):
        o = sc["landscapes"][jj]
        mins = [e for e in o["extrema"] if e["kind"] == "min"]
        maxs = [e for e in o["extrema"] if e["kind"] == "max"]
        val.append({
            "j": jj, "theta": o["theta"], "n_points": o["n_points"], "n_failed": o["n_fail"],
            "wells": [{kx: w[kx] for kx in ("branch", "s", "E", "min_eig", "ds_from_seed")}
                      for w in o["wells"]],
            "minima": [{kx: e.get(kx) for kx in ("s", "E", "s_eq", "E_eq", "ds", "dE",
                                                 "min_eig_eq", "match", "is_well_point")}
                       for e in mins],
            "maxima": [{kx: e.get(kx) for kx in ("s", "E", "s_eq", "E_eq", "ds", "dE",
                                                 "min_eig_eq", "match", "smooth")}
                       for e in maxs],
            "all_minima_match": all(e["match"] for e in mins),
        })
    out["validation"] = val
    two = [v["theta"] for v in val if len(v["minima"]) >= 2]
    out["two_minima_theta_range"] = [float(min(two)), float(max(two))] if two else None
    out["all_minima_match"] = bool(all(v["all_minima_match"] for v in val))
    out["n_minima"] = int(sum(len(v["minima"]) for v in val))
    out["n_minima_matched"] = int(sum(sum(m["match"] for m in v["minima"]) for v in val))
    out["n_failed_points"] = int(sum(v["n_failed"] for v in val))
    out["n_points"] = int(sum(v["n_points"] for v in val))
    return out


def print_report(summary):
    for name in ("obstacle", "free"):
        if name not in summary:
            continue
        s = summary[name]
        f, r = s["theta_c_forward"], s["theta_c_reverse"]
        print(f"\n[{name}]")
        print(f"  forward fold theta_c = {f['theta_c_rad']:+.6f} rad ({f['theta_c_deg']:+.3f} deg); "
              f"reverse fold {r['theta_c_rad']:+.6f} rad ({r['theta_c_deg']:+.3f} deg); "
              f"ratio {s['reverse_over_forward']:+.4f}; theta_max {s['theta_max_rad']:.6f} rad "
              f"({s['theta_max_over_theta_c']:.3f} theta_c)")
        for sn in s["snaps"]:
            print(f"  snap {sn['kind']}: step {sn['k']} (lambda {sn['lambda']:.4f}), theta "
                  f"{sn['theta_before_after_rad'][0]:+.4f} -> {sn['theta_before_after_rad'][1]:+.4f}, "
                  f"s/L {sn['s_before_after'][0]:+.4f} -> {sn['s_before_after'][1]:+.4f}, E "
                  f"{sn['E_before_after'][0]:.3f} -> {sn['E_before_after'][1]:.3f}, Newton "
                  f"{sn['newton_iterations']} ({sn['attempts']}) vs median {s['newton_iterations_median']:.0f}")
        vs = s["same_branch_revisit_max_node_distance_L"]
        print(f"  revisits on one branch: A {vs['A']:.1e} L, B {vs['B']:.1e} L; loop closure "
              f"{s['loop_closure_max_node_distance_L']:.1e} L; lowest Hessian eigenvalue on the loop "
              f"{s['min_eig_along_loop']:.3e}")
        if "validation" not in s:
            continue
        print(f"  landscapes: {s['n_points']} constrained states, {s['n_failed_points']} failed (dropped); "
              f"minima matched to equilibria: {s['n_minima_matched']}/{s['n_minima']}; two minima for "
              f"theta in {s['two_minima_theta_range']}")
        for v in s["validation"]:
            mins = ", ".join(f"{m['s']:+.3f}{'*' if m['is_well_point'] else ''}"
                             f"({'ok' if m['match'] else 'NO'})" for m in v["minima"])
            maxs = ", ".join(f"{m['s']:+.3f}({'saddle' if m['match'] else 'kink' if not m.get('smooth', True) else 'NO'})"
                             for m in v["maxima"])
            print(f"    theta {v['theta']:+.4f}: minima [{mins}]  maxima [{maxs}]  failed {v['n_failed']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    ap.add_argument("--workers", type=int, default=None, help="processes (at most 4)")
    ap.add_argument("--rollout-only", action="store_true",
                    help="folds, loop and snaps only (no landscapes, nothing cached)")
    ap.add_argument("--v2", action="store_true",
                    help="the v2 obstacle scenario (obstacle_v2, landscape_v2) instead")
    ap.add_argument("--config", default=str(CONFIG_PATH))
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)
    if args.v2:
        sc = load_or_compute_v2(cfg, args.force, args.workers)
        print_report({"obstacle": summarize(sc), "free": summarize(load_or_compute(cfg)["free"])})
        return
    if args.rollout_only:
        res = compute(cfg, args.workers, rollout_only=True)
    else:
        res = load_or_compute(cfg, args.force, args.workers)
    summary = {"cache_hash": res.get("_hash"), "settings": res.get("_spec"),
               "units": {"s": "L", "E": "EI/L", "theta": "rad"}}
    for name in ("free", "obstacle"):
        if name in res:
            summary[name] = summarize(res[name])
    if not args.rollout_only:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        (DATA_DIR / "landscape_summary.json").write_text(
            json.dumps(summary, indent=1, default=float) + "\n")
        log(f"summary: {DATA_DIR / 'landscape_summary.json'}")
    print_report(summary)


if __name__ == "__main__":
    main()
