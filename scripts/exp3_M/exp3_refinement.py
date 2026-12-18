"""Experiment 3 (TRO): the homotopy step count M -- refinement (C), peak memory (D), timing (E).

Scenes S1 (terminal shape, native M = 100) and P1 (mid-node path, native M = 200) of the v3
batches (the 30 cm planar30 cord and pegs), set up exactly as their H1 gradient checks set
them up (train_shape.py / train_path.py ``check``, called by exp1_batch.py /
planar30_batch.py): the batch configs, targets and common initializations of
runs/exp1_S/v3_20261217-1217 (S1: config/task_shape_S1_30cm.yaml) and
runs/exp2_P/v3_20261217-0214 (P1: config/task_path_P1_planar30.yaml, x, z, phi only), read
in place; copies go to OUT/config/.  S1 at its common initialization; P1 at ours' trained
motion (P1/P1_net_state_lbfgs_s<seed>.npz, the batch's H1 check at the final motion,
check_P1_net_s<seed>_final.json): P1's initialization holds the gripper still, so every step has
the same sensitivity and the frozen tangent is exact there -- nothing to measure.  The loss is the
training's (train.rate_scale, the workspace projection, the state and stability penalties,
snaps rejected); the penalties are inactive at these initializations (recorded per job:
``penalties``), so the frozen-tangent analysis of the task rows is the whole gradient.

Changing M.  lambda in [0, 1] stays and only the step count changes, dlam = 1/M: the
environment is built once at its native M (initial approach, settled equilibrium and frame
state, pegs, quadrature, model parameters) and then ``env.Nsteps = M``, ``env.dlamda = 1/M``
(``env.dt = total_time/M`` is unused: the quasi-static step has no inertia).  This is what
``rod.dt = total_time/M`` in the config would give, without rebuilding.  The network
(traj_opt.NetRates) maps lambda_k = k/M to the rate, u_k = u0 + dlam sum_{i<=k} r(lambda_i),
so one xi gives the commands of every M.  xi is the batch check's: the common initialization
of (scene, seed) fitted at the native M.  No training.

Losses.  S1: the fixed target shape (terminal).  P1: sum_k dlam |x_mid,k - p(lambda_k)|^2;
the M = 200 reference is kept as it is and, for other M, p(lambda_k) is sampled from the
cubic spline (scipy CubicSpline, not-a-knot) through p(0) = m0 (the mid node of the start
equilibrium, stored with the target) and the M = 200 points p(k/200); M = 200 uses the
reference itself.

Gradients (paper notation, D_k = S_k B_k = -G_x^{-1} G_z B, N_f x 6):
  state-based  g_j  = sum_{k>=j} w_k D_k^T a_k     online (Algorithm 1), and reverse
  frozen       gh_j = D_j^T sum_{k>=j} w_k a_k     reverse
  dL/dxi = dlam sum_j R_j^T g_j,  R_j = dr_j/dxi.
  Bound: |grad_hat - grad| <= dlam sum_j |R_j| sum_{k>=j} |w_k| |D_j - D_k| |a_k|  (spectral).
  w_k a_k are the rows dL/dq_free,k of the code; S1: w_M = 1; P1: w_k = dlam,
  a_k = 2 (x_mid,k - p_k) on the mid node.

Subcommands
-----------
``C``       refinement: per (scene, seed, M) one subprocess (``--job``); jobs at the native M
            run first and must reproduce the batch checks (difference < 1e-6, 1e-3 across NumPy versions, of fd,
            state, frozen and their errors at h = 1e-6, per direction), else C stops.
            Newton tolerance x1e-3 (the checks' --tol-factor).  Central differences along
            4 fixed unit directions (the checks' generator, seed + 77) for h in 1e-4..1e-8;
            a perturbed rollout is on the base branch when its snap steps and per-peg
            contact onsets equal the base's and its final RMS moves by at most
            10 h |grad L| / (2 rms) (10x the first-order bound); others are flagged.
``D``       peak memory, seed 0: one fresh subprocess per (scene, M, implementation), run one
            at a time; implementations online (online_record off: nothing kept that grows
            with M), reverse_state, reverse_frozen, and ``mech`` (the rollout alone, no
            gradient storage) as the baseline.  tracemalloc (started after the setup) and
            ru_maxrss; no recording, plots or per-step diagnostics.  Training tolerance.
``E``       timing, seed 0, one process, OMP/OPENBLAS/MKL threads = 1, 1 warmup + 5 repeats
            (round robin over the implementations), median and IQR; mechanics vs gradient
            time (traj_opt.Evaluator's split), Newton iterations per step, and one extra
            untimed pass counting factorizations and triangular solves.  Training tolerance.
            NOTHING ELSE MAY RUN ON THE MACHINE DURING E.
``report``  regenerates the CSVs and summary.md from raw/ (no experiment is rerun).

    python scripts/exp3_M/exp3_refinement.py C --dir runs/exp3_M/v1_<stamp> --workers 7
    python scripts/exp3_M/exp3_refinement.py D --dir runs/exp3_M/v1_<stamp>
    python scripts/exp3_M/exp3_refinement.py E --dir runs/exp3_M/v1_<stamp>
    python scripts/exp3_M/exp3_refinement.py report --dir runs/exp3_M/v1_<stamp>

(bash scripts/exp3_M/run_exp3_v1.sh wraps these.)  ``--smoke`` on C / D / E: seed 0, S1 M in
{50, 100}, P1 M in {100, 200}, 1 direction, h = 1e-6; D at M = 50; E native M, 1 repeat.
"""
import os
import sys
from pathlib import Path

# E needs single-threaded BLAS; set before NumPy is loaded, for every subcommand alike
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[2]          # scripts/exp3_M/ -> repository root
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import argparse
from argparse import Namespace
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import gc
import hashlib
import importlib
import json
import resource
import shutil
import subprocess
import time
import tracemalloc

import numpy as np
import scipy
import scipy.linalg
from scipy.interpolate import CubicSpline

import newton
import traj_opt as T
from SimulatorEnv_3D import boundary_jacobian

BATCH_S = ROOT / "runs" / "exp1_S" / "v3_20261217-1217"
BATCH_P = ROOT / "runs" / "exp2_P" / "v3_20261217-0214"
#: ``init``: the initialization of the batch's H1 checks (train_path --init; S: the designed one);
#: ``xi_from``: the motion the check was made at instead (its xi_final; ``check`` its report suffix)
SCENES = {
    "S1": {"module": "train_shape", "batch": BATCH_S, "config": "task_shape_S1_30cm.yaml", "native": 100,
           "init": None, "xi_from": None, "check": ""},
    "P1": {"module": "train_path", "batch": BATCH_P, "config": "task_path_P1_planar30.yaml", "native": 200,
           "init": "hold", "xi_from": "P1/P1_net_state_lbfgs_s{seed}.npz", "check": "_final"},
}


def check_file(scene, seed):
    """The batch's H1 check this (scene, seed) reproduces."""
    spec = SCENES[scene]
    return spec["batch"] / "checks" / scene / f"check_{scene}_net_s{seed}{spec['check']}.json"
SEEDS = (0, 1, 2, 3, 4)
C_MS = (50, 100, 200, 400)
D_MS = (50, 100, 200, 400, 800)
HS = (1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
N_DIRS = 4
TOL_FACTOR = 1e-3
REPRO_H = 1e-6
REPRO_TOL = 1e-6        # values: relative difference; errors against fd: absolute difference
#: the same, when the batch ran another Python / NumPy than this run (S1 v3: 3.13 / 2.4 against the
#: neural-control env's 3.14 / 2.5): Newton stops at its tolerance at slightly different iterates and
#: the central difference (h = 1e-6) carries that, ~1e-5 relative; the state gradient's error
#: against fd stays ~1e-9 in both
REPRO_TOL_CROSS = 1e-3


def repro_verdict(rp):
    """``(pass, tol)`` of a ``reproduce`` record: REPRO_TOL, or REPRO_TOL_CROSS when the batch's
    Python / NumPy differ from this run's (recomputed, so a resumed C judges old records alike)."""
    if not rp or rp.get("max_rel_diff") is None:
        return None, None
    v = rp.get("versions") or {}
    batch, now = v.get("batch") or {}, v.get("now") or {}
    cross = any(batch.get(k) != now.get(k) for k in ("python", "numpy"))
    tol = REPRO_TOL_CROSS if cross else REPRO_TOL
    return bool(rp["max_rel_diff"] < tol), tol
#: summary.md flags a run whose online and reverse state gradients differ by more than this
ONLINE_VS_REVERSE_FLAG = 1e-10
#: implementation -> (grad_method, grad_impl) of traj_opt.Evaluator
IMPLS = {"online": ("state", "online"), "reverse_state": ("state", "reverse"),
         "reverse_frozen": ("proxy", "reverse")}
D_IMPLS = ("mech",) + tuple(IMPLS)
SMOKE_MS = {"S1": (50, 100), "P1": (100, 200)}
REFERENCE_NOTE = ("P1 reference: the M=200 reference p(k/200) is kept; other M sample the cubic spline "
                  "(scipy CubicSpline, not-a-knot) through p(0)=m0 (start mid node) and those points; "
                  "loss sum_k dlam |x_mid,k - p(lambda_k)|^2, dlam=1/M.")


# ---------------------------------------------------------------- scene

class Scene:
    """One (scene, seed) as the batch check sets it up, with the step count settable."""

    def __init__(self, name, seed):
        spec = SCENES[name]
        self.name, self.seed = name, int(seed)
        self.mod = importlib.import_module(spec["module"])
        self.config = spec["batch"] / "config" / spec["config"]
        self.out = spec["batch"] / name
        self.cfg = self.mod.experiment_config(str(self.config))
        self.S = S = self.mod.setup(Namespace(config=str(self.config), out=str(self.out), target=name,
                                              seed=self.seed, init=spec["init"]), self.cfg)
        if S["M"] != spec["native"]:
            raise SystemExit(f"{name}: native M is {S['M']}, expected {spec['native']}")
        self.env, self.cp, self.xi = S["env"], S["checkpoint"], S["xi0"]
        if spec["xi_from"]:
            self.xi_from = spec["batch"] / spec["xi_from"].format(seed=self.seed)
            self.xi = np.load(self.xi_from)["xi_final"]
            if self.xi.shape != S["xi0"].shape:
                raise SystemExit(f"{self.xi_from}: xi_final {self.xi.shape}, the network {S['xi0'].shape}")
        self.native = S["M"]
        self.terminal = name.startswith("S")
        if not self.terminal:
            with np.load(self.out / "targets" / f"{name}.npz") as z:
                self.m0 = z["m0"].copy()
            start_mid = self.env.positions(self.cp["q"])[self.env.mid_node]
            self.m0_vs_start = float(np.abs(self.m0 - start_mid).max())
            if self.m0_vs_start > 1e-9:
                raise SystemExit(f"{name}: m0 is {self.m0_vs_start:.3g} m off the start mid node")
        self.M = None
        # snaps: rejected as in training (S1 train.reject_snap, P always); the commands projected
        self.reject_snap = bool(S.get("reject_snap", not self.terminal))
        self.project = self.cfg.train.workspace == "project"

    def make_param(self, M):
        """The network of training (rate scale, dof mask) at ``M`` steps."""
        import path_tracking as PT
        tr, k = self.cfg.train, self.S["k"]
        mask = None if tr.get("dofs") is None else PT.dof_mask(tr.dofs, k)
        return T.make_parameterization(tr.param, M, k, hidden=int(tr.get("hidden", 64)), seed=self.seed,
                                       rate_scale=tr.get("rate_scale"), mask=mask)

    def set_M(self, M):
        env, M = self.env, int(M)
        env.Nsteps, env.dlamda, env.dt = M, 1.0 / M, env.total_time / M
        self.M, self.dlam = M, 1.0 / M
        self.param = self.make_param(M)
        if self.param.P != self.xi.size:
            raise SystemExit("parameter count changed with M")
        if M == self.native and not np.array_equal(self.param.rates(self.xi), self.S["param"].rates(self.xi)):
            raise SystemExit("the rebuilt network differs from the batch's at the native M")
        if self.terminal:
            self.objective = T.TerminalShape(self.S["target_shape"], self.S["nodes"])
            self.ref = None
        else:
            self.ref = self.reference(M)
            self.objective = T.MidTracking(self.ref, env.mid_node)

    def reference(self, M):
        ref = self.S["ref"]
        if M == self.native:
            return ref
        knots = np.r_[0.0, np.arange(1, self.native + 1) / self.native]
        spline = CubicSpline(knots, np.vstack([self.m0[None, :], ref]), axis=0)
        return spline(np.arange(1, M + 1) / M)

    def evaluator(self, impl, record=True):
        gm, gi = IMPLS[impl]
        return T.Evaluator(self.env, self.cp, self.param, self.S["u0"], self.S["k_end"],
                           self.S.get("target_shape"), self.S.get("nodes"), objective=self.objective,
                           reject_snap=self.reject_snap, grad_method=gm, grad_impl=gi,
                           online_record=record, ws_bounds=self.S["ws"] if self.project else None,
                           workspace="project" if self.project else "off",
                           state_penalty=self.S.get("state_penalty"),
                           stability_penalty=self.S.get("stability_penalty"), stop_rms=-1,
                           max_rollouts=10 ** 9, max_failures=10 ** 9, verbose=False)

    def fingerprints(self):
        """sha256 of what must not change with M (compared across M by ``report``)."""
        env = self.env
        pegs = [{k: v for k, v in sorted(vars(p).items()) if isinstance(v, (int, float, np.ndarray))}
                for p in T.pegs_of(env)]
        model = {"free_index": env.free_index, "fixed_index": env.fixed_index, "deltaL": env.deltaL,
                 "nv": env.nv, "refLen": env.energy.refLen, "kappaBar": env.energy.kappaBar,
                 "W": env.W, "R_outer": getattr(env, "R_outer", None)}
        out = {"xi": _digest(self.xi), "u0": _digest(self.S["u0"]),
               "checkpoint": _digest({k: v for k, v in self.cp.items() if k != "last_factor"}),
               "pegs": _digest(pegs), "model": _digest(model), "N_free": int(len(env.free_index))}
        out["task"] = _digest(self.S["target_shape"]) if self.terminal else _digest(self.S["ref"])
        return out


def _digest(obj):
    h = hashlib.sha256()

    def feed(o):
        if isinstance(o, dict):
            for k in sorted(o):
                h.update(str(k).encode())
                feed(o[k])
        elif isinstance(o, (list, tuple)):
            for v in o:
                feed(v)
        elif isinstance(o, np.ndarray):
            h.update(str(o.dtype).encode() + str(o.shape).encode())
            h.update(np.ascontiguousarray(o).tobytes())
        else:
            h.update(repr(o).encode())
    feed(obj)
    return h.hexdigest()[:16]


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        o = float(o)
        return o if np.isfinite(o) else None
    return o


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_jsonable(data), indent=1) + "\n")
    tmp.replace(path)


def revcumsum(X):
    return np.cumsum(X[::-1], axis=0)[::-1]


# ---------------------------------------------------------------- output directory

def prepare(out):
    """OUT/config/ (configs and the files they name, git, machine, versions, BLAS), raw/, logs/."""
    out = Path(out)
    for d in ("config", "raw/C", "raw/D", "raw/E", "logs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    if (out / "config" / "environment.json").exists():
        return
    from runlog import repro_info
    from config import load_config
    files = {}
    for name, spec in SCENES.items():
        cfgdir = spec["batch"] / "config"
        dest = out / "config" / name
        dest.mkdir(exist_ok=True)
        shutil.copy2(cfgdir / spec["config"], dest / spec["config"])
        default = cfgdir / "default.yaml"          # the P v3 batch keeps none: the repository's
        shutil.copy2(default if default.is_file() else ROOT / "configs" / "default.yaml", dest / "default.yaml")
        cfg = load_config(str(cfgdir / spec["config"]))
        task = cfg.get("task") or {}
        for t in list((task.get("shape_targets") or {}).values()) + list((task.get("path_targets") or {}).values()):
            for key in ("frozen_target", "initial_approach"):
                if t.get(key) and (ROOT / t[key]).is_file():
                    shutil.copy2(ROOT / t[key], dest / Path(t[key]).name)
        for kind, names in (("targets", [name]), ("inits", [f"{name}_s{s}" for s in SEEDS])):
            for n in names:
                for ext in (".json", ".npz"):
                    src = spec["batch"] / name / kind / (n + ext)
                    if src.is_file():          # P1's hold initialization has no files
                        (dest / kind).mkdir(exist_ok=True)
                        shutil.copy2(src, dest / kind / (n + ext))
        for s in SEEDS:
            f = check_file(name, s)
            (dest / "batch_checks").mkdir(exist_ok=True)
            shutil.copy2(f, dest / "batch_checks" / f.name)
            if spec["xi_from"]:                    # the motion's parameters (not the whole run record)
                src = spec["batch"] / spec["xi_from"].format(seed=s)
                (dest / "xi").mkdir(exist_ok=True)
                np.savez_compressed(dest / "xi" / src.name, xi_final=np.load(src)["xi_final"])
        files[name] = {"config_loaded": str(cfgdir / spec["config"]), "out_loaded": str(spec["batch"] / name),
                       "native_M": spec["native"], "init": spec["init"], "xi_from": spec["xi_from"],
                       "checks": spec["check"] or "init"}
    info, diff = repro_info(load_config(str(BATCH_S / "config" / SCENES["S1"]["config"])), ROOT)
    info.pop("config_resolved", None)
    if diff:
        (out / "config" / "git.diff").write_text(diff)
    try:
        from threadpoolctl import threadpool_info
        pools = threadpool_info()
    except Exception as exc:          # not installed or failed
        pools = f"unavailable: {exc}"
    write_json(out / "config" / "environment.json",
               {**info, "threadpools": pools, "scenes": files, "tol_factor_C": TOL_FACTOR,
                "reference_note": REFERENCE_NOTE})
    (out / "README.md").write_text(
        "# Experiment 3: homotopy step count M (C refinement, D memory, E timing)\n\n"
        "Scenes S1 and P1 as the H1 gradient checks of their v3 batches (configs, targets, inits of "
        f"{BATCH_S.relative_to(ROOT)} and {BATCH_P.relative_to(ROOT)}; copies in config/).\n\n"
        "Run with scripts/exp3_M/run_exp3_v2.sh: `C` (parallel), then `D` (one job at a time), then `E`.\n\n"
        "**While E runs, nothing else may run on the machine** (E reports wall times of a single "
        "process with OMP/OPENBLAS/MKL threads = 1).\n\n"
        f"{REFERENCE_NOTE}\n\nSee scripts/exp3_M/exp3_refinement.py for the definitions; "
        "`python scripts/exp3_M/exp3_refinement.py report --dir <this dir>` rebuilds the CSVs and summary.md.\n")


def run_jobs(commands, workers, logs):
    """Run ``[(key, argv)]`` as subprocesses, ``workers`` at a time; returns {key: returncode}."""
    def one(item):
        key, argv = item
        with open(logs / f"{key}.log", "w") as log:
            t = time.time()
            rc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        print(f"  {key}: {'ok' if rc == 0 else f'exit {rc}'} ({time.time() - t:.0f} s)", flush=True)
        return key, rc
    with ThreadPoolExecutor(max(1, int(workers))) as pool:
        return dict(pool.map(one, commands))


def crashed(returncodes):
    """Exit non-zero when a job crashed (its log in logs/<key>.log); a failed rollout is a result, not a crash."""
    bad = {k: rc for k, rc in returncodes.items() if rc != 0}
    if bad:
        raise SystemExit(f"{len(bad)} job(s) crashed: " + ", ".join(f"{k} (exit {rc}, logs/{k}.log)"
                                                                   for k, rc in sorted(bad.items())))


# ---------------------------------------------------------------- C: refinement

def sensitivities(env, U, J_list, k_end):
    """D_k = -J_ff^-1 J_fb B_k[:, gripper], (M, N_f, 6), one Cholesky per step."""
    fi, bi = env.free_index, env.fixed_index
    D = np.empty((len(J_list), len(fi), U.shape[1] - k_end))
    for k, J in enumerate(J_list):
        B = boundary_jacobian(U[k], env.deltaL)[:, k_end:]
        rhs = J[np.ix_(fi, bi)] @ B
        D[k] = -scipy.linalg.cho_solve(scipy.linalg.cho_factor(J[np.ix_(fi, fi)], lower=True), rhs)
    return D


def spectral_norm_rows(X):
    """|X_i|_2 for a stack (n, a, b) with b small: sqrt of the largest eigenvalue of X_i^T X_i."""
    G = np.einsum("kia,kib->kab", X, X)
    return np.sqrt(np.maximum(np.linalg.eigvalsh(G)[:, -1], 0.0))


def frozen_analysis(sc, ev_fr, g_state, g_frozen):
    """Costates, per-rate bias, D_k changes and the bound, from the frozen run's Hessians.

    As traj_opt.Evaluator.gradient makes the gradient: with ``train.workspace: project`` a
    clipped command component has no derivative, so D_k loses those columns (the sensitivity of
    the projected commands; the bound then holds as derived, with these D_k); the rows are the
    task's plus the state and stability penalties' (``penalty_rows``: their share), and the
    penalties' direct part on the clamped nodes, exact in both gradients, is added to both
    reconstructions and cancels in the bias."""
    env, M, dlam, xi = sc.env, sc.M, sc.dlam, sc.xi
    res, U = ev_fr["res"], ev_fr["U"]
    k_end = sc.S["k_end"]
    D = sensitivities(env, U, res["J_list"], k_end)
    free = res.get("ws_free")
    if free is not None:
        D = D * free[:, None, :]
    _, A, _ = sc.objective(env, res, dlam)                      # rows w_k a_k (M, N_f)
    A_task = np.array(A, dtype=float, copy=True)
    Ddir = None
    if sc.S.get("state_penalty") is not None:
        _, Ap, Ddir = sc.S["state_penalty"](env, res["q_list"], dlam)
        A = A + Ap
    if sc.S.get("stability_penalty") is not None:
        stab = res["stab"]
        A = np.array(A, dtype=float, copy=True)
        Ddir = np.zeros((M, len(env.fixed_index))) if Ddir is None else np.array(Ddir, dtype=float, copy=True)
        for k, row in stab["A"].items():
            A[k] += row
            Ddir[k] += stab["D"][k]
    direct = np.zeros((M, U.shape[1] - k_end))
    if Ddir is not None:
        direct = T.StatePenalty.direct(Ddir, U, env.deltaL)[:, k_end:]
        if free is not None:
            direct = direct * free
    w = np.zeros(M)
    if sc.terminal:
        w[-1] = 1.0
    else:
        w[:] = dlam
    a = np.divide(A, w[:, None], out=np.zeros_like(A), where=w[:, None] != 0)
    ghat = np.einsum("kia,ki->ka", D, revcumsum(A))             # D_j^T sum_{k>=j} w_k a_k
    g = revcumsum(np.einsum("kia,ki->ka", D, A))                # sum_{k>=j} w_k D_k^T a_k
    g_rec = sc.param.vjp(xi, dlam * (g + revcumsum(direct)))
    gh_rec = sc.param.vjp(xi, dlam * (ghat + revcumsum(direct)))
    e_rate = np.linalg.norm(ghat - g, axis=1) / np.maximum(np.linalg.norm(g, axis=1), 1e-300)
    R_norm = np.array([np.sqrt(max(np.linalg.eigvalsh(R @ R.T)[-1], 0.0))
                       for R in (sc.param.rate_jacobian(xi, j) for j in range(M))])
    a_norm = np.linalg.norm(a, axis=1)
    dD = np.full((M, M), np.nan)
    for j in range(M):
        dD[j, j:] = spectral_norm_rows(D[j:] - D[j][None])
    weight = np.linalg.norm(A, axis=1)                          # |w_k a_k|, penalty rows included
    inner = np.array([np.nansum(dD[j, j:] * weight[j:]) for j in range(M)])
    bound = float(dlam * np.sum(R_norm * inner))
    bound_costate = float(dlam * np.sum(R_norm * np.linalg.norm(ghat - g, axis=1)))
    actual = float(np.linalg.norm(g_frozen - g_state))
    rel = lambda x, y: float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300))
    arrays = {"D": D, "A_rows": A, "w": w, "a_norm": a_norm, "R_norm": R_norm, "costate_state": g,
              "costate_frozen": ghat, "e_rate": e_rate, "dD": dD,
              "maxdD_per_k": np.nanmax(dD, axis=0), "bias_rate_space": dlam * (ghat - g)}
    summary = {"bound": bound, "bound_costate": bound_costate, "bias_actual": actual,
               "bound_holds": bool(actual <= bound * (1 + 1e-9)),
               "bound_over_actual": bound / max(actual, 1e-300),
               "max_dD": float(np.nanmax(dD)), "max_dD_to_last": float(np.nanmax(dD[:, -1])),
               "e_rate_median": float(np.median(e_rate)), "e_rate_max": float(np.max(e_rate)),
               "e_rate_last": float(e_rate[-1]),
               "reconstruct_state_rel": rel(g_rec, g_state), "reconstruct_frozen_rel": rel(gh_rec, g_frozen),
               "clipped_entries": 0 if free is None else int((~free).sum()),
               "penalty_rows": float(np.linalg.norm(A - A_task) / max(np.linalg.norm(A), 1e-300)),
               "penalty_direct": float(np.linalg.norm(direct))}
    return summary, arrays


def same_branch(base, ev, h, gnorm):
    """Snap steps, per-peg contact onsets and the final RMS (within 10x the first-order change)."""
    tol = 10.0 * h * gnorm / (2.0 * max(base["rms"], 1e-300)) + 1e-12
    r = ev["res"]
    checks = {"snaps": r["snap_steps"] == base["res"]["snap_steps"],
              "onset": list(r["onset"]) == list(base["res"]["onset"]),
              "rms": abs(ev["rms"] - base["rms"]) <= tol}
    return all(checks.values()), checks, tol


def c_job(out, scene, seed, M, ndirs, hs):
    t0 = time.time()
    sc = Scene(scene, seed)
    t_setup = time.time() - t0
    sc.env.tol *= TOL_FACTOR
    sc.set_M(M)
    xi, P = sc.xi, sc.xi.size
    rec = {"scene": scene, "seed": seed, "M": M, "dlam": sc.dlam, "native_M": sc.native, "P": P,
           "N_free": int(len(sc.env.free_index)), "tol": sc.env.tol, "tol_factor": TOL_FACTOR,
           "hs": list(hs), "n_dirs": ndirs, "fingerprints": sc.fingerprints(),
           "init_info": sc.S["init_info"], "xi_from": None if not SCENES[scene]["xi_from"] else str(sc.xi_from),
           "setup_time": t_setup}
    if not sc.terminal:
        rec["reference"] = {"note": REFERENCE_NOTE, "m0_vs_start_mid": sc.m0_vs_start,
                            "interpolated": M != sc.native}
    base_dir = out / "raw" / "C" / scene / f"M{M}"
    f = base_dir / f"s{seed}.json"
    evs, times = {}, {}
    for impl in ("reverse_state", "reverse_frozen", "online"):
        t = time.time()
        evs[impl] = sc.evaluator(impl, record=impl != "online")(xi)
        times[impl] = time.time() - t
        if not evs[impl]["ok"]:
            rec.update(ok=False, reason=f"{impl}: {evs[impl]['reason']}", time=time.time() - t0)
            write_json(f, rec)
            print(f"[C {scene} s{seed} M{M}] base rollout failed: {rec['reason']}")
            return
    base = evs["reverse_state"]
    r = base["res"]
    g_on, g_st, g_fr = evs["online"]["g"], base["g"], evs["reverse_frozen"]["g"]
    gnorm = float(np.linalg.norm(g_on))
    cos = float(g_fr @ g_on / (np.linalg.norm(g_fr) * gnorm))
    snap_flags = np.zeros(M, dtype=bool)
    snap_flags[r["snap_steps"]] = True
    q_final = r["q_list"][-1]
    rec.update(ok=True, loss=base["loss"], rms=base["rms"], rms_online=evs["online"]["rms"],
               snaps=r["snaps"], snap_steps=r["snap_steps"], onset=r["onset"],
               final_touching=r.get("final_touching"), newton_iterations=r["newton_iterations"],
               max_substeps=r["max_substeps"], base_times=times,
               gnorm_state=gnorm, gnorm_state_reverse=float(np.linalg.norm(g_st)),
               gnorm_frozen=float(np.linalg.norm(g_fr)),
               online_vs_reverse_rel=float(np.linalg.norm(g_on - g_st) / max(np.linalg.norm(g_st), 1e-300)),
               bias_rel=float(np.linalg.norm(g_fr - g_on) / gnorm),
               bias_rel_reverse=float(np.linalg.norm(g_fr - g_st) / np.linalg.norm(g_st)),
               cos=cos, angle_deg=float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))),
               penalties={kk: base.get(kk) for kk in ("loss_pen", "loss_stretch", "loss_stab")},
               ws_projected=base["res"].get("ws_projected"))
    if M == sc.native:                    # online_record must not change a bit of the gradient
        ev_rec = sc.evaluator("online", record=True)(xi)
        rec["online_record_bitwise"] = bool(ev_rec["ok"] and np.array_equal(ev_rec["g"], g_on)
                                            and ev_rec["loss"] == evs["online"]["loss"])
    t = time.time()
    fa, arrays = frozen_analysis(sc, evs["reverse_frozen"], g_st, g_fr)
    rec["frozen"] = fa
    rec["analysis_time"] = time.time() - t
    # directional derivatives against central differences
    rng = np.random.default_rng(seed + 77)            # the checks' directions
    dirs = []
    for _ in range(ndirs):
        d = rng.standard_normal(P)
        dirs.append(d / np.linalg.norm(d))
    grads = {"online": g_on, "reverse_state": g_st, "reverse_frozen": g_fr}
    plain = sc.evaluator("reverse_state")             # the checks' `plain`
    rows = []
    t = time.time()
    for i, d in enumerate(dirs):
        for h in hs:
            lp, lm = plain(xi + h * d), plain(xi - h * d)
            row = {"dir": i, "h": h, "ok_p": lp["ok"], "ok_m": lm["ok"], "reason_p": lp["reason"],
                   "reason_m": lm["reason"]}
            for tag, ev in (("p", lp), ("m", lm)):
                row[f"snaps_{tag}"] = ev["res"].get("snap_steps")
                row[f"onset_{tag}"] = ev["res"].get("onset")
                row[f"rms_{tag}"] = ev["rms"] if ev["ok"] else None
                row[f"loss_{tag}"] = ev["loss"] if ev["ok"] else None
            if lp["ok"] and lm["ok"]:
                fd = (lp["loss"] - lm["loss"]) / (2 * h)
                ok_p, chk_p, tol = same_branch(base, lp, h, gnorm)
                ok_m, chk_m, _ = same_branch(base, lm, h, gnorm)
                row.update(fd=fd, same_branch=bool(ok_p and ok_m), branch_checks_p=chk_p,
                           branch_checks_m=chk_m, rms_tol=tol)
                for impl, g in grads.items():
                    D_ = float(g @ d)
                    row[impl] = D_
                    row[f"{impl}_relerr"] = abs(D_ - fd) / max(abs(fd), 1e-300)
                    row[f"{impl}_relerr_gnorm"] = abs(D_ - fd) / gnorm
            else:
                row.update(fd=None, same_branch=False)
            rows.append(row)
            print(f"[C {scene} s{seed} M{M}] dir {i} h {h:.0e}: fd {row['fd']}, "
                  f"state rel err {row.get('online_relerr')}, frozen rel err {row.get('reverse_frozen_relerr')}, "
                  f"same branch {row['same_branch']}", flush=True)
    rec["fd_time"] = time.time() - t
    rec["dirs"] = rows
    rec["off_branch"] = [{"dir": r_["dir"], "h": r_["h"], "checks_p": r_.get("branch_checks_p"),
                          "checks_m": r_.get("branch_checks_m"), "reason_p": r_["reason_p"],
                          "reason_m": r_["reason_m"]} for r_ in rows if not r_["same_branch"]]
    if M == sc.native:
        rec["repro"] = reproduce(scene, seed, rows)
    rec["time"] = time.time() - t0
    base_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(base_dir / f"s{seed}.npz", xi=xi, directions=np.array(dirs), g_online=g_on,
                        g_reverse_state=g_st, g_frozen=g_fr, bias=g_fr - g_on, bias_reverse=g_fr - g_st,
                        U=base["U"], snap_flags=snap_flags, onset=np.array([-1 if o is None else o
                                                                            for o in r["onset"]]),
                        q_final=q_final, X_final=sc.env.positions(q_final),
                        ref=np.zeros((0, 3)) if sc.ref is None else sc.ref, **arrays)
    write_json(f, rec)
    rp = rec.get("repro")
    print(f"[C {scene} s{seed} M{M}] rms {base['rms'] * 1e3:.3f} mm, snaps {r['snaps']}, bias {rec['bias_rel']:.3e}, "
          f"angle {rec['angle_deg']:.2f} deg, bound/actual {fa['bound_over_actual']:.3g}, "
          f"off-branch {len(rec['off_branch'])}"
          + (f", repro {'PASS' if rp['pass'] else 'FAIL'} (max rel diff {rp['max_rel_diff']:.2e})" if rp else "")
          + f", {rec['time']:.0f} s", flush=True)


def reproduce(scene, seed, rows):
    """The native-M rows at h = 1e-6 against the batch check (fd, state, frozen and their errors)."""
    f = check_file(scene, seed)
    chk = json.load(open(f))
    pairs = {"fd": "fd", "reverse_state": "state", "reverse_frozen": "proxy",
             "reverse_state_relerr": "state_relerr", "reverse_frozen_relerr": "proxy_relerr"}
    now = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__}
    out = {"batch_check": str(f), "h": REPRO_H, "tol": REPRO_TOL, "dirs": [],
           "versions": {"batch": chk["repro"]["versions"], "now": now}}
    worst = 0.0
    mine = {r["dir"]: r for r in rows if r["h"] == REPRO_H}
    if not mine:
        return {**out, "pass": None, "max_rel_diff": None, "note": "h = 1e-6 not among the steps"}
    for i, ref in enumerate(chk["dirs"]):
        r = mine.get(i)
        if r is None:
            continue
        if r.get("fd") is None:
            out["dirs"].append({"dir": i, "failed": True})
            worst = np.inf
            continue
        # values: relative difference; their errors against fd (1e-9 for the state gradient):
        # absolute -- a NumPy other than the batch's (S1 v3) moves them by ~1e-9, i.e. 100 % relative
        diffs = {k: (abs(r[k] - ref[v]) if k.endswith("_relerr") else abs(r[k] - ref[v]) / max(abs(ref[v]), 1e-300))
                 for k, v in pairs.items()}
        diffs["online_vs_batch_state"] = abs(r["online"] - ref["state"]) / abs(ref["state"])
        diffs["online_relerr_vs_batch_state_relerr"] = abs(r["online_relerr"] - ref["state_relerr"]) / ref["state_relerr"]
        worst = max(worst, max(diffs[k] for k in pairs))
        out["dirs"].append({"dir": i, **diffs, "batch": {v: ref[v] for v in pairs.values()},
                            "now": {k: r[k] for k in pairs}})
    out["max_rel_diff"] = worst
    out["pass"], out["tol"] = repro_verdict(out)
    return out


def cmd_C(args):
    out = Path(args.dir)
    if args.job:
        scene, seed, M = args.job[0], int(args.job[1]), int(args.job[2])
        c_job(out, scene, seed, M, args.dirs, args.hs)
        return
    prepare(out)
    plan = []
    for scene in args.scenes:
        for seed in args.seeds:
            for M in (SMOKE_MS[scene] if args.smoke else args.Ms):
                plan.append((scene, seed, M))
    native = [j for j in plan if j[2] == SCENES[j[0]]["native"]]
    rest = [j for j in plan if j not in native]

    def argv(j):
        return [sys.executable, str(Path(__file__).resolve()), "C", "--dir", str(out), "--job", j[0], str(j[1]),
                str(j[2]), "--dirs", str(args.dirs), "--hs", *map(str, args.hs)]

    def todo(jobs):
        return [j for j in jobs if not (out / "raw" / "C" / j[0] / f"M{j[2]}" / f"s{j[1]}.json").exists()]
    print(f"C: {len(plan)} jobs ({len(native)} at the native M first), {args.workers} workers -> {out}", flush=True)
    run_jobs([(f"C_{j[0]}_s{j[1]}_M{j[2]}", argv(j)) for j in todo(native)], args.workers, out / "logs")
    bad = []
    for scene, seed, M in native:
        f = out / "raw" / "C" / scene / f"M{M}" / f"s{seed}.json"
        rec = json.load(open(f)) if f.exists() else {}
        rp = rec.get("repro") or {}
        if not repro_verdict(rp)[0]:
            bad.append((scene, seed, rec.get("reason") or rp.get("max_rel_diff")))
    if bad and not args.force:
        raise SystemExit(f"batch checks not reproduced at the native M: {bad}; C stops (see raw/C/*/M*/s*.json, "
                         f"'repro'); --force runs the other M anyway")
    rc = run_jobs([(f"C_{j[0]}_s{j[1]}_M{j[2]}", argv(j)) for j in todo(rest)], args.workers, out / "logs")
    report(out)
    crashed(rc)


# ---------------------------------------------------------------- D: memory

def theory_bytes(impl, terminal, M, dims):
    """Bytes the implementation keeps (float64): Hessians, factors, states, commands, other."""
    nd, nf, P, nu, k, h = dims["n_dof"], dims["N_free"], dims["P"], 12, 6, dims["hidden"]
    hess, fac, st, cmd = nd * nd * 8, nf * nf * 8, nd * 8, nu * 8
    if impl == "mech":
        parts = {"hessians": hess, "factors": 2 * fac, "states": st, "commands": M * cmd, "other": 0}
    elif impl == "online":
        # current step's J and factor (+ the previous factor the predictor holds), one state and
        # command, the pose Jacobian J_k (6 x P) and zeta (P)
        parts = {"hessians": hess, "factors": 2 * fac, "states": st, "commands": cmd,
                 "other": k * P * 8 + P * 8}
    else:
        n_hess = 1 if (impl == "reverse_state" and terminal) else M
        # rows dL/dq_free (M x N_f), g_seq (M x 12), G (M x 6), the network's activations (2 M h)
        parts = {"hessians": n_hess * hess, "factors": fac, "states": M * st, "commands": M * cmd,
                 "other": M * nf * 8 + M * nu * 8 + M * k * 8 + 2 * M * h * 8}
    parts["total"] = sum(parts.values())
    return parts


def d_job(out, scene, M, impl):
    rec = memory(Scene(scene, 0), M, impl)
    write_json(out / "raw" / "D" / f"{scene}_M{M}_{impl}.json", rec)
    print(f"[D {scene} M{M} {impl}] peak {rec['tracemalloc']['peak_total'] / 2**20:.2f} MiB, retained "
          f"{rec['tracemalloc']['retained_after_rollout'] / 2**20:.2f} MiB, maxrss +{rec['ru_maxrss_kb']['delta'] / 1024:.1f} MiB "
          f"(theory {rec['theory_bytes']['total'] / 2**20:.2f} MiB), {rec['time']:.1f} s", flush=True)


def memory(sc, M, impl):
    """Peak memory of one implementation at ``M`` steps (tracemalloc started after the setup)."""
    scene = sc.name
    sc.set_M(M)
    env, xi = sc.env, sc.xi
    dims = {"n_dof": int(env.n_dof), "N_free": int(len(env.free_index)), "P": int(xi.size),
            "hidden": int(sc.param.h)}
    rec = {"scene": scene, "M": M, "impl": impl, "seed": 0, "tol": env.tol, "dims": dims,
           "theory_bytes": theory_bytes(impl, sc.terminal, M, dims),
           "fingerprints": sc.fingerprints()}
    ev = None if impl == "mech" else sc.evaluator(impl, record=False)
    gc.collect()
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    t = time.perf_counter()
    peak_grad = None
    if impl == "mech":
        U = T.commands(sc.S["u0"], sc.param.rates(xi), sc.S["k_end"], sc.dlam)
        if sc.project:
            U = T.project_commands(U, sc.S["k_end"], sc.S["ws"])[0]
        res = T.rollout(env, sc.cp, U, keep_J="none", keep_q="last", reject_snap=sc.reject_snap)
        cur, peak_roll = tracemalloc.get_traced_memory()
        g = None
    elif impl == "online":
        acc, res = ev.rollout_online(xi, record=False)
        g = acc.gradient() if res["ok"] else None
        cur, peak_roll = tracemalloc.get_traced_memory()
    else:
        U, res = ev.rollout_xi(xi)
        cur, peak_roll = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        g = ev.gradient(xi, U, res)[1] if res["ok"] else None
        peak_grad = tracemalloc.get_traced_memory()[1]
    elapsed = time.perf_counter() - t
    tracemalloc.stop()
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_total = max(peak_roll, peak_grad or 0)
    rec.update(ok=res["ok"], reason=res["reason"], steps=res["steps"], time=elapsed,
               tracemalloc={"peak_total": peak_total - base, "peak_rollout": peak_roll - base,
                            "retained_after_rollout": cur - base,
                            "peak_gradient_pass_above_retained": None if peak_grad is None else peak_grad - cur},
               ru_maxrss_kb={"before": rss_before, "after": rss_after, "delta": rss_after - rss_before},
               grad_sha=None if g is None else _digest(g), gnorm=None if g is None else float(np.linalg.norm(g)))
    return rec


def cmd_D(args):
    out = Path(args.dir)
    if args.job:
        d_job(out, args.job[0], int(args.job[1]), args.job[2])
        return
    prepare(out)
    Ms = (50,) if args.smoke else args.Ms
    jobs = [(s, M, i) for s in args.scenes for M in Ms for i in D_IMPLS
            if not (out / "raw" / "D" / f"{s}_M{M}_{i}.json").exists()]
    print(f"D: {len(jobs)} jobs, {args.workers} at a time -> {out}", flush=True)
    rc = run_jobs([(f"D_{s}_M{M}_{i}", [sys.executable, str(Path(__file__).resolve()), "D", "--dir", str(out),
                                         "--job", s, str(M), i]) for s, M, i in jobs], args.workers, out / "logs")
    report(out)
    crashed(rc)


# ---------------------------------------------------------------- E: timing

@contextmanager
def count_linalg():
    """Count the dense factorizations and triangular solves, per caller and phase.

    Patched for the duration: numpy.linalg.solve (an LU factorization and two triangular
    solves, or one triangular solve when the matrix is triangular), numpy.linalg.cholesky,
    scipy.linalg.cho_factor (factorizations), scipy.linalg.cho_solve (two triangular solves).
    Phase ``gradient``: called from implicit_grad_tools, or a stored factor's adjoint solve
    (newton.CholeskyFactor.solve, kind adjoint); everything else is ``mechanics``.
    """
    counts = Counter()
    saved = []

    def wrap(mod, name):
        f = getattr(mod, name)
        saved.append((mod, name, f))

        def counted(*a, **kw):
            fr = sys._getframe(1)
            src = Path(fr.f_code.co_filename).stem
            phase = "gradient" if (src == "implicit_grad_tools" or (
                fr.f_code.co_name == "solve" and fr.f_locals.get("kind") == "adjoint")) else "mechanics"
            if name == "solve":
                A = np.asarray(a[0])
                tri = A.ndim == 2 and (not np.triu(A, 1).any() or not np.tril(A, -1).any())
                if tri:
                    counts[(phase, "triangular_solves")] += 1
                else:
                    counts[(phase, "factorizations")] += 1
                    counts[(phase, "triangular_solves")] += 2
            elif name in ("cholesky", "cho_factor"):
                counts[(phase, "factorizations")] += 1
            elif name == "cho_solve":
                counts[(phase, "triangular_solves")] += 2
            counts[(phase, f"{name}@{src}.{fr.f_code.co_name}")] += 1
            return f(*a, **kw)
        setattr(mod, name, counted)
    for mod, name in ((np.linalg, "solve"), (np.linalg, "cholesky"), (scipy.linalg, "cho_factor"),
                      (scipy.linalg, "cho_solve")):
        wrap(mod, name)
    try:
        yield counts
    finally:
        for mod, name, f in saved:
            setattr(mod, name, f)


def _quartiles(x):
    x = np.asarray(x, float)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"median": float(med), "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
            "values": x.tolist()}


def e_scene(out, scene, Ms, warmup, repeats):
    sc = Scene(scene, 0)
    for M in Ms:
        f = out / "raw" / "E" / f"{scene}_M{M}.json"
        if f.exists():
            continue
        sc.set_M(M)
        evs = {impl: sc.evaluator(impl, record=False) for impl in IMPLS}
        load0 = os.getloadavg()
        for _ in range(warmup):
            for impl, ev in evs.items():
                ev(sc.xi)
        runs = {impl: [] for impl in IMPLS}
        for _ in range(repeats):
            for impl, ev in evs.items():            # round robin: drift hits every implementation alike
                e = ev(sc.xi)
                r = e["res"]
                runs[impl].append({"ok": e["ok"], "t_total": e["timing"]["t_total"], "t_grad": e["timing"]["t_grad"],
                                   "t_mech": e["timing"]["t_total"] - e["timing"]["t_grad"],
                                   "newton_iterations": r.get("newton_iterations"), "steps": r.get("steps"),
                                   "counters": e["counters"], "loss": e["loss"],
                                   "grad_sha": None if e["g"] is None else _digest(e["g"])})
        load1 = os.getloadavg()
        counted = {}
        for impl, ev in evs.items():                # one untimed pass with the counting wrappers
            with count_linalg() as c:
                e = ev(sc.xi)
            counted[impl] = {"ok": e["ok"], **{f"{ph}:{key}": v for (ph, key), v in sorted(c.items())},
                             "grad_sha": None if e["g"] is None else _digest(e["g"])}
        rec = {"scene": scene, "M": M, "seed": 0, "tol": sc.env.tol, "warmup": warmup, "repeats": repeats,
               "loadavg_before": load0, "loadavg_after": load1, "fingerprints": sc.fingerprints(),
               "threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                          "MKL_NUM_THREADS")},
               "impls": {}}
        for impl, rs in runs.items():
            rec["impls"][impl] = {
                "all_ok": all(x["ok"] for x in rs), "deterministic": len({x["grad_sha"] for x in rs}) == 1,
                "t_total": _quartiles([x["t_total"] for x in rs]), "t_mech": _quartiles([x["t_mech"] for x in rs]),
                "t_grad": _quartiles([x["t_grad"] for x in rs]),
                "newton_iterations_per_step": rs[0]["newton_iterations"] / M, "steps": rs[0]["steps"],
                "counters": rs[0]["counters"], "linalg": counted[impl], "runs": rs}
        write_json(f, rec)
        print(f"[E {scene} M{M}] " + ", ".join(
            f"{i}: {v['t_total']['median']:.2f} s (grad {v['t_grad']['median'] * 1e3:.0f} ms)"
            for i, v in rec["impls"].items()) + f"; load {load0[0]:.2f}->{load1[0]:.2f}", flush=True)


def cmd_E(args):
    out = Path(args.dir)
    prepare(out)
    threads = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    if any(v != "1" for v in threads.values()):
        raise SystemExit(f"E needs single-threaded BLAS: {threads}")
    print("E: single process, BLAS threads 1. NOTHING ELSE MAY RUN ON THE MACHINE NOW. "
          f"load average {os.getloadavg()}", flush=True)
    for scene in args.scenes:
        native = SCENES[scene]["native"]
        Ms = [native] if args.smoke else [native] + [M for M in args.Ms if M != native]
        e_scene(out, scene, Ms, args.warmup, 1 if args.smoke else args.repeats)
    report(out)


# ---------------------------------------------------------------- report

def _fmt(x, f="{:.3g}"):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f.format(x)


def _median_range(vals, f="{:.3g}"):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return "n/a"
    if len(v) == 1:
        return f.format(v[0])
    return f"{f.format(np.median(v))} [{f.format(min(v))}, {f.format(max(v))}]"


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: _jsonable(r.get(k)) for k in keys})


def report(out):
    out = Path(out)
    C = []
    for f in sorted((out / "raw" / "C").glob("*/M*/s*.json")):
        rec = json.load(open(f))
        z = f.with_suffix(".npz")
        rec["_npz"] = z if z.exists() else None
        C.append(rec)
    dir_rows, sum_rows = [], []
    by_key = {(r["scene"], r["seed"], r["M"]): r for r in C}
    for rec in C:
        key = (rec["scene"], rec["seed"])
        Ms = sorted(m for (s, sd, m) in by_key if (s, sd) == key)
        finest = by_key[(*key, Ms[-1])] if Ms else None
        row = {"scene": rec["scene"], "seed": rec["seed"], "M": rec["M"], "dlam": rec["dlam"], "ok": rec.get("ok"),
               "reason": rec.get("reason", "")}
        if rec.get("ok"):
            fa = rec["frozen"]
            row.update(rms=rec["rms"], loss=rec["loss"], snaps=rec["snaps"],
                       **{f"onset_peg{i}": o for i, o in enumerate(rec["onset"])},
                       newton_iterations_per_step=rec["newton_iterations"] / rec["M"],
                       gnorm_state=rec["gnorm_state"], gnorm_frozen=rec["gnorm_frozen"],
                       bias_rel=rec["bias_rel"], angle_deg=rec["angle_deg"],
                       online_vs_reverse_rel=rec["online_vs_reverse_rel"],
                       e_rate_median=fa["e_rate_median"], e_rate_max=fa["e_rate_max"], e_rate_last=fa["e_rate_last"],
                       bias_actual=fa["bias_actual"], bound=fa["bound"], bound_costate=fa["bound_costate"],
                       bound_over_actual=fa["bound_over_actual"], bound_holds=fa["bound_holds"],
                       max_dD=fa["max_dD"], max_dD_to_last=fa["max_dD_to_last"],
                       reconstruct_state_rel=fa["reconstruct_state_rel"],
                       n_off_branch=len(rec["off_branch"]))
            for h in rec["hs"]:
                rs = [r for r in rec["dirs"] if r["h"] == h and r.get("fd") is not None]
                row[f"state_relerr_med_h{h:.0e}"] = float(np.median([r["online_relerr"] for r in rs])) if rs else None
                row[f"frozen_relerr_med_h{h:.0e}"] = float(np.median([r["reverse_frozen_relerr"] for r in rs])) if rs else None
            if finest is not None and finest.get("ok") and rec["_npz"] is not None and finest["_npz"] is not None:
                with np.load(rec["_npz"]) as a, np.load(finest["_npz"]) as b:
                    dX = np.linalg.norm(a["X_final"] - b["X_final"], axis=1)
                    row.update(**{f"vs_M{finest['M']}_final_max_node_m": float(dX.max()),
                                  f"vs_M{finest['M']}_final_rms_diff": rec["rms"] - finest["rms"],
                                  f"vs_M{finest['M']}_bias_rel": float(np.linalg.norm(a["bias"] - b["bias"])
                                                                         / np.linalg.norm(b["bias"])),
                                  f"vs_M{finest['M']}_grad_rel": float(np.linalg.norm(a["g_online"] - b["g_online"])
                                                                         / np.linalg.norm(b["g_online"]))})
            fp = {k: v for k, v in rec["fingerprints"].items()}
            others = [by_key[(*key, m)]["fingerprints"] for m in Ms]
            row["same_inputs_all_M"] = all(o == fp for o in others)
            rp = rec.get("repro")
            if rp:
                ok_, tol_ = repro_verdict(rp)
                row.update(repro_pass=ok_, repro_max_rel_diff=rp["max_rel_diff"], repro_tol=tol_)
            for r in rec["dirs"]:
                dir_rows.append({"scene": rec["scene"], "seed": rec["seed"], "M": rec["M"],
                                 **{k: v for k, v in r.items() if not k.startswith("branch_checks")},
                                 **{f"p_{k}": v for k, v in (r.get("branch_checks_p") or {}).items()},
                                 **{f"m_{k}": v for k, v in (r.get("branch_checks_m") or {}).items()}})
        sum_rows.append(row)
    sum_rows.sort(key=lambda r: (r["scene"], r["seed"], r["M"]))
    _write_csv(out / "C_directions.csv", dir_rows)
    _write_csv(out / "C_summary.csv", sum_rows)

    D_rows = []
    for f in sorted((out / "raw" / "D").glob("*.json")):
        r = json.load(open(f))
        D_rows.append({"scene": r["scene"], "M": r["M"], "impl": r["impl"], "ok": r["ok"], "time_s": r["time"],
                       **{f"tm_{k}": v for k, v in r["tracemalloc"].items()},
                       **{f"maxrss_kb_{k}": v for k, v in r["ru_maxrss_kb"].items()},
                       **{f"theory_{k}": v for k, v in r["theory_bytes"].items()}})
    mech = {(r["scene"], r["M"]): r["tm_peak_total"] for r in D_rows if r["impl"] == "mech"}
    for r in D_rows:
        b = mech.get((r["scene"], r["M"]))
        r["tm_peak_above_mech"] = None if b is None else r["tm_peak_total"] - b
    D_rows.sort(key=lambda r: (r["scene"], r["M"], D_IMPLS.index(r["impl"])))
    _write_csv(out / "D_memory.csv", D_rows)

    E_rows = []
    for f in sorted((out / "raw" / "E").glob("*.json")):
        r = json.load(open(f))
        for impl, v in r["impls"].items():
            lin = v["linalg"]
            E_rows.append({"scene": r["scene"], "M": r["M"], "impl": impl, "repeats": r["repeats"],
                           "all_ok": v["all_ok"], "deterministic": v["deterministic"],
                           **{f"{k}_{s}": v[k][s] for k in ("t_total", "t_mech", "t_grad") for s in ("median", "iqr")},
                           "newton_iterations_per_step": v["newton_iterations_per_step"],
                           "equilibrium_solves": v["counters"].get("equilibrium_solves"),
                           "mech_factorizations": lin.get("mechanics:factorizations", 0),
                           "mech_triangular_solves": lin.get("mechanics:triangular_solves", 0),
                           "grad_factorizations": lin.get("gradient:factorizations", 0),
                           "grad_triangular_solves": lin.get("gradient:triangular_solves", 0),
                           "loadavg_before": r["loadavg_before"][0], "loadavg_after": r["loadavg_after"][0]})
    E_rows.sort(key=lambda r: (r["scene"], r["M"], list(IMPLS).index(r["impl"])))
    _write_csv(out / "E_timing.csv", E_rows)
    (out / "summary.md").write_text(summary_md(out, C, sum_rows, D_rows, E_rows))
    print(f"report -> {out}/summary.md", flush=True)


def summary_md(out, C, sum_rows, D_rows, E_rows):
    L = [f"# Experiment 3 -- homotopy step count M ({out.name})", "",
         "S1 (terminal, native M=100) and P1 (path, native M=200) of the v3 batches, as their H1 gradient checks; "
         "M changes only the step count (lambda in [0,1], dlam=1/M), xi / u0 / start equilibrium / scene "
         "fixed (fingerprints compared across M). No training.", "", f"- {REFERENCE_NOTE}",
         f"- C: Newton tol x{TOL_FACTOR:g}; state = online (Algorithm 1), frozen = reverse; directions of the "
         "checks (seed+77). Off-branch: snap steps, per-peg contact onset or final RMS (> 10 h|grad|/(2 rms)) "
         "differ from the base rollout.", "- D, E: training tolerance, seed 0. E: one process, BLAS threads 1.", ""]
    rep = [r for r in sum_rows if r.get("repro_pass") is not None]
    L += ["## Reproduction of the batch checks (native M, h = 1e-6)", ""]
    if rep:
        L += ["Values (fd, state, frozen) by relative, their errors against fd by absolute difference; "
              f"tolerance {REPRO_TOL:g}, or {REPRO_TOL_CROSS:g} where the batch ran another Python / NumPy "
              "(S1: the S v3 batch ran Python 3.13 / NumPy 2.4; the state gradient's error against fd is "
              "~1e-9 in both).", "",
              "| scene | seed | M | pass | max diff | tolerance |", "|---|---|---|---|---|---|"]
        L += [f"| {r['scene']} | {r['seed']} | {r['M']} | {'yes' if r['repro_pass'] else 'NO'} | "
              f"{_fmt(r['repro_max_rel_diff'], '{:.2e}')} | {_fmt(r.get('repro_tol'), '{:g}')} |" for r in rep]
    else:
        L.append("(no native-M run yet)")
    fails = [r for r in sum_rows if not r.get("ok")]
    if fails:
        L += ["", "Failed base rollouts: " + "; ".join(f"{r['scene']} s{r['seed']} M{r['M']}: {r['reason']}"
                                                      for r in fails)]
    L += ["", "## C -- refinement (median [min, max] over seeds)", ""]
    ok = [r for r in sum_rows if r.get("ok")]
    if ok:
        hs = sorted({float(k.split("_h")[1]) for r in ok for k in r if k.startswith("state_relerr_med_h")},
                    reverse=True)
        best = lambda r: min((r[f"state_relerr_med_h{h:.0e}"] for h in hs
                              if r.get(f"state_relerr_med_h{h:.0e}") is not None), default=None)
        vs = sorted({k for r in ok for k in r if k.startswith("vs_M") and k.endswith("_bias_rel")})
        L += ["| scene | M | seeds | rms [mm] | snaps | ‖∇̂L−∇L‖/‖∇L‖ | angle [deg] | e_rate median | "
              "bound/actual | max ‖D_j−D_k‖ | state rel err (best h) | frozen rel err (1e-6) | "
              "bias vs finest M | final max node diff vs finest [mm] | off-branch | "
              "max ‖g_online−g_reverse‖/‖g_reverse‖ |",
              "|" + "---|" * 16]
        for scene in sorted({r["scene"] for r in ok}):
            for M in sorted({r["M"] for r in ok if r["scene"] == scene}):
                g = [r for r in ok if r["scene"] == scene and r["M"] == M]
                vk = next((k for k in vs if any(k in r for r in g)), None)
                nk = vk.replace("_bias_rel", "_final_max_node_m") if vk else None
                L.append(f"| {scene} | {M} | {len(g)} | {_median_range([r['rms'] * 1e3 for r in g])} | "
                         f"{sum(r['snaps'] for r in g)} | {_median_range([r['bias_rel'] for r in g])} | "
                         f"{_median_range([r['angle_deg'] for r in g], '{:.1f}')} | "
                         f"{_median_range([r['e_rate_median'] for r in g])} | "
                         f"{_median_range([r['bound_over_actual'] for r in g])} | "
                         f"{_median_range([r['max_dD'] for r in g])} | {_median_range([best(r) for r in g], '{:.1e}')} | "
                         f"{_median_range([r.get('frozen_relerr_med_h1e-06') for r in g])} | "
                         f"{_median_range([r.get(vk) for r in g]) if vk else ''} | "
                         f"{_median_range([1e3 * r[nk] for r in g if r.get(nk) is not None]) if nk else ''} | "
                         f"{sum(r['n_off_branch'] for r in g)} | "
                         f"{max(r['online_vs_reverse_rel'] for r in g):.1e} |")
        L += ["", "Bound holds in every run: " + str(all(r["bound_holds"] for r in ok))
              + "; same inputs across M (fingerprints): " + str(all(r["same_inputs_all_M"] for r in ok)), ""]
        big = [r for r in ok if r["online_vs_reverse_rel"] > ONLINE_VS_REVERSE_FLAG]
        L += [f"Online vs reverse state gradient, ‖g_online−g_reverse‖/‖g_reverse‖ > {ONLINE_VS_REVERSE_FLAG:g}: "
              + ("; ".join(f"**{r['scene']} s{r['seed']} M{r['M']}: {r['online_vs_reverse_rel']:.2e}**" for r in big)
                 if big else "none"), ""]
        L += ["State-gradient relative error vs central differences, median over directions and seeds, per h:", "",
              "| scene | M | " + " | ".join(f"h={h:.0e}" for h in hs) + " |", "|---|---|" + "---|" * len(hs)]
        for scene in sorted({r["scene"] for r in ok}):
            for M in sorted({r["M"] for r in ok if r["scene"] == scene}):
                g = [r for r in ok if r["scene"] == scene and r["M"] == M]
                L.append(f"| {scene} | {M} | " + " | ".join(
                    _median_range([r.get(f"state_relerr_med_h{h:.0e}") for r in g], "{:.1e}") for h in hs) + " |")
    off = [(c["scene"], c["seed"], c["M"], o) for c in C if c.get("ok") for o in c["off_branch"]]
    L += ["", "## Perturbed rollouts off the base branch", ""]
    if off:
        L += [f"- {s} s{sd} M{M} dir {o['dir']} h={o['h']:.0e}: +{o['checks_p']} -{o['checks_m']} "
              f"{o['reason_p'] or ''} {o['reason_m'] or ''}".rstrip() for s, sd, M, o in off]
    else:
        L.append("none")
    L += ["", "## D -- peak memory (seed 0, MiB; tracemalloc, started after the setup)", "",
          "ru_maxrss is kept only as raw values in D_memory.csv and is not used for conclusions "
          "(a process high-water mark, usually already set by the setup's initial approach).", ""]
    if D_rows:
        L += ["| scene | M | impl | peak (rollout+grad) | above mech | retained after rollout | grad pass above retained | "
              "theory |", "|" + "---|" * 8]
        mib = lambda b: _fmt(None if b is None else b / 2 ** 20, "{:.2f}")
        for r in D_rows:
            L.append(f"| {r['scene']} | {r['M']} | {r['impl']} | {mib(r['tm_peak_total'])} | {mib(r['tm_peak_above_mech'])} | "
                     f"{mib(r['tm_retained_after_rollout'])} | {mib(r['tm_peak_gradient_pass_above_retained'])} | "
                     f"{mib(r['theory_total'])} |")
    else:
        L.append("(not run yet)")
    L += ["", "## E -- timing (seed 0, single process, BLAS threads 1; median [IQR] s)", ""]
    if E_rows:
        L += ["| scene | M | impl | n | total | mechanics | gradient | Newton it/step | factorizations mech/grad | "
              "triangular solves mech/grad | load before/after |", "|" + "---|" * 11]
        for r in E_rows:
            L.append(f"| {r['scene']} | {r['M']} | {r['impl']} | {r['repeats']} | {r['t_total_median']:.3f} [{r['t_total_iqr']:.3f}] | "
                     f"{r['t_mech_median']:.3f} [{r['t_mech_iqr']:.3f}] | {r['t_grad_median']:.4f} [{r['t_grad_iqr']:.4f}] | "
                     f"{r['newton_iterations_per_step']:.2f} | {r['mech_factorizations']}/{r['grad_factorizations']} | "
                     f"{r['mech_triangular_solves']}/{r['grad_triangular_solves']} | "
                     f"{r['loadavg_before']:.2f}/{r['loadavg_after']:.2f} |")
    else:
        L.append("(not run yet)")
    return "\n".join(L) + "\n"


def cmd_report(args):
    report(Path(args.dir))


# ---------------------------------------------------------------- main

def check_versions():
    """Report the batches whose Python / NumPy differ from this interpreter's.  The v3 batches ran
    in different environments (S1: Python 3.13 / NumPy 2.4, P1: 3.14 / 2.5), so one interpreter
    cannot match both; whether their checks are reproduced is C's test (``repro``, relative
    difference < REPRO_TOL), and C stops when they are not."""
    now = {"python": sys.version.split()[0], "numpy": np.__version__}
    for name, spec in SCENES.items():
        f = spec["batch"] / "checks" / name / f"check_{name}_net_s0.json"
        ran = json.load(open(f))["repro"]["versions"]
        if any(ran[k] != now[k] for k in now):
            print(f"Note: Python {now['python']} / NumPy {now['numpy']}; the batch {spec['batch'].name} ({name}) "
                  f"ran Python {ran['python']} / NumPy {ran['numpy']}", flush=True)


def main():
    check_versions()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("C", "D", "E", "report"):
        p = sub.add_parser(name)
        p.add_argument("--dir", required=True, type=Path)
        if name == "report":
            continue
        p.add_argument("--scenes", nargs="+", choices=tuple(SCENES), default=list(SCENES))
        p.add_argument("--smoke", action="store_true")
        if name == "C":
            p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
            p.add_argument("--Ms", type=int, nargs="+", default=list(C_MS))
            p.add_argument("--dirs", type=int, default=N_DIRS)
            p.add_argument("--hs", type=float, nargs="+", default=list(HS))
            p.add_argument("--workers", type=int, default=7)
            p.add_argument("--force", action="store_true", help="run the other M even if the batch checks "
                                                                "are not reproduced")
            p.add_argument("--job", nargs=3, metavar=("SCENE", "SEED", "M"))
        if name == "D":
            p.add_argument("--Ms", type=int, nargs="+", default=list(D_MS))
            p.add_argument("--workers", type=int, default=1, help="1 for the experiment (serial)")
            p.add_argument("--job", nargs=3, metavar=("SCENE", "M", "IMPL"))
        if name == "E":
            p.add_argument("--Ms", type=int, nargs="+", default=list(C_MS))
            p.add_argument("--warmup", type=int, default=1)
            p.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    if getattr(args, "smoke", False) and args.cmd == "C":
        args.seeds, args.dirs, args.hs = [0], 1, [REPRO_H]
    {"C": cmd_C, "D": cmd_D, "E": cmd_E, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
