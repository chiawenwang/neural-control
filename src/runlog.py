# -*- coding: utf-8 -*-
"""Per-run training log: what happened, as it happens, on disk.

Every run gets a self-contained directory, so runs are separate, comparable
entries rather than piling into one directory where a later run buries an
earlier one::

    runs/<experiment_name>/runs/<timestamp>/
        config.yaml             the fully resolved config, as actually used
        meta.json               git commit, rod/env description
        log.jsonl               one JSON record per epoch or segment
        summary.json            final results, and how the run ended
        log.txt                 the same records as readable lines

:meth:`RunLogger.log` is the single place a result goes: it writes the JSON
record and the readable line, so the two can never drift apart.

``log.jsonl`` is flushed on every record, so a run that crashes or is killed
still leaves everything up to that point -- which is exactly when the log is
worth having.  ``summary.json`` records *how* the run ended, so an incomplete
run is never mistaken for a successful one that merely scored badly: a run that
dies is closed out as ``incomplete`` by an ``atexit`` hook, and using the logger
as a context manager upgrades that to ``interrupted`` or ``error`` with the
traceback.

Typical use::

    log = RunLogger(cfg, env=env, root=_ROOT)
    log.log(epoch=ep, loss=L, midpoint=mid, newton_failures=env.n_newton_failures)
    ...
    log.finish(final_loss=..., final_error=..., target=...)
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import atexit
import sys
import time
import traceback
from datetime import datetime

import numpy as np


def _jsonable(v):
    """Make numpy scalars/arrays and the config namespace JSON-serialisable."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return str(v)


def _git_commit(root):
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        commit = out.stdout.strip() or None
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return {"commit": commit, "dirty": bool(dirty)}
    except Exception:
        return {"commit": None, "dirty": None}


def _fmt(v):
    """Compact human-readable rendering for the .txt mirror."""
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


class RunLogger:
    """Writes one run's directory.  Cheap enough to always leave on."""

    def __init__(self, cfg, env=None, root=None, tag=None, enabled=True, output_dir=None):
        self.enabled = bool(enabled)
        self.t0 = time.time()
        self.n_records = 0
        self.dir = None
        self._jsonl = None
        self._txt = None
        self._cfg = cfg
        self._env = env

        root = root or os.getcwd()
        exp = (cfg.get("output") or {}).get("experiment_name", "run")
        #: Where a run's own figures belong. With logging off there is no run
        #: directory, so they fall back to the experiment directory.
        self.experiment_dir = (os.fspath(output_dir) if output_dir is not None
                               else os.path.join(str(root), "runs", str(exp)))
        self.artifact_dir = self.experiment_dir
        if not self.enabled:
            os.makedirs(self.experiment_dir, exist_ok=True)
            return

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        if tag:
            stamp = f"{stamp}-{tag}"
        self.dir = os.path.join(self.experiment_dir, "runs", stamp)
        self.artifact_dir = self.dir
        os.makedirs(self.dir, exist_ok=True)

        self._write_config(cfg)
        self._write_meta(cfg, env, root)
        self._jsonl = open(os.path.join(self.dir, "log.jsonl"), "w")
        self._txt = open(os.path.join(self.dir, "log.txt"), "w")
        # If the process dies before finish(), still close the run out rather
        # than leaving a directory with no summary at all.
        atexit.register(self._atexit)
        print(f"Run log -> {self.dir}")

    def _atexit(self):
        if self._jsonl is not None:
            self.finish(status="incomplete")

    # ---------- setup ----------

    def _write_config(self, cfg):
        """The resolved config, so a run can be reproduced from its own log."""
        try:
            import yaml
            text = yaml.safe_dump(_jsonable(dict(cfg)), sort_keys=False,
                                  default_flow_style=False, allow_unicode=True)
        except Exception:
            text = json.dumps(_jsonable(dict(cfg)), indent=2)
        with open(os.path.join(self.dir, "config.yaml"), "w") as f:
            f.write(text)

    def _write_meta(self, cfg, env, root):
        meta = {
            "started": datetime.now().isoformat(timespec="seconds"),
            "git": _git_commit(root),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "argv": sys.argv,
        }
        if env is not None:
            meta["env"] = {
                "class": type(env).__name__,
                "nv": getattr(env, "nv", None),
                "n_dof": int(getattr(env, "n_dof", np.size(env.q) if env.q is not None else 0)),
                "n_free": int(len(env.free_index)),
                "control_size": getattr(env, "control_size", None),
                "rod_length": getattr(env, "rod_length", None),
                "deltaL": getattr(env, "deltaL", None),
                "Nsteps": getattr(env, "Nsteps", None),
                "EI": getattr(env, "EI", None),
                "EA": getattr(env, "EA", None),
                "GJ": getattr(getattr(env, "energy", None), "GJ", None),
                "gravity": getattr(env, "gravity", None),
                "newton_tol": getattr(env, "tol", None),
                "energy": type(getattr(env, "energy", None)).__name__,
            }
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(_jsonable(meta), f, indent=2)

    # ---------- during the run ----------

    def log(self, **fields):
        """Record one epoch or segment: JSON and readable line.

        Everything is flushed immediately, so a killed run keeps what it had.
        """
        rec = {"i": self.n_records, "t": round(time.time() - self.t0, 3)}
        rec.update(_jsonable(fields))

        if self.enabled:
            self._jsonl.write(json.dumps(rec) + "\n")
            self._jsonl.flush()
            self._txt.write("  ".join(f"{k}={_fmt(v)}" for k, v in rec.items()) + "\n")
            self._txt.flush()
        self.n_records += 1

    # ---------- end of run ----------

    def finish(self, status="finished", error=None, **fields):
        """Write summary.json and close the files.

        ``status`` records how the run ended, so an interrupted run is not
        mistaken for a successful one that happened to score badly.
        """
        if not self.enabled:
            return
        summary = {
            "status": status,
            "finished": datetime.now().isoformat(timespec="seconds"),
            "elapsed_sec": round(time.time() - self.t0, 3),
            "records": self.n_records,
        }
        if error is not None:
            summary["error"] = error
        summary.update(_jsonable(fields))
        with open(os.path.join(self.dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        self._txt.write("\n" + "\n".join(f"{k}: {_fmt(v)}" for k, v in summary.items()) + "\n")
        for fh in (self._jsonl, self._txt):
            try:
                fh.close()
            except Exception:
                pass
        self._jsonl = self._txt = None
        try:
            atexit.unregister(self._atexit)
        except Exception:
            pass
        print(f"Run summary -> {os.path.join(self.dir, 'summary.json')}  ({status})")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._jsonl is None:           # finish() already called
            return False
        if exc_type is KeyboardInterrupt:
            self.finish(status="interrupted")
        elif exc_type is not None:
            self.finish(status="error",
                        error="".join(traceback.format_exception(exc_type, exc, tb))[-4000:])
        else:
            self.finish()
        return False


def load_run(run_dir):
    """Read a run directory back: ``(meta, config_text, records, summary)``.

    Handy for comparing runs or plotting several together::

        meta, cfg, recs, summary = load_run("experiments/dlo_3d/runs/2026...")
        losses = [r["loss"] for r in recs if "loss" in r]
    """
    def _maybe(path, loader):
        p = os.path.join(run_dir, path)
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return loader(f)

    meta = _maybe("meta.json", json.load)
    config = _maybe("config.yaml", lambda f: f.read())
    summary = _maybe("summary.json", json.load)
    records = _maybe("log.jsonl",
                     lambda f: [json.loads(line) for line in f if line.strip()]) or []
    return meta, config, records, summary


# ---------------------------------------------------------------- reproducibility

def _blas_info():
    """BLAS thread settings: the environment variables and, if available, threadpoolctl's view."""
    env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                          "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    try:
        from threadpoolctl import threadpool_info
        pools = [{k: p.get(k) for k in ("user_api", "internal_api", "num_threads", "version")}
                 for p in threadpool_info()]
    except Exception:                          # threadpoolctl missing or failing: env vars only
        pools = None
    return {"env": env, "threadpools": pools}


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def repro_info(cfg, root, seed=None):
    """What a run needs to be reproduced: ``(info, diff)``.

    ``info``: git commit and whether the tree had uncommitted changes (with the
    sha256 of ``git diff HEAD``), the gripper frame's zero-roll convention
    (``SimulatorEnv_3D.FRAME_CONVENTION``), the fully resolved config (command-line
    overrides included), the seed, Python / NumPy / SciPy versions, the BLAS
    threads and the machine.  ``diff``: the text of ``git diff HEAD`` when the
    tree is dirty (to be saved next to the run), else None.
    """
    import hashlib
    import scipy
    git = _git_commit(root)
    diff = None
    if git.get("dirty"):
        try:
            diff = subprocess.run(["git", "-C", str(root), "diff", "HEAD"], capture_output=True,
                                  text=True, timeout=10).stdout
            git["untracked"] = subprocess.run(
                ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"],
                capture_output=True, text=True, timeout=10).stdout.split()
        except Exception:
            diff = None
        git["diff_sha256"] = hashlib.sha256(diff.encode()).hexdigest() if diff is not None else None
    from SimulatorEnv_3D import FRAME_CONVENTION
    info = {
        "git": git,
        "frame_convention": FRAME_CONVENTION,
        "config_resolved": _jsonable(dict(cfg)),
        "seed": seed,
        "argv": sys.argv,
        "started": datetime.now().isoformat(timespec="seconds"),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "blas": _blas_info(),
        "machine": {"hostname": platform.node(), "platform": platform.platform(),
                    "cpu": _cpu_model(), "cpu_count": os.cpu_count()},
    }
    return info, diff


def evaluation_record(res, checks, admissible, solved, error, solve_threshold, max_penetration,
                      workspace_mode):
    """The paper's feasibility verdict of one rollout, every check with its value.

    ``res`` is a :func:`traj_opt.rollout` result; ``checks`` / ``admissible``
    the script's ``admissible()``; ``error`` the task error (shape or
    tracking RMS) and ``solved`` the verdict against ``solve_threshold``.
    Penetration and peg-end contact are measured by ``PegObstacle.report`` at
    16 points per edge.
    """
    return {
        "admissible": bool(admissible), "solved": bool(solved), "checks": _jsonable(checks),
        "values": _jsonable({
            "steps_completed": res.get("steps"), "reason": res.get("reason", ""),
            "max_penetration": res.get("max_penetration"), "max_penetration_limit": max_penetration,
            "penetration_samples_per_edge": 16, "end_contact": res.get("end_contact"),
            "min_self_clearance": res.get("min_self_clearance"),
            "ws_violation": res.get("ws_violation"), "workspace_mode": workspace_mode,
            "snaps": res.get("snaps"), "snap_steps": res.get("snap_steps"),
            "error": error, "solve_threshold": solve_threshold}),
    }


def eval_diagnostics(log):
    """Run-wide diagnostics from :class:`traj_opt.Evaluator`'s log (every rollout)."""
    def mx(key):
        vals = [v for v in log.get(key, []) if v is not None and np.isfinite(v)]
        return float(max(vals)) if vals else None
    failed = [(r, sr) for r, sr, ok in zip(log.get("reason", []), log.get("step_reason", []),
                                           log.get("ok", [])) if not ok]
    reasons = {}
    for r, sr in failed:
        key = sr or r
        reasons[key] = reasons.get(key, 0) + 1
    t_tot = [t for t in log.get("t_total", []) if t is not None]
    return {
        "max_dalpha_ref": mx("max_dalpha_ref"), "max_drefTwist": mx("max_drefTwist"),
        "descents": int(np.nansum(log.get("descents", []) or [0])),
        "descent_failures": int(np.nansum(log.get("descent_failed", []) or [0])),
        "descent_failure_reasons": sorted({sr for _, sr in failed if "energy descent" in sr}),
        "failure_reasons_detailed": reasons,
        "rollout_time_mean": float(np.mean(t_tot)) if t_tot else None,
        "t_mech_mean": float(np.mean(log["t_mech"])) if log.get("t_mech") else None,
        "t_grad_mean": float(np.mean(log["t_grad"])) if log.get("t_grad") else None,
    }


def counters_diff(after, before):
    """``after - before`` of two :data:`newton.COUNTERS` snapshots."""
    return {k: int(v - before.get(k, 0)) for k, v in after.items()}
