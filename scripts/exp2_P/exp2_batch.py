"""Plan, supervise and summarize experiment 2 (task P: P1, P2).

    python scripts/exp2_P/exp2_batch.py prepare --source runs/exp2_P/prepared --directory DIR [--trial]
    python scripts/exp2_P/exp2_batch.py plan|status|run|summary --directory DIR [--workers 7] [--scenes P1 P2]

Per scene: 5 seeds x 7 methods (train_path.py train --batch-output), H1 on each
seed (train_path.py check, 4 directions) and one deterministic greedy run
(started once the scene's state/L-BFGS runs are done: its step cap is theirs).
The supervisor keeps up to --workers jobs running, skips completed ones (so a
second ``run`` resumes), stops cleanly on SIGINT/SIGTERM and at the end writes
logs/summary.{json,csv}, figures/ and summary.md (scripts/exp2_P/exp2_report.py).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from zipfile import BadZipFile, ZipFile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]          # scripts/exp2_P/ -> repository root
BASE = ROOT / "runs" / "exp2"
CONTROL = BASE / "logs"
TRAIN = [sys.executable, str(ROOT / "scripts" / "train_path.py")]
CONFIGS = {"P1": "task_path_pegs_3d.yaml", "P2": "task_path_weave_3d.yaml"}
SEEDS = range(5)
METHODS = {
    "state_lbfgs": ("net_state_lbfgs", ["--param", "net", "--grad-method", "state", "--optimizer", "lbfgs"]),
    "proxy_lbfgs": ("net_proxy_lbfgs", ["--param", "net", "--grad-method", "proxy", "--grad-impl", "reverse",
                                        "--optimizer", "lbfgs"]),
    "proxy_adam": ("net_proxy_adam", ["--param", "net", "--grad-method", "proxy", "--grad-impl", "reverse",
                                      "--optimizer", "adam"]),
    "state_adam": ("net_state_adam", ["--param", "net", "--grad-method", "state", "--optimizer", "adam"]),
    "rates": ("rates_state_lbfgs", ["--param", "rates", "--grad-method", "state", "--optimizer", "lbfgs"]),
}
for w in (20, 60):
    METHODS[f"tuned{w}"] = (f"endpose{w}_state_lbfgs", ["--param", "endpose", "--window", str(w),
                                                        "--grad-method", "state", "--optimizer", "lbfgs"])
PROTOCOL = {"max_rollouts": 250, "max_failures": 20, "reject_snap": True, "adam": {"lr": 3e-05}}


@dataclass(frozen=True)
class Job:
    scene: str
    method: str
    seed: int
    command: list = field(compare=False, hash=False)
    result: Path = field(compare=False)
    priority: int = field(compare=False)

    @property
    def key(self):
        return f"{self.scene}_{self.method}_s{self.seed}"

    @property
    def log(self):
        return CONTROL / f"exp2_{self.key}.log"

    @property
    def status(self):
        return CONTROL / "jobs" / f"{self.key}.json"


def plan(scenes=tuple(CONFIGS)):
    jobs = []
    for scene in scenes:
        out = BASE / scene
        args = ["--config", str(BASE / "config" / CONFIGS[scene]), "--out", str(out), "--target", scene]
        for seed in SEEDS:
            opts = args + ["--seed", str(seed)]
            for method, (tag, flags) in METHODS.items():
                priority = 10 + 5 * (scene == "P2") + 3 * (method == "state_lbfgs")
                jobs.append(Job(scene, method, seed, TRAIN + ["train", "--batch-output"] + opts + flags,
                                out / f"{scene}_{tag}_s{seed}.json", priority))
            jobs.append(Job(scene, "H1", seed, TRAIN + ["check"] + opts + ["--dirs", "4", "--checks-out",
                                                                           str(BASE / "checks" / scene)],
                            BASE / "checks" / scene / f"check_{scene}_net_s{seed}.json", 2))
        jobs.append(Job(scene, "greedy", 0, TRAIN + ["greedy", "--no-gif"] + args,
                        out / f"{scene}_greedy_state_greedy_s0.json", 0))
    return sorted(jobs, key=lambda j: -j.priority)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    tmp.replace(path)


def complete(job):
    r = read_json(job.result)
    if job.method == "H1":
        return isinstance(r.get("dirs"), list) and len(r["dirs"]) == 4 and bool(r.get("repro"))
    if r.get("status") != "done" or not r.get("evaluation") or not r.get("repro"):
        return False
    try:
        with ZipFile(job.result.with_suffix(".npz")) as z:
            if "q_traj.npy" not in z.namelist():
                return False
        if job.method != "greedy" and job.result.with_suffix(".jsonl").stat().st_size == 0:
            return False
        if r["repro"].get("git", {}).get("dirty") and not job.result.with_suffix(".diff").exists():
            return False
    except (OSError, BadZipFile):
        return False
    return True


def snapshot(job, state, **extra):
    write_json(job.status, {"key": job.key, "state": state, "log": str(job.log), **extra})


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def record(msg):
    stamp = f"{now()} {msg}"
    print(stamp, flush=True)
    with (CONTROL / "master.log").open("a") as stream:
        stream.write(stamp + "\n")


def supervisor_alive():
    p = read_json(CONTROL / "supervisor.json").get("pid")
    if p is None:
        return False
    try:
        command = Path(f"/proc/{p}/cmdline").read_bytes().split(b"\x00")
        return any(Path(x.decode(errors="replace")).name == "exp2_batch.py" for x in command)
    except OSError:
        return False


def clock(value):
    m, s = divmod(int(value), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def show_status(jobs):
    from collections import defaultdict
    from statistics import mean, median
    counts = dict(completed=0, running=0, stopped=0, failed=0, pending=0)
    alive = supervisor_alive()
    stamp = datetime.now().astimezone()
    sup = read_json(CONTROL / "supervisor.json")

    def seconds(begin, end=None):
        if not begin:
            return 0
        return max(0, ((datetime.fromisoformat(end) if end else stamp) - datetime.fromisoformat(begin)).total_seconds())
    failures, active, durations, results = [], [], [], defaultdict(list)
    for j in jobs:
        prev = read_json(j.status)
        if complete(j):
            counts["completed"] += 1
            if prev.get("start") and prev.get("end"):
                durations.append(seconds(prev["start"], prev["end"]))
            if j.method != "H1":
                results[j.scene, j.method].append(read_json(j.result))
        elif prev.get("state") == "running" and alive:
            counts["running"] += 1
            active.append((j, prev))
        elif prev.get("state") == "budget":            # stopped by the supervisor: resumable
            counts["stopped"] += 1
        elif prev.get("state") in ("failed", "running"):
            counts["failed"] += 1
            failures.append(j)
        else:
            counts["pending"] += 1
    workers = max(1, int(sup.get("workers", 7)))
    left = counts["pending"] + counts["running"] + counts["stopped"]
    eta = "—" if left and not durations else clock(mean(durations) * left / workers if left else 0)
    ends = [read_json(j.status).get("end") for j in jobs]
    ended = max((x for x in ends if x), default=None) if not alive and not left else None
    print(f"{BASE}\nsupervisor {'running' if alive else 'not running'}  " +
          "  ".join(f"{k}={v}" for k, v in counts.items()) +
          f"  elapsed={clock(seconds(sup.get('start'), ended))}  remaining≈{eta}")
    if active:
        print("\nRunning: scene method seed elapsed rollouts best-RMS(mm) infeasible")
    for j, prev in active:
        trials = []
        path = j.result.with_suffix(".jsonl")
        if path.is_file():
            for line in path.read_text().splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("type") == "eval":
                    trials.append(e)
        if trials:
            loss = [v["rms"] * 1000 for v in trials if v.get("ok") and v.get("rms") is not None]
            progress = f"{trials[-1]['rollouts']} {min(loss):.3f} {sum(not v['ok'] for v in trials)}" if loss else \
                f"{trials[-1]['rollouts']} — {sum(not v['ok'] for v in trials)}"
        else:
            progress = "— — —"
        print(f"  {j.scene} {j.method} {j.seed} {clock(seconds(prev.get('start')))} {progress}")
    if results:
        print("\nCompleted: success/runs · median final RMS (mm)")
        for method in [m for m in (*METHODS, "greedy") if any(k[1] == m for k in results)]:
            cells = []
            for scene in CONFIGS:
                rs = results.get((scene, method), [])
                rms = [r["final_rms"] * 1000 for r in rs if r.get("final_rms") is not None]
                cells.append(f"{scene} {sum(bool(r.get('solved')) for r in rs)}/{len(rs)} · "
                             f"{median(rms):.3f}" if rms else f"{scene} —")
            print(f"  {method:12} " + "    ".join(cells))
    for j in failures:
        print(f"FAILED {j.key}  {j.log}")


def summarize(jobs, start=None, end=None, gif=True):
    import exp2_report
    rows = [{"scene": j.scene, "method": j.method, "seed": j.seed,
             "status": "completed" if complete(j) else read_json(j.status).get("state", "pending"),
             "result": str(j.result), "log": str(j.log)} for j in jobs]
    exp2_report.finish(BASE, rows, start or read_json(CONTROL / "supervisor.json").get("start"), end or now(), gif=gif)
    return rows


def run(jobs, workers, hours):
    CONTROL.mkdir(parents=True, exist_ok=True)
    (CONTROL / "jobs").mkdir(exist_ok=True)
    with (CONTROL / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("An exp2 supervisor is already running")
        batch_start = read_json(CONTROL / "supervisor.json").get("start") or now()
        write_json(CONTROL / "supervisor.json", {"pid": os.getpid(), "start": batch_start, "workers": workers})
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        deadline = time.monotonic() + hours * 3600
        active, queue = {}, [j for j in jobs if not complete(j)]
        # greedy waits for its scene's state/L-BFGS runs (its step cap is theirs)
        state_runs = {s: {j.key for j in jobs if j.scene == s and j.method == "state_lbfgs"} for s in CONFIGS}
        waiting = {j.key for j in queue}
        stopping = False

        def stop(_signum, _frame):
            nonlocal stopping
            stopping = True
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        stop_at = None
        record(f"supervisor started; workers={workers}, queued={len(queue)}, skipped={len(jobs) - len(queue)}")
        while queue or active:
            t = time.monotonic()
            if (stopping or t >= deadline - 60) and stop_at is None:
                stop_at = t
                record("supervisor stopping; unfinished jobs remain resumable")
                for proc, _, _ in active.values():
                    if proc.poll() is None:
                        try:
                            os.killpg(proc.pid, signal.SIGINT)
                        except ProcessLookupError:
                            pass
            if stop_at is not None and t - stop_at >= 30:
                for proc, _, _ in active.values():
                    if proc.poll() is None:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
            for j, (proc, log, started) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                log.close()
                waiting.discard(j.key)
                del active[j]
                state = "completed" if complete(j) else ("budget" if stop_at is not None else "failed")
                snapshot(j, state, start=started, end=now(), exit_code=code)
                record(f"{j.key} end state={state} exit={code}")
            if stop_at is not None:
                if not active:
                    break
            else:
                while len(active) < workers and t < deadline - 120:
                    idx = next((i for i, j in enumerate(queue)
                                if j.method != "greedy" or not (state_runs[j.scene] & waiting)), None)
                    if idx is None:
                        break
                    j = queue.pop(idx)
                    j.log.parent.mkdir(parents=True, exist_ok=True)
                    log = j.log.open("a")
                    started = now()
                    try:
                        proc = subprocess.Popen(j.command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                start_new_session=True)
                    except OSError as exc:
                        log.write(f"{exc}\n")
                        log.close()
                        waiting.discard(j.key)
                        snapshot(j, "failed", start=started, end=now(), exit_code=127)
                        record(f"{j.key} end state=failed exit=127")
                        continue
                    active[j] = (proc, log, started)
                    snapshot(j, "running", start=started, pid=proc.pid)
                    record(f"{j.key} start pid={proc.pid}")
            if queue or active:
                time.sleep(0.5)
        if stop_at is None:
            try:
                summarize(jobs, batch_start, now())
                record("summary written")
            except Exception as exc:  # the runs are saved; the summary can be redone with `summary`
                record(f"summary failed: {type(exc).__name__}: {exc}")


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def reviewed_inputs(source, scenes):
    """The frozen targets, shared initializations and configs; the frozen hashes must match."""
    for scene in scenes:
        cfg = yaml.safe_load((source / "config" / CONFIGS[scene]).read_text())
        tr = cfg["train"]
        bad = {k: tr.get(k) for k, v in PROTOCOL.items() if (tr.get(k) if k != "adam" else {"lr": tr["adam"]["lr"]}) != v}
        if bad:
            raise SystemExit(f"{CONFIGS[scene]}: protocol settings differ {bad} (expected {PROTOCOL})")
        for kind, names in (("targets", [scene]), ("inits", [f"{scene}_s{s}" for s in SEEDS])):
            for name in names:
                for ext in (".npz", ".json"):
                    if not (source / scene / kind / (name + ext)).is_file():
                        raise SystemExit(f"Missing reviewed input {source / scene / kind / (name + ext)}")
        frozen = read_json(source / "config" / f"{scene}_frozen.json")
        with np.load(source / scene / "targets" / f"{scene}.npz") as z:
            if frozen.get("sha256", {}).get("U_ref") != sha(z["U_ref"]) or frozen["sha256"]["ref"] != sha(z["ref"]):
                raise SystemExit(f"{scene}: target arrays differ from {scene}_frozen.json")


def repo_path(path):
    """``path`` relative to the repository root when inside it (written into batch configs), else absolute."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def prepare(source, scenes, trial=False):
    reviewed_inputs(source, scenes)
    if BASE.exists() and any(BASE.iterdir()):
        raise SystemExit(f"Experiment directory already exists: {BASE}; use --resume")
    (BASE / "config").mkdir(parents=True, exist_ok=True)
    for f in (source / "config").iterdir():
        if f.is_file():
            shutil.copy2(f, BASE / "config" / f.name)
    for scene in scenes:            # the configs point at this directory's copies
        path = BASE / "config" / CONFIGS[scene]
        cfg = yaml.safe_load(path.read_text())
        for spec in cfg["task"]["path_targets"].values():
            for key in ("initial_approach", "frozen_target"):
                if spec.get(key):
                    spec[key] = repo_path(BASE / "config" / Path(spec[key]).name)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        for kind in ("targets", "inits"):
            shutil.copytree(source / scene / kind, BASE / scene / kind)
    if (source / "figures").is_dir():
        shutil.copytree(source / "figures", BASE / "figures" / "prepared")
    for name in ("checks", "figures", "logs"):
        (BASE / name).mkdir(exist_ok=True)
    write_json(BASE / "scenes.json", {"scenes": list(scenes), "source": repo_path(source)})
    if trial:
        write_json(BASE / "smoke.json", {"job": "P1_state_lbfgs_s0", "max_rollouts": 3})

#: train.keepout_penalty of a ``--keepout penalty`` batch (paper v2).
KEEPOUT_PENALTY = {"weight": 1.0e3, "smoothing": 1.0e-3, "samples": [0.0, 0.5, 1.0], "offset": 0.0,
                   "hard_margin": 0.0}


def set_keepout(paths, mode):
    """Write ``train.keepout`` (and, for penalty, ``train.keepout_penalty``) into the batch
    configs ``paths``; reject leaves them as prepared (the default)."""
    if mode == "reject":
        return
    for path in paths:
        cfg = yaml.safe_load(path.read_text())
        cfg["train"]["keepout"] = mode
        cfg["train"]["keepout_penalty"] = dict(KEEPOUT_PENALTY)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def check_keepout(paths, mode):
    """A batch is run in the keepout mode it was prepared with (configs without the key: reject)."""
    for path in (p for p in paths if p.is_file()):
        found = (yaml.safe_load(path.read_text()).get("train") or {}).get("keepout", "reject")
        if found != mode:
            raise SystemExit(f"{path}: train.keepout is {found}, but --keepout {mode} was given")


def main():
    global BASE, CONTROL
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("plan", "status", "run", "prepare", "summary"))
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=ROOT / "runs" / "exp2_P" / "prepared")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--hours", type=float, default=24.0, help="hard deadline of the supervisor")
    ap.add_argument("--scenes", choices=tuple(CONFIGS), nargs="+")
    ap.add_argument("--trial", action="store_true", help="prepare: one job (P1 state L-BFGS seed 0, 3 rollouts)")
    ap.add_argument("--no-gif", action="store_true", help="summary: skip the GIFs")
    ap.add_argument("--keepout", choices=("reject", "penalty"), default="reject",
                    help="train.keepout of the batch, written at prepare (default reject: as prepared)")
    args = ap.parse_args()
    BASE = args.directory.resolve()
    CONTROL = BASE / "logs"
    saved = read_json(BASE / "scenes.json").get("scenes")
    if saved and args.scenes and set(saved) != set(args.scenes):
        ap.error("scene selection differs from the prepared batch")
    scenes = tuple(args.scenes or saved or CONFIGS)
    if args.action == "prepare":
        prepare(args.source.resolve(), scenes, args.trial)
        set_keepout([BASE / "config" / CONFIGS[s] for s in scenes], args.keepout)
        return
    if not 1 <= args.workers <= 7:
        ap.error("--workers must be between 1 and 7")
    jobs = plan(scenes)
    smoke = read_json(BASE / "smoke.json")
    if smoke:
        jobs = [replace(j, command=j.command + ["--max-rollouts", str(smoke["max_rollouts"])])
                for j in jobs if j.key == smoke["job"]]
    if args.action == "run":
        reviewed_inputs(BASE, scenes)
        check_keepout([BASE / "config" / CONFIGS[s] for s in scenes], args.keepout)
        run(jobs, args.workers, args.hours)
    elif args.action == "status":
        show_status(jobs)
    elif args.action == "summary":
        summarize(jobs, gif=not args.no_gif)
        print(f"summary written: {BASE / 'summary.md'}")
    else:
        for j in jobs:
            print(f"{j.key}\t{j.result}")
        print(f"{len(jobs)} jobs, up to {args.workers} workers")


if __name__ == "__main__":
    main()
