"""Plan, supervise and summarize the local S1/S2 experiment."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "n31"
CONTROL = BASE / "exp1_batch"
TRAIN = [sys.executable, str(ROOT / "scripts" / "train_shape.py")]
METHODS = {
    "state_lbfgs": ("net_state_lbfgs", ["--param", "net", "--grad-method", "state", "--optimizer", "lbfgs"]),
    "proxy_lbfgs": ("net_proxy_lbfgs", ["--param", "net", "--grad-method", "proxy", "--grad-impl", "reverse", "--optimizer", "lbfgs"]),
    "state_adam": ("net_state_adam", ["--param", "net", "--grad-method", "state", "--optimizer", "adam"]),
    "proxy_adam": ("net_proxy_adam", ["--param", "net", "--grad-method", "proxy", "--grad-impl", "reverse", "--optimizer", "adam"]),
    "rates": ("rates_state_lbfgs", ["--param", "rates", "--grad-method", "state", "--optimizer", "lbfgs"]),
    "nopegs": ("net_state_lbfgs_nopegs", ["--param", "net", "--grad-method", "state", "--optimizer", "lbfgs", "--train-without-pegs"]),
}
for w in (20, 60):
    METHODS[f"tuned{w}"] = (f"endpose{w}_state_lbfgs", [
        "--param", "endpose", "--grad-method", "state", "--optimizer", "lbfgs", "--window", str(w)])
    METHODS[f"aimed{w}"] = (f"endpose{w}aimed_state_none", [
        "--param", "endpose", "--grad-method", "state", "--optimizer", "none", "--window", str(w), "--aim"])


@dataclass(frozen=True)
class Job:
    scene: str
    method: str
    seed: int
    command: list[str] = field(compare=False, hash=False)
    result: Path
    priority: int

    @property
    def key(self):
        return f"{self.scene}_{self.method}_s{self.seed}"

    @property
    def log(self):
        return BASE / self.scene / "logs" / f"exp1_{self.key}.log"

    @property
    def status(self):
        return CONTROL / "jobs" / f"{self.key}.json"


def plan():
    jobs = []
    for scene, name in (("S1", "pegs"), ("S2", "weave")):
        out = BASE / scene
        args = ["--config", str(ROOT / "configs" / f"task_shape_{name}_3d.yaml"),
                "--out", str(out), "--target", scene]
        for seed in range(5):
            opts = args + ["--seed", str(seed)]
            for method, (tag, flags) in METHODS.items():
                priority = 10 + 15 * (scene == "S2") + 40 * (scene == "S2" and seed in (0, 4))
                if method.startswith("aimed"):
                    priority = 0
                if method == "state_lbfgs":
                    priority += 3
                jobs.append(Job(scene, method, seed, TRAIN + ["train"] + opts + flags,
                                out / f"{scene}_{tag}_s{seed}.json", priority))
            jobs.append(Job(scene, "H1", seed, TRAIN + ["check"] + opts + ["--dirs", "4"],
                            out / "checks" / f"check_{scene}_net_s{seed}.json", 2))
        jobs.append(Job(scene, "greedy", 0, TRAIN + ["greedy"] + args,
                        out / f"{scene}_greedy_state_greedy_s0.json", 0))
    return sorted(jobs, key=lambda j: -j.priority)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def write_json(path, data):
    dest = path.with_suffix(".tmp")
    dest.write_text(json.dumps(data, indent=2) + "\n")
    dest.replace(path)


def complete(job):
    r = read_json(job.result)
    if job.method == "H1":
        return isinstance(r.get("dirs"), list)
    if r.get("status") != "done" or not r.get("evaluation") or not r.get("repro"):
        return False
    try:
        with ZipFile(job.result.with_suffix(".npz")) as z:
            if "q_traj.npy" not in z.namelist() or "target_shape.npy" not in z.namelist():
                return False
        if job.result.with_suffix(".jsonl").stat().st_size == 0:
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
        # Only trust a PID that belongs to this supervisor.
        command = Path(f"/proc/{p}/cmdline").read_bytes().split(b"\x00")
        return any(Path(x.decode(errors="replace")).name == "exp1_batch.py" for x in command)
    except OSError:
        return False


def show_status(jobs):
    counts = dict(completed=0, running=0, failed=0, pending=0)
    alive = supervisor_alive()
    failures = []
    for j in jobs:
        prev = read_json(j.status)
        if complete(j):
            counts["completed"] += 1
        elif prev.get("state") == "running" and alive:
            counts["running"] += 1
        elif prev.get("state") in ("failed", "budget", "running"):
            counts["failed"] += 1
            failures.append(j)
        else:
            counts["pending"] += 1
    print("  ".join(f"{k}={v}" for k, v in counts.items()))
    for j in failures:
        print(f"{j.key}  {j.log}")


def summarize(jobs):
    rows = []
    for j in jobs:
        r = read_json(j.result)
        row = {"scene": j.scene, "method": j.method, "seed": j.seed,
               "status": "completed" if complete(j) else read_json(j.status).get("state", "pending"),
               "result": str(j.result), "log": str(j.log)}
        for k in ("final_rms", "solved", "rollouts", "final_snaps", "snaps_total", "failures",
                  "final_ws_violation", "stop"):
            row[k] = r.get(k)
        if j.method == "H1":
            row["directions"] = len(r.get("dirs", []))
        rows.append(row)
    write_json(CONTROL / "summary.json", rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (CONTROL / "summary.csv").open("w") as stream:
        w = csv.DictWriter(stream, fields)
        w.writeheader()
        w.writerows(rows)


def run(jobs, workers):
    CONTROL.mkdir(parents=True, exist_ok=True)
    (CONTROL / "jobs").mkdir(exist_ok=True)
    with (CONTROL / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("An exp1 supervisor is already running")
        write_json(CONTROL / "supervisor.json", {"pid": os.getpid(), "start": now(), "workers": workers})
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        begin = time.monotonic()
        deadline = begin + 10 * 3600
        active = {}
        queue = [j for j in jobs if not complete(j)]
        # Wait for main state runs before the deterministic greedy baseline.
        state_runs = {s: {j.key for j in jobs if j.scene == s and j.method == "state_lbfgs"}
                      for s in ("S1", "S2")}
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
                # For the hard deadline leave another minute for clean shutdown
                # and summary writing once the run reaches its last two minutes.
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
                        proc = subprocess.Popen(j.command, cwd=ROOT, env=env, stdout=log,
                                                stderr=subprocess.STDOUT, start_new_session=True)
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
        summarize(jobs)
        record("summary written")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "status", "run"))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.workers <= 7:
        parser.error("--workers must be between 1 and 7")
    jobs = plan()
    if args.action == "run":
        run(jobs, args.workers)
    elif args.action == "status":
        show_status(jobs)
    else:
        for j in jobs:
            print(f"{j.key}\t{j.result}")
        print(f"{len(jobs)} jobs, up to {args.workers} workers")


if __name__ == "__main__":
    main()
