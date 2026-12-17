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
import shutil
import signal
import subprocess
import sys
import time
from zipfile import BadZipFile, ZipFile

import numpy as np
import yaml

from exp1_report import (LEVELS_MM, branch_fields, convergence_figures, keepout_fields, markdown,
                         recorded_errors)

ROOT = Path(__file__).resolve().parents[2]          # scripts/exp1_S/ -> repository root
BASE = ROOT / "runs" / "archive" / "n31"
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


#: The scene configs of a prepared directory, the first one present: the 30 cm scenes
#: (experiment 1 v3, configs/task_shape_S*_30cm.yaml), else the RSS 0.5 m ones.
CONFIG_NAMES = {"S1": ("task_shape_S1_30cm.yaml", "task_shape_pegs_3d.yaml"),
                "S2": ("task_shape_S2_30cm.yaml", "task_shape_weave_3d.yaml")}


def scene_config(base, scene):
    """The config of ``scene`` in the prepared or batch directory ``base``."""
    for name in CONFIG_NAMES[scene]:
        if (Path(base) / "config" / name).is_file():
            return Path(base) / "config" / name
    return Path(base) / "config" / CONFIG_NAMES[scene][-1]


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
        return CONTROL / f"exp1_{self.key}.log"

    @property
    def status(self):
        return CONTROL / "jobs" / f"{self.key}.json"


def plan():
    jobs = []
    for scene in ("S1", "S2"):
        out = BASE / scene
        args = ["--config", str(scene_config(BASE, scene)), "--out", str(out), "--target", scene]
        for seed in range(5):
            opts = args + ["--seed", str(seed)]
            for method, (tag, flags) in METHODS.items():
                priority = 10 + 15 * (scene == "S2") + 40 * (scene == "S2" and seed in (0, 4))
                if method.startswith("aimed"):
                    priority = 0
                if method == "state_lbfgs":
                    priority += 3
                jobs.append(Job(scene, method, seed, TRAIN + ["train", "--batch-output"] + opts + flags,
                                out / f"{scene}_{tag}_s{seed}.json", priority))
            jobs.append(Job(scene, "H1", seed, TRAIN + ["check"] + opts + ["--dirs", "4", "--checks-out", str(BASE / "checks" / scene)],
                            BASE / "checks" / scene / f"check_{scene}_net_s{seed}.json", 2))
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
        return isinstance(r.get("dirs"), list) and len(r["dirs"]) == 4 and bool(r.get("repro"))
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
    from collections import defaultdict
    from statistics import mean, median

    counts = dict(completed=0, running=0, failed=0, pending=0)
    alive = supervisor_alive()
    stamp = datetime.now().astimezone()
    supervisor = read_json(CONTROL / "supervisor.json")
    failures, active, durations = [], [], []
    results = defaultdict(list)
    def seconds(begin, end=None):
        if not begin:
            return 0
        finish = datetime.fromisoformat(end) if end else stamp
        return max(0, (finish - datetime.fromisoformat(begin)).total_seconds())
    def time_label(value):
        m, sec = divmod(int(value), 60)
        h, minute = divmod(m, 60)
        return f"{h:02d}:{minute:02d}:{sec:02d}"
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
        elif prev.get("state") in ("failed", "budget", "running"):
            counts["failed"] += 1
            failures.append(j)
        else:
            counts["pending"] += 1
    workers = max(1, int(supervisor.get("workers", 7)))
    left = counts["pending"] + counts["running"]
    eta = "—" if left and not durations else time_label(mean(durations)*left/workers if left else 0)
    ends = [read_json(j.status).get("end") for j in jobs]
    ended = max((x for x in ends if x), default=None) if not alive and not left else None
    print("  ".join(f"{k}={v}" for k,v in counts.items()) +
          f"  elapsed={time_label(seconds(supervisor.get('start'), ended))}  ETA≈{eta}")
    if active:
        print("Scene Method Seed Elapsed Rollouts Best RMS (mm) Infeasible")
    for j, prev in active:
        trials = []
        path = j.result.with_suffix(".jsonl")
        if path.is_file():
            for line in path.read_text().splitlines():
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if entry.get("type") == "eval":
                    trials.append(entry)
        loss = [v["rms"]*1000 for v in trials if v.get("ok") and v.get("rms") is not None]
        if not trials and j.method == "greedy":
            # Greedy writes its JSONL after evaluation.
            progress = "— — —"
        elif trials:
            best = f"{min(loss):.3f}" if loss else "—"
            progress = f"{trials[-1]['rollouts']} {best} {sum(not v['ok'] for v in trials)}"
        else:
            progress = "— — —"
        print(f"{j.scene} {j.method} {j.seed} {time_label(seconds(prev.get('start')))} {progress}")
    if results:
        print("Completed  solved/done · median final RMS (mm)")
    for method in sorted({m for _, m in results}):
        cells = []
        for scene in ("S1", "S2"):
            rs = results.get((scene, method), [])
            rms = [r["final_rms"]*1000 for r in rs if r.get("final_rms") is not None]
            text = f"{median(rms):.3f}" if rms else "—"
            cells.append(f"{scene} {sum(bool(r['solved']) for r in rs)}/{len(rs)} · {text}")
        print(f"{method:15} " + "    ".join(cells))
    for j in failures:
        print(f"FAILED {j.key}  {j.log}")

def summarize(jobs):
    rows = []
    for j in jobs:
        r = read_json(j.result)
        row = {"scene": j.scene, "method": j.method, "seed": j.seed,
               "status": "completed" if complete(j) else read_json(j.status).get("state", "pending"),
               "result": str(j.result), "log": str(j.log)}
        for k in ("final_rms", "solved", "rollouts", "final_snaps", "snaps_total", "failures",
                  "final_ws_violation", "stop", "robust"):
            row[k] = r.get(k)
        if j.method == "H1":
            row["directions"] = len(r.get("dirs", []))
        elif row["status"] == "completed":
            target = read_json(BASE / j.scene / "targets" / f"{j.scene}.json")
            floor = float(target.get("e_fit") or 0)
            row["e_fit"] = floor
            row["excess_rms"] = r["final_rms"] - floor if r.get("final_rms") is not None else None
            row["final_max_penetration"] = r.get("final_max_penetration")
            row.update(keepout_fields(r))
            budget, costs = recorded_errors(j.result, r)
            for level in LEVELS_MM:
                hit = np.flatnonzero(costs <= level / 1000)
                row[f"hit_{level:g}mm"] = float(budget[hit[0]]) if len(hit) else None
            if " <= stop_rms " in (r.get("stop") or ""):
                row["rollouts_to_tolerance"] = r["rollouts"]
            if j.scene == "S2":
                row["first_gap_step"], row["target_branch"] = branch_fields(j.result, r)
        rows.append(row)
    write_json(CONTROL / "summary.json", rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (CONTROL / "summary.csv").open("w") as stream:
        w = csv.DictWriter(stream, fields)
        w.writeheader()
        w.writerows(rows)
    return rows


def run(jobs, workers):
    CONTROL.mkdir(parents=True, exist_ok=True)
    (CONTROL / "jobs").mkdir(exist_ok=True)
    with (CONTROL / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("An exp1 supervisor is already running")
        previous = read_json(CONTROL / "supervisor.json")
        batch_start = previous.get("start") or now()
        write_json(CONTROL / "supervisor.json", {"pid": os.getpid(), "start": batch_start,
                                                "workers": workers})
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
        rows = summarize(plan() if (BASE / "copied_s1.json").is_file() else jobs)
        if stop_at is None and time.monotonic() < deadline:
            (BASE / "figures").mkdir(exist_ok=True)
            try:
                subprocess.run([sys.executable, str(ROOT / "scripts" / "exp1_S" / "render_exp1_gifs.py"),
                                "--base", str(BASE), "--out", str(BASE / "figures"),
                                "--gifs-in-scene", "--all-seeds", "--workers", str(workers)],
                               env=env, check=True, timeout=max(1, deadline - time.monotonic()))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                record(f"rendering incomplete: {exc}")
        convergence_figures(BASE, rows)
        markdown(BASE, rows, batch_start, now())
        from exp1_finish import export_run_details
        export_run_details(BASE, rows)
        record("summary written")


def repo_path(path):
    """``path`` relative to the repository root when inside it (written into batch configs), else absolute."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def reviewed_inputs(source, scenes=("S1", "S2")):
    """Locate the complete set of reviewed targets and shared initializations."""
    inputs = [(source / "config", BASE / "config")]
    for scene in scenes:
        for kind in ("targets", "inits"):
            directory = source / scene / kind
            names = [scene] if kind == "targets" else [f"{scene}_s{i}" for i in range(5)]
            for name in names:
                for ext in (".npz", ".json"):
                    if not (directory / (name + ext)).is_file():
                        raise SystemExit(f"Missing reviewed input {directory / (name + ext)}")
            inputs.append((directory, BASE / scene / kind))
    for cfg in (scene_config(source, scene) for scene in scenes):
        if not cfg.is_file():
            raise SystemExit(f"Missing reviewed config {cfg}")
    target = []
    for scene in scenes:
        with np.load(source / scene / "targets" / f"{scene}.npz", allow_pickle=False) as archive:
            target.append(archive["shape"])
    if len(target) == 2 and not np.array_equal(*target):
        raise SystemExit("S1 and S2 must have identical frozen target arrays")
    return inputs


def prepare(source, scenes=("S1", "S2")):
    inputs = reviewed_inputs(source, scenes)
    if BASE.exists():
        raise SystemExit(f"Experiment directory already exists: {BASE}; use resume mode")
    snapshots = {}
    approach_files = []
    for scene in ("S1", "S2"):
        if scene not in scenes:
            continue
        filename = scene_config(source, scene).name
        config = yaml.safe_load((source / "config" / filename).read_text())
        spec = config["task"]["shape_targets"][scene]
        if spec.get("initial_approach"):
            path = ROOT / spec["initial_approach"]
            if not path.is_file():
                path = source / "config" / Path(spec["initial_approach"]).name
            if not path.is_file():
                raise SystemExit(f"Missing initial approach: {path}")
            spec["initial_approach"] = repo_path(BASE / "config" / path.name)
            approach_files.append(path)
        if "frozen_target" in spec:
            original = Path(spec["frozen_target"])
            frozen = source / "config" / original.name
            if not frozen.is_file():
                frozen = ROOT / original
            if not frozen.is_file():
                raise SystemExit(f"Missing frozen target for {scene}: {frozen}")
            snapshots[filename] = config, spec, frozen.read_bytes()
    for old, new in inputs:
        shutil.copytree(old, new)
    design = source / "design.md"
    if design.is_file():
        shutil.copy2(design, BASE / "design.md")
    if (source / "figures").is_dir():
        shutil.copytree(source / "figures", BASE / "figures")
    for p in approach_files:
        shutil.copy2(p, BASE / "config" / p.name)
    for filename, (config, spec, frozen) in snapshots.items():
        dest = BASE / "config" / f"{Path(filename).stem}_frozen.json"
        dest.write_bytes(frozen)
        spec["frozen_target"] = repo_path(dest)
        (BASE / "config" / filename).write_text(yaml.safe_dump(config, sort_keys=False))
    shutil.copy2(ROOT / "configs" / "default.yaml", BASE / "config" / "default.yaml")
    for name in ("checks", "figures", "logs"):
        (BASE / name).mkdir(exist_ok=True)


def check_reuse(source, previous):
    """Verify the source is a new initialization for the archived scene."""
    config = "task_shape_weave_3d.yaml"
    def protocol(root):
        value = yaml.safe_load((root / "config" / config).read_text())
        spec = value["task"]["shape_targets"]["S2"]
        spec.pop("frozen_target", None)
        spec.pop("gripper_keepout", None)
        return value
    if protocol(source) != protocol(previous):
        raise SystemExit("S2 configuration differs from the previous batch")
    for scene in ("S1", "S2"):
        root = previous if scene == "S1" else source
        with np.load(root / scene / "targets" / f"{scene}.npz", allow_pickle=False) as target:
            if scene == "S1":
                common = target["shape"]
            elif not np.array_equal(common, target["shape"]):
                raise SystemExit("Copied S1 and new S2 must share the same frozen target")
    with np.load(previous / "S2/targets/S2.npz", allow_pickle=False) as old, \
         np.load(source / "S2/targets/S2.npz", allow_pickle=False) as new:
        if not np.array_equal(old["U_ref"], new["U_ref"]):
            raise SystemExit("S2 design commands differ from the previous batch")
    for seed in range(5):
        path = Path("S2/inits") / f"S2_s{seed}.npz"
        with np.load(previous / path, allow_pickle=False) as old, \
             np.load(source / path, allow_pickle=False) as new:
            if np.array_equal(old["U_init"], new["U_init"]):
                raise SystemExit(f"S2 seed {seed} still uses the previous initialization")
    repro = read_json(previous / "S1/S1_net_state_lbfgs_s0.json").get("repro", {})
    commit = repro.get("git", {}).get("commit")
    if not commit:
        raise SystemExit("Previous S1 has no recorded commit")
    modified = set(subprocess.check_output(["git", "diff", "--name-only", commit, "--", "src/"],
                                           cwd=ROOT, text=True).splitlines())
    keepout = yaml.safe_load((source / "config" / config).read_text())["task"]["shape_targets"]["S2"].get("gripper_keepout")
    # src/config.py: train.keepout validation (keepout penalty, 2026-12-01)
    keepout_files = {"src/contact.py", "src/traj_opt.py", "src/greedy_control.py", "src/config.py"}
    if modified and not (keepout is not None and modified <= keepout_files):
        raise SystemExit("src/ differs from the previous batch")
    if subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "--", "src/"],
                               cwd=ROOT):
        raise SystemExit("src/ contains untracked files")
    return commit


def copy_s1(previous, commit):
    shutil.copytree(previous / "S1", BASE / "S1")
    shutil.copytree(previous / "checks/S1", BASE / "checks/S1")
    for path in (previous / "logs").glob("exp1_S1_*"):
        if path.is_file():
            shutil.copy2(path, CONTROL / path.name)
    for path in (previous / "logs/jobs").glob("S1_*.json"):
        target = CONTROL / "jobs" / path.name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(path, target)
    for name in ("task_shape_pegs_3d.yaml", "task_shape_pegs_3d_frozen.json", "S1_initial_approach.npz"):
        path = previous / "config" / name
        if path.is_file():
            shutil.copy2(path, BASE / "config" / name)
    jobs = selected_jobs(("S1",))
    if len(jobs) != 56 or not all(complete(j) and j.log.is_file() for j in jobs):
        raise SystemExit("Copied S1 data or logs are incomplete")
    write_json(BASE / "copied_s1.json", {"directory": previous.name, "commit": commit})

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


def scene_configs(scenes):
    return [scene_config(BASE, scene) for scene in scenes]


def selected_jobs(scenes):
    return [job for job in plan() if job.scene in scenes]


def main():
    global BASE, CONTROL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "status", "run", "prepare"))
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--scenes", choices=("S1", "S2"), nargs="+")
    parser.add_argument("--reuse-s1", type=Path)
    parser.add_argument("--keepout", choices=("reject", "penalty"), default="reject",
                        help="train.keepout of the batch, written at prepare (default reject: as prepared)")
    args = parser.parse_args()
    BASE = args.directory.resolve()
    CONTROL = BASE / "logs"
    selection = BASE / "scenes.json"
    saved = read_json(selection).get("scenes")
    if saved and args.scenes and set(saved) != set(args.scenes):
        parser.error("scene selection differs from the prepared batch")
    scenes = args.scenes or saved or ("S1", "S2")
    if args.action == "prepare":
        if args.source is None:
            parser.error("prepare requires --source")
        source = args.source.resolve()
        previous = args.reuse_s1.resolve() if args.reuse_s1 else None
        if previous and tuple(scenes) != ("S2",):
            parser.error("--reuse-s1 requires --scenes S2")
        reviewed_inputs(source, scenes)
        commit = check_reuse(source, previous) if previous else None
        prepare(source, scenes)
        set_keepout(scene_configs(scenes), args.keepout)
        if previous:
            copy_s1(previous, commit)
        if args.scenes:
            write_json(selection, {"scenes": scenes})
        return
    if not 1 <= args.workers <= 7:
        parser.error("--workers must be between 1 and 7")
    jobs = selected_jobs(scenes)
    smoke = read_json(BASE / "smoke.json")
    if smoke:
        jobs = [j for j in jobs if j.key == "S1_state_lbfgs_s0"]
        if len(jobs) != 1:
            parser.error("the smoke config must include S1")
        from dataclasses import replace
        jobs = [replace(jobs[0], command=jobs[0].command + ["--max-rollouts", "3"])]
    if args.action == "run":
        reviewed_inputs(BASE, scenes)
        check_keepout(scene_configs(scenes), args.keepout)
        if (BASE / "copied_s1.json").is_file() and not all(complete(j) for j in selected_jobs(("S1",))):
            raise SystemExit("Copied S1 results are incomplete")
        run(jobs, args.workers)
    elif args.action == "status":
        show_status(jobs)
    else:
        for j in jobs:
            print(f"{j.key}\t{j.result}")
        print(f"{len(jobs)} jobs, up to {args.workers} workers")


if __name__ == "__main__":
    main()
