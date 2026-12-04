"""Experiment 4 (global sampling): plan, run (resumable, parallel) and track the job matrix.

    python scripts/exp4_G/exp4_batch.py prepare --directory runs/exp4_G/v1_<stamp>
    python scripts/exp4_G/exp4_batch.py plan    --directory D --phases A1 A2 A3 A4
    python scripts/exp4_G/exp4_batch.py run     --directory D --phases A1 A2 A4 --workers 12
    python scripts/exp4_G/exp4_batch.py status  --directory D

Phases (the priorities of the task list):

A1  local only from the scene's 5 inits: rates/state/L-BFGS, greedy (after the init), aimed end pose
A2  finite-difference gradient check of the rates (train_shape.py check, 4 directions), seed 0
A3  global: rrt_blind and kpiece_aware roadmaps, refined by rates/state/L-BFGS, on Other and Snap
A4  no-free-lunch histogram: 200 random-network initializations per start, rollout only
B5  global: all four rules x {greedy, state_lbfgs} x {Other, Snap, Same}
B7  Snap margin ablation (--kappa-min; invalid: the margin is set by the start's twist mode)
A3b query ablation on Other: --loss-only, both refiners, all four rules
F4  refinement fixes (--freeze-rule last_change, greedy --enforce-workspace) on the existing roadmaps
F5  rrt_aware / kpiece_aware rebuilt selecting by peg sides (--select-desc sides), refined with the fixes
W   main-table runs with the workspace enforced and the fold margin recorded (tag _wsr)
G   freeze at the last peg-side change, reject mode, queries descriptor_first / sides_first / loss_only

A job is skipped when its result is complete, so ``run`` resumes a stopped batch.  Several
supervisors may run at once on disjoint phases.  Every job's log is in D/logs/<key>.log.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "runs/exp4_G/prepared"
PY = sys.executable
TRAIN = [PY, str(ROOT / "scripts/train_shape.py")]
GLOBAL = [PY, str(ROOT / "scripts/train_global.py")]
SCENES = {"Same": ("S1", "pegs"), "Other": ("S2", "weave"), "Snap": ("S2", "weave")}
SEEDS = range(5)
A3_RULES = ("rrt_blind", "kpiece_aware")
RULES = ("rrt_blind", "rrt_aware", "kpiece_blind", "kpiece_aware")
#: greedy step cap (normalized; train_shape greedy --cap): the config's greedy.step_cap
GREEDY_CAP = 0.005
#: no-free-lunch: random initializations per start, per job
NFL_N, NFL_CHUNK = 200, 20


@dataclass(frozen=True)
class Job:
    key: str
    phase: str
    command: tuple = field(compare=False, hash=False)
    result: str = ""
    kind: str = "run"                   # run | greedy | check | file
    deps: tuple = ()
    priority: int = 0


def config(base, scene):
    return str(base / "config" / f"task_{scene}.yaml")


def plan(base):
    jobs = []
    for scene, (T, start) in SCENES.items():
        out = base / scene
        common = ["--config", config(base, scene), "--out", str(out), "--target", T]
        for s in SEEDS:
            jobs.append(Job(f"A1_{scene}_state_lbfgs_s{s}", "A1", tuple(
                TRAIN + ["train", "--batch-output"] + common + ["--seed", str(s), "--param", "rates",
                                                             "--grad-method", "state", "--optimizer", "lbfgs",
                                                             "--track-branch"]),
                str(out / f"{T}_rates_state_lbfgs_s{s}.json"), priority=30))
            jobs.append(Job(f"A1_{scene}_greedy_s{s}", "A1", tuple(
                TRAIN + ["greedy"] + common + ["--init-U", str(out / "inits" / f"{T}_s{s}.npz"), "--seed", str(s),
                                               "--cap", str(GREEDY_CAP)]),
                str(out / f"{T}_greedy_state_greedy_s{s}.json"), kind="greedy", priority=29))
            jobs.append(Job(f"A1_{scene}_aimed20_s{s}", "A1", tuple(
                TRAIN + ["train", "--batch-output"] + common + ["--seed", str(s), "--param", "endpose",
                                                             "--window", "20", "--aim", "--grad-method", "state",
                                                             "--optimizer", "none", "--track-branch"]),
                str(out / f"{T}_endpose20aimed_state_none_s{s}.json"), priority=28))
        jobs.append(Job(f"A2_{scene}_check_rates_s0", "A2", tuple(
            TRAIN + ["check"] + common + ["--seed", "0", "--param", "rates", "--dirs", "4",
                                          "--checks-out", str(base / "checks" / scene)]),
            str(base / "checks" / scene / f"check_{T}_rates_s0.json"), kind="check", priority=25))
    for start, scene in (("weave", "Other"), ("pegs", "Same")):
        for a in range(0, NFL_N, NFL_CHUNK):
            seeds = [str(s) for s in range(a, a + NFL_CHUNK)]
            jobs.append(Job(f"A4_nfl_{start}_{a:03d}", "A4", tuple(
                [PY, str(ROOT / "scripts/exp4_G/nfl_random.py"), "--config", config(base, scene),
                 "--out", str(base / "nfl"), "--scene", start, "--seeds", *seeds]),
                str(base / "nfl" / f"nfl_{start}_{a:03d}-{a + NFL_CHUNK - 1:03d}.json"), kind="file",
                priority=20 if start == "weave" else 5))

    def roadmap(start, scene, rule, s, phase, prio, variant=""):
        key = f"build_{start}_{rule}{variant}_s{s}"
        extra = ["--select-desc", "sides"] if variant == "_sides" else []
        return Job(key, phase, tuple(GLOBAL + ["build", "--config", config(base, scene), "--out", str(out_rm),
                                               "--rule", rule, "--seed", str(s), "--start", start, *extra]),
                   str(out_rm / f"roadmap_{start}_{rule}{variant}_s{s}.json"), kind="file", priority=prio)

    def refine(scene, rule, refiner, s, phase, prio, extra=(), tag="", variant=""):
        T, start = SCENES[scene]
        return Job(f"{phase}_{scene}_{rule}_{refiner}{tag}_s{s}", phase, tuple(
            GLOBAL + ["refine", "--config", config(base, scene), "--out", str(base / scene), "--target", T,
                      "--scene", scene, "--roadmap", str(out_rm / f"roadmap_{start}_{rule}{variant}_s{s}.pkl"),
                      "--rule", rule, "--refiner", refiner, "--seed", str(s), *extra] + (["--tag", tag] if tag else [])),
            str(base / scene / "global" / f"{T}_{rule}_{refiner}{tag}_s{s}.json"), kind="file",
            deps=(f"build_{start}_{rule}{variant}_s{s}",), priority=prio)

    out_rm = base / "roadmaps"
    built = set()
    for phase, scenes, rules, refiners, prio in (("A3", ("Other", "Snap"), A3_RULES, ("state_lbfgs",), 27),
                                                 ("B5", ("Other", "Snap", "Same"), RULES, ("greedy", "state_lbfgs"), 10)):
        for scene in scenes:
            T, start = SCENES[scene]
            for rule in rules:
                for s in SEEDS:
                    if (start, rule, s) not in built:
                        built.add((start, rule, s))
                        jobs.append(roadmap(start, scene, rule, s, phase, prio + 1))
                    for refiner in refiners:
                        j = refine(scene, rule, refiner, s, phase, prio)
                        if not any(x.key.split("_", 1)[1] == j.key.split("_", 1)[1] for x in jobs):
                            jobs.append(j)
    for s in SEEDS:
        jobs.append(refine("Snap", "kpiece_aware", "state_lbfgs", s, "B7", 8,
                           extra=("--kappa-min", "auto"), tag="_kmin"))
    # A3b: query ablation on Other, the refinement as in A3/B5 (whose Other runs are the
    # target-sides-first arm): candidates ranked by loss alone
    for rule in RULES:
        for refiner in ("state_lbfgs", "greedy"):
            for s in SEEDS:
                jobs.append(refine("Other", rule, refiner, s, "A3b", 26, extra=("--loss-only",), tag="_loss"))
    # F4: refinement fixes (freeze at the replay's last descriptor change; greedy inside the
    # workspace) on the existing roadmaps; F5: the aware rules rebuilt selecting by peg sides
    fix = ("--freeze-rule", "last_change", "--enforce-workspace")
    for rule, variant, phase in (("rrt_blind", "", "F4"), ("kpiece_blind", "", "F4"), ("kpiece_aware", "", "F4"),
                                 ("rrt_aware", "_sides", "F5"), ("kpiece_aware", "_sides", "F5")):
        prio = 24 if phase == "F4" else 23
        if variant:
            for s in SEEDS:
                jobs.append(roadmap("weave", "Other", rule, s, phase, 30, variant=variant))
        for s in SEEDS:
            for refiner in ("state_lbfgs", "greedy"):
                jobs.append(refine("Other", rule, refiner, s, phase, prio, extra=fix, tag=f"{variant}_fix",
                                   variant=variant))
                jobs.append(refine("Other", rule, refiner, s, phase, prio, extra=fix + ("--loss-only",),
                                   tag=f"{variant}_loss_fix", variant=variant))
            jobs.append(refine("Snap", rule, "state_lbfgs", s, phase, prio, extra=fix, tag=f"{variant}_fix",
                               variant=variant))
    # W: the main-table runs again with the workspace enforced (L-BFGS --workspace reject, greedy
    # --enforce-workspace; both with the box widened to the start pose and the initialization,
    # --workspace-hull) and the fold margin recorded (--margin-schur); tag _wsr
    hull = ("--workspace-hull", "--margin-schur")
    for scene, (T, start) in SCENES.items():
        out = base / scene
        common = ["--config", config(base, scene), "--out", str(out), "--target", T]
        for s in SEEDS:
            jobs.append(Job(f"W_{scene}_state_lbfgs_s{s}", "W", tuple(
                TRAIN + ["train", "--batch-output"] + common + ["--seed", str(s), "--param", "rates",
                                                             "--grad-method", "state", "--optimizer", "lbfgs",
                                                             "--track-branch", "--workspace", "reject", *hull,
                                                             "--tag", "_wsr"]),
                str(out / f"{T}_rates_state_lbfgs_wsr_s{s}.json"), priority=15))
            jobs.append(Job(f"W_{scene}_greedy_s{s}", "W", tuple(
                TRAIN + ["greedy"] + common + ["--init-U", str(out / "inits" / f"{T}_s{s}.npz"), "--seed", str(s),
                                               "--cap", str(GREEDY_CAP), "--enforce-workspace", *hull,
                                               "--tag", "_wsr"]),
                str(out / f"{T}_greedy_state_greedy_wsr_s{s}.json"), kind="greedy", priority=15))
    wsr = fix + ("--lbfgs-workspace", "reject") + hull
    for rule in ("rrt_blind", "kpiece_blind"):
        for s in SEEDS:
            for refiner in ("state_lbfgs", "greedy"):
                jobs.append(refine("Other", rule, refiner, s, "W", 14, extra=wsr, tag="_fix_wsr"))
                jobs.append(refine("Other", rule, refiner, s, "W", 14, extra=wsr + ("--loss-only",),
                                   tag="_loss_fix_wsr"))
    # G: freeze at the last change of the peg sides, workspace enforced (reject, per-scene box) and
    # the fold margin logged; rrt_blind (full) and rrt_aware (sides roadmaps); three query modes
    g = ("--freeze-rule", "last_change_sides", "--enforce-workspace", "--lbfgs-workspace", "reject") + hull
    for rule, variant in (("rrt_blind", ""), ("rrt_aware", "_sides")):
        for s in SEEDS:
            for refiner in ("state_lbfgs", "greedy"):
                for q, short in (("descriptor_first", "df"), ("sides_first", "sf"), ("loss_only", "lo")):
                    jobs.append(refine("Other", rule, refiner, s, "G", 13, extra=g + ("--query", q),
                                       tag=f"{variant}_G_{short}", variant=variant))
    return sorted(jobs, key=lambda j: -j.priority)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def complete(job):
    r = read_json(job.result)
    if job.kind == "check":
        return isinstance(r.get("dirs"), list) and len(r["dirs"]) >= 1 and bool(r.get("repro"))
    if job.kind == "file":
        return bool(r)
    return r.get("status") == "done" and Path(job.result).with_suffix(".npz").is_file()


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def prepare(base):
    if base.exists():
        raise SystemExit(f"{base} exists")
    (base / "config").mkdir(parents=True)
    for f in (PREPARED / "config").iterdir():
        shutil.copy2(f, base / "config" / f.name)
    for scene in SCENES:
        shutil.copytree(PREPARED / scene, base / scene)
    for d in ("logs", "checks", "roadmaps", "nfl", "paper_data"):
        (base / d).mkdir()
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "src", "scripts"], cwd=ROOT, text=True))
    (base / "batch.json").write_text(json.dumps({"created": now(), "commit": commit, "dirty": dirty,
                                                 "python": PY, "prepared": str(PREPARED.relative_to(ROOT))}, indent=1))
    print(base)


def run(base, jobs, workers):
    logs = base / "logs"
    (logs / "jobs").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    every = {j.key: j for j in plan(base)}
    done = {k for k, j in every.items() if complete(j)}
    queue = [j for j in jobs if j.key not in done]

    def dep_ok(d):                         # a dependency of another phase may finish meanwhile
        if d not in done and d in every and complete(every[d]):
            done.add(d)
        return d in done or d not in every
    active, stopping = {}, [False]

    def stop(*_):
        stopping[0] = True
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    def note(msg):
        line = f"{now()} {msg}"
        print(line, flush=True)
        with (logs / "master.log").open("a") as f:
            f.write(line + "\n")

    note(f"supervisor {os.getpid()} start: {len(queue)} queued, {len(jobs) - len(queue)} complete, workers {workers}")
    failed = set()
    while (queue or active) and not (stopping[0] and not active):
        for j, (proc, fh) in list(active.items()):
            if proc.poll() is None:
                if stopping[0]:
                    proc.send_signal(signal.SIGINT)
                continue
            fh.close()
            del active[j]
            ok = complete(j)
            (done if ok else failed).add(j.key)
            (logs / "jobs" / f"{j.key}.json").write_text(json.dumps({"state": "completed" if ok else "failed",
                                                                     "exit": proc.returncode, "end": now()}))
            note(f"{j.key} {'done' if ok else 'FAILED'} (exit {proc.returncode})")
        while not stopping[0] and len(active) < workers:
            ready = [j for j in queue if all(dep_ok(d) for d in j.deps) and not any(d in failed for d in j.deps)]
            blocked = [j for j in queue if any(d in failed for d in j.deps)]
            for j in blocked:
                queue.remove(j)
                failed.add(j.key)
                note(f"{j.key} skipped (a dependency failed)")
            if not ready:
                break
            j = ready[0]
            queue.remove(j)
            fh = (logs / f"{j.key}.log").open("a")
            proc = subprocess.Popen(list(j.command), cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            active[j] = (proc, fh)
            (logs / "jobs" / f"{j.key}.json").write_text(json.dumps({"state": "running", "pid": proc.pid,
                                                                     "start": now()}))
            note(f"{j.key} start pid {proc.pid}")
        if not active and queue and not any(all(dep_ok(d) for d in j.deps) for j in queue):
            time.sleep(30.0)               # waiting for another supervisor's jobs
        time.sleep(1.0)
    note(f"supervisor {os.getpid()} end: {len(done)} complete, {len(failed)} failed, {len(queue)} left")


def status(base, jobs):
    by = {}
    for j in jobs:
        st = "complete" if complete(j) else read_json(base / "logs" / "jobs" / f"{j.key}.json").get("state", "pending")
        by.setdefault((j.phase, st), []).append(j.key)
    for (phase, st), keys in sorted(by.items()):
        print(f"{phase} {st}: {len(keys)}" + (f"  {keys[:6]}" if st in ("failed", "running") else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("prepare", "plan", "run", "status"))
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--phases", nargs="+", default=None)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    base = a.directory.resolve()
    if a.action == "prepare":
        return prepare(base)
    jobs = [j for j in plan(base) if a.phases is None or j.phase in a.phases]
    if a.action == "plan":
        for j in jobs:
            print(f"{j.key}\t{'done' if complete(j) else '-'}\t{' '.join(j.command[1:])[:220]}")
        print(f"{len(jobs)} jobs")
    elif a.action == "status":
        status(base, jobs)
    else:
        run(base, jobs, a.workers)


if __name__ == "__main__":
    main()
