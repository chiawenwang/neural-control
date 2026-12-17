"""Plan, supervise and summarize the planar 30 cm path scenes P1 / P2 (configs/task_path_P*_planar30.yaml).

    python scripts/exp2_P/planar30_batch.py prepare    --directory DIR [--scenes P1 P2] [--check | --trial]
    python scripts/exp2_P/planar30_batch.py plan|status|run|summary --directory DIR [--workers 6]
    python scripts/exp2_P/planar30_batch.py init-check --directory DIR [--scenes P1 P2]
    python scripts/exp2_P/planar30_batch.py merge --directory NEW --from DIR_P1 DIR_P2

Jobs per scene (train_path.py / planar30.py; ``ours`` = state gradient, L-BFGS, network with the
angle rates x10, train.rate_scale):
  P1     targets (designed motion: the tracker with the pegs); free (the tracker on the same target
         without the pegs, and that plan replayed with them); greedy (x, z, phi, cap 0.01, collision
         layer rejected); ours from hold (the gripper at u0), seeds 0-2.
  P1n61  P1 with nv = 61 (config written by prepare): targets, free (the no-peg plan replayed) and
         greedy, to compare snaps and slips (newton.slip_*) with nv = 31: a slip that is the
         polygonal rod hopping a vertex gets fewer and smaller, an out-of-plane instability does not.
  P2     targets (designed motion build: ffb, the reachability proof only); greedy; ours from the
         thread initialization (the target's init_polyline: the gap threaded in the first half of
         lambda, then held), seeds 0-2; on seed 0 the buffer penalty off, and ours from hold.
``--check`` (prepare): only P1 targets / free / greedy / ours hold s0, P1n61 targets / free / greedy,
P2 targets / ours thread s0, with the full rollout budget -- a validation batch.

``--paper`` (prepare): experiment 2 of the paper (scripts/exp2_P/exp2_batch.py: its methods, seeds,
H1 and protocol) on these scenes, to replace the P1 / P2 data of the paper.  Per scene, from the
scene's initialization (P1 hold, P2 thread): the 7 methods of exp2_batch.METHODS -- ours (network,
state gradient, L-BFGS), proxy L-BFGS, proxy Adam, state Adam, direct rates, end pose tuned over 20
and 60 steps -- the network ones on seeds 0-4, the deterministic ones (direct rates, end pose: the
initialization and the parameterization have no randomness) once; H1 on seeds 0-4 at the
initialization and at ours' trained motion of the seed (at P1's hold initialization the rod never
touches a peg and the proxy is exact, so H1 there says nothing); greedy, the targets, P1's no-peg
plan and its replay, P1 at nv = 61, P2's ablations on seed 0 (buffer penalty off, hold
initialization).  The protocol of exp2_batch.PROTOCOL is written into the batch's configs:
250 rollouts, 20 infeasible trials, Adam lr 3e-5 (PAPER_PROTOCOL).
Every job but targets waits for its scene's targets.  The supervisor keeps up to --workers jobs
running, skips completed ones (a second ``run`` resumes), stops cleanly on SIGINT/SIGTERM and at
the end writes summary.md / summary.json and figures/ (one x-z figure per scene, TRO style).

``init-check``: prepares DIR if needed, builds the targets and evaluates the initializations
of ours as training starts from them (the network fitted to the commands): P1 hold, P2 thread
and hold, with the requirements of the thread initialization; writes init_check.md / .json and
figures/init_check_<scene>.{pdf,svg,png}.  Nothing is trained.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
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

ROOT = Path(__file__).resolve().parents[2]          # scripts/exp2_P/ -> repository root
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "exp2_P")]
BASE = ROOT / "runs" / "exp2_P" / "planar30"
CONTROL = BASE / "logs"
TRAIN = [sys.executable, str(ROOT / "scripts" / "train_path.py")]
PLANAR = [sys.executable, str(ROOT / "scripts" / "exp2_P" / "planar30.py")]
CONFIGS = {"P1": "task_path_P1_planar30.yaml", "P2": "task_path_P2_planar30.yaml",
           "P1n61": "task_path_P1n61_planar30.yaml"}
SCENES = ("P1", "P2")                       # selectable; P1n61 comes with P1
EXTRA = {"P1": ("P1n61",)}
TARGET = {"P1n61": "P1"}                    # the target name inside the scene's config
NV_FINE = 61
CHECK_JOBS = ["P1_targets", "P1_free", "P1_greedy", "P1_hold_s0", "P1n61_targets", "P1n61_free", "P1n61_greedy",
              "P2_targets", "P2_thread_s0"]
SEEDS = range(3)
GREEDY_CAP = 0.01
ANGLE_TOL = 1.0e-3                          # [rad] the gripper's |theta|, |yaw| in the plane check
#: --paper: experiment 2 of the paper on these scenes (exp2_batch.METHODS / PROTOCOL / SEEDS)
PAPER_SEEDS = range(5)
PAPER_PROTOCOL = {"max_rollouts": 250, "max_failures": 20, "adam_lr": 3.0e-5}
PAPER_INIT = {"P1": "hold", "P2": "polyline"}
#: method -> (train_path.py train flags, result label, stochastic: seeds 0-4, else seed 0 only)
PAPER_METHODS = {
    "state_lbfgs": (["--param", "net", "--grad-method", "state", "--optimizer", "lbfgs"], "net_state_lbfgs", True),
    "proxy_lbfgs": (["--param", "net", "--grad-method", "proxy", "--grad-impl", "reverse", "--optimizer", "lbfgs"],
                    "net_proxy_lbfgs", True),
    "proxy_adam": (["--param", "net", "--grad-method", "proxy", "--grad-impl", "reverse", "--optimizer", "adam"],
                   "net_proxy_adam", True),
    "state_adam": (["--param", "net", "--grad-method", "state", "--optimizer", "adam"], "net_state_adam", True),
    "rates": (["--param", "rates", "--grad-method", "state", "--optimizer", "lbfgs"], "rates_state_lbfgs", False),
    "tuned20": (["--param", "endpose", "--window", "20", "--grad-method", "state", "--optimizer", "lbfgs"],
                "endpose20_state_lbfgs", False),
    "tuned60": (["--param", "endpose", "--window", "60", "--grad-method", "state", "--optimizer", "lbfgs"],
                "endpose60_state_lbfgs", False),
}
#: --paper ablations of ours on seed 0: method -> (scene, --init, extra flags, tag)
PAPER_ABLATIONS = {"nonear": ("P2", "polyline", ["--no-near-penalty"], "_nonear"),
                   "hold": ("P2", "hold", [], "_hold")}
PAPER_LABELS = {"state_lbfgs": "ours (state, L-BFGS)", "proxy_lbfgs": "proxy, L-BFGS", "proxy_adam": "proxy, Adam",
                "state_adam": "state, Adam", "rates": "direct rates", "tuned20": "end pose, 20 steps",
                "tuned60": "end pose, 60 steps", "nonear": "ours, no buffer penalty", "hold": "ours, hold init"}
METHOD_ORDER = (*PAPER_METHODS, "nonear", "hold", "greedy")
COLORS = dict(zip(METHOD_ORDER, ("#0b5394", "#6fa8dc", "#e69138", "#b45f06", "#6aa84f", "#a64d79", "#741b47",
                                 "#999999", "#cccccc", "#444444")))
#: ours per scene: variant -> (train --init, extra flags, seeds)
VARIANTS = {
    "P1": {"hold": ("hold", [], SEEDS)},
    "P2": {"thread": ("polyline", [], SEEDS),
           "thread_nonear": ("polyline", ["--no-near-penalty"], (0,)),
           "hold": ("hold", [], (0,))},
    "P1n61": {},
}
LABELS = {"hold": "ours, hold init", "thread": "ours, thread init",
          "thread_nonear": "ours, thread init, no buffer penalty"}
#: requirements of the P2 thread initialization (init-check)
THREAD_MIN_RMS, THREAD_MIN_MAX, MAX_STRETCH = 0.015, 0.030, 0.005
#: the regression numbers of the designed motions and greedy under the slip rule (docs/planar30)
REFERENCE = ("P1 greedy 0.92 / 4.5 mm (15 held, 42 trial snaps rejected); no-peg plan replayed 3.4 / 8.2 mm, "
             "2 snaps (the second was a slip before the plane condition), rod max |y| 6.9 mm; P2 ffb 0.018 / 0.095 mm; P2 greedy 39.8 / 65.7 mm "
             "(141 held, 370 trials rejected by the collision layer)")


@dataclass(frozen=True)
class Job:
    scene: str
    method: str
    seed: int
    command: list = field(compare=False, hash=False)
    result: Path = field(compare=False)
    priority: int = field(compare=False)
    after: tuple = field(default=(), compare=False)

    @property
    def key(self):
        return f"{self.scene}_{self.method}_s{self.seed}" if self.seed is not None else f"{self.scene}_{self.method}"

    @property
    def log(self):
        return CONTROL / f"planar30_{self.key}.log"

    @property
    def status(self):
        return CONTROL / "jobs" / f"{self.key}.json"


def config_path(scene):
    return BASE / "config" / CONFIGS[scene]


@dataclass(frozen=True)
class Run:
    """One training run of a scene: its job method, seed, train_path.py flags, result stem, label."""
    method: str
    seed: int
    flags: tuple
    stem: str
    label: str


def training_runs(scene):
    """The training runs of ``scene`` in this batch's mode (``--paper``: PAPER_*; else VARIANTS)."""
    target = TARGET.get(scene, scene)
    runs = []
    if batch_mode() == "paper":
        if scene not in PAPER_INIT:
            return []
        for method, (flags, label, stochastic) in PAPER_METHODS.items():
            for seed in (PAPER_SEEDS if stochastic else (0,)):
                runs.append(Run(method, seed, ("--init", PAPER_INIT[scene], *flags), f"{target}_{label}_s{seed}",
                                f"{PAPER_LABELS[method]}, s{seed}"))
        for method, (sc, init, extra, tag) in PAPER_ABLATIONS.items():
            if sc == scene:
                runs.append(Run(method, 0, ("--init", init, *PAPER_METHODS["state_lbfgs"][0], *extra, "--tag", tag),
                                f"{target}_net_state_lbfgs{tag}_s0", f"{PAPER_LABELS[method]}, s0"))
        return runs
    for variant, (init, flags, seeds) in VARIANTS[scene].items():
        for seed in seeds:
            runs.append(Run(variant, seed, ("--init", init, "--param", "net", "--grad-method", "state",
                                            "--optimizer", "lbfgs", *flags, "--tag", f"_{variant}"),
                            f"{target}_net_state_lbfgs_{variant}_s{seed}", f"{LABELS[variant]}, s{seed}"))
    return runs


def scene_jobs(scene):
    out = BASE / scene
    target = TARGET.get(scene, scene)
    args = ["--config", str(config_path(scene)), "--out", str(out), "--target", target]
    targets = Job(scene, "targets", None, TRAIN + ["targets"] + args[:4], out / "targets" / f"{target}.json", 100)
    after = (targets.key,)
    jobs = [targets,
            Job(scene, "greedy", None, TRAIN + ["greedy", "--no-gif", "--cap", str(GREEDY_CAP)] + args,
                out / f"{target}_greedy_state_greedy_s0.json", 5 + 10 * (scene in EXTRA.get("P1", ())), after)]
    if target == "P1":
        jobs.append(Job(scene, "free", None, PLANAR + ["free"] + args, out / f"{target}_replay.json", 50, after))
    for r in training_runs(scene):
        first = r.method in ("state_lbfgs", "hold", "thread")      # ours first: H1 at its motion waits for it
        jobs.append(Job(scene, r.method, r.seed,
                        TRAIN + ["train", "--batch-output", "--seed", str(r.seed), *r.flags] + args,
                        out / f"{r.stem}.json", 20 - r.seed + 5 * (scene == "P2") + 10 * first, after))
    if batch_mode() == "paper" and scene in PAPER_INIT:          # H1 (exp2_batch): at the init and at ours' motion
        checks = BASE / "checks" / scene
        for seed in PAPER_SEEDS:
            h1 = TRAIN + ["check", "--seed", str(seed), "--init", PAPER_INIT[scene], "--dirs", "4",
                          "--checks-out", str(checks)] + args
            ours = out / f"{target}_{PAPER_METHODS['state_lbfgs'][1]}_s{seed}.npz"
            jobs += [Job(scene, "H1", seed, h1, checks / f"check_{target}_net_s{seed}.json", 2, after),
                     Job(scene, "H1final", seed, h1 + ["--xi-from", str(ours)],
                         checks / f"check_{target}_net_s{seed}_final.json", 1,
                         after + (f"{scene}_state_lbfgs_s{seed}",))]
    return jobs


def all_scenes(scenes):
    """The selected scenes and the ones that come with them (EXTRA)."""
    return [x for s in scenes for x in (s, *EXTRA.get(s, ()))]


def plan(scenes=SCENES):
    jobs = [j for s in all_scenes(scenes) for j in scene_jobs(s)]
    subset = read_json(BASE / "subset.json")
    if subset:
        extra = subset.get("extra", [])
        jobs = [replace(j, command=j.command + (extra if j.method not in ("targets", "free", "greedy") else []))
                for j in jobs if j.key in subset["jobs"]]
    return sorted(jobs, key=lambda j: -j.priority)


def batch_mode():
    return read_json(BASE / "scenes.json").get("mode") or read_json(BASE / "subset.json").get("mode", "full")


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
    if not r:
        return False
    if job.method == "targets":
        return job.result.with_suffix(".npz").is_file()
    if job.method == "free":
        return job.result.with_suffix(".npz").is_file()
    if job.method in ("H1", "H1final"):
        return bool(r.get("repro")) and isinstance(r.get("dirs"), list)
    if r.get("status") != "done":
        return False
    try:
        with ZipFile(job.result.with_suffix(".npz")) as z:
            if "q_traj.npy" not in z.namelist():
                return False
        if job.method != "greedy" and job.result.with_suffix(".jsonl").stat().st_size == 0:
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
        return any(Path(x.decode(errors="replace")).name == "planar30_batch.py" for x in command)
    except OSError:
        return False


def clock(value):
    m, s = divmod(int(value), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def seconds(begin, end=None):
    if not begin:
        return 0
    stamp = datetime.fromisoformat(end) if end else datetime.now().astimezone()
    return max(0, (stamp - datetime.fromisoformat(begin)).total_seconds())


def show_status(jobs):
    from statistics import mean
    counts = dict(completed=0, running=0, stopped=0, failed=0, skipped=0, pending=0)
    alive = supervisor_alive()
    sup = read_json(CONTROL / "supervisor.json")
    failures, active, durations, done = [], [], [], []
    for j in jobs:
        prev = read_json(j.status)
        if complete(j):
            counts["completed"] += 1
            if prev.get("start") and prev.get("end"):
                durations.append(seconds(prev["start"], prev["end"]))
            done.append(j)
        elif prev.get("state") == "running" and alive:
            counts["running"] += 1
            active.append((j, prev))
        elif prev.get("state") == "budget":
            counts["stopped"] += 1
        elif prev.get("state") == "skipped":
            counts["skipped"] += 1
        elif prev.get("state") in ("failed", "running"):
            counts["failed"] += 1
            failures.append(j)
        else:
            counts["pending"] += 1
    workers = max(1, int(sup.get("workers", 6)))
    left = counts["pending"] + counts["running"] + counts["stopped"]
    eta = "—" if left and not durations else clock(mean(durations) * left / workers if left else 0)
    print(f"{BASE} ({batch_mode()} batch)\nsupervisor {'running' if alive else 'not running'}  "
          + "  ".join(f"{k}={v}" for k, v in counts.items())
          + f"  elapsed={clock(seconds(sup.get('start')) if alive else 0)}  remaining≈{eta}")
    if active:
        print("\nRunning: job elapsed rollouts best-RMS(mm) infeasible")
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
        loss = [v["rms"] * 1000 for v in trials if v.get("ok") and v.get("rms") is not None]
        progress = (f"{trials[-1]['rollouts']} {min(loss):.3f} {sum(not v['ok'] for v in trials)}" if loss
                    else "— — —")
        print(f"  {j.key:28} {clock(seconds(prev.get('start')))} {progress}")
    if done:
        print("\nCompleted: job  final RMS / max (mm)")
    for j in done:
        r = read_json(j.result)
        if j.method == "targets":
            print(f"  {j.key:28} designed {r.get('designed_rms_vs_ref', float('nan')) * 1e3:.3f} mm, "
                  f"criteria {'ok' if r.get('criteria_ok') else 'NOT met'}")
        elif j.method == "free":
            print(f"  {j.key:28} replay {r.get('rms', float('nan')) * 1e3:.2f} / {r.get('max', float('nan')) * 1e3:.2f}")
        elif j.method in ("H1", "H1final"):
            print(f"  {j.key:28} H1 rel. err median: state {r.get('state_relerr_median', float('nan')):.1e}, "
                  f"proxy {r.get('proxy_relerr_median', float('nan')):.1e}")
        else:
            rms, mx = r.get("final_rms"), r.get("final_max_err")
            print(f"  {j.key:28} " + (f"{rms * 1e3:.3f} / {mx * 1e3:.3f}" if rms is not None else "—")
                  + (f"  (init {r['init_rms'] * 1e3:.1f} mm)" if r.get("init_rms") else ""))
    for j in failures:
        print(f"FAILED {j.key}  {j.log}")


def run(jobs, workers, hours):
    CONTROL.mkdir(parents=True, exist_ok=True)
    (CONTROL / "jobs").mkdir(exist_ok=True)
    with (CONTROL / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A planar30 supervisor is already running on this batch")
        batch_start = read_json(CONTROL / "supervisor.json").get("start") or now()
        write_json(CONTROL / "supervisor.json", {"pid": os.getpid(), "start": batch_start, "workers": workers})
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        deadline = time.monotonic() + hours * 3600
        active, queue = {}, [j for j in jobs if not complete(j)]
        done = {j.key for j in jobs if complete(j)}
        failed = set()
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
                del active[j]
                state = "completed" if complete(j) else ("budget" if stop_at is not None else "failed")
                if state == "completed":
                    done.add(j.key)
                elif state == "failed":
                    failed.add(j.key)
                snapshot(j, state, start=started, end=now(), exit_code=code)
                record(f"{j.key} end state={state} exit={code}")
            # a job whose dependency failed cannot run
            for j in [j for j in queue if any(a in failed for a in j.after)]:
                queue.remove(j)
                failed.add(j.key)
                snapshot(j, "skipped", end=now(), reason=f"dependency failed: {[a for a in j.after if a in failed]}")
                record(f"{j.key} skipped (dependency failed)")
            if stop_at is not None:
                if not active:
                    break
            else:
                while len(active) < workers and t < deadline - 120:
                    idx = next((i for i, j in enumerate(queue) if all(a in done for a in j.after)), None)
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
                        failed.add(j.key)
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
                summarize(jobs)
                record(f"summary written: {BASE / 'summary.md'}")
            except Exception as exc:  # the runs are saved; the summary can be redone with `summary`
                record(f"summary failed: {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------- summary

def _mm(v, nd=2):
    return "—" if v is None else f"{v * 1e3:.{nd}f}"


def _row(label, m, js=None, wall=None):
    """One row of the summary: ``m`` from planar30.measure, ``js`` the run's json (init, time)."""
    js = js or {}
    keys = ("rms", "max", "ok", "snaps", "contact", "final_force", "max_out_of_plane", "max_stretch",
            "max_bend_strain", "max_penetration", "slips", "max_slip_energy", "max_slip_mid_jump",
            "gripper_max_abs", "min_center_distance", "near_fraction", "loss_parts", "side_end",
            "loss_pen", "loss_stretch", "end_pose", "phi", "min_stiffness_eig", "min_stiffness_step", "loss_stab")
    return {"run": label, "init_rms": js.get("init_rms"), "init_max": js.get("init_max_err"),
            **{k: m.get(k) for k in keys},
            "stop": js.get("stop"), "solved": js.get("solved"), "trained": js.get("param") == "net",
            "robust": js.get("robust"), "admissible": js.get("admissible"),
            "updates": js.get("updates"), "rollouts": js.get("rollouts"), "failed_rollouts": js.get("failures"),
            "ws_projected": js.get("ws_projected_trials"), "ws_rejected": js.get("ws_rejected_trials"),
            "collision_rejected": js.get("collision_rejected_trials"),
            "clipped_steps": js.get("final_clipped_steps"),
            "held_steps": js.get("held_steps"), "rejected": js.get("rejected"),
            "snap_rejections": js.get("snap_rejections"),
            "time": js.get("train_time", wall)}


def _table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def _md_table(rows, npeg):
    """Tracking, contact and the keepout layers."""
    pegs = "ABC"[:npeg]
    head = ["run", "init RMS / max (mm)", "RMS / max (mm)"] + [f"contact {p} (λ)" for p in pegs] + \
        [f"F end {'/'.join(pegs)} (N)", "snaps", f"gripper–{'/'.join(pegs)} center min (mm)", "in buffer",
         "L_near", "L_coll", "updates / rollouts / failed", "box: projected / rejected", "gripper collision rejected",
         "time (s)"]
    out = []
    for r in rows:
        cont = [("—" if c is None else f"{c[0]:.2f}–{c[1]:.2f}") for c in (r["contact"] or [None] * npeg)]
        cont += ["—"] * (npeg - len(cont))
        lp = r.get("loss_parts") or {}
        runs = f"{r['updates']} / {r['rollouts']} / {r['failed_rollouts']}" if r.get("trained") else "—"
        out.append([r["run"],
                    f"{_mm(r['init_rms'], 1)} / {_mm(r['init_max'], 1)}" if r["init_rms"] is not None else "—",
                    f"{_mm(r['rms'], 3)} / {_mm(r['max'], 3)}" + ("" if r["ok"] else " (failed)"),
                    *cont,
                    " / ".join(f"{f:.2f}" for f in r["final_force"]) if r["final_force"] else "—",
                    str(r["snaps"]),
                    " / ".join(f"{d * 1e3:.0f}" for d in r["min_center_distance"]) if r["min_center_distance"] else "—",
                    " / ".join(f"{f:.2f}" for f in r["near_fraction"]) if r["near_fraction"] else "—",
                    f"{lp['near']:.2e}" if "near" in lp else "—",
                    f"{lp['collision']:.2e}" if "collision" in lp else "—", runs,
                    f"{r['ws_projected']} / {r['ws_rejected']}" if r.get("ws_projected") is not None else "—",
                    "—" if r.get("collision_rejected") is None else str(r["collision_rejected"]),
                    "—" if r["time"] is None else f"{r['time']:.0f}"])
    return _table(head, out)


def _md_physics(rows, mgL):
    """Slips, penetration, stretch (and their soft penalties), bending and planarity
    (|y| <= PLANE_TOL: rod nodes and gripper)."""
    import planar30 as P30
    tol = P30.PLANE_TOL
    head = ["run", "slips", "slip max ΔE (J) [/ mgL]", "slip max mid jump (mm)", "max penetration (mm)",
            "max stretch (%)", "L_pen", "L_stretch", "min eig J_ff (step)", "L_stab", "max bend (%)",
            "rod max abs y (mm)",
            "gripper max abs y (mm)",
            "gripper max abs θ / yaw (rad)", f"gripper in plane (≤ {tol * 1e3:g} mm, {ANGLE_TOL:g} rad)"]
    loss = lambda v: "—" if v is None else f"{v:.2e}"  # noqa: E731
    out = []
    for r in rows:
        g = r.get("gripper_max_abs") or {}
        flat = g.get("y", 0.0) <= tol and max(g.get("theta", 0.0), g.get("yaw", 0.0)) <= ANGLE_TOL
        out.append([r["run"], str(r["slips"]),
                    f"{r['max_slip_energy']:.1e} [{r['max_slip_energy'] / mgL:.1e}]" if r["slips"] else "—",
                    _mm(r["max_slip_mid_jump"], 3) if r["slips"] else "—",
                    _mm(r["max_penetration"], 3), f"{r['max_stretch'] * 100:.3f}",
                    loss(r.get("loss_pen")), loss(r.get("loss_stretch")),
                    "—" if r.get("min_stiffness_step") is None
                    else f"{r['min_stiffness_eig']:.2g} ({r['min_stiffness_step']})", loss(r.get("loss_stab")),
                    f"{r['max_bend_strain'] * 100:.1f}",
                    f"{r['max_out_of_plane'] * 1e3:.1e}", f"{g.get('y', 0.0) * 1e3:.1e}",
                    f"{g.get('theta', 0.0):.1e} / {g.get('yaw', 0.0):.1e}", "yes" if flat else "NO"])
    return _table(head, out)


def workspace_box(cfg):
    from env_factory import workspace_bounds
    return workspace_bounds(cfg, 6)


def _md_gripper(rows, ws):
    """The gripper: its end pose, the range of phi against the box, and the final motion's clipped steps."""
    phi_lo, phi_hi = (ws[0][4], ws[1][4]) if ws is not None else (None, None)
    head = ["run", "end x / z (mm)", "end φ (rad)", "φ range (rad)",
            f"φ at the bound ({phi_hi:g})" if phi_hi is not None else "φ at the bound", "final clipped steps"]
    out = []
    for r in rows:
        e, ph = r.get("end_pose"), r.get("phi")
        if e is None:
            continue
        at = "—" if phi_hi is None or ph is None else ("yes" if ph[1] >= phi_hi - 1e-9 or ph[0] <= phi_lo + 1e-9 else "no")
        cs = r.get("clipped_steps")
        out.append([r["run"], f"{e[0] * 1e3:.1f} / {e[2] * 1e3:.1f}", f"{e[4]:.3f}",
                    "—" if ph is None else f"{ph[0]:.3f} – {ph[1]:.3f}", at,
                    "—" if cs is None else (", ".join(f"{k} {v}" for k, v in cs.items()) or "0")])
    return _table(head, out)


# ---------------------------------------------------------------- --paper: experiment 2's tables and figures

LEVELS_MM = (3, 1, .3, .1, .05)


def _trace(stem):
    """``(rollouts, RMS)`` of every admissible trial of a run, in order (exp2_report.recorded_errors)."""
    import numpy as np
    r = read_json(stem.with_suffix(".json"))
    log = r.get("evals") or {}
    rms = np.asarray(log.get("rms", []), dtype=float)
    ok = np.asarray(log.get("ok", []), dtype=bool) & np.isfinite(rms)
    return np.asarray(log.get("rollouts", []))[ok], rms[ok]


def _median(v, fmt="{:.3g}"):
    from statistics import median
    v = [x for x in v if x is not None]
    return fmt.format(median(v)) if v else "—"


def _md_methods(rows, scene):
    """Experiment 2's method table (exp2_report.markdown) with the planar30 checks."""
    head = ["method", "runs", "solved", "robust", "reached stop tolerance", "median RMS / max (mm)",
            "median rollouts", "snap rejections", "infeasible (simulated)", "gripper collision rejected",
            "smallest min eig J_ff", "gripper in plane"]
    out = []
    for method in METHOD_ORDER:
        rs = [r for r in rows if r.get("variant") == method]
        if not rs:
            continue
        tol = sum(" <= stop_rms " in (r.get("stop") or "") for r in rs)
        eig = [r.get("min_stiffness_eig") for r in rs if r.get("min_stiffness_eig") is not None]
        flat = sum((r.get("gripper_max_abs") or {}).get("y", 0) <= 1e-3
                   and max((r.get("gripper_max_abs") or {}).get(a, 0) for a in ("theta", "yaw")) <= ANGLE_TOL
                   for r in rs)
        name = PAPER_LABELS.get(method, method) + ("" if method == "greedy" or PAPER_METHODS.get(method, (0, 0, 1))[2]
                                                   else " (deterministic: 1 run)")
        out.append([name, str(len(rs)), str(sum(bool(r.get("solved")) for r in rs)),
                    "—" if method == "greedy" else str(sum(bool(r.get("robust")) for r in rs)),
                    "—" if method == "greedy" else str(tol),
                    f"{_median([1e3 * r['rms'] for r in rs])} / {_median([1e3 * r['max'] for r in rs])}",
                    _median([r.get("rollouts") for r in rs], "{:.0f}"),
                    str(sum(r.get("snap_rejections") or 0 for r in rs)),
                    str(sum(r.get("failed_rollouts") or 0 for r in rs)),
                    "—" if method == "greedy" else str(sum(r.get("collision_rejected") or 0 for r in rs)),
                    f"{min(eig):.2g}" if eig else "—", f"{flat}/{len(rs)}"])
    return _table(head, out)


def _md_hits(rows, scene):
    """Runs below each error line and the median rollouts to the first hit (exp2_report)."""
    import numpy as np
    head = ["method"] + [f"{lv:g} mm" for lv in LEVELS_MM]
    out = []
    for method in METHOD_ORDER:
        rs = [r for r in rows if r.get("variant") == method and r.get("stem")]
        if not rs:
            continue
        cells = []
        for lv in LEVELS_MM:
            hits = []
            for r in rs:
                x, y = _trace(BASE / scene / r["stem"])
                h = np.flatnonzero(y <= lv / 1000)
                if len(h):
                    hits.append(float(x[h[0]]))
            cells.append(f"{len(hits)}/{len(rs)} · {_median(hits, '{:.0f}')}")
        out.append([PAPER_LABELS.get(method, method)] + cells)
    return _table(head, out)


def _md_h1(scene):
    """H1: the state and proxy gradients against central differences, at the initialization and at ours' motion."""
    target = TARGET.get(scene, scene)
    head = ["seed", "at", "state median rel. err", "state max", "proxy median rel. err",
            "sign errors state / proxy", "proxy vs state per rate, before / after the first contact"]
    out = []
    for seed in PAPER_SEEDS:
        for at, suffix in (("init", ""), ("ours' motion", "_final")):
            r = read_json(BASE / "checks" / scene / f"check_{target}_net_s{seed}{suffix}.json")
            if not r:
                continue
            d = r.get("dirs", [])
            pr = r.get("per_rate") or {}
            f = lambda v: "—" if v is None else f"{v:.2g}"  # noqa: E731
            out.append([str(seed), at, f(r.get("state_relerr_median")), f(r.get("state_relerr_max")),
                        f(r.get("proxy_relerr_median")),
                        f"{sum(v['state'] * v['fd'] < 0 for v in d)} / {sum(v['proxy'] * v['fd'] < 0 for v in d)}",
                        f"{f(pr.get('median_before'))} / {f(pr.get('median_after'))} (step {pr.get('split_at')})"])
    return _table(head, out) if out else "(no H1 results)"


def paper_figures(scene, rows, budget):
    """Best RMS so far against rollouts (geometric mean over seeds, range shaded) and the final
    mid-node error along lambda (median over seeds), per method."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = np.arange(1, int(budget) + 11)
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    for method in METHOD_ORDER:
        rs = [r for r in rows if r.get("variant") == method]
        if not rs:
            continue
        if method == "greedy":
            ax.axhline(1e3 * rs[0]["rms"], color=COLORS[method], ls="--", lw=1, label="greedy (final)")
            continue
        data = []
        for r in rs:
            x, y = _trace(BASE / scene / r["stem"])
            if len(x):
                j = np.searchsorted(x, steps, side="right") - 1
                data.append(np.where(j >= 0, np.minimum.accumulate(1e3 * y)[np.maximum(j, 0)], np.nan))
        if not data:
            continue
        a = np.asarray(data)
        keep = np.any(np.isfinite(a), axis=0)
        a = a[:, keep]
        with np.errstate(all="ignore"):
            ax.plot(steps[keep], np.exp(np.nanmean(np.log(a), axis=0)), color=COLORS[method],
                    label=PAPER_LABELS.get(method, method))
            ax.fill_between(steps[keep], np.nanmin(a, axis=0), np.nanmax(a, axis=0), color=COLORS[method], alpha=.12)
    for lv in LEVELS_MM:
        ax.axhline(lv, color=".85", lw=.6, zorder=0)
    ax.set(title=f"{scene}: best tracking RMS so far", xlabel="rollouts", ylabel="RMS (mm)", xscale="log",
           yscale="log", xlim=(.9, steps[-1]))
    ax.legend(fontsize=7)
    fig.savefig(BASE / "figures" / f"{scene}_paper_convergence.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    for method in METHOD_ORDER:
        errs = [np.asarray(r["err"]) * 1e3 for r in rows if r.get("variant") == method and r.get("err")]
        if not errs:
            continue
        lam = np.arange(1, len(errs[0]) + 1) / len(errs[0])
        for e in errs:
            ax.plot(lam[:len(e)], e, color=COLORS[method], lw=.4, alpha=.3)
        n = min(len(e) for e in errs)
        ax.plot(lam[:n], np.median([e[:n] for e in errs], axis=0), color=COLORS[method], lw=1.5,
                label=PAPER_LABELS.get(method, method))
    ax.set(title=f"{scene}: final mid-node error (median over seeds; seeds thin)", xlabel="λ", ylabel="error (mm)",
           yscale="log")
    ax.legend(fontsize=7, ncol=3)
    fig.savefig(BASE / "figures" / f"{scene}_paper_error.png", dpi=150)
    plt.close(fig)


def mgl(cfg):
    import planar30 as P30
    return P30.rod_weight(cfg) * float(cfg.rod.rod_length)


def scene_rows(scene, jobs):
    """Measure every finished run of ``scene`` the same way: ``(rows, figure data, env, cp, cfg, ref)``."""
    import numpy as np
    import train_path as TP
    import planar30 as P30
    cfg = TP.experiment_config(config_path(scene))
    env, cp = TP.make_env(cfg)
    out = BASE / scene
    target = TARGET.get(scene, scene)
    tgt = out / "targets" / f"{target}.npz"
    if not tgt.is_file():
        return [], {}, env, cp, cfg, None
    z = np.load(tgt)
    ref = z["ref"]
    trec = read_json(tgt.with_suffix(".json"))
    rows, fig = [], {}
    by = {j.key: j for j in jobs if j.scene == scene}

    def wall(key):
        st = read_json(by[key].status) if key in by else {}
        return seconds(st["start"], st["end"]) if st.get("start") and st.get("end") else None
    if target == "P1":
        if (out / "P1_free.npz").is_file():
            env_free, cp_free = TP.make_env(cfg, pegs=False)
            m = P30.measure(cfg, env_free, cp_free, np.load(out / "P1_free.npz")["U"], ref, peg_env=env)
            rows.append(_row("same target without the pegs", m, wall=read_json(out / "P1_free.json").get("time")))
            m = P30.measure(cfg, env, cp, np.load(out / "P1_free.npz")["U"], ref)
            rows.append(dict(_row("no-peg plan replayed with the pegs", m), variant="replay"))
            fig["replay"] = m
    elif scene == "P2":
        m = P30.measure(cfg, env, cp, z["U_ref"], ref)
        rows.append(_row("ffb design (reachability only)", m, wall=(trec.get("tracker") or {}).get("time")))
        fig["ffb"] = m
    g = out / f"{target}_greedy_state_greedy_s0.npz"
    if g.is_file():
        js = read_json(g.with_suffix(".json"))
        m = P30.measure(cfg, env, cp, np.load(g)["U_final"], ref)
        rows.append(dict(_row(f"greedy (cap {GREEDY_CAP})", m, {k: v for k, v in js.items() if k != "init_rms"}),
                         variant="greedy"))
        fig["greedy"] = m
    for r in training_runs(scene):
        f = out / f"{r.stem}.npz"
        if not f.is_file():
            continue
        js = read_json(f.with_suffix(".json"))
        m = P30.measure(cfg, env, cp, np.load(f)["U_final"], ref)
        rows.append(dict(_row(r.label, m, js), variant=r.method, seed=r.seed, stem=r.stem,
                         err=m["arrays"]["err"].tolist()))
        if r.seed == 0 and r.method in ("hold", "thread", "state_lbfgs") and "ours" not in fig:
            fig["ours"] = m
            fig["ours_label"] = r.label
    return rows, fig, env, cp, cfg, ref


def _md_slip_compare(rows31, rows61, cfg):
    """P1 at nv = 31 and nv = 61: the snaps and slips of the no-peg plan
    replayed with the pegs (the run that slips), then of greedy."""
    mgL = mgl(cfg)
    head = ["P1 run", "nv", "RMS / max (mm)", "snaps", "slips", "slip max ΔE (J) [/ mgL]", "slip max mid jump (mm)",
            "rod max abs y (mm)", "held steps", "time (s)"]
    out = []
    for variant, label in (("replay", "no-peg plan replayed"), ("greedy", "greedy")):
        for nv, rows in ((31, rows31), (NV_FINE, rows61)):
            r = next((r for r in rows if r.get("variant") == variant), None)
            if r is None:
                out.append([label, str(nv)] + ["—"] * (len(head) - 2))
                continue
            out.append([label, str(nv), f"{_mm(r['rms'], 3)} / {_mm(r['max'], 3)}", str(r["snaps"]), str(r["slips"]),
                        f"{r['max_slip_energy']:.1e} [{r['max_slip_energy'] / mgL:.1e}]" if r["slips"] else "—",
                        _mm(r["max_slip_mid_jump"], 3) if r["slips"] else "—",
                        f"{r['max_out_of_plane'] * 1e3:.1e}",
                        "—" if r.get("held_steps") is None else str(r["held_steps"]),
                        "—" if r["time"] is None else f"{r['time']:.0f}"])
    return _table(head, out)


def summarize(jobs):
    scenes = [s for s in SCENES if any(j.scene == s for j in jobs)]
    (BASE / "figures").mkdir(exist_ok=True)
    import planar30 as P30
    import traj_opt as T
    md = [f"# Planar 30 cm path scenes: {BASE.name} ({batch_mode()} batch)", "",
          f"Batch {BASE}, written {now()}. Every run measured by rolling its commands out again with the pegs "
          f"(scripts/exp2_P/planar30.py measure): contact = normal force above 2 % of the rod's weight; "
          f"gripper–peg = smallest distance of the clamp-edge samples from the peg axis (buffer: < 2 r_p = 30 mm, "
          f"collision layer: < 16 mm); L_near / L_coll with the config's weights whether or not they were trained on; "
          f"time = training (or tracker) wall time. Snaps and slips under the config's newton.slip_* rule: a descent "
          f"is a snap only if its energy drop exceeds 1e-3 mgL or the mid node jumps by more than 0.5 mm; below "
          f"both it is a slip (accepted, counted); free nodes may leave the plane. Gripper in plane: the controlled "
          f"end within |y| ≤ {P30.PLANE_TOL * 1e3:g} mm and |θ|, |yaw| ≤ {ANGLE_TOL:g} rad at every step "
          f"(train.max_gripper_out_of_plane; any excursion fails); training moves it in x, z, φ only "
          f"(train.dofs), so it is 0 by construction. Rod max |y| is reported, not checked.", ""]
    if batch_mode() == "paper":
        pr = PAPER_PROTOCOL
        md += [f"Experiment 2 of the paper (scripts/exp2_P/exp2_batch.py) on the planar30 scenes: protocol "
               f"{pr['max_rollouts']} rollouts, {pr['max_failures']} infeasible trials, Adam lr {pr['adam_lr']:g}; "
               f"solved = admissible, robust and RMS ≤ train.solve_rms; reached stop tolerance = stopped at "
               f"train.stop_rms (or e_fit + stop_margin).", ""]
    out = {}
    for scene in scenes:
        rows, fig, env, cp, cfg, ref = scene_rows(scene, jobs)
        out[scene] = rows
        npeg = len(T.pegs_of(env))
        md += [f"## {scene}", ""]
        if batch_mode() == "paper" and scene in PAPER_INIT:
            paper_figures(scene, rows, cfg.train.max_rollouts)
            md += [f"Experiment 2 on {scene} (from the {'hold' if PAPER_INIT[scene] == 'hold' else 'thread'} "
                   f"initialization): per method, over the seeds.", "", _md_methods(rows, scene), "",
                   "Runs below each error line · median rollouts to the first hit:", "", _md_hits(rows, scene), "",
                   "H1, directional derivatives against central differences (4 directions):", "", _md_h1(scene), "",
                   f"![{scene} convergence](figures/{scene}_paper_convergence.png)", "",
                   f"![{scene} error](figures/{scene}_paper_error.png)", "", "Every run:", ""]
        md += ["Tracking, contact, keepout:", "", _md_table(rows, npeg), "",
               "Slips, penetration, stretch, planarity:", "", _md_physics(rows, mgl(cfg)), "",
               "Gripper (box: train.workspace, φ ≤ 1.5; ours clips its commands to it):", "",
               _md_gripper(rows, workspace_box(cfg)), ""]
        stops = [f"- {r['run']}: {r['stop']}; admissible {r.get('admissible')}, robust {r.get('robust')}, "
                 f"solved {r.get('solved')}" for r in rows if r.get("trained") and r.get("stop")]
        if stops:
            md += ["Why training stopped:", ""] + stops + [""]
        order = [k for k in ("ours", "greedy", "replay", "ffb") if k in fig]
        if order and ref is not None:
            names = {"ours": fig.get("ours_label", "ours"), "greedy": "greedy",
                     "replay": "no-peg plan, replayed", "ffb": "ffb design"}
            data = [(names[k], fig[k]) for k in order]
            stem = BASE / "figures" / f"{scene}_planar30"
            P30.draw(cfg, env, cp, ref, data, stem, f"{scene}: x-z plane")
            P30.draw_front(env, ref, data, BASE / "figures" / f"{scene}_front", f"{scene}: seen along y")
            P30.draw_out_of_plane(data, BASE / "figures" / f"{scene}_y", f"{scene}: out of plane")
            md += [f"![{scene}](figures/{scene}_planar30.png)", "",
                   f"![{scene} front](figures/{scene}_front.png) ![{scene} y](figures/{scene}_y.png)", ""]
        if scene == "P1" and any(j.scene == "P1n61" for j in jobs):
            rows61 = scene_rows("P1n61", jobs)[0]
            out["P1n61"] = rows61
            md += [f"### Slips at nv = 31 and nv = {NV_FINE} (P1 no-peg plan replayed; greedy)", "",
                   _md_slip_compare(rows, rows61, cfg), "",
                   f"nv = {NV_FINE} halves the node spacing (5 mm against the 15 mm peg radius): slips that are "
                   f"the polygonal rod hopping a vertex over a peg get fewer and smaller; a descent that starts "
                   f"an out-of-plane instability is a snap at either resolution (the plane condition).", ""]
    md += ["Notes:", "",
           "- greedy: the reference tracker on x, z, phi (path_tracking.track_reference); a step counts as held "
           "when no trial beats holding the pose, so its held-step count differs from the reference scripts' "
           "(which count only steps with every trial rejected); errors, trajectory and rejections agree.",
           f"- Reference numbers under the slip rule (docs/planar30, P1 analytic arc from the true m0): {REFERENCE}.",
           "- P2 ffb design: proof that the target is reachable; not an initialization of ours.",
           "- ours: the network's angle rates scaled x10 (train.rate_scale, a preconditioner); planar penalty off; "
           "commands clipped to the workspace box (train.workspace: project, the gradient through the clip); "
           "box: projected / rejected = trials whose unclipped commands left the box / trials rejected for it; "
           "gripper collision rejected = trials whose gripper entered the collision layer, rejected before any "
           "simulation (L-BFGS line-search trials); none of these counts toward max_failures, which counts the "
           "simulated failures only (snap, Newton, instability, tunneling).",
           "- min eig J_ff: the smallest eigenvalue of the free Hessian (symmetric part) over the steps (0 at a "
           "fold). L_stab: the soft stability margin with the config's onset and weight, trained on or not "
           "(train.stability_penalty: w dlam sum_k sum over the eigenvalues below the onset of "
           "((onset - lambda) / onset)^2). Robust: the 4 replays of the final motion, each moving the gripper "
           "commands by train.robust_command_step.",
           "- Slips: free nodes may leave the plane, so a small descent is a slip whatever its |y| "
           "(newton.slip_out_of_plane off): in P1 the rod pressed onto the pegs buckles sideways continuously "
           "(energy drop ~1e-7 J, mid node 0.4 mm at the onset), which is a slip, not a snap.",
           "- L_pen / L_stretch: the soft state limits with the config's onsets and weights, trained on or not "
           "(train.penetration_penalty: w dlam sum_k sum_pegs,edges max(0, delta - onset)^2, delta the edge's "
           "penetration; train.stretch_penalty: the same on each edge's elongation)."]
    (BASE / "summary.md").write_text("\n".join(md) + "\n")
    write_json(BASE / "summary.json", out)
    return out


# ---------------------------------------------------------------- init-check

def init_check(scenes):
    """Targets, then the initializations of ours as training starts from them (module docstring)."""
    import numpy as np
    from types import SimpleNamespace
    import train_path as TP
    import planar30 as P30
    jobs = [j for j in plan(scenes) if j.method == "targets" and j.scene in scenes]
    CONTROL.mkdir(parents=True, exist_ok=True)
    (CONTROL / "jobs").mkdir(exist_ok=True)
    procs = []
    for j in jobs:
        if complete(j):
            continue
        print(f"building the targets of {j.scene} (log {j.log}) ...", flush=True)
        procs.append((j, subprocess.Popen(j.command, cwd=ROOT, stdout=j.log.open("a"), stderr=subprocess.STDOUT)))
    for j, p in procs:
        if p.wait() != 0 or not complete(j):
            raise SystemExit(f"targets of {j.scene} failed; see {j.log}")
        snapshot(j, "completed", end=now(), exit_code=0)
    (BASE / "figures").mkdir(exist_ok=True)
    report, md = {}, ["# Initialization check", ""]
    for scene in scenes:
        cfg = TP.experiment_config(config_path(scene))
        inits = ["hold"] if scene == "P1" else ["polyline", "hold"]
        data, rows = [], []
        for init in inits:
            S = TP.setup(SimpleNamespace(out=str(BASE / scene), target=scene, seed=0, init=init), cfg)
            U = TP.commands_of(S, S["xi0"])
            m = P30.measure(cfg, S["env"], S["checkpoint"], U, S["ref"])
            label = {"polyline": "thread init", "hold": "hold init"}[init]
            data.append((label, m))
            row = {"init": label, "rms": m["rms"], "max": m["max"], "ok": m["ok"], "snaps": m["snaps"],
                   "max_out_of_plane": m["max_out_of_plane"], "max_stretch": m["max_stretch"],
                   "min_center_distance": m.get("min_center_distance"),
                   "min_collision_clearance": m.get("min_collision_clearance"),
                   "near_fraction": m.get("near_fraction"), "contact": m["contact"], "side_end": m.get("side_end"),
                   "gripper_crosses_gap": m.get("gripper_crosses_gap"),
                   "rod_crosses_gap_end": m.get("rod_crosses_gap_end"),
                   "fit": {k: S["init_info"].get(k) for k in ("fit_method", "fit_max_pos", "fit_max_ang")}}
            if scene == "P2" and init == "polyline":
                row["requirements"] = req = {
                    f"rms >= {THREAD_MIN_RMS * 1e3:.0f} mm": m["rms"] >= THREAD_MIN_RMS,
                    f"max >= {THREAD_MIN_MAX * 1e3:.0f} mm": m["max"] >= THREAD_MIN_MAX,
                    "gripper passes between the pegs": bool(m.get("gripper_crosses_gap")),
                    "rod ends below A, through the gap": bool(m.get("rod_crosses_gap_end")) and m["side_end"][0] == "below",
                    "gripper outside the collision layer": m["min_collision_clearance"] > 0,
                    "no snap": m["snaps"] == 0 and m["ok"], "|y| = 0": m["max_out_of_plane"] <= 1e-12,
                    "stretch < 0.5 %": m["max_stretch"] < MAX_STRETCH}
            rows.append(row)
        if scene == "P2":
            z = np.load(BASE / scene / "targets" / f"{scene}.npz")
            data.append(("ffb design", P30.measure(cfg, S["env"], S["checkpoint"], z["U_ref"], S["ref"])))
        P30.draw(cfg, S["env"], S["checkpoint"], S["ref"], data, BASE / "figures" / f"init_check_{scene}",
                 f"{scene}: initializations")
        report[scene] = rows
        md += [f"## {scene}", "", "| init | RMS / max (mm) | snaps | max abs y (mm) | stretch (%) | "
               "gripper–peg center min (mm) | in buffer | contact (λ) | rod side at end |", "|" + "---|" * 9]
        for r in rows:
            md.append(f"| {r['init']} | {r['rms'] * 1e3:.1f} / {r['max'] * 1e3:.1f} | {r['snaps']} | "
                      f"{r['max_out_of_plane'] * 1e3:.3f} | {r['max_stretch'] * 100:.3f} | "
                      f"{' / '.join(f'{d * 1e3:.1f}' for d in r['min_center_distance'])} | "
                      f"{' / '.join(f'{f:.2f}' for f in r['near_fraction'])} | {r['contact']} | {r['side_end']} |")
        for r in rows:
            if "requirements" in r:
                md += ["", f"Requirements of the {r['init']}:", ""] + \
                      [f"- {'OK  ' if ok else 'FAIL'} {k}" for k, ok in r["requirements"].items()]
        md += ["", f"![{scene}](figures/init_check_{scene}.png)", ""]
    write_json(BASE / "init_check.json", report)
    (BASE / "init_check.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwritten: {BASE / 'init_check.md'}, {BASE / 'figures'}/init_check_*.png")


# ---------------------------------------------------------------- prepare

def fine_config(text):
    """The P1 config with nv = NV_FINE (and its own experiment name)."""
    for a, b in (("  nv: 31\n", f"  nv: {NV_FINE}\n"),
                 ("experiment_name: path_P1_planar30\n", f"experiment_name: path_P1n{NV_FINE}_planar30\n")):
        if text.count(a) != 1:
            raise SystemExit(f"cannot derive the nv = {NV_FINE} config: {a.strip()!r} not found once")
        text = text.replace(a, b)
    return f"# written by planar30_batch.py prepare: {CONFIGS['P1']} with nv = {NV_FINE}\n" + text


def paper_protocol(text):
    """A scene config with PAPER_PROTOCOL (exp2_batch.PROTOCOL): rollout budget, infeasible cap, Adam rate."""
    import re
    pr = PAPER_PROTOCOL
    for pattern, value in ((r"\n  max_rollouts: [^\n#]*", f"\n  max_rollouts: {pr['max_rollouts']}"),
                           (r"\n  max_failures: [^\n#]*", f"\n  max_failures: {pr['max_failures']}"),
                           (r"\n  adam:\n    lr: [^\n#]*", f"\n  adam:\n    lr: {pr['adam_lr']:g}")):
        text, n = re.subn(pattern, value, text)
        if n != 1:
            raise SystemExit(f"--paper: cannot set the protocol ({pattern!r} matched {n} times)")
    return (f"# written by planar30_batch.py prepare --paper: the protocol of exp2_batch.PROTOCOL "
            f"({pr['max_rollouts']} rollouts, {pr['max_failures']} infeasible, Adam lr {pr['adam_lr']:g})\n" + text)


def prepare(scenes, mode="full"):
    if (BASE / "config").exists():
        raise SystemExit(f"Batch directory already prepared: {BASE}; use --resume")
    (BASE / "config").mkdir(parents=True)
    for scene in scenes:
        shutil.copy2(ROOT / "configs" / CONFIGS[scene], config_path(scene))
        if mode == "paper":
            config_path(scene).write_text(paper_protocol(config_path(scene).read_text()))
        (BASE / scene).mkdir(exist_ok=True)
        for extra in EXTRA.get(scene, ()):
            config_path(extra).write_text(fine_config(config_path(scene).read_text()))
            (BASE / extra).mkdir(exist_ok=True)
    for name in ("figures", "logs") + (("checks",) if mode == "paper" else ()):
        (BASE / name).mkdir(exist_ok=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout  # noqa: E731
    (BASE / "config" / "git.txt").write_text(f"commit {git('rev-parse', 'HEAD')}branch {git('branch', '--show-current')}"
                                             f"status\n{git('status', '--porcelain', '--', 'src', 'scripts', 'configs')}")
    (BASE / "config" / "git.diff").write_text(git("diff", "HEAD", "--", "src", "scripts", "configs"))
    write_json(BASE / "scenes.json", {"scenes": list(scenes), "python": sys.executable, "prepared": now(),
                                      "mode": mode})
    if mode == "trial":
        write_json(BASE / "subset.json", {"mode": "trial", "jobs": ["P1_targets", "P1_hold_s0"],
                                          "extra": ["--max-rollouts", "3", "--epochs", "2", "--no-gif"]})
    elif mode == "check":
        write_json(BASE / "subset.json", {"mode": "check", "jobs": [j for j in CHECK_JOBS if j.split("_")[0]
                                                                   in all_scenes(scenes)]})


def merge(sources):
    """Copy batches of disjoint scenes (e.g. a ``--scenes P1 --paper`` and a ``--scenes P2 --paper``
    batch) into the new batch directory BASE, as if prepared together: the scenes' directories
    (with the ones that come with them, P1n61), their configs, H1 checks and job records; the
    sources' master logs and git records side by side.  The summary is then written by ``summary``.
    The sources are left as they are."""
    if BASE.exists():
        raise SystemExit(f"{BASE} exists; merge writes a new directory")
    metas = [(Path(src).resolve(), read_json(Path(src) / "scenes.json")) for src in sources]
    scenes = [sc for _, m in metas for sc in m.get("scenes", [])]
    if any(not m for _, m in metas) or len(set(scenes)) != len(scenes):
        raise SystemExit(f"merge needs prepared batches of disjoint scenes; got {[m.get('scenes') for _, m in metas]}")
    if len({m.get("mode") for _, m in metas}) != 1:
        raise SystemExit(f"the batches differ in mode: {[m.get('mode') for _, m in metas]}")
    for src, m in metas:
        if not (src / "summary.md").is_file():
            raise SystemExit(f"{src}: no summary.md -- has it finished?")
    for name in ("config", "checks", "figures", "logs/jobs", "logs/sources"):
        (BASE / name).mkdir(parents=True, exist_ok=True)
    for src, m in metas:
        for sc in all_scenes(m["scenes"]):
            shutil.copytree(src / sc, BASE / sc)
            shutil.copy2(src / "config" / CONFIGS[sc], BASE / "config" / CONFIGS[sc])
        for sc in m["scenes"]:
            if (src / "checks" / sc).is_dir():
                shutil.copytree(src / "checks" / sc, BASE / "checks" / sc)
        for f in (src / "logs" / "jobs").glob("*.json"):
            shutil.copy2(f, BASE / "logs" / "jobs" / f.name)
        for f in (src / "logs").glob("*.log"):
            if f.name != "master.log":
                shutil.copy2(f, BASE / "logs" / f.name)
        tag = src.name
        for f in ("logs/master.log", "logs/supervisor.json", "config/git.txt", "config/git.diff", "summary.md"):
            if (src / f).is_file():
                shutil.copy2(src / f, BASE / "logs" / "sources" / f"{tag}_{Path(f).name}")
    starts = [read_json(src / "logs" / "supervisor.json").get("start") for src, _ in metas]
    write_json(BASE / "logs" / "supervisor.json", {"start": min(x for x in starts if x), "merged": True})
    write_json(BASE / "scenes.json", {"scenes": [sc for sc in SCENES if sc in scenes], "mode": metas[0][1].get("mode"),
                                      "merged_from": [str(src) for src, _ in metas], "prepared": now()})


def main():
    global BASE, CONTROL
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("plan", "status", "run", "prepare", "summary", "init-check", "merge"))
    ap.add_argument("--from", dest="sources", nargs="+", type=Path, help="merge: the batches to merge")
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--hours", type=float, default=24.0, help="hard deadline of the supervisor")
    ap.add_argument("--scenes", choices=SCENES, nargs="+")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--trial", action="store_true", help="prepare: one short job (P1 targets + P1 hold s0, 3 rollouts)")
    group.add_argument("--check", action="store_true", help="prepare: the validation batch (module docstring)")
    group.add_argument("--paper", action="store_true",
                       help="prepare: experiment 2 of the paper on these scenes (module docstring)")
    args = ap.parse_args()
    BASE = args.directory.resolve()
    CONTROL = BASE / "logs"
    saved = read_json(BASE / "scenes.json").get("scenes")
    if saved and args.scenes and set(saved) != set(args.scenes):
        ap.error(f"scene selection differs from the prepared batch ({saved})")
    scenes = tuple(args.scenes or saved or SCENES)
    if args.action == "merge":
        if not args.sources:
            ap.error("merge needs --from DIR [DIR ...]")
        merge(args.sources)
        print(f"merged into {BASE}; write the summary with: summary --directory {BASE}")
        return
    if args.action == "prepare":
        prepare(scenes, "trial" if args.trial else "check" if args.check else "paper" if args.paper else "full")
        return
    if args.action == "init-check":
        if not (BASE / "config").exists():
            prepare(scenes)
        init_check(scenes)
        return
    if not 1 <= args.workers <= 16:
        ap.error("--workers must be between 1 and 16")
    jobs = plan(scenes)
    if args.action == "run":
        run(jobs, args.workers, args.hours)
    elif args.action == "status":
        show_status(jobs)
    elif args.action == "summary":
        summarize(jobs)
        print(f"summary written: {BASE / 'summary.md'}")
    else:
        print(f"batch {BASE} (DIR below)")
        for j in jobs:
            dep = f"  (after {', '.join(j.after)})" if j.after else ""
            cmd = " ".join(Path(c).name if i < 2 else c.replace(str(BASE), "DIR") for i, c in enumerate(j.command))
            print(f"{j.key:22} {cmd}{dep}")
        print(f"{len(jobs)} jobs, up to {args.workers} workers")


if __name__ == "__main__":
    main()
