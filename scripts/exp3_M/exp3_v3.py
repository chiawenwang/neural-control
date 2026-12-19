"""Experiment 3 v3 (TRO): performance of the state-based gradient on the v3 scenes.

Scenes S1, S2 (runs/exp1_S/v3_20261217-1217) and P1, P2 (runs/exp2_P/v3_20261217-0214), seeds 0-4,
their batch configs, targets and initializations (S: the common designed ones, P1: hold, P2:
polyline), each scene in the Python / NumPy of its batch (S: miniconda base, P: the
neural-control env; ``PY`` below, checked against the batch's records at every job).  The
setup of a (scene, seed) and the frozen-tangent analysis are exp3_refinement's (Scene,
frozen_analysis): see its docstring for the notation (D_k = S_k B_k, the bound, the P reference
at other M).

Every gradient here is of the **task loss only**: the state and stability penalties and the
keepout (control) penalty are off, the workspace projection is as in training (a clipped
command component has no derivative), snaps are rejected as in training (S1, P: yes; S2: no).
exact = state-based gradient, online (Algorithm 1); frozen = frozen tangent, reverse.

Subcommands
-----------
``train``   Part A.1: reruns ours (net, state, L-BFGS, the batch's command line) on S1, S2, P1,
            P2, seeds 0-4 with ``--save-iterates`` into OUT/train/<scene>/, then compares the
            accepted iterates' RMS with the v3 batch (raw/train_check.json).  A and B refuse to
            run when a run differs (--force overrides).
``A``       bias along the training: at the accepted iterates A_ITERS (and the last one) exact
            and frozen gradient, norms, relative difference, angle, sign of the inner product,
            max_k |D_k| and its step, task error, smallest stiffness eigenvalue (training
            tolerance); central differences (h = 1e-6, 4 directions of the checks, Newton
            tolerance x 1e-3) at the iterates A_FD_ITERS.
``B``       refinement in mid-training: S1, S2 at the initialization, P1, P2 at the first
            accepted iterate with a task error below 10 mm; M in {50, 100, 200, 400}, Newton
            tolerance x 1e-3; relative difference, angle, |Delta_M - Delta_400| / |Delta_400|
            (Delta = frozen - exact), max |D_j - D_k|, the bound, max_k |D_k|, central
            differences (h = 1e-6, 4 directions).  A failed rollout stays in the table.
``C``       peak memory against M and N: P1 with the gripper at rest, N in {31, 61, 121}, M in
            {50, ..., 800}; rollout without gradient, online, reverse state, reverse frozen; one job
            at a time, tracemalloc after the setup (exp3_refinement.memory).  N != 31: P1's config
            with that nv (OUT/C_setup/n<N>), P1's target through train_path.load_target(any_nv=True),
            m0 the start mid node of that N.
``D``       vanilla BPTT through every Newton iteration (exp3_bptt), settings (a) first-order
            prediction and (b) Newton from the previous equilibrium, ours with the same setting.
            Accuracy: S1 at the initialization, P1 and P2 at the point of B, seeds 0-4, native M,
            training tolerance and x1e-3 (with central differences).  Memory: seed 0, M in
            {50, ..., 800} at N = 31, and P1 at N = 61, 121 for M = 100, 200; one job at a time.
            ``--time``: seed 0, M in {50, 100, 200, 400}, one process, median of 5 -- NOTHING ELSE
            MAY RUN.  Item 6 of the prompt: raw/D/investigate_S1_M50_b.json.
``report``  CSVs and summary.md from raw/ (nothing is rerun).

    bash scripts/exp3_M/run_exp3_v3.sh train|AB|C|D|Dtime|report [DIR]
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp3_refinement as X                 # sets the BLAS threads to 1 before NumPy is loaded

import argparse
import json
import shutil
import subprocess

import numpy as np
import scipy

import traj_opt as T

X.SCENES.update({
    "S2": dict(X.SCENES["S1"], config="task_shape_S2_30cm.yaml"),
    "P1": dict(X.SCENES["P1"], init="hold", xi_from=None, check=""),
    "P2": dict(X.SCENES["P1"], config="task_path_P2_planar30.yaml", init="polyline", xi_from=None, check=""),
})
SCENES = ("S1", "S2", "P1", "P2")
SEEDS = (0, 1, 2, 3, 4)
#: the interpreter of each batch (S v3: Python 3.13 / NumPy 2.4, P v3: 3.14 / 2.5)
PY = {"S": os.environ.get("EXP3_PY_S", "/home/sciarm20/miniconda3/bin/python"),
      "P": os.environ.get("EXP3_PY_P", "/home/sciarm20/miniconda3/envs/neural-control/bin/python")}
TRAIN_FLAGS = ["--param", "net", "--grad-method", "state", "--optimizer", "lbfgs"]
A_ITERS = (0, 1, 2, 3, 5, 8, 12, 16, 25, 50, 100)
A_FD_ITERS = (1, 3, 8)
B_MS = (50, 100, 200, 400)
B_ERR = 10e-3                  # P: the first accepted iterate with a task error below this
FD_H = 1e-6
N_DIRS = 4
TOL_FACTOR = 1e-3
TRAIN_TOL = 1e-12              # [m] |iter_rms - batch| allowed (same interpreter: expected bitwise)
P1_S0_START = (35.37, 19.83, 6.68, 2.76, 2.41)      # mm, the prompt's check
#: max_k |D_k| grows in proportion to M where it still grows by this factor from M = 200 to 400
#: (2 if proportional; a sharp dip of the stiffness is resolved once and then the ratio is 1)
PROPORTIONAL_RATIO = 1.6
#: an exact gradient below this times the initialization's is "vanishing" (the relative difference is undefined)
VANISHING = 1e-9
C_NS = (31, 61, 121)
C_MS = (50, 100, 200, 400, 800)
D_SCENES = ("S1", "P1", "P2")
D_SETTINGS = {"a": "tangent", "b": "none"}     # (a) the paper's solver, (b) Newton from the previous equilibrium
D_IMPLS = ("mech", "online", "bptt", "bptt_iterates")
D_TIME_MS = (50, 100, 200, 400)
D_N_EXTRA, D_N_EXTRA_MS = (61, 121), (100, 200)
D_REPEATS = 5


def batch(scene):
    return X.SCENES[scene]["batch"]


def train_stem(scene, seed):
    return f"{scene}_net_state_lbfgs_s{seed}"


def versions():
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__}


def check_interpreter(scene):
    """The job must run in the Python / NumPy of the scene's batch (its ours run's record)."""
    rec = json.load(open(batch(scene) / scene / f"{train_stem(scene, 0)}.json"))
    ran = (rec.get("repro") or {}).get("versions") or {}
    now = versions()
    bad = {k: (ran.get(k), now[k]) for k in ("python", "numpy") if ran.get(k) != now[k]}
    if bad:
        raise SystemExit(f"{scene}: this interpreter differs from the batch's {bad}; run it with {PY[scene[0]]}")
    return now


def task_only(sc):
    """The task loss only: penalties off (Scene.evaluator passes no keepout penalty)."""
    sc.S["state_penalty"] = None
    sc.S["stability_penalty"] = None
    return sc


def load_iterates(out, scene, seed):
    with np.load(out / "train" / scene / f"{train_stem(scene, seed)}_iterates.npz") as z:
        return {k: z[k].copy() for k in z.files}


def directions(seed, P):
    rng = np.random.default_rng(seed + 77)            # the H1 checks' directions
    dirs = []
    for _ in range(N_DIRS):
        d = rng.standard_normal(P)
        dirs.append(d / np.linalg.norm(d))
    return dirs


def stiffness_min(env, J_list):
    """Smallest eigenvalue of J_ff over the steps and its step (1-based)."""
    fi = env.free_index
    lam = [float(np.linalg.eigvalsh(0.5 * (J[np.ix_(fi, fi)] + J[np.ix_(fi, fi)].T))[0]) for J in J_list]
    k = int(np.argmin(lam))
    return lam[k], k + 1


def compare(g, gf):
    gn, fn = float(np.linalg.norm(g)), float(np.linalg.norm(gf))
    cos = float(gf @ g / max(gn * fn, 1e-300))
    return {"gnorm_exact": gn, "gnorm_frozen": fn, "rel_diff": float(np.linalg.norm(gf - g) / max(gn, 1e-300)),
            "cos": cos, "angle_deg": float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))),
            "inner_sign": int(np.sign(gf @ g))}


def central_differences(sc, xi, base, grads, seed):
    """Rows of the directional derivatives against central differences (h = FD_H)."""
    plain = sc.evaluator("reverse_state", record=False)
    gnorm = float(np.linalg.norm(grads["exact"]))
    rows = []
    for i, d in enumerate(directions(seed, xi.size)):
        lp, lm = plain(xi + FD_H * d), plain(xi - FD_H * d)
        row = {"dir": i, "h": FD_H, "ok_p": lp["ok"], "ok_m": lm["ok"], "reason_p": lp["reason"],
               "reason_m": lm["reason"], "fd": None, "same_branch": False}
        if lp["ok"] and lm["ok"]:
            fd = (lp["loss"] - lm["loss"]) / (2 * FD_H)
            ok_p, chk_p, tol = X.same_branch(base, lp, FD_H, gnorm)
            ok_m, chk_m, _ = X.same_branch(base, lm, FD_H, gnorm)
            row.update(fd=fd, same_branch=bool(ok_p and ok_m), branch_checks_p=chk_p, branch_checks_m=chk_m)
            for name, g in grads.items():
                v = float(g @ d)
                row[name] = v
                row[f"{name}_relerr"] = abs(v - fd) / max(abs(fd), 1e-300)
                row[f"{name}_err_over_gnorm"] = abs(v - fd) / max(gnorm, 1e-300)
        rows.append(row)
    return rows


def refuse_unless_trained(out, force):
    f = out / "raw" / "train_check.json"
    chk = json.load(open(f)) if f.exists() else None
    if chk is None:
        raise SystemExit(f"{f} missing: run `train` first")
    if not chk["all_pass"] and not force:
        raise SystemExit(f"the rerun of the training differs from the v3 batch ({f}); --force to go on")


# ---------------------------------------------------------------- output directory

def prepare(out):
    out = Path(out)
    for d in ("config", "raw/A", "raw/B", "raw/C", "raw/D", "logs", "train"):
        (out / d).mkdir(parents=True, exist_ok=True)
    if (out / "config" / "environment.json").exists():
        return
    from runlog import repro_info
    from config import load_config
    scenes = {}
    for name in SCENES:
        spec = X.SCENES[name]
        cfgdir, dest = spec["batch"] / "config", out / "config" / name
        dest.mkdir(exist_ok=True)
        shutil.copy2(cfgdir / spec["config"], dest / spec["config"])
        tdir = out / "train" / name           # the training reads its targets and inits from --out
        for kind in ("targets", "inits"):
            src = spec["batch"] / name / kind
            if src.is_dir():
                shutil.copytree(src, tdir / kind, dirs_exist_ok=True)
        scenes[name] = {"batch": str(spec["batch"].relative_to(ROOT)), "config": spec["config"],
                        "init": spec["init"] or "designed", "native_M": spec["native"],
                        "interpreter": PY[name[0]]}
    info, diff = repro_info(load_config(str(X.BATCH_S / "config" / X.SCENES["S1"]["config"])), ROOT)
    info.pop("config_resolved", None)
    if diff:
        (out / "config" / "git.diff").write_text(diff)
    X.write_json(out / "config" / "environment.json",
                 {**info, "scenes": scenes, "A_iters": A_ITERS, "A_fd_iters": A_FD_ITERS, "B_Ms": B_MS,
                  "B_err": B_ERR, "fd_h": FD_H, "n_dirs": N_DIRS, "tol_factor": TOL_FACTOR,
                  "reference_note": X.REFERENCE_NOTE})
    (out / "README.md").write_text(
        "# Experiment 3 v3: performance of the state-based gradient\n\n"
        "Parts A (bias along the training), B (refinement in mid-training), C (memory against M and N), "
        "D (vanilla BPTT). Inputs: the v3 batches "
        f"{X.BATCH_S.relative_to(ROOT)} and {X.BATCH_P.relative_to(ROOT)}, each scene in its batch's "
        "interpreter (config/environment.json).\n\n"
        "Run with scripts/exp3_M/run_exp3_v3.sh; see scripts/exp3_M/exp3_v3.py for the definitions. "
        "`python scripts/exp3_M/exp3_v3.py report --dir <this dir>` rebuilds the CSVs and summary.md.\n")


def py_job(scene, argv):
    return [PY[scene[0]], str(Path(__file__).resolve()), *argv]


# ---------------------------------------------------------------- train (A.1)

def cmd_train(args):
    out = Path(args.dir)
    prepare(out)
    jobs = []
    for scene in args.scenes:
        spec = X.SCENES[scene]
        tdir = out / "train" / scene
        for seed in args.seeds:
            if (tdir / f"{train_stem(scene, seed)}_iterates.npz").exists() and (tdir / f"{train_stem(scene, seed)}.json").exists():
                continue
            script = "train_shape.py" if scene.startswith("S") else "train_path.py"
            argv = [PY[scene[0]], str(ROOT / "scripts" / script), "train", "--batch-output",
                    "--config", str(spec["batch"] / "config" / spec["config"]), "--out", str(tdir),
                    "--target", scene, "--seed", str(seed), *TRAIN_FLAGS, "--save-iterates"]
            if spec["init"]:
                argv[argv.index("--seed"):argv.index("--seed")] = ["--init", spec["init"]]
            jobs.append((f"train_{scene}_s{seed}", argv))
    print(f"train: {len(jobs)} runs, {args.workers} at a time -> {out}/train", flush=True)
    rc = X.run_jobs(jobs, args.workers, out / "logs")
    train_check(out)
    X.crashed(rc)


def train_check(out):
    runs, all_pass = [], True
    for scene in SCENES:
        for seed in SEEDS:
            stem = train_stem(scene, seed)
            f = out / "train" / scene / f"{stem}_iterates.npz"
            if not f.exists():
                continue
            now = load_iterates(out, scene, seed)
            ref = json.load(open(batch(scene) / scene / f"{stem}.json"))
            r_ref = np.array([it["rms"] for it in ref["iterates"]], float)
            r_now = now["rms"]
            mine = json.load(open(out / "train" / scene / f"{stem}.json"))
            n = min(len(r_ref), len(r_now))
            diff = float(np.max(np.abs(r_ref[:n] - r_now[:n]))) if n else None
            same = (len(r_ref) == len(r_now) and diff is not None and diff <= TRAIN_TOL
                    and mine["stop"] == ref["stop"])
            rec = {"scene": scene, "seed": seed, "n_iterates": len(r_now), "n_iterates_batch": len(r_ref),
                   "max_abs_diff_m": diff, "stop": mine["stop"], "stop_batch": ref["stop"],
                   "rollouts": mine["rollouts"], "rollouts_batch": ref["rollouts"],
                   "final_rms": mine["final_rms"], "final_rms_batch": ref["final_rms"],
                   "first_rms_mm": [round(1e3 * x, 2) for x in r_now[:5]], "pass": bool(same)}
            if scene == "P1" and seed == 0:
                rec["p1_s0_start_as_prompt"] = bool(np.allclose(rec["first_rms_mm"], P1_S0_START, atol=0.006))
                same = same and rec["p1_s0_start_as_prompt"]
                rec["pass"] = bool(same)
            all_pass &= bool(same)
            runs.append(rec)
            print(f"  {scene} s{seed}: {len(r_now)} iterates (batch {len(r_ref)}), max |diff| "
                  f"{diff if diff is None else f'{diff:.2e}'} m, {'same' if same else 'DIFFERS'}", flush=True)
    X.write_json(out / "raw" / "train_check.json", {"tol_m": TRAIN_TOL, "all_pass": bool(all_pass and runs),
                                                    "runs": runs})
    print(f"train check: {'all runs reproduce the v3 batch' if all_pass else 'SOME RUNS DIFFER'} "
          f"-> {out}/raw/train_check.json", flush=True)


# ---------------------------------------------------------------- A

def a_point(sc, xi, seed):
    """Exact and frozen gradient of the task loss at ``xi`` (current tolerance)."""
    e = sc.evaluator("online", record=False)(xi)
    f = sc.evaluator("reverse_frozen", record=True)(xi)
    if not (e["ok"] and f["ok"]):
        return {"ok": False, "reason": e["reason"] or f["reason"]}, None
    D = X.sensitivities(sc.env, f["U"], f["res"]["J_list"], sc.S["k_end"])
    free = f["res"].get("ws_free")
    if free is not None:
        D = D * free[:, None, :]
    Dn = X.spectral_norm_rows(D)
    lam, k_lam = stiffness_min(sc.env, f["res"]["J_list"])
    rec = {"ok": True, "rms": e["rms"], "loss": e["loss"], **compare(e["g"], f["g"]),
           "max_D": float(Dn.max()), "max_D_step": int(np.argmax(Dn)) + 1, "min_eig": lam, "min_eig_step": k_lam,
           "snaps": e["res"]["snaps"], "max_substeps": e["res"]["max_substeps"], "descents": e["res"].get("descents"),
           "ws_projected": e["res"].get("ws_projected"),
           "clipped_entries": 0 if free is None else int((~free).sum())}
    return rec, {"exact": e["g"], "frozen": f["g"], "base": e}


def a_job(out, scene, seed):
    vers = check_interpreter(scene)
    sc = task_only(X.Scene(scene, seed))
    sc.set_M(sc.native)
    it = load_iterates(out, scene, seed)
    n = len(it["xi"])
    if not np.array_equal(it["xi"][0], sc.S["xi0"]):
        raise SystemExit(f"{scene} s{seed}: iterate 0 is not the initialization")
    pts = sorted({i for i in A_ITERS if i < n} | {n - 1})
    fd_pts = sorted({i for i in A_FD_ITERS if i < n} | {n - 1})
    rec = {"scene": scene, "seed": seed, "M": sc.M, "n_iterates": n, "points": pts, "fd_points": fd_pts,
           "versions": vers, "tol": sc.env.tol, "tol_fd": sc.env.tol * TOL_FACTOR, "rows": [], "fd": []}
    G = {}
    for i in pts:
        r, g = a_point(sc, it["xi"][i], seed)
        r.update(iterate=i, last=i == n - 1, eval=int(it["eval"][i]), rms_training=float(it["rms"][i]),
                 loss_training=float(it["loss"][i]))
        rec["rows"].append(r)
        if g is not None:
            G[f"it{i}_exact"], G[f"it{i}_frozen"] = g["exact"], g["frozen"]
        print(f"[A {scene} s{seed} it {i}] " + (f"rms {r['rms'] * 1e3:.2f} mm, rel diff {r['rel_diff']:.3f}, "
                                                f"angle {r['angle_deg']:.1f} deg, max|D| {r['max_D']:.3g} "
                                                f"(step {r['max_D_step']}), min eig {r['min_eig']:.3g}"
                                                if r["ok"] else f"FAILED {r['reason']}"), flush=True)
    tol0 = sc.env.tol
    sc.env.tol = tol0 * TOL_FACTOR
    for i in fd_pts:
        r, g = a_point(sc, it["xi"][i], seed)
        row = {"iterate": i, "last": i == n - 1, **{f"tight_{k}": v for k, v in r.items()}}
        if g is not None:
            row["dirs"] = central_differences(sc, it["xi"][i], g["base"], {"exact": g["exact"], "frozen": g["frozen"]},
                                              seed)
            G[f"it{i}_exact_tight"], G[f"it{i}_frozen_tight"] = g["exact"], g["frozen"]
            ok = [d for d in row["dirs"] if d["fd"] is not None]
            print(f"[A {scene} s{seed} it {i} fd] exact rel err "
                  + ", ".join(f"{d['exact_relerr']:.1e}" for d in ok) + " | frozen "
                  + ", ".join(f"{d['frozen_relerr']:.2f}" for d in ok)
                  + f" | same branch {[d['same_branch'] for d in row['dirs']]}", flush=True)
        rec["fd"].append(row)
    sc.env.tol = tol0
    np.savez_compressed(out / "raw" / "A" / f"{scene}_s{seed}.npz", **G)
    X.write_json(out / "raw" / "A" / f"{scene}_s{seed}.json", rec)


def cmd_A(args):
    out = Path(args.dir)
    if args.job:
        a_job(out, args.job[0], int(args.job[1]))
        return
    prepare(out)
    refuse_unless_trained(out, args.force)
    jobs = [(f"A_{s}_s{sd}", py_job(s, ["A", "--dir", str(out), "--job", s, str(sd)]))
            for s in args.scenes for sd in args.seeds if not (out / "raw" / "A" / f"{s}_s{sd}.json").exists()]
    print(f"A: {len(jobs)} jobs, {args.workers} at a time", flush=True)
    rc = X.run_jobs(jobs, args.workers, out / "logs")
    report(out)
    X.crashed(rc)


# ---------------------------------------------------------------- B

def b_point(out, scene, seed):
    """S: the initialization (iterate 0); P: the first accepted iterate with task error < B_ERR."""
    it = load_iterates(out, scene, seed)
    if scene.startswith("S"):
        i = 0
    else:
        below = np.flatnonzero(it["rms"] < B_ERR)
        if not below.size:
            return None, None, it
        i = int(below[0])
    return i, it["xi"][i], it


def b_job(out, scene, seed, M):
    vers = check_interpreter(scene)
    f = out / "raw" / "B" / scene / f"M{M}" / f"s{seed}.json"
    i, xi, it = b_point(out, scene, seed)
    rec = {"scene": scene, "seed": seed, "M": M, "versions": vers}
    if xi is None:
        rec.update(ok=False, reason=f"no accepted iterate below {B_ERR * 1e3:g} mm")
        X.write_json(f, rec)
        return
    sc = task_only(X.Scene(scene, seed))
    sc.xi = xi
    sc.env.tol *= TOL_FACTOR
    sc.set_M(M)
    rec.update(iterate=i, rms_training=float(it["rms"][i]), native_M=sc.native, dlam=sc.dlam, tol=sc.env.tol,
               fingerprints=sc.fingerprints(), N_free=int(len(sc.env.free_index)), P=int(xi.size))
    if not sc.terminal:
        rec["reference"] = {"note": X.REFERENCE_NOTE, "interpolated": M != sc.native}
    e = sc.evaluator("online", record=False)(xi)
    fr = sc.evaluator("reverse_frozen", record=True)(xi)
    if not (e["ok"] and fr["ok"]):
        rec.update(ok=False, reason=e["reason"] or fr["reason"])
        X.write_json(f, rec)
        print(f"[B {scene} s{seed} M{M}] base rollout failed: {rec['reason']}", flush=True)
        return
    fa, arrays = X.frozen_analysis(sc, fr, e["g"], fr["g"])
    Dn = X.spectral_norm_rows(arrays["D"])
    lam, k_lam = stiffness_min(sc.env, fr["res"]["J_list"])
    rec.update(ok=True, rms=e["rms"], loss=e["loss"], snaps=e["res"]["snaps"], onset=e["res"]["onset"],
               newton_iterations=e["res"]["newton_iterations"], max_substeps=e["res"]["max_substeps"],
               descents=e["res"].get("descents"), slips=e["res"].get("slips"), **compare(e["g"], fr["g"]),
               max_D=float(Dn.max()), max_D_step=int(np.argmax(Dn)) + 1, min_eig=lam, min_eig_step=k_lam,
               frozen=fa, ws_projected=e["res"].get("ws_projected"))
    rec["dirs"] = central_differences(sc, xi, e, {"exact": e["g"], "frozen": fr["g"]}, seed)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f.with_suffix(".npz"), xi=xi, g_exact=e["g"], g_frozen=fr["g"], bias=fr["g"] - e["g"],
                        D_norm=Dn, X_final=sc.env.positions(e["res"]["q_list"][-1]),
                        maxdD_per_k=arrays["maxdD_per_k"], e_rate=arrays["e_rate"])
    X.write_json(f, rec)
    ok = [d for d in rec["dirs"] if d["fd"] is not None]
    print(f"[B {scene} s{seed} M{M}] it {i}, rms {e['rms'] * 1e3:.2f} mm, rel diff {rec['rel_diff']:.3f}, angle "
          f"{rec['angle_deg']:.1f} deg, max|D| {rec['max_D']:.3g}, max|Dj-Dk| {fa['max_dD']:.3g}, bound/actual "
          f"{fa['bound_over_actual']:.3g}, exact vs fd " + ", ".join(f"{d['exact_relerr']:.1e}" for d in ok), flush=True)


def cmd_B(args):
    out = Path(args.dir)
    if args.job:
        b_job(out, args.job[0], int(args.job[1]), int(args.job[2]))
        return
    prepare(out)
    refuse_unless_trained(out, args.force)
    jobs = [(f"B_{s}_s{sd}_M{M}", py_job(s, ["B", "--dir", str(out), "--job", s, str(sd), str(M)]))
            for s in args.scenes for sd in args.seeds for M in args.Ms
            if not (out / "raw" / "B" / s / f"M{M}" / f"s{sd}.json").exists()]
    print(f"B: {len(jobs)} jobs, {args.workers} at a time", flush=True)
    rc = X.run_jobs(jobs, args.workers, out / "logs")
    report(out)
    X.crashed(rc)


# ---------------------------------------------------------------- C

def c_dir(out, N):
    return out / "C_setup" / f"n{N}"


def c_prepare_job(out, N):
    """OUT/C_setup/n<N>: P1's config with nv = N, and P1's target with m0 the start mid node of N."""
    check_interpreter("P1")
    import train_path
    spec, d = X.SCENES["P1"], c_dir(out, N)
    text = (spec["batch"] / "config" / spec["config"]).read_text()
    if text.count("\n  nv: 31\n") != 1:
        raise SystemExit("P1 config: no unique `nv: 31`")
    (d / "config").mkdir(parents=True, exist_ok=True)
    (d / "config" / spec["config"]).write_text(
        f"# exp3_v3 C: {spec['config']} of {spec['batch'].name} with nv = {N}\n" + text.replace("\n  nv: 31\n", f"\n  nv: {N}\n"))
    shutil.copytree(spec["batch"] / "P1" / "targets", d / "P1" / "targets", dirs_exist_ok=True)
    cfg = train_path.experiment_config(str(d / "config" / spec["config"]))
    env, cp = train_path.make_env(cfg)
    if env.nv != N:
        raise SystemExit(f"nv = {env.nv}, expected {N}")
    f = d / "P1" / "targets" / "P1.npz"
    with np.load(f) as z:
        arrays = {k: z[k].copy() for k in z.files}
    m0 = env.positions(cp["q"])[env.mid_node]
    note = {"N": N, "m0_batch": arrays["m0"], "m0_start": m0, "m0_change_m": float(np.abs(m0 - arrays["m0"]).max())}
    arrays["m0"] = m0
    np.savez_compressed(f, **arrays)
    X.write_json(d / "m0.json", note)
    print(f"[C setup n{N}] m0 moved by {note['m0_change_m'] * 1e3:.4f} mm (start equilibrium of nv = {N})", flush=True)


def c_job(out, N, M, impl):
    vers = check_interpreter("P1")
    import functools
    import train_path
    X.SCENES["P1"] = dict(X.SCENES["P1"], batch=c_dir(out, N))
    train_path.load_target = functools.partial(train_path.load_target, any_nv=True)
    sc = X.Scene("P1", 0)                     # hold: the gripper at rest
    if sc.env.nv != N:
        raise SystemExit(f"nv = {sc.env.nv}, expected {N}")
    rec = X.memory(sc, M, impl)
    rec.update(N=N, versions=vers)
    X.write_json(out / "raw" / "C" / f"N{N}_M{M}_{impl}.json", rec)
    print(f"[C N{N} M{M} {impl}] peak {rec['tracemalloc']['peak_total'] / 2**20:.2f} MiB "
          f"(theory {rec['theory_bytes']['total'] / 2**20:.2f} MiB), {rec['time']:.1f} s", flush=True)


def cmd_C(args):
    out = Path(args.dir)
    if args.job:
        c_job(out, int(args.job[0]), int(args.job[1]), args.job[2])
        return
    if args.prepare_job:
        c_prepare_job(out, int(args.prepare_job))
        return
    prepare(out)
    setup = [(f"C_setup_n{N}", py_job("P1", ["C", "--dir", str(out), "--prepare-job", str(N)]))
             for N in args.Ns if not (c_dir(out, N) / "m0.json").exists()]
    X.crashed(X.run_jobs(setup, 1, out / "logs"))
    jobs = [(f"C_N{N}_M{M}_{i}", py_job("P1", ["C", "--dir", str(out), "--job", str(N), str(M), i]))
            for N in args.Ns for M in args.Ms for i in X.D_IMPLS
            if not (out / "raw" / "C" / f"N{N}_M{M}_{i}.json").exists()]
    print(f"C: {len(jobs)} jobs, one at a time", flush=True)
    rc = X.run_jobs(jobs, 1, out / "logs")
    report(out)
    X.crashed(rc)


# ---------------------------------------------------------------- D

def d_scene(out, scene, seed, N=31):
    """S1 at the initialization, P at the point of B; N != 31: P1 from C_setup/n<N> (C's option)."""
    if N != 31:
        import functools
        import train_path
        X.SCENES["P1"] = dict(X.SCENES["P1"], batch=c_dir(out, N))
        train_path.load_target = functools.partial(train_path.load_target, any_nv=True)
    i, xi, _ = b_point(out, scene, seed)
    if xi is None:
        return None, None
    sc = task_only(X.Scene(scene, seed))
    sc.xi = xi
    return sc, i


def d_setting(sc, setting):
    sc.env.newton_cfg["predictor"] = D_SETTINGS[setting]


def d_acc_job(out, scene, seed, setting):
    """Accuracy at the native M: BPTT against ours (training tolerance, and x1e-3 with central differences)."""
    import exp3_bptt as BP
    vers = check_interpreter(scene)
    f = out / "raw" / "D" / "acc" / f"{scene}_s{seed}_{setting}.json"
    sc, i = d_scene(out, scene, seed)
    rec = {"scene": scene, "seed": seed, "setting": setting, "predictor": D_SETTINGS[setting], "versions": vers}
    if sc is None:
        rec.update(ok=False, reason=f"no accepted iterate below {B_ERR * 1e3:g} mm")
        X.write_json(f, rec)
        return
    d_setting(sc, setting)
    sc.set_M(sc.native)
    rec.update(iterate=i, M=sc.M, tol=sc.env.tol)
    arrays = {}
    for tag, factor in (("train_tol", 1.0), ("tight", TOL_FACTOR)):
        tol0 = sc.env.tol
        sc.env.tol = tol0 * factor
        e = sc.evaluator("online", record=False)(sc.xi)
        g, res, info = BP.bptt(sc, sc.xi)
        sc.env.tol = tol0
        r = {"ok": bool(e["ok"] and res["ok"]), "reason": e["reason"] or res.get("reason", ""),
             "covered": g is not None, "not_covered": info.get("not_covered", [])[:20],
             "newton_iterations_bptt_forward": info.get("newton_iterations"), "solves": info.get("solves"),
             "fallback_steps": info.get("fallback_steps"), "regularized_iterations": info.get("regularized_iterations"),
             "newton_iterations_ours": e["res"].get("newton_iterations"), "rms": e.get("rms")}
        if g is not None and e["ok"]:
            r.update(**{k: v for k, v in compare(e["g"], g).items() if k != "gnorm_frozen"}, gnorm_bptt=float(np.linalg.norm(g)),
                     carry_max=info["carry_max"], carry_median=info["carry_median"], source_max=info["source_max"],
                     carry_over_source=info["carry_max"] / max(info["source_max"], 1e-300))
            arrays[f"{tag}_g_ours"], arrays[f"{tag}_g_bptt"], arrays[f"{tag}_carry"] = e["g"], g, info["carry"]
            if tag == "tight":
                sc.env.tol = tol0 * factor
                r["dirs"] = central_differences(sc, sc.xi, e, {"exact": e["g"], "bptt": g}, seed)
                sc.env.tol = tol0
        rec[tag] = r
        print(f"[D acc {scene} s{seed} {setting} {tag}] " + (
            f"BPTT vs ours {r['rel_diff']:.2e} ({r['angle_deg']:.2g} deg), carry/source {r['carry_over_source']:.2e}, "
            f"Newton it {r['newton_iterations_bptt_forward']}" if "rel_diff" in r else
            f"no gradient: {r['reason'] or r['not_covered'][:3]}"), flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f.with_suffix(".npz"), **arrays)
    rec["ok"] = True
    X.write_json(f, rec)


def mem_available():
    """MemAvailable of /proc/meminfo [bytes]."""
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return None


def bptt_memory(sc, M, store_hessians):
    import gc
    import time as _t
    import tracemalloc
    import exp3_bptt as BP
    avail, need = mem_available(), BP.TAPE_CAP_BYTES + 2 * 2 ** 30
    if store_hessians and avail is not None and avail < need:
        raise SystemExit(f"only {avail / 2 ** 30:.1f} GiB available, a BPTT tape may take {BP.TAPE_CAP_BYTES / 2 ** 30:g} "
                         "GiB (+2 GiB margin): close other programs or set EXP3_TAPE_CAP_GIB")
    sc.set_M(M)
    gc.collect()
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    t = _t.perf_counter()
    try:
        g, res, info = BP.bptt(sc, sc.xi, store_hessians)
    except BP.TapeLimit as exc:              # the tape is gone with the exception's frames
        g, res, info = None, {"ok": False, "reason": str(exc), "over_cap": True}, {}
    elapsed = _t.perf_counter() - t
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    return {"ok": res["ok"], "reason": res.get("reason", ""), "over_cap": bool(res.get("over_cap")),
            "tape_cap_bytes": BP.TAPE_CAP_BYTES, "covered": g is not None,
            "not_covered": info.get("not_covered", [])[:20], "time": elapsed,
            "tracemalloc": {"peak_total": peak}, "newton_iterations": info.get("newton_iterations")}, g


def d_mem_job(out, scene, M, impl, setting, N):
    vers = check_interpreter(scene)
    f = out / "raw" / "D" / "mem" / f"{scene}_N{N}_M{M}_{setting}_{impl}.json"
    sc, i = d_scene(out, scene, 0, N)
    d_setting(sc, setting)
    rec = {"scene": scene, "N": N, "M": M, "impl": impl, "setting": setting, "iterate": i, "versions": vers}
    if impl in ("mech", "online"):
        r = X.memory(sc, M, impl)
        rec.update(ok=r["ok"], reason=r["reason"], time=r["time"], tracemalloc=r["tracemalloc"],
                   theory_bytes=r["theory_bytes"], dims=r["dims"])
    else:
        r, g = bptt_memory(sc, M, impl == "bptt")
        rec.update(r)
        if g is not None:                      # its agreement at this M (after the measurement)
            e = sc.evaluator("online", record=False)(sc.xi)
            if e["ok"]:
                rec.update(**{k: v for k, v in compare(e["g"], g).items() if k in ("rel_diff", "angle_deg")})
    X.write_json(f, rec)
    print(f"[D mem {scene} N{N} M{M} {setting} {impl}] peak {rec['tracemalloc']['peak_total'] / 2**20:.2f} MiB, "
          f"{rec['time']:.1f} s" + (f", BPTT vs ours {rec['rel_diff']:.1e}" if "rel_diff" in rec else "")
          + ("" if rec.get("covered", True) else f", not covered {rec['not_covered'][:2]}"), flush=True)


def d_time(out, scenes, Ms, settings, repeats):
    """One process, round robin over the implementations; rollout + gradient wall time."""
    import time as _t
    import exp3_bptt as BP
    threads = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    if any(v != "1" for v in threads.values()):
        raise SystemExit(f"D time needs single-threaded BLAS: {threads}")
    for scene in scenes:
        vers = check_interpreter(scene)
        sc, i = d_scene(out, scene, 0)
        for setting in settings:
            d_setting(sc, setting)
            for M in Ms:
                f = out / "raw" / "D" / "time" / f"{scene}_M{M}_{setting}.json"
                if f.exists():
                    continue
                sc.set_M(M)
                ev = sc.evaluator("online", record=False)
                calls = {"online": lambda: ev(sc.xi)["ok"],
                         "bptt": lambda: BP.bptt(sc, sc.xi, True)[0] is not None,
                         "bptt_iterates": lambda: BP.bptt(sc, sc.xi, False)[0] is not None}
                load0 = os.getloadavg()
                for fn in calls.values():          # warmup
                    fn()
                runs = {k: [] for k in calls}
                ok = {k: True for k in calls}
                for _ in range(repeats):
                    for k, fn in calls.items():
                        t = _t.perf_counter()
                        ok[k] &= bool(fn())
                        runs[k].append(_t.perf_counter() - t)
                rec = {"scene": scene, "M": M, "setting": setting, "iterate": i, "versions": vers, "repeats": repeats,
                       "loadavg_before": load0, "loadavg_after": os.getloadavg(), "threads": threads,
                       "impls": {k: {"ok": ok[k], **X._quartiles(v)} for k, v in runs.items()}}
                X.write_json(f, rec)
                print(f"[D time {scene} M{M} {setting}] " + ", ".join(
                    f"{k}: {v['median']:.2f} s" + ("" if v["ok"] else " (no gradient)") for k, v in rec["impls"].items())
                      + f"; load {load0[0]:.2f}", flush=True)


def d_investigate(out):
    """Item 6: setting (b) on S1 at M = 50 -- training tolerance and x1e-3; per-step growth of the
    carried adjoint; the iterations of the step that grows most against central differences of the
    iteration map (step lengths fixed); 1- and 3-step segments against the simulator."""
    import exp3_bptt as BP
    vers = check_interpreter("S1")
    sc, _ = d_scene(out, "S1", 0)
    d_setting(sc, "b")
    sc.set_M(50)
    env, fr = sc.env, sc.env.free_index
    rec = {"scene": "S1", "seed": 0, "M": 50, "setting": "b", "versions": vers}
    tol0 = env.tol
    for tag, factor in (("train_tol", 1.0), ("tight", TOL_FACTOR)):
        env.tol = tol0 * factor
        e = sc.evaluator("online", record=False)(sc.xi)
        res, U, free, tape = BP.forward(sc, sc.xi, True)
        g, info = BP.reverse(sc, sc.xi, res, U, free, tape)
        carry = info.get("carry")
        r = {"tol": env.tol, "covered": g is not None, "not_covered": info.get("not_covered", [])[:10],
             "newton_iterations": info["newton_iterations"],
             "iterations_per_step": [len(tape.solves[st["first"] + st["n"] - 1]["its"]) - 1 for st in tape.steps]}
        if g is not None:
            r.update(rel_diff=float(np.linalg.norm(g - e["g"]) / np.linalg.norm(e["g"])), carry=carry,
                     source_max=info["source_max"])
            inflow = np.r_[carry[1:], 0.0] + info["source"]          # what enters step k: from step k+1 and the loss
            r["step_growth"] = (carry / np.maximum(inflow, 1e-300)).tolist()
        if tag == "train_tol" and g is not None:
            k = int(np.argmax(r["step_growth"][1:])) + 1
            st = tape.steps[k]
            sol = tape.solves[st["first"] + st["n"] - 1]
            env.energy.set_frame_state(sol["frame"])
            its, rows = sol["its"], []
            rng = np.random.default_rng(1)
            for i in range(len(its) - 1):
                q, J, fvec = its[i]
                al, c, _ = BP.newton_step(J, fvec, q[fr] - its[i + 1][0][fr], fr)
                ev = np.linalg.eigvalsh(0.5 * (J[np.ix_(fr, fr)] + J[np.ix_(fr, fr)].T))
                u = rng.standard_normal(len(fr))
                u /= np.linalg.norm(u)
                w = rng.standard_normal(len(fr))
                w /= np.linalg.norm(w)
                la = BP.back_iteration(env, q, J, fvec, al, c, u)
                vals = []
                for sg in (1.0, -1.0):
                    qq = q.copy()
                    qq[fr] += sg * 1e-8 * w
                    Jq, fq = BP.hessian_residual(env, qq)
                    A = Jq[np.ix_(fr, fr)] + (c * np.eye(len(fr)) if c else 0.0)
                    vals.append(u @ (qq[fr] - al * np.linalg.solve(A, fq[fr])))
                rows.append({"iteration": i, "alpha": al, "c": c, "res_norm": float(np.linalg.norm(fvec[fr])),
                             "min_eig": float(ev[0]), "n_negative": int((ev < 0).sum()), "adjoint_norm": float(np.linalg.norm(la)),
                             "adjoint_dir": float(la @ w), "fd_dir": float((vals[0] - vals[1]) / 2e-8)})
            r["worst_step"] = {"step": k, "growth": r["step_growth"][k], "iterations": rows}
            r["segments"] = [BP.segment_check(sc, sc.xi, k0, n, hs=(1e-5, 1e-6, 1e-7, 1e-8))
                             for k0, n in ((k, 1), (max(k - 2, 0), 3))]
        if tag == "tight":
            r["segments"] = [BP.segment_check(sc, sc.xi, k0, 3, hs=(1e-5, 1e-6, 1e-7, 1e-8)) for k0 in (10, 30)]
        rec[tag] = r
        print(f"[D investigate {tag}] covered {r['covered']}, BPTT vs ours {r.get('rel_diff')}", flush=True)
    env.tol = tol0
    X.write_json(out / "raw" / "D" / "investigate_S1_M50_b.json", rec)


def cmd_D(args):
    out = Path(args.dir)
    if args.job:
        kind = args.job[0]
        if kind == "acc":
            d_acc_job(out, args.job[1], int(args.job[2]), args.job[3])
        elif kind == "mem":
            d_mem_job(out, args.job[1], int(args.job[2]), args.job[3], args.job[4], int(args.job[5]))
        elif kind == "investigate":
            d_investigate(out)
        return
    if args.time:
        for scene in args.scenes:              # one process per interpreter, serially
            subprocess.run(py_job(scene, ["D", "--dir", str(out), "--time-job", scene]), cwd=ROOT, check=True)
        report(out)
        return
    if args.time_job:
        d_time(out, [args.time_job], D_TIME_MS, list(D_SETTINGS), D_REPEATS)
        return
    prepare(out)
    refuse_unless_trained(out, args.force)
    (out / "raw" / "D").mkdir(parents=True, exist_ok=True)
    acc = [(f"D_acc_{s}_s{sd}_{st}", py_job(s, ["D", "--dir", str(out), "--job", "acc", s, str(sd), st]))
           for s in args.scenes for sd in SEEDS for st in D_SETTINGS
           if not (out / "raw" / "D" / "acc" / f"{s}_s{sd}_{st}.json").exists()]
    if not (out / "raw" / "D" / "investigate_S1_M50_b.json").exists():
        acc.append(("D_investigate", py_job("S1", ["D", "--dir", str(out), "--job", "investigate"])))
    print(f"D accuracy: {len(acc)} jobs, {args.workers} at a time", flush=True)
    rc = X.run_jobs(acc, args.workers, out / "logs")
    mem = [(s, M, i, st, 31) for s in args.scenes for st in D_SETTINGS for M in C_MS for i in D_IMPLS]
    mem += [("P1", M, i, st, N) for N in D_N_EXTRA for st in D_SETTINGS for M in D_N_EXTRA_MS for i in D_IMPLS
            if "P1" in args.scenes]
    mem = [(f"D_mem_{s}_N{N}_M{M}_{st}_{i}", py_job(s, ["D", "--dir", str(out), "--job", "mem", s, str(M), i, st, str(N)]))
           for s, M, i, st, N in mem if not (out / "raw" / "D" / "mem" / f"{s}_N{N}_M{M}_{st}_{i}.json").exists()]
    print(f"D memory: {len(mem)} jobs, one at a time", flush=True)
    rc.update(X.run_jobs(mem, 1, out / "logs"))
    report(out)
    X.crashed(rc)


# ---------------------------------------------------------------- report

def _load(f):
    return json.load(open(f))


def _slope(Ms, ys):
    ok = [(m, y) for m, y in zip(Ms, ys) if y is not None and y > 0]
    if len(ok) < 2:
        return None
    m, y = np.log([a for a, _ in ok]), np.log([b for _, b in ok])
    return float(np.polyfit(m, y, 1)[0])


def report(out):
    out = Path(out)
    L = [f"# Experiment 3 v3 -- performance of the state-based gradient ({out.name})", "",
         "Task loss only (state, stability and keepout penalties off; workspace projection and snap rule as in "
         "training). exact = state-based gradient (online), frozen = frozen tangent (reverse). Each scene in its "
         "batch's Python / NumPy (S: 3.13 / 2.4, P: 3.14 / 2.5).", ""]
    # train check
    tc = out / "raw" / "train_check.json"
    L += ["## A.1 -- rerun of ours with the iterates stored", ""]
    if tc.exists():
        chk = _load(tc)
        L += [f"Accepted iterates' RMS against the v3 batch (tolerance {chk['tol_m']:g} m): "
              + ("**every run reproduces**" if chk["all_pass"] else "**SOME RUNS DIFFER**"), "",
              "| scene | seed | iterates (batch) | max diff [m] | stop | first RMS [mm] | same |", "|---|---|---|---|---|---|---|"]
        for r in chk["runs"]:
            L.append(f"| {r['scene']} | {r['seed']} | {r['n_iterates']} ({r['n_iterates_batch']}) | "
                     f"{X._fmt(r['max_abs_diff_m'], '{:.1e}')} | {r['stop']} | {', '.join(map(str, r['first_rms_mm']))} | "
                     f"{'yes' if r['pass'] else 'NO'} |")
    else:
        L.append("(not run yet)")
    # A
    A_rows, A_fd = [], []
    for f in sorted((out / "raw" / "A").glob("*.json")):
        rec = _load(f)
        for r in rec["rows"]:
            A_rows.append({"scene": rec["scene"], "seed": rec["seed"], "n_iterates": rec["n_iterates"], **r})
        for r in rec["fd"]:
            for d in r.get("dirs", []):
                A_fd.append({"scene": rec["scene"], "seed": rec["seed"], "iterate": r["iterate"], "last": r["last"],
                             "tight_rms": r.get("tight_rms"), "tight_rel_diff": r.get("tight_rel_diff"),
                             **{k: v for k, v in d.items() if not k.startswith("branch_checks")}})
            if not r.get("dirs"):
                A_fd.append({"scene": rec["scene"], "seed": rec["seed"], "iterate": r["iterate"], "last": r["last"],
                             "ok": False, "reason": r.get("tight_reason")})
    X._write_csv(out / "A_iterates.csv", A_rows)
    X._write_csv(out / "A_fd.csv", A_fd)
    L += ["", "## A -- bias along the training (training tolerance)", ""]
    if A_rows:
        ok = [r for r in A_rows if r.get("ok")]
        bands = ((30e-3, np.inf), (10e-3, 30e-3), (3e-3, 10e-3), (1e-3, 3e-3), (0.0, 1e-3))
        L += ["Per scene and task-error band: median [min, max] over iterates and seeds.", "",
              "| scene | task error [mm] | points | rel diff | angle [deg] | inner product < 0 | max_k ‖D_k‖ |",
              "|---|---|---|---|---|---|---|"]
        for scene in SCENES:
            for lo, hi in bands:
                g = [r for r in ok if r["scene"] == scene and lo <= r["rms"] < hi]
                if not g:
                    continue
                L.append(f"| {scene} | {lo * 1e3:g}-{'' if not np.isfinite(hi) else f'{hi * 1e3:g}'} | {len(g)} | "
                         f"{X._median_range([r['rel_diff'] for r in g])} | "
                         f"{X._median_range([r['angle_deg'] for r in g], '{:.1f}')} | "
                         f"{sum(r['inner_sign'] < 0 for r in g)} | {X._median_range([r['max_D'] for r in g])} |")
        L += ["", "Per iterate (median [min, max] over seeds; the last accepted iterate separately):", "",
              "| scene | iterate | seeds | task error [mm] | rel diff | angle [deg] | min stiffness eig |",
              "|---|---|---|---|---|---|---|"]
        for scene in SCENES:
            for i in list(A_ITERS) + ["last"]:
                g = [r for r in ok if r["scene"] == scene and (r["last"] if i == "last" else (r["iterate"] == i and not r["last"]))]
                if not g:
                    continue
                L.append(f"| {scene} | {i} | {len(g)} | {X._median_range([r['rms'] * 1e3 for r in g])} | "
                         f"{X._median_range([r['rel_diff'] for r in g])} | "
                         f"{X._median_range([r['angle_deg'] for r in g], '{:.1f}')} | "
                         f"{X._median_range([r['min_eig'] for r in g])} |")
        g0 = {(r["scene"], r["seed"]): r["gnorm_exact"] for r in ok if r["iterate"] == 0}
        van = [r for r in ok if r["gnorm_exact"] < VANISHING * g0.get((r["scene"], r["seed"]), np.inf)]
        L += ["", f"Exact gradient vanishing (< {VANISHING:g} x the initialization's; relative difference undefined there): "
              + ("; ".join(f"{r['scene']} s{r['seed']} it {r['iterate']} (|g| {r['gnorm_exact']:.1e}, frozen {r['gnorm_frozen']:.1e}, "
                           f"{r['rms'] * 1e3:.2f} mm, angle {r['angle_deg']:.0f} deg)" for r in van) if van else "none")]
        bad = [r for r in A_rows if not r.get("ok")]
        L += ["", "Failed evaluations: " + ("; ".join(f"{r['scene']} s{r['seed']} it {r['iterate']}: {r.get('reason')}"
                                                     for r in bad) if bad else "none")]
        fdok = [r for r in A_fd if r.get("fd") is not None]
        L += ["", "Central differences (h = 1e-6, Newton tolerance x 1e-3, 4 directions) at iterates 1, 3, 8 and "
              "the last: relative error of the directional derivative, median [min, max] over the directions (and seeds) whose "
              "perturbed rollouts stay on the base branch.", "",
              "| scene | iterate | directions | exact | frozen | off-branch / failed |", "|---|---|---|---|---|---|"]
        for scene in SCENES:
            for i in list(A_FD_ITERS) + ["last"]:
                g = [r for r in A_fd if r["scene"] == scene and (r["last"] if i == "last" else (r["iterate"] == i and not r["last"]))]
                if not g:
                    continue
                v = [r for r in g if r.get("fd") is not None]
                sb = [r for r in v if r.get("same_branch")]
                L.append(f"| {scene} | {i} | {len(sb)} | {X._median_range([r['exact_relerr'] for r in sb], '{:.1e}')} | "
                         f"{X._median_range([r['frozen_relerr'] for r in sb])} | "
                         f"{len(v) - len(sb)} / {len(g) - len(v)} |")
        _ = fdok
    else:
        L.append("(not run yet)")
    # B
    B = [_load(f) for f in sorted((out / "raw" / "B").glob("*/M*/s*.json"))]
    by = {(r["scene"], r["seed"], r["M"]): r for r in B}
    B_rows = []
    for r in B:
        row = {"scene": r["scene"], "seed": r["seed"], "M": r["M"], "ok": r.get("ok"), "reason": r.get("reason", ""),
               "iterate": r.get("iterate"), "rms_training": r.get("rms_training")}
        if r.get("ok"):
            fa = r["frozen"]
            row.update(rms=r["rms"], snaps=r["snaps"], newton_iterations_per_step=r["newton_iterations"] / r["M"],
                       max_substeps=r.get("max_substeps"), descents=r.get("descents"),
                       gnorm_exact=r["gnorm_exact"], gnorm_frozen=r["gnorm_frozen"], rel_diff=r["rel_diff"],
                       angle_deg=r["angle_deg"], inner_sign=r["inner_sign"], max_D=r["max_D"],
                       max_D_step=r["max_D_step"], min_eig=r["min_eig"], max_dD=fa["max_dD"], bound=fa["bound"],
                       bias_actual=fa["bias_actual"], bound_over_actual=fa["bound_over_actual"],
                       bound_holds=fa["bound_holds"], reconstruct_state_rel=fa["reconstruct_state_rel"],
                       clipped_entries=fa["clipped_entries"])
            fds = [d for d in r["dirs"] if d["fd"] is not None and d["same_branch"]]
            row.update(fd_dirs=len(fds), off_branch=sum(not d["same_branch"] for d in r["dirs"]),
                       exact_relerr_med=float(np.median([d["exact_relerr"] for d in fds])) if fds else None,
                       exact_relerr_max=float(np.max([d["exact_relerr"] for d in fds])) if fds else None,
                       frozen_relerr_med=float(np.median([d["frozen_relerr"] for d in fds])) if fds else None)
            ref = by.get((r["scene"], r["seed"], max(B_MS)))
            fz = out / "raw" / "B" / r["scene"] / f"M{r['M']}" / f"s{r['seed']}.npz"
            fr = out / "raw" / "B" / r["scene"] / f"M{max(B_MS)}" / f"s{r['seed']}.npz"
            if ref is not None and ref.get("ok") and fz.exists() and fr.exists():
                with np.load(fz) as a, np.load(fr) as b:
                    row["bias_vs_M400"] = float(np.linalg.norm(a["bias"] - b["bias"]) / np.linalg.norm(b["bias"]))
                    row["grad_vs_M400"] = float(np.linalg.norm(a["g_exact"] - b["g_exact"]) / np.linalg.norm(b["g_exact"]))
                    row["final_node_vs_M400_mm"] = float(1e3 * np.linalg.norm(a["X_final"] - b["X_final"], axis=1).max())
        B_rows.append(row)
    B_rows.sort(key=lambda r: (SCENES.index(r["scene"]), r["seed"], r["M"]))
    for r in B_rows:
        same = [x for x in B_rows if (x["scene"], x["seed"]) == (r["scene"], r["seed"])]
        r["max_D_slope_vs_M"] = _slope([x["M"] for x in same], [x.get("max_D") for x in same])
        d = {x["M"]: x.get("max_D") for x in same}
        r["max_D_ratio_400_200"] = d[400] / d[200] if d.get(400) and d.get(200) else None
    X._write_csv(out / "B_refinement.csv", B_rows)
    L += ["", "## B -- refinement in mid-training (Newton tolerance x 1e-3)", ""]
    if B_rows:
        L += ["Point: S at the initialization, P at the first accepted iterate with a task error below 10 mm. "
              "Δ = frozen − exact (parameter space). max ‖D_k‖ (r) with r = max ‖D_k‖(400) / max ‖D_k‖(200): "
              f"≥ {PROPORTIONAL_RATIO:g} means it still grows in proportion to M (Proposition 3 does not apply). "
              "Final shape vs M = 400: largest node distance. Central differences over the same-branch directions.", "",
              "| scene | seed | M | iterate | task error [mm] | rel diff | angle [deg] | ‖Δ_M−Δ_400‖/‖Δ_400‖ | "
              "final shape vs M=400 [mm] | max ‖D_j−D_k‖ | bound / actual | max ‖D_k‖ (r) | exact vs fd (median, max) | "
              "frozen vs fd | off-branch |",
              "|" + "---|" * 15]
        for r in B_rows:
            if not r["ok"]:
                L.append(f"| {r['scene']} | {r['seed']} | {r['M']} | {X._fmt(r['iterate'], '{}')} | FAILED: {r['reason']} |"
                         + " |" * 10)
                continue
            L.append(f"| {r['scene']} | {r['seed']} | {r['M']} | {r['iterate']} | {r['rms'] * 1e3:.2f} | {r['rel_diff']:.3f} | "
                     f"{r['angle_deg']:.1f} | {X._fmt(r.get('bias_vs_M400'))} | {X._fmt(r.get('final_node_vs_M400_mm'), '{:.2f}')} | "
                     f"{r['max_dD']:.3g} | {r['bound_over_actual']:.3g} | {r['max_D']:.3g} ({X._fmt(r['max_D_ratio_400_200'], '{:.2f}')}) | "
                     f"{X._fmt(r['exact_relerr_med'], '{:.1e}')}, {X._fmt(r['exact_relerr_max'], '{:.1e}')} | "
                     f"{X._fmt(r['frozen_relerr_med'])} | {r['off_branch']} |")
        ok = [r for r in B_rows if r["ok"]]
        prop = sorted({(r["scene"], r["seed"]) for r in ok if (r["max_D_ratio_400_200"] or 0) >= PROPORTIONAL_RATIO})
        L += ["", "Bound holds in every run: " + str(all(r["bound_holds"] for r in ok)),
              "", "max ‖D_k‖ grows in proportion to M (Proposition 3 does not apply): "
              + (", ".join(f"{s} s{sd}" for s, sd in prop) if prop else "nowhere"),
              "", "Failed rollouts: " + ("; ".join(f"{r['scene']} s{r['seed']} M{r['M']}: {r['reason']}"
                                                  for r in B_rows if not r["ok"]) or "none")]
    else:
        L.append("(not run yet)")
    L += c_report(out)
    L += d_report(out)
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print(f"report -> {out}/summary.md", flush=True)


def c_report(out):
    rows = []
    for f in sorted((out / "raw" / "C").glob("*.json")):
        r = _load(f)
        rows.append({"N": r["N"], "M": r["M"], "impl": r["impl"], "ok": r["ok"], "time_s": r["time"],
                     "n_dof": r["dims"]["n_dof"], "N_free": r["dims"]["N_free"],
                     **{f"tm_{k}": v for k, v in r["tracemalloc"].items()},
                     **{f"theory_{k}": v for k, v in r["theory_bytes"].items()}})
    mech = {(r["N"], r["M"]): r["tm_peak_total"] for r in rows if r["impl"] == "mech"}
    for r in rows:
        b = mech.get((r["N"], r["M"]))
        r["tm_peak_above_mech"] = None if b is None else r["tm_peak_total"] - b
    rows.sort(key=lambda r: (r["N"], r["M"], X.D_IMPLS.index(r["impl"])))
    X._write_csv(out / "C_memory.csv", rows)
    L = ["", "## C -- peak memory against M and N (P1, gripper at rest, seed 0; tracemalloc after the setup, MiB)", ""]
    if not rows:
        return L + ["(not run yet)"]
    mib = lambda b: X._fmt(None if b is None else b / 2 ** 20, "{:.2f}")
    L += ["| N | M | impl | peak | above rollout without gradient | theory | ok |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['N']} | {r['M']} | {r['impl']} | {mib(r['tm_peak_total'])} | {mib(r['tm_peak_above_mech'])} | "
          f"{mib(r['theory_total'])} | {r['ok']} |" for r in rows]
    return L


def d_report(out):
    rows = []
    for f in sorted((out / "raw" / "D" / "acc").glob("*.json")):
        r = _load(f)
        for tag in ("train_tol", "tight"):
            t = r.get(tag) or {}
            fds = [d for d in t.get("dirs", []) if d.get("fd") is not None]
            rows.append({"part": "accuracy", "scene": r["scene"], "seed": r["seed"], "setting": r["setting"],
                         "tolerance": tag, "M": r.get("M"), "N": 31, "iterate": r.get("iterate"),
                         "ok": t.get("ok", r.get("ok")), "reason": t.get("reason", r.get("reason")),
                         "covered": t.get("covered"), "not_covered": t.get("not_covered"),
                         **{k: t.get(k) for k in ("rel_diff", "angle_deg", "carry_over_source", "carry_max", "source_max",
                                                  "newton_iterations_bptt_forward", "newton_iterations_ours", "solves",
                                                  "fallback_steps", "regularized_iterations")},
                         "fd_bptt_relerr_med": float(np.median([d["bptt_relerr"] for d in fds])) if fds and "bptt_relerr" in fds[0] else None,
                         "fd_ours_relerr_med": float(np.median([d["exact_relerr"] for d in fds])) if fds else None})
    for f in sorted((out / "raw" / "D" / "mem").glob("*.json")):
        r = _load(f)
        rows.append({"part": "memory", "scene": r["scene"], "seed": 0, "setting": r["setting"], "M": r["M"], "N": r["N"],
                     "impl": r["impl"], "ok": r["ok"], "covered": r.get("covered"), "over_cap": r.get("over_cap"),
                     "not_covered": r.get("not_covered"), "reason": r.get("reason"),
                     "peak_MiB": r["tracemalloc"]["peak_total"] / 2 ** 20,
                     "time_s": r["time"], "rel_diff": r.get("rel_diff"), "newton_iterations": r.get("newton_iterations")})
    for f in sorted((out / "raw" / "D" / "time").glob("*.json")):
        r = _load(f)
        for k, v in r["impls"].items():
            rows.append({"part": "time", "scene": r["scene"], "seed": 0, "setting": r["setting"], "M": r["M"], "N": 31,
                         "impl": k, "ok": v["ok"], "time_median_s": v["median"], "time_iqr_s": v["iqr"],
                         "loadavg_before": r["loadavg_before"][0]})
    X._write_csv(out / "D_bptt.csv", rows)
    L = ["", "## D -- vanilla BPTT through every Newton iteration", ""]
    if not rows:
        return L + ["(not run yet)"]
    acc = [r for r in rows if r["part"] == "accuracy"]
    if acc:
        L += ["Accuracy at the native M (S1 at the initialization, P at the point of B), median [min, max] over seeds. "
              "(a) first-order prediction, (b) Newton from the previous equilibrium.", "",
              "| scene | setting | tolerance | covered | BPTT vs ours | angle [deg] | carried adjoint / loss source | "
              "Newton it (BPTT fwd / ours) | BPTT vs fd | ours vs fd |", "|" + "---|" * 10]
        for scene in D_SCENES:
            for st in D_SETTINGS:
                for tag in ("train_tol", "tight"):
                    g = [r for r in acc if (r["scene"], r["setting"], r["tolerance"]) == (scene, st, tag)]
                    if not g:
                        continue
                    c = [r for r in g if r.get("rel_diff") is not None]
                    L.append(f"| {scene} | {st} | {'training' if tag == 'train_tol' else 'x1e-3'} | {len(c)}/{len(g)} | "
                             f"{X._median_range([r['rel_diff'] for r in c], '{:.1e}')} | "
                             f"{X._median_range([r['angle_deg'] for r in c], '{:.2g}')} | "
                             f"{X._median_range([r['carry_over_source'] for r in c], '{:.1e}')} | "
                             f"{X._median_range([r['newton_iterations_bptt_forward'] for r in g], '{:.0f}')} / "
                             f"{X._median_range([r['newton_iterations_ours'] for r in g], '{:.0f}')} | "
                             f"{X._median_range([r['fd_bptt_relerr_med'] for r in c], '{:.1e}')} | "
                             f"{X._median_range([r['fd_ours_relerr_med'] for r in c], '{:.1e}')} |")
        nc = [r for r in acc if r.get("covered") is False]
        L += ["", "No BPTT gradient: " + ("; ".join(
            f"{r['scene']} s{r['seed']} {r['setting']} {'training' if r['tolerance'] == 'train_tol' else 'x1e-3'}: "
            + (", ".join(f"step {k} {why}" for k, why in r["not_covered"][:2]) if r["not_covered"] else f"rollout failed ({r['reason']})")
            for r in nc) if nc else "none")]
    mem = [r for r in rows if r["part"] == "memory"]
    if mem:
        L += ["", "Peak memory (seed 0, tracemalloc after the setup, MiB) and wall time of that run (s):", "",
              "n.c.: not covered (a step with substeps, a descent, ...: memory of the whole forward tape, no gradient); "
              "failed: the rollout failed at that step (memory up to there).", "",
              "| scene | N | M | setting | rollout only | ours (online) | BPTT | BPTT, Hessians reassembled | BPTT vs ours |",
              "|---|---|---|---|---|---|---|---|---|"]
        keys = sorted({(r["scene"], r["N"], r["M"], r["setting"]) for r in mem},
                      key=lambda k: (D_SCENES.index(k[0]), k[1], k[3], k[2]))
        for k in keys:
            by = {r["impl"]: r for r in mem if (r["scene"], r["N"], r["M"], r["setting"]) == k}
            cell = lambda i: ("" if i not in by else
                              f"> {by[i]['peak_MiB']:.0f} (stopped at the tape cap)" if by[i].get("over_cap") else
                              f"{by[i]['peak_MiB']:.1f} ({by[i]['time_s']:.1f})"
                              + (f" failed ({by[i]['reason']})" if not by[i]["ok"] else
                                 " n.c." if by[i].get("covered") is False else ""))
            L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {cell('mech')} | {cell('online')} | {cell('bptt')} | "
                     f"{cell('bptt_iterates')} | {X._fmt((by.get('bptt') or {}).get('rel_diff'), '{:.1e}')} |")
    tm = [r for r in rows if r["part"] == "time"]
    if tm:
        L += ["", f"Time, rollout + gradient (seed 0, one process, BLAS threads 1, median of {D_REPEATS}, s):", "",
              "| scene | setting | M | ours | BPTT | BPTT / ours | BPTT reassembled | reassembled / ours | load |",
              "|---|---|---|---|---|---|---|---|---|"]
        keys = sorted({(r["scene"], r["setting"], r["M"]) for r in tm}, key=lambda k: (D_SCENES.index(k[0]), k[1], k[2]))
        for k in keys:
            by = {r["impl"]: r for r in tm if (r["scene"], r["setting"], r["M"]) == k}
            o = by["online"]["time_median_s"]
            L.append(f"| {k[0]} | {k[1]} | {k[2]} | {o:.2f} | {by['bptt']['time_median_s']:.2f} | "
                     f"{by['bptt']['time_median_s'] / o:.2f} | {by['bptt_iterates']['time_median_s']:.2f} | "
                     f"{by['bptt_iterates']['time_median_s'] / o:.2f} | {by['online']['loadavg_before']:.2f} |")
    inv = out / "raw" / "D" / "investigate_S1_M50_b.json"
    if inv.exists():
        r = _load(inv)
        a, b = r["train_tol"], r["tight"]
        L += ["", "Item 6 -- setting (b), S1, M = 50 (raw/D/investigate_S1_M50_b.json): BPTT vs ours "
              f"{X._fmt(a.get('rel_diff'), '{:.1e}')} at the training tolerance ({a['newton_iterations']} Newton iterations), "
              f"{X._fmt(b.get('rel_diff'), '{:.1e}')} at x1e-3 ({b['newton_iterations']})."]
        w = a.get("worst_step")
        if w:
            it = w["iterations"]
            L += [f"Largest growth of the carried adjoint in one step: x{w['growth']:.1e} at step {w['step']} "
                  f"({len(it)} iterations, Hessian indefinite in {sum(x['n_negative'] > 0 for x in it)}, step lengths "
                  f"{min(x['alpha'] for x in it):.2g}-{max(x['alpha'] for x in it):.2g}); per iteration, adjoint vs central "
                  "differences of the iteration map (step length fixed): relative difference median "
                  f"{np.median([abs(x['adjoint_dir'] - x['fd_dir']) / max(abs(x['fd_dir']), 1e-300) for x in it]):.1e}."]
            for sg in a.get("segments", []):
                if sg.get("ok"):
                    L.append(f"Segment steps {sg['k0']}-{sg['k0'] + sg['nseg'] - 1} against the simulator: BPTT {sg['rows'][0]['bptt']:.2e}, "
                             "central differences " + ", ".join(f"{x['fd']:.1e} (h={x['h']:.0e})" for x in sg["rows"]) + ".")
    return L


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "A", "B", "C", "D", "report"):
        p = sub.add_parser(name)
        p.add_argument("--dir", required=True, type=Path)
        if name == "report":
            continue
        p.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
        p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
        p.add_argument("--workers", type=int, default=10)
        if name in ("A", "B"):
            p.add_argument("--force", action="store_true", help="go on although the training rerun differs")
        if name == "A":
            p.add_argument("--job", nargs=2, metavar=("SCENE", "SEED"))
        if name == "B":
            p.add_argument("--Ms", type=int, nargs="+", default=list(B_MS))
            p.add_argument("--job", nargs=3, metavar=("SCENE", "SEED", "M"))
        if name == "C":
            p.add_argument("--Ns", type=int, nargs="+", default=list(C_NS))
            p.add_argument("--Ms", type=int, nargs="+", default=list(C_MS))
            p.add_argument("--job", nargs=3, metavar=("N", "M", "IMPL"))
            p.add_argument("--prepare-job", dest="prepare_job", metavar="N")
        if name == "D":
            p.set_defaults(scenes=list(D_SCENES))
            p.add_argument("--force", action="store_true")
            p.add_argument("--job", nargs="+", help="acc SCENE SEED SETTING | mem SCENE M IMPL SETTING N | investigate")
            p.add_argument("--time", action="store_true", help="the timing (nothing else may run)")
            p.add_argument("--time-job", dest="time_job")
    args = ap.parse_args()
    {"train": cmd_train, "A": cmd_A, "B": cmd_B, "C": cmd_C, "D": cmd_D, "report": lambda a: report(a.dir)}[args.cmd](args)


if __name__ == "__main__":
    main()
