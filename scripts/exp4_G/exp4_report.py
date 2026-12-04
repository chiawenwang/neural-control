"""Experiment 4: the paper's data files and the summary, read from the run files only.

    python scripts/exp4_G/exp4_report.py --directory runs/exp4_G/v1_<stamp>

Writes ``paper_data/`` (whitespace-separated, one header line, for \\pgfplotstableread),
``summary.md`` and ``design.md`` in the batch directory.  Every number comes from the
run records (``*.json`` / ``*.npz``); nothing is typed in.

Method names: ``local_greedy``, ``local_lbfgs`` (rates, state gradient, L-BFGS, from the
scene's inits), ``aimed`` (end pose aimed at the designed one, no optimization), and
``<rule>_<refiner><tag>`` for the global stage (rule: rrt_blind, rrt_aware, kpiece_blind,
kpiece_aware; refiner: greedy, lbfgs; tag: see VARIANTS -- query loss_only / sides_first,
refinement old / fixed, roadmap selection by the full descriptor or the peg sides).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENES = {"Same": "S1", "Other": "S2", "Snap": "S2"}
STARTS = {"Same": "pegs", "Other": "weave", "Snap": "weave"}
RULES = ("rrt_blind", "rrt_aware", "kpiece_blind", "kpiece_aware")
REFINERS = {"greedy": "greedy", "lbfgs": "state_lbfgs"}
SOLVE = 2.5e-3
R_GRID = (1, 3, 5, 7, 9, 11, 14, 17, 20, 24, 29, 36, 43, 53, 64, 78, 94, 114, 138, 168, 204, 247, 300)
SEEDS = range(5)


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def fnum(v, nd=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "nan"
    if isinstance(v, (bool, np.bool_)):
        return str(int(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.{nd}g}"


def write_dat(path, header, rows):
    with open(path, "w") as f:
        f.write(" ".join(header) + "\n")
        for r in rows:
            f.write(" ".join(fnum(v) if not isinstance(v, str) else v for v in r) + "\n")


# ------------------------------------------------------------------ runs

class Run:
    """One run of a method on a scene and seed: its summary, arrays and costs."""

    def __init__(self, scene, method, seed, summary, npz, glob_rec=None):
        self.scene, self.method, self.seed = scene, method, seed
        self.s, self.z, self.g = summary, npz, glob_rec

    @property
    def ok(self):
        return self.s is not None

    @property
    def final_rms(self):
        return None if not self.ok else self.s.get("final_rms")

    @property
    def solved_plain(self):
        """Final motion admissible and below 2.5 mm (without the robustness replays)."""
        return bool(self.ok and self.s.get("final_ok") and self.s.get("admissible")
                    and self.final_rms is not None and self.final_rms < SOLVE)

    @property
    def solved_robust(self):
        return bool(self.ok and self.s.get("solved") and self.s.get("robust") is not False)

    @property
    def fine_replays(self):
        return 0 if self.g is None else int(self.g["fine_replays"])

    @property
    def coarse_steps(self):
        return 0 if self.g is None else int(self.g["build"]["coarse_steps"])

    @property
    def coarse_wall(self):
        return 0.0 if self.g is None else float(self.g["build"]["wall"])

    def curve(self):
        """``(rollouts, rms)`` of every admissible evaluation, the global replays first."""
        r, e = [], []
        if self.g is not None:
            for i, c in enumerate(self.g["candidates"], 1):
                if c["replay"]["ok"]:
                    r.append(float(i))
                    e.append(c["replay"]["rms"])
        if self.z is not None:
            off = self.fine_replays
            rr = np.asarray(self.z["eval_rollouts"], float) + off
            ee = np.asarray(self.z["eval_rms"], float)
            ok = np.asarray(self.z["eval_ok"], bool) & np.isfinite(ee)
            if "greedy" in self.method:              # greedy: rollouts = env steps / M, first = start
                rr = np.maximum(rr, off + (1.0 if self.g is None else 0.0))
            r += list(rr[ok])
            e += list(ee[ok])
        return np.asarray(r), np.asarray(e)

    def best_so_far(self, grid=R_GRID):
        r, e = self.curve()
        out = []
        for g in grid:
            m = e[r <= g + 1e-9]
            out.append(float(m.min()) if m.size else np.nan)
        return np.asarray(out)

    def rollouts_to(self, thr):
        r, e = self.curve()
        hit = np.flatnonzero(e <= thr)
        return float(r[hit[0]]) if hit.size else None

    @property
    def branch(self):
        return (self.s or {}).get("branch") or {}

    @property
    def total_rollouts(self):
        if not self.ok:
            return self.fine_replays or None
        return float(self.s.get("rollouts", 0)) + self.fine_replays


def load_local(base, scene, method, seed):
    T = SCENES[scene]
    stem = {"local_lbfgs": f"{T}_rates_state_lbfgs_s{seed}", "local_greedy": f"{T}_greedy_state_greedy_s{seed}",
            "aimed": f"{T}_endpose20aimed_state_none_s{seed}",
            "local_lbfgs_wsr": f"{T}_rates_state_lbfgs_wsr_s{seed}",
            "local_greedy_wsr": f"{T}_greedy_state_greedy_wsr_s{seed}"}[method]
    s = jload(base / scene / f"{stem}.json")
    z = np.load(base / scene / f"{stem}.npz") if s is not None else None
    return Run(scene, method, seed, s, z)


def load_global(base, scene, rule, refiner, seed, tag=""):
    T = SCENES[scene]
    g = jload(base / scene / "global" / f"{T}_{rule}_{REFINERS[refiner]}{tag}_s{seed}.json")
    if g is None:
        return None
    s = z = None
    loc = (g.get("local") or {}).get("summary")
    if loc:
        s = jload(loc)
        z = np.load(Path(loc).with_suffix(".npz")) if s is not None else None
    return Run(scene, f"{rule}_{refiner}{tag}", seed, s, z, g)


#: Global variants by run-name tag: (query, refinement, roadmap selection label).
#: refinement: old (A3), fixed (F4/F5: freeze at the last descriptor change, greedy inside the workspace;
#: L-BFGS in the config's record mode), fixed_reject (W: L-BFGS --workspace reject, both with the box
#: widened to the start pose and the initialization).
VARIANTS = {"": ("sides_first", "old", "full"), "_loss": ("loss_only", "old", "full"),
            "_fix": ("sides_first", "fixed", "full"), "_loss_fix": ("loss_only", "fixed", "full"),
            "_sides_fix": ("sides_first", "fixed", "sides"), "_sides_loss_fix": ("loss_only", "fixed", "sides"),
            "_fix_wsr": ("sides_first", "fixed_reject", "full"),
            "_loss_fix_wsr": ("loss_only", "fixed_reject", "full")}
#: phase G: freeze at the last change of the peg sides, reject mode (per-scene box), three queries
for _sel, _pre in (("full", ""), ("sides", "_sides")):
    for _q, _short in (("descriptor_first", "df"), ("sides_first", "sf"), ("loss_only", "lo")):
        VARIANTS[f"{_pre}_G_{_short}"] = (_q, "sidesfreeze_reject", _sel)
LOCAL = ("local_greedy", "local_lbfgs", "aimed", "local_greedy_wsr", "local_lbfgs_wsr")
#: the angle controls of the gripper (columns 9-11 of a command): azimuth theta = yaw, elevation
#: phi = pitch, gamma = roll about the gripper axis (the code calls it "yaw")
ANGLES = ("yaw", "pitch", "roll")


WITH_W = True               # phase W (workspace enforced, tags/methods *_wsr); off with --without-W
WITH_G = True               # phase G (tags *_G_*); off with --without-G


def included(scene, rule, refiner, tag):
    """The global runs of the finished phases: on Other every rule, refiner and variant (A3, A3b with
    the B5 Other runs as its target-sides-first arm, F4, F5); on Snap the A3 L-BFGS runs and the
    F4/F5 reruns.  Not included: B7 (invalid margin), B5 on Snap / Same."""
    if tag not in VARIANTS:
        return False
    if tag.endswith("_wsr"):
        return WITH_W and scene == "Other" and rule in ("rrt_blind", "kpiece_blind")
    if "_G_" in tag:
        return WITH_G and scene == "Other" and rule in ("rrt_blind", "rrt_aware")
    if scene == "Other":
        return True
    if scene == "Snap":
        return refiner == "lbfgs" and (tag != "" or rule in ("rrt_blind", "kpiece_aware"))
    return False


def collect(base):
    runs = {}
    for scene in SCENES:
        for m in LOCAL:
            if m.endswith("_wsr") and not WITH_W:
                continue
            rs = [load_local(base, scene, m, s) for s in SEEDS]
            if any(r.ok for r in rs):
                runs[scene, m] = rs
        for rule in RULES:
            for ref in REFINERS:
                for tag in VARIANTS:
                    if not included(scene, rule, ref, tag):
                        continue
                    rs = [load_global(base, scene, rule, ref, s, tag) for s in SEEDS]
                    rs = [r for r in rs if r is not None]
                    if rs:
                        runs[scene, f"{rule}_{ref}{tag}"] = rs
    return runs


def split_method(m):
    """``(rule, refiner, tag)`` of a global method name, or None for a local one."""
    for rule in RULES:
        for ref in REFINERS:
            pre = f"{rule}_{ref}"
            if m.startswith(pre) and m[len(pre):] in VARIANTS:
                return rule, ref, m[len(pre):]
    return None


def method_order(methods):
    first = list(LOCAL)
    rest = [f"{r}_{f}{t}" for t in VARIANTS for r in RULES for f in REFINERS]
    return [m for m in first + rest if m in methods]


def target_label(base):
    """The descriptor label of the (shared) target shape, computed on the Other scene's rod."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_shape as S
    import branch_descriptor as BD
    cfg = S.experiment_config(base / "config" / "task_Other.yaml")
    env, cp = S.make_env(cfg)
    shape = np.load(base / "Other" / "targets" / "S2.npz")["shape"]
    q = np.array(cp["q"], float)
    q[:env.n_pos] = shape.ravel()
    return BD.label(BD.descriptor(env, q))


ANGLE_LIMITS = None          # (lo, hi) of the gripper angles from the scene config (set in main)


def angle_excess(r):
    """Largest excess [rad] of the final motion's yaw, pitch, roll over the workspace angle limits."""
    A = np.asarray(r.z["U_final"], float)[:, 9:12]
    lo, hi = ANGLE_LIMITS
    return [float(v) for v in np.max(np.maximum(A - hi, 0.0) + np.maximum(lo - A, 0.0), axis=0)]


def table_workspace(runs, out):
    """Record mode (the v2 config) next to reject mode (W), per run: final RMS, robust, angle excess."""
    pairs = []
    for sc in SCENES:
        pairs += [(sc, m, f"{m}_wsr") for m in ("local_greedy", "local_lbfgs")]
    for rule in ("rrt_blind", "kpiece_blind"):
        for ref in REFINERS:
            for t in ("_fix", "_loss_fix"):
                pairs.append(("Other", f"{rule}_{ref}{t}", f"{rule}_{ref}{t}_wsr"))
    rows, agg = [], []
    for sc, a, b in pairs:
        ra, rb = runs.get((sc, a)) or [], runs.get((sc, b)) or []
        if not ra or not rb:
            continue
        da, db = {r.seed: r for r in ra}, {r.seed: r for r in rb}
        for sd in SEEDS:
            row = [sc, a, sd]
            for r in (da.get(sd), db.get(sd)):
                if r is None or not r.ok:
                    row += [None, None, None, None, None]
                else:
                    row += [None if r.final_rms is None else 1e3 * r.final_rms, int(r.solved_robust),
                            *(angle_excess(r) if r.z is not None else [None] * 3)]
            rows.append(row)
        agg.append([sc, a, len(ra), sum(r.solved_robust for r in ra), len(rb), sum(r.solved_robust for r in rb)])
    hdr = ["scene", "method", "seed"] + [f"{m}_{c}" for m in ("record", "reject")
                                         for c in ("rms", "robust", *[f"{x}_excess" for x in ANGLES])]
    write_dat(out / "table_workspace.dat", hdr, rows)
    write_dat(out / "table_workspace_summary.dat", ["scene", "method", "n_record", "robust_record", "n_reject",
                                                    "robust_reject"], agg)
    return hdr, rows, agg


def chosen_info(r, tlabel):
    """The chosen candidate of a global run: (has the exact target descriptor, replay RMS, final label)."""
    c = (r.g or {}).get("chosen")
    if not c:
        return None, None, None
    rep = r.g["candidates"][c["index"]]["replay"]
    return rep.get("final_desc") == tlabel, rep.get("rms"), rep.get("final_desc")


def sides_of(label):
    return None if not label else label.lower()


# ------------------------------------------------------------------ paper data

def table_local(runs, out):
    """Local methods per scene: solved, robust, RMS range, final peg sides per seed, and the runs whose
    final sides equal those the scene's initialization ends on ("branch never changes")."""
    rows = []
    for sc in SCENES:
        init_end = {r.seed: sides_of((r.branch.get("init_desc_seq") or [None])[-1])
                    for r in runs.get((sc, "local_lbfgs"), []) if r.ok}
        for m in LOCAL:
            rs = runs.get((sc, m)) or []
            if not rs:
                continue
            exc = np.array([angle_excess(r) for r in rs if r.ok and r.z is not None] or [[np.nan] * 3])
            fr = [r.final_rms for r in rs if r.final_rms is not None]
            fs = [sides_of((r.branch.get("final_desc_seq") or [None])[-1]) if r.ok else None for r in rs]
            kept = sum(1 for r, f in zip(rs, fs) if f is not None and f == init_end.get(r.seed))
            r25 = [v for v in (r.rollouts_to(SOLVE) for r in rs) if v is not None]
            rows.append([sc, m, len(rs), sum(r.solved_plain for r in rs), sum(r.solved_robust for r in rs),
                         1e3 * min(fr) if fr else None, 1e3 * max(fr) if fr else None,
                         ",".join(f or "-" for f in fs), ",".join(init_end.get(r.seed) or "-" for r in rs), kept,
                         float(np.median(r25)) if r25 else None, *np.nanmax(exc, axis=0)])
    write_dat(out / "table_local.dat", ["scene", "method", "n", "solved", "robust", "rms_min", "rms_max",
                                        "final_sides", "init_end_sides", "branch_kept", "r25_median",
                                        *[f"max_{a}_excess" for a in ANGLES]], rows)
    return rows


def table_global(runs, out, tlabel):
    """Global stage per scene, rule, refiner and variant, the per-run records, and the table
    conditional on the chosen candidate carrying the exact target descriptor."""
    rows, per_run, cond = [], [], []
    for (sc, m), rs in runs.items():
        sp = split_method(m)
        if sp is None:
            continue
        rule, ref, tag = sp
        q, fix, sel = VARIANTS[tag]
        fr = [r.final_rms for r in rs if r.final_rms is not None]
        ba = [chosen_info(r, tlabel)[0] for r in rs]
        r25 = [v for v in (r.rollouts_to(SOLVE) for r in rs) if v is not None]
        rows.append([sc, rule, ref, q, fix, sel, len(rs), sum(r.solved_plain for r in rs),
                     sum(r.solved_robust for r in rs), 1e3 * min(fr) if fr else None, 1e3 * max(fr) if fr else None,
                     sum(bool(b) for b in ba), float(np.median(r25)) if r25 else None])
        n = {(a, b): 0 for a in (1, 0) for b in (1, 0)}
        for r, b in zip(rs, ba):
            n[int(bool(b)), int(r.solved_robust)] += 1
            has, rep_rms, lab = chosen_info(r, tlabel)
            c = (r.g or {}).get("chosen") or {}
            per_run.append([sc, rule, ref, q, fix, sel, r.seed, int(r.solved_plain), int(r.solved_robust),
                            None if r.final_rms is None else 1e3 * r.final_rms, lab or "-",
                            None if rep_rms is None else 1e3 * rep_rms, int(bool(has)),
                            sides_of((r.branch.get("final_desc_seq") or [None])[-1]) or "-",
                            (r.branch.get("final_desc_seq") or ["-"])[-1], r.total_rollouts,
                            c.get("freeze_before"), r.fine_replays,
                            *(angle_excess(r) if r.ok and r.z is not None else [None] * 3),
                            r.branch.get("final_kappa_schur_min")])
        cond.append([sc, rule, ref, q, fix, sel, n[1, 1], n[1, 0], n[0, 1], n[0, 0]])
    key = lambda row: (list(SCENES).index(row[0]), row[4], row[3], row[5], RULES.index(row[1]), row[2])  # noqa: E731
    rows.sort(key=key)
    cond.sort(key=key)
    per_run.sort(key=lambda row: key(row) + (row[6],))
    hdr = ["scene", "rule", "refiner", "query", "refinement", "selection"]
    write_dat(out / "table_global.dat", hdr + ["n", "solved", "robust", "rms_min", "rms_max", "chosen_BA",
                                               "r25_median"], rows)
    write_dat(out / "table_global_runs.dat", hdr + ["seed", "solved", "robust", "final_rms", "chosen_final",
                                                    "chosen_replay_rms", "chosen_BA", "final_sides", "final_desc",
                                                    "rollouts", "freeze_before", "fine_replays",
                                                    *[f"{a}_excess" for a in ANGLES], "kappa_schur_min"], per_run)
    write_dat(out / "table_global_BA.dat", hdr + ["BA_solved", "BA_unsolved", "noBA_solved", "noBA_unsolved"], cond)
    return rows, per_run, cond


#: rows of table_main.dat: (label, scene-run key, workspace mode)
MAIN_ROWS = (("local_greedy", "local_greedy_wsr", "reject"), ("local_lbfgs", "local_lbfgs_wsr", "reject"),
             ("aimed", "aimed", "record"),
             ("rrt_blind+greedy", "rrt_blind_greedy_G_df", "reject"),
             ("rrt_blind+lbfgs", "rrt_blind_lbfgs_G_df", "reject"),
             ("rrt_aware_sides+greedy", "rrt_aware_greedy_sides_G_df", "reject"),
             ("rrt_aware_sides+lbfgs", "rrt_aware_lbfgs_sides_G_df", "reject"))


def box_check(base, runs):
    """Phase G: runs whose workspace box (recorded by train_shape) equals the per-scene box, the
    workspace widened to contain the start pose: ``(equal, different, without a refinement)``."""
    import train_shape as S
    cfg = S.experiment_config(base / "config" / "task_Other.yaml")
    lo, hi = S.workspace_bounds(cfg, 6)
    u0 = S.initial_control(cfg)[6:]
    box = (np.minimum(lo, u0), np.maximum(hi, u0))
    eq = ne = none = 0
    for (sc, m), rs in runs.items():
        if "_G_" not in m:
            continue
        for r in rs:
            wb = (r.s or {}).get("workspace_box")
            if wb is None:
                none += 1
            elif np.allclose(wb[0], box[0]) and np.allclose(wb[1], box[1]):
                eq += 1
            else:
                ne += 1
    return eq, ne, none, [np.asarray(b).round(4).tolist() for b in box]


def table_main(runs, out, tlabel):
    """The compact main table: robust solved per scene, and on Other the chosen candidates with the
    target descriptor, the median rollouts to 2.5 mm (global: fine replays + refinement, over the
    seeds that reached it) and the mean coarse steps of the roadmaps.  Global rows: query
    descriptor_first, reject mode; they were run on Other only (on Snap the global stage is the
    same computation, on Same it was not run)."""
    rows = []
    for label, key, mode in MAIN_ROWS:
        row = [label, mode]
        for sc in SCENES:
            rs = runs.get((sc, key)) or []
            row += [sum(r.solved_robust for r in rs) if rs else None, len(rs)]
        rs = runs.get(("Other", key)) or []
        glob_rows = bool(rs) and rs[0].g is not None
        r25 = [v for v in (r.rollouts_to(SOLVE) for r in rs) if v is not None]
        row += [sum(bool(chosen_info(r, tlabel)[0]) for r in rs) if glob_rows else None,
                float(np.median(r25)) if r25 else None, len(r25),
                float(np.mean([r.coarse_steps for r in rs])) if glob_rows else None]
        rows.append(row)
    hdr = ["method", "workspace"] + [f"{sc}_{c}" for sc in SCENES for c in ("robust", "n")] + \
          ["Other_chosen_BA", "Other_r25_median", "Other_r25_n", "Other_coarse_steps_mean"]
    write_dat(out / "table_main.dat", hdr, rows)
    return hdr, rows


def conv_files(runs, out):
    for (sc, m), rs in runs.items():
        B = np.array([r.best_so_far() for r in rs if r.ok or r.g is not None])
        if not len(B):
            continue
        rows = []
        coarse = np.mean([r.coarse_steps for r in rs])
        for j, g in enumerate(R_GRID):
            col = B[:, j]
            col = col[np.isfinite(col)]
            gm = float(np.exp(np.mean(np.log(col)))) * 1e3 if col.size == len(B) else np.nan
            rows.append([g, gm, int(col.size), coarse])
        write_dat(out / f"conv_{sc}_{m}.dat", ["r", "rms", "n_seeds", "coarse_steps"], rows)


def snap_files(runs, out):
    """Snap, L-BFGS (local and global): final RMS and the 4 perturbed replays per seed [mm]."""
    for (sc, m), rs in runs.items():
        if sc != "Snap" or "lbfgs" not in m:
            continue
        rows = []
        for r in rs:
            if not r.ok or r.final_rms is None:
                continue
            for rep in r.s.get("replay_rms") or []:
                rows.append([r.seed, 1e3 * r.final_rms, None if rep is None else 1e3 * rep])
        write_dat(out / f"snap_robust_{m}.dat", ["run", "final", "rep"], rows)


ROADMAP_RE = re.compile(r"roadmap_(\w+?)_(rrt_blind|rrt_aware|kpiece_blind|kpiece_aware)(_sides)?_s(\d+)\.json")


def coverage_files(base, out):
    """Coverage curves (mean over seeds) per rule and selection, and per roadmap the first extend
    reaching the target peg sides and the exact target descriptor."""
    info, first = {}, []
    for f in sorted((base / "roadmaps").glob("roadmap_*_s*.json")):
        m = ROADMAP_RE.match(f.name)
        if not m or m.group(1) != "weave":
            continue
        sel = "sides" if m.group(3) else "full"
        rec = jload(f)
        info.setdefault((m.group(2), sel), []).append(rec)
        first.append([m.group(2), sel, int(m.group(4)), rec.get("first_found_sides"), rec.get("first_found"),
                      rec["nodes"], rec["extends"], rec["coarse_steps"], rec["wall"], len(rec["descriptors"])])
    for (rule, sel), recs in info.items():
        n = min(len(r["log"]["iter"]) for r in recs)
        it = np.asarray(recs[0]["log"]["iter"][:n])
        nd = np.mean([r["log"]["n_desc"][:n] for r in recs], axis=0)
        ft = np.mean([np.asarray(r["log"]["found_target"][:n], float) for r in recs], axis=0)
        fs = np.mean([np.asarray(r["log"]["found_sides"][:n], float) for r in recs], axis=0)
        st = np.mean([r["log"]["steps"][:n] for r in recs], axis=0)
        idx = np.unique(np.r_[np.arange(0, n, max(1, n // 200)), n - 1])
        write_dat(out / f"coverage_{rule}{'_sides' if sel == 'sides' else ''}.dat",
                  ["iter", "n_desc", "found_target", "found_sides", "coarse_steps"],
                  [[int(it[i]), nd[i], ft[i], fs[i], st[i]] for i in idx])
    first.sort(key=lambda r: (RULES.index(r[0]), r[1], r[2]))
    write_dat(out / "coverage_first.dat", ["rule", "selection", "seed", "first_sides", "first_BA", "nodes",
                                           "extends", "coarse_steps", "wall", "n_desc"], first)
    return info, first


def nfl_files(base, out):
    res = {}
    for start in ("weave", "pegs"):
        rows = []
        for f in sorted((base / "nfl").glob(f"nfl_{start}_*.json")):
            rows += jload(f)["rows"]
        if not rows:
            continue
        counts = {}
        for r in rows:
            counts[r["descriptor"]] = counts.get(r["descriptor"], 0) + 1
        n = len(rows)
        items = sorted(counts.items(), key=lambda kv: -kv[1])
        write_dat(out / ("nfl_hist.dat" if start == "weave" else f"nfl_hist_{start}.dat"),
                  ["descriptor", "count", "mass"], [[d, c, c / n] for d, c in items])
        sides = {}
        for r in rows:
            k = "failed" if not r["ok"] else r["descriptor"].lower()
            sides[k] = sides.get(k, 0) + 1
        res[start] = {"n": n, "counts": dict(items), "sides": sides}
    return res


def margin_files(base, out):
    """The soft-mode analysis (scripts/exp4_G/soft_mode.py): start modes and the fold walk."""
    rec = jload(base / "margin" / "soft_mode_Snap_s4.json")
    walk = base / "margin" / "fold_walk_Snap_s4.dat"
    if walk.is_file():
        (out / "margin_fold_walk_Snap_s4.dat").write_text(walk.read_text())
    return rec


def shape_files(runs, base, out):
    for (sc, m), rs in runs.items():
        r = next((x for x in rs if x.seed == 0), None)
        if r is None or r.z is None or "final_shape" not in r.z.files:
            continue
        tgt = r.z["target_shape"]
        nv = len(tgt)
        init = np.asarray(r.z["q_traj_init"])[-1][:3 * nv].reshape(nv, 3) if "q_traj_init" in r.z.files \
            else None
        if init is None and r.g is None and m == "local_greedy":       # greedy: the init's end state
            pre = int((r.s.get("init") or {}).get("pre_steps", 0))
            init = np.asarray(r.z["q_traj"])[pre - 1][:3 * nv].reshape(nv, 3) if pre else None
        fin = r.z["final_shape"]
        rows = []
        for i in range(nv):
            rows.append([i, tgt[i, 0], tgt[i, 2], *(init[i, [0, 2]] if init is not None else (None, None)),
                         fin[i, 0], fin[i, 2]])
        write_dat(out / f"shapes_{sc}_{m}_s0.dat",
                  ["node", "x_target", "z_target", "x_init", "z_init", "x_final", "z_final"], rows)


def fd_checks(base, out):
    rows, res = [], {}
    for sc, T in SCENES.items():
        c = jload(base / "checks" / sc / f"check_{T}_rates_s0.json")
        if not c:
            continue
        for i, d in enumerate(c["dirs"]):
            rows.append([sc, i, d["fd"], d["state"], d["state_relerr"], d["proxy_relerr"], int(d["same_branch"])])
        res[sc] = c
    write_dat(out / "fd_check.dat", ["scene", "dir", "fd", "state", "state_relerr", "proxy_relerr", "same_branch"],
              rows)
    return res



# ------------------------------------------------------------------ summary

def _md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(c if isinstance(c, str) else fnum(c, 3) for c in row) + " |" for row in rows]
    return out


def summary_md(base, runs, local, glob, cov_first, nfl, fd, margin, tlabel, ws=None, main_t=None, box=None):
    batch = jload(base / "batch.json") or {}
    rows_g, per_run, cond = glob
    L = [f"# Experiment 4 (global sampling) -- {base.name}", "",
         f"Batch created at commit {batch.get('commit')}; the later phases ran at later commits of "
         "global-sampling (each run's json has its `repro.git`). Every number below is read from the run files "
         "by scripts/exp4_G/exp4_report.py. Solved: final motion admissible and RMS < 2.5 mm; robust: also the 4 "
         "replays at relative 1e-6. Descriptor labels: one letter per peg (left, right), a/b = rod above/below "
         "the peg, upper case = touching. Target descriptor: " + str(tlabel) + ".", "",
         "Included: phases A1-A4, A3b (with the Other runs of B5 as its target-sides-first arm), F4, F5"
         + (", W" if WITH_W else " (W not yet)") + (", G" if WITH_G else " (G not yet)") + ". "
         "Excluded: B7 (the margin it used is the start's twist mode, see Margin), B5 on Snap and Same "
         "(not part of this report).", ""]
    if main_t is not None:
        L += ["## Main table (paper_data/table_main.dat)", "",
              "Global rows: query descriptor_first, freeze at the last peg-side change, workspace reject (phase G), "
              "Other only. Local greedy / L-BFGS: phase W (reject); aimed: no optimization (record). r25: median "
              "rollouts to 2.5 mm over the seeds that reached it (global: fine replays + refinement).", ""]
        L += _md_table(main_t[0], main_t[1])
        if box is not None and box[0] + box[1]:
            L += ["", f"Phase G box check: {box[0]} runs with the per-scene box {box[3]}, {box[1]} with another box, "
                  f"{box[2]} without a refinement (no replayable candidate)."]
        L += [""]
    L += ["## Local methods (from each scene's 5 initializations)", ""]
    L += ["Methods ending in _wsr: the workspace enforced (L-BFGS --workspace reject, greedy "
          "--enforce-workspace, box widened to the start pose and the initialization). Angle excess: the largest "
          "excess [rad] of the final motion's yaw (azimuth theta), pitch (elevation phi) and roll (gamma, the "
          "code's 'yaw') over the workspace limits.", ""]
    L += _md_table(["scene", "method", "n", "solved", "robust", "RMS min [mm]", "RMS max [mm]", "final sides",
                    "init end sides", "branch kept", "median rollouts to 2.5 mm", "max yaw excess",
                    "max pitch excess", "max roll excess"], local)
    if fd:
        L += ["", "Finite-difference check (rates, seed 0, 4 directions, Newton tol x1e-3):", ""]
        L += _md_table(["scene", "state rel. err median", "state rel. err max", "proxy rel. err median",
                        "same branch"],
                       [[sc, c.get("state_relerr_median"), c.get("state_relerr_max"), c.get("proxy_relerr_median"),
                         f"{sum(d['same_branch'] for d in c['dirs'])}/{len(c['dirs'])}"] for sc, c in fd.items()])
    if nfl:
        L += ["", "## No-free-lunch histogram (random network initializations, terminal descriptor)", ""]
        for start, v in nfl.items():
            L.append(f"- start {start} ({'Other/Snap' if start == 'weave' else 'Same'}): {v['n']} rollouts; "
                     f"descriptors {v['counts']}; peg sides {v['sides']}")
    L += ["", "## Global stage", "",
          "query: sides_first = candidates ending on the target's peg sides first (A3/B5/F), loss_only = ranked "
          "by the task loss alone (--loss-only), descriptor_first = on the target's full descriptor first, then "
          "its sides (G). refinement sidesfreeze_reject (G): freeze at the last peg-side change, L-BFGS --workspace "
          "reject, greedy bounded, box = workspace widened to the start pose. refinement: old = as in A3 (freeze at the last snap: none "
          "occurred, so nothing was frozen; greedy unbounded), fixed = --freeze-rule last_change and greedy "
          "--enforce-workspace. selection: the aware rules' selection label (full descriptor, or peg sides only "
          "in the F5 rebuilds). chosen BA: runs whose chosen candidate's fine replay ends on the exact target "
          "descriptor.", ""]
    L += _md_table(["scene", "rule", "refiner", "query", "refinement", "selection", "n", "solved", "robust",
                    "RMS min [mm]", "RMS max [mm]", "chosen BA", "median rollouts to 2.5 mm"], rows_g)
    L += ["", "### Success conditional on the chosen candidate carrying the target descriptor (robust solved)", ""]
    L += _md_table(["scene", "rule", "refiner", "query", "refinement", "selection", "BA & solved",
                    "BA & unsolved", "no BA & solved", "no BA & unsolved"], cond)
    tot = np.sum([[r[6], r[7], r[8], r[9]] for r in cond], axis=0) if cond else None
    if tot is not None:
        L += ["", f"All global runs pooled: BA & solved {tot[0]}, BA & unsolved {tot[1]}, no BA & solved {tot[2]}, "
              f"no BA & unsolved {tot[3]}."]
    L += ["", "### Old vs fixed refinement, per seed (final RMS [mm], R = robust solved, chosen-candidate final label)", ""]
    sbs = {}
    for row in per_run:
        sc, rule, ref, q, fix, sel, seed = row[:7]
        sbs.setdefault((sc, rule, ref, q), {}).setdefault((fix, sel), {})[seed] = row
    hdr = ["scene", "rule", "refiner", "query", "variant"] + [f"s{s}" for s in SEEDS]
    out_rows = []
    for k in sorted(sbs, key=lambda k: (list(SCENES).index(k[0]), RULES.index(k[1]), k[2], k[3])):
        if len(sbs[k]) < 2:
            continue
        for (fix, sel), by_seed in sorted(sbs[k].items()):
            cells = []
            for sd in SEEDS:
                r = by_seed.get(sd)
                cells.append("—" if r is None else "no candidate" if r[9] is None and r[10] == "-"
                             else f"{fnum(r[9], 3)}{' R' if r[8] else ''} ({r[10]})")
            out_rows.append(list(k) + [f"{fix}/{sel}"] + cells)
    L += _md_table(hdr, out_rows)
    if ws and ws[1]:
        hdr, rows, agg = ws
        L += ["", "## Workspace: record mode (v2 config) vs reject mode, per run", "",
              "Robust solved per method:", ""]
        L += _md_table(["scene", "method", "runs record", "robust record", "runs reject", "robust reject"], agg)
        L += [""]
        L += _md_table(hdr, rows)
    if cov_first:
        L += ["", "## Coverage: first extend reaching the target peg sides / the exact target descriptor (per seed)", ""]
        grouped = {}
        for r in cov_first:
            grouped.setdefault((r[0], r[1]), []).append(r)
        L += _md_table(["rule", "selection", "first sides (s0..s4)", "first BA (s0..s4)", "found BA",
                        "mean wall [s]", "mean coarse steps"],
                       [[rule, sel, " ".join(fnum(r[3]) if r[3] is not None else "—" for r in rs),
                         " ".join(fnum(r[4]) if r[4] is not None else "—" for r in rs),
                         f"{sum(r[4] is not None for r in rs)}/{len(rs)}", float(np.mean([r[8] for r in rs])),
                         float(np.mean([r[7] for r in rs]))] for (rule, sel), rs in grouped.items()])
    if margin:
        m0 = margin["start_modes"][0]
        walk = margin.get("walk") or []
        pre = [w for w in walk if not w[3]]
        snap = next((w for w in walk if w[3]), None)
        L += ["", "## Margin (step 1)", "",
              f"- Start state of Snap seed 4 (nv {margin['nv']}): smallest eigenvalues of G_x / (EI/dL^3) "
              f"{[fnum(x, 3) for x in margin['start_eigs']]}. The lowest mode is {fnum(100 * m0['share_twist'], 3)} % "
              f"edge twist angles and {fnum(100 * m0['share_positions'], 3)} % node positions, peaked at edges "
              f"{m0['top_edges_twist']}: the rod's lowest torsional mode.",
              f"- Along the motion (100 steps, snap at step(s) {[r['step'] for r in margin['steps'] if r['snap']]}) the "
              f"lowest mode keeps overlap >= {fnum(min(r['soft_overlap'] for r in margin['steps']), 3)} with it and "
              f"lambda_min(G_x) stays within [{fnum(min(r['eigs'][0] for r in margin['steps']), 3)}, "
              f"{fnum(max(r['eigs'][0] for r in margin['steps']), 3)}]: kappa_min of every motion is this twist mode.",
              "- The Schur complement of G_x on the node positions (twist condensed out) carries the fold: on a walk "
              f"of {len(walk)} substeps into the snap, its lambda_min falls from {fnum(pre[0][2], 3) if pre else '—'} to "
              f"{fnum(pre[-1][2], 3) if pre else '—'} at s = {fnum(pre[-1][0], 5) if pre else '—'} and is "
              f"{fnum(snap[2], 3) if snap else '—'} after the snap (s = {fnum(snap[0], 5) if snap else '—'}), while "
              f"lambda_min(G_x) at the same substeps is {fnum(pre[-1][1], 3) if pre else '—'} and "
              f"{fnum(snap[1], 3) if snap else '—'} (paper_data/margin_fold_walk_Snap_s4.dat).",
              "- Proposal: margin = lambda_min of that Schur complement (equivalently, the generalized eigenproblem "
              "of G_x with the twist DOFs scaled by a length). At committed control steps it is coarse (the fold is "
              "crossed inside a step's continuation substeps), so a kappa_min rule would also need the minimum over "
              "the substeps, or backward tracking of the mode from a detected snap. B7 is not rerun until confirmed."]
    L += ["", "## Hypotheses", ""] + hypotheses(runs, local, rows_g, cond, cov_first, nfl)
    (base / "summary.md").write_text("\n".join(L) + "\n")


def hypotheses(runs, local, rows_g, cond, cov_first, nfl):
    out = []
    kept = [(r[0], r[1], r[9], r[2]) for r in local]
    out.append("**H1 (structure).** Runs whose final peg sides equal those their initialization ends on: "
               + ", ".join(f"{sc} {m} {k}/{n}" for sc, m, k, n in kept) + ".")
    nf = (nfl or {}).get("weave")
    if nf:
        out.append(f"Random task-independent initializations from the clear start: {nf['sides']} (of {nf['n']}).")
    loc = [r for r in local if r[0] in ("Other", "Snap") and r[1] != "aimed"]
    out += ["", "**H2 (necessity).** Robustly solved by the local methods: "
            + ", ".join(f"{r[1]} on {r[0]} {r[4]}/{r[2]}" for r in loc) + "."]
    oth = [r for r in rows_g if r[0] == "Other"]
    out += ["", "**H3 (sufficiency).** Robustly solved on Other after the global stage: "
            + "; ".join(f"{r[1]}+{r[2]} ({r[3]}, {r[4]}, {r[5]}) {r[8]}/{r[6]}" for r in oth) + "."]
    tot = np.sum([[r[6], r[7], r[8], r[9]] for r in cond if r[0] == "Other"], axis=0) if cond else None
    if tot is not None:
        out.append(f"On Other, pooled over every variant: chosen candidate with the target descriptor -> robust "
                   f"solved {tot[0]}/{tot[0] + tot[1]}; without it -> {tot[2]}/{tot[2] + tot[3]}.")
    if cov_first:
        g = {}
        for r in cov_first:
            g.setdefault((r[0], r[1]), []).append(r[4] is not None)
        out.append("Roadmaps reaching the target descriptor: " + ", ".join(
            f"{rule} ({sel}) {sum(v)}/{len(v)}" for (rule, sel), v in g.items()) + ".")
    return out


def design_md(base, cov_info):
    batch = jload(base / "batch.json") or {}
    params = {f"{rule} ({sel})": recs[0]["params"] for (rule, sel), recs in cov_info.items()} if cov_info else {}
    cfg = (base / "config" / "task_Other.yaml").read_text() if (base / "config" / "task_Other.yaml").is_file() else ""
    train = re.search(r"\ntrain:\n(.*?)\n(?=\S)", cfg + "\nend:", re.S)
    L = [f"# Experiment 4 design -- {base.name}", "",
         f"- Batch created {batch.get('created')} at commit {batch.get('commit')}; python {batch.get('python')}; "
         f"inputs {batch.get('prepared')} (scripts/exp4_G/prepare_exp4.py). Each run records its own commit.",
         "- Scenes (v2 configuration of experiment 1; shared frozen target, M = 100, nv = 31, 250 rollouts, keepout "
         "as a boundary loss, train.workspace: record, solved = RMS < 2.5 mm and robust): Same = v2 S1 inits; "
         "Snap = v2 S2 inits; Other = baseline S2 inits regenerated against the v2 target.",
         "- Other and Snap share the start, the target and the config: the roadmaps and the global stage do not "
         "depend on which of the two they run for.",
         "- Local: rates / state gradient (online) / L-BFGS with --track-branch; greedy after the init "
         "(--init-U, --cap 0.005); aimed end pose (window 20, no optimization).",
         "- Global: scripts/train_global.py; coarse rod nv 21 (nv 11 misses the snap-throughs); query: 5 candidates "
         "with distinct descriptor sequences, replayed on the fine rod, the best replay on the target sides "
         "warm-starts the refiner (L-BFGS budget 250 minus the replays).",
         "- Roadmap parameters per rule: " + json.dumps(params),
         "", "## train block of the scene configs", "", "```", train.group(1) if train else "", "```"]
    (base / "design.md").write_text("\n".join(L) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--without-W", dest="without_w", action="store_true", help="leave phase W out")
    p.add_argument("--without-G", dest="without_g", action="store_true", help="leave phase G out")
    a = p.parse_args()
    global WITH_W, WITH_G
    WITH_W, WITH_G = not a.without_w, not a.without_g
    base = a.directory.resolve()
    out = base / "paper_data"
    if out.is_dir():
        for f in out.glob("*.dat"):               # regenerated from the run files every time
            f.unlink()
    out.mkdir(exist_ok=True)
    runs = collect(base)
    tlabel = target_label(base)
    global ANGLE_LIMITS
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_shape as S
    lo, hi = S.workspace_bounds(S.experiment_config(base / "config" / "task_Other.yaml"), 6)
    ANGLE_LIMITS = (lo[3:], hi[3:])
    local = table_local(runs, out)
    glob = table_global(runs, out, tlabel)
    conv_files(runs, out)
    snap_files(runs, out)
    cov_info, cov_first = coverage_files(base, out)
    nfl = nfl_files(base, out)
    shape_files(runs, base, out)
    fd = fd_checks(base, out)
    margin = margin_files(base, out)
    ws = table_workspace(runs, out)
    main_t = table_main(runs, out, tlabel)
    summary_md(base, runs, local, glob, cov_first, nfl, fd, margin, tlabel, ws, main_t,
               box_check(base, runs) if WITH_G else None)
    design_md(base, cov_info)
    print(f"-> {out} ({len(list(out.iterdir()))} files), {base / 'summary.md'}, {base / 'design.md'}")


if __name__ == "__main__":
    main()
