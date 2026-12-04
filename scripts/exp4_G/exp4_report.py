"""Experiment 4: the paper's data files and the summary, read from the run files only.

    python scripts/exp4_G/exp4_report.py --directory runs/exp4_G/v1_<stamp>

Writes ``paper_data/`` (whitespace-separated, one header line, for \\pgfplotstableread),
``summary.md`` and ``design.md`` in the batch directory.  Every number comes from the
run records (``*.json`` / ``*.npz``); nothing is typed in.

Method names: ``local_greedy``, ``local_lbfgs`` (rates, state gradient, L-BFGS, from the
scene's inits), ``aimed`` (end pose aimed at the designed one, no optimization), and
``<rule>_<refiner>`` for the global stage (rule: rrt_blind, rrt_aware, kpiece_blind,
kpiece_aware; refiner: greedy, lbfgs).
"""
from __future__ import annotations

import argparse
import json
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
            if self.method.endswith("greedy"):       # greedy: rollouts = env steps / M, first = start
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
            "aimed": f"{T}_endpose20aimed_state_none_s{seed}"}[method]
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


def collect(base):
    runs = {}
    for scene in SCENES:
        for m in ("local_greedy", "local_lbfgs", "aimed"):
            rs = [load_local(base, scene, m, s) for s in SEEDS]
            if any(r.ok for r in rs):
                runs[scene, m] = rs
        for rule in RULES:
            for ref in REFINERS:
                rs = [load_global(base, scene, rule, ref, s) for s in SEEDS]
                rs = [r for r in rs if r is not None]
                if rs:
                    runs[scene, f"{rule}_{ref}"] = rs
        rs = [load_global(base, scene, "kpiece_aware", "lbfgs", s, "_kmin") for s in SEEDS]
        rs = [r for r in rs if r is not None]
        if rs:
            runs[scene, "kpiece_aware_lbfgs_kmin"] = rs
    return runs


def method_order(methods):
    first = ["local_greedy", "local_lbfgs", "aimed"]
    rest = [f"{r}_{f}" for r in RULES for f in REFINERS] + ["kpiece_aware_lbfgs_kmin"]
    return [m for m in first + rest if m in methods]


# ------------------------------------------------------------------ paper data

def table_main(runs, out):
    methods = method_order({m for _, m in runs})
    header = ["method"]
    for sc in SCENES:
        header += [f"{sc}_n", f"{sc}_solved", f"{sc}_robust", f"{sc}_rms_min", f"{sc}_rms_max", f"{sc}_r25"]
    rows = []
    for m in methods:
        row = [m]
        for sc in SCENES:
            rs = runs.get((sc, m))
            if not rs:
                row += [0, None, None, None, None, None]
                continue
            fr = [r.final_rms for r in rs if r.final_rms is not None]
            r25 = [r.rollouts_to(SOLVE) for r in rs]
            r25 = [v for v in r25 if v is not None]
            row += [len(rs), sum(r.solved_plain for r in rs), sum(r.solved_robust for r in rs),
                    1e3 * min(fr) if fr else None, 1e3 * max(fr) if fr else None,
                    float(np.median(r25)) if r25 else None]
        rows.append(row)
    write_dat(out / "table_main.csv", header, rows)
    return header, rows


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
    for (sc, m), rs in runs.items():
        if sc != "Snap":
            continue
        rows = []
        for r in rs:
            if not r.ok or r.final_rms is None:
                continue
            for rep in r.s.get("replay_rms") or []:
                rows.append([r.seed, 1e3 * r.final_rms, None if rep is None else 1e3 * rep])
        write_dat(out / f"snap_robust_{m}.dat", ["run", "final", "rep"], rows)
        for r in rs:
            b = r.branch
            if b.get("iter_rms"):
                write_dat(out / f"snap_kappa_{m}_s{r.seed}.dat", ["iter", "rms", "kappa_min"],
                          [[i, 1e3 * e, k] for i, (e, k) in enumerate(zip(b["iter_rms"], b["iter_kappa_min"]))])


def coverage_files(base, out):
    info = {}
    for f in sorted((base / "roadmaps").glob("roadmap_*_s*.json")):
        m = re.match(r"roadmap_(\w+?)_(rrt_blind|rrt_aware|kpiece_blind|kpiece_aware)_s(\d+)\.json", f.name)
        if m:
            info.setdefault((m.group(1), m.group(2)), []).append(jload(f))
    for (start, rule), recs in info.items():
        n = min(len(r["log"]["iter"]) for r in recs)
        it = np.asarray(recs[0]["log"]["iter"][:n])
        nd = np.mean([r["log"]["n_desc"][:n] for r in recs], axis=0)
        ft = np.mean([np.asarray(r["log"]["found_target"][:n], float) for r in recs], axis=0)
        fs = np.mean([np.asarray(r["log"]["found_sides"][:n], float) for r in recs], axis=0)
        st = np.mean([r["log"]["steps"][:n] for r in recs], axis=0)
        idx = np.unique(np.r_[np.arange(0, n, max(1, n // 200)), n - 1])
        name = f"coverage_{rule}.dat" if start == "weave" else f"coverage_{rule}_{start}.dat"
        write_dat(out / name, ["iter", "n_desc", "found_target", "found_sides", "coarse_steps"],
                  [[int(it[i]), nd[i], ft[i], fs[i], st[i]] for i in idx])
    return info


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
            k = "failed" if not r["ok"] else re.sub(r"[A-Z]", lambda m: m.group(0).lower(), r["descriptor"])
            sides[k] = sides.get(k, 0) + 1
        res[start] = {"n": n, "counts": dict(items), "sides": sides}
    return res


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

def sides_only(seq):
    if not seq:
        return seq
    out = []
    for s in seq:
        t = s.lower()
        if not out or out[-1] != t:
            out.append(t)
    return out


def final_sides(r):
    seq = r.branch.get("final_desc_seq") if r.ok else None
    return None if not seq else seq[-1].lower()


def summary_md(base, runs, table, cov, nfl, fd):
    batch = jload(base / "batch.json") or {}
    L = [f"# Experiment 4 (global sampling) -- {base.name}", "",
         f"Code commit at batch start {batch.get('commit')} (dirty: {batch.get('dirty')}); every number below is read "
         "from the run files by scripts/exp4_G/exp4_report.py.", ""]
    header, rows = table
    L += ["## Main table", "",
          "Solved: final motion admissible and RMS < 2.5 mm; robust: also the 4 replays at relative 1e-6 "
          "(train_shape.robustness). RMS range over the seeds' final motions [mm]; r25: median rollouts to 2.5 mm "
          "over the seeds that reached it (fine replays of the global stage counted).", ""]
    L.append("| method | " + " | ".join(f"{sc} solved / robust / n | {sc} RMS [mm] | {sc} r25" for sc in SCENES) + " |")
    L.append("|---|" + "---|---|---|" * len(SCENES))
    for row in rows:
        cells = [row[0]]
        for j, sc in enumerate(SCENES):
            n, sv, rb, lo, hi, r25 = row[1 + 6 * j: 7 + 6 * j]
            if not n:
                cells += ["—", "—", "—"]
                continue
            cells += [f"{sv} / {rb} / {n}", f"{fnum(lo, 3)}–{fnum(hi, 3)}", fnum(r25, 3)]
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "## Branches of the final motions (sides only: a/b above/below left, right peg)", ""]
    L.append("| scene | method | final side labels (per seed) | lost snaps, full / sides only (per seed) | "
             "min margin of final motion (median) | coarse steps (mean) | fine replays (mean) |")
    L.append("|---|---|---|---|---|---|---|")
    for (sc, m), rs in sorted(runs.items(), key=lambda kv: (list(SCENES).index(kv[0][0]),
                                                            method_order([x for _, x in runs]).index(kv[0][1]))):
        fs = [final_sides(r) or "—" for r in rs]
        lost = []
        for r in rs:
            b = r.branch
            if b.get("iter_desc_seq") is not None:
                it = b["iter_desc_seq"]
                so = sum(1 for i in range(1, len(it)) if sides_only(it[i]) != sides_only(it[i - 1]))
                lost.append(f"{b.get('lost_snaps')}/{so}")
            else:
                lost.append("—")
        km = [r.branch.get("final_kappa_min") for r in rs if r.branch.get("final_kappa_min") is not None]
        L.append(f"| {sc} | {m} | {' '.join(fs)} | {' '.join(lost)} | {fnum(np.median(km), 3) if km else '—'} | "
                 f"{fnum(np.mean([r.coarse_steps for r in rs]), 4)} | {fnum(np.mean([r.fine_replays for r in rs]), 3)} |")
    if cov:
        L += ["", "## Planner coverage (roadmaps, mean over seeds)", "",
              "| start | rule | seeds | nodes | descriptors found | target descriptor found | first found (extend) "
              "| target sides found | first (extend) | coarse steps | wall [s] |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for (start, rule), recs in sorted(cov.items()):
            ff = [r["first_found"] for r in recs if r["first_found"] is not None]
            fsd = [r["first_found_sides"] for r in recs if r.get("first_found_sides") is not None]
            L.append(f"| {start} | {rule} | {len(recs)} | {fnum(np.mean([r['nodes'] for r in recs]), 4)} | "
                     f"{fnum(np.mean([len(r['descriptors']) for r in recs]), 3)} | {len(ff)}/{len(recs)} | "
                     f"{fnum(np.median(ff), 4) if ff else '—'} | {len(fsd)}/{len(recs)} | "
                     f"{fnum(np.median(fsd), 4) if fsd else '—'} | {fnum(np.mean([r['coarse_steps'] for r in recs]), 4)} | "
                     f"{fnum(np.mean([r['wall'] for r in recs]), 3)} |")
    if nfl:
        L += ["", "## No-free-lunch histogram (random network initializations, terminal descriptor)", ""]
        for start, v in nfl.items():
            L.append(f"- start {start}: {v['n']} rollouts; descriptors {v['counts']}; sides {v['sides']}")
    if fd:
        L += ["", "## Finite-difference check (rates, seed 0, 4 directions)", "",
              "| scene | state rel. err (median / max) | proxy rel. err (median) | same branch |", "|---|---|---|---|"]
        for sc, c in fd.items():
            L.append(f"| {sc} | {fnum(c.get('state_relerr_median'), 3)} / {fnum(c.get('state_relerr_max'), 3)} | "
                     f"{fnum(c.get('proxy_relerr_median'), 3)} | {sum(d['same_branch'] for d in c['dirs'])}/{len(c['dirs'])} |")
    L += ["", "## Hypotheses", ""] + hypotheses(runs, cov, nfl)
    (base / "summary.md").write_text("\n".join(L) + "\n")


def _count(runs, sc, m, attr):
    rs = runs.get((sc, m)) or []
    return sum(getattr(r, attr) for r in rs), len(rs)


def hypotheses(runs, cov, nfl):
    out = []
    # H1 structure: the final branch of a local run is the branch of its init
    lines = []
    for sc in SCENES:
        rs = runs.get((sc, "local_lbfgs")) or []
        init_end = [((r.branch.get("init_desc_seq") or ["?"])[-1].lower(), final_sides(r)) for r in rs if r.ok]
        same = sum(a == b for a, b in init_end)
        lines.append(f"{sc} {same}/{len(init_end)}")
    out.append("**H1 (structure).** Local L-BFGS runs whose final side label equals the side label their "
               "initialization ends on: " + ", ".join(lines) + ".")
    nf = nfl.get("weave") if nfl else None
    if nf:
        tgt = nf["sides"].get("ba", 0)
        out.append(f"Random task-independent initializations from the clear start end on the target sides (ba) in "
                   f"{tgt}/{nf['n']} rollouts (side masses {nf['sides']}).")
    # H2 necessity
    lines = []
    for sc in ("Other", "Snap"):
        for m in ("local_greedy", "local_lbfgs"):
            sv, n = _count(runs, sc, m, "solved_robust")
            if n:
                lines.append(f"{m} on {sc} {sv}/{n}")
    out += ["", "**H2 (necessity).** Robustly solved by the local methods from the designed inits: "
            + ", ".join(lines) + "."]
    # H3 sufficiency
    lines = []
    for sc in ("Other", "Snap", "Same"):
        for rule in RULES:
            for ref in REFINERS:
                sv, n = _count(runs, sc, f"{rule}_{ref}", "solved_robust")
                if n:
                    lines.append(f"{rule}+{ref} on {sc} {sv}/{n}")
    out += ["", "**H3 (sufficiency).** Robustly solved after the global stage: " + (", ".join(lines) or "—") + "."]
    if cov:
        lines = []
        for (start, rule), recs in sorted(cov.items()):
            ff = [r["first_found"] for r in recs if r["first_found"] is not None]
            lines.append(f"{rule} ({start}) found the target descriptor in {len(ff)}/{len(recs)} roadmaps")
        out.append("Coverage: " + "; ".join(lines) + ".")
    return out


def design_md(base, cov):
    batch = jload(base / "batch.json") or {}
    params = next(iter(cov.values()))[0]["params"] if cov else None
    cfg = (base / "config" / "task_Other.yaml").read_text() if (base / "config" / "task_Other.yaml").is_file() else ""
    train = re.search(r"\ntrain:\n(.*?)\n(?=\S)", cfg + "\nend:", re.S)
    L = [f"# Experiment 4 design -- {base.name}", "",
         f"- Batch created {batch.get('created')} at commit {batch.get('commit')} (dirty {batch.get('dirty')}); "
         f"python {batch.get('python')}; inputs {batch.get('prepared')} (scripts/exp4_G/prepare_exp4.py).",
         "- Scenes (v2 configuration of experiment 1; shared frozen target, M = 100, nv = 31, 250 rollouts, keepout "
         "as a boundary loss, solved = RMS < 2.5 mm and robust): Same = v2 S1 inits; Snap = v2 S2 inits; Other = "
         "baseline S2 inits regenerated against the v2 target.",
         "- Other and Snap share the start, the target and the config, so the roadmaps and the global runs do not "
         "depend on which of the two scenes they are run for (they differ only in the local inits).",
         "- Local methods: rates / state gradient (online) / L-BFGS (train_shape.py train --param rates "
         "--grad-method state --optimizer lbfgs --track-branch); greedy after the init (train_shape.py greedy "
         "--init-U <init> --cap 0.005); aimed end pose (endpose, window 20, --aim, no optimization).",
         "- Global stage: scripts/train_global.py; roadmap on a coarse rod (nv 21; nv 11 misses the snap-throughs, "
         "see the commit log), parameters " + json.dumps(params) + ".",
         "- Query: 5 candidates with distinct descriptor sequences, replayed on the fine rod; the best replay "
         "warm-starts the refiner (rates L-BFGS with the increments up to the last snap frozen, budget 250 minus "
         "the replays; or greedy).",
         "- Margin: smallest eigenvalue of the free-DOF Hessian over EI / deltaL^3 (dlo_rrt.min_stiffness_eig); the "
         "planner's step rule uses it relative to the start's.",
         "", "## train block of the scene configs", "", "```", train.group(1) if train else "", "```"]
    (base / "design.md").write_text("\n".join(L) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--directory", type=Path, required=True)
    a = p.parse_args()
    base = a.directory.resolve()
    out = base / "paper_data"
    out.mkdir(exist_ok=True)
    runs = collect(base)
    table = table_main(runs, out)
    conv_files(runs, out)
    snap_files(runs, out)
    cov = coverage_files(base, out)
    nfl = nfl_files(base, out)
    shape_files(runs, base, out)
    fd = fd_checks(base, out)
    summary_md(base, runs, table, {k: v for k, v in cov.items()}, nfl, fd)
    design_md(base, cov)
    print(f"-> {out} ({len(list(out.iterdir()))} files), {base / 'summary.md'}, {base / 'design.md'}")


if __name__ == "__main__":
    main()
