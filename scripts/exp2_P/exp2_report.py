"""Summarize the saved runs of experiment 2 (task P: P1, P2)."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # scripts/exp2_P/ -> repository root
sys.path.insert(0, str(ROOT / "scripts" / "exp1_S"))   # exp1_finish, exp1_report
from exp1_finish import failure_class  # noqa: E402
from exp1_report import KEEPOUT_COLUMNS, fragile_cell, keepout_cells, keepout_fields, keepout_rule  # noqa: E402

LEVELS_MM = (3, 1, .3, .1, .05)
SCENES = ("P1", "P2")
METHOD_ORDER = ("state_lbfgs", "proxy_lbfgs", "proxy_adam", "state_adam", "rates", "tuned20", "tuned60", "greedy")
COLORS = dict(zip(METHOD_ORDER, ("#0b5394", "#6fa8dc", "#e69138", "#b45f06", "#6aa84f", "#a64d79", "#741b47", "#444444")))


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def intervals(mask):
    d = np.diff(np.r_[False, mask, False].astype(int))
    return [[int(a) + 1, int(b)] for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def side_sequence(X, pegs):
    """Per state and peg: +1 / -1 where the rod crosses x = cx above / below the peg, else None."""
    out = []
    for v in X:
        a, b = v[:-1], v[1:]
        row = []
        for cx, cz in pegs:
            m = ((a[:, 0] - cx) * (b[:, 0] - cx) <= 0) & (np.abs(b[:, 0] - a[:, 0]) > 1e-12)
            h = a[m, 2] + (cx - a[m, 0]) * (b[m, 2] - a[m, 2]) / (b[m, 0] - a[m, 0]) - cz
            row.append(None if not len(h) or ((h < 0).any() and (h > 0).any()) else int(np.sign(h[0])))
        out.append(row)
    return out


def side_summary(sides):
    out = []
    for i in range(len(sides[0])):
        seq = [(k, s[i]) for k, s in enumerate(sides) if s[i] is not None]
        out.append({"initial": seq[0][1] if seq else None, "final": seq[-1][1] if seq else None,
                    "changes": [k for (_, a), (k, b) in zip(seq, seq[1:]) if a != b]})
    return out


def twist_flips(tw, jump=0.3):
    return [k + 1 for k in range(1, len(tw)) if np.sign(tw[k]) != np.sign(tw[k - 1]) and abs(tw[k] - tw[k - 1]) > jump]


def recorded_errors(result, record):
    """(rollouts, RMS) of every admissible trial, in order."""
    if record.get("param") == "greedy":
        with np.load(Path(result).with_suffix(".npz"), allow_pickle=False) as blob:
            return blob["eval_rollouts"], blob["eval_rms"]
    log = record.get("evals", {})
    costs = np.asarray(log.get("rms", []), dtype=float)
    ok = np.asarray(log.get("ok", []), dtype=bool) & np.isfinite(costs)
    return np.asarray(log.get("rollouts", []))[ok], costs[ok]


def infeasible_reasons(result, record):
    failed = Counter()
    log = Path(result).with_suffix(".jsonl")
    if log.is_file():
        for line in log.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("type") == "eval" and not row.get("ok", True):
                failed[failure_class(row.get("reason") or "", row.get("step_reason", ""))] += 1
    for reason, count in (record.get("rejected") or {}).items():
        if reason != "workspace_clip" and count:
            failed[failure_class(reason) if reason != "gripper_keepout" else "gripper_keepout"] += count
    return dict(failed)


class Reference:
    """The frozen target of a scene: reference path, contact, sides, exp-1 target shape."""

    def __init__(self, base, scene):
        self.rec = read_json(base / scene / "targets" / f"{scene}.json")
        z = np.load(base / scene / "targets" / f"{scene}.npz")
        self.ref, self.shapes = z["ref"], z["shapes"]
        self.touch = z["touching"].any(axis=2)
        self.contacts = [intervals(t) for t in self.touch.T]
        self.sides = self.rec["sides"]
        self.side_change = [c for s in self.sides for c in s["changes"]]
        self.target = np.load(ROOT / self.rec["exp1_target"])["shape"]
        self.nv = int(self.rec["nv"])


def analyze(row, base, refs, pegs):
    """Per-run fields of the summary (row: scene, method, seed, result, status)."""
    r = read_json(row["result"])
    out = {k: r.get(k) for k in ("final_rms", "solved", "rollouts", "stop", "final_snaps", "failures",
                                 "snap_rejections", "final_max_penetration", "final_ws_violation", "final_ok",
                                 "robust")}
    out.update(keepout_fields(r))
    if row["method"] == "greedy":
        out.update(held_steps=r.get("held_steps"), rejected=r.get("rejected"))
    budget, costs = recorded_errors(row["result"], r)
    for level in LEVELS_MM:
        hit = np.flatnonzero(costs <= level / 1000)
        out[f"hit_{level:g}mm"] = float(budget[hit[0]]) if len(hit) else None
    out["rollouts_to_tolerance"] = r["rollouts"] if " <= stop_rms " in (r.get("stop") or "") else None
    out["reached_tolerance"] = out["rollouts_to_tolerance"] is not None
    out["infeasible_by_reason"] = infeasible_reasons(row["result"], r)
    ref = refs[row["scene"]]
    with np.load(Path(row["result"]).with_suffix(".npz"), allow_pickle=False) as z:
        if r.get("final_ok") and z["q_traj"].size:
            q = np.vstack([z["q_init"][None], z["q_traj"]])
            X = q[:, :3 * ref.nv].reshape(len(q), ref.nv, 3)
            touch = z["final_touching"].any(axis=2)
            summ = side_summary(side_sequence(X, pegs))
            out.update(contacts=[intervals(t) for t in touch.T], sides=summ,
                       sides_match=all(a["initial"] == b["initial"] and a["final"] == b["final"]
                                       and len(a["changes"]) == len(b["changes"]) for a, b in zip(summ, ref.sides)),
                       right_peg_final=summ[1]["final"], twist_flips=twist_flips(z["final_twist"]),
                       max_abs_twist=float(np.abs(z["final_twist"]).max()),
                       end_shape_rms=float(np.sqrt(np.mean(np.sum((X[-1, 2:-2] - ref.target[2:-2]) ** 2, axis=1)))),
                       err=z["final_err"].tolist())
    return out


def figures(base, rows, refs, pegs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    fdir = base / "figures"
    fdir.mkdir(exist_ok=True)
    done = [x for x in rows if x["status"] == "completed" and x["method"] != "H1"]
    # convergence: best-so-far RMS vs rollouts (geometric mean over seeds, range shaded)
    steps = np.arange(1, 261)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, layout="constrained")
    for scene, ax in zip(SCENES, axes):
        groups = defaultdict(list)
        for x in done:
            if x["scene"] == scene:
                xs, ys = recorded_errors(x["result"], read_json(x["result"]))
                if len(xs):
                    groups[x["method"]].append((xs, np.maximum(1000 * ys, 1e-4)))
        for method in METHOD_ORDER:
            traces = groups.get(method)
            if not traces:
                continue
            if method == "greedy":
                xs, ys = traces[0]
                ax.plot(np.maximum(xs, 1), np.minimum.accumulate(ys), "o", color=COLORS[method], label=method)
                continue
            data = []
            for xs, ys in traces:
                j = np.searchsorted(xs, steps, side="right") - 1
                data.append(np.where(j >= 0, np.minimum.accumulate(ys)[np.maximum(j, 0)], np.nan))
            a = np.asarray(data)
            keep = np.any(np.isfinite(a), axis=0)
            if not keep.any():
                continue
            a = a[:, keep]
            ax.plot(steps[keep], np.exp(np.nanmean(np.log(a), axis=0)), color=COLORS[method], label=method)
            ax.fill_between(steps[keep], np.nanmin(a, axis=0), np.nanmax(a, axis=0), color=COLORS[method], alpha=.12)
        for level in LEVELS_MM:
            ax.axhline(level, color=".8", lw=.6, zorder=0)
        ax.set(title=scene, xlabel="Rollouts", xscale="log", yscale="log", xlim=(.9, 270))
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Best tracking RMS so far (mm)")
    fig.savefig(fdir / "convergence_rms.png", dpi=150)
    plt.close(fig)
    # mid-node error along lambda: per method the median over seeds (seeds thin)
    lam = np.arange(1, 201) / 200
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), layout="constrained")
    for scene, ax in zip(SCENES, axes):
        ref = refs[scene]
        for i, iv in enumerate(ref.contacts):
            for a, b in iv:
                ax.axvspan(a / 200, b / 200, color=("#f6d7a7", "#d9c6ea")[i], alpha=.5, lw=0,
                           label=f"reference peg {i + 1} contact" if [a, b] == iv[0] else None)
        for k in ref.side_change:
            ax.axvline(k / 200, color="k", ls="--", lw=.8, label="reference side change")
        for method in METHOD_ORDER:
            errs = [np.asarray(x["err"]) * 1000 for x in done if x["scene"] == scene and x["method"] == method and x.get("err")]
            if not errs:
                continue
            for e in errs:
                ax.plot(lam[:len(e)], e, color=COLORS[method], lw=.4, alpha=.35)
            ax.plot(lam, np.median(np.asarray(errs), axis=0), color=COLORS[method], lw=1.6, label=method)
        ax.set(title=f"{scene}: final mid-node error (median over seeds; seeds thin)", xlabel="λ",
               ylabel="error (mm)", yscale="log")
        ax.legend(fontsize=7, ncol=3)
    fig.savefig(fdir / "midpoint_error_lambda.png", dpi=150)
    plt.close(fig)
    # final rods and gripper paths, seed 0 of every method
    for scene in SCENES:
        ref = refs[scene]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        for ax, dim in zip(axes, (2, 1)):
            for cx, cz, rad in pegs[scene]:
                if dim == 2:
                    ax.add_patch(Circle((cx, cz), rad, color=".8"))
                else:
                    ax.axvspan(cx - rad, cx + rad, color=".9")
            ax.plot(ref.target[:, 0], ref.target[:, dim], color="k", lw=2.4, alpha=.35, label="exp. 1 target")
            U_ref = None
            for method in METHOD_ORDER:
                x = next((x for x in done if x["scene"] == scene and x["method"] == method and x["seed"] == 0), None)
                if x is None:
                    continue
                with np.load(Path(x["result"]).with_suffix(".npz"), allow_pickle=False) as z:
                    if not z["q_traj"].size:
                        continue
                    end = z["q_traj"][-1, :3 * ref.nv].reshape(ref.nv, 3)
                    U, U_ref = z["U_final"], z["U_ref"]
                ax.plot(end[:, 0], end[:, dim], color=COLORS[method], lw=1, label=f"{method} end rod")
                ax.plot(U[:, 6], U[:, 6 + dim], color=COLORS[method], lw=.8, ls=":")
            if U_ref is not None:
                ax.plot(U_ref[:, 6], U_ref[:, 6 + dim], color="k", lw=1.2, ls="--", label="designed gripper path")
            ax.set(xlabel="x (m)", ylabel=("z" if dim == 2 else "y") + " (m)", aspect="equal")
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{scene}, seed 0: end rods (solid) and gripper paths (dotted) of every method")
        fig.savefig(fdir / f"{scene}_final_shapes_gripper.png", dpi=150)
        plt.close(fig)


def gifs(base, rows, workers=1):
    """GIFs of seed 0 of our method and the greedy baseline, per scene."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_path as P
    from utils import save_trajectory_gif
    for scene, config in (("P1", "task_path_pegs_3d.yaml"), ("P2", "task_path_weave_3d.yaml")):
        cfg = P.experiment_config(base / "config" / config)
        env, cp = P.make_env(cfg)
        ref = np.load(base / scene / "targets" / f"{scene}.npz")["ref"]
        for x in rows:
            if x["scene"] != scene or x["status"] != "completed" or x["method"] not in ("state_lbfgs", "greedy") \
                    or x["seed"] != 0:
                continue
            with np.load(Path(x["result"]).with_suffix(".npz"), allow_pickle=False) as z:
                if not z["q_traj"].size:
                    continue
                save_trajectory_gif(list(z["q_traj"]), env, ref, save_path=str(base / "figures"),
                                    filename=f"{scene}_{x['method']}_s0.gif", fps=20, dpi=90, max_frames=100,
                                    title=f"{scene} {x['method']} seed 0", u_traj=z["U_final"],
                                    a1_traj=z["final_a1_ref"], gripper_node=env.nv - 1)


def markdown(base, rows, start, end):
    done = [x for x in rows if x["status"] == "completed" and x["method"] != "H1"]
    first = next(iter(done), None)
    record = read_json(first["result"]) if first else {}
    repro = record.get("repro", {})
    train = repro.get("config_resolved", {}).get("train", {})
    mid = lambda v: f"{median(v):.4g}" if v else "—"  # noqa: E731
    lines = ["# Experiment 2 · P (path tracking with contact)", "", f"- Start {start}", f"- End {end}",
             "- Commit " + repro.get("git", {}).get("commit", "unknown") + (" (dirty)" if repro.get("git", {}).get("dirty") else ""),
             f"- Rollout budget {train.get('max_rollouts')}, infeasible cap {train.get('max_failures')}, "
             f"stop RMS {1000 * float(train.get('stop_rms') or 0):g} mm, success RMS {1000 * float(train.get('solve_rms') or 0):g} mm, "
             f"Adam lr {(train.get('adam') or {}).get('lr')}, snap = infeasible ({train.get('reject_snap')})",
             f"- Gripper keepout 34 mm (peg + rod radius + 10 mm) {keepout_rule(record, train)}; penetration above "
             f"{1000 * float(train.get('penetration_limit') or 0):g} mm rejected.", "",
             "## Methods", "", "| Scene | Method | Runs | Success | Reached stop tolerance | Median final RMS (mm) | Median rollouts | Snap rejections | Infeasible | " + KEEPOUT_COLUMNS + " | Fragile |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for scene in SCENES:
        for method in METHOD_ORDER:
            rs = [x for x in done if x["scene"] == scene and x["method"] == method]
            if not rs:
                continue
            lines.append("| " + " | ".join(map(str, [
                scene, method, len(rs), sum(bool(x.get("solved")) for x in rs), sum(bool(x.get("reached_tolerance")) for x in rs),
                mid([1000 * x["final_rms"] for x in rs if x.get("final_rms") is not None]),
                mid([x["rollouts"] for x in rs if x.get("rollouts") is not None]),
                sum(x.get("snap_rejections") or 0 for x in rs), sum(x.get("failures") or 0 for x in rs),
                *keepout_cells(rs), fragile_cell(rs)])) + " |")
    for scene in SCENES:
        lines += ["", f"## {scene}: runs below each absolute error line · median rollouts to the first hit", "",
                  "| Method | " + " | ".join(f"{lv:g} mm" for lv in LEVELS_MM) + " |", "|---|" + "---:|" * len(LEVELS_MM)]
        for method in METHOD_ORDER:
            rs = [x for x in done if x["scene"] == scene and x["method"] == method]
            if rs:
                cells = []
                for lv in LEVELS_MM:
                    h = [x[f"hit_{lv:g}mm"] for x in rs if x.get(f"hit_{lv:g}mm") is not None]
                    cells.append(f"{len(h)}/{len(rs)} · {mid(h)}")
                lines.append(f"| {method} | " + " | ".join(cells) + " |")
    for scene in SCENES:
        ref = read_json(base / scene / "targets" / f"{scene}.json")
        lines += ["", f"## {scene}: individual runs", "",
                  f"Reference: contact {ref.get('contact_intervals')}, sides {[(s['initial'], s['final'], s['changes']) for s in ref.get('sides', [])]} "
                  "(per peg: first side, last side, change steps; -1 below, +1 above).", "",
                  "| Method | Seed | Final RMS (mm) | Success | Rollouts | Stop | Peak penetration (mm) | Snap rejections | Infeasible by reason | Contact per peg | Sides match | Right peg at end | Twist flips | End shape vs exp. 1 target (mm) |",
                  "|---|---:|---:|---|---:|---|---:|---:|---|---|---|---:|---|---:|"]
        for x in sorted((x for x in rows if x["scene"] == scene and x["method"] != "H1"),
                        key=lambda x: (METHOD_ORDER.index(x["method"]) if x["method"] in METHOD_ORDER else 99, x["seed"])):
            f = lambda v, s=1000, fmt="{:.4g}": "—" if v is None else fmt.format(v * s)  # noqa: E731
            lines.append("| " + " | ".join(map(str, [
                x["method"], x["seed"], f(x.get("final_rms")), x.get("solved", "—"), x.get("rollouts", "—"),
                (x.get("stop") or x["status"])[:48], f(x.get("final_max_penetration")), x.get("snap_rejections", "—"),
                json.dumps(x.get("infeasible_by_reason") or {}, sort_keys=True), x.get("contacts", "—"),
                x.get("sides_match", "—"), x.get("right_peg_final", "—"), x.get("twist_flips", "—"),
                f(x.get("end_shape_rms"), fmt="{:.3g}")])) + " |")
    h1 = [x for x in rows if x["method"] == "H1" and x["status"] == "completed"]
    if h1:
        lines += ["", "## H1: directional derivatives against central differences", "",
                  "| Scene | Seed | State median rel. err | State max | Frozen median rel. err | Sign errors (state / frozen) | Commit |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for x in sorted(h1, key=lambda x: (x["scene"], x["seed"])):
            r = read_json(x["result"])
            d = r.get("dirs", [])
            lines.append(f"| {x['scene']} | {x['seed']} | {r.get('state_relerr_median', float('nan')):.3g} | "
                         f"{r.get('state_relerr_max', float('nan')):.3g} | {r.get('proxy_relerr_median', float('nan')):.3g} | "
                         f"{sum(v['state'] * v['fd'] < 0 for v in d)}/{sum(v['proxy'] * v['fd'] < 0 for v in d)} | "
                         f"{r.get('repro', {}).get('git', {}).get('commit', '—')[:10]} |")
    lines += ["", "## Figures", "", "- [Convergence](figures/convergence_rms.png)",
              "- [Mid-node error along λ](figures/midpoint_error_lambda.png)"]
    lines += [f"- [{p.stem}](figures/{p.name})" for p in sorted((base / "figures").glob("P?_final_shapes_gripper.png"))]
    lines += [f"- [{p.stem}](figures/{p.name})" for p in sorted((base / "figures").glob("*.gif"))]
    lines += ["", "Per-run fields: [logs/summary.csv](logs/summary.csv)."]
    (base / "summary.md").write_text("\n".join(lines) + "\n")


def finish(base, rows, start, end, gif=True):
    """Analyze every completed run, write logs/summary.{json,csv}, the figures and summary.md."""
    import yaml
    refs, pegs, pegs_xz = {}, {}, {}
    for scene, config in (("P1", "task_path_pegs_3d.yaml"), ("P2", "task_path_weave_3d.yaml")):
        if not (base / scene / "targets" / f"{scene}.json").is_file():
            continue
        refs[scene] = Reference(base, scene)
        peg = yaml.safe_load((base / "config" / config).read_text())["peg"]
        all_pegs = [peg, *(dict(peg, **e) for e in peg.get("extra", []))]
        pegs[scene] = [(p["center_xz"][0], p["center_xz"][1], p["radius"]) for p in all_pegs]
        pegs_xz[scene] = [(p["center_xz"][0], p["center_xz"][1]) for p in all_pegs]
    for row in rows:
        if row["status"] == "completed" and row["method"] != "H1" and row["scene"] in refs:
            row.update(analyze(row, base, refs, pegs_xz[row["scene"]]))
    (base / "logs").mkdir(exist_ok=True)
    (base / "logs" / "summary.json").write_text(json.dumps(rows, indent=1, default=str))
    flat = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in row.items() if k != "err"} for row in rows]
    fields = list(dict.fromkeys(k for row in flat for k in row))
    with (base / "logs" / "summary.csv").open("w") as stream:
        w = csv.DictWriter(stream, fields)
        w.writeheader()
        w.writerows(flat)
    figures(base, rows, refs, pegs)
    if gif:
        try:
            gifs(base, rows)
        except Exception as exc:  # a GIF must not cost the summary
            print(f"GIF rendering failed: {exc}", flush=True)
    markdown(base, rows, start, end)
