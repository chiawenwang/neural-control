"""Summarize saved experiment-one trajectories."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np


def branch_fields(result, record):
    config = record["repro"]["config_resolved"]
    peg = config["peg"]
    centers = np.asarray([peg["center_xz"], peg["extra"][0]["center_xz"]])
    axis = centers[1] - centers[0]
    nv = record["nv"]
    with np.load(result.with_suffix(".npz"), allow_pickle=False) as arrays:
        q = arrays["q_traj"]
        if not q.size:
            return None, None
        path = q[:, :3 * nv].reshape(-1, nv, 3)[..., [0, 2]]
    edge = np.diff(path, axis=1)
    offset = centers[0] - path[:, :-1]
    det = edge[..., 0] * axis[1] - edge[..., 1] * axis[0]
    s = np.divide(offset[..., 0] * axis[1] - offset[..., 1] * axis[0], det,
                  out=np.full_like(det, np.nan), where=abs(det) > 1e-12)
    t = np.divide(offset[..., 0] * edge[..., 1] - offset[..., 1] * edge[..., 0], det,
                  out=np.full_like(det, np.nan), where=abs(det) > 1e-12)
    # Include the rod radius in the minimum distance from either axis.
    rod_radius = config["materials"][config["rod"]["material"]]["R_outer"]
    margin = (peg["radius"] + rod_radius) / np.linalg.norm(axis)
    hits = np.flatnonzero(((s >= 0) & (s <= 1) & (t > margin) & (t < 1-margin)).any(axis=1))
    first = int(hits[0]+1) if len(hits) else None
    end = path[-1]
    signs = []
    for x, z in centers:
        a, b = end[:-1], end[1:]
        keep = ((a[:, 0]-x)*(b[:, 0]-x) <= 0) & (abs(b[:, 0]-a[:, 0]) > 1e-12)
        a, b = a[keep], b[keep]
        signs.append(a[:, 1] + (x-a[:, 0])*(b[:, 1]-a[:, 1])/(b[:, 0]-a[:, 0]) - z)
    branch = None
    if record.get("final_ok") and all(len(h) for h in signs):
        branch = bool(first is not None and (signs[0] < 0).all() and (signs[1] > 0).all())
    return first, branch


def keepout_fields(record):
    """``final_min_keepout`` [m], the final commands' clamp-edge clearance of the
    gripper keepout, and ``inside_iterate``, whether an admissible evaluation
    (``ok``) of the training had its clamp edge inside the keepout
    (``min_keepout_edge < 0``; never with ``train.keepout: reject``, which
    rejects those); None where the record predates them."""
    log = record.get("evals") or {}
    inside = (any(ok and v is not None and v < 0 for ok, v in zip(log.get("ok", []), log["min_keepout_edge"]))
              if "min_keepout_edge" in log else None)
    return {"final_min_keepout": record.get("final_min_keepout"), "inside_iterate": inside}


def keepout_cells(rs):
    """Summary cells: median final keepout clearance (mm), the runs with an accepted
    iterate inside the keepout, and the smallest final keepout clearance (mm)."""
    clear = [1000 * r["final_min_keepout"] for r in rs if r.get("final_min_keepout") is not None]
    known = [r["inside_iterate"] for r in rs if r.get("inside_iterate") is not None]
    return [f"{median(clear):.4g}" if clear else "—", f"{sum(known)}/{len(known)}" if known else "—",
            f"{min(clear):.4g}" if clear else "—"]


def fragile_cell(rs):
    """Runs whose final motion is not robust (``robust`` False; train_shape.robustness);
    — when no run records it."""
    known = [r["robust"] for r in rs if r.get("robust") is not None]
    return str(sum(not v for v in known)) if known else "—"


KEEPOUT_COLUMNS = ("Median final keepout clearance (mm) | Runs with an accepted iterate inside the keepout | "
                   "Min final keepout clearance (mm)")


def keepout_rule(record, train):
    """How the training treated the gripper keepout (the summary's ``keepout_mode``;
    records without it are reject runs)."""
    if record.get("keepout_mode", "reject") == "penalty":
        kp = train.get("keepout_penalty") or {}
        return (f"as boundary loss (weight {float(kp.get('weight')):g}, smoothing "
                f"{1000 * float(kp.get('smoothing')):g} mm); evaluation requires the clamp edge clear of it")
    return "rejected"


def markdown(base, rows, start, end):
    groups = defaultdict(list)
    for r in rows:
        if r['method'] != 'H1' and r['status'] == 'completed':
            groups[r['scene'], r['method']].append(r)
    first = next((v[0] for v in groups.values()), None)
    record = json.loads(Path(first['result']).read_text()) if first else {}
    repro = record.get('repro', {})
    train = repro.get('config_resolved', {}).get('train', {})
    settings = {k: train.get(k) for k in ('max_rollouts', 'max_failures', 'workspace',
                                          'solve_rms', 'stop_rms', 'stop_margin', 'adam')}
    lines = ['# Experiment 1 · S', '', f'- Start {start}', f'- End {end}',
             '- Commit ' + repro.get('git', {}).get('commit', 'unknown'),
             f'- Settings {json.dumps(settings)}',
             f'- Maximum rollouts per run: {train.get("max_rollouts", "—")}', '',
             '| Scene | Method | Runs | Solved | Reached tolerance | Median rollouts to tolerance | Median RMS (mm) | Median rollouts | Final snaps | Infeasible | W excursions | ' + KEEPOUT_COLUMNS + ' | Fragile |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    copied = base / "copied_s1.json"
    spec = repro.get("config_resolved", {}).get("task", {}).get("shape_targets", {})
    margin = next((item["gripper_keepout"] for item in spec.values() if "gripper_keepout" in item), None)
    if margin is not None:
        lines[7:7] = [f'- Active clamp edge keepout: peg radius + rod radius + {margin*1000:g} mm, '
                      f'{keepout_rule(record, train)}.',
                      ('- Penetration is recorded only. Tunneling rejection remains active.'
                       if train.get("penetration_limit") is None else
                       f'- Penetration above {1000*train["penetration_limit"]:g} mm is rejected in training and evaluation. Tunneling rejection remains active.')]
    if copied.is_file():
        origin = json.loads(copied.read_text())
        lines[7:7] = [f'- S1 copied from {origin["directory"]}, commit {origin["commit"]}.',
                      '- S2 executed in this batch.']
    def mid(values):
        return f'{median(values):.4g}' if values else '—'
    for (scene, method), rs in sorted(groups.items()):
        hits = [r['rollouts_to_tolerance'] for r in rs if r.get('rollouts_to_tolerance') is not None]
        rms = [1000*r['final_rms'] for r in rs if r.get('final_rms') is not None]
        values = [scene, method, len(rs), sum(bool(r['solved']) for r in rs), len(hits), mid(hits), mid(rms),
                  mid([r['rollouts'] for r in rs]), sum(r['final_snaps'] or 0 for r in rs),
                  sum(r['failures'] or 0 for r in rs), sum((r['final_ws_violation'] or 0)>0 for r in rs),
                  *keepout_cells(rs), fragile_cell(rs)]
        lines.append('| ' + ' | '.join(map(str, values)) + ' |')
    references = sorted({row["e_fit"] for row in rows if row.get("e_fit") is not None})
    if len(references) == 1:
        floor = references[0]
        margin = train.get("stop_margin")
        lines += ['', f'Common e_fit = {1000*floor:.6f} mm.']
        if margin is not None and train.get("stop_rms") is None:
            lines.append(f'Stopping tolerance = {1000*(floor+margin):.6f} mm.')
    for scene in ("S1", "S2"):
        lines += ["", f"## {scene} absolute RMS hits and median first-hit rollout", "",
                  "| Method | " + " | ".join(f"{level:g} mm" for level in LEVELS_MM) + " |",
                  "|---|" + "---:|" * len(LEVELS_MM)]
        for (label, method), rs in sorted(groups.items()):
            if label != scene:
                continue
            values = [method]
            for level in LEVELS_MM:
                key = f"hit_{level:g}mm"
                hits = [r[key] for r in rs if r.get(key) is not None]
                values.append(f"{len(hits)}/{len(rs)} · {mid(hits)}")
            lines.append("| " + " | ".join(values) + " |")
    lines += ['', '## Individual runs', '',
              '| Scene | Method | Seed | Status | RMS (mm) | RMS − e_fit (mm) | Solved | Rollouts | Snaps | Infeasible | W violation | Peak penetration (mm) | Gap step | Target-side branch |',
              '|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|']
    for r in sorted(rows, key=lambda x: (x['scene'], x['method'], x['seed'])):
        rms = r.get('final_rms')
        values = [r['scene'], r['method'], r['seed'], r['status'], None if rms is None else f'{1000*rms:.4g}',
                  None if r.get('excess_rms') is None else f'{1000*r["excess_rms"]:.4g}',
                  *(r.get(k) for k in ('solved', 'rollouts', 'final_snaps', 'failures',
                                      'final_ws_violation')),
                  None if r.get('final_max_penetration') is None else 1000*r['final_max_penetration'],
                  r.get('first_gap_step'), r.get('target_branch')]
        lines.append('| ' + ' | '.join('—' if v is None else str(v) for v in values) + ' |')
    (base / 'summary.md').write_text('\n'.join(lines) + '\n')


LEVELS_MM = (5, 1, .3, .1, .05)


def recorded_errors(result, record):
    """Recorded trial costs on the evaluation scene."""
    if record.get("trained_without_pegs"):
        if record.get("admissible") and record.get("final_rms") is not None:
            return np.array([record["rollouts"]]), np.array([record["final_rms"]])
        return np.array([]), np.array([])
    if record.get("param") == "greedy":
        with np.load(result.with_suffix(".npz"), allow_pickle=False) as blob:
            return blob["eval_rollouts"], blob["eval_rms"]
    log = record.get("evals", {})
    costs = np.asarray(log.get("rms", []), dtype=float)
    ok = np.asarray(log.get("ok", []), dtype=bool) & np.isfinite(costs)
    return np.asarray(log.get("rollouts", []))[ok], costs[ok]


def convergence_figures(base, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = base / "figures"
    directory.mkdir(exist_ok=True)
    steps = np.arange(1, 301)
    for excess in (False,):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True, sharey=True,
                                 layout="constrained")
        for scene, ax in zip(("S1", "S2"), axes):
            groups = defaultdict(list)
            for row in rows:
                if row["scene"] != scene or row["status"] != "completed" or row["method"] == "H1":
                    continue
                file = Path(row["result"])
                x, y = recorded_errors(file, json.loads(file.read_text()))
                if not len(x):
                    continue
                costs = 1000 * (y - (row["e_fit"] if excess else 0))
                groups[row["method"]].append((x, np.maximum(costs, .0001)))
            for method, traces in groups.items():
                if method == "greedy":
                    x, y = traces[0]
                    ax.plot(np.maximum(x, 1), np.minimum.accumulate(y), label=method)
                elif method.startswith("aimed") or method == "nopegs":
                    ax.scatter([x[0] for x, y in traces], [y[0] for x, y in traces], label=method)
                else:
                    data = []
                    for x, y in traces:
                        j = np.searchsorted(x, steps, side="right") - 1
                        data.append(np.where(j >= 0, np.minimum.accumulate(y)[np.maximum(j, 0)], np.nan))
                    a = np.asarray(data)
                    keep = np.any(np.isfinite(a), axis=0)
                    a = a[:, keep]
                    line, = ax.plot(steps[keep], np.exp(np.nanmean(np.log(a), axis=0)), label=method)
                    ax.fill_between(steps[keep], np.nanmin(a, axis=0), np.nanmax(a, axis=0),
                                    color=line.get_color(), alpha=.12)
            ax.set(title=scene, xlabel="Rollouts", xscale="log", yscale="log", xlim=(.9, 310))
            if groups:
                ax.legend(fontsize=7)
            ax.grid(alpha=.2)
        axes[0].set_ylabel("RMS above fit reference (mm)" if excess else "RMS (mm)")
        fig.savefig(directory / ("convergence_excess.png" if excess else "convergence_rms.png"), dpi=150)
        plt.close(fig)
