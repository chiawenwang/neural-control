"""Export replay classifications, H1, ablation metrics, and clamp path figures."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    if rows:
        with path.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def peg_side(positions, peg):
    x, z = peg["center_xz"]
    a, b = positions[:-1], positions[1:]
    use = ((a[:, 0]-x)*(b[:, 0]-x) <= 0) & (abs(b[:, 0]-a[:, 0]) > 1e-12)
    a, b = a[use], b[use]
    heights = a[:, 2] + (x-a[:, 0])*(b[:, 2]-a[:, 2])/(b[:, 0]-a[:, 0]) - z
    if not len(heights):
        return "undefined"
    if (heights > 0).all():
        return "above"
    if (heights < 0).all():
        return "below"
    return "mixed"


def failure_class(reason, detail=""):
    if reason in ("gripper_keepout", "penetration_over_limit", "no_decrease"):
        return reason
    if reason.startswith("tunneled"):
        return "tunneling"
    if "energy descent" in detail:
        return "descent_stall"
    if reason.startswith("newton_failed") or reason == "newton":
        return "newton"
    if reason.startswith("snap"):
        return "snap"
    return "other"


def classifications(file, result):
    failed = Counter()
    with file.with_suffix(".jsonl").open() as log:
        for line in log:
            row = json.loads(line)
            if row.get("type") == "eval" and not row["ok"]:
                failed[failure_class(row["reason"], row.get("step_reason", ""))] += 1
    for reason, count in result.get("rejected", {}).items():
        failed[failure_class(reason)] += count
    return dict(failed)


def clamp_plot(file, result, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    config = result["repro"]["config_resolved"]
    peg = config["peg"]
    pegs = [peg, *(dict(peg, **item) for item in peg.get("extra", []))]
    start = config["start"]["u_right"][:3]
    with np.load(file.with_suffix(".npz")) as arrays:
        goal = arrays["U_ref"][-1, -6:-3]
        target = arrays["target_shape"]
        paths = [(label, np.vstack((start, arrays[key][:, -6:-3])), color)
                 for label, key, color in (("Initial", "U_init", "#1467a0"),
                                            ("Final", "U_final", "#bd3759"))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, dim in zip(axes, (2, 1)):
        for p in pegs:
            x, z = p["center_xz"]
            radius = p["radius"]
            if dim == 2:
                patch = Circle((x, z), radius, facecolor=".8", edgecolor=".5")
            else:
                y, half = p["center_y"], p["half_length_y"]
                patch = Rectangle((x-radius, y-half), 2*radius, 2*half, color=".65", alpha=.25)
            ax.add_patch(patch)
        ax.plot(target[:, 0], target[:, dim], color=".45", label="Target rod")
        ax.plot(goal[0], goal[dim], "*", color=".2", label="Design end")
        for label, coords, color in paths:
            ax.plot(coords[:, 0], coords[:, dim], color=color, label=label)
            marks = np.arange(0, len(coords), 20)
            ax.plot(coords[marks, 0], coords[marks, dim], ".", color=color)
            for k in marks:
                ax.annotate(str(k), coords[k, [0, dim]], xytext=(3, 3),
                            textcoords="offset points", fontsize=7, color=color)
        ax.set(xlabel="x (m)", ylabel="z (m)" if dim == 2 else "y (m)", aspect="equal")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{result['target_name']} seed {result['seed']} · state L-BFGS clamp paths")
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def export_run_details(base, rows):
    audit, ablations, h1, plots = [], [], [], []
    mm = lambda value: None if value is None else value * 1000
    for row in rows:
        if row["status"] != "completed":
            continue
        f = Path(row["result"])
        j = read_json(f)
        label = {k: row[k] for k in ("scene", "method", "seed")}
        if row["method"] == "H1":
            for i, d in enumerate(j["dirs"]):
                h1.append(dict(**label, direction=i, **d,
                               state_sign_error=d["state"]*d["fd"] < 0,
                               frozen_sign_error=d["proxy"]*d["fd"] < 0))
            continue
        cfg = j["repro"]["config_resolved"]
        peg = cfg["peg"]
        with np.load(f.with_suffix(".npz")) as z:
            q = z["q_traj"]
            sides = [peg_side(q[-1, :3*j["nv"]].reshape(-1, 3), g)
                     for g in [peg, *peg.get("extra", [])]] if j["final_ok"] and q.size else []
        ev_reason = j["evaluation"]["final"]["values"]["reason"]
        audit.append(dict(**label, final_sides=json.dumps(sides), target_branch=row.get("target_branch"),
                          first_gap_step=row.get("first_gap_step"), final_rms_mm=mm(j["final_rms"]),
                          max_penetration_mm=mm(j.get("final_max_penetration")), solved=j["solved"],
                          rollouts=j["rollouts"], stop=j["stop"], evaluation_reason=ev_reason,
                          infeasible_by_reason=json.dumps(classifications(f, j), sort_keys=True)))
        if row["method"] == "nopegs":
            outcome = ev_reason or ("solved" if j["solved"] else
                                    "admissibility failed" if not j["admissible"] else "above success RMS")
            ablations.append(dict(**label, updates=j["updates"], training_rms_mm=mm(j.get("training_final_rms")),
                                  evaluation_rms_mm=mm(j["final_rms"]), evaluation_outcome=outcome))
        if row["method"] == "state_lbfgs":
            path = f"figures/{row['scene']}_state_lbfgs_s{row['seed']}_initial_vs_final_clamp.png"
            clamp_plot(f, j, base/path)
            plots.append(path)
    write_csv(base/"logs/individual_topology_and_rejections.csv", audit)
    write_csv(base/"logs/nopeg_ablation.csv", ablations)
    write_csv(base/"logs/H1_direction_errors.csv", h1)
    with (base/"summary.md").open("a") as f:
        f.write("\n## Run details and figures\n\n")
        if audit:
            f.write("[Final topology, stopping reasons and trial failures](logs/individual_topology_and_rejections.csv)\n\n")
        if ablations:
            f.write("[No-peg training and with-peg evaluation](logs/nopeg_ablation.csv)\n\n")
        if h1:
            f.write("[H1 directional derivatives](logs/H1_direction_errors.csv)\n\n")
            f.write("| Scene | Seed | Same branch | State median | Frozen median | Signs wrong (state/frozen) |\n")
            f.write("|---|---:|---:|---:|---:|---:|\n")
            for scene, seed in sorted({(r["scene"], r["seed"]) for r in h1}):
                z = [r for r in h1 if r["scene"] == scene and r["seed"] == seed]
                f.write(f"| {scene} | {seed} | {sum(r['same_branch'] for r in z)}/{len(z)} | "
                        f"{median(r['state_relerr'] for r in z):.3g} | {median(r['proxy_relerr'] for r in z):.3g} | "
                        f"{sum(r['state_sign_error'] for r in z)}/{sum(r['frozen_sign_error'] for r in z)} |\n")
        f.write("\n[Convergence](figures/convergence_rms.png)\n\n")
        for path in sorted(plots):
            f.write(f"- [{Path(path).stem}]({path})\n")
        for path in sorted((base/"figures").glob("S?_terminal_s*.png")):
            f.write(f"- [{path.stem}](figures/{path.name})\n")
