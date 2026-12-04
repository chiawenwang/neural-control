"""Obstacle placement for the RSS teaser v2: one circle, loop rollout only.

    python -m paper_figures.fig_rss_teaser.sweep [--workers 4]

For every candidate of ``config.yaml: obstacle_sweep`` (side, x / clamp
distance, radius) the circle is placed so that it reaches ``depth`` x the
height of the free theta = 0 arch at its x (above: its lowest point; below: its
highest point at minus that height). The rod model, the homotopy
(0 -> +theta_max -> -theta_max -> 0, theta_max of the free arch, same step) and
the contact model are those of ``compute.py``. Per candidate:

* the two snaps (exactly two, A -> B on the way out and B -> A on the way back);
* both critical angles, bisected from the loop's last state before each snap,
  and their shift from the free arch;
* contact (energy > 0) on the folding branch within ``fold_window`` of each
  fold, and on the other branch there;
* loop closure (max node distance, end vs start) in L;
* distinct (theta, s): different shapes visited at one theta must differ in s.

Writes ``data/obstacle_sweep.csv`` (and ``.json`` with the details) and names
the candidate that passes every condition with the largest contact-induced
shift of a critical angle. Nothing is cached; no landscape is computed.
"""
from __future__ import annotations

import paper_figures  # noqa: F401  (BLAS threads)

import argparse
import csv
import json
import multiprocessing as mp
import time

import numpy as np

from paper_figures.fig_rss_teaser import compute as C


def distinct_ok(p, j, L, shape_tol, s_tol):
    """Different shapes (max node distance > shape_tol) visited at one theta
    must differ in s by at least s_tol; returns (ok, worst |ds| among them)."""
    groups = {}
    for k in range(len(j)):
        groups.setdefault(int(j[k]), []).append(k)
    worst = np.inf
    for ks in groups.values():
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                X, Y = p["nodes"][ks[a]], p["nodes"][ks[b]]
                if np.abs(X - Y).max() / L > shape_tol:
                    worst = min(worst, abs(p["s"][ks[a]] - p["s"][ks[b]]) / L)
    return bool(worst >= s_tol), float(worst)


def candidate_job(job):
    cfg, sw, i, spec, ob = job["cfg"], job["sw"], job["i"], job["spec"], job["obstacle"]
    h = cfg["homotopy"]
    rec = {"i": i, "side": spec[0], "x_frac": spec[1], "radius_L": spec[2],
           "depth": spec[3] if len(spec) > 3 else sw["depth"],
           "center_x_m": ob["center"][0], "center_y_m": ob["center"][1], "radius_m": ob["radius"]}
    t0 = time.time()
    try:
        arch = C.build_arch(cfg["model"], ob)
        br = C.initial_branches(arch)
        rec["contact_A0"] = arch.contact_energy(br["upper"]["q"]) / arch.E_unit
        rec["contact_B0"] = arch.contact_energy(br["lower"]["q"]) / arch.E_unit
        thetas, j, leg = C.loop_schedule(job["theta_max"], h["steps"], job["direction"])
        p = C.rollout(arch, br["upper"]["q"], thetas, f"candidate {i}")
        steps, info = C.detect_snap(p, h, arch.L)
        rec["n_snaps"] = int(len(steps))
        rec["snap_steps"] = " ".join(str(int(k)) for k in steps)
        rec["closure_L"] = float(np.abs(p["nodes"][-1] - p["nodes"][0]).max()) / arch.L
        rec["max_contact"] = float(p["contact"].max())
        ok_order = False
        if len(steps) == 2:
            k1, k2 = (int(k) for k in steps)
            ok_order = bool(leg[k1] in (0, 1) and leg[k2] in (2, 3)
                            and np.sign(p["s"][k1]) != np.sign(p["s"][k1 - 1])
                            and np.sign(p["s"][k2]) != np.sign(p["s"][k2 - 1]))
        rec["snaps_ok"] = bool(len(steps) == 2 and ok_order)
        if rec["snaps_ok"]:
            label = C.branch_labels(len(thetas), [k1, k2])
            w = sw["fold_window"]
            for name, k, fold_branch in (("fwd", k1, "A"), ("rev", k2, "B")):
                f = C.bisect_fold(arch, p["nodes"][k - 1].reshape(-1), float(thetas[k - 1]),
                                  float(thetas[k]), h, f"{name} fold")
                tc = f["theta_c"]
                rec[f"theta_c_{name}"] = tc
                rec[f"shift_{name}"] = tc - job["free_theta_c"][name]
                rec[f"contact_at_fold_{name}"] = f["contact_at_fold"]
                near = np.abs(thetas - tc) <= w
                rec[f"contact_folding_branch_{name}"] = bool(
                    np.any(p["contact"][near & (label == fold_branch)] > 0))
                rec[f"contact_other_branch_{name}"] = bool(
                    np.any(p["contact"][near & (label != fold_branch)] > 0))
            rec["distinct_ok"], rec["min_ds_distinct_L"] = distinct_ok(
                p, j, arch.L, sw["distinct_shape_tol"], sw["distinct_s_tol"])
    except Exception as e:                                  # noqa: BLE001  (record and go on)
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    rec["closure_ok"] = bool(rec.get("closure_L", np.inf) < sw["closure_tol"])
    rec["contact_near_fold"] = bool(rec.get("contact_folding_branch_fwd") or
                                    rec.get("contact_folding_branch_rev"))
    rec["passes"] = bool(rec.get("snaps_ok") and rec["closure_ok"] and rec.get("distinct_ok")
                         and rec["contact_near_fold"])
    rec["max_abs_shift"] = max((abs(rec[k]) for k in ("shift_fwd", "shift_rev") if k in rec),
                               default=float("nan"))
    rec["seconds"] = time.time() - t0
    return rec


COLUMNS = ["i", "side", "x_frac", "radius_L", "depth", "center_x_m", "center_y_m", "radius_m",
           "contact_A0", "contact_B0", "n_snaps", "snap_steps", "snaps_ok",
           "theta_c_fwd", "shift_fwd", "contact_folding_branch_fwd", "contact_other_branch_fwd",
           "contact_at_fold_fwd", "theta_c_rev", "shift_rev", "contact_folding_branch_rev",
           "contact_other_branch_rev", "contact_at_fold_rev", "closure_L", "closure_ok",
           "distinct_ok", "min_ds_distinct_L", "contact_near_fold", "max_contact",
           "max_abs_shift", "passes", "seconds", "error"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--config", default=str(C.CONFIG_PATH))
    args = ap.parse_args(argv)
    cfg = C.load_cfg(args.config)
    sw = cfg["obstacle_sweep"]
    C.load_sim2d(cfg["sim2d"]["repo"])
    h = cfg["homotopy"]
    free = C.build_arch(cfg["model"])
    br = C.initial_branches(free)
    # free reference: the folds of the v1 cache (same model and homotopy)
    ref = C.load_or_compute(cfg)["free"]
    free_tc = {"fwd": ref["theta_c"]["theta_c"], "rev": ref["theta_c_rev"]["theta_c"]}
    theta_max, direction = ref["theta_max"], ref["direction"]
    C.log(f"free arch: theta_c {free_tc['fwd']:+.6f} / {free_tc['rev']:+.6f} rad, theta_max "
          f"{theta_max:.6f}; {len(sw['candidates'])} candidates")
    jobs = []
    for i, spec in enumerate(sw["candidates"]):
        ob = C.place_obstacle(spec, sw["depth"], sw["k_contact"], free, br["upper"]["q"])
        jobs.append({"cfg": cfg, "sw": sw, "i": i, "spec": spec, "obstacle": ob,
                     "theta_max": theta_max, "direction": direction, "free_theta_c": free_tc})
    n = max(1, min(args.workers or cfg["landscape"]["workers"], 4, len(jobs)))
    with mp.get_context("fork").Pool(n) as pool:
        recs = pool.map(candidate_job, jobs, chunksize=1)
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(C.DATA_DIR / "obstacle_sweep.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        wr.writeheader()
        for r in recs:
            wr.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    passing = [r for r in recs if r["passes"]]
    best = max(passing, key=lambda r: r["max_abs_shift"]) if passing else None
    (C.DATA_DIR / "obstacle_sweep.json").write_text(json.dumps(
        {"free_theta_c": free_tc, "theta_max": theta_max, "criteria": sw, "candidates": recs,
         "chosen": None if best is None else best["i"]}, indent=1, default=float) + "\n")
    print("\n  i side   x/l   r/L  snaps  th_c fwd (shift)    th_c rev (shift)    contact fwd/rev "
          "closure    distinct  pass")
    for r in recs:
        if "error" in r and "theta_c_fwd" not in r:
            print(f"  {r['i']} {r['side']:5s} {r['x_frac']:.2f} {r['radius_L']:.2f}  "
                  f"{r.get('n_snaps', '-')}  ERROR {r['error'][:80]}")
            continue
        print(f"  {r['i']} {r['side']:5s} {r['x_frac']:.2f} {r['radius_L']:.2f} d{r['depth']:.2f} {r['n_snaps']:>3}  "
              f"{r.get('theta_c_fwd', np.nan):+.4f} ({r.get('shift_fwd', np.nan):+.4f})  "
              f"{r.get('theta_c_rev', np.nan):+.4f} ({r.get('shift_rev', np.nan):+.4f})  "
              f"{str(r.get('contact_folding_branch_fwd', '-')):5s}/{str(r.get('contact_folding_branch_rev', '-')):5s}  "
              f"{r.get('closure_L', np.nan):.1e}  {str(r.get('distinct_ok', '-')):5s}  {r['passes']}")
    print("\nchosen:", "none (no candidate passes every condition)" if best is None else
          f"candidate {best['i']} ({best['side']}, x/l {best['x_frac']}, r {best['radius_L']} L), "
          f"max |shift| {best['max_abs_shift']:.4f} rad")


if __name__ == "__main__":
    main()
