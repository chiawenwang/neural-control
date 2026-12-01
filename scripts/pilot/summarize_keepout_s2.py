"""Pilot of train.keepout: penalty on S2 against paper_v1 (reject), per method and seed.

    python scripts/pilot/summarize_keepout_s2.py [--pilot runs/pilot_keepout_S2]

One line per (method, seed) and source: solved, final RMS, rollouts, failed
rollouts, final keepout clearance of the clamp edge (final_min_keepout; for
paper_v1 runs, which predate it, recomputed from U_final with the same rule,
contact.keepout_clearance) and the stop reason.  Then the pilot runs stopped by
failed rollouts and the failure reasons of the pilot (jsonl evaluations with
ok = false).  A missing file shows n/a.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from contact import keepout_clearance  # noqa: E402

PAPER = ROOT / "runs" / "exp1_S_20261130-1119_paper_v1" / "S2"
METHODS = ("net_state_lbfgs", "net_proxy_lbfgs", "rates_state_lbfgs")
SEEDS = (0, 2, 3)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def recomputed_clearance(path, record):
    """The clamp edge's final keepout clearance [m] from the run's U_final and config (None if unavailable)."""
    try:
        c = record["repro"]["config_resolved"]
        spec = next(s for s in c["task"]["shape_targets"].values() if s.get("gripper_keepout") is not None)
        pegs = [c["peg"], *(dict(c["peg"], **e) for e in c["peg"].get("extra", []))]
        r_rod = c["materials"][c["rod"]["material"]]["R_outer"]
        env = SimpleNamespace(deltaL=c["rod"]["rod_length"] / (c["rod"]["nv"] - 1),
                              gripper_keepout=(np.array([p["center_xz"] for p in pegs], dtype=float),
                                               np.array([p["radius"] + r_rod + spec["gripper_keepout"]
                                                         for p in pegs])))
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
            return keepout_clearance(env, z["U_final"])
    except (OSError, KeyError, StopIteration, ValueError):
        return None


def line(label, path):
    r = read_json(path)
    if r is None:
        return f"  {label:8s} n/a ({path.name} missing)"
    mm = lambda v: "n/a" if v is None else f"{1e3 * v:.4f}"  # noqa: E731
    clear = r.get("final_min_keepout")
    note = ""
    if clear is None:
        clear, note = recomputed_clearance(path, r), " (recomputed)"
    return (f"  {label:8s} solved {str(r.get('solved')):5s}  final_rms {mm(r.get('final_rms')):>9s} mm  "
            f"rollouts {r.get('rollouts', 'n/a')!s:>4s}  failures {r.get('failures', 'n/a')!s:>3s}  "
            f"final_min_keepout {mm(clear):>8s} mm{note}  stop: {r.get('stop', 'n/a')}")


def failure_reasons(jsonl):
    """Counts of the reasons of the failed evaluations (step numbers dropped)."""
    out = Counter()
    try:
        rows = Path(jsonl).read_text().splitlines()
    except OSError:
        return None
    for row in rows:
        try:
            rec = json.loads(row)
        except ValueError:
            continue
        if rec.get("type") == "eval" and rec.get("ok") is False:
            out[re.sub(r"\s*(at|by) step \d+.*$|\s*\(\+.*\)$", "", rec.get("reason") or "?")] += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot", default=str(ROOT / "runs" / "pilot_keepout_S2"),
                    help="pilot directory (results in <pilot>/S2)")
    pilot = Path(ap.parse_args().pilot) / "S2"
    stopped_by_failures, reasons, missing = 0, Counter(), 0
    for method in METHODS:
        for seed in SEEDS:
            name = f"S2_{method}_s{seed}"
            print(f"{method} s{seed}")
            print(line("paper_v1", PAPER / f"{name}.json"))
            print(line("pilot", pilot / f"{name}.json"))
            r = read_json(pilot / f"{name}.json")
            if r is not None and "failed rollouts" in (r.get("stop") or ""):
                stopped_by_failures += 1
            counts = failure_reasons(pilot / f"{name}.jsonl")
            if counts is None:
                missing += 1
            else:
                reasons.update(counts)
    print(f"\nPilot runs stopped by failed rollouts: {stopped_by_failures}/{len(METHODS) * len(SEEDS)}")
    print("Pilot failure reasons (jsonl evaluations with ok = false"
          + (f"; {missing} log(s) n/a" if missing else "") + "):")
    for reason, n in reasons.most_common() or [("none", 0)]:
        print(f"  {n:4d}  {reason}")


if __name__ == "__main__":
    main()
