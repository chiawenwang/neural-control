"""No-free-lunch check: terminal branch of task-independent random initializations.

For each seed, the trajectory of ``train_shape.py --init random --param net`` (the
paper's network with its NumPy-seeded random weights, no fitting to any target)
is rolled out once on the scene, and its terminal descriptor recorded
(src/branch_descriptor.py).  The empirical masses of the descriptors over the seeds
are the m_j of the no-free-lunch bound.  Failed rollouts are recorded with their
reason (descriptor ``failed``).

    python scripts/exp4_G/nfl_random.py --config C --out DIR --scene Other --seeds 0 1 ... 19
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import train_shape as S  # noqa: E402  (limits BLAS threads before numpy)
import numpy as np  # noqa: E402
import branch_descriptor as BD  # noqa: E402


def main(a):
    cfg = S.experiment_config(a.config)
    env, cp = S.make_env(cfg)
    u0 = S.initial_control(cfg)
    k_end, M = len(u0) // 2, env.Nsteps
    ws = S.workspace_bounds(cfg, k_end)
    rows = []
    for seed in a.seeds:
        t = time.time()
        param = S.T.make_parameterization("net", M, k_end, hidden=int(cfg.train.get("hidden", 64)), seed=seed)
        U = S.T.commands(u0, param.rates(param.get()), k_end, 1.0 / M)
        r = S.T.rollout(env, cp, U, keep_J="none")
        row = {"seed": int(seed), "ok": bool(r["ok"]), "reason": r["reason"], "snaps": int(r["snaps"]),
               "ws_violation": S.T.workspace_violation(U, k_end, ws), "time": time.time() - t,
               "gripper_travel": float(np.linalg.norm(U[-1, k_end:k_end + 3] - u0[k_end:k_end + 3]))}
        if r["ok"]:
            d = BD.descriptor(env, r["q_list"][-1])
            row.update(descriptor=BD.label(d), sides=list(BD.sides(d)),
                       desc_seq=[BD.label(x) for x in BD.motion_sequence(env, r["q_list"], cp["q"])])
        else:
            row["descriptor"] = "failed"
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"nfl_{a.scene}_{a.seeds[0]:03d}-{a.seeds[-1]:03d}.json").write_text(
        json.dumps({"scene": a.scene, "config": str(a.config), "rows": rows}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scene", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    main(p.parse_args())
