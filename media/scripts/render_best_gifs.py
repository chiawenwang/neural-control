"""GIF of the best run of our method (state L-BFGS) per scene of the v2 experiments.

The best run is the solved ``<scene>_net_state_lbfgs_s<seed>`` with the lowest
final RMS; its GIF goes next to it as ``<scene>_best_net_state_lbfgs_s<seed>.gif``
(replacing an older one).  Style: ``utils.save_trajectory_gif``.

    python media/scripts/render_best_gifs.py [--scenes S1 S2 P1 P2] [--dpi 110] [--frames 100]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # media/scripts/ -> repository root
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

S = ROOT / "runs/exp1_S/v2_20261201-0434"
P = ROOT / "runs/exp2_P/v2_20261201-0528"
SCENES = {"S1": (S, None, "shape formation"), "S2": (S, None, "shape formation"),
          "P1": (P, "task_path_pegs_3d.yaml", "path tracking"),
          "P2": (P, "task_path_weave_3d.yaml", "path tracking")}


def best(base, scene):
    runs = [(json.loads(p.read_text()), p) for p in sorted((base / scene).glob(f"{scene}_net_state_lbfgs_s[0-9].json"))]
    runs = [(r, p) for r, p in runs if r.get("solved") and r.get("final_rms") is not None]
    return min(runs, key=lambda t: t[0]["final_rms"])


def render(job):
    scene, dpi, frames = job
    from utils import save_trajectory_gif
    base, config, task = SCENES[scene]
    r, path = best(base, scene)
    seed = path.stem.rsplit("_s", 1)[1]
    name = f"{scene}_best_net_state_lbfgs_s{seed}.gif"
    title = f"{scene}  {task}"
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
        if config is None:
            from load_run import load_run, scene as make_scene
            env = make_scene(load_run(path.parent, path.stem))
            save_trajectory_gif(list(z["q_traj"]), env, None, save_path=str(path.parent), filename=name,
                                fps=20, dpi=dpi, max_frames=frames, title=title,
                                target_shape=z["target_shape"], u_traj=z["final_u"],
                                a1_traj=z["final_a1_ref"])
        else:
            import train_path as TP
            env, _ = TP.make_env(TP.experiment_config(base / "config" / config))
            ref = np.load(base / scene / "targets" / f"{scene}.npz")["ref"]
            save_trajectory_gif(list(z["q_traj"]), env, ref, save_path=str(path.parent), filename=name,
                                fps=20, dpi=dpi, max_frames=frames, title=title, u_traj=z["U_final"],
                                a1_traj=z["final_a1_ref"], gripper_node=env.nv - 1)
    return path.parent / name, r["final_rms"], r["rollouts"], r.get("robust")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--dpi", type=int, default=110)
    parser.add_argument("--frames", type=int, default=100)
    args = parser.parse_args()
    with ProcessPoolExecutor(len(args.scenes)) as pool:
        for out, rms, n, robust in pool.map(render, [(s, args.dpi, args.frames) for s in args.scenes]):
            print(f"{out}  final_rms {1e3 * rms:.4f} mm  rollouts {n}  robust {robust}", flush=True)


if __name__ == "__main__":
    main()
