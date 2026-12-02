"""Render experiment-one animations and comparisons from saved states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))   # load_run (puts src/ on the path)
from load_run import load_run, np, plt, scene  # noqa: E402
from utils import save_trajectory_gif  # noqa: E402

KEYS = {"final": "q_traj", "init": "q_traj_init", "best": "q_traj_best"}
METHODS = {
    "net_state_lbfgs": "State L-BFGS",
    "net_proxy_lbfgs": "Frozen L-BFGS",
    "net_state_adam": "State Adam",
    "net_proxy_adam": "Frozen Adam",
    "rates_state_lbfgs": "Direct rates",
    "net_state_lbfgs_nopegs": "Train without pegs",
    "endpose20_state_lbfgs": "Tuned 20",
    "endpose60_state_lbfgs": "Tuned 60",
    "endpose20aimed_state_none": "Aimed 20",
    "endpose60aimed_state_none": "Aimed 60",
    "greedy_state_greedy": "Greedy",
}


def animate(job):
    source, out, dpi, frames = job
    run = load_run(source.parent, source.stem)
    arrays = run["arrays"]
    env = scene(run)
    written = skipped = 0
    seen = []
    unavailable = []
    for tag, key in KEYS.items():
        fields = (key, f"{tag}_u", f"{tag}_a1_ref")
        if any(field not in arrays for field in fields) or len(arrays[key]) == 0:
            unavailable.append(tag)
            continue
        q, u, a1 = [arrays[field] for field in fields]
        if any(all(np.array_equal(a, b) for a, b in zip((q, u, a1), old)) for old in seen):
            continue
        seen.append((q, u, a1))
        dest = out / f"{source.stem}_{tag}.gif"
        if dest.exists():
            skipped += 1
            continue
        temp = dest.with_suffix(".partial.gif")
        save_trajectory_gif(q, env, None, save_path=str(out), filename=temp.name,
                            fps=15, dpi=dpi, max_frames=frames, title=f"{source.stem} {tag}",
                            target_shape=arrays["target_shape"], u_traj=u, a1_traj=a1)
        temp.replace(dest)
        written += 1
    return source.stem, written, skipped, unavailable


def compare(base, out, seed):
    for label in ("S1", "S2"):
        fig, grid = plt.subplots(3, 4, figsize=(14, 8), sharex=True, sharey=True)
        errors = {}
        for ax, (method, title) in zip(grid.flat, METHODS.items()):
            s = 0 if method.startswith("greedy") else seed
            stem = f"{label}_{method}_s{s}"
            if not (base / label / f"{stem}.npz").is_file():
                ax.set_title(f"{title} (unavailable)")
                continue
            run = load_run(base / label, stem)
            arrays = run["arrays"]
            env = scene(run)
            target = arrays["target_shape"]
            positions = np.array([env.positions(q) for q in arrays["q_traj"]])
            if len(positions):
                end = positions[-1]
                accepted = run["summary"]["final_rms"] is not None
                ax.plot(end[:, 0], end[:, 2], label="Final" if accepted else "Last saved", color="C0")
                free = np.unique(env.free_index[env.free_index < env.n_pos] // 3)
                errors[method] = 1000 * np.sqrt(np.mean(np.sum(
                    (positions[:, free] - target[free]) ** 2, axis=2), axis=1))
            ax.plot(target[:, 0], target[:, 2], "k--", label="Target")
            for obstacle in env.obstacles:
                ax.add_patch(plt.Circle((obstacle.cx, obstacle.cz), obstacle.radius,
                                        color="C1", alpha=.22))
            ax.set_title(title)
            ax.set_aspect("equal")
            ax.legend(fontsize=7)
        grid.flat[-1].axis("off")
        fig.suptitle(f"{label} terminal shapes, seed {seed} (x–z view)")
        fig.supxlabel("x (m)")
        fig.supylabel("z (m)")
        fig.tight_layout()
        fig.savefig(out / f"{label}_terminal_s{seed}.png", dpi=150)
        plt.close(fig)
        if label == "S2":
            fig, ax = plt.subplots(figsize=(8, 4))
            for method in ("net_state_lbfgs", "net_proxy_lbfgs", "greedy_state_greedy", "endpose20_state_lbfgs"):
                if method in errors:
                    ax.plot(np.arange(1, len(errors[method]) + 1), errors[method], label=METHODS[method])
            ax.set(xlabel="Saved rollout step", ylabel="Target RMS (mm)", title=f"S2, seed {seed}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / f"S2_step_error_s{seed}.png", dpi=150)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="figure output directory (default: BASE/figures)")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--dpi", type=int, default=60)
    parser.add_argument("--frames", type=int, default=51)
    parser.add_argument("--seed", type=int, choices=range(5), default=0)
    parser.add_argument("--gifs-in-scene", action="store_true")
    parser.add_argument("--all-seeds", action="store_true")
    args = parser.parse_args()
    args.out = args.out or args.base / "figures"
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = range(5) if args.all_seeds else (args.seed,)
    for seed in seeds:
        if not args.all_seeds or any(args.base.glob(f"S[12]/*_s{seed}.json")):
            compare(args.base, args.out, seed)
    jobs = [(p, p.parent if args.gifs_in_scene else args.out, args.dpi, args.frames) for label in ("S1", "S2")
            for p in sorted((args.base / label).glob(f"{label}_*_s[0-4].json"))
            if p.with_suffix(".npz").is_file()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, written, skipped, unavailable in pool.map(animate, jobs):
            print(f"{name} rendered={written} skipped={skipped} unavailable={','.join(unavailable)}",
                  flush=True)


if __name__ == "__main__":
    main()
