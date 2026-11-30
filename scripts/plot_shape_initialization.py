"""Plot shape-design and initialization paths from an experiment snapshot."""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np


def first_gap(shapes, pegs):
    """First rod-segment crossing between two peg axes and within their axial span."""
    if len(pegs) != 2:
        return None
    left, right = sorted(pegs, key=lambda peg: peg.cx)
    center = np.array([left.cx, left.cz])
    direction = np.array([right.cx, right.cz]) - center
    length = np.linalg.norm(direction)
    if length == 0:
        return None
    for step, shape in enumerate(shapes, 1):
        for a, b in zip(shape[:-1], shape[1:]):
            edge = b - a
            offset = center - a[[0, 2]]
            determinant = edge[0]*direction[1] - edge[2]*direction[0]
            if abs(determinant) < 1e-12:
                continue
            u = (offset[0]*direction[1] - offset[1]*direction[0]) / determinant
            t = (offset[0]*edge[2] - offset[1]*edge[0]) / determinant
            y = a[1] + u*edge[1]
            if (0 <= u <= 1 and left.radius + left.r_rod < t*length
                    < length - right.radius - right.r_rod
                    and all(abs(y-p.cy) < p.half_length-p.r_rod for p in pegs)):
                return step
    return None


def trajectory_data(out, name, cfg, env, checkpoint):
    import train_shape as train

    out = Path(out)
    with np.load(out / 'targets' / f'{name}.npz') as z:
        target, design, shapes = (z[k] for k in ('shape', 'U_ref', 'shapes'))
    u0 = train.initial_control(cfg)
    pegs = train.T.pegs_of(env)
    start_shape = env.positions(checkpoint['q'])
    starts_in_gap = first_gap([start_shape], pegs) is not None

    def gap_step(states):
        return 0 if starts_in_gap else first_gap(states, pegs)

    paths = {('design', None): (design, shapes, gap_step(shapes))}
    for file in sorted((out / 'inits').glob(f'{name}_s*.npz')):
        seed_match = re.fullmatch(rf'{re.escape(name)}_s(\d+)', file.stem)
        if not seed_match:
            continue
        seed = int(seed_match[1])
        with np.load(file) as z:
            commands = z['U_init']
            network = z['U_network'] if 'U_network' in z else None
        if network is None:
            param = train.T.make_parameterization('net', len(design), 6, hidden=int(cfg.train.get('hidden', 64)), seed=seed)
            rec = json.loads((out / 'targets' / f'{name}.json').read_text())
            fit = param.from_piecewise_rates if rec.get('frozen_target') else param.from_rates
            xi, _ = fit(train.rates_of(commands, u0, len(u0)//2, len(design)))
            network = train.T.commands(u0, param.rates(xi), len(u0)//2, 1/len(design))
        for tag, controls in [('command', commands), ('network', network)]:
            archive = out / f'{name}_net_state_lbfgs_s{seed}.npz'
            recorded = None
            if archive.is_file() and tag == 'network':
                with np.load(archive) as z:
                    if np.array_equal(z['init_u'], controls) and len(z['q_traj_init']) == len(controls):
                        recorded = np.array([env.positions(q) for q in z['q_traj_init']])
            if recorded is None:
                r = train.T.rollout(env, checkpoint, controls)
                recorded = np.array([env.positions(q) for q in r['q_list']]).reshape(-1, env.nv, 3)
                if not r['ok']:
                    print(f'{name} seed {seed} {tag}: partial playback ({r["reason"]})', flush=True)
            paths[tag,seed] = (controls, recorded, gap_step(recorded))
    return target, u0, pegs, paths


def plot_initialization(out, name, cfg, env, checkpoint):
    out = Path(out)
    figures = (out.parent if out.name == name else out) / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    target, u0, pegs, paths = trajectory_data(out, name, cfg, env, checkpoint)
    terminal = paths['design', None][0][-1, -6:-3]
    colors = plt.get_cmap('tab10')
    frame_cmap = plt.get_cmap('viridis')

    def scenery(ax, dim):
        for p in pegs:
            if dim == 2:
                patch = Circle((p.cx,p.cz), p.radius, facecolor='0.75', ec='0.35', fill=True)
            else:
                patch = Rectangle((p.cx-p.radius,p.cy-p.half_length), 2*p.radius, 2*p.half_length,
                                  facecolor='0.8', edgecolor='0.5', alpha=.35)
            ax.add_patch(patch)
        if len(pegs) == 2:
            center = np.mean([[p.cx, p.cy, p.cz] for p in pegs], axis=0)
            ax.plot(center[0], center[dim], 'P', color='0.35', label='Gap midpoint')
            if dim == 2:
                ax.axvline(center[0], color='0.5', ls=':', lw=.8)
                ax.axvline(terminal[0], color='#b13755', ls=':', lw=.8)
        ax.plot(target[:,0], target[:,dim], color='#b13755', lw=1.8, label='Target rod')
        ax.plot(terminal[0], terminal[dim], '*', ms=11, color='#b13755', label='Design end clamp')
        ax.set(xlabel='x (m)', ylabel=f'{("y" if dim == 1 else "z")} (m)', aspect='equal')
        ax.grid(alpha=.16)

    def path_line(ax, key, dim, labels=False):
        controls, _, crossing = paths[key]
        tag, seed = key
        x = np.vstack((u0, controls))[:, -6:-3]
        color = 'black' if seed is None else colors(seed % 10)
        style = '--' if tag == 'network' else '-'
        label = 'Design' if seed is None else f'{seed} {tag}'
        ax.plot(x[:,0], x[:,dim], style, color=color,
                lw=1.0 if tag == 'network' else 2.1, alpha=.9 if tag == 'network' else .65, label=label)
        marks = np.arange(20,len(x)-1,20)
        ax.plot(x[marks,0], x[marks,dim], '|', color=color)
        ax.plot(x[[0,-1],0], x[[0,-1],dim], 'o', color=color, ms=3, fillstyle='none')
        if crossing is not None:
            ax.plot(x[crossing,0], x[crossing,dim], 'x', color=color)
        if labels:
            for k in sorted(set([0, len(x)-1, *marks, *([] if crossing is None else [crossing])])):
                ax.annotate(str(k), x[k,[0,dim]], xytext=(3,3), textcoords='offset points',
                            fontsize=7, color=color)

    def rods(ax, key, dim, stride=10):
        _, states, crossing = paths[key]
        frames = [(0,env.positions(checkpoint['q']))] + [
            (k, states[k-1]) for k in sorted(set(range(stride,len(states)+1,stride)) | ({crossing} if crossing else set()))]
        for k, shape in frames:
            ax.plot(shape[:,0],shape[:,dim], color=frame_cmap(k/len(paths[key][0])),
                    lw=1.8 if k == crossing else .9, alpha=.9 if k == crossing else .58)

    for dim, plane in [(2,'xz'), (1,'xy')]:
        fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
        scenery(ax,dim)
        if dim == 1:
            rods(ax, ('design', None), dim, 20)
        for key in paths:
            path_line(ax,key,dim,labels=key[0]=='design')
        ax.set_title(f'{name} clamp paths · open circles: endpoints · ×: first rod/axis-segment intersection')
        ax.legend(ncol=2,fontsize=7)
        fig.savefig(figures / f'{name}_initialization_all_{plane}.png',dpi=160)
        plt.close(fig)
    for tag,seed in paths:
        if tag != 'command':
            continue
        fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained')
        for ax,dim in zip(axs,(2,1)):
            scenery(ax,dim)
            rods(ax,('network',seed),dim)
            for key in [('design',None),('command',seed),('network',seed)]:
                path_line(ax,key,dim,labels=key==('network',seed))
        axs[0].legend(fontsize=7,ncol=2)
        fig.colorbar(plt.cm.ScalarMappable(cmap=frame_cmap), ax=list(axs), label='λ')
        gap=paths['network',seed][2]
        fig.suptitle(f'{name} seed {seed} · network rod shapes every 10 steps · first gap step {gap if gap is not None else "—"}')
        fig.savefig(figures / f'{name}_initialization_s{seed}_shapes.png',dpi=160)
        plt.close(fig)
    return paths


def main():
    import train_shape as train

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    args = parser.parse_args()
    for scene, task in [('S1','pegs'),('S2','weave')]:
        cfg = train.experiment_config(args.experiment/'config'/f'task_shape_{task}_3d.yaml')
        env, checkpoint = train.make_env(cfg)
        plot_initialization(args.experiment/scene, scene, cfg, env, checkpoint)


if __name__ == '__main__':
    main()
