"""Exp2 P2 round 4: clamped cubic B-spline gripper paths without the lam=0.3 via point,
segmented sampling (N1 steps before first contact, 200-N1 after, w=0.5 in each), criteria of
2026-11-30 round 4 (contact-caused turns/ratio only off contact).

Scene/settings = /tmp/exp2-smooth.py (exp1 S2 start, shared u_end, S.make_env with the
34 mm keepout and 1 mm penetration limit).  9 candidates: parents 0/3/4 x psi +0.6/+0.9/+1.2,
yaw bump psi*sin(pi*lam) on the spline parameter lam.
"""
import sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from importlib.machinery import SourceFileLoader
import numpy as np
from scipy.interpolate import make_interp_spline

d = SourceFileLoader('smooth', '/tmp/exp2-smooth.py').load_module()
from contact import gripper_keepout
OUT = Path('runs/exp2_P_design/bspline3'); OUT.mkdir(exist_ok=True)
M, NF, MID = 200, 800, 15
ANGLE_SCALE = d.P.tracker_opts(d.settings['P2'][0])['angle_scale']
W_ORDER = [0.5, 0.45, 0.55, 0.4, 0.6, 0.35, 0.65, 0.3, 0.7]
EVENT_WINDOW = 3          # steps: a turn this close to a contact start/end is contact-caused
STALL = 0.05              # a gripper step below 5 % of the mean step is a stall
TWIST_JUMP = 0.3          # rad: a one-step sign change of the total twist larger than this is a flip
CANDS = [(3, 1.05), (4, 1.05)]
W = 0.5
W_PRE = 0.9                
N1_ORDER = list(range(55, 66))
TARGET_SIDES = d.classify([d.target], d.S.T.pegs_of(d.settings['P2'][1]))[0]


def spline_of(parent):
    params = dict(d.make_candidates('P2')[parent][0])
    K, P = np.asarray(params['knots']), np.asarray(params['poses'])
    assert K[1] == 0.3 and np.abs(P[1] - P[0]).max() < .011, (K, P[:2])   # the near-duplicate of the start pose
    keep = np.r_[0, np.arange(2, len(K))]                                  # drop it; its yaw change is the bump's
    params.update(knots=K[keep].tolist(), poses=P[keep].tolist(), dropped_via=dict(lam=float(K[1]), pose=P[1].tolist()))
    return params, make_interp_spline(params['knots'], np.asarray(params['poses']), k=3, bc_type='clamped')   # C2, zero end velocity


def pose_path(parent, psi, lam):
    start = d.settings['P2'][3]
    _, sp = spline_of(parent)
    lam = np.asarray(lam, float)
    U = np.tile(start, (len(lam), 1))
    U[:, 6:] = sp(lam)
    U[:, 11] += psi * np.sin(np.pi * lam)
    U[lam >= 1] = d.end
    return U


def grip_steps(U):
    V = np.vstack([d.settings['P2'][3][None], U])[:, 6:]
    D = np.diff(V, axis=0); D[:, 3:] *= ANGLE_SCALE
    return np.linalg.norm(D, axis=1), np.linalg.norm(D[:, :3], axis=1)


def rollout(U, keep_J='last', record=False):
    c, e, cp, start = d.settings['P2']
    E = e.energy; fi = e.free_index
    rows = []

    def on_step(k, info, u):
        q = info['q']; en = E.energy_components(q)
        row = dict(twist=E.total_twist(q), twist_J=en['twist'], bend_J=en['bend'])
        if keep_J == 'all':
            row['eig'] = float(np.linalg.eigvalsh(info['J'][np.ix_(fi, fi)])[0])
        rows.append(row)
    r = d.S.T.rollout(e, cp, U, keep_J='last', record=record, reject_snap=False, on_step=on_step)
    X = np.array([e.positions(q) for q in [cp['q'], *r['q_list']]])
    tr = {k: np.array([row[k] for row in rows]) for k in (rows[0] if rows else {})}
    return r, X, tr


def side_info(X):
    pegs = d.S.T.pegs_of(d.settings['P2'][1])
    sides = d.classify(X, pegs)
    ch = []
    for peg in (0, 1):
        seq = [(k, s[peg]) for k, s in enumerate(sides) if s[peg] is not None]
        ch.append([k for (_, a), (k, b) in zip(seq, seq[1:]) if a != b])
    return sides, ch


def twist_flips(tw):
    out = []
    for k in range(1, len(tw)):
        if np.sign(tw[k]) != np.sign(tw[k - 1]) and abs(tw[k] - tw[k - 1]) > TWIST_JUMP:
            out.append(dict(step=k + 1, before=float(tw[k - 1]), after=float(tw[k])))
    zero = [k + 1 for k in range(1, len(tw)) if np.sign(tw[k]) != np.sign(tw[k - 1])]
    return out, zero


def contact_events(touch):
    ev = []
    for peg in range(touch.shape[1]):
        for f, l in d.intervals(touch[:, peg]):
            ev.append(dict(peg=peg + 1, kind='start', step=f))
            if l < len(touch):
                ev.append(dict(peg=peg + 1, kind='end', step=l + 1))
    return ev


def turns(x, events, touch):
    dx = np.diff(x, axis=0); v = np.linalg.norm(dx, axis=1)
    cos = (dx[1:] * dx[:-1]).sum(1) / np.maximum(1e-30, v[1:] * v[:-1])
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    out = []
    for k in np.flatnonzero(ang > 20) + 1:                  # vertex k = midpoint after step k
        a, b, c = x[k - 1], x[k], x[k + 1]
        A, B, C = np.linalg.norm(b - c), np.linalg.norm(a - c), np.linalg.norm(a - b)
        area = .5 * np.linalg.norm(np.cross(b - a, c - a))
        near = [ev for ev in events if abs(ev['step'] - k) <= EVENT_WINDOW]
        touching = [int(p + 1) for p in np.flatnonzero(touch[max(k - 2, 0):k + 1].any(axis=0))]   # states k-1, k, k+1
        out.append(dict(step=int(k), angle_deg=float(ang[k - 1]), radius_mm=float(A * B * C / max(4 * area, 1e-30) * 1e3),
                        reversal=bool(cos[k - 1] < 0), contact_events=near, touching_pegs=touching,
                        contact_caused=bool(near or touching)))
    return ang, out


def evaluate(U, w=None, lam=None, tag=''):
    c, e, cp, start = d.settings['P2']
    pegs = d.S.T.pegs_of(e)
    r, X, tr = rollout(U, keep_J='all', record=True)
    j = dict(completed=bool(r['ok']), reason=r['reason'], step_reason=r.get('step_reason', ''),
             snap_steps=[int(k + 1) for k in r['snap_steps']], keepout_hit=gripper_keepout(e, U), w=w)
    fail = []
    if not r['ok']:
        fail.append('feasible:' + r['reason'])
    if j['snap_steps']:
        fail.append('snap')
    if not r['ok']:
        j['failures'] = fail; j['passes'] = False
        return j, dict(U=U, X=X, **tr)
    x = X[:, MID]
    touch = r['rec']['touching'].any(axis=2)
    sides, ch = side_info(X)
    flips, zeros = twist_flips(tr['twist'])
    events = contact_events(touch)
    ang, tl = turns(x, events, touch)
    gs, gp = grip_steps(U)
    midgap = [d.P._point_clearance(g, x) for g in pegs]
    endrms = float(np.sqrt(np.mean(np.sum((X[-1, 2:-2] - d.target[2:-2]) ** 2, axis=1))))
    bend = d.S.RT.strain_history(X, e.R_outer)
    m = d.metrics(X)
    vel = np.linalg.norm(np.diff(x, axis=0), axis=1); ratio = vel / vel.mean()
    free_step = ~(touch.any(1) | np.r_[False, touch.any(1)[:-1]])          # neither end of step k touches
    rf = ratio[free_step]; rc = ratio[~free_step]
    step_ratio = dict(noncontact_min=float(rf.min()), noncontact_max=float(rf.max()), noncontact_cv=float(vel[free_step].std() / vel[free_step].mean()),
                      noncontact_steps=int(free_step.sum()), contact_min=float(rc.min()) if rc.size else None,
                      contact_max=float(rc.max()) if rc.size else None,
                      noncontact_out_of_band=[int(k + 1) for k in np.flatnonzero(free_step & ((ratio < .3) | (ratio > 2.5)))])
    free, cf = d.S.make_env(c, pegs=False)
    f = d.S.T.rollout(free, cf, U)
    nopeg = np.array([free.positions(q)[MID] for q in f['q_list']]) if f['ok'] else None
    nopeg_rms = float(np.sqrt(np.mean(np.sum((nopeg - x[1:]) ** 2, axis=1)))) if f['ok'] else None
    checks = dict(
        snap_free=not j['snap_steps'],
        twist_no_flip=not flips,
        stable=bool(tr['eig'].min() > 1e-6),
        keepout=j['keepout_hit'] is None,
        penetration=r['max_penetration'] <= .001,
        self_contact=r['min_self_clearance'] >= 0,
        cap=not r['end_contact'],
        bend=bend['max'] <= .15,
        angles=float(np.abs(U[:, 9:]).max()) <= 1.3,
        side_start=sides[0] == [-1, -1],
        side_left_never=not ch[0],
        side_right_once=len(ch[1]) == 1,
        side_final=sides[-1] == TARGET_SIDES,
        terminal_shape=endrms <= 1e-4,
        early_contact=not touch[:50].any(),
        final_contact=bool(touch[-1].all()),
        contact_30pct=touch.sum(0).max() >= .3 * M,
        mid_clearance=min(midgap) >= .0075,
        contact_necessity=nopeg_rms is not None and nopeg_rms >= .002,
        mid_step_ratio_noncontact=not step_ratio['noncontact_out_of_band'],
        gripper_no_stall=gs.min() >= STALL * gs.mean(),
        gripper_max_over_mean=gs.max() / gs.mean() <= 4,
        no_noncontact_reversal=not any(t['reversal'] and not t['contact_caused'] for t in tl))
    fail += [k for k, v in checks.items() if not v and k != 'snap_free']
    j.update(checks=checks, failures=fail, passes=not fail, metrics=m, sides_initial=sides[0], sides_final=sides[-1],
             target_sides=TARGET_SIDES, side_changes=ch, undefined_side_steps=[k for k, s in enumerate(sides) if None in s],
             twist_flips=flips, twist_zero_crossings=zeros, max_abs_twist=float(np.abs(tr['twist']).max()),
             twist_end=float(tr['twist'][-1]), min_eig=float(tr['eig'].min()), eig_step=int(tr['eig'].argmin() + 1),
             max_penetration=r['max_penetration'], min_self=r['min_self_clearance'], cap_contact=r['end_contact'],
             bend_max=bend['max'], max_abs_angle=float(np.abs(U[:, 9:]).max()), end_rms=endrms,
             contacts=[d.intervals(t) for t in touch.T], contact_counts=touch.sum(0).tolist(), events=events,
             first_contact=int(np.flatnonzero(touch.any(1))[0] + 1) if touch.any() else None,
             min_mid_peg=midgap, nopeg_rms=nopeg_rms, nopeg_reason=None if f['ok'] else f['reason'],
             gripper=dict(min_over_mean=float(gs.min() / gs.mean()), max_over_mean=float(gs.max() / gs.mean()),
                          argmin=int(gs.argmin() + 1), argmax=int(gs.argmax() + 1), mean_mm=float(gs.mean() * 1e3),
                          pos_min_over_mean=float(gp.min() / gp.mean()), pos_max_over_mean=float(gp.max() / gp.mean())),
             turns=tl, step_ratio=step_ratio, n_turns20=len(tl), n_noncontact_turns20=sum(not t['contact_caused'] for t in tl))
    arr = dict(U=U, X=X, ang=ang, touch=touch, nopeg=nopeg if nopeg is not None else np.zeros((0, 3)),
               force=r['rec']['force'], **tr)
    if lam is not None:
        arr['lam'] = lam
    return j, arr


def segment_lam(lf, dsm, dsg, c, n1):
    """lam of the 200 steps: n1 steps on [0, lam_c] (states 0..c), M - n1 on [lam_c, 1],
    each segment sampled uniformly in w*ds_mid/L_mid + (1-w)*ds_grip/L_grip (L of that segment)."""
    out = []
    for a, b, n, w in ((0, c, n1, W_PRE), (c, len(lf) - 1, M - n1, W)):
        m, g = dsm[a:b], dsg[a:b]
        s = np.r_[0, np.cumsum(w * m / m.sum() + (1 - w) * g / g.sum())]
        out.append(np.interp(np.arange(1, n + 1) / n, s, lf[a:b + 1]))
    lam = np.concatenate(out); lam[-1] = 1.0
    return lam


def design(cand):
    parent, psi = cand
    name = f'p{parent}_psi{psi:+.2f}'
    params, _ = spline_of(parent)
    lf = np.r_[0, np.arange(1, NF + 1) / NF]
    Uf = pose_path(parent, psi, lf[1:])
    r, X, tr = rollout(Uf, record=True)
    if not r['ok'] or r['snap_steps']:
        j = dict(name=name, parent=parent, psi=psi, passes=False,
                 failures=['fine replay: ' + (r['reason'] or f"snap at fine step {r['snap_steps']}")],
                 fine_reason=r['reason'], fine_step_reason=r.get('step_reason', ''))
        (OUT / f'{name}.json').write_text(json.dumps(j, indent=2, default=d.S._json_default))
        return j
    xm = X[:, MID]
    dsm = np.linalg.norm(np.diff(xm, axis=0), axis=1)
    dsg, _ = grip_steps(Uf)
    touch = r['rec']['touching'].any(axis=2).any(axis=1)
    c = int(np.flatnonzero(touch)[0]) + 1                     # first touching fine state; lam_c = lf[c]
    tried = []
    best = None
    for n1 in N1_ORDER:
        lam = segment_lam(lf, dsm, dsg, c, n1)
        U = pose_path(parent, psi, lam)
        j, arr = evaluate(U, w=[W_PRE, W], lam=lam)
        j['n_before_contact'] = n1
        tried.append(dict(n1=n1, first_contact=j.get('first_contact'), passes=j['passes'], failures=j['failures']))
        if best is None:
            best = (j, arr)
        if j.get('checks', {}).get('early_contact'):
            best = (j, arr)
            break
    j, arr = best
    j.update(name=name, parent=parent, psi=psi, window='full', spline='cubic B-spline (scipy make_interp_spline k=3, clamped ends), '
             'interpolating the parent via poses', knots=params['knots'], via_poses=params['poses'],
             fine=dict(steps=NF, ok=bool(r['ok']), snaps=[int(k + 1) for k in r['snap_steps']], L_mid=float(dsm.sum()),
                       L_grip=float(dsg.sum()), lam_c=float(lf[c]), c=c),
             n1_trials=tried)
    (OUT / f'{name}.json').write_text(json.dumps(j, indent=2, default=d.S._json_default))
    np.savez_compressed(OUT / f'{name}.npz', **arr, fine_lam=lf, fine_mid=xm, fine_dsm=dsm, fine_dsg=dsg, fine_touch=touch, fine_X=X)
    return j


if __name__ == '__main__':
    with ProcessPoolExecutor(len(CANDS)) as ex:
        rows = list(ex.map(design, CANDS))
    (OUT / 'all_candidates.json').write_text(json.dumps(rows, indent=2, default=d.S._json_default))
    for j in rows:
        print(j['name'], 'w', j.get('w'), 'pass', j['passes'], j['failures'], 'snap', j.get('snap_steps'),
              'first contact', j.get('first_contact'), 'n1 trials', [(t['n1'], t['first_contact']) for t in j.get('n1_trials', [])], flush=True)
