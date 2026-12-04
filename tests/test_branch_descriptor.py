"""Branch descriptor on the exp4 scenes (runs/exp4_G/prepared): target, Other end state, invariance.

    python -m pytest tests/test_branch_descriptor.py -q      # or, without pytest:
    python tests/test_branch_descriptor.py
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    import pytest
except ImportError:                              # the neural-control env has no pytest
    pytest = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import train_shape as S  # noqa: E402
import branch_descriptor as BD  # noqa: E402

PREPARED = ROOT / "runs/exp4_G/prepared"
if pytest is not None:
    pytestmark = pytest.mark.skipif(not PREPARED.is_dir(), reason="run scripts/exp4_G/prepare_exp4.py first")
BELOW, ABOVE = -1, 1


@lru_cache(maxsize=None)
def scene(name):
    cfg = S.experiment_config(PREPARED / "config" / f"task_{name}.yaml")
    env, cp = S.make_env(cfg)
    return env, cp


def with_positions(env, q, X):
    q = np.array(q, dtype=float)
    q[:env.n_pos] = np.asarray(X, dtype=float).ravel()
    return q


def test_target_left_below_right_above():
    env, cp = scene("Other")
    shape = np.load(PREPARED / "Other/targets/S2.npz")["shape"]
    d = BD.descriptor(env, with_positions(env, cp["q"], shape))
    assert BD.sides(d) == (BELOW, ABOVE)
    assert all(c for _, c in d), d                 # the target touches both pegs


def test_other_initial_end_below_both():
    env, cp = scene("Other")
    for seed in range(5):
        U = np.load(PREPARED / f"Other/inits/S2_s{seed}.npz")["U_init"]
        r = S.T.rollout(env, cp, U, keep_J="none")
        assert r["ok"], r["reason"]
        assert BD.sides(BD.descriptor(env, r["q_list"][-1])) == (BELOW, BELOW)


def test_invariant_under_small_perturbation():
    env, cp = scene("Snap")
    U = np.load(PREPARED / "Snap/inits/S2_s0.npz")["U_init"]
    r = S.T.rollout(env, cp, U, keep_J="none")
    assert r["ok"], r["reason"]
    rng = np.random.default_rng(0)
    for q in (cp["q"], r["q_list"][50], r["q_list"][-1]):
        d0 = BD.descriptor(env, q)
        for _ in range(5):
            dq = rng.standard_normal(q.size)
            assert BD.descriptor(env, q + 1e-6 * dq / np.abs(dq).max()) == d0


def test_margin_matches_rollout_margin():
    env, cp = scene("Same")
    U = np.load(PREPARED / "Same/inits/S1_s0.npz")["U_init"][:10]
    env.kappa_track = True
    try:
        r = S.T.rollout(env, cp, U, keep_J="none")
    finally:
        env.kappa_track = False
    assert r["ok"] and r["min_kappa"] > 0
    k = BD.margin(env, r["q_list"][-1], U[-1])
    assert abs(k - r["kappa"][-1]) <= 1e-6 * max(1.0, abs(k))


if __name__ == "__main__":                       # without pytest: run every test in order
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}", flush=True)
