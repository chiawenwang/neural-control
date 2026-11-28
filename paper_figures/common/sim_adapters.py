"""Thin adapters over ``src/``: material presets, stability checks, env stepping.

The figures never change the simulator. Everything goes through the public
pieces of ``src/``: ``SimulatorEnv_3D`` for the rod and
:func:`newton.solve_equilibrium` for every equilibrium. What this module adds:

* **stability**: Newton returns *any* root, saddles included (see the
  quasi-static-branch caveat in the README). :func:`stable_env_step` checks an
  accepted state for a positive definite Hessian over its free DOFs and, if it
  is not, kicks it along the unstable mode and re-solves.

The 2D pieces that used to live here (the planar arch of Fig. 1(a), circle
contact) were removed with the 2D simulator; they are in the git tag
``before-remove-2d``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from paper_figures.common.paths import use_src

use_src()

from config import load_config                          # noqa: E402  (src/)
from env_factory import resolve_material                # noqa: E402
from newton import solve_equilibrium                    # noqa: E402


# ---------------------------------------------------------------- materials

def material_params(name: str) -> dict:
    """A ``materials:`` preset of configs/default.yaml, resolved by src/env_factory."""
    base = load_config(None)
    return resolve_material({"rod": {"material": name},
                             "materials": base.get("materials")})


# -------------------------------------------------------------------- solves

@dataclass
class Solve:
    """One accepted (or failed) equilibrium, with what it cost."""
    q: np.ndarray
    ok: bool
    J: np.ndarray                  # Hessian of the total potential (solve_equilibrium's J)
    iterations: int                # Newton iterations over every attempt
    min_eig: float                 # lowest eigenvalue over the solved-for DOFs
    attempts: list = field(default_factory=list)   # (kind, iterations, converged)

    @property
    def stable(self) -> bool:
        return self.ok and self.min_eig >= 0.0


def lowest_mode(J, free):
    """Lowest eigenpair of the Hessian block ``J[free, free]``, sign-fixed so the
    largest component is positive (deterministic kicks)."""
    H = J[np.ix_(free, free)]
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    v = V[:, 0]
    v = v * np.sign(v[np.argmax(np.abs(v))])
    return float(w[0]), v, float(np.abs(np.diag(H)).max())


# ------------------------------------------------------- generic env stepping

def stable_env_step(env, control, *, kicks=6, amp=1e-3):
    """``env.step(control)`` followed by stability kicks.

    ``SimulatorEnv_3D`` has no stability check, and a compressed rod can sit on
    an unstable straight branch (see the README). Returns ``(info, n_kicks,
    min_eig)``; ``env.q`` holds the accepted state.
    """
    _, _, info = env.step(control)
    if not info["converged"]:
        return info, 0, float("nan")
    J, free = info["J"], env.free_index
    w0, v, scale = lowest_mode(J, free)
    n_kicks = 0
    for _ in range(kicks):
        if w0 >= -1e-9 * scale:
            break
        q_try = env.q.copy()
        q_try[free] += amp * v / np.abs(v).max()
        q_new, flag, J_new, _ = solve_equilibrium(
            q_try, energy=env.energy, W=env.W, free_index=free, dim=env.dim,
            tol=env.tol, obstacles=env.obstacles, n_pos=getattr(env, "n_pos", None),
            max_iter=env.max_newton_iter)
        if flag < 0:
            break
        env.q, J = q_new, J_new
        n_kicks += 1
        w0, v, scale = lowest_mode(J, free)
    info["q"] = env.q.copy()
    info["J"] = J
    return info, n_kicks, w0
