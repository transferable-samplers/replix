"""Energy minimization of starting structures for MD / REMD (which have no minimizer of their own).

``minimize_energy`` is an L-BFGS that stops when the RMS force component is <= ``tolerance`` kJ/mol/nm, like
OpenMM's LocalEnergyMinimizer, optionally followed by a SHAKE projection
onto distance constraints. ``minimize_with_constraints`` is the version to use for an ``HBonds`` system.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike


def shake_positions(
    x_ref: np.ndarray,
    x_new: ArrayLike,
    pairs: ArrayLike,
    distances: ArrayLike,
    inv_mass: np.ndarray,
    tol: float = 1e-8,
    max_iterations: int = 150,
) -> np.ndarray:
    """SHAKE: move ``x_new`` along the *reference* bond
    vectors, all constraints at once per sweep, until every |d - d0|/d0 <= tol. float64, numpy.
    """
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    distances = np.asarray(distances, dtype=float).reshape(-1)
    i, j = pairs[:, 0], pairs[:, 1]
    r_ref = x_ref[i] - x_ref[j]
    red_inv_mass = inv_mass[i] + inv_mass[j]
    x = np.array(x_new, dtype=float)
    d0sq = distances**2
    for _ in range(max_iterations):
        r = x[i] - x[j]
        rsq = np.einsum("ij,ij->i", r, r)
        if np.max(np.abs(np.sqrt(rsq) - distances) / distances) <= tol:
            break
        g = (d0sq - rsq) / (2.0 * red_inv_mass * np.einsum("ij,ij->i", r, r_ref))
        delta = g[:, None] * r_ref
        np.add.at(x, i, inv_mass[i, None] * delta)
        np.add.at(x, j, -inv_mass[j, None] * delta)
    return x


def minimize_energy(  # noqa: C901
    x0: np.ndarray,
    get_force_and_energy: Callable[[np.ndarray], tuple[ArrayLike, float]],
    tolerance: float = 1.0,
    max_iterations: int = 0,
    constraints: tuple[ArrayLike, ArrayLike] | None = None,
    inv_mass: np.ndarray | None = None,
    constraint_tolerance: float = 1e-8,
    history: int = 10,
) -> np.ndarray:
    """L-BFGS on the potential until the RMS force component <= ``tolerance`` (kJ/mol/nm).

    ``get_force_and_energy(x) -> (forces kJ/mol/nm, energy kJ/mol)``; ``constraints``: optional
    (pairs, distances), applied by SHAKE at the end (needs ``inv_mass``).
    """
    shape = x0.shape

    def f_and_g(flat: np.ndarray) -> tuple[float, np.ndarray]:
        forces, energy = get_force_and_energy(flat.reshape(shape))
        return float(energy), -np.asarray(forces, dtype=float).reshape(-1)

    x = np.asarray(x0, dtype=float).reshape(-1).copy()
    f, g = f_and_g(x)
    s_hist, y_hist, rho_hist = [], [], []
    limit = max_iterations if max_iterations > 0 else 10**9
    for _ in range(limit):
        if np.sqrt(np.mean(g**2)) <= tolerance:
            break
        # Two-loop recursion.
        q = g.copy()
        alphas = []
        for s, y, rho in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist), strict=False):
            a = rho * np.dot(s, q)
            alphas.append(a)
            q -= a * y
        if s_hist:
            gamma = np.dot(s_hist[-1], y_hist[-1]) / np.dot(y_hist[-1], y_hist[-1])
        else:
            gamma = 1.0 / max(np.linalg.norm(g), 1e-12)  # first step: unit-ish length in nm
        r = gamma * q
        for (s, y, rho), a in zip(zip(s_hist, y_hist, rho_hist, strict=False), reversed(alphas), strict=False):
            r += s * (a - rho * np.dot(y, r))
        d = -r
        if np.dot(d, g) >= 0:  # not a descent direction, reset memory
            d = -g / max(np.linalg.norm(g), 1e-12)
            s_hist, y_hist, rho_hist = [], [], []
        # Armijo backtracking.
        step = 1.0
        gd = np.dot(g, d)
        while True:
            x_new = x + step * d
            f_new, g_new = f_and_g(x_new)
            if np.isfinite(f_new) and f_new <= f + 1e-4 * step * gd:
                break
            step *= 0.5
            if step < 1e-12:
                x_new, f_new, g_new = x, f, g
                break
        s, y = x_new - x, g_new - g
        if np.dot(s, y) > 1e-12:
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / np.dot(s, y))
            if len(s_hist) > history:
                s_hist.pop(0), y_hist.pop(0), rho_hist.pop(0)
        if np.array_equal(x_new, x):
            break
        x, f, g = x_new, f_new, g_new
    x = x.reshape(shape)
    if constraints is not None:
        x = shake_positions(x, x, constraints[0], constraints[1], inv_mass, constraint_tolerance)
    return x


def minimize_with_constraints(
    x0: ArrayLike,
    energy_and_grad64: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    pairs: ArrayLike,
    distances: ArrayLike,
    inv_mass: np.ndarray,
    k: float = 3.0e5,
    tolerance: float = 1.0,
) -> np.ndarray:
    """Minimize a constrained system the way OpenMM's LocalEnergyMinimizer does in spirit: the constrained bonds
    have no energy term in an HBonds system, so a bare minimization lets the hydrogens wander (they also have no
    LJ radius) and the SHAKE projection afterwards leaves a strained, exploding structure. Here a harmonic penalty
    0.5*k*(|r|-d0)^2 (k ~ an X-H bond, kJ/mol/nm^2) holds every constrained distance during L-BFGS, then the
    result is projected onto the constraints exactly. ``energy_and_grad64``: float64 (energy, grad) function,
    e.g. ``make_energy(system, "float64")``; needs ``jax_enable_x64``.
    """
    pairs = np.asarray(pairs, int).reshape(-1, 2)
    d0 = jnp.asarray(distances, jnp.float64)
    ci, cj = jnp.asarray(pairs[:, 0]), jnp.asarray(pairs[:, 1])

    def penalty(x: jax.Array) -> jax.Array:
        r = x[ci] - x[cj]
        return 0.5 * k * ((jnp.sqrt((r * r).sum(1)) - d0) ** 2).sum()

    pen_vg = jax.jit(jax.value_and_grad(penalty))
    eg = jax.jit(energy_and_grad64)

    def force_and_energy(x: np.ndarray) -> tuple[np.ndarray, float]:
        x = jnp.asarray(x, jnp.float64)
        e, g = eg(x)
        pe, pg = pen_vg(x)
        return -np.asarray(g + pg), float(e + pe)

    return minimize_energy(
        np.asarray(x0, float),
        force_and_energy,
        tolerance=tolerance,
        constraints=(pairs, np.asarray(distances)),
        inv_mass=inv_mass,
    )
