"""Energy minimization of starting structures for MD / REMD (which have no minimizer of their own).

``minimize_with_constraints`` minimizes the systems of a batch with the batch's float64 energy / force function, holding
the constrained bonds of an ``HBonds`` system. Underneath, ``minimize_energy`` is an L-BFGS that stops when the RMS
force component is <= ``tolerance`` kJ/mol/nm, like OpenMM's LocalEnergyMinimizer, optionally followed by a SHAKE
projection onto distance constraints (``shake_positions``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import jax
import numpy as np
from jax.typing import ArrayLike

from ..system.batch import n_systems

if TYPE_CHECKING:
    from ..system.params import SystemParams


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
    get_energy_and_force: Callable[[np.ndarray], tuple[float, ArrayLike]],
    tolerance: float = 1.0,
    max_iterations: int = 0,
    constraints: tuple[ArrayLike, ArrayLike] | None = None,
    inv_mass: np.ndarray | None = None,
    constraint_tolerance: float = 1e-8,
    history: int = 10,
) -> np.ndarray:
    """L-BFGS on the potential until the RMS force component <= ``tolerance`` (kJ/mol/nm).

    ``get_energy_and_force(x) -> (energy kJ/mol, forces kJ/mol/nm)``; ``constraints``: optional
    (pairs, distances), applied by SHAKE at the end (needs ``inv_mass``).
    """
    shape = x0.shape

    def f_and_g(flat: np.ndarray) -> tuple[float, np.ndarray]:
        energy, forces = get_energy_and_force(flat.reshape(shape))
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


def _constraint_penalty(
    x: np.ndarray, ci: np.ndarray, cj: np.ndarray, d0: np.ndarray, k: float
) -> tuple[float, np.ndarray]:
    """(energy, forces) of the harmonic penalty 0.5 k (|x_i - x_j| - d0)^2 summed over the pairs (ci, cj)."""
    r = x[ci] - x[cj]
    d = np.sqrt((r * r).sum(1))
    pull = (k * (d - d0) / d)[:, None] * r  # dE/dx_i = -dE/dx_j
    forces = np.zeros_like(x)
    np.subtract.at(forces, ci, pull)
    np.add.at(forces, cj, pull)
    return 0.5 * k * float(((d - d0) ** 2).sum()), forces


def minimize_with_constraints(
    energy_and_force_fn: Callable[[dict, ArrayLike], tuple[jax.Array, jax.Array]],
    tables: dict,
    params: Sequence[SystemParams],
    positions: Sequence[ArrayLike],
    k: float = 3.0e5,
    tolerance: float = 1.0,
) -> list[np.ndarray]:
    """Minimized structures (unpadded, (n_atoms_i, 3) nm, float64) of the systems of ``tables``, satisfying their
    distance constraints: starting structures for MD / REMD.

        spec64 = make_spec(systems, "float64")
        tables64 = pair_tables(spec64, make_atom_tables(spec64, systems))
        x_min = minimize_with_constraints(make_energy_and_force_fn(spec64), tables64, params, positions)

    ``energy_and_force_fn``: ``potential.make_energy_and_force_fn`` of a "float64" spec, with ``tables`` made for it;
    ``params`` / ``positions``: the ``SystemParams`` and starting structure (n_atoms_i, 3) of each system of the
    tables, in their order. The systems are minimized one after another through the same compiled function.

    The way OpenMM's LocalEnergyMinimizer does it in spirit: the constrained bonds have no energy term in an HBonds
    system, so a bare minimization lets the hydrogens wander (they also have no LJ radius) and the SHAKE projection
    afterwards leaves a strained, exploding structure. Here a harmonic penalty 0.5 k (|r| - d0)^2 (``k`` ~ an X-H
    bond, kJ/mol/nm^2) holds every constrained distance during L-BFGS (to an RMS force of ``tolerance`` kJ/mol/nm),
    then the result is projected onto the constraints exactly. A system without constraints is minimized as it is.

    Raises:
        ValueError: ``params`` / ``positions`` are not one per system of ``tables``, a structure has the wrong shape,
            or the forces are not float64.
    """
    n_atoms = tables["dyn"]["mob"].shape[1]
    if not len(params) == len(positions) == n_systems(tables):
        raise ValueError(
            f"expected one SystemParams and one structure per system of the tables ({n_systems(tables)}), got "
            f"{len(params)} and {len(positions)}"
        )
    minimized = []
    for s, (p, x0) in enumerate(zip(params, positions, strict=True)):
        x0 = np.asarray(x0, float)
        if x0.shape != (p.n_atoms, 3):
            raise ValueError(f"positions[{s}]: expected ({p.n_atoms}, 3), got {x0.shape}")
        system = jax.tree.map(lambda a: a[s : s + 1], tables)  # noqa: B023 (used within this iteration)
        constraints = None
        if p.constraints is not None and len(p.constraints[0]):
            pairs = np.asarray(p.constraints[0], int).reshape(-1, 2)
            constraints = (pairs, np.asarray(p.constraints[1], float).reshape(-1))
        padded = np.zeros((1, n_atoms, 3))

        def energy_and_force(x: np.ndarray) -> tuple[float, np.ndarray]:
            padded[0, : len(x)] = x  # noqa: B023
            energy, forces = energy_and_force_fn(system, padded)  # noqa: B023
            if forces.dtype != np.float64:
                raise ValueError(f"forces in {forces.dtype}: minimize with the functions of a 'float64' spec")
            energy, forces = float(energy[0]), np.asarray(forces[0, : len(x)])
            if constraints is not None:  # noqa: B023
                penalty, pull = _constraint_penalty(x, *constraints[0].T, constraints[1], k)  # noqa: B023
                energy, forces = energy + penalty, forces + pull
            return energy, forces

        masses = np.asarray(p.masses, float)
        minimized.append(
            minimize_energy(
                x0,
                energy_and_force,
                tolerance=tolerance,
                constraints=constraints,
                inv_mass=np.where(masses > 0, 1.0 / np.where(masses > 0, masses, 1.0), 0.0),
            )
        )
    return minimized
