"""Potential energies and forces of a batch of conformations: three builders on one kernel call.

    make_energy_and_force_fn(spec)(tables, positions) -> (energies, forces)   one kernel evaluation: the main call
    make_energy_fn(spec)(tables, positions)           -> energies             differentiable in the positions
    make_force_fn(spec)(tables, positions)            -> forces

``positions``: (rows, n_atoms, 3) nm, padded to ``spec.n_atoms`` (``batch.pad_positions``); a row's padding atoms are
moved to the ghost positions here (``batch.place_ghosts``), whatever they hold. Energies (rows,) kJ/mol, forces
(rows, n_atoms, 3) kJ/mol/nm (zero on padding atoms). Row i is system i of the tables; with tables of one system every
row is another conformation of it; otherwise the builder's ``system_index`` (a host integer array) maps rows to
systems. ``functools.partial(fn, tables)`` binds the tables.

The kernels (``kernels.energy.energy_and_grad_fn``) compute the gradient analytically alongside the energy, so nothing
here differentiates the energy code:

* The energies (of ``make_energy_fn`` and of the combined call) carry that gradient as their VJP: ``jax.grad`` /
  ``jax.value_and_grad`` of an energy cost one kernel evaluation and give the same numbers as the forces. Forward
  mode (``jax.jvp``, ``jax.jacfwd``) directly on an energy raises, as for any ``jax.custom_vjp``.
* Higher derivatives (``jax.hessian`` of an energy, any derivative of the forces) differentiate the gradient code
  itself: ordinary JAX with the XLA kernels (use a "float64" spec), not available with the Pallas kernels.
* The energy is differentiable in the positions only: the tables' cotangent is zero.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero

from .kernels.energy import check_x64, energy_and_grad_fn
from .system.batch import map_rows, place_ghosts_row

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from jax.typing import ArrayLike

    from .system.batch import BatchSpec

    RowFn = Callable[[dict, jax.Array], Any]


def _row_fn(spec: BatchSpec) -> RowFn:
    """``row(one system's tables, x (n_atoms, 3)) -> (energy, dE/dx)``: ghosts placed, then the kernels."""
    check_x64(spec.dtype)
    energy_and_grad = energy_and_grad_fn(spec.energy, com=spec.com)

    def row(tables: dict, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return energy_and_grad(tables["energy"], place_ghosts_row(x, tables["dyn"]["n_real"]))

    return row


def _zero_cotangent(a: jax.Array) -> jax.Array | np.ndarray:
    return jnp.zeros_like(a) if jnp.issubdtype(a.dtype, jnp.inexact) else np.zeros(a.shape, jax.dtypes.float0)


def _over_rows(
    spec: BatchSpec, row: RowFn, system_index: ArrayLike | None
) -> Callable[[dict, ArrayLike], Any]:
    """``fn(tables, positions)``: ``row`` over the rows of ``positions``, each with its system's tables."""
    rows = map_rows(row)

    def fn(tables: dict, positions: ArrayLike) -> Any:
        positions = jnp.asarray(positions)
        if positions.ndim != 3 or positions.shape[1:] != (spec.n_atoms, 3):
            raise ValueError(
                f"positions: expected (rows, {spec.n_atoms}, 3), padded to the spec's atom count (pad_positions), "
                f"got {positions.shape}"
            )
        return rows(tables, system_index, positions)

    return fn


def make_energy_fn(spec: BatchSpec, system_index: ArrayLike | None = None) -> Callable[[dict, ArrayLike], jax.Array]:
    """``energy(tables, positions (rows, n_atoms, 3)) -> (rows,)`` potential energies in kJ/mol (see the module
    docstring). Its VJP is the analytic gradient: ``jax.grad(lambda x: energy(tables, x).sum())`` is minus the forces,
    from one kernel evaluation.
    """
    row = _row_fn(spec)

    @jax.custom_vjp
    def energy_row(tables: dict, x: jax.Array) -> jax.Array:
        return row(tables, x)[0]

    def forward(tables: dict, x: jax.Array) -> tuple[jax.Array, tuple[jax.Array, dict]]:
        energy, gradient = row(tables, x)
        return energy, (gradient.astype(x.dtype), tables)

    def backward(residuals: tuple[jax.Array, dict], ct: jax.Array) -> tuple[dict, jax.Array]:
        gradient, tables = residuals
        return jax.tree.map(_zero_cotangent, tables), ct.astype(gradient.dtype) * gradient

    energy_row.defvjp(forward, backward)
    return _over_rows(spec, energy_row, system_index)


def make_force_fn(spec: BatchSpec, system_index: ArrayLike | None = None) -> Callable[[dict, ArrayLike], jax.Array]:
    """``force(tables, positions (rows, n_atoms, 3)) -> (rows, n_atoms, 3)`` forces in kJ/mol/nm (see the module
    docstring): minus the kernels' analytic gradient, as plain JAX code.
    """
    row = _row_fn(spec)
    return _over_rows(spec, lambda tables, x: -row(tables, x)[1], system_index)


def make_energy_and_force_fn(
    spec: BatchSpec, system_index: ArrayLike | None = None
) -> Callable[[dict, ArrayLike], tuple[jax.Array, jax.Array]]:
    """``energy_and_force(tables, positions (rows, n_atoms, 3)) -> (energies (rows,), forces (rows, n_atoms, 3))``
    from one kernel evaluation (see the module docstring). The energies carry the analytic gradient as their VJP, as
    ``make_energy_fn``'s; differentiating the forces differentiates the gradient code (XLA kernels only).
    """
    row = _row_fn(spec)

    @jax.custom_vjp
    def both(tables: dict, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        energy, gradient = row(tables, x)
        return energy, -gradient

    def forward(tables: dict, x: Any) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, dict, jax.Array]]:
        tables, x = jax.tree.map(lambda primal: primal.value, (tables, x))
        energy, gradient = row(tables, x)
        return (energy, -gradient), (gradient.astype(x.dtype), tables, x)

    def backward(residuals: tuple[jax.Array, dict, jax.Array], cts: tuple[Any, Any]) -> tuple[dict, jax.Array]:
        gradient, tables, x = residuals
        ct_energy, ct_force = cts
        x_bar = jnp.zeros_like(gradient)
        if not isinstance(ct_energy, SymbolicZero):
            x_bar = ct_energy.astype(gradient.dtype) * gradient
        if not isinstance(ct_force, SymbolicZero):  # the forces were differentiated: through the gradient code
            x_bar = x_bar + jax.vjp(lambda y: -row(tables, y)[1], x)[1](ct_force)[0]
        return jax.tree.map(_zero_cotangent, tables), x_bar

    both.defvjp(forward, backward, symbolic_zeros=True)
    return _over_rows(spec, both, system_index)
