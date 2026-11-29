"""Langevin dynamics of a batch of systems: the integrator (``make_propagator``) that ``md.make_md`` and
``remd.make_remd`` are built on.

Per step (OpenMM ``LangevinMiddleIntegrator`` preceded by ``CMMotionRemover``): remove COM velocity, kick with F(x),
[RATTLE], half drift, Ornstein-Uhlenbeck, half drift, [SHAKE against the pre-step positions, displacement folded
into v], written with ``jax.lax.scan`` over the steps of one call and ``jax.vmap`` over the rows of the batch.

Static (fixed when the functions are built): the timestep or timestep tiers, the collision rate, the constraint
solver's settings and everything in the ``BatchSpec``. Arguments of every call: the tables (which systems), the
positions and velocities, the temperature of each row and the PRNG keys. The timestep can follow the temperature:
with ``hot_timestep_fs`` / ``timestep_cutoff_k`` each row steps with the tier its current temperature selects.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from ..constants import KB, PRECISIONS
from ..kernels.constraints import make_constraint_solver
from ..kernels.energy import check_x64, energy_and_grad_fn
from ..system.batch import BatchSpec, map_rows, n_systems, system_tables


def group_layout(system_index: ArrayLike) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(present systems (n_groups,), slots (n_groups, group size) flat row indices of each system's rows, filled with
    the group's first row, inverse (n_rows,) position of each row in the flattened slots).
    """
    system_index = np.asarray(system_index)
    present = np.unique(system_index)
    groups = [np.flatnonzero(system_index == s) for s in present]
    size = max(len(g) for g in groups)
    slots = np.stack([np.concatenate([g, np.full(size - len(g), g[0])]) for g in groups])
    inverse = np.empty(len(system_index), dtype=np.int32)
    for i, g in enumerate(groups):
        inverse[g] = i * size + np.arange(len(g))
    return jnp.asarray(present, jnp.int32), jnp.asarray(slots, jnp.int32), jnp.asarray(inverse)


@dataclass(frozen=True, eq=False)
class Propagator:
    """``make_propagator``'s functions (all take the tables as their first argument) and settings:

    run(tables, x, v, temperatures, keys, system_index, n_steps) -> (x, v, potential, violation)
    energies(tables, x, system_index=None) -> potential per row
    violation(tables, x, system_index=None) -> largest relative constraint violation per row (0 without constraints)
    velocities(tables, keys, temperatures, system_index=None) -> Maxwell-Boltzmann velocities per row

    The leading axis of x, v, temperatures and keys is the row; ``system_index`` gives each row's system (row of the
    tables): None for row i <-> system i (or every row the only system), else a host array, rows grouped by system.
    The positions are taken as they are: padding atoms must already sit at the ghost positions
    (``batch.place_ghosts``).
    """

    run: Callable[..., tuple[jax.Array, ...]]
    energies: Callable[..., jax.Array]
    violation: Callable[..., jax.Array]
    velocities: Callable[..., jax.Array]
    has_constraints: bool
    spec: BatchSpec
    state_dtype: Any
    timestep_ps: float


def make_propagator(
    spec: BatchSpec,
    timestep_fs: float,
    friction: float = 1.0,
    hot_timestep_fs: float | Sequence[float] | None = None,
    timestep_cutoff_k: float | Sequence[float] | None = None,
    remove_com_motion: bool = True,
    constraint_tolerance: float | None = None,
    max_constraint_iterations: int = 150,
    constraint_sweeps: int | None = None,
) -> Propagator:
    """The integrator for tables of ``spec`` (see ``Propagator``), with the integrator keywords ``make_md`` and
    ``make_remd`` take. ``spec.dtype`` ("float32", "mixed", "float64", see ``constants.PRECISIONS``) sets the state
    (x, v, constraints) and noise precision; the force terms get the state-dtype positions. ``friction``: 1/ps.
    ``constraint_sweeps``: Jacobi SHAKE/RATTLE sweeps per solve, None to iterate to ``constraint_tolerance`` (default
    1e-8 with a float64 state, 1e-6 in float32).

    With a ``system_index`` and several systems the rows are grouped by system (``group_layout``): every row costs as
    much as one of the largest system, and the groups are evened out with throwaway copies, so batch systems of
    similar size with similar numbers of rows each.

    Per-row timestep: with ``hot_timestep_fs`` and ``timestep_cutoff_k``, a row propagated at a temperature above the
    cutoff steps with ``hot_timestep_fs`` (every timestep-dependent factor: kick, drifts, Ornstein-Uhlenbeck, SHAKE
    velocity correction), the others with ``timestep_fs``. Sequences of the same length give tiers: above each cutoff
    its timestep, the highest cutoff below the temperature winning. Without them the step is the fixed one.

    Raises:
        ValueError: ``hot_timestep_fs`` and ``timestep_cutoff_k`` are not given together with one timestep per
            cutoff, or ``spec.dtype`` needs float64 and ``jax_enable_x64`` is off.
    """
    check_x64(spec.dtype)
    if constraint_tolerance is None:
        constraint_tolerance = 1e-8 if spec.state_dtype == "float64" else 1e-6
    timestep_ps = timestep_fs * 1e-3
    noise_dtype, state_dtype = PRECISIONS[spec.dtype]
    jd, jn = jnp.dtype(state_dtype), jnp.dtype(noise_dtype)
    dt, half_dt = float(timestep_ps), 0.5 * float(timestep_ps)
    vscale = math.exp(-dt * friction)
    noisescale = math.sqrt(1.0 - vscale**2)
    inv_dt = jnp.asarray(1.0 / dt, jd)
    dt_fixed = jnp.asarray(dt, jd)
    has_constraints = spec.constraint_dims is not None
    if has_constraints:
        shake, rattle = make_constraint_solver(
            dt, constraint_tolerance, max_constraint_iterations, state_dtype, constraint_sweeps, spec.constraint_kernel
        )
    eg = energy_and_grad_fn(spec.energy, com=spec.com)
    n_atoms = spec.n_atoms

    per_rung = hot_timestep_fs is not None or timestep_cutoff_k is not None
    if per_rung:
        if hot_timestep_fs is None or timestep_cutoff_k is None:
            raise ValueError("hot_timestep_fs and timestep_cutoff_k go together: a timestep above each cutoff")
        cuts = np.atleast_1d(timestep_cutoff_k).astype(float)
        hots = np.atleast_1d(hot_timestep_fs).astype(float) * 1e-3  # ps
        if cuts.shape != hots.shape:
            raise ValueError(f"{len(hots)} hot_timestep_fs for {len(cuts)} timestep_cutoff_k: expected one per cutoff")
        dt_cold = jnp.asarray(dt, jd)
        tiers = [(float(c), jnp.asarray(h, jd)) for c, h in sorted(zip(cuts, hots, strict=False))]  # ascending cutoffs

    def run_row(
        system: dict, x: jax.Array, v: jax.Array, temperature: jax.Array, key: jax.Array, n_steps: int
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:  # one row, its system's tables
        e_t, d = system["energy"], system["dyn"]
        mob = d["mob"]
        if per_rung:  # this row's step, from the temperature it is propagated at
            step = dt_cold
            for cut, dt_tier in tiers:
                step = jnp.where(temperature > cut, dt_tier, step)
            kick, half, inv_step = step * d["inv_mass"], 0.5 * step, 1.0 / step
            vs = jnp.exp(-step * friction)
            ns = jnp.sqrt(1.0 - vs * vs)
        else:
            step, kick, half, inv_step, vs, ns = None, dt_fixed * d["inv_mass"], half_dt, inv_dt, vscale, noisescale
        sigma = ns * jnp.sqrt(temperature) * d["sqrt_kb_inv_mass"]  # nm/ps, zero for fixed atoms

        def body(carry: tuple[jax.Array, jax.Array], i: jax.Array) -> tuple[tuple[jax.Array, jax.Array], None]:
            x, v = carry
            if remove_com_motion:
                v = jnp.where(mob, v - (d["mass_frac"] * v).sum(0), v)
            v = jnp.where(mob, v - kick * eg(e_t, x)[1].astype(x.dtype), v)
            if has_constraints:
                v = rattle(d["constraints"], x, v, step)
            x_prime = jnp.where(mob, x + half * v, x)
            noise = jax.random.normal(jax.random.fold_in(key, i), v.shape, jn).astype(jd)
            v = jnp.where(mob, vs * v + sigma * noise, v)
            x_prime = jnp.where(mob, x_prime + half * v, x_prime)
            if has_constraints:
                x_c = shake(d["constraints"], x, x_prime)
                v = jnp.where(mob, v + (x_c - x_prime) * inv_step, v)
                x_prime = x_c
            return (x_prime, v), None

        (x, v), _ = jax.lax.scan(body, (x, v), jnp.arange(n_steps))
        return x, v, eg(e_t, x)[0], violation_row(d, x)

    def violation_row(
        d: dict, x: jax.Array
    ) -> jax.Array:  # largest relative constraint violation of one row, its system's ``dyn`` tables d
        if not has_constraints:
            return jnp.zeros((), x.dtype)
        c = d["constraints"]
        r = jnp.sqrt(((x[c["ci"]] - x[c["cj"]]) ** 2).sum(-1))
        return jnp.max(jnp.where(c["real"], jnp.abs(r - c["d0"]) / c["d0"], 0.0))

    # One system: every row reads system 0's tables. Several with a system_index: rows grouped by system, vmap over
    # systems of vmap over that system's rows, so a system's tables are read once per group instead of copied per
    # row (1.15-1.3x faster than per-row gathers on an RTX 8000). Groups are filled up to the largest with copies of
    # their first row, whose results are dropped. Several without: row i runs system i.
    single_run = jax.vmap(run_row, in_axes=(None, 0, 0, 0, 0, None))
    run_single = jax.jit(
        lambda tables, x, v, t, k, n_steps: single_run(system_tables(tables, 0), x, v, t, k, n_steps),
        static_argnums=(5,),
    )
    run_rows = jax.jit(
        lambda tables, x, v, t, k, n_steps: jax.vmap(run_row, in_axes=(0, 0, 0, 0, 0, None))(
            tables, x, v, t, k, n_steps
        ),
        static_argnums=(5,),
    )

    @functools.partial(jax.jit, static_argnums=(8,))
    def run_grouped(
        tables: dict,
        x: jax.Array,
        v: jax.Array,
        temperatures: jax.Array,
        keys: jax.Array,
        present: jax.Array,
        slots: jax.Array,
        inverse: jax.Array,
        n_steps: int,
    ) -> tuple[jax.Array, ...]:
        groups = jax.tree.map(lambda a: a[present], tables)
        g = lambda a: a[slots]  # (n_groups, group size, ...)
        out = jax.vmap(single_run, in_axes=(0, 0, 0, 0, 0, None))(groups, g(x), g(v), g(temperatures), g(keys), n_steps)
        return tuple(a.reshape((-1,) + a.shape[2:])[inverse] for a in out)

    def run(
        tables: dict,
        x: jax.Array,
        v: jax.Array,
        temperatures: jax.Array,
        keys: jax.Array,
        system_index: ArrayLike | None,
        n_steps: int,
    ) -> tuple[jax.Array, ...]:
        """``n_steps`` steps of every row: (x, v, potential at the new x, constraint violation), per row."""
        if n_systems(tables) == 1:
            return run_single(tables, x, v, temperatures, keys, n_steps)
        if system_index is None:
            if x.shape[0] != n_systems(tables):
                raise ValueError(
                    f"{x.shape[0]} rows for tables of {n_systems(tables)} systems: pass one row per system, or a "
                    "system_index"
                )
            return run_rows(tables, x, v, temperatures, keys, n_steps)
        return run_grouped(tables, x, v, temperatures, keys, *group_layout(system_index), n_steps)

    energy_rows = map_rows(lambda system, x: eg(system["energy"], x)[0])
    violation_rows = map_rows(lambda system, x: violation_row(system["dyn"], x))

    def energies(tables: dict, x: jax.Array, system_index: ArrayLike | None = None) -> jax.Array:
        """The potential (kJ/mol) of every row of ``x``."""
        return energy_rows(tables, system_index, x)

    def violation(tables: dict, x: jax.Array, system_index: ArrayLike | None = None) -> jax.Array:
        """The largest relative constraint violation of every row of ``x`` (0 without constraints)."""
        return violation_rows(tables, system_index, x)

    normals = jax.jit(jax.vmap(lambda key: jax.random.normal(key, (n_atoms, 3))))

    def velocities(
        tables: dict, keys: ArrayLike, temperatures: ArrayLike, system_index: ArrayLike | None = None
    ) -> jax.Array:
        """Maxwell-Boltzmann velocities, row i from ``keys[i]`` at ``temperatures[i]``; ghost / massless atoms: 0.
        The scaling is done on the host in float64 (reproducible to the bit on any device).
        """
        keys = jnp.asarray(keys)
        rows = keys.shape[0]
        mass = np.asarray(tables["dyn"]["mass"], float)
        index = (
            system_index if system_index is not None else (np.arange(rows) if len(mass) > 1 else np.zeros(rows, int))
        )
        mass = mass[np.asarray(index)]
        temperatures = np.broadcast_to(np.asarray(temperatures, float), (rows,))
        sigma = np.sqrt(KB * temperatures[:, None] / np.where(mass > 0, mass, np.inf))  # (rows, n_atoms)
        return jnp.asarray(np.asarray(normals(keys)) * sigma[:, :, None], jd)

    return Propagator(
        run=run,
        energies=energies,
        violation=violation,
        velocities=velocities,
        has_constraints=has_constraints,
        spec=spec,
        state_dtype=jd,
        timestep_ps=dt,
    )
