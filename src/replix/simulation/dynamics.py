"""Langevin dynamics of a batch of systems: the integrator (``make_propagator``), which ``md.make_md`` and
``remd.make_remd`` are built on, and the energy / force functions (``make_energy_fn``, ``make_force_fn``;
``make_energy`` for one unpadded system).

Per step (OpenMM ``LangevinMiddleIntegrator`` preceded by ``CMMotionRemover``): remove COM velocity, kick with F(x),
[RATTLE], half drift, Ornstein-Uhlenbeck, half drift, [SHAKE against the pre-step positions, displacement folded
into v], written with ``jax.lax.scan`` over the steps of one call and ``jax.vmap`` over the rows of the batch.

Static (fixed when the functions are built): the timestep or timestep tiers, the collision rate, the constraint
solver's settings and everything in the ``BatchSpec``. Arguments of every call: the tables (which systems), the
positions and velocities, the temperature of each row and the PRNG keys. The timestep can follow the temperature:
with ``hot_timestep_ps`` / ``timestep_cutoff_k`` each row steps with the tier its current temperature selects.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from ..kernels.constraints import make_constraint_solver
from ..kernels.energy import check_x64, energy_and_grad_fn, with_com_restraint
from ..system.batch import (
    GHOST_DISTANCE,
    GHOST_SPACING,
    KB,
    PRECISIONS,
    BatchSpec,
    TableParts,
    make_atom_tables,
    make_spec,
    n_systems,
    pair_tables,
)


def batch_energy_and_grad(spec: BatchSpec) -> Callable[[dict, jax.Array], tuple[jax.Array, jax.Array]]:
    """``f(energy tables of one system, pos[n_atoms, 3]) -> (energy, dE/dpos)`` for ``spec``, tables from
    ``batch.pair_tables``.
    """
    eg = energy_and_grad_fn(spec.energy)
    return with_com_restraint(eg) if spec.com else eg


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


def per_row(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``call(tables, system_index, *rows)``: ``fn(one system's tables, *row arguments)`` over the rows, each with its
    system's tables (``system_index`` None: row i <-> system i, or every row the only system).
    """

    @jax.jit
    def mapped(params: dict, index: jax.Array, *rows: jax.Array) -> Any:
        one = n_systems(params) == 1
        return jax.vmap(lambda s, *r: fn(jax.tree.map(lambda a: a[0] if one else a[s], params), *r))(index, *rows)

    def call(params: dict, system_index: ArrayLike | None, *rows: jax.Array) -> Any:
        n = rows[0].shape[0]
        if system_index is None:
            assert n_systems(params) in (1, n), "one row per system, or pass system_index"
            system_index = np.arange(n) if n_systems(params) > 1 else np.zeros(n, np.int32)
        return mapped(params, jnp.asarray(system_index, jnp.int32), *rows)

    return call


def _place_ghosts_row(x: jax.Array, n_real: jax.Array) -> jax.Array:
    """``place_ghosts`` of one row ``x`` (n_atoms, 3)."""
    index = jnp.arange(x.shape[0])
    real = (index < n_real)[:, None]
    centroid = jnp.where(real, x, 0.0).sum(0) / n_real.astype(x.dtype)
    k = (index - n_real).astype(x.dtype)
    offset = jnp.stack([GHOST_DISTANCE + GHOST_SPACING * k, jnp.zeros_like(k), jnp.zeros_like(k)], -1)
    return jnp.where(real, x, centroid + offset)


_place_ghosts = jax.jit(jax.vmap(_place_ghosts_row))


def place_ghosts(positions: ArrayLike, n_real: ArrayLike) -> jax.Array:
    """``positions`` (rows, n_atoms, 3) with row i's atoms from ``n_real[i]`` on (a scalar: every row) at the ghost
    positions, whatever they held: the centroid of the row's real atoms + (GHOST_DISTANCE + k GHOST_SPACING, 0, 0),
    k = 0, 1, ..., where they contribute exactly nothing and never sit on top of each other. The one ghost rule,
    applied at every entry point: ``make_force_fn`` / ``make_energy_fn`` per call, ``make_md`` / ``make_remd``
    ``init`` on the starting positions (the propagator then never moves the massless ghosts).
    """
    x = jnp.asarray(positions)
    n_real = jnp.broadcast_to(jnp.asarray(n_real, jnp.int32), x.shape[:1])
    return _place_ghosts(x, n_real)


def make_force_fn(
    spec: BatchSpec, tables: dict | None = None, system_index: ArrayLike | None = None
) -> Callable[..., tuple[jax.Array, jax.Array]]:
    """``force(tables, positions (rows, n_atoms, 3)) -> (energies (rows,), forces (rows, n_atoms, 3))``, kJ/mol and
    kJ/mol/nm (zero on padding atoms). Positions in nm; a row's padding atoms (from its system's ``n_real`` on) are
    placed at the ghost positions here (``place_ghosts``), whatever they hold. Row i is system i of the
    tables; with tables of one system every row is another conformation of it; otherwise ``system_index`` (a host
    integer array) maps rows to systems. Tables from ``batch.pair_tables``; with ``tables`` given here,
    ``force(positions)``.
    """
    check_x64(spec.dtype)
    energy_and_grad = batch_energy_and_grad(spec)

    def one_row(system_tables: dict, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        energy, grad = energy_and_grad(system_tables["energy"], _place_ghosts_row(x, system_tables["dyn"]["n_real"]))
        return energy, -grad

    rows = per_row(one_row)
    if tables is None:
        return lambda tables, positions: rows(tables, system_index, positions)
    tables = jax.device_put(tables)
    return lambda positions: rows(tables, system_index, positions)


def make_energy_fn(
    spec: BatchSpec, tables: dict | None = None, system_index: ArrayLike | None = None
) -> Callable[..., jax.Array]:
    """``energy(tables, positions (rows, n_atoms, 3)) -> (rows,)`` potential energies in kJ/mol: ``make_force_fn``
    without the forces (same arguments). For forces use ``make_force_fn``: the gradient is computed analytically
    alongside the energy, not by differentiating this.
    """
    check_x64(spec.dtype)
    energy_and_grad = batch_energy_and_grad(spec)

    def one_row(system_tables: dict, x: jax.Array) -> jax.Array:
        return energy_and_grad(system_tables["energy"], _place_ghosts_row(x, system_tables["dyn"]["n_real"]))[0]

    rows = per_row(one_row)
    if tables is None:
        return lambda tables, positions: rows(tables, system_index, positions)
    tables = jax.device_put(tables)
    return lambda positions: rows(tables, system_index, positions)


def make_energy(
    system: TableParts, dtype: str = "float32", pair_mode: str = "dense"
) -> Callable[[ArrayLike], tuple[jax.Array, jax.Array]]:
    """``energy_and_grad(pos (n_atoms, 3)) -> (energy kJ/mol, dE/dpos)`` of one unpadded system (``batch.table_parts``
    of its ``SystemParams``; with its restraints and COM restraint), e.g. for a minimizer: ``make_force_fn`` on a
    one-row batch without padding, tables built in.
    """
    spec = make_spec([system], dtype, pair_mode, atom_multiple=1)
    force = make_force_fn(spec, pair_tables(spec, make_atom_tables(spec, [system])))

    def energy_and_grad(pos: ArrayLike) -> tuple[jax.Array, jax.Array]:
        energy, f = force(jnp.asarray(pos)[None])
        return energy[0], -f[0]

    return energy_and_grad


class Propagator:
    """``make_propagator``'s functions (all take the tables as their first argument):

    run(tables, x, v, temperatures, keys, system_index, n_steps) -> (x, v, potential, violation)
    energies(tables, x, system_index) -> potential per row
    violation(tables, x, system_index) -> largest relative constraint violation per row (0 without constraints)
    velocities(tables, keys, temperatures, system_index) -> Maxwell-Boltzmann velocities per row

    The leading axis of x, v, temperatures and keys is the row; ``system_index`` gives each row's system (row of the
    tables): None for row i <-> system i (or every row the only system), else a host array, rows grouped by system.
    """

    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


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
    ``make_remd`` take. ``spec.dtype`` ("float32", "mixed", "float64", see ``batch.PRECISIONS``) sets the state (x, v,
    constraints) and noise precision; the force terms get the state-dtype positions. ``friction``: 1/ps.
    ``constraint_sweeps``: Jacobi SHAKE/RATTLE sweeps per solve, None to iterate to ``constraint_tolerance`` (default
    1e-8 with a float64 state, 1e-6 in float32).

    With a ``system_index`` and several systems the rows are grouped by system (``group_layout``): every row costs as
    much as one of the largest system, and the groups are evened out with throwaway copies, so batch systems of
    similar size with similar numbers of rows each.

    Per-row timestep: with ``hot_timestep_fs`` and ``timestep_cutoff_k``, a row propagated at a temperature above the
    cutoff steps with ``hot_timestep_fs`` (every timestep-dependent factor: kick, drifts, Ornstein-Uhlenbeck, SHAKE
    velocity correction), the others with ``timestep_fs``. Sequences of the same length give tiers: above each cutoff
    its timestep, the highest cutoff below the temperature winning. Without them the step is the fixed one.
    """
    check_x64(spec.dtype)
    if constraint_tolerance is None:
        constraint_tolerance = 1e-8 if spec.state_dtype == "float64" else 1e-6
    timestep_ps = timestep_fs * 1e-3
    hot_timestep_ps = None if hot_timestep_fs is None else np.atleast_1d(hot_timestep_fs) * 1e-3
    noise_dtype, state_dtype = PRECISIONS[spec.dtype]
    jd, jn = jnp.dtype(state_dtype), jnp.dtype(noise_dtype)
    assert jnp.zeros((), jd).dtype == jd, "float64 requested but jax_enable_x64 is off"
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
    eg = batch_energy_and_grad(spec)
    n_atoms = spec.n_atoms

    per_rung = hot_timestep_ps is not None
    if per_rung:
        assert timestep_cutoff_k is not None, "hot_timestep_ps needs timestep_cutoff_k"
        cuts, hots = np.atleast_1d(timestep_cutoff_k).astype(float), np.atleast_1d(hot_timestep_ps).astype(float)
        assert cuts.shape == hots.shape, "one hot timestep per cutoff"
        dt_cold = jnp.asarray(dt, jd)
        tiers = [(float(c), jnp.asarray(h, jd)) for c, h in sorted(zip(cuts, hots, strict=False))]  # ascending cutoffs

    def run_tables(
        p: dict, x: jax.Array, v: jax.Array, temperature: jax.Array, key: jax.Array, n_steps: int
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:  # one row, its system's tables p
        e_t, d = p["energy"], p["dyn"]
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
        return x, v, eg(e_t, x)[0], violation_tables(d, x)

    def violation_tables(
        d: dict, x: jax.Array
    ) -> jax.Array:  # largest relative constraint violation of one row, its system's tables d
        if not has_constraints:
            return jnp.zeros((), x.dtype)
        c = d["constraints"]
        r = jnp.sqrt(((x[c["ci"]] - x[c["cj"]]) ** 2).sum(-1))
        return jnp.max(jnp.where(c["real"], jnp.abs(r - c["d0"]) / c["d0"], 0.0))

    # One system: every row reads system 0's tables. Several with a system_index: rows grouped by system, vmap over
    # systems of vmap over that system's rows, so a system's tables are read once per group instead of copied per
    # row (1.15-1.3x faster than per-row gathers on an RTX 8000). Groups are filled up to the largest with copies of
    # their first row, whose results are dropped. Several without: row i runs system i.
    single_run = jax.vmap(run_tables, in_axes=(None, 0, 0, 0, 0, None))
    sys0 = lambda params: jax.tree.map(lambda a: a[0], params)
    run_single = jax.jit(
        lambda params, x, v, t, k, n_steps: single_run(sys0(params), x, v, t, k, n_steps), static_argnums=(5,)
    )
    run_rows = jax.jit(
        lambda params, x, v, t, k, n_steps: jax.vmap(run_tables, in_axes=(0, 0, 0, 0, 0, None))(
            params, x, v, t, k, n_steps
        ),
        static_argnums=(5,),
    )

    @functools.partial(jax.jit, static_argnums=(8,))
    def run_grouped(
        params: dict,
        x: jax.Array,
        v: jax.Array,
        temperatures: jax.Array,
        keys: jax.Array,
        present: jax.Array,
        slots: jax.Array,
        inverse: jax.Array,
        n_steps: int,
    ) -> tuple[jax.Array, ...]:
        p = jax.tree.map(lambda a: a[present], params)
        g = lambda a: a[slots]  # (n_groups, group size, ...)
        out = jax.vmap(single_run, in_axes=(0, 0, 0, 0, 0, None))(p, g(x), g(v), g(temperatures), g(keys), n_steps)
        return tuple(a.reshape((-1,) + a.shape[2:])[inverse] for a in out)

    def run(
        params: dict,
        x: jax.Array,
        v: jax.Array,
        temperatures: jax.Array,
        keys: jax.Array,
        system_index: ArrayLike | None,
        n_steps: int,
    ) -> tuple[jax.Array, ...]:
        if n_systems(params) == 1:
            return run_single(params, x, v, temperatures, keys, n_steps)
        if system_index is None:
            assert x.shape[0] == n_systems(params), "one row per system, or pass system_index"
            return run_rows(params, x, v, temperatures, keys, n_steps)
        return run_grouped(params, x, v, temperatures, keys, *group_layout(system_index), n_steps)

    energies = per_row(lambda p, x: eg(p["energy"], x)[0])
    violation = per_row(lambda p, x: violation_tables(p["dyn"], x))

    normals = jax.jit(jax.vmap(lambda key: jax.random.normal(key, (n_atoms, 3))))

    def velocities(
        params: dict, keys: ArrayLike, temperatures: ArrayLike, system_index: ArrayLike | None = None
    ) -> jax.Array:
        """Maxwell-Boltzmann velocities, row i from ``keys[i]`` at ``temperatures[i]``; ghost / massless atoms: 0.
        The scaling is done on the host in float64 (reproducible to the bit on any device).
        """
        keys = jnp.asarray(keys)
        rows = keys.shape[0]
        mass = np.asarray(params["dyn"]["mass"], float)
        index = (
            system_index if system_index is not None else (np.arange(rows) if len(mass) > 1 else np.zeros(rows, int))
        )
        mass = mass[np.asarray(index)]
        temperatures = np.broadcast_to(np.asarray(temperatures, float), (rows,))
        sigma = np.sqrt(KB * temperatures[:, None] / np.where(mass > 0, mass, np.inf))  # (rows, n_atoms)
        return jnp.asarray(np.asarray(normals(keys)) * sigma[:, :, None], jd)

    return Propagator(
        run=run,
        energies=lambda params, x, system_index=None: energies(params, system_index, x),
        violation=lambda params, x, system_index=None: violation(params, system_index, x),
        velocities=velocities,
        has_constraints=has_constraints,
        spec=spec,
        state_dtype=jd,
        timestep_ps=dt,
    )
