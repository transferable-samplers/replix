"""Langevin MD of a batch of runs (``make_md``): ``remd.make_remd`` with one rung per run and no swaps, so the two
share their state, device loop, recording, NaN retries, blow-up check and random streams.

Internally each run is a one-rung REMD run whose swap interval is ``steps_per_frame`` (or the call's ``n_steps``
without frames): a one-rung DEO sweep draws nothing and leaves the velocities as they are, so this is plain Langevin
MD with keys (PROPAGATE, phase, segment, attempt) off the run's root key, one segment per frame interval.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from ..system.batch import BatchSpec
from .remd import REMD, REMDState, make_remd


class MDState(NamedTuple):
    """positions / velocities: (n_runs, n_atoms, 3), padded; potential: (n_runs,) kJ/mol at ``positions``;
    temperatures: (n_runs,) K; iteration / warmup_iteration: segments propagated so far (``steps_per_frame`` steps
    each, or one per call without frames), the random streams' counters; keys: (n_runs, 2) root keys.
    ``REMDState`` without the DEO parity.
    """

    positions: Any
    velocities: Any
    potential: Any
    temperatures: Any
    iteration: Any
    warmup_iteration: Any
    keys: Any


class MD:
    """``make_md``'s functions; see there."""

    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


def make_md(
    spec: BatchSpec,
    timestep_fs: float,
    n_steps: int,
    steps_per_frame: int | None = None,
    friction: float = 1.0,
    hot_timestep_fs: float | Sequence[float] | None = None,
    timestep_cutoff_k: float | Sequence[float] | None = None,
    system_of_run: Sequence[int] | np.ndarray | None = None,
    n_restart_attempts: int = 4,
    max_constraint_violation: float | None = 1e-2,
    remove_com_motion: bool = True,
    constraint_tolerance: float | None = None,
    max_constraint_iterations: int = 150,
    constraint_sweeps: int | None = None,
) -> MD:
    """Independent Langevin MD runs advanced together, ``n_steps`` integration steps per ``run`` call:

        md = make_md(spec, timestep_fs=4.0, n_steps=250)
        state = md.init(tables, positions, temperatures, keys)     # velocities=None: Maxwell-Boltzmann
        state, _ = md.run(tables, state)                           # 250 steps: state.positions, .velocities, .potential

        md = make_md(spec, timestep_fs=4.0, n_steps=250_000, steps_per_frame=250)
        state, records = md.run(tables, state)                     # 1000 frames, recorded on the device

    The same shape as ``remd.make_remd`` without the swaps: ``init(tables, positions, temperatures, keys)``,
    ``run(tables, state[, n_steps]) -> (state, records)``, ``warmup`` (the same on separate random streams, nothing
    recorded), ``energies``. A step count given to ``run`` / ``warmup`` is used for that call (compiled once per
    distinct value).

    One ``run`` call is one jitted loop on the device: the frames are stored into a float32 buffer allocated before
    the loop and copied to the host once, when the call ends. ``steps_per_frame`` (dividing ``n_steps``; None: no
    frames, only the final state) sets how often; the buffer grows with ``n_steps / steps_per_frame``, the device
    memory a call needs. ``records``: ``potential`` (n_frames, n_runs) kJ/mol, ``positions`` / ``velocities``
    (n_frames, n_runs, n_atoms, 3) float32, ``nan_events`` (phase, segment, run, 0, 0, attempt) per NaN retry.

    Run k simulates system ``system_of_run[k]`` of the tables (default: system k, or the only system).
    ``temperatures``: K, a scalar or one per run; they live in the state (``state._replace(temperatures=...)`` changes
    them between calls without a recompile), and each run's timestep follows its temperature (``hot_timestep_fs`` /
    ``timestep_cutoff_k`` tiers, see ``dynamics.make_propagator``). ``keys``: one root key per run ((n_runs, 2)), or
    one key for all (folded with the run index).

    ``positions`` (and ``velocities`` if given): one padded array (n_runs, n_atoms, 3), or per run (n_atoms_k, 3)
    unpadded. The structures must satisfy the systems' distance constraints. A run that comes back NaN is propagated
    again with the next attempt's noise; still NaN after ``n_restart_attempts`` retries raises ``SimulationNaNError``,
    and one that violates its constraints by more than ``max_constraint_violation`` (relative),
    ``SimulationBlowUpError``.
    """
    settings = dict(
        timestep_fs=timestep_fs,
        friction=friction,
        hot_timestep_fs=hot_timestep_fs,
        timestep_cutoff_k=timestep_cutoff_k,
        system_of_run=system_of_run,
        n_restart_attempts=n_restart_attempts,
        max_constraint_violation=max_constraint_violation,
        remove_com_motion=remove_com_motion,
        constraint_tolerance=constraint_tolerance,
        max_constraint_iterations=max_constraint_iterations,
        constraint_sweeps=constraint_sweeps,
    )
    default_steps = int(n_steps)
    built = {}

    def remd_for(n_runs: int, steps: int) -> REMD:  # the one-rung REMD for a call of ``steps`` steps
        segment = steps if steps_per_frame is None else int(steps_per_frame)
        assert steps % segment == 0, f"steps_per_frame ({segment}) must divide n_steps ({steps})"
        if (n_runs, segment) not in built:
            assert system_of_run is None or len(system_of_run) == n_runs, "one entry of system_of_run per run"
            built[n_runs, segment] = make_remd(
                spec,
                [1] * n_runs,
                n_steps=segment,
                steps_per_swap=segment,
                steps_per_frame=None if steps_per_frame is None else segment,
                **settings,
            )
        return built[n_runs, segment]

    def per_run(
        arrays: ArrayLike | Sequence[ArrayLike],
    ) -> ArrayLike | list[np.ndarray]:  # per run (n_atoms_k, 3) -> per run (1, n_atoms_k, 3), as make_remd takes them
        return [np.asarray(a)[None] for a in arrays] if isinstance(arrays, (list, tuple)) else arrays

    def to_remd(state: MDState) -> REMDState:
        return REMDState(*state, odd=jnp.bool_(False))

    def from_remd(r: REMDState) -> MDState:
        return MDState(*r[:-1])

    def init(
        tables: dict,
        positions: ArrayLike | Sequence[ArrayLike],
        temperatures: ArrayLike | Sequence[float],
        keys: ArrayLike,
        velocities: ArrayLike | Sequence[ArrayLike] | None = None,
    ) -> MDState:
        n_runs = len(positions)
        temps = np.broadcast_to(np.ravel(np.asarray(temperatures, float)), (n_runs,))
        r = remd_for(n_runs, default_steps).init(
            tables, per_run(positions), temps, keys, velocities=None if velocities is None else per_run(velocities)
        )
        return from_remd(r)

    def advance(tables: dict, state: MDState, warmup: bool, steps: int | None = None) -> tuple[MDState, dict[str, Any]]:
        steps = default_steps if steps is None else int(steps)
        remd = remd_for(state.positions.shape[0], steps)
        new, rec = (remd.warmup if warmup else remd.run)(tables, to_remd(state), steps)
        records = {k: rec[k] for k in ("nan_events", "positions", "velocities") if k in rec}
        if steps_per_frame is not None and not warmup:
            records["potential"] = rec["potential"]
        return from_remd(new), records

    def energies(tables: dict, state: MDState) -> jax.Array:
        """The potentials (n_runs,) float64 at the state's positions, from an energy call of their own."""
        return remd_for(state.positions.shape[0], default_steps).energies(tables, to_remd(state))

    return MD(
        init=init,
        run=lambda tables, state, n_steps=None: advance(tables, state, False, n_steps),
        warmup=lambda tables, state, n_steps=None: advance(tables, state, True, n_steps),
        energies=energies,
        spec=spec,
        n_steps=default_steps,
        steps_per_frame=steps_per_frame,
    )
