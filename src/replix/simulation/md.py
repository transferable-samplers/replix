"""Langevin MD of a batch of runs (``make_md``): ``remd.make_remd`` with one rung per run and no swaps, so the two
share their state, device loop, recording, NaN retries, blow-up check and random streams. ``anneal`` ramps the
temperature between calls.

Internally each run is a one-rung REMD run whose swap interval is ``steps_per_frame`` (or the call's ``n_steps``
without frames): a one-rung DEO sweep draws nothing and leaves the velocities as they are, so this is plain Langevin
MD with keys (PROPAGATE, phase, segment, attempt) off the run's root key, one segment per frame interval.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True, eq=False)
class MD:
    """``make_md``'s functions and settings; see there, and each function's own docstring."""

    init: Callable[..., MDState]
    run: Callable[..., tuple[MDState, dict]]
    anneal: Callable[..., tuple[MDState, dict]]
    energies: Callable[[dict, MDState], jax.Array]
    spec: BatchSpec
    n_steps: int
    steps_per_frame: int | None
    record_velocities: bool


def make_md(
    spec: BatchSpec,
    timestep_fs: float,
    n_steps: int,
    steps_per_frame: int | None = None,
    friction: float = 1.0,
    hot_timestep_fs: float | Sequence[float] | None = None,
    timestep_cutoff_k: float | Sequence[float] | None = None,
    system_of_run: Sequence[int] | np.ndarray | None = None,
    record_velocities: bool = True,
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

    The same shape as ``remd.make_remd`` without the swaps: ``init``, ``run``, ``energies``, plus ``anneal`` (a
    temperature ramp). A step count given to ``run`` is used for that call (compiled once per distinct value).

    One ``run`` call is one jitted loop on the device: the frames are stored into a float32 buffer allocated before
    the loop and copied to the host once, when the call ends. ``steps_per_frame`` (dividing ``n_steps``; None: no
    frames, only the final state) sets how often; the buffer grows with ``n_steps / steps_per_frame``, the device
    memory a call needs. Without frames a call is one segment: a NaN retries all of it, and the blow-up check runs at
    its end.

    Run k simulates system ``system_of_run[k]`` of the tables (default: system k, or the only system). The
    temperatures live in the state (``state._replace(temperatures=...)`` changes them between calls without a
    recompile), and each run's timestep follows its temperature (``hot_timestep_fs`` / ``timestep_cutoff_k`` tiers,
    see ``dynamics.make_propagator``, whose other integrator keywords these are too). ``friction``: 1/ps.

    A run that comes back NaN is propagated again with the next attempt's noise; still NaN after
    ``n_restart_attempts`` retries raises ``SimulationNaNError``, and one that violates its constraints by more than
    ``max_constraint_violation`` (relative), ``SimulationBlowUpError``.

    Raises:
        ValueError: ``steps_per_frame`` does not divide ``n_steps``, or ``jax_enable_x64`` is off.
    """
    settings = dict(
        timestep_fs=timestep_fs,
        friction=friction,
        hot_timestep_fs=hot_timestep_fs,
        timestep_cutoff_k=timestep_cutoff_k,
        system_of_run=system_of_run,
        record_velocities=record_velocities,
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
        if segment <= 0 or steps % segment:
            raise ValueError(f"n_steps ({steps}): expected a positive multiple of steps_per_frame ({steps_per_frame})")
        if (n_runs, segment) not in built:
            built[n_runs, segment] = make_remd(
                spec,
                [1] * n_runs,
                n_steps=segment,
                steps_per_swap=segment,
                steps_per_frame=None if steps_per_frame is None else segment,
                **settings,
            )
        return built[n_runs, segment]

    # the settings' errors now, not at the first call (without system_of_run the number of runs is init's)
    remd_for(1 if system_of_run is None else len(system_of_run), default_steps)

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
        """The starting state.

        positions (and velocities if given; None: Maxwell-Boltzmann at each run's temperature): one padded array
        (n_runs, n_atoms, 3), or per run (n_atoms_k, 3) unpadded; padding atoms are moved to the ghost positions
        (``batch.place_ghosts``), whatever they hold. The structures must satisfy the systems' distance constraints
        (``minimize_with_constraints``).
        temperatures: K, a scalar or one per run.
        keys: one root key per run, (n_runs, 2) (``streams.run_key(seed, name)``, or ``jax.random.split``).

        Raises:
            ValueError: an argument does not have the shape above.
            SimulationNaNError: a starting structure has a non-finite energy.
        """
        if not isinstance(positions, (list, tuple)) and np.ndim(positions) != 3:
            raise ValueError(
                f"positions: expected (n_runs, {spec.n_atoms}, 3) padded, or a list of (n_atoms_k, 3) per run, got "
                f"shape {np.shape(positions)}"
            )
        n_runs = len(positions)
        temperatures = np.ravel(np.asarray(temperatures, float))
        if temperatures.shape not in ((1,), (n_runs,)):
            raise ValueError(f"temperatures: expected a scalar or one per run ({n_runs}), got {temperatures.shape}")
        r = remd_for(n_runs, default_steps).init(
            tables,
            per_run(positions),
            np.broadcast_to(temperatures, (n_runs,)),
            keys,
            velocities=None if velocities is None else per_run(velocities),
        )
        return from_remd(r)

    def run(tables: dict, state: MDState, n_steps: int | None = None, warmup: bool = False) -> tuple[MDState, dict]:
        """``n_steps`` integration steps (default: ``make_md``'s) from ``state``: ``(new state, records)``.

        ``warmup``: the same dynamics on separate random streams with their own counter
        (``state.warmup_iteration``), recording nothing but the NaN events.

        ``records`` (host arrays): ``nan_events`` (phase, segment, run, 0, 0, attempt) per NaN retry; with
        ``steps_per_frame``, ``frame_iterations`` (n_frames,), ``potential`` (n_frames, n_runs) kJ/mol and
        ``positions`` / ``velocities`` (n_frames, n_runs, n_atoms, 3) float32 (no ``velocities`` without
        ``record_velocities``).

        Raises:
            ValueError: ``steps_per_frame`` does not divide ``n_steps``.
            SimulationNaNError, SimulationBlowUpError: see ``make_md``; the state passed in is still valid.
        """
        steps = default_steps if n_steps is None else int(n_steps)
        new, rec = remd_for(state.positions.shape[0], steps).run(tables, to_remd(state), steps, warmup=warmup)
        keep = ("nan_events", "frame_iterations", "potential", "positions", "velocities")
        frames = steps_per_frame is not None and not warmup
        return from_remd(new), {k: rec[k] for k in (keep if frames else keep[:1]) if k in rec}

    def anneal(
        tables: dict, state: MDState, final_temperature: ArrayLike, n_steps: int, steps_per_update: int
    ) -> tuple[MDState, dict]:
        """A linear temperature ramp from the state's temperatures to ``final_temperature`` (K, a scalar or one per
        run) over ``n_steps`` steps, the temperature updated every ``steps_per_update``: ``(new state, records)``.

        Update k of n = n_steps / steps_per_update runs ``steps_per_update`` steps at
        T_start + (k / n) (T_final - T_start), so the last one runs at ``final_temperature`` and the returned state
        holds exactly it. Each update is a warmup call of ``run`` (nothing recorded, the warmup streams and counter),
        so every update is checked for blow-ups and retried on a NaN on its own. A hold is a ramp to the temperature
        the state already has. ``records``: the updates' ``nan_events``.

        Raises:
            ValueError: ``steps_per_update`` does not divide ``n_steps``, or ``final_temperature`` is not a scalar
                or one per run.
        """
        n_steps, steps_per_update = int(n_steps), int(steps_per_update)
        if steps_per_update <= 0 or n_steps < 0 or n_steps % steps_per_update:
            raise ValueError(f"n_steps ({n_steps}): expected a multiple of steps_per_update ({steps_per_update})")
        start = np.asarray(state.temperatures, float)
        final = np.ravel(np.asarray(final_temperature, float))
        if final.shape not in ((1,), start.shape):
            raise ValueError(f"final_temperature: expected a scalar or one per run {start.shape}, got {final.shape}")
        final = np.broadcast_to(final, start.shape)
        n = n_steps // steps_per_update
        events = [np.zeros((0, 6), np.int64)]
        for k in range(1, n + 1):
            temperatures = final if k == n else start + (k / n) * (final - start)
            state = state._replace(temperatures=jnp.asarray(temperatures, jnp.float64))
            state, records = run(tables, state, steps_per_update, warmup=True)
            events.append(records["nan_events"])
        state = state._replace(temperatures=jnp.asarray(final, jnp.float64))
        return state, {"nan_events": np.concatenate(events)}

    def energies(tables: dict, state: MDState) -> jax.Array:
        """The potentials (n_runs,) float64 at the state's positions, from an energy call of their own."""
        return remd_for(state.positions.shape[0], default_steps).energies(tables, to_remd(state))

    return MD(
        init=init,
        run=run,
        anneal=anneal,
        energies=energies,
        spec=spec,
        n_steps=default_steps,
        steps_per_frame=steps_per_frame,
        record_velocities=record_velocities,
    )
