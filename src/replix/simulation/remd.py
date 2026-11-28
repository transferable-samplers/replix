"""Replica exchange on the device: blocks of REMD iterations as one jitted ``lax.scan`` (``make_block``), and the
functional REMD interface on top of it (``make_remd``), which ``run_simulation`` calls.

Several independent runs are advanced together. Run k has ``n_states[k]`` replicas of system ``system_of_run[k]``
and its own temperature ladder and root key; the replicas of all runs are concatenated along one flat axis
(``Layout``). Per production iteration:

1. DEO sweep in every run (per size group of runs, array operations): uniforms from the (SWAP, phase, counter)
   stream, acceptance from the reduced potentials u[r, s] = beta_s U_r, the uniform compared in float32; holders
   swapped (temperatures move between replicas, coordinates stay), velocities of swapped replicas scaled by
   sqrt(T_new / T_old).
2. Propagation for one swap interval with keys (PROPAGATE, phase, counter, attempt), retrying non-finite replicas with
   the next attempt's keys up to ``n_restart_attempts`` (``lax.while_loop``; NaN events in a fixed-size buffer, a
   fatal flag instead of an exception: the rest of the block is skipped and the host raises ``SimulationNaNError``
   after it; nothing of the block is kept). A replica that comes back finite with constraints violated beyond
   ``max_violation`` is fatal the same way at once (``SimulationBlowUpError``), never retried.
3. Energies: the propagator's own potential at the final positions (no second energy call).
4. Records into buffers allocated on the device before the loop and copied to the host after it: states,
   potentials, neighbour accepted / proposed every iteration, frames (float32) every ``swaps_per_frame`` iterations
   (``make_remd``'s ``steps_per_frame / steps_per_swap``).

A warmup call (``run(..., warmup=True)``) runs propagate -> energies -> mix instead, on the WARMUP streams with their
own counter, recording nothing.

Static: the layout (ladder lengths, which system each run simulates), the swap interval and the integrator's
settings. Arguments: the tables, the ladders' temperatures, the root keys and the state.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..constants import KB
from ..kernels.energy import check_x64
from ..system.batch import BatchSpec, n_systems, pad_positions, place_ghosts
from .dynamics import Propagator, make_propagator
from .streams import PRODUCTION, PROPAGATE, SWAP, VELOCITY, WARMUP, keyed_draws

if TYPE_CHECKING:
    from jax.typing import ArrayLike

MAX_NAN_EVENTS = 4096  # per block; more and the block fails loudly


class SimulationNaNError(RuntimeError):
    pass


class SimulationBlowUpError(SimulationNaNError):
    """A replica came back finite but blown up (constraints violated beyond the allowed relative violation)."""


class Layout:
    """How the replicas of several runs sit on the flat replica axis: run k has ``sizes[k]`` replicas of system
    ``system_of_run[k]`` at ``slices[k]``; runs of the same size form a size group (their swaps and random draws are
    done together).
    """

    def __init__(self, sizes: Iterable[int], system_of_run: Iterable[int]) -> None:
        self.sizes = [int(n) for n in sizes]
        self.system_of_run = [int(s) for s in system_of_run]
        if len(self.sizes) != len(self.system_of_run):
            raise ValueError(f"system_of_run: expected one per run ({len(self.sizes)}), got {self.system_of_run}")
        self.n_runs = len(self.sizes)
        offsets = np.concatenate([[0], np.cumsum(self.sizes)])
        self.slices = [slice(int(a), int(b)) for a, b in zip(offsets[:-1], offsets[1:], strict=False)]
        self.n_total = int(offsets[-1])
        self.system_index = np.repeat(self.system_of_run, self.sizes).astype(np.int32)  # flat replica -> system
        self.run_of = np.repeat(np.arange(self.n_runs), self.sizes)  # flat replica -> run
        self.local = np.arange(self.n_total) - offsets[:-1][self.run_of]  # flat replica -> replica within its run
        self.size_groups = [(n, np.flatnonzero(np.asarray(self.sizes) == n)) for n in sorted(set(self.sizes))]
        # per group: flat replica indices (R, n) of its runs
        self.group_rows = [
            np.stack([np.arange(self.slices[k].start, self.slices[k].stop) for k in runs])
            for _, runs in self.size_groups
        ]

    def rungs(self, temperatures: ArrayLike) -> tuple[list[np.ndarray], np.ndarray]:
        """(per run its ladder (K, ascending), the rung each replica holds (n_total,) int32) from the temperature each
        replica holds (n_total,): within a run, the sorted temperatures are the ladder and a replica's rank its rung.
        """
        t = np.asarray(temperatures, float)
        if t.shape != (self.n_total,):
            raise ValueError(f"temperatures: expected one per replica ({self.n_total}), got shape {t.shape}")
        ladders, states = [], np.empty(self.n_total, np.int32)
        for k, sl in enumerate(self.slices):
            order = np.argsort(t[sl], kind="stable")
            ladder = t[sl][order]
            if not np.all(np.diff(ladder) > 0):
                raise ValueError(f"run {k}: its replicas must hold distinct temperatures, got {ladder}")
            ladders.append(ladder)
            states[sl.start + order] = np.arange(len(order))
        return ladders, states

    def arrays(self, ladders: Sequence[ArrayLike], keys: ArrayLike) -> dict:
        """The block's layout arguments for these ladders (per run, K, ascending) and root keys ((n_runs, 2))."""
        ladders = [np.asarray(t, dtype=float) for t in ladders]
        assert [len(t) for t in ladders] == self.sizes, "one temperature per replica of each run"
        keys = np.asarray(keys)
        lad = np.zeros((self.n_runs, max(self.sizes)))
        for k, l in enumerate(ladders):
            lad[k, : len(l)] = l
        groups = []
        for (_n, runs), rows in zip(self.size_groups, self.group_rows, strict=False):
            group_ladders = np.stack([ladders[k] for k in runs])
            groups.append(
                dict(
                    runs=jnp.asarray(runs, jnp.int32),
                    rows=jnp.asarray(rows, jnp.int32),
                    betas=jnp.asarray(1.0 / (KB * group_ladders), jnp.float64),
                    ladders=jnp.asarray(group_ladders, jnp.float64),
                    keys=jnp.asarray(keys[runs]),
                )
            )
        return dict(
            groups=groups,
            run_of=jnp.asarray(self.run_of, jnp.int32),
            local=jnp.asarray(self.local, jnp.int32),
            ladder_pad=jnp.asarray(lad),
        )


def make_block(
    prop: Propagator,
    layout: Layout,
    steps_per_swap: int,
    swaps_per_frame: int,
    n_restart_attempts: int = 4,
    rescale_velocities_on_swap: bool = True,
    record_velocities: bool = True,
) -> Callable[..., Any]:
    """``block(A, x, v, U, states, odd, it0, frame0, *, n_iter, n_frames, warmup=False) -> (carry, ys)``, jitted.

    ``A``: ``layout.arrays(ladders, keys)`` plus ``tables`` and ``max_violation`` (inf: no blow-up
    check); x, v: (n_total, n_atoms, 3); U: (n_total,) float64 potentials at x; states: (n_total,) int32 state held
    by each replica; odd: DEO parity of the next sweep.
    ``warmup``: propagate -> energies -> mix on the WARMUP streams, counter it0 + i, nothing recorded; otherwise
    mix -> propagate -> energies -> record, counter it0 + 1 + i. ``n_frames``: the frame buffer size (a cap that
    depends on n_iter only, so every full block reuses one compile; frame0 indexes the first). The carry holds the
    position frames ``fx`` and, with ``record_velocities``, the velocity frames ``fv``.
    """
    n_total = layout.n_total
    group_n = [n for n, _ in layout.size_groups]
    sd = prop.state_dtype
    ci = int(swaps_per_frame)

    def deo(
        g: dict, states: jax.Array, U: jax.Array, offset: jax.Array, counter: jax.Array, phase: int
    ) -> tuple[jax.Array, ...]:  # g: a size group's arrays plus its size "n"
        """DEO sweep of one size group: (new states of its replicas (R, n), velocity multiplier and divisor per
        replica (R, n), accepted (R, n - 1) bool, proposed (n - 1,) bool, holder (R, n)).
        """
        n, rows = g["n"], g["rows"]
        R = rows.shape[0]
        ar = jnp.arange(n, dtype=jnp.int32)
        gi = jnp.arange(R)[:, None]
        st = states[rows]
        holder = jnp.zeros((R, n), jnp.int32).at[gi, st].set(jnp.broadcast_to(ar, (R, n)))
        ones = jnp.ones((R, n), jnp.float64)
        if n < 2:
            return st, ones, ones, jnp.zeros((R, 0), bool), jnp.zeros((0,), bool), holder
        s = jnp.arange(n - 1)
        active = (s - offset) % 2 == 0
        Ug = U[rows]
        ri, rj = holder[:, :-1], holder[:, 1:]
        Uri, Urj = jnp.take_along_axis(Ug, ri, 1), jnp.take_along_axis(Ug, rj, 1)
        b = g["betas"]
        bi, bj = b[:, :-1], b[:, 1:]
        log_p = -(bj * Uri + bi * Urj) + (bi * Uri + bj * Urj)  # -(u[ri, sj] + u[rj, si]) + (u[ri, si] + u[rj, sj])
        uni = keyed_draws(g["keys"], jnp.stack([jnp.uint32(SWAP), jnp.uint32(phase), counter]), "uniform", n)[
            :, : n - 1
        ]
        certain = log_p >= 0.0
        p = jnp.where(certain, 1.0, jnp.exp(jnp.minimum(log_p, 0.0)))
        accept = active[None, :] & (certain | (uni < p.astype(jnp.float32)))
        f = jnp.zeros((R, 1), bool)
        lo, hi = jnp.concatenate([accept, f], 1), jnp.concatenate([f, accept], 1)  # t lower / upper member of a swap
        up = jnp.concatenate([holder[:, 1:], holder[:, -1:]], 1)
        dn = jnp.concatenate([holder[:, :1], holder[:, :-1]], 1)
        new_holder = jnp.where(lo, up, jnp.where(hi, dn, holder))
        new_st = jnp.zeros((R, n), jnp.int32).at[gi, new_holder].set(jnp.broadcast_to(ar, (R, n)))
        lad = g["ladders"]
        scale = (
            jnp.where(accept, jnp.sqrt(lad[:, 1:] / lad[:, :-1]), 1.0)
            if rescale_velocities_on_swap
            else jnp.ones_like(log_p)
        )
        mul = ones.at[gi, ri].set(scale)  # replica moving up: v * scale; down: v / scale
        div = ones.at[gi, rj].set(scale)
        return new_st, mul, div, accept, active, new_holder

    def propagate_retry(
        A: dict,
        groups: list[dict],
        x: jax.Array,
        v: jax.Array,
        states: jax.Array,
        counter: jax.Array,
        phase: int,
        events: jax.Array,
        n_events: jax.Array,
    ) -> tuple[jax.Array, ...]:
        """One swap interval with NaN retries: (x, v, U, events, n_events, fatal, blown) with ``blown`` per replica
        the constraint violation of a finite replica beyond ``A["max_violation"]`` (fatal, never retried), else 0.
        """
        temps = A["ladder_pad"][A["run_of"], states].astype(sd)

        def keys(attempt: jax.Array) -> jax.Array:
            out = jnp.zeros((n_total, 2), jnp.uint32)
            path = jnp.stack([jnp.uint32(PROPAGATE), jnp.uint32(phase), counter, attempt.astype(jnp.uint32)])
            for g in groups:
                d = keyed_draws(g["keys"], path, "split", g["n"])  # (R, n, 2)
                out = out.at[g["rows"]].set(d)
            return out

        def run(attempt: jax.Array) -> tuple[jax.Array, ...]:
            x1, v1, u1, w1 = prop.run(A["tables"], x, v, temps, keys(attempt), layout.system_index, int(steps_per_swap))
            ok = jnp.isfinite(u1) & jnp.all(jnp.isfinite(x1), axis=(1, 2))
            return x1, v1, u1, w1, ok

        def record(
            events: jax.Array, n_events: jax.Array, failed: jax.Array, attempt: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            pos = n_events + jnp.cumsum(failed) - 1
            pos = jnp.where(failed & (pos < MAX_NAN_EVENTS), pos, MAX_NAN_EVENTS)  # out of range: dropped
            run_of = A["run_of"]
            ev = jnp.stack(
                [
                    jnp.full_like(run_of, phase),
                    jnp.full_like(run_of, counter.astype(jnp.int32)),
                    run_of,
                    A["local"],
                    states,
                    jnp.full_like(run_of, attempt),
                ],
                1,
            )
            return events.at[pos].set(ev, mode="drop"), n_events + failed.sum(dtype=jnp.int32)

        x1, v1, u1, w1, ok = run(jnp.int32(0))
        pending = ~ok
        events, n_events = record(events, n_events, pending, jnp.int32(0))

        def body(c: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
            xn, vn, un, wn, ev, pending, a, ne = c
            a = a + 1
            x2, v2, u2, w2, ok2 = run(a)
            take = pending & ok2
            xn = jnp.where(take[:, None, None], x2, xn)
            vn = jnp.where(take[:, None, None], v2, vn)
            un = jnp.where(take, u2, un)
            wn = jnp.where(take, w2, wn)
            ev, ne = record(ev, ne, pending & ~ok2, a)
            return xn, vn, un, wn, ev, pending & ~ok2, a, ne

        x1, v1, u1, w1, events, pending, _, n_events = (
            jax.lax.while_loop(  # attempts 1 .. n_restart_attempts while any fail
                lambda c: jnp.any(c[5]) & (c[6] < n_restart_attempts),
                body,
                (x1, v1, u1, w1, events, pending, jnp.int32(0), n_events),
            )
        )
        # finite but blown up: fatal, never retried; the threshold is an argument (inf: no check), so changing it needs
        # no recompile
        blown = jnp.where(~pending & (w1 > A["max_violation"]), w1, 0.0).astype(jnp.float64)
        return x1, v1, u1.astype(jnp.float64), events, n_events, jnp.any(pending) | jnp.any(blown > 0), blown

    def block_fn(
        A: dict,
        x: jax.Array,
        v: jax.Array,
        U: jax.Array,
        states: jax.Array,
        odd: jax.Array,
        it0: jax.Array,
        frame0: jax.Array,
        *,
        n_iter: int,
        n_frames: int,
        warmup: bool = False,
    ) -> tuple[dict, dict]:
        groups = [dict(g, n=n) for g, n in zip(A["groups"], group_n, strict=False)]
        phase = WARMUP if warmup else PRODUCTION
        frames = jnp.zeros((max(n_frames, 1),) + x.shape, jnp.float32)
        carry = dict(
            x=x,
            v=v,
            U=U,
            states=states,
            odd=odd,
            fx=frames,
            **({"fv": frames} if record_velocities else {}),
            events=jnp.zeros((MAX_NAN_EVENTS, 6), jnp.int32),
            n_events=jnp.int32(0),
            fatal=jnp.bool_(False),
            # the first blow-up (at most one: propagation stops after a fatal), kept apart from the NaN events:
            # violation per replica (0: none), the states they held, the iteration counter (-1: none)
            blown=jnp.zeros(n_total, jnp.float64),
            blown_states=jnp.zeros(n_total, jnp.int32),
            blown_counter=jnp.int32(-1),
        )

        def mix(
            x: jax.Array, v: jax.Array, U: jax.Array, states: jax.Array, offset: jax.Array, counter: jax.Array
        ) -> tuple[jax.Array, jax.Array, list[jax.Array], list[jax.Array]]:
            mul = jnp.ones(n_total, jnp.float64)
            div = jnp.ones(n_total, jnp.float64)
            acc, prop_ = [], []
            for g in groups:
                st, mu, dv, a, p, _ = deo(g, states, U, offset, counter, phase)
                states = states.at[g["rows"]].set(st)
                mul, div = mul.at[g["rows"]].set(mu), div.at[g["rows"]].set(dv)
                acc.append(a.astype(jnp.int8))
                prop_.append(p)
            v = (v * mul[:, None, None].astype(sd)) / div[:, None, None].astype(sd)
            return v, states, acc, prop_

        # After a fatal NaN only the propagation is skipped: the swaps and the recording keep running on the stale state
        # for the rest of the block. Harmless because the host (``block_events``) raises before any state or record of
        # such a block is taken over; keep it that way if this changes.
        def propagate(
            c: dict, x: jax.Array, v: jax.Array, U: jax.Array, states: jax.Array, counter: jax.Array
        ) -> tuple[jax.Array, ...]:
            def run(
                x: jax.Array, v: jax.Array, U: jax.Array, events: jax.Array, n_events: jax.Array
            ) -> tuple[jax.Array, ...]:
                return propagate_retry(A, groups, x, v, states, counter, phase, events, n_events)

            def skip(
                x: jax.Array, v: jax.Array, U: jax.Array, events: jax.Array, n_events: jax.Array
            ) -> tuple[jax.Array, ...]:
                return x, v, U, events, n_events, jnp.bool_(False), jnp.zeros(n_total, jnp.float64)

            return jax.lax.cond(c["fatal"], skip, run, x, v, U, c["events"], c["n_events"])

        def keep_blowup(c: dict, blown: jax.Array, states: jax.Array, counter: jax.Array) -> dict:
            first = jnp.any(blown > 0) & (c["blown_counter"] < 0)
            return dict(
                c,
                blown=jnp.where(first, blown, c["blown"]),
                blown_states=jnp.where(first, states, c["blown_states"]),
                blown_counter=jnp.where(first, counter.astype(jnp.int32), c["blown_counter"]),
            )

        def body(c: dict, i: jax.Array) -> tuple[dict, dict]:
            counter = (it0 + i if warmup else it0 + 1 + i).astype(jnp.uint32)
            offset = c["odd"].astype(jnp.int32)
            x, v, U, states = c["x"], c["v"], c["U"], c["states"]
            if warmup:
                x, v, U, events, n_events, fatal, blown = propagate(c, x, v, U, states, counter)
                c = keep_blowup(c, blown, states, counter)
                v, states, acc, prop_ = mix(x, v, U, states, offset, counter)
                ys = dict(acc=tuple(acc), prop=tuple(prop_))  # small; the host keeps the last sweep's
                return dict(
                    c,
                    x=x,
                    v=v,
                    U=U,
                    states=states,
                    odd=~c["odd"],
                    events=events,
                    n_events=n_events,
                    fatal=c["fatal"] | fatal,
                ), ys
            v, states, acc, prop_ = mix(x, v, U, states, offset, counter)
            x, v, U, events, n_events, fatal, blown = propagate(c, x, v, U, states, counter)
            c = keep_blowup(c, blown, states, counter)
            c = dict(
                c,
                x=x,
                v=v,
                U=U,
                states=states,
                odd=~c["odd"],
                events=events,
                n_events=n_events,
                fatal=c["fatal"] | fatal,
            )
            it = it0 + 1 + i
            if n_frames:
                slot = jnp.clip(it // ci - frame0, 0, n_frames - 1)
                store = it % ci == 0
                for key, a in (("fx", x), ("fv", v)) if record_velocities else (("fx", x),):
                    c[key] = c[key].at[slot].set(jnp.where(store, a.astype(jnp.float32), c[key][slot]))
            ys = dict(states=states.astype(jnp.int16), U=U, acc=tuple(acc), prop=tuple(prop_))
            return c, ys

        return jax.lax.scan(body, carry, jnp.arange(n_iter))

    return jax.jit(block_fn, static_argnames=("n_iter", "n_frames", "warmup"))


def block_events(
    c: dict,
    layout: Layout,
    ladders: Sequence[np.ndarray],
    n_restart_attempts: int,
    max_violation: float | None,
    what: str,
) -> list:
    """The NaN events of a block's final carry ``c`` (host arrays) as (phase, counter, run, replica, state, attempt)
    tuples; raises on a fatal one, a blow-up or a full buffer (nothing of such a block may be kept).
    """
    if int(c["blown_counter"]) >= 0:  # first: a blow-up also explains NaN retries that may have filled the buffer
        bad = []
        for r in np.flatnonzero(c["blown"] > 0):
            k = int(layout.run_of[r])
            st = int(c["blown_states"][r])
            bad.append(
                f"(run {k}, replica {r - layout.slices[k].start}, state {st} at {ladders[k][st]:.1f} K, "
                f"violation {c['blown'][r]:.3g})"
            )
        raise SimulationBlowUpError(
            f"Propagating at {what} iteration {int(c['blown_counter'])} blew up without a NaN: constraints violated "
            f"beyond {max_violation:g} (relative) for {', '.join(bad)}; not retried; the block is "
            "discarded, the sampler left at its start."
        )
    n_ev = int(c["n_events"])
    if n_ev > MAX_NAN_EVENTS:
        raise SimulationNaNError(f"{n_ev} NaN retries in one block (more than {MAX_NAN_EVENTS})")
    events = [tuple(int(a) for a in e) for e in c["events"][:n_ev]]
    if bool(c["fatal"]):
        last = [e for e in events if e[5] == n_restart_attempts]
        raise SimulationNaNError(
            f"Propagating at {what} iteration {last[0][1]} resulted in a NaN after {n_restart_attempts} "
            f"restart attempts for (run, replica) {[(e[2], e[3]) for e in last]}; the block is discarded, the "
            "sampler left at its start."
        )
    return events


def frame_iterations_of(it0: int, n_iterations: int, ci: int) -> tuple[np.ndarray, int, int]:
    """(iterations in it0 + 1 .. it0 + n_iterations that store a frame, index of the first, frame buffer size)."""
    its = np.arange(it0 + 1, it0 + n_iterations + 1)
    frame_its = its[its % ci == 0]
    frame0 = int(frame_its[0] // ci) if len(frame_its) else 0
    # buffer cap from the block length alone (at most n // interval + 1 multiples in any n consecutive iterations)
    return frame_its, frame0, n_iterations // ci + 1


# ================================================================================================ functional REMD
class REMDState(NamedTuple):
    """positions / velocities: (n_replicas_total, n_atoms, 3), padded, in replica order (run after run); potential:
    (n_replicas_total,) kJ/mol at ``positions``; temperatures: (n_replicas_total,) K, the temperature each replica
    holds (swaps exchange them; within a run they are a permutation of its ladder, ``remd.rungs``); iteration /
    warmup_iteration: counters of the random streams; keys: (n_runs, 2) root keys; odd: DEO parity of the next
    sweep.
    """

    positions: Any
    velocities: Any
    potential: Any
    temperatures: Any
    iteration: Any
    warmup_iteration: Any
    keys: Any
    odd: Any


@dataclass(frozen=True, eq=False)
class REMD:
    """``make_remd``'s functions and settings; see there, and each function's own docstring."""

    init: Callable[..., REMDState]
    run: Callable[..., tuple[REMDState, dict]]
    energies: Callable[[dict, REMDState], jax.Array]
    demultiplex: Callable[[dict], list[tuple[np.ndarray, np.ndarray | None]]]
    rungs: Callable[[REMDState], tuple[list[np.ndarray], np.ndarray]]
    layout_for: Callable[[dict], Layout]
    propagator: Propagator
    spec: BatchSpec
    sizes: tuple[int, ...]
    n_steps: int
    steps_per_swap: int
    steps_per_frame: int | None
    record_velocities: bool


def make_remd(
    spec: BatchSpec,
    n_states: int | Sequence[int],
    timestep_fs: float,
    n_steps: int,
    steps_per_swap: int,
    steps_per_frame: int | None = None,
    friction: float = 1.0,
    hot_timestep_fs: float | Sequence[float] | None = None,
    timestep_cutoff_k: float | Sequence[float] | None = None,
    system_of_run: Iterable[int] | None = None,
    rescale_velocities_on_swap: bool = True,
    record_velocities: bool = True,
    n_restart_attempts: int = 4,
    max_constraint_violation: float | None = 1e-2,
    remove_com_motion: bool = True,
    constraint_tolerance: float | None = None,
    max_constraint_iterations: int = 150,
    constraint_sweeps: int | None = None,
) -> REMD:
    """Independent DEO replica-exchange runs advanced together, ``n_steps`` integration steps per ``run`` call:

        remd = make_remd(spec, n_states=[8, 8], timestep_fs=4.0, n_steps=125_000, steps_per_swap=125,
                         steps_per_frame=250)
        state = remd.init(tables, positions, temperatures, keys)   # velocities=None: Maxwell-Boltzmann
        state, _ = remd.run(tables, state, 12_500, warmup=True)    # optional: nothing recorded
        state, records = remd.run(tables, state)                   # 125_000 steps, a swap attempt every 125

    The same shape as ``md.make_md``, which is this without swaps. Counts are in integration steps: a swap is attempted
    before every ``steps_per_swap`` steps (an "iteration": ``state.iteration`` counts them), which must divide
    ``n_steps``; ``run(tables, state, n_steps)`` takes another count for one call (compiled once per distinct value).

    One ``run`` call is one jitted loop on the device (``make_block``): the swaps, the propagation and the recording
    all stay there, into buffers allocated before the loop (per iteration: the rungs, potentials and swap outcomes; a
    frame buffer of positions and, with ``record_velocities``, velocities sized for the call's frames), copied to the
    host once, when the call ends. ``steps_per_frame`` (a multiple of ``steps_per_swap``; None: no frames) sets how
    often a frame is stored; the frame buffer is float32 and grows with ``n_steps / steps_per_frame``: that is the
    device memory a call needs.

    n_states: replicas (rungs) per run; run k simulates system ``system_of_run[k]`` of the tables (default: system
    k, or the only system). Each replica's timestep follows the temperature it currently holds (``hot_timestep_fs`` /
    ``timestep_cutoff_k`` tiers, see ``dynamics.make_propagator``, whose other integrator keywords these are too).
    ``friction``: 1/ps.

    The state (``REMDState``) is a value: ``run`` returns a new one and leaves its argument as it was. A replica
    still NaN after ``n_restart_attempts`` retries raises ``SimulationNaNError``; one that violates its constraints by
    more than ``max_constraint_violation`` (relative), ``SimulationBlowUpError``; nothing of such a call is kept.

    Raises:
        ValueError: ``steps_per_swap`` does not divide ``n_steps`` or ``steps_per_frame``, ``system_of_run`` is not
            one system per run, or ``jax_enable_x64`` is off (the swap criterion uses float64 potentials).
    """
    sizes = tuple(int(n) for n in np.atleast_1d(n_states))
    if not jax.config.jax_enable_x64:
        raise ValueError("make_remd needs float64 potentials: jax.config.update('jax_enable_x64', True)")
    check_x64(spec.dtype)
    prop = make_propagator(
        spec,
        timestep_fs,
        friction,
        hot_timestep_fs,
        timestep_cutoff_k,
        remove_com_motion,
        constraint_tolerance,
        max_constraint_iterations,
        constraint_sweeps,
    )
    sd = prop.state_dtype
    steps_per_swap, default_steps = int(steps_per_swap), int(n_steps)
    if steps_per_swap <= 0:
        raise ValueError(f"steps_per_swap: expected a positive number of steps, got {steps_per_swap}")
    if steps_per_frame is not None and (steps_per_frame <= 0 or steps_per_frame % steps_per_swap):
        raise ValueError(
            f"steps_per_frame ({steps_per_frame}): expected a multiple of {steps_per_swap} (steps_per_swap)"
        )
    ci = 1 if steps_per_frame is None else int(steps_per_frame) // steps_per_swap  # swap intervals per frame
    if system_of_run is not None:
        system_of_run = [int(s) for s in system_of_run]
        if len(system_of_run) != len(sizes):
            raise ValueError(f"system_of_run: expected one system per run ({len(sizes)}), got {system_of_run}")

    def n_swaps_of(n_steps: int | None) -> int:
        n_steps = default_steps if n_steps is None else int(n_steps)
        if n_steps < 0 or n_steps % steps_per_swap:
            raise ValueError(f"n_steps ({n_steps}): expected a multiple of steps_per_swap ({steps_per_swap})")
        return n_steps // steps_per_swap

    n_swaps_of(default_steps)
    blocks = {}

    def block_for(tables: dict) -> tuple[Layout, Callable[..., Any]]:
        # the default system_of_run depends on how many systems the tables hold
        s = n_systems(tables)
        if s not in blocks:
            runs = system_of_run if system_of_run is not None else (range(len(sizes)) if s > 1 else [0] * len(sizes))
            lay = Layout(sizes, runs)
            if not 0 <= min(lay.system_of_run) <= max(lay.system_of_run) < s:
                raise ValueError(f"runs of systems {lay.system_of_run}, but the tables hold {s} systems")
            blocks[s] = (
                lay,
                make_block(
                    prop, lay, steps_per_swap, ci, n_restart_attempts, rescale_velocities_on_swap, record_velocities
                ),
            )
        return blocks[s]

    def layout_for(tables: dict) -> Layout:
        """Where each run's replicas sit on the flat replica axis for ``tables`` (``Layout``: ``slices[k]`` run k's
        replicas, ``system_index`` each replica's system).
        """
        return block_for(tables)[0]

    sizes_layout = Layout(sizes, [0] * len(sizes))  # slices only (the same for any system_of_run)

    def rungs(state: REMDState) -> tuple[list[np.ndarray], np.ndarray]:
        """(per run its ladder (K, ascending), the rung each replica holds (n_replicas_total,)), from the
        temperatures the replicas hold.
        """
        return sizes_layout.rungs(state.temperatures)

    def init(
        tables: dict,
        positions: ArrayLike | Sequence[ArrayLike],
        temperatures: ArrayLike | Sequence[ArrayLike],
        keys: ArrayLike,
        velocities: ArrayLike | Sequence[ArrayLike] | None = None,
    ) -> REMDState:
        """The starting state.

        positions (and velocities if given; None: Maxwell-Boltzmann at each replica's temperature): per run
        (n_states_k, n_atoms_k, 3) in replica order, unpadded, or one padded array (n_replicas_total, n_atoms, 3);
        padding atoms are moved to the ghost positions (``batch.place_ghosts``), whatever they hold. The structures
        must satisfy the systems' distance constraints (``minimize_with_constraints``).
        temperatures: K, the temperature each replica starts at, per run (n_states_k,) or flat (n_replicas_total,);
        a run's ladder is the sorted temperatures of its replicas (distinct), so the usual start is each run's
        ladder in rung order. New ladders of the same lengths reuse the compiled functions.
        keys: one root key per run, (n_runs, 2) (``streams.run_key(seed, name)``, or ``jax.random.split``).

        Raises:
            ValueError: an argument does not have the shape above, or a run's temperatures are not distinct.
            SimulationNaNError: a starting structure has a non-finite energy.
        """
        lay, _ = block_for(tables)
        keys = np.asarray(keys)
        if keys.shape != (lay.n_runs, 2):
            raise ValueError(
                f"keys: expected one root key per run, shape ({lay.n_runs}, 2), got {keys.shape} "
                "(jax.random.split(key, n_runs), or run_key(seed, name) per run)"
            )
        if not isinstance(temperatures, (list, tuple)) and np.ndim(temperatures) == 0:
            raise ValueError("temperatures: expected one per replica, per run (n_states_k,) or flat, got a scalar")
        temps = np.concatenate([np.ravel(np.asarray(t, float)) for t in temperatures])
        ladders, _ = lay.rungs(temps)

        def flat(arrays: ArrayLike | Sequence[ArrayLike], name: str) -> np.ndarray:  # padded, replica order
            if isinstance(arrays, (list, tuple)):  # per run, unpadded: n_states_k and n_atoms_k vary
                arrays = np.concatenate([pad_positions([np.asarray(a)], spec.n_atoms)[0] for a in arrays])
            arrays = np.asarray(arrays)
            if arrays.shape != (lay.n_total, spec.n_atoms, 3):
                raise ValueError(
                    f"{name}: expected ({lay.n_total}, {spec.n_atoms}, 3) padded, or per run (n_states_k, n_atoms_k, "
                    f"3) for runs of {list(sizes)} replicas, got {arrays.shape}"
                )
            return arrays

        n_real = np.asarray(tables["dyn"]["n_real"])[lay.system_index]
        x = place_ghosts(jnp.asarray(flat(positions, "positions"), sd), n_real)
        A = lay.arrays(ladders, keys)
        if velocities is None:
            vkeys = np.zeros((lay.n_total, 2), np.uint32)
            for g, n in zip(A["groups"], [n for n, _ in lay.size_groups], strict=False):
                vkeys[np.asarray(g["rows"])] = np.asarray(
                    keyed_draws(g["keys"], jnp.asarray([VELOCITY], jnp.uint32), "split", n)
                )
            v = prop.velocities(tables, vkeys, temps, lay.system_index)
        else:
            v = jnp.asarray(flat(velocities, "velocities"), sd)  # padding atoms at rest
        U = prop.energies(tables, x, lay.system_index).astype(jnp.float64)
        if not bool(jnp.all(jnp.isfinite(U))):
            raise SimulationNaNError("non-finite energy of a starting structure")
        return REMDState(x, v, U, jnp.asarray(temps, jnp.float64), 0, 0, jnp.asarray(keys), jnp.bool_(False))

    def energies(tables: dict, state: REMDState) -> jax.Array:
        """The potentials (n_replicas_total,) float64 at the state's positions, from an energy call of their own
        (``state.potential`` is the one the last propagation returned; the two agree to the rounding of the force
        terms' precision).
        """
        return prop.energies(tables, state.positions, block_for(tables)[0].system_index).astype(jnp.float64)

    def run(tables: dict, state: REMDState, n_steps: int | None = None, warmup: bool = False) -> tuple[REMDState, dict]:
        """``n_steps`` integration steps (default: ``make_remd``'s) from ``state``: ``(new state, records)``.

        ``warmup``: the same dynamics on separate random streams with their own counter
        (``state.warmup_iteration``), propagating before each swap attempt, and recording nothing but the NaN events.

        ``records`` (host arrays, n = iterations of the call): ``iterations`` (n,) the iteration of each row below;
        ``states`` (n, n_replicas_total) rung held by each replica; ``potential`` (n, n_replicas_total) kJ/mol;
        ``accepted`` / ``proposed``: per run (n, n_states_k - 1) neighbour swaps; ``frame_iterations`` and
        ``positions`` / ``velocities`` (n_frames, n_replicas_total, n_atoms, 3) float32 in replica order (no
        ``velocities`` without ``record_velocities``; neither without ``steps_per_frame``); ``nan_events`` (phase,
        counter, run, replica, state, attempt) per NaN retry. ``demultiplex(records)`` sorts the frames by rung.

        Raises:
            ValueError: ``steps_per_swap`` does not divide ``n_steps``.
            SimulationNaNError, SimulationBlowUpError: see ``make_remd``; the state passed in is still valid.
        """
        n = n_swaps_of(n_steps)
        lay, block = block_for(tables)
        ladders, states = lay.rungs(state.temperatures)
        A = dict(
            lay.arrays(ladders, np.asarray(state.keys)),
            tables=tables,
            max_violation=jnp.asarray(
                np.inf if max_constraint_violation is None else max_constraint_violation, jnp.float64
            ),
        )
        it0 = int(state.warmup_iteration if warmup else state.iteration)
        frame_its, frame0, cap = frame_iterations_of(it0, n, ci)
        store = steps_per_frame is not None and not warmup
        c, ys = block(
            A,
            state.positions,
            state.velocities,
            state.potential,
            jnp.asarray(states),
            state.odd,
            jnp.int32(it0),
            jnp.int32(frame0),
            n_iter=int(n),
            n_frames=cap if store else 0,
            warmup=warmup,
        )
        host = jax.device_get({k: v for k, v in c.items() if k not in ("x", "v", "fx", "fv")})
        events = block_events(
            host, lay, ladders, n_restart_attempts, max_constraint_violation, "warmup" if warmup else "production"
        )
        new = state._replace(
            positions=c["x"],
            velocities=c["v"],
            potential=c["U"],
            temperatures=A["ladder_pad"][A["run_of"], c["states"]],
            odd=c["odd"],
            **({"warmup_iteration": it0 + n} if warmup else {"iteration": it0 + n}),
        )
        records = dict(nan_events=np.array(events, np.int64).reshape(-1, 6))
        if not warmup:
            acc, prp = [None] * lay.n_runs, [None] * lay.n_runs
            for (_, runs), a, p in zip(
                lay.size_groups, jax.device_get(ys["acc"]), jax.device_get(ys["prop"]), strict=False
            ):
                for i, k in enumerate(runs):
                    acc[k], prp[k] = np.asarray(a[:, i]), np.broadcast_to(np.asarray(p), a[:, i].shape).astype(np.int8)
            records.update(
                iterations=np.arange(it0 + 1, it0 + n + 1),
                states=np.asarray(ys["states"]),
                potential=np.asarray(ys["U"]),
                accepted=acc,
                proposed=prp,
                frame_iterations=frame_its if store else np.zeros(0, np.int64),
            )
            if store:
                records["positions"] = np.asarray(c["fx"][: len(frame_its)])
                if record_velocities:
                    records["velocities"] = np.asarray(c["fv"][: len(frame_its)])
        return new, records

    def demultiplex(records: dict) -> list[tuple[np.ndarray, np.ndarray | None]]:
        """Per run (positions, velocities), each (n_frames, n_states_k, n_atoms, 3) with axis 1 the rung, from the
        records of a ``run`` call (velocities None when they were not recorded).

        Raises:
            ValueError: the records hold no frames.
        """
        if "positions" not in records:
            raise ValueError("records without frames: make_remd(steps_per_frame=...); a warmup call records none")
        rows = records["frame_iterations"] - records["iterations"][0]
        out = []
        for sl in sizes_layout.slices:
            order = np.argsort(records["states"][rows][:, sl], axis=1)[:, :, None, None]  # [frame, rung] = replica
            out.append(
                tuple(
                    np.take_along_axis(records[k][:, sl], order, axis=1) if k in records else None
                    for k in ("positions", "velocities")
                )
            )
        return out

    return REMD(
        init=init,
        run=run,
        energies=energies,
        demultiplex=demultiplex,
        rungs=rungs,
        layout_for=layout_for,
        propagator=prop,
        spec=spec,
        sizes=sizes,
        n_steps=default_steps,
        steps_per_swap=steps_per_swap,
        steps_per_frame=steps_per_frame,
        record_velocities=record_velocities,
    )
