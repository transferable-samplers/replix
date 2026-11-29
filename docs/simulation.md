# MD and REMD

`make_md` and `make_remd` take the same spec and tables as the energy functions and run whole simulations on the device. The examples on this page are of one system, with `spec`, `tables` and `x_min` as made in [Usage](usage.md). For runs of different systems in one batch, see [Mixed Systems](mixed-systems.md#md-and-remd).

> MD and REMD have no minimizer of their own. Start them from structures that satisfy the distance constraints (see [Minimization](usage.md#minimization)).

## MD

`make_md` advances independent Langevin MD runs together, `n_steps` integration steps per `run` call:

```python
md = rx.make_md(spec, timestep_fs=4.0, n_steps=250_000, steps_per_frame=250)
state = md.init(tables, [x_min], 300.0, rx.run_key(0, "my-system")[None])  # velocities: Maxwell-Boltzmann
state, records = md.run(tables, state)                                   # 1000 frames
```

- `init(tables, positions, temperatures, keys, velocities=None)` — positions per run (unpadded) or one padded array `(n_runs, n_atoms, 3)`; temperatures a scalar or one per run; keys one root key per run, shape `(n_runs, 2)`.
- `run(tables, state, n_steps=None, warmup=False)` — returns a new state and the records. A different `n_steps` is used for that call only (compiled once per distinct value). With `warmup=True` the call runs on separate random streams with their own counter and records nothing.
- `anneal(tables, state, final_temperature, n_steps, steps_per_update)` — a linear temperature ramp from the state's temperatures to `final_temperature` (a scalar or one per run), returning `(state, records)`. See [Annealing](#annealing).

For several runs of one system (e.g. different seeds), pass one structure per run; all runs read the single system's tables.

> Keys are one root key per run, shape `(n_runs, 2)`: `rx.run_key(seed, name)` per run, or `jax.random.split(key, n_runs)`. A single `(2,)` key raises.

## Annealing

`md.anneal` changes the temperature every `steps_per_update` steps. Update `k` of `n = n_steps / steps_per_update` runs at `T_start + (k / n) (T_final - T_start)`, so the state ends exactly at `final_temperature`. Each update is a warmup call, so it is checked for blow-ups and retried on a NaN on its own:

```python
md = rx.make_md(spec, timestep_fs=4.0, n_steps=250)
state = md.init(tables, [x_min], 300.0, rx.run_key(0, "my-system")[None])
state, _ = md.anneal(tables, state, 1000.0, n_steps=25_000, steps_per_update=250)   # heat over 100 ps
state, _ = md.anneal(tables, state, 1000.0, n_steps=50_000, steps_per_update=250)   # hold: a ramp to where it is
state, _ = md.anneal(tables, state, 300.0, n_steps=150_000, steps_per_update=250)   # cool
```

?> Hold through `anneal` rather than one long `md.run`: without frames a `run` call is a single segment, so a NaN would retry all of it and the blow-up check would only run at its end.

## REMD

`make_remd` advances independent DEO replica-exchange runs together. A swap is attempted every `steps_per_swap` steps:

```python
ladder = rx.geometric_temps(300.0, 450.0, 8)  # K, rounded to 0.1 K
remd = rx.make_remd(
    spec, n_states=8, timestep_fs=4.0,
    n_steps=125_000, steps_per_swap=125, steps_per_frame=250,
)
starts = np.repeat(x_min[None], 8, axis=0)                   # (n_states, n_atoms, 3), in rung order
state = remd.init(tables, [starts], [ladder], rx.run_key(0, "my-system")[None])
state, _ = remd.run(tables, state, 12_500, warmup=True)      # optional: nothing recorded
state, records = remd.run(tables, state)                     # 1000 swap attempts, 500 frames

per_run = remd.demultiplex(records)                          # per run (positions, velocities) by rung
ladders, rung_of_replica = remd.rungs(state)
```

Each replica's starting temperature is given per run; a run's ladder is the sorted temperatures of its replicas, so the usual start is the ladder in rung order. Temperatures are arguments, not compile-time constants: a new ladder of the same length reuses the compiled loop.

### Timestep tiers

The timestep can follow the temperature. With `hot_timestep_fs` and `timestep_cutoff_k`, a replica above a cutoff steps with that cutoff's timestep (sequences of the same length give tiers):

```python
remd = rx.make_remd(
    spec, n_states=8, n_steps=125_000, steps_per_swap=125,
    timestep_fs=4.0, hot_timestep_fs=[3.0, 2.0], timestep_cutoff_k=[500.0, 700.0],
)
```

The other integrator settings are keywords of `make_md` / `make_remd` too: `friction` (1/ps, default 1.0), `remove_com_motion` and `constraint_sweeps` (None to iterate to `constraint_tolerance`).

## State and Records

The state is a `NamedTuple` of arrays (`rx.MDState`, `rx.REMDState`) and a value: `run` returns a new one and leaves its argument unchanged. Positions and velocities are padded, in replica order (run after run). To change temperatures between calls without recompiling:

```python
state = state._replace(temperatures=new_temperatures)
```

One `run` call is one jitted loop on the device. Frames are stored into a float32 buffer allocated before the loop and copied to the host when the call ends, so the device memory a call needs grows with `n_steps / steps_per_frame`.

| Key | MD | REMD |
|---|---|---|
| `positions`, `velocities` | `(n_frames, n_runs, n_atoms, 3)` | `(n_frames, n_replicas, n_atoms, 3)`, replica order |
| `potential` | `(n_frames, n_runs)` kJ/mol | `(n_iterations, n_replicas)` kJ/mol |
| `iterations` | — | `(n_iterations,)` the iteration of each row of `states` and `potential` |
| `states` | — | `(n_iterations, n_replicas)` rung held by each replica |
| `accepted`, `proposed` | — | per run `(n_iterations, n_states_k - 1)` neighbour swaps |
| `frame_iterations` | `(n_frames,)` | `(n_frames,)` |
| `nan_events` | `(n_events, 6)` | `(n_events, 6)`: phase, counter, run, replica, state, attempt |

Frames are present only with `steps_per_frame`, `velocities` only with `record_velocities` (the default), and a warmup call records only `nan_events`. In MD an iteration is a frame.

`remd.demultiplex(records)` sorts the frames by rung, per run: a list of `(positions, velocities)`, each `(n_frames, n_states_k, n_atoms, 3)`, with `velocities` `None` when they were not recorded.

> `record_velocities=False` (a `make_md` / `make_remd` option) leaves velocity frames out of the records, halving frame memory.

## Failures

A replica whose propagation returns NaN is propagated again with the next attempt's noise. If it is still NaN after `n_restart_attempts` (default 4) retries, `run` raises `rx.SimulationNaNError`. A replica that comes back finite but violates its constraints by more than `max_constraint_violation` (default 1e-2, relative) raises `rx.SimulationBlowUpError` at once, with no retry. Either way nothing of the call is kept, and the state you passed in is still valid.
