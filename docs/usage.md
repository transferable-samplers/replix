# Usage

> These notes are still in development: they are brief, incomplete, and the API may change. The docstrings and the checks under `checks/` are the fuller reference for now.

Everything supported is exported at the top level (`import replix as rx`). Units are nm, ps, kJ/mol, K and daltons; timesteps are given in fs.

Enable float64 before anything else. The default `"mixed"` precision and every MD / REMD run need it:

```python
import jax

jax.config.update("jax_enable_x64", True)
```

## The four objects

```python
params, topology, x0 = rx.SystemParams.from_pdb("system.pdb", "gb99dms")  # 1. a system: plain numpy arrays
systems = [rx.table_parts(params)]                                         # 2. the table builder's form of it
spec = rx.make_spec(systems)                                               # 3. static: padded sizes, kernels, precision
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))          # 4. dynamic: which systems, on the device

energy_and_force = rx.make_energy_and_force_fn(spec)  # built from the spec ...
e, f = energy_and_force(tables, x)                    # ... called on the tables
```

Builders compile against the spec and take the tables as an argument, so a different set of systems that fits the same padded sizes costs no recompilation.

## Building systems

`SystemParams.from_pdb` builds an OpenMM `System` and extracts it. This is the one step that needs the `openmm` extra:

```python
params, topology, x0 = rx.SystemParams.from_pdb(
    "system.pdb",
    "gb99dms",             # or "ff14sbonlysc", "ff14sb-obc1"
    constraints="HBonds",  # default; or None
    hydrogen_mass=3.0,     # hydrogen mass repartitioning (daltons), e.g. for 4 fs steps
    com_restraint=True,    # two-chain systems: flat-bottom COM restraint (no-op for one chain)
)

params.save("system.npz")
params = rx.SystemParams.load("system.npz")  # no openmm import
```

The starting structure is validated (all-L, all-trans omega), and flat-bottom chirality and trans-omega restraints are added by default (`chirality_restraint=False` / `omega_restraint=False` turn them off). An existing OpenMM `System` can be extracted with `rx.SystemParams.from_openmm(system, topology)`, which raises for anything Replix has no term for.

| Name | Protein | Solvent | Salt (kappa) |
|---|---|---|---|
| `gb99dms` | GB99dms ([Greener, 2024](https://github.com/greener-group/GB99dms)) | GBNeck2 (in GB99dms) | 0.7 / nm |
| `ff14sbonlysc` | ff14SBonlysc | GBn2 | 0.7 / nm |
| `ff14sb-obc1` | ff14SB | OBC1 | none |

All three are implicit-solvent, built with `CutoffNonPeriodic` at 2 nm.

## Energies and forces

| Builder | Returns |
|---|---|
| `rx.make_energy_and_force_fn(spec)` | `(energies, forces)`, in one kernel evaluation |
| `rx.make_energy_fn(spec)` | `energies`, differentiable in the positions |
| `rx.make_force_fn(spec)` | `forces` |

All three are called as `fn(tables, positions)`, with positions padded to the spec:

```python
x = rx.pad_positions([x_a, x_b, x_c], spec.n_atoms)  # (3, n_atoms, 3), zero-padded
e = rx.make_energy_fn(spec)(tables, x)               # (3,) kJ/mol
```

With tables of a single system, every row is another conformation of it. The gradient is computed analytically alongside the energy, so `jax.grad` of an energy costs one kernel evaluation and returns exactly minus the forces. Second derivatives need the XLA kernels.

## Minimization

MD and REMD have no minimizer of their own, and must start from structures that satisfy the distance constraints:

```python
spec64 = rx.make_spec(systems, "float64")
tables64 = rx.pair_tables(spec64, rx.make_atom_tables(spec64, systems))
(x_min,) = rx.minimize_with_constraints(rx.make_energy_and_force_fn(spec64), tables64, [params], [x0])
```

## MD and REMD

Both take the same spec and tables as the energy functions, and one `run` call is one jitted loop on the device. Keys are one root key per run, shape `(n_runs, 2)`.

```python
md = rx.make_md(spec, timestep_fs=4.0, n_steps=250_000, steps_per_frame=250)
state = md.init(tables, [x_min], 300.0, rx.run_key(0, "my-system")[None])  # velocities: Maxwell-Boltzmann
state, records = md.run(tables, state)                                     # 1000 frames

# A linear temperature ramp, here heating to 1000 K over 100 ps
state, _ = md.anneal(tables, state, 1000.0, n_steps=25_000, steps_per_update=250)
```

```python
ladder = rx.geometric_temps(300.0, 450.0, 8)
remd = rx.make_remd(spec, n_states=8, timestep_fs=4.0, n_steps=125_000, steps_per_swap=125, steps_per_frame=250)
starts = np.repeat(x_min[None], 8, axis=0)                # (n_states, n_atoms, 3), in rung order
state = remd.init(tables, [starts], [ladder], rx.run_key(0, "my-system")[None])
state, _ = remd.run(tables, state, 12_500, warmup=True)   # optional: nothing recorded
state, records = remd.run(tables, state)                  # 1000 swap attempts, 500 frames

per_run = remd.demultiplex(records)                       # per run (positions, velocities), sorted by rung
```

- The state is a `NamedTuple` of arrays; `run` returns a new one, and another `run` call carries on from it.
- Temperatures and ladders are arguments, so a new ladder of the same length reuses the compiled loop.
- Hot replicas can take shorter steps with `hot_timestep_fs` and `timestep_cutoff_k`.
- `records` holds the frames (`positions`, `velocities`, in replica order), `potential`, and for REMD `states` (the rung held by each replica) and `accepted` / `proposed` swap counts.
- A replica that returns NaN is retried with new noise. `rx.SimulationNaNError` is raised if the retries run out, and `rx.SimulationBlowUpError` if constraints are violated. The state passed in stays valid.

## Batches of different systems

Pass several systems to `make_spec` and the spec pads to the largest, with ghost atoms that contribute nothing:

```python
systems = [rx.table_parts(p) for p in (params_a, params_b, params_c)]
spec = rx.make_spec(systems)
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))  # row s: system s
x = rx.pad_positions([xa, xb, xc], spec.n_atoms)

e, f = rx.make_energy_and_force_fn(spec)(tables, x)  # (3,), (3, n_atoms, 3)
```

MD / REMD run `k` simulates system `k` by default (`system_of_run` changes this), and each REMD run can have its own `n_states` and ladder. Every row costs as much as one of the largest system, so batch systems of similar size.

When the systems change from call to call, as in a data loader, fix the sizes from the whole dataset and build new tables per batch:

```python
dataset = [rx.table_parts(p) for p in all_params]        # once (cacheable)
spec = rx.make_spec(dataset[:1], sizes=rx.system_sizes(dataset))
energy_and_force = rx.make_energy_and_force_fn(spec)     # compiled once

for batch in loader:
    tables = rx.pair_tables(spec, rx.make_atom_tables(spec, [dataset[i] for i in batch]))
    x = rx.pad_positions([positions[i] for i in batch], spec.n_atoms)
    e, f = energy_and_force(tables, x)                   # no retrace
```

Keep the number of systems per batch fixed, since a new shape is a new trace. `make_atom_tables` is plain numpy, so it is safe in data-loader workers.

Multi-chain systems can be composed from chains built once each, with `rx.join_table_parts([chain_a, chain_b], com_r0_nm=2.5, com_k=1000.0)`.

GB99dms and ff14SBonlysc / GBn2 can share a batch; ff14SB / OBC1 cannot be mixed with either.

## Precision and kernels

```python
spec = rx.make_spec(
    systems,
    dtype="mixed",                # "mixed" (default), "float64" or "float32"
    pair_mode="pallas",           # "dense" (XLA, default), "unique" (XLA) or "pallas" (GPU)
    bonded="pallas",              # "xla" (default) or "pallas" (GPU)
    constraint_kernel="float32",  # None (XLA sweeps, default), "float32" or "float64" (Pallas, GPU)
)
```

The defaults run anywhere, a CPU included. The Pallas kernels need a GPU, compute in float32, and agree with the XLA paths to float32 rounding. `"mixed"` computes forces in float32 and keeps the state and energy sums in float64, matching OpenMM CUDA `Precision=mixed`.
