# Usage

> If you haven't already, follow the [Quickstart](README.md#quickstart) to install replix.

This page covers the functional `rx.` API, for callers who want energies, forces, MD or REMD of their own systems. It's organised by how many systems you have and when you know them:

1. [**Single systems**](#single-systems): one system, any number of conformations or replicas of it.
2. [**Mixed systems at compile time**](#mixed-systems-at-compile-time): a fixed batch of different systems, known when the functions are built.
3. [**Mixed systems at runtime**](#mixed-systems-at-runtime): a new batch of systems per call (e.g. per data-loader sample), all served by functions compiled once.

All three use the same functions; they differ only in how the spec and the tables are made.

!> replix needs float64 for the `"mixed"` (the default) and `"float64"` precisions and for every MD / REMD run (the swap criterion uses float64 potentials). Enable it before anything else: `jax.config.update("jax_enable_x64", True)`.

Everything supported is exported at the top level (`rx.`); the modules underneath (`replix.kernels`, `replix.system`, `replix.simulation`) are internals.

## Overview

Every call goes through the same four objects:

```python
import replix as rx

params, topology, x0 = rx.SystemParams.from_pdb("system.pdb", "gb99dms")  # 1. a system: plain numpy arrays
systems = [rx.table_parts(params)]                                         # 2. the table builder's form of it
spec = rx.make_spec(systems)                                               # 3. static: padded sizes, kernels, precision
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))          # 4. dynamic: which systems, on the device

energy_and_force = rx.make_energy_and_force_fn(spec)  # built from the spec ...
e, f = energy_and_force(tables, x)                    # ... called on the tables
```

- `SystemParams` — everything replix knows about one system (force-field parameters, restraints, masses, distance constraints), with no OpenMM object behind it.
- `TableParts` — a system (or one chain of one) taken apart into its force field's constants and its own unpadded arrays. Made once per system or chain, and cacheable.
- `BatchSpec` — everything static and hashable: the padded sizes, the force field's global constants, the precision and which kernel each term uses. Builders take a spec and compile against it.
- tables — a pytree of arrays with a leading system axis, every system padded to the spec. `make_atom_tables` builds them in numpy on the host; `pair_tables` moves them to the device and forms the nonbonded pair matrices. The functions only accept tables that have been through `pair_tables`.

?> The split between spec and tables is the key design decision. Anything compiled for a spec serves **any** tables made for it, so a different set of systems costs no recompilation as long as it fits the padded sizes. See [Design](design.md#tables) for details.

---

## Building Systems

`SystemParams.from_pdb` builds the OpenMM `System` with `rx.build_system` and extracts it (this is the one step that needs the `openmm` extra):

```python
params, topology, x0 = rx.SystemParams.from_pdb(
    "system.pdb",
    "gb99dms",            # or "ff14sbonlysc", "ff14sb-obc1"
    constraints="HBonds",  # default; or None
    hydrogen_mass=3.0,     # hydrogen mass repartitioning (daltons), e.g. for 4 fs steps
    com_restraint=True,    # two-chain systems: flat-bottom COM restraint (no-op for one chain)
)
```

`build_system` first validates the starting structure (all-L, all-trans omega) and adds the chirality and omega restraints by default (`chirality_restraint=False` / `omega_restraint=False` turn them off). Positions come back in nm. The keywords are `rx.create_system`'s, which holds the full list.

If you already have an OpenMM `System` (GB99dms, ff14SBonlysc/GBn2 or ff14SB/OBC1), extract it directly, with its topology:

```python
params = rx.SystemParams.from_openmm(system, topology)
```

!> `from_openmm` raises for anything it cannot represent, naming it: a force replix has no term for (`CMAPTorsionForce`, a custom restraint, ...), a system without an implicit-solvent force, a periodic nonbonded method. Distance constraints are supported for bonds to hydrogens (`constraints="HBonds"`) only.

The topology provides the atoms' element masses (`params.element_masses`), which are kept alongside the System's particle masses (`params.masses`):

- `masses` — the integrator's masses, after hydrogen mass repartitioning if any.
- `element_masses` — OpenMM's element masses (`atom.element.mass`), the weights of the two-chain COM restraint.

!> The element masses are **OpenMM's** element table (standard atomic weights: H 1.007947, C 12.01078, N 14.00672, O 15.99943), not the Amber force fields' particle masses (H 1.008, C 12.01, N 14.01, O 16.00). So the two differ slightly even without HMR. `build_system`'s COM restraint is weighted by the OpenMM values, so that HMR leaves the Hamiltonian unchanged, and replix follows it everywhere.

Without a topology, `element_masses` is `None`: the system works everywhere except as a chain in a COM restraint made by `join_table_parts`, which raises.

`SystemParams` are plain numpy arrays, so they save and load without OpenMM:

```python
params.save("system.npz")
params = rx.SystemParams.load("system.npz")  # no openmm import
```

> Units throughout are nm, ps, kJ/mol, K and daltons; timesteps are given in fs.

---

## Single Systems

### Energies and forces

```python
systems = [rx.table_parts(params)]
spec = rx.make_spec(systems)
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))
x = rx.pad_positions([x0], spec.n_atoms)  # (1, n_atoms, 3)

energy_and_force = rx.make_energy_and_force_fn(spec)
e, f = energy_and_force(tables, x)  # (1,) kJ/mol, (1, n_atoms, 3) kJ/mol/nm
```

Three builders share one signature, `fn(tables, positions)`:

| Builder | Returns | |
|---|---|---|
| `rx.make_energy_and_force_fn(spec)` | `(energies, forces)` | The main call: one kernel evaluation. |
| `rx.make_energy_fn(spec)` | `energies` | Differentiable in the positions. |
| `rx.make_force_fn(spec)` | `forces` | |

`spec.n_atoms` is the system's atom count rounded up to a multiple of `rx.ATOM_MULTIPLE` (4), which ran 1.2-1.35x faster on an L40S. Pass `atom_multiple=1` to `make_spec` to switch this off. Padding atoms carry zero force.

To bind the tables, use `functools.partial(energy_and_force, tables)`.

### Differentiating

The kernels compute the gradient analytically alongside the energy, and the energies carry it as their VJP. So `jax.grad` of an energy costs one kernel evaluation and returns exactly minus the forces:

```python
energy = rx.make_energy_fn(spec)
grad = jax.grad(lambda x: energy(tables, x).sum())(x)  # == -forces
```

| Transformation | XLA kernels (`"dense"`, `"unique"`, `bonded="xla"`) | Pallas kernels |
|---|---|---|
| `jax.grad`, `jax.value_and_grad` of an energy | the analytic gradient | the analytic gradient |
| `jax.hessian` or grad of grad of an energy | works | not available |
| `jax.jvp`, `jax.jacfwd` directly on an energy | `TypeError` (a custom VJP) | `TypeError` |
| Any derivative of `make_force_fn`'s forces | plain JAX code, forward or reverse | not available |
| Gradient with respect to the tables | zero | zero |

The energy is differentiable in the positions only. For Hessians, use an XLA spec in `"float64"`.

### Many conformations

With tables of a single system, every row of the positions is another conformation of it:

```python
xs = rx.pad_positions([x_a, x_b, x_c], spec.n_atoms)  # (3, n_atoms, 3)
e = energy(tables, xs)                                # (3,)
```

### Minimization

`minimize_with_constraints` minimizes the systems of a batch with the batch's float64 energy and forces. For an `HBonds` system it holds the constrained bonds with a stiff penalty during L-BFGS and projects onto them afterwards:

```python
spec64 = rx.make_spec(systems, "float64")
tables64 = rx.pair_tables(spec64, rx.make_atom_tables(spec64, systems))
(x_min,) = rx.minimize_with_constraints(rx.make_energy_and_force_fn(spec64), tables64, [params], [x0])
```

It takes one `SystemParams` and one starting structure per system of the tables, and returns the minimized structures (unpadded). All systems go through the same compiled function.

!> MD and REMD have no minimizer of their own. Start them from minimized structures that satisfy the distance constraints: a raw tleap structure blows up on the first iteration.

### MD

`make_md` advances independent Langevin MD runs together, `n_steps` integration steps per `run` call:

```python
md = rx.make_md(spec, timestep_fs=4.0, n_steps=250_000, steps_per_frame=250)
state = md.init(tables, [x_min], 300.0, rx.run_key(0, "my-system")[None])  # velocities: Maxwell-Boltzmann
state, records = md.run(tables, state)                                   # 1000 frames
```

- `init(tables, positions, temperatures, keys, velocities=None)` — positions per run (unpadded) or one padded array (n_runs, n_atoms, 3); temperatures a scalar or one per run; keys one root key per run, shape (n_runs, 2).
- `run(tables, state, n_steps=None, warmup=False)` — returns a new state and the records. A different `n_steps` is used for that call only (compiled once per distinct value). With `warmup=True` the call runs on separate random streams with their own counter and records nothing.
- `anneal(tables, state, final_temperature, n_steps, steps_per_update)` — a linear temperature ramp from the state's temperatures to `final_temperature` (a scalar or one per run), returning `(state, records)`. See [Annealing](#annealing).
- `record_velocities=False` (a `make_md` / `make_remd` option) leaves velocity frames out of the records, halving frame memory.

For several runs of one system (e.g. different seeds), pass one structure per run; all runs read the single system's tables.

### Annealing

`md.anneal` changes the temperature every `steps_per_update` steps. Update `k` of `n = n_steps / steps_per_update` runs at `T_start + (k / n) (T_final - T_start)`, so the state ends exactly at `final_temperature`. Each update is a warmup call, so it is checked for blow-ups and retried on a NaN on its own:

```python
md = rx.make_md(spec, timestep_fs=4.0, n_steps=250)
state = md.init(tables, [x_min], 300.0, rx.run_key(0, "my-system")[None])
state, _ = md.anneal(tables, state, 1000.0, n_steps=25_000, steps_per_update=250)   # heat over 100 ps
state, _ = md.anneal(tables, state, 1000.0, n_steps=50_000, steps_per_update=250)   # hold: a ramp to where it is
state, _ = md.anneal(tables, state, 300.0, n_steps=150_000, steps_per_update=250)   # cool
```

?> Hold through `anneal` rather than one long `md.run`: without frames a `run` call is a single segment, so a NaN would retry all of it and the blow-up check would only run at its end.

### REMD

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

?> Keys are one root key per run, shape (n_runs, 2): `rx.run_key(seed, name)` per run, or `jax.random.split(key, n_runs)`. A single (2,) key raises.

The timestep can follow the temperature. With `hot_timestep_fs` and `timestep_cutoff_k`, a replica above a cutoff steps with that cutoff's timestep (sequences of the same length give tiers):

```python
remd = rx.make_remd(
    spec, n_states=8, n_steps=125_000, steps_per_swap=125,
    timestep_fs=4.0, hot_timestep_fs=[3.0, 2.0], timestep_cutoff_k=[500.0, 700.0],
)
```

---

## Mixed Systems at Compile Time

When the batch of systems is fixed and known up front, pass them all to `make_spec`. The spec pads to the largest system:

```python
systems = [rx.table_parts(p) for p in (params_a, params_b, params_c)]
spec = rx.make_spec(systems)
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))  # row s: system s
x = rx.pad_positions([xa, xb, xc], spec.n_atoms)                   # (3, n_atoms, 3), zero-padded

e, f = rx.make_energy_and_force_fn(spec)(tables, x)  # (3,), (3, n_atoms, 3)
```

Each system is padded with **ghost atoms**: massless, with zero coefficients in every term, and moved by every entry point to a line 100 nm from the molecule (`rx.place_ghosts`), so they contribute exactly nothing. Pass positions zero-padded (`pad_positions`); you never need to place ghosts yourself. Each row's real atom count is in its tables.

!> Every row costs as much as one of the largest system (O(n_atoms²) pair terms). Batch systems of similar size.

### Rows to systems

By default row `i` is system `i`. To evaluate several conformations per system, map rows to systems with `system_index` (a host integer array, fixed when the function is built):

```python
energy = rx.make_energy_fn(spec, system_index=np.array([0, 0, 1, 2, 2]))
e = energy(tables, x5)  # (5,)
```

### MD and REMD

MD and REMD runs map to systems with `system_of_run` (default: run `k` simulates system `k`). Each run of a REMD batch can have its own number of replicas and its own ladder:

```python
remd = rx.make_remd(spec, n_states=[8, 6, 8], timestep_fs=4.0, n_steps=125_000, steps_per_swap=125)
starts = [np.repeat(x[None], n, axis=0) for x, n in zip((xa, xb, xc), (8, 6, 8))]
ladders = [rx.geometric_temps(300.0, 450.0, n) for n in (8, 6, 8)]
keys = np.stack([rx.run_key(0, name) for name in names])
state = remd.init(tables, starts, ladders, keys)
state, records = remd.run(tables, state)

layout = remd.layout_for(tables)  # layout.slices[k]: run k's replicas on the flat replica axis
```

Replicas of all runs sit on one flat axis (run after run); `records["accepted"]` / `["proposed"]` are lists, one entry per run.

> Runs are grouped by system during propagation, and groups with fewer replicas are filled with throwaway copies. A batch costs about `n_systems × max(n_states)` replicas of the largest system, so batch runs of similar size **and** similar `n_states`.

### Mixing force fields

Systems share a spec only when their force field's global constants match. GB99dms and ff14SBonlysc/GBn2 differ only in per-atom and per-term parameters, so they can share a batch; ff14SB/OBC1 cannot be mixed with either (no salt, no neck correction):

```python
rx.make_spec([rx.table_parts(p_gb99dms), rx.table_parts(p_ff14sbonlysc)])  # fine
rx.make_spec([rx.table_parts(p_gb99dms), rx.table_parts(p_obc1)])          # ValueError
```

---

## Mixed Systems at Runtime

When the systems change from call to call, for example a data loader that draws a new batch of systems per sample, fix the spec's sizes up front from the whole dataset. Then build new tables per batch, and reuse the same compiled functions:

```python
dataset = [rx.table_parts(p) for p in all_params]                # once (cacheable)
sizes = rx.system_sizes(dataset)                                 # elementwise max over the dataset
spec = rx.make_spec(dataset[:1], sizes=sizes, com=True)          # once
energy_and_force = rx.make_energy_and_force_fn(spec)             # compiled once

for batch in loader:                                             # e.g. 64 systems per batch
    tables = rx.pair_tables(spec, rx.make_atom_tables(spec, [dataset[i] for i in batch]))
    x = rx.pad_positions([positions[i] for i in batch], spec.n_atoms)
    e, f = energy_and_force(tables, x)                           # no retrace
```

- `system_sizes` gives every padded size the tables need (atoms, terms, exclusions, constraints, and the Pallas bonded kernel's slot sizes), so any system of the dataset fits a spec made with `sizes=system_sizes(dataset)`, whichever kernels it uses. `sizes` is the one way to set a floor: `sizes={"n_atoms": 128}` pads to at least 128 atoms.
- `com=True` gives the spec COM restraint tables even if the systems passed to `make_spec` have none. Systems without a restraint get an inert one (k = 0).
- Keep the **number of systems per batch** fixed: the leading axis is a shape, and a new shape is a new trace.

!> `make_atom_tables` raises a `ValueError` for a system that does not fit the spec's sizes, has a COM restraint or constraints the spec has no tables for, or uses another force field. Fix the sizes from the whole dataset, not from the first batch.

### Composing systems from chains

A dataset of dimers (or of any multi-chain systems) does not need one `SystemParams` per combination. Build each chain once, then join chains per sample with `join_table_parts`:

```python
chains = {name: rx.table_parts(p) for name, p in chain_params.items()}  # once per chain (cacheable)

def system(a, b):
    return rx.join_table_parts([chains[a], chains[b]], com_r0_nm=2.5, com_k=1000.0)

sizes = rx.system_sizes([system(a, b) for a, b in all_pairs])  # once
spec = rx.make_spec([system(*all_pairs[0])], sizes=sizes)
```

`join_table_parts` concatenates the chains' arrays and offsets their atom indices; nothing crosses chains (no bonded term, exclusion or constraint). With two chains and a finite `com_r0_nm` it adds the flat-bottom COM restraint between them; `com=` takes an explicit one. The joined tables are identical, bit for bit, to those of the same system built whole (`checks/test_compose.py`).

To build one chain's `SystemParams`, split a PDB with `app.Modeller` and use `rx.create_system`, which builds the System of a topology without `build_system`'s whole-structure check:

```python
from openmm import app, unit

pdb = app.PDBFile("dimer.pdb")
modeller = app.Modeller(pdb.topology, pdb.positions)
modeller.delete([c for i, c in enumerate(pdb.topology.chains()) if i != keep])
x_chain = modeller.getPositions().value_in_unit(unit.nanometer)
system = rx.create_system(modeller.topology, x_chain, "gb99dms", hydrogen_mass=3.0)
chain_params = rx.SystemParams.from_openmm(system, modeller.topology)  # topology: element masses for the COM
```

?> The COM restraint `join_table_parts` adds is weighted by the chains' OpenMM element masses, exactly as `build_system(com_restraint=True)` weights it: a dimer joined from its chains gets the same restraint, bit for bit, with or without HMR (`checks/test_compose.py`). The chains must therefore carry element masses: build them with their topology.

### In a data loader

`make_atom_tables` is plain numpy and never starts a JAX backend, so it is safe to call in data-loader worker processes:

```python
# worker: per sample, numpy only
rows = rx.make_atom_tables(spec, [system(a, b) for a, b in sample_pairs])

# main process: once per batch, on the device
tables = rx.pair_tables(spec, rows)
```

`TableParts` pickle, so a chain cache can live on disk. Key the cache on `rx.TABLE_PARTS_VERSION`, which changes whenever the parts format does.

?> `pair_tables` forms dense (n_atoms, n_atoms) pair matrices per system on the device. It is jitted against the spec, so it compiles once too. Form the tables once per batch and reuse them for every call on that batch.

### MD and REMD at runtime

The MD / REMD builders follow the same rule: build once for the spec, then `init` and `run` on each new set of tables. The layout (number of runs, `n_states` per run, `system_of_run`) is static, so keep it the same across batches:

```python
md = rx.make_md(spec, timestep_fs=4.0, n_steps=2_500)  # compiled once

for batch in loader:
    tables = rx.pair_tables(spec, rx.make_atom_tables(spec, batch.systems))
    state = md.init(tables, batch.positions, 300.0, batch.keys)  # positions per run, unpadded
    state, _ = md.run(tables, state)
```

Ladders and temperatures are arguments in both, so they may change per batch.

---

## Precision and Kernels

`make_spec` fixes the precision and which implementation each term uses:

```python
spec = rx.make_spec(
    systems,
    dtype="mixed",              # "mixed" (default), "float64" or "float32"
    pair_mode="pallas",         # "dense" (XLA, default), "unique" (XLA) or "pallas" (GPU)
    bonded="pallas",            # "xla" (default) or "pallas" (GPU)
    constraint_kernel="float32",  # None (XLA sweeps, default), "float32" or "float64" (Pallas, GPU)
)
```

| `dtype` | Force terms | Noise | State (x, v, constraints) and energy sums |
|---|---|---|---|
| `float32` | float32 | float32 | float32 |
| `mixed` | float32 | float32 | float64 |
| `float64` | float64 | float64 | float64 |

`"mixed"` matches OpenMM CUDA `Precision=mixed`. The Pallas kernels compute in float32 and agree with the XLA paths to float32 rounding; on an L40S, Pallas pairs + bonded ran 1.36-1.55x faster per step than dense XLA (8-mer to tetramer batches). The production configuration is `mixed` with all three Pallas kernels.

> `"unique"` gives the same result as `"dense"` but was about 2x slower on an L40S: the gathers cost more than the halved arithmetic saves.

The integrator settings belong to `make_md` / `make_remd`: `friction` (1/ps, default 1.0), `remove_com_motion`, `constraint_sweeps` (None to iterate to `constraint_tolerance`) and the timestep tiers.

---

## State and Records

The state is a `NamedTuple` of arrays (`rx.MDState`, `rx.REMDState`) and a value: `run` returns a new one and leaves its argument unchanged. Positions and velocities are padded, in replica order (run after run). To change temperatures between calls without recompiling:

```python
state = state._replace(temperatures=new_temperatures)
```

One `run` call is one jitted loop on the device. Frames are stored into a float32 buffer allocated before the loop and copied to the host when the call ends, so the device memory a call needs grows with `n_steps / steps_per_frame`.

| Key | MD | REMD |
|---|---|---|
| `positions`, `velocities` | (n_frames, n_runs, n_atoms, 3) | (n_frames, n_replicas, n_atoms, 3), replica order |
| `potential` | (n_frames, n_runs) kJ/mol | (n_iterations, n_replicas) kJ/mol |
| `iterations` | — | (n_iterations,) the iteration of each row of `states` and `potential` |
| `states` | — | (n_iterations, n_replicas) rung held by each replica |
| `accepted`, `proposed` | — | per run (n_iterations, n_states_k - 1) neighbour swaps |
| `frame_iterations` | (n_frames,) | (n_frames,) |
| `nan_events` | (n_events, 6) | (n_events, 6): phase, counter, run, replica, state, attempt |

Frames are present only with `steps_per_frame`, `velocities` only with `record_velocities` (the default), and a warmup call records only `nan_events`. In MD an iteration is a frame.

`remd.demultiplex(records)` sorts the frames by rung, per run: a list of `(positions, velocities)`, each (n_frames, n_states_k, n_atoms, 3), with `velocities` `None` when they were not recorded.

### Mistakes

The public entry points check their arguments and raise `ValueError` naming what was expected: an unknown `dtype` or kernel, positions that are not padded to the spec, keys that are not (n_runs, 2), step counts that do not divide, temperatures that repeat within a run.

### Failures

A replica whose propagation returns NaN is propagated again with the next attempt's noise. If it is still NaN after `n_restart_attempts` (default 4) retries, `run` raises `rx.SimulationNaNError`. A replica that comes back finite but violates its constraints by more than `max_constraint_violation` (default 1e-2, relative) raises `rx.SimulationBlowUpError` at once, with no retry. Either way nothing of the call is kept, and the state you passed in is still valid.
