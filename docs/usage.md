# Usage

> If you haven't already, follow the [Quickstart](README.md#quickstart) to install replix.

This page covers the functional `rx.` API, for callers who want energies, forces, MD or REMD of their own systems. It's organised by how many systems you have and when you know them:

1. [**Single systems**](#single-systems): one system, any number of conformations or replicas of it.
2. [**Mixed systems at compile time**](#mixed-systems-at-compile-time): a fixed batch of different systems, known when the functions are built.
3. [**Mixed systems at runtime**](#mixed-systems-at-runtime): a new batch of systems per call (e.g. per data-loader sample), all served by functions compiled once.

All three use the same functions; they differ only in how the spec and the tables are made.

!> replix needs float64 for the `"mixed"` and `"float64"` precisions and for every MD / REMD run (the swap criterion uses float64 potentials). Enable it before anything else: `jax.config.update("jax_enable_x64", True)`.

## Overview

Every call goes through the same four objects:

```python
import replix as rx

params, topology, x0 = rx.SystemParams.from_pdb("system.pdb", "gb99dms")  # 1. a system: plain numpy arrays
systems = [rx.table_parts(params)]                                         # 2. the table builder's form of it
spec = rx.make_spec(systems, "mixed")                                      # 3. static: padded sizes, kernels, precision
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))          # 4. dynamic: which systems, on the device

energy = rx.make_energy_fn(spec)  # built from the spec ...
e = energy(tables, x)             # ... called on the tables
```

- `SystemParams` — everything replix knows about one system (force-field parameters, restraints, masses, distance constraints), with no OpenMM object behind it.
- `TableParts` — a system (or one chain of one) taken apart into its force field's constants and its own unpadded arrays. This is the slow step (torsion grouping), and is cacheable.
- `BatchSpec` — everything static and hashable: the padded sizes, the force field's global constants, the precision and which kernel each term uses. Builders take a spec and compile against it.
- tables — a pytree of arrays with a leading system axis, every system padded to the spec. `make_atom_tables` builds them in numpy on the host; `pair_tables` moves them to the device and forms the nonbonded pair matrices. The functions only accept tables that have been through `pair_tables`.

?> The split between spec and tables is the key design decision. Anything compiled for a spec serves **any** tables made for it, so a different set of systems costs no recompilation as long as it fits the padded sizes. See [Design](design.md#tables) for details.

---

## Building Systems

`SystemParams.from_pdb` builds the OpenMM `System` with `rx.build_system` and extracts it:

```python
params, topology, x0 = rx.SystemParams.from_pdb(
    "system.pdb",
    "gb99dms",            # or "ff14sbonlysc", "ff14sb-obc1"
    constraints="HBonds",  # default; None, "AllBonds" or "HAngles"
    hydrogen_mass=3.0,     # hydrogen mass repartitioning (daltons), e.g. for 4 fs steps
    com_restraint=True,    # two-chain systems: flat-bottom COM restraint (no-op for one chain)
)
```

`build_system` first validates the starting structure (all-L, all-trans omega) and adds the chirality and omega restraints by default (`chirality_restraint=False` / `omega_restraint=False` turn them off). Positions come back in nm.

If you already have an OpenMM `System` (GB99dms, ff14SBonlysc/GBn2 or ff14SB/OBC1), extract it directly, with its topology:

```python
params = rx.SystemParams.from_openmm(system, topology)
```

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
spec = rx.make_spec(systems, "mixed")
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))
x = rx.pad_positions([x0], spec.n_atoms)  # (1, n_atoms, 3)

energy = rx.make_energy_fn(spec)
force = rx.make_force_fn(spec)
e = energy(tables, x)     # (1,) kJ/mol
e, f = force(tables, x)   # forces (1, n_atoms, 3) kJ/mol/nm
```

`spec.n_atoms` is the system's atom count rounded up to a multiple of `rx.ATOM_MULTIPLE` (4), which ran 1.2-1.35x faster on an L40S. Pass `atom_multiple=1` to `make_spec` to switch this off. Padding atoms carry zero force.

?> `make_force_fn` computes the gradient analytically alongside the energy. Use it for forces rather than differentiating `make_energy_fn`.

The tables can also be bound when the function is built:

```python
force = rx.make_force_fn(spec, tables)
e, f = force(x)
```

### Many conformations

With tables of a single system, every row of the positions is another conformation of it:

```python
xs = rx.pad_positions([x_a, x_b, x_c], spec.n_atoms)  # (3, n_atoms, 3)
e = energy(tables, xs)                                # (3,)
```

### Minimization

`rx.make_energy` gives the unpadded energy and gradient of one system (the same force path, restraints included), for use with a minimizer. For an `HBonds` system use `minimize_with_constraints`, which holds the constrained bonds with a stiff penalty during L-BFGS and projects onto them afterwards:

```python
energy_and_grad = rx.make_energy(rx.table_parts(params), "float64")
pairs, distances = params.constraints
x_min = rx.minimize_with_constraints(x0, energy_and_grad, pairs, distances, 1.0 / params.masses)
```

!> MD and REMD have no minimizer of their own. Start them from minimized structures that satisfy the distance constraints: a raw tleap structure blows up on the first iteration.

### MD

`make_md` advances independent Langevin MD runs together, `n_steps` integration steps per `run` call:

```python
md = rx.make_md(spec, timestep_fs=4.0, n_steps=250_000, steps_per_frame=250)
state = md.init(tables, [x_min], 300.0, rx.run_key(0, "my-system")[None])  # velocities: Maxwell-Boltzmann
state, records = md.run(tables, state)                                   # 1000 frames
```

- `init(tables, positions, temperatures, keys, velocities=None)` — positions per run (unpadded) or one padded array (n_runs, n_atoms, 3); temperatures a scalar or one per run; keys one root key per run, shape (n_runs, 2).
- `run(tables, state[, n_steps])` — returns a new state and the records. A different `n_steps` is used for that call only (compiled once per distinct value).
- `warmup(tables, state[, n_steps])` — the same on separate random streams, recording nothing.

For several runs of one system (e.g. different seeds), pass one structure per run; all runs read the single system's tables.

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
state, _ = remd.warmup(tables, state, 12_500)                # optional: nothing recorded
state, records = remd.run(tables, state)                     # 1000 swap attempts, 500 frames

per_run = remd.demultiplex(records, first_iteration=1)       # per run (positions, velocities) by rung
ladders, rung_of_replica = remd.rungs(state)
```

Each replica's starting temperature is given per run; a run's ladder is the sorted temperatures of its replicas, so the usual start is the ladder in rung order. Temperatures are arguments, not compile-time constants: a new ladder of the same length reuses the compiled loop.

?> Pass keys as (n_runs, 2). A single (2,) key is also accepted but is folded with the run index, so it gives different streams from passing that key for run 0.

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
spec = rx.make_spec(systems, "mixed")
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))  # row s: system s
x = rx.pad_positions([xa, xb, xc], spec.n_atoms)                   # (3, n_atoms, 3), zero-padded

e, f = rx.make_force_fn(spec)(tables, x)  # (3,), (3, n_atoms, 3)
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

layout, _ = remd.layout_for(tables)  # layout.slices[k]: run k's replicas on the flat replica axis
```

Replicas of all runs sit on one flat axis (run after run); `records["accepted"]` / `["proposed"]` are lists, one entry per run.

> Runs are grouped by system during propagation, and groups with fewer replicas are filled with throwaway copies. A batch costs about `n_systems × max(n_states)` replicas of the largest system, so batch runs of similar size **and** similar `n_states`.

### Mixing force fields

Systems share a spec only when their force field's global constants match. GB99dms and ff14SBonlysc/GBn2 differ only in per-atom and per-term parameters, so they can share a batch; ff14SB/OBC1 cannot be mixed with either (no salt, no neck correction):

```python
rx.make_spec([rx.table_parts(p_gb99dms), rx.table_parts(p_ff14sbonlysc)], "mixed")  # fine
rx.make_spec([rx.table_parts(p_gb99dms), rx.table_parts(p_obc1)], "mixed")          # ValueError
```

---

## Mixed Systems at Runtime

When the systems change from call to call, for example a data loader that draws a new batch of systems per sample, fix the spec's sizes up front from the whole dataset. Then build new tables per batch, and reuse the same compiled functions:

```python
dataset = [rx.table_parts(p) for p in all_params]                # once (cacheable)
sizes = rx.system_sizes(dataset)                                 # elementwise max over the dataset
spec = rx.make_spec(dataset[:1], "mixed", sizes=sizes, com=True)  # once
force = rx.make_force_fn(spec)                                   # compiled once

for batch in loader:                                             # e.g. 64 systems per batch
    tables = rx.pair_tables(spec, rx.make_atom_tables(spec, [dataset[i] for i in batch]))
    x = rx.pad_positions([positions[i] for i in batch], spec.n_atoms)
    e, f = force(tables, x)                                      # no retrace
```

- `system_sizes` gives every padded size the tables need (atoms, terms, exclusions, constraints, and the Pallas bonded kernel's slot sizes), so any system of the dataset fits a spec made with `sizes=system_sizes(dataset)`, whichever kernels it uses.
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
spec = rx.make_spec([system(*all_pairs[0])], "mixed", sizes=sizes)
```

`join_table_parts` concatenates the chains' arrays and offsets their atom indices; nothing crosses chains (no bonded term, exclusion or constraint). With two chains and a finite `com_r0_nm` it adds the flat-bottom COM restraint between them; `com=` takes an explicit one. The joined tables are identical, bit for bit, to those of the same system built whole (`checks/test_compose.py`).

To build one chain's `SystemParams`, split a PDB with `app.Modeller` and use `rx.create_system`, which is `build_system` without the whole-structure check:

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
    dtype="mixed",              # "float32", "mixed" or "float64"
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

The integrator settings belong to `make_md` / `make_remd` (and `rx.make_propagator`, the bare integrator both are built on): `friction` (1/ps, default 1.0), `remove_com_motion`, `constraint_sweeps` (None to iterate to `constraint_tolerance`) and the timestep tiers.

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
| `states` | — | (n_iterations, n_replicas) rung held by each replica |
| `accepted`, `proposed` | — | per run (n_iterations, n_states_k - 1) neighbour swaps |
| `frame_iterations` | — | (n_frames,) |
| `nan_events` | (n_events, 6) | (n_events, 6): phase, counter, run, replica, state, attempt |

`remd.demultiplex(records, first_iteration)` sorts the frames by rung, per run; `first_iteration` is the state's `iteration` before the call, plus one.

### Failures

A replica whose propagation returns NaN is propagated again with the next attempt's noise. If it is still NaN after `n_restart_attempts` (default 4) retries, `run` raises `rx.SimulationNaNError`. A replica that comes back finite but violates its constraints by more than `max_constraint_violation` (default 1e-2, relative) raises `rx.SimulationBlowUpError` at once, with no retry. Either way nothing of the call is kept, and the state you passed in is still valid.
