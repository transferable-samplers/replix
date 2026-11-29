# Mixed Systems

Every function takes a batch of systems. This page covers the two cases beyond one system: a batch of different systems fixed **at compile time**, and a new batch of systems per call, **at runtime**. All three cases use the same functions; they differ only in how the spec and the tables are made:

| | One system | Mixed at compile time | Mixed at runtime |
|---|---|---|---|
| The systems are known | when the functions are built | when the functions are built | per call (e.g. per data-loader batch) |
| The spec is padded to | the system | the largest of the systems: `make_spec(systems)` | the largest of the dataset: `make_spec(..., sizes=system_sizes(dataset))` |
| The tables are made | once | once | per batch, for the same spec |
| Row `i` of the positions is | conformation `i` of the system | system `i`, or `system_index[i]` | system `i` of the batch |
| MD / REMD run `k` simulates | the system | system `k`, or `system_of_run[k]`, with its own `n_states` | system `k` of the batch, in the same layout for every batch |
| Compiled | once | once | once, with a fixed number of systems per batch |

For one system, see [Usage](usage.md) and [MD and REMD](simulation.md).

## At Compile Time

When the batch of systems is fixed and known up front, pass them all to `make_spec`. The spec pads to the largest system:

```python
systems = [rx.table_parts(p) for p in (params_a, params_b, params_c)]
spec = rx.make_spec(systems)
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))  # row s: system s
x = rx.pad_positions([xa, xb, xc], spec.n_atoms)                   # (3, n_atoms, 3), zero-padded

e, f = rx.make_energy_and_force_fn(spec)(tables, x)  # (3,), (3, n_atoms, 3)
```

Each system is padded with **ghost atoms**: massless, with zero coefficients in every term, and moved by every entry point to a line 100 nm from the molecule (`rx.place_ghosts`), so they contribute exactly nothing. Pass positions zero-padded (`pad_positions`); you never need to place ghosts yourself. Each row's real atom count is in its tables.

> Every row costs as much as one of the largest system (`O(n_atoms²)` pair terms). Batch systems of similar size.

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

## At Runtime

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

> `make_atom_tables` raises a `ValueError` for a system that does not fit the spec's sizes, has a COM restraint or constraints the spec has no tables for, or uses another force field. Fix the sizes from the whole dataset, not from the first batch.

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

> The COM restraint `join_table_parts` adds is weighted by the chains' OpenMM element masses, exactly as `build_system(com_restraint=True)` weights it: a dimer joined from its chains gets the same restraint, bit for bit, with or without HMR (`checks/test_compose.py`). The chains must therefore carry element masses: build them with their topology (see [Masses](usage.md#masses)).

### In a data loader

`make_atom_tables` is plain numpy and never starts a JAX backend, so it is safe to call in data-loader worker processes:

```python
# worker: per sample, numpy only
rows = rx.make_atom_tables(spec, [system(a, b) for a, b in sample_pairs])

# main process: once per batch, on the device
tables = rx.pair_tables(spec, rows)
```

`TableParts` pickle, so a chain cache can live on disk. Key the cache on `rx.TABLE_PARTS_VERSION`, which changes whenever the parts format does.

?> `pair_tables` forms dense `(n_atoms, n_atoms)` pair matrices per system on the device. It is jitted against the spec, so it compiles once too. Form the tables once per batch and reuse them for every call on that batch.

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
