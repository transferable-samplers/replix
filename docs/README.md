# Replix

A JAX library built for **high-throughput, massively parallel replica-exchange molecular dynamics**.

Replix is an implicit-solvent peptide simulation engine, written to generate large REMD datasets: thousands of small systems, each with tens of replicas. Replix runs many systems of different sizes in one batch, with everything kept on the device. Its force terms reproduce GB99dms, ff14SBonlysc + GBn2 and ff14SB + OBC1, and its integrator follows OpenMM's `LangevinMiddleIntegrator`.

This flexibility also lets Replix serve batched energy and force evaluations in training pipelines!

?> For how systems, tables, kernels and the simulation loops fit together, and the reasons behind the boundaries between them, see [Design](design.md)!

## Quickstart

```bash
# Clone repo
git clone https://github.com/transferable-samplers/replix.git
cd replix

# Create and activate a virtual environment
uv venv .venv --python=3.12
source .venv/bin/activate

# Install in editable mode, pinned to the validated versions
uv pip install -e '.[cuda12,dev]' -c constraints.txt
```

Then build your first system and run REMD!

```python
import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import replix as rx

# Build a system from a PDB (run from the repository root), with heavy hydrogens for 4 fs steps
params, topology, x0 = rx.SystemParams.from_pdb("examples/Ace-Ala-Nme.pdb", "gb99dms", hydrogen_mass=3.0)
systems = [rx.table_parts(params)]

# Minimize it in float64, holding the constrained bonds
spec64 = rx.make_spec(systems, "float64")
tables64 = rx.pair_tables(spec64, rx.make_atom_tables(spec64, systems))
(x_min,) = rx.minimize_with_constraints(rx.make_energy_and_force_fn(spec64), tables64, [params], [x0])

# Run REMD: 6 replicas on a 300-450 K ladder, a swap attempt every 125 steps
spec = rx.make_spec(systems)
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))
ladder = rx.geometric_temps(300.0, 450.0, 6)
remd = rx.make_remd(spec, n_states=6, timestep_fs=4.0, n_steps=25_000, steps_per_swap=125, steps_per_frame=250)

starts = np.repeat(x_min[None], 6, axis=0)  # every replica from the minimized structure
state = remd.init(tables, [starts], [ladder], rx.run_key(0, "Ace-Ala-Nme")[None])
state, records = remd.run(tables, state)  # 100 ps: 200 swap attempts, 100 frames

((positions, velocities),) = remd.demultiplex(records)  # frames by rung: (100, 6, n_atoms, 3) nm
print(records["accepted"][0].sum(0) / records["proposed"][0].sum(0))  # swap rate of each neighbouring pair
```

`positions[:, 0]` is the 300 K trajectory, padded to `spec.n_atoms` atoms of which the first `params.n_atoms` are real. The run takes about a minute on a CPU, and `state` carries on from where it stopped: another `remd.run(tables, state)` extends it.

Or evaluate energies and forces for a batch of different systems in one call:

```python
import jax

jax.config.update("jax_enable_x64", True)

import replix as rx

# Two different systems in one batch: a capped alanine (22 atoms) and an Ace-Ala + Ace-Asp pair (36 atoms)
params_a, _, xa = rx.SystemParams.from_pdb("examples/Ace-Ala-Nme.pdb", "gb99dms")
params_b, _, xb = rx.SystemParams.from_pdb("examples/Ace-Ala_Ace-Asp.pdb", "gb99dms")
systems = [rx.table_parts(params_a), rx.table_parts(params_b)]

spec = rx.make_spec(systems)  # padded to the larger system
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))  # row s: system s
x = rx.pad_positions([xa, xb], spec.n_atoms)  # (2, n_atoms, 3) nm, zero-padded

energy_and_force = rx.make_energy_and_force_fn(spec)
e, f = energy_and_force(tables, x)  # (2,) kJ/mol, (2, n_atoms, 3) kJ/mol/nm
```

The smaller system is padded with ghost atoms that contribute nothing. A new batch that fits the same spec reuses the compiled function, so a training loop compiles it once (see [Mixed Systems](mixed-systems.md)).

`jax` and `numpy` are pinned in `pyproject.toml`, and `constraints.txt` pins everything they pull in: the Pallas kernels follow `jax.experimental.pallas`, which changes between JAX releases, so other versions are untested. `openmm` is an extra (`pip install -e '.[openmm]'`, included in `dev`), only needed to build systems: a saved system loads and runs without it.

> On a machine without a GPU, leave out `cuda12`: the XLA kernels (the default) run on the CPU.

For building systems, energies and forces, see [Usage](usage.md). For MD, annealing and the REMD options, see [MD and REMD](simulation.md). For batches of different systems, at compile time and at runtime, see [Mixed Systems](mixed-systems.md). For the pipeline that generates the datasets, see [Production](production.md). For development setup and the checks, see [Contributing](contributing.md).

## Features

- **Batched** — every function takes a batch of systems of different sizes, padded with non-interacting ghost atoms, and `vmap`s over it.
- **Functional** — builders fix what is static (padded sizes, force-field constants, precision, kernels, timesteps) and return pure functions of arrays (tables, positions, temperatures, keys). A new set of systems that fits the same spec reuses the compiled functions.
- **On the device** — one MD / REMD call is one jitted loop: propagation, swaps, NaN retries and frame recording all stay on the GPU until the call ends.
- **Fast paths** — fused Pallas kernels for the pair terms, the bonded terms and the SHAKE / RATTLE constraint solve, alongside XLA references.
- **Reproducible** — counter-based random streams, so a run is fixed by its root key whatever else shares its batch, and resumes exactly.

## Force Fields

Three force fields are supported, all implicit-solvent.

| Name | Protein | Solvent | Salt (kappa) |
|---|---|---|---|
| `gb99dms` | GB99dms ([Greener, 2024](https://github.com/greener-group/GB99dms)) | GBNeck2 (in GB99dms) | 0.7 / nm |
| `ff14sbonlysc` | ff14SBonlysc | GBn2 (`implicit/gbn2.xml`) | 0.7 / nm |
| `ff14sb-obc1` | ff14SB (`amber14-all.xml`) | OBC1 (`implicit/obc1.xml`) | none |

All three are built with `CutoffNonPeriodic` at 2 nm. By default `rx.build_system` adds flat-bottom chirality restraints (every C-alpha, Thr / Ile C-beta) and trans omega restraints (every non-X-Pro peptide bond).

## Acknowledgements

Replix builds on [OpenMM](https://openmm.org): systems are built with it, its integrator and force terms are what Replix reproduces, and its Reference platform is what Replix's energies and forces are checked against. Its REMD follows the conventions of [openmmtools](https://github.com/choderalab/openmmtools), and OpenMM / openmmtools REMD runs are what Replix's dynamics are compared with. The GB99dms force field is by Joe Greener ([GB99dms](https://github.com/greener-group/GB99dms), Greener, 2024), and its files are distributed here under their MIT licence.

## License

This repository is licensed under the Apache License 2.0 (see [LICENSE](https://github.com/transferable-samplers/replix/blob/main/LICENSE)).

The GB99dms and ff14SBonlysc force-field files under `src/replix/system/forcefields/` are third-party and MIT licensed (see the licence files alongside them).
