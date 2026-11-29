# Replix

Energies, forces, MD and replica-exchange MD of **one or more molecular systems, batched on a GPU** with JAX.

Replix is an implicit-solvent peptide simulation engine, written to generate large REMD datasets: thousands of small systems, each with tens of replicas, as fast as one GPU allows. Its force terms reproduce OpenMM's (GB99dms, ff14SBonlysc + GBn2, ff14SB + OBC1) and its integrator follows OpenMM's `LangevinMiddleIntegrator`, both checked against OpenMM.

?> Replix serves two kinds of user. **External callers** use the functional `rx.` API to get energies, forces, MD or REMD of their own systems (e.g. inside a data loader or a sampler), see [Usage](usage.md). **The production pipeline** (`python -m replix.run_simulation`) is one such caller, see [Production](production.md). How the pieces fit together is covered in [Design](design.md).

## Quickstart

```bash
# Clone repo
git clone https://github.com/transferable-samplers/replix.git
cd replix

# Create a virtual environment and install in editable mode, pinned to the validated versions
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[cuda12,dev]" -c constraints.txt
```

Then compute your first energies and forces, on a PDB shipped in `examples/` (run from the repository root):

```python
import jax

jax.config.update("jax_enable_x64", True)

import replix as rx

params, topology, x0 = rx.SystemParams.from_pdb("examples/Ace-Ala-Nme.pdb", "gb99dms")
systems = [rx.table_parts(params)]
spec = rx.make_spec(systems)
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))

energy_and_force = rx.make_energy_and_force_fn(spec)
energies, forces = energy_and_force(tables, rx.pad_positions([x0], spec.n_atoms))
print(energies)  # (1,) kJ/mol; forces: (1, n_atoms, 3) kJ/mol/nm
```

> `jax` and `numpy` are pinned in `pyproject.toml`, and `constraints.txt` pins everything they pull in. The Pallas kernels follow `jax.experimental.pallas`, which changes between JAX releases, so other versions are untested.
> `openmm` is an extra (`pip install -e ".[openmm]"`, included in `dev`). It is only needed to build systems: a saved system loads and runs without it.
> On a machine without a GPU, leave out `cuda12`: the XLA kernels (the default) run on the CPU.

For the full API, including mixed batches of systems at compile time and at runtime, see [Usage](usage.md). For development setup and the checks, see [Contributing](contributing.md).

## Features

- **Batched**: every function takes a batch of systems of different sizes, padded with non-interacting ghost atoms, and `vmap`s over it.
- **Functional**: builders fix what is static (padded sizes, force-field constants, precision, kernels, timesteps) and return pure functions of arrays (tables, positions, temperatures, keys). A new set of systems that fits the same spec reuses the compiled functions.
- **On the device**: one MD / REMD call is one jitted loop: propagation, swaps, NaN retries and frame recording all stay on the GPU until the call ends.
- **Fast paths**: fused Pallas kernels for the pair terms, the bonded terms and the SHAKE / RATTLE constraint solve, alongside XLA references.
- **Reproducible**: counter-based random streams, so a run is fixed by its root key whatever else shares its batch, and resumes exactly.

## Force Fields

| Name | Protein | Solvent | Salt (kappa) |
|---|---|---|---|
| `gb99dms` | GB99dms ([Greener, 2024](https://github.com/greener-group/GB99dms)) | GBNeck2 (in GB99dms) | 0.7 / nm |
| `ff14sbonlysc` | ff14SBonlysc | GBn2 (`implicit/gbn2.xml`) | 0.7 / nm |
| `ff14sb-obc1` | ff14SB (`amber14-all.xml`) | OBC1 (`implicit/obc1.xml`) | none |

All three are built with `CutoffNonPeriodic` at 2 nm. By default `rx.build_system` adds flat-bottom chirality restraints (every C-alpha, Thr / Ile C-beta) and trans omega restraints (every non-X-Pro peptide bond).

## License

Replix is released under the Apache License 2.0.

The GB99dms and ff14SBonlysc force-field files under `src/replix/system/forcefields/` are third-party, MIT licensed (see the licence files alongside them).
