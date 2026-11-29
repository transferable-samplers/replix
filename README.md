# Replix

Energies, forces, MD and replica-exchange MD of **one or more molecular systems, batched on a GPU** with JAX.

Replix is an implicit-solvent peptide simulation engine, written to generate large REMD datasets. Its force terms reproduce OpenMM's (GB99dms, ff14SBonlysc + GBn2, ff14SB + OBC1) and its integrator follows OpenMM's `LangevinMiddleIntegrator`.

## Install

```bash
git clone https://github.com/transferable-samplers/replix.git
cd replix

# A virtual environment with Replix in editable mode, pinned to the validated versions
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[cuda12,dev]" -c constraints.txt
```

`openmm` is an extra (`pip install -e ".[openmm]"`, included in `dev`): it is only needed to build systems, and a saved system loads and runs without it.

## Documentation

The [docs](docs/README.md) start with a quickstart on the PDBs in `examples/`, then cover the [API](docs/usage.md), the [design](docs/design.md), the [production pipeline](docs/production.md) and [contributing](docs/contributing.md).

## License

Replix is released under the Apache License 2.0 (see `LICENSE`).

The GB99dms and ff14SBonlysc force-field files under `src/replix/system/forcefields/` are third-party and MIT licensed (see the licence files alongside them).
