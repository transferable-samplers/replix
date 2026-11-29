# Replix

So you want hundreds of thousands of replica-exchange simulations of peptides? You're in the right place!

A JAX library for **energies, forces, MD and replica-exchange MD of one or more molecular systems, batched on a GPU**, with OpenMM-checked force fields, fused Pallas kernels and exact resumes built in!

Replix is an implicit-solvent peptide simulation engine, written to generate large REMD datasets: thousands of small systems, each with tens of replicas. OpenMM runs one small system per GPU context, leaving most of the device idle. Replix instead runs many systems of different sizes in one batch, with everything kept on the device. Its force terms reproduce OpenMM's (GB99dms, ff14SBonlysc + GBn2, ff14SB + OBC1) and its integrator follows OpenMM's `LangevinMiddleIntegrator`, both checked against OpenMM.

For further documentation, see the [docs](https://transferable-samplers.github.io/replix/#/)!

## Install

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

Then build your first system and run REMD with the [Quickstart](https://transferable-samplers.github.io/replix/#/?id=quickstart)!

> `openmm` is an extra (`pip install -e '.[openmm]'`, included in `dev`), only needed to build systems: a saved system loads and runs without it.

For building systems, energies and forces, see [Usage](https://transferable-samplers.github.io/replix/#/usage). For MD, annealing and the REMD options, see [MD and REMD](https://transferable-samplers.github.io/replix/#/simulation). For batches of different systems, at compile time and at runtime, see [Mixed Systems](https://transferable-samplers.github.io/replix/#/mixed-systems). For the pipeline that generates the datasets, see [Production](https://transferable-samplers.github.io/replix/#/production). For how the parts fit together, see [Design](https://transferable-samplers.github.io/replix/#/design). For development setup and the checks, see [Contributing](https://transferable-samplers.github.io/replix/#/contributing).

## License

This repository is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).

The GB99dms and ff14SBonlysc force-field files under `src/replix/system/forcefields/` are third-party and MIT licensed (see the licence files alongside them).
