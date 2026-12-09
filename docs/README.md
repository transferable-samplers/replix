# Replix

A JAX library for high-throughput, massively parallel replica-exchange molecular dynamics.

> Replix and these docs are still in development: the API may change, and the pages here are brief for now.

Replix is an implicit-solvent peptide simulation engine, written to generate large REMD datasets: thousands of small systems, each with tens of replicas. It runs many systems of different sizes in one batch, with everything kept on the device, and can also serve batched energy and force evaluations in training pipelines. Its force terms reproduce GB99dms, ff14SBonlysc + GBn2 and ff14SB + OBC1, and its integrator follows OpenMM's `LangevinMiddleIntegrator`.

## Install

```bash
git clone https://github.com/transferable-samplers/replix.git
cd replix
uv venv .venv --python=3.12
source .venv/bin/activate
uv pip install -e '.[cuda12,dev]' -c constraints.txt
```

On a machine without a GPU, leave out `cuda12`. `openmm` is an extra (included in `dev`), only needed to build systems.

## Pages

- [Usage](usage.md) — building systems, energies and forces, MD and REMD, batches of different systems, precision and kernels.
- [Production](production.md) — the pipeline that generates the datasets.
- [Contributing](contributing.md) — development setup and the checks.

The [repository README](https://github.com/transferable-samplers/replix#quickstart) has two runnable examples.
