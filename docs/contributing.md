# Contributing Guide

Thank you for your interest in contributing!

We welcome bug reports, pull requests, and improvements of all kinds.

## Development Setup

Clone the repository and install in editable mode, pinned to the validated environment:

```bash
git clone https://github.com/transferable-samplers/replix.git
cd replix
uv venv .venv --python=3.12
source .venv/bin/activate
uv pip install -e '.[cuda12,dev]' -c constraints.txt
```

The `dev` extra adds OpenMM with its CUDA platform (what the benchmarks and REMD comparisons run against; the checks use the Reference platform) and `pre-commit`. Anything, compute nodes included, then runs with `.venv/bin/python`.

> Building PDBs (`scripts/production/build_production_pdbs.py`) also needs AmberTools' `tleap`.

### Enable pre-commit hooks

```bash
pre-commit install
```

Hooks will now run automatically on every `git commit`. The pre-commit configuration enforces ruff formatting and linting (including type annotations on everything in `src/`), housekeeping hooks and secret scanning. The same hooks run in CI on pull requests to `main`.

## Running Tools Manually

**Format + lint (auto-fix):**

```bash
pre-commit run ruff --all-files
pre-commit run ruff-format --all-files
```

**Run all pre-commit hooks on the entire repo:**

```bash
pre-commit run --all-files   # or: make format
```

## Running Checks

The checks under `checks/` are standalone scripts that print `PASS` / `FAIL` per check and exit non-zero on any failure. They run on the two PDBs in `examples/` (a capped monomer and a two-chain dimer); each takes another PDB directory as its first argument.

| Script | What it checks | Device |
|---|---|---|
| `checks/test_cpu.py` | Energies and forces vs OpenMM Reference for every force field; `jax.grad` of the energy == the forces | CPU |
| `checks/test_compose.py` | Tables joined from chains == the same system built whole, bit for bit; tables built on the host without starting JAX | CPU |
| `checks/test_per_atom.py` | ff14SB/OBC1 vs OpenMM Reference; a dimer's chains concatenated == the dimer | CPU |
| `checks/test_api.py` | The whole functional API: `SystemParams`, the energy / force builders and their derivatives, batched vs alone, Pallas vs XLA, no retrace on new systems, MD (with `anneal`), REMD, error messages | GPU (on a CPU the Pallas parts are skipped and it takes a few minutes) |

```bash
make test                    # the three CPU checks; CI runs this on every pull request
python checks/test_api.py    # the full API check
```

> The checks import the installed `replix`; without installing, prefix them with `PYTHONPATH=src`.

### Regression runs

`checks/regression_run.sh` runs a short batch through `scripts/production/run_production.sh` (the production flags, tiny lengths: both shipped systems, ragged ladders, anneal starts) plus a resume, on a GPU; `checks/compare_runs.py` compares two outputs array by array. Each checkout's script runs that checkout's code:

```bash
/path/to/replix-old/checks/regression_run.sh OUT_OLD
/path/to/replix-new/checks/regression_run.sh OUT_NEW
python checks/compare_runs.py OUT_OLD OUT_NEW   # IDENTICAL, or the first differing arrays
```

> GPU runs are only bitwise reproducible with deterministic XLA ops. `regression_run.sh` sets `XLA_FLAGS=--xla_gpu_deterministic_ops=true`; set it yourself for any other old-vs-new comparison.

`checks/md_run.sh OUT` does the same for `--mode md` and checks what it wrote.

> The XLA-CPU energies differ slightly across host CPUs, so compare runs made on the same machine.
