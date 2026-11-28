# Contributing Guide

Thank you for your interest in contributing!

We welcome bug reports, pull requests, and improvements of all kinds.

## Development Setup

Clone the repository and install in editable mode, pinned to the validated environment:

```bash
git clone https://github.com/charliebtan/replix.git
cd replix
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[cuda12,dev]" -c constraints.txt
```

The `dev` extra adds OpenMM's CUDA platform (the reference the checks compare against), `pre-commit` and `pytest-cov`. Anything, compute nodes included, then runs with `.venv/bin/python`.

> Building PDBs (`scripts/build_production_pdbs.py`) also needs AmberTools' `tleap`.

### Enable pre-commit hooks

```bash
uv run pre-commit install
```

Hooks will now run automatically on every `git commit`. The pre-commit configuration enforces ruff formatting and linting (including type annotations on everything in `src/`), housekeeping hooks and secret scanning. The same hooks run in CI on pull requests to `main`.

## Running Tools Manually

**Format + lint (auto-fix):**

```bash
uv run pre-commit run ruff --all-files
uv run pre-commit run ruff-format --all-files
```

**Run all pre-commit hooks on the entire repo:**

```bash
uv run pre-commit run --all-files   # or: make format
```

## Running Checks

The checks under `checks/` are standalone scripts that print `PASS` / `FAIL` per check and exit non-zero on any failure. Each takes a PDB directory as its first argument.

| Script | What it checks | Device |
|---|---|---|
| `checks/test_api.py` | The functional API: `SystemParams`, energies / forces vs OpenMM Reference, batched vs alone, Pallas vs XLA, no retrace on new systems, MD, REMD | GPU (Pallas parts skipped on CPU) |
| `checks/test_compose.py` | Tables joined from chains == the same system built whole, bit for bit; tables built on the host without starting JAX | CPU is enough |
| `checks/test_per_atom.py` | ff14SB/OBC1 vs OpenMM Reference; a dimer's chains concatenated == the dimer | CPU is enough |

```bash
PYTHONPATH=src python checks/test_api.py /path/to/pdbs
PYTHONPATH=src python checks/test_compose.py /path/to/pdbs
PYTHONPATH=src python checks/test_per_atom.py /path/to/pdbs
```

### Regression runs

Refactors should leave production output unchanged. `checks/regression_run.sh` runs a short production-protocol REMD batch (three systems of different sizes, one dimer, ragged ladders, anneal starts) plus a resume; `checks/compare_runs.py` compares two outputs array by array:

```bash
checks/regression_run.sh /path/to/replix-old OUT_OLD
checks/regression_run.sh /path/to/replix-new OUT_NEW
python checks/compare_runs.py OUT_OLD OUT_NEW   # IDENTICAL, or the first differing arrays
```

!> GPU runs are only bitwise reproducible with deterministic XLA ops. `regression_run.sh` sets `XLA_FLAGS=--xla_gpu_deterministic_ops=true`; set it yourself for any other old-vs-new comparison.

`checks/md_run.sh REPLIX_ROOT OUT` does the same for `--mode md` and checks what it wrote.

?> The XLA-CPU energies differ slightly across host CPUs, so compare runs made on the same machine.
