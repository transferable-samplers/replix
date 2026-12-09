# Contributing

Bug reports and pull requests are welcome.

## Setup

```bash
git clone https://github.com/transferable-samplers/replix.git
cd replix
uv venv .venv --python=3.12
source .venv/bin/activate
uv pip install -e '.[cuda12,dev]' -c constraints.txt
pre-commit install
```

The `dev` extra adds OpenMM and `pre-commit`. The hooks (ruff formatting and linting, with type annotations on everything in `src/`) also run in CI on pull requests to `main`; `make format` runs them on the whole repo.

## Checks

The checks under `checks/` are standalone scripts that print `PASS` / `FAIL` per check and exit non-zero on any failure. They run on the two PDBs in `examples/`.

| Script | What it checks | Device |
|---|---|---|
| `checks/test_cpu.py` | Energies and forces vs OpenMM Reference for every force field; `jax.grad` of the energy == the forces | CPU |
| `checks/test_compose.py` | Tables joined from chains == the same system built whole, bit for bit | CPU |
| `checks/test_per_atom.py` | ff14SB/OBC1 vs OpenMM Reference; a dimer's chains concatenated == the dimer | CPU |
| `checks/test_api.py` | The whole public API: energy / force builders, batching, Pallas vs XLA, MD, REMD | GPU (on a CPU the Pallas parts are skipped) |

```bash
make test                    # the three CPU checks; CI runs this on every pull request
python checks/test_api.py    # the full API check
```

For old-vs-new comparisons of whole runs, `checks/regression_run.sh OUT` runs a short production batch with a resume on a GPU, and `python checks/compare_runs.py OUT_OLD OUT_NEW` compares two outputs array by array. Compare runs made on the same machine.
