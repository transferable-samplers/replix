# replix

Energies, forces, MD and replica-exchange MD of **one or more molecular systems, batched on a GPU** with JAX.

For further documentation, see the [docs](docs/README.md)!

## Quickstart

```bash
# Clone repo
git clone https://github.com/charliebtan/replix.git
cd replix

# Create a virtual environment and install in editable mode, pinned to the validated versions
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[cuda12,dev]" -c constraints.txt
```

Then compute your first energy!

```python
import jax

jax.config.update("jax_enable_x64", True)

import replix as rx

params, topology, x0 = rx.SystemParams.from_pdb("Ace-Ala-Nme.pdb", "gb99dms")
systems = [rx.table_parts(params)]
spec = rx.make_spec(systems, "mixed")
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))
print(rx.make_energy_fn(spec)(tables, rx.pad_positions([x0], spec.n_atoms)))  # (1,) kJ/mol
```
