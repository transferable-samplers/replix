# Usage

> If you haven't already, follow the [Quickstart](README.md#quickstart) to install Replix and run a first REMD simulation.

This page covers the core of the functional `rx.` API on one system: building it, its energies and forces, and minimizing it. The same spec and tables then serve simulations (see [MD and REMD](simulation.md)) and batches of different systems (see [Mixed Systems](mixed-systems.md)).

Everything supported is exported at the top level (`rx.`); the modules underneath (`replix.kernels`, `replix.system`, `replix.simulation`) are internals.

> Replix needs float64 for the `"mixed"` (the default) and `"float64"` precisions and for every MD / REMD run (the swap criterion uses float64 potentials). Enable it before anything else: `jax.config.update("jax_enable_x64", True)`.

## Overview

Every call goes through the same four objects:

```python
import replix as rx

params, topology, x0 = rx.SystemParams.from_pdb("system.pdb", "gb99dms")  # 1. a system: plain numpy arrays
systems = [rx.table_parts(params)]                                         # 2. the table builder's form of it
spec = rx.make_spec(systems)                                               # 3. static: padded sizes, kernels, precision
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))          # 4. dynamic: which systems, on the device

energy_and_force = rx.make_energy_and_force_fn(spec)  # built from the spec ...
e, f = energy_and_force(tables, x)                    # ... called on the tables
```

- `SystemParams` — everything Replix knows about one system (force-field parameters, restraints, masses, distance constraints), with no OpenMM object behind it.
- `TableParts` — a system (or one chain of one) taken apart into its force field's constants and its own unpadded arrays. Made once per system or chain, and cacheable.
- `BatchSpec` — everything static and hashable: the padded sizes, the force field's global constants, the precision and which kernel each term uses. Builders take a spec and compile against it.
- tables — a pytree of arrays with a leading system axis, every system padded to the spec. `make_atom_tables` builds them in numpy on the host; `pair_tables` moves them to the device and forms the nonbonded pair matrices. The functions only accept tables that have been through `pair_tables`.

?> The split between spec and tables is the key design decision. Anything compiled for a spec serves **any** tables made for it, so a different set of systems costs no recompilation as long as it fits the padded sizes. See [Design](design.md#tables) for details.

## Building Systems

`SystemParams.from_pdb` builds the OpenMM `System` with `rx.build_system` and extracts it (this is the one step that needs the `openmm` extra):

```python
params, topology, x0 = rx.SystemParams.from_pdb(
    "system.pdb",
    "gb99dms",            # or "ff14sbonlysc", "ff14sb-obc1"
    constraints="HBonds",  # default; or None
    hydrogen_mass=3.0,     # hydrogen mass repartitioning (daltons), e.g. for 4 fs steps
    com_restraint=True,    # two-chain systems: flat-bottom COM restraint (no-op for one chain)
)
```

`build_system` first validates the starting structure (all-L, all-trans omega) and adds the chirality and omega restraints by default (`chirality_restraint=False` / `omega_restraint=False` turn them off). Positions come back in nm. The keywords are `rx.create_system`'s, which holds the full list.

If you already have an OpenMM `System` (GB99dms, ff14SBonlysc/GBn2 or ff14SB/OBC1), extract it directly, with its topology:

```python
params = rx.SystemParams.from_openmm(system, topology)
```

> `from_openmm` raises for anything it cannot represent, naming it: a force Replix has no term for (`CMAPTorsionForce`, a custom restraint, ...), a system without an implicit-solvent force, a periodic nonbonded method. Distance constraints are supported for bonds to hydrogens (`constraints="HBonds"`) only.

`SystemParams` are plain numpy arrays, so they save and load without OpenMM:

```python
params.save("system.npz")
params = rx.SystemParams.load("system.npz")  # no openmm import
```

> Units throughout are nm, ps, kJ/mol, K and daltons; timesteps are given in fs.

### Masses

The topology provides the atoms' element masses (`params.element_masses`), which are kept alongside the System's particle masses (`params.masses`):

- `masses` — the integrator's masses, after hydrogen mass repartitioning if any.
- `element_masses` — OpenMM's element masses (`atom.element.mass`), the weights of the two-chain COM restraint.

The element masses are **OpenMM's** element table (standard atomic weights: H 1.007947, C 12.01078, N 14.00672, O 15.99943), not the Amber force fields' particle masses (H 1.008, C 12.01, N 14.01, O 16.00). So the two differ slightly even without HMR. `build_system`'s COM restraint is weighted by the OpenMM values, so that HMR leaves the Hamiltonian unchanged, and Replix follows it everywhere.

> Without a topology, `element_masses` is `None`: the system works everywhere except as a chain in a COM restraint made by `join_table_parts`, which raises.

## Energies and Forces

```python
systems = [rx.table_parts(params)]
spec = rx.make_spec(systems)
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))
x = rx.pad_positions([x0], spec.n_atoms)  # (1, n_atoms, 3)

energy_and_force = rx.make_energy_and_force_fn(spec)
e, f = energy_and_force(tables, x)  # (1,) kJ/mol, (1, n_atoms, 3) kJ/mol/nm
```

Three builders share one signature, `fn(tables, positions)`:

| Builder | Returns | Description |
|---|---|---|
| `rx.make_energy_and_force_fn(spec)` | `(energies, forces)` | The main call: one kernel evaluation. |
| `rx.make_energy_fn(spec)` | `energies` | Differentiable in the positions. |
| `rx.make_force_fn(spec)` | `forces` | Plain JAX code with the XLA kernels, so differentiable again. |

`spec.n_atoms` is the system's atom count rounded up to a multiple of `rx.ATOM_MULTIPLE` (4), which ran 1.2-1.35x faster on an L40S. Pass `atom_multiple=1` to `make_spec` to switch this off. Padding atoms carry zero force.

To bind the tables, use `functools.partial(energy_and_force, tables)`.

### Many conformations

With tables of a single system, every row of the positions is another conformation of it:

```python
energy = rx.make_energy_fn(spec)
xs = rx.pad_positions([x_a, x_b, x_c], spec.n_atoms)  # (3, n_atoms, 3)
e = energy(tables, xs)                                # (3,)
```

### Differentiating

The kernels compute the gradient analytically alongside the energy, and the energies carry it as their VJP. So `jax.grad` of an energy costs one kernel evaluation and returns exactly minus the forces:

```python
energy = rx.make_energy_fn(spec)
grad = jax.grad(lambda x: energy(tables, x).sum())(x)  # == -forces
```

| Transformation | XLA kernels (`"dense"`, `"unique"`, `bonded="xla"`) | Pallas kernels |
|---|---|---|
| `jax.grad`, `jax.value_and_grad` of an energy | the analytic gradient | the analytic gradient |
| `jax.hessian` or grad of grad of an energy | works | not available |
| `jax.jvp`, `jax.jacfwd` directly on an energy | `TypeError` (a custom VJP) | `TypeError` |
| Any derivative of `make_force_fn`'s forces | plain JAX code, forward or reverse | not available |
| Gradient with respect to the tables | zero | zero |

The energy is differentiable in the positions only. For Hessians, use an XLA spec in `"float64"` (see [Precision and Kernels](precision.md)).

## Minimization

`minimize_with_constraints` minimizes the systems of a batch with the batch's float64 energy and forces. For an `HBonds` system it holds the constrained bonds with a stiff penalty during L-BFGS and projects onto them afterwards:

```python
spec64 = rx.make_spec(systems, "float64")
tables64 = rx.pair_tables(spec64, rx.make_atom_tables(spec64, systems))
(x_min,) = rx.minimize_with_constraints(rx.make_energy_and_force_fn(spec64), tables64, [params], [x0])
```

It takes one `SystemParams` and one starting structure per system of the tables, and returns the minimized structures (unpadded). All systems go through the same compiled function.

> MD and REMD have no minimizer of their own. Start them from minimized structures that satisfy the distance constraints: a raw tleap structure blows up on the first iteration.

## Mistakes

The public entry points check their arguments and raise `ValueError` naming what was expected: an unknown `dtype` or kernel, positions that are not padded to the spec, keys that are not `(n_runs, 2)`, step counts that do not divide, temperatures that repeat within a run. For what a simulation does when a replica blows up, see [Failures](simulation.md#failures).
