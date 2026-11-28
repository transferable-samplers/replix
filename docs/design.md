# Design

This page describes how the in-house simulation code fits together: building systems, turning them into tables, the force kernels, the integrator, and MD / REMD on the device. The goal is to make the responsibilities of each component clear and explain the design decisions behind the boundaries between them.

?> replix is built on [JAX](https://docs.jax.dev/). A JAX function is compiled per set of static arguments and input shapes, so most decisions here come down to one question: what is fixed at compile time, and what is an argument? The answer throughout is that the **spec** (padded sizes, force-field constants, precision, kernels, timesteps, layout) is static, and **everything else** (which systems, positions, velocities, temperatures, keys) is an array argument.

> Whilst attention has been given to defining a general architecture, changes may be made as required by future use.

## Motivation

replix was written to generate a large dataset of implicit-solvent REMD simulations of peptides and peptide dimers: hundreds of thousands of runs, each of a small system (tens to hundreds of atoms) with tens of replicas. OpenMM runs one small system per GPU context, leaving most of the device idle. replix instead runs many systems of different sizes in one batch, with everything kept on the device.

With that in mind, we've strived for the following:

1. **Correctness** — energies, forces and dynamics match OpenMM's, checked against OpenMM's Reference platform and against OpenMM / openmmtools REMD.
2. **Throughput** — many systems per GPU, fused kernels for the hot paths, and no host round trips inside a call.
3. **Reproducibility** — a run is fixed by its root key; resuming, re-batching or re-running it gives the same trajectory.

## Overview

The package has three layers, each owning a single concern:

```
replix/
  constants.py       KB, the precision table, the ghost placement
  potential.py       public: make_energy_and_force_fn, make_energy_fn, make_force_fn
  system/            systems and tables: openmm_build, openmm_system, params, batch, geometry, backbone
  kernels/           internal: energy_and_grad (bonded, nonbonded), the constraint solver
  simulation/        md.py (make_md, with anneal) and remd.py (make_remd), public;
                     dynamics.py (the integrator), internal; streams, ladders, minimize
  run_simulation.py  the production CLI
```

| Directory | Responsibility |
|---|---|
| `system/` | Building systems (OpenMM → `SystemParams`) and turning them into tables (`TableParts` → `BatchSpec` + tables) |
| `kernels/` | The potential energy and its analytic gradient (bonded, nonbonded), and the constraint solver |
| `simulation/` | The integrator, MD and REMD on the device, random streams, temperature ladders, minimization |

Everything public is exported from the top level (`rx.make_md`, `rx.make_energy_fn`, ...; `replix.__all__`); where a file sits does not decide whether it is public. `kernels.energy.energy_and_grad_fn` has two consumers: `potential.py`, and the integrator that `make_md` / `make_remd` are built on.

`run_simulation.py` sits on top as the production pipeline, a caller of the same public API as any external user (see [Production](production.md)).

Data flows one way:

```
PDB / OpenMM System ──► SystemParams ──► TableParts ──► make_spec ──► BatchSpec (static)
   (openmm_build)       (numpy)          (cacheable)        │
                                                            ▼
                                     make_atom_tables ──► tables (numpy, host)
                                                            │ pair_tables
                                                            ▼
                                     tables (device, pair matrices) ──► make_energy_and_force_fn
                                                                        make_md / make_remd
```

OpenMM is imported only in the first step; JAX is touched only from `pair_tables` on.

---

## System

**Responsibility:** building the OpenMM `System` replix simulates and extracting it into plain arrays.

- `openmm_build.create_system(topology, positions, forcefield, ...)` — creates the `System` (`CutoffNonPeriodic`, 2 nm) and adds the flat-bottom chirality and omega restraints, and optionally the two-chain COM restraint. `build_system(pdb, forcefield, ...)` reads a PDB, validates the starting structure (all-L, all-trans omega) and forwards its keywords to `create_system`.
- `openmm_system.extract_amber_params` and friends — read the force-field parameters, restraints, masses and constraints out of the `System`. A force with no counterpart in replix raises, so nothing is dropped silently.
- `params.SystemParams` — the result: numpy arrays and Python scalars, with `save` / `load`. It holds two sets of masses: the System's particle masses (the integrator's, after HMR) and the topology's OpenMM element masses (the COM restraint's weights).

`backbone.py` and `geometry.py` hold the start-structure helpers used by the production pipeline (PPII backbone, rotamer relief, the check for bonds threaded through rings).

?> The COM restraint built by `build_system` is weighted by **OpenMM's element masses** (`atom.element.mass`), i.e. on the molecule before hydrogen mass repartitioning, so HMR leaves the Hamiltonian unchanged. These are OpenMM's standard atomic weights, which differ slightly from the Amber force fields' particle masses (H 1.007947 vs 1.008, O 15.99943 vs 16.00, ...). `SystemParams` and `TableParts` carry them as `element_masses`, so that systems composed from chains with `join_table_parts` get the same restraint, bit for bit.

---

## Tables

**Responsibility:** turning systems into padded arrays that a single compiled function can serve.

### TableParts

`table_parts(params)` takes a system apart into:

- `shared` — its force field's global constants (`energy.energy_parts`), the same for every system of that force field.
- `own` — its unpadded per-atom and per-term arrays (bonds, angles, torsion quads grouped by periodicity, restraints, exclusions, exceptions, masses, constraints, and the Pallas bonded kernel's per-atom term lists), with atom indices local to the system.
- `com` — its COM restraint, or `None`.
- `element_masses` — its OpenMM element masses, used only to weight a COM restraint between chains.

Nothing in `own` crosses chains, so `join_table_parts` can join chains into a system by concatenating arrays and offsetting indices. This is why runtime composition is cheap: everything slow (torsion grouping, the bonded kernel's term lists) runs once per chain, and building a batch's tables is array padding and stacking.

### BatchSpec

`make_spec(systems, ...)` returns the hashable `BatchSpec`: the padded sizes, the force field's constants (`EnergySpec`), the precision, the kernels, whether there are COM tables and the constraint dimensions. It is the static argument of every builder.

The padded sizes are the elementwise max over the given systems, raised to any `sizes` floor (typically `system_sizes(dataset)`), with the atom count rounded up to `ATOM_MULTIPLE`. For the Pallas bonded kernel the spec also fixes the slot sizes (how many "virtual rows" of terms per atom), which `system_sizes` reports too.

### Atom tables and pair tables

`make_atom_tables(spec, systems)` pads each system's parts to the spec and stacks them along a leading system axis:

- `tables["energy"]` — the force terms' tables (`"com"`: the COM restraint; `"slots"`: the Pallas bonded kernel's).
- `tables["dyn"]` — masses (and derived inverse masses, mobility mask, COM weights), distance constraints for the integrator, and `n_real`, each row's real atom count.

These are numpy and O(n_atoms) per system: nothing per pair. `pair_tables(spec, tables)` moves them to the device and forms the nonbonded pair matrices (`energy.atom_to_pair_tables`, jitted, vmapped over systems). The energy functions refuse tables that have not been through it, and `pair_tables` refuses tables that already have.

?> Pair matrices are formed once per set of systems and passed in explicitly, not formed inside every call (which cost ~2% per propagator call) and not baked in as compile-time constants (which would recompile per batch).

### Ghost atoms

Padding atoms are **ghosts**: massless (so the integrator never moves them), with zero coefficients in every term, and placed by `place_ghosts` at the centroid of the row's real atoms plus (100 + k, 0, 0) nm for ghost k. There they contribute exactly zero energy and force, and never overlap each other, which would produce `0 × inf = NaN`. Ghost placement is the single rule, applied at every entry point: the energy / force functions per call, and `make_md` / `make_remd` `init` on the starting positions. Callers zero-pad (`pad_positions`) and never place ghosts themselves.

Padding bonded terms are zero-force-constant copies of a real term.

---

## Kernels

**Responsibility:** the potential energy and its analytic gradient for one conformation of one system, as a pure function of (tables, positions).

```
energy_and_grad = bonded    (bonded.py: bonds, angles, torsions, flat-bottom restraints)
                + nonbonded (nonbonded.py: LJ, Coulomb, GB implicit solvent)
                [+ COM restraint (energy.com_energy_and_grad)]
```

`potential.py` wraps this into the three public builders. All three call the kernel once per row; the energies carry the analytic gradient as their VJP (`jax.custom_vjp`), so `jax.grad` of an energy is the forces' computation rather than a differentiation of the energy code, and the forces themselves are plain JAX code (differentiable again with the XLA kernels).

Each term module has one handoff function (`make_bonded`, `make_nonbonded`) that chooses the implementation from the spec, with the implementations written side by side:

| Term | XLA | Pallas (GPU, float32 compute) |
|---|---|---|
| Nonbonded | `"dense"`: full (n, n) pair matrices; `"unique"`: n(n-1)/2 pairs | Three fused passes: Born integral, pair terms, Born-radius chain rule |
| Bonded | Per-term gradient rows, gathered per atom | One fused kernel over per-atom "virtual rows" of terms |
| Constraints | Jacobi SHAKE / RATTLE sweeps, unrolled into the step | One program per replica, multipliers in float32 or float64 |

Two choices run through all of them:

- **Analytic gradients.** The gradient is computed alongside the energy rather than by reverse-mode autodiff, which avoids storing intermediates and lets the Pallas kernels recompute instead of writing per-pair values to memory.
- **No scatters.** Every per-atom sum is a gather over a precomputed table, so results are deterministic and the Pallas kernels need no atomics.

!> The Pallas kernels use hardware approximations for reciprocals, logs and exps (`FAST_MATH`) and sum in a different order, so they agree with the XLA paths to float32 rounding, not bit for bit. The float64 Pallas constraint kernel is the exception: it is bit-identical to the XLA sweeps.

---

## Dynamics

**Responsibility:** advancing positions and velocities of a batch of rows.

`dynamics.make_propagator(spec, timestep_fs, ...)` is the bare integrator (internal: `make_md` / `make_remd` are its public faces). Each step follows OpenMM's `LangevinMiddleIntegrator` preceded by `CMMotionRemover`:

1. remove the COM velocity;
2. kick with F(x), then RATTLE;
3. half drift, Ornstein-Uhlenbeck, half drift;
4. SHAKE against the pre-step positions, with the displacement folded into v.

Steps are a `lax.scan` within one call, `vmap`ped over rows. With a `system_index` and several systems, rows are grouped by system (a `vmap` over systems of a `vmap` over that system's rows), so each system's tables are read once per group rather than copied per row. That ran 1.15-1.3x faster than per-row gathers.

**Timestep tiers.** With `hot_timestep_fs` / `timestep_cutoff_k`, each row selects its timestep from the temperature it is currently propagated at, and every timestep-dependent factor (kick, drifts, OU, SHAKE velocity correction) follows. In REMD this lets hot rungs take shorter steps while the time and frame accounting stay in base-timestep steps.

The energy / force builders use the same row-to-system mapping (`batch.map_rows`) without the integrator: a direct `vmap` over tables and rows when row i is system i, the single system's tables unbatched under the `vmap` when there is one, and a per-row gather only with an explicit `system_index`.

---

## MD and REMD

**Responsibility:** whole simulation loops on the device.

`make_remd` advances several independent DEO replica-exchange runs together. Run k has `n_states[k]` replicas of system `system_of_run[k]`, its own ladder and its own root key; the replicas of all runs are concatenated along one flat axis (`Layout`). One `run` call is a single jitted `lax.scan` over iterations (`make_block`), and each iteration does:

1. **DEO sweep** in every run (runs with the same `n_states` are swept together): acceptance from the reduced potentials, holders swapped (temperatures move between replicas, coordinates stay), velocities of swapped replicas rescaled by sqrt(T_new / T_old).
2. **Propagation** for one swap interval, retrying non-finite replicas with the next attempt's keys inside a `lax.while_loop`. A NaN that survives the retries, or a finite replica whose constraints are violated beyond `max_constraint_violation`, sets a fatal flag instead of raising: the rest of the block is skipped and the host raises after it.
3. **Energies**: the propagator's own potential at the final positions, with no second energy call.
4. **Records** into buffers allocated on the device before the loop: rungs, potentials and swap outcomes every iteration, float32 frames every `steps_per_frame / steps_per_swap` iterations.

`make_md` is `make_remd` with one rung per run and no swaps (a one-rung DEO sweep draws nothing), so the two share their state, loop, recording, NaN retries, blow-up check and random streams.

A warmup is a flag of `run`, not a separate loop: `run(..., warmup=True)` runs the same block on the warmup streams with their own counter and records nothing. `md.anneal` is a host loop of such calls that replaces the temperatures in between, so a ramp reuses one compiled function and every update gets the NaN retries and the blow-up check.

?> The state carries each replica's **temperature**, not its rung index. Ladders and rungs are derived from it (`remd.rungs`), so temperatures are ordinary arguments and new ladders of the same length reuse the compiled block.

### Random streams

Every random number comes from a run's root key (`streams.run_key(seed, name)`) by `fold_in` chains: `(PROPAGATE, phase, iteration, attempt)` for Langevin noise, `(SWAP, phase, iteration)` for swap uniforms, `VELOCITY` for starting velocities, with warmup and production on separate phases. Keys are always one per run, shape (n_runs, 2). There is no generator state, so:

- a run is fixed by its root key, its sampler state and the iteration number, and resumes exactly from a checkpoint;
- no stream is reused across replicas, iterations, phases or retries;
- a run's trajectory does not depend on which other runs share its batch or where it sits in it.

Per-sequence draws (jittered ladder endpoints, COM radius) come from the same key with seed 0, so all seeds of a sequence share them.

!> GPU runs are only bitwise reproducible with `XLA_FLAGS=--xla_gpu_deterministic_ops=true`. Use it (or the CPU) for old-vs-new comparisons.

---

## Validation

The checks under `checks/` (see [Contributing](contributing.md#running-checks)) pin the design to OpenMM and to itself:

- energies and forces vs OpenMM Reference, to 1e-6 (energy) and 1e-5 (force) relative, in float64 (also run in CI, on the PDBs in `examples/`);
- `jax.grad` of the energy vs the forces, and a Hessian-vector product vs finite differences of the forces;
- batched vs each system alone, and Pallas vs XLA;
- tables of systems joined from chains vs the same system built whole, bit for bit, and their COM restraint vs `build_system`'s, with and without HMR;
- MD == one-rung REMD, and two REMD calls of 6 swaps == one of 12;
- production regression runs (with a resume) compared array by array across refactors.
