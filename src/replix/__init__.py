"""replix: energies, forces, MD and replica-exchange MD of one or more systems, batched on a GPU with JAX.

    import replix as rx
    params, topology, x0 = rx.SystemParams.from_pdb(f"{seq}.pdb", "gb99dms")   # or "ff14sbonlysc"; HBonds, chirality +
                                                                              # omega restraints; plain numpy arrays
    systems = [rx.table_parts(p) for p in (params_a, params_b)]  # the table builder's form of each system
    spec = rx.make_spec(systems, "mixed")                        # static: padded sizes, force field, kernels
    tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))   # numpy on the host, then on
                                                                 # the device with the pair matrices: what the
                                                                 # functions below take
    x = rx.pad_positions([xa, xb], spec.n_atoms)                 # (2, n_atoms, 3), zero-padded: every
                                                                 # function below places the ghosts

    energy = rx.make_energy_fn(spec);  e = energy(tables, x)             # (2,) kJ/mol
    force = rx.make_force_fn(spec);    e, f = force(tables, x)           # forces (2, n_atoms, 3)
    md = rx.make_md(spec, timestep_fs=4.0, n_steps=125_000, steps_per_frame=250)
    state = md.init(tables, x, 300.0, keys);           state, records = md.run(tables, state)    # 500 frames
    remd = rx.make_remd(spec, n_states=[8, 8], timestep_fs=4.0, n_steps=125_000, steps_per_swap=125,
                        steps_per_frame=250)
    state = remd.init(tables, starts, ladders, keys)
    state, records = remd.run(tables, state)                                         # 1000 swaps, 500 frames

The builders (``make_energy_fn``, ``make_force_fn``, ``make_md``, ``make_remd``) fix what is static (``spec``: padded
sizes, force-field constants, precision, kernels; the timestep tiers, friction, step counts) and return functions of
the arrays: tables (which systems), positions, temperatures, keys. ``make_md`` / ``make_remd`` thread a state (a
NamedTuple of arrays): ``init`` makes it, ``warmup`` / ``run`` return a new one; the tables are the first argument of
every call. Counts are integration steps; one ``run`` call is one loop on the device, recording its frames into a
buffer there. Another set of systems that fits the spec (``rx.pair_tables(spec, rx.make_atom_tables(spec, others))``)
reuses the compiled functions; ``rx.table_parts`` / ``rx.join_table_parts`` compose systems from cached chains (see
``system.batch``). ``rx.make_propagator`` is the bare integrator both are built on (x, v, temperatures, keys
in; x, v after n steps out). The timestep can follow the temperature (``hot_timestep_fs`` / ``timestep_cutoff_k``
tiers). Use systems of similar size in one batch: every row costs as much as one of the largest system.

Systems come from OpenMM (``SystemParams.from_openmm(system, topology)``, ``rx.build_system`` from a PDB; openmm is
imported only there) and are plain arrays afterwards (``save`` / ``load``).
``rx.make_energy(system)`` gives one system's unpadded energy and gradient (the same force path) for minimization;
``python -m replix.run_simulation`` is the production pipeline (PDBs in, chunk files out; minimization, anneal,
checkpoints, resume) as a caller of ``make_md`` / ``make_remd``.
"""

from .kernels.energy import (
    atom_to_pair_tables,
    com_energy_and_grad,
    energy_and_grad_fn,
    energy_parts,
    energy_sizes,
    energy_spec,
    energy_tables,
    max_sizes,
)
from .simulation.dynamics import make_energy, make_energy_fn, make_force_fn, make_propagator, place_ghosts
from .simulation.ladders import (
    draw_temp_range,
    geometric_temps,
    jittered_com_r0_factor,
    production_jitter_ladder,
    temperature_ladder,
)
from .simulation.md import MDState, make_md
from .simulation.minimize import minimize_energy, minimize_with_constraints, shake_positions
from .simulation.remd import REMDState, SimulationBlowUpError, SimulationNaNError, make_remd
from .simulation.streams import run_key, stable_hash
from .system.batch import (
    ATOM_MULTIPLE,
    KB,
    TABLE_PARTS_VERSION,
    BatchSpec,
    TableParts,
    chain_com,
    join_table_parts,
    make_atom_tables,
    make_spec,
    pad_positions,
    pair_tables,
    system_sizes,
    table_parts,
)
from .system.build import FORCEFIELDS, build_system, create_system
from .system.openmm_system import (
    distance_constraints,
    extract_amber_params,
    extract_com_restraint,
    extract_flat_bottom_restraints,
    particle_masses,
)
from .system.params import SystemParams
