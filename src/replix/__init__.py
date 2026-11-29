"""Replix: energies, forces, MD and replica-exchange MD of one or more systems, batched on a GPU with JAX.

    import jax; jax.config.update("jax_enable_x64", True)
    import replix as rx

    params, topology, x0 = rx.SystemParams.from_pdb(f"{name}.pdb", "gb99dms")   # plain numpy arrays afterwards
    systems = [rx.table_parts(p) for p in (params_a, params_b)]  # the table builder's form of each system
    spec = rx.make_spec(systems)                                 # static: padded sizes, force field, precision, kernels
    tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))    # arrays on the device: which systems
    x = rx.pad_positions([xa, xb], spec.n_atoms)                 # (2, n_atoms, 3), zero-padded

    energy_and_force = rx.make_energy_and_force_fn(spec)
    e, f = energy_and_force(tables, x)                           # (2,) kJ/mol, (2, n_atoms, 3) kJ/mol/nm
    md = rx.make_md(spec, timestep_fs=4.0, n_steps=125_000, steps_per_frame=250)
    state = md.init(tables, x, 300.0, keys)
    state, records = md.run(tables, state)                       # 500 frames
    remd = rx.make_remd(spec, n_states=[8, 8], timestep_fs=4.0, n_steps=125_000, steps_per_swap=125,
                        steps_per_frame=250)
    state = remd.init(tables, starts, ladders, keys)
    state, records = remd.run(tables, state)                     # 1000 swaps, 500 frames

The builders (``make_energy_and_force_fn`` / ``make_energy_fn`` / ``make_force_fn``, ``make_md``, ``make_remd``) fix
what is static (``spec``: padded sizes, force-field constants, precision, kernels; the timestep tiers, friction, step
counts) and return functions of the arrays: tables (which systems), positions, temperatures, keys. The tables are the
first argument of every call, so another set of systems that fits the spec reuses the compiled functions. ``make_md``
/ ``make_remd`` thread a state (a NamedTuple of arrays): ``init`` makes it, ``run`` returns a new one; counts are
integration steps, and one ``run`` call is one loop on the device, recording its frames into a buffer there. Use
systems of similar size in one batch: every row costs as much as one of the largest system.

Systems come from OpenMM (``SystemParams.from_pdb``, ``SystemParams.from_openmm``; the ``openmm`` extra, imported only
there) and are plain arrays afterwards (``save`` / ``load``). ``python -m replix.run_simulation`` is the production
pipeline (PDBs in, chunk files out; minimization, anneal, checkpoints, resume) as a caller of these functions.

Everything supported is exported here; the modules underneath (``replix.kernels``, ``replix.system``,
``replix.simulation``) hold the internals.
"""

from .constants import KB
from .potential import make_energy_and_force_fn, make_energy_fn, make_force_fn
from .simulation.ladders import geometric_temps
from .simulation.md import MD, MDState, make_md
from .simulation.minimize import minimize_with_constraints
from .simulation.remd import REMD, REMDState, SimulationBlowUpError, SimulationNaNError, make_remd
from .simulation.streams import run_key
from .system.batch import (
    ATOM_MULTIPLE,
    TABLE_PARTS_VERSION,
    BatchSpec,
    TableParts,
    join_table_parts,
    make_atom_tables,
    make_spec,
    pad_positions,
    pair_tables,
    place_ghosts,
    system_sizes,
    table_parts,
)
from .system.openmm_build import FORCEFIELDS, build_system, create_system
from .system.params import SystemParams

__all__ = [
    "ATOM_MULTIPLE",
    "FORCEFIELDS",
    "KB",
    "MD",
    "REMD",
    "TABLE_PARTS_VERSION",
    "BatchSpec",
    "MDState",
    "REMDState",
    "SimulationBlowUpError",
    "SimulationNaNError",
    "SystemParams",
    "TableParts",
    "build_system",
    "create_system",
    "geometric_temps",
    "join_table_parts",
    "make_atom_tables",
    "make_energy_and_force_fn",
    "make_energy_fn",
    "make_force_fn",
    "make_md",
    "make_remd",
    "make_spec",
    "minimize_with_constraints",
    "pad_positions",
    "pair_tables",
    "place_ghosts",
    "run_key",
    "system_sizes",
    "table_parts",
]
