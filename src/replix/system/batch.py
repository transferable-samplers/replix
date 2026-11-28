"""Systems as tables for the builders (``make_energy_and_force_fn``, ``make_md``, ``make_remd``, ...).

    systems = [table_parts(p) for p in params]                    # SystemParams -> TableParts, once
    spec = make_spec(systems, "mixed")
    tables = pair_tables(spec, make_atom_tables(spec, systems))   # numpy on the host, then on the device: what the
                                                                  # builders take
    tables2 = pair_tables(spec, make_atom_tables(spec, others))   # any systems that fit: reuses what was compiled

``spec`` (``BatchSpec``, hashable) is everything static: the padded sizes, the force field's global constants, the
precision and which implementation each term uses. Functions built from a spec take any tables made for it, so a
different set of systems costs no recompilation as long as it fits the sizes: pass ``sizes`` (``system_sizes`` of a
whole dataset) to ``make_spec`` to fix them up front.

One builder, from parts: ``table_parts`` takes a system (or one chain of one) apart into its force field's constants and
its own unpadded arrays (``TableParts``: the slow part, cacheable); ``join_table_parts`` joins chains (atom
indices offset; nothing crosses chains); ``make_atom_tables`` pads each system's parts to the spec and stacks them. A
data loader composes systems per sample from cached chains:

    chains = [table_parts(p) for p in chain_params]                         # once per chain (cacheable)
    spec = make_spec(chains[:1], "mixed", sizes=system_sizes(dataset))      # once; dataset: the composed systems
    rows = make_atom_tables(spec, [join_table_parts([chains[i], chains[j]], com_r0_nm=1.5)])  # per sample, numpy

``make_atom_tables`` gives a pytree of numpy arrays with a leading system axis, every system padded to common sizes with
non-interacting ghost atoms and inert terms, built on the host without touching JAX; ``pair_tables`` puts them on the
device with the nonbonded pair matrices formed, the only form the functions built from the spec take:

    tables["energy"]  the force terms' tables (``energy.energy_tables``; "com": the two-chain COM restraint; "slots":
                      the Pallas bonded kernel's), nothing per pair: ``pair_tables`` forms the pair matrices
    tables["dyn"]     masses and distance constraints for the integrator (``constraints.constraint_tables``)
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from ..constants import GHOST_DISTANCE, GHOST_SPACING, KB, PRECISIONS
from ..kernels.bonded import SLOT_KEYS, bonded_slots, shift_slot_parts, slot_sizes
from ..kernels.constraints import constraint_tables
from ..kernels.energy import (
    SPEC_KEYS,
    EnergySpec,
    atom_to_pair_tables,
    check_x64,
    energy_parts,
    energy_sizes,
    energy_spec,
    energy_tables,
    max_sizes,
)
from .params import SystemParams

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from jax.typing import ArrayLike
    from numpy.typing import DTypeLike


# Pad batches to a multiple of this many atoms: on an L40S (mixed, HBonds, 168-216 replicas) 175 -> 176, 225 -> 228 and
# 325 -> 328 atoms ran 1.22x, 1.36x and 1.32x faster than unpadded; larger multiples (8, 16, 32) were slower than 4.
ATOM_MULTIPLE = 4


@dataclass(frozen=True)
class BatchSpec:
    """What every set of tables for one family of compiled functions shares. ``energy``: the force terms'
    ``EnergySpec`` (precision, implementations, padded atom count, force-field constants); ``sizes``: the padded
    sizes as sorted (name, value) pairs; ``constraint_dims``: (constraints, largest number on one atom) or None
    without constraints; ``com``: whether the tables carry a COM restraint; ``constraint_kernel``: None (XLA sweeps)
    or the Pallas constraint kernel's dtype.
    """

    energy: EnergySpec
    sizes: tuple
    constraint_dims: tuple | None
    com: bool
    constraint_kernel: str | None = None

    @property
    def n_atoms(self) -> int:
        return self.energy.n_atoms

    @property
    def dtype(self) -> str:
        return self.energy.dtype

    @property
    def state_dtype(self) -> str:
        return PRECISIONS[self.energy.dtype][1]

    @property
    def size_dict(self) -> dict:
        d = dict(self.sizes)
        if self.constraint_dims is not None:
            d.update(n_constraints=self.constraint_dims[0], constraint_degree=self.constraint_dims[1])
        return d


# ================================================================================================ parts
# The format of ``TableParts`` (``shared`` / ``own`` keys and meaning): a cache of parts keys on this.
# 2: ``own`` holds the Pallas bonded kernel's virtual rows (``bonded.SLOT_KEYS``).
TABLE_PARTS_VERSION = 2
# ``own`` entries holding atom indices (offset by the atoms before when parts join); ``torsion_quad``: quad indices.
ATOM_INDEX_KEYS = ("bond_idx", "angle_idx", "quads", "restraint_quads", "exclusions", "exc_ij", "constraint_pairs")
CONSTRAINT_KEYS = ("n_constraints", "constraint_degree")


@dataclass(frozen=True)
class TableParts:
    """A system (or one chain of one) taken apart for the table builder: ``shared`` its force field's constants
    (``energy.energy_parts``; the same for every system of a force field), ``own`` its unpadded numpy arrays per atom
    and per term (``energy_parts``' own, ``masses``, ``constraint_pairs`` / ``constraint_distances``; atom indices
    its own), ``com`` its COM restraint {wa, wb (n_atoms,), r0, k} or None, ``element_masses`` (n_atoms,) OpenMM's
    element masses (``params.element_masses``: the COM restraint's weights, not the force field's particle masses in
    ``own["masses"]``) or None. Nothing in ``own`` crosses chains, so chains join (``join_table_parts``) into their
    system's parts.
    """

    shared: dict
    own: dict
    com: dict | None = None
    element_masses: np.ndarray | None = None

    @property
    def n_atoms(self) -> int:
        return len(self.own["masses"])


def table_parts(params: SystemParams) -> TableParts:
    """``params`` (a system or one chain of one) as ``TableParts``: the slow part of building tables (torsion
    grouping, the Pallas bonded kernel's virtual rows), done once and cacheable.
    """
    shared, own = energy_parts(params.ff, params.restraints)
    pairs, distances = params.constraints if params.constraints is not None else (np.zeros((0, 2)), np.zeros(0))
    own.update(
        masses=np.asarray(params.masses, float),
        constraint_pairs=np.asarray(pairs, np.int32).reshape(-1, 2),
        constraint_distances=np.asarray(distances, float).reshape(-1),
    )
    element = None if params.element_masses is None else np.asarray(params.element_masses, float)
    return TableParts(shared, own, params.com, element)


def chain_com(chains: Sequence[TableParts], r0_nm: float, k: float) -> dict:
    """The flat-bottom COM restraint between two chains: centres weighted by OpenMM's element masses (as
    ``openmm_build.add_com_restraint``, so hydrogen mass repartitioning leaves it unchanged), ``r0_nm``, ``k``
    (kJ/mol/nm^2).

    Raises:
        ValueError: not two chains, or a chain without element masses (``SystemParams.from_openmm`` without its
            topology).
    """
    if len(chains) != 2:
        raise ValueError(f"a COM restraint joins two chains, not {len(chains)}")
    if any(c.element_masses is None for c in chains):
        raise ValueError("a chain has no element masses (the COM weights): SystemParams.from_openmm(system, topology)")
    masses = np.concatenate([c.element_masses for c in chains])
    first = np.arange(len(masses)) < chains[0].n_atoms
    wa, wb = (np.where(g, masses, 0.0) / masses[g].sum() for g in (first, ~first))
    return dict(wa=wa, wb=wb, r0=float(r0_nm), k=float(k))


def join_table_parts(
    chains: Sequence[TableParts], com_r0_nm: float | None = None, com_k: float = 1000.0, com: dict | None = None
) -> TableParts:
    """The system ``chains`` make, joined in that order: arrays concatenated, atom and torsion-quad indices offset
    (nothing crosses chains: no bonded term, exclusion, exception or constraint). The COM restraint: ``com``, or for
    two chains and a finite ``com_r0_nm`` the one between them weighted by element masses (``chain_com``); otherwise
    none (one chain alone keeps its own). Element masses are joined when every chain has them.

    Raises:
        ValueError: the chains are of different force fields.
    """
    for c in chains[1:]:
        diff = [k for k in SPEC_KEYS if c.shared[f"spec_{k}"].item() != chains[0].shared[f"spec_{k}"].item()]
        if diff:
            raise ValueError(f"chains of different force fields ({diff}) cannot join")
    if com is None and com_r0_nm is not None and np.isfinite(com_r0_nm):
        com = chain_com(chains, com_r0_nm, com_k)
    if len(chains) == 1:
        c = chains[0]
        return TableParts(c.shared, c.own, c.com if com is None else com, c.element_masses)
    before = lambda key: np.cumsum([0] + [len(c.own[key]) for c in chains[:-1]])  # terms of the chains before
    atom_off, quad_off = before("masses"), before("quads")
    slots = [
        shift_slot_parts(c.own, *offsets)
        for c, offsets in zip(
            chains,
            zip(atom_off, before("bond_idx"), before("angle_idx"), quad_off, before("restraint_quads"), strict=True),
            strict=True,
        )
    ]
    own = {}
    for key in chains[0].own:
        rows = [c.own[key] for c in chains]
        if key in SLOT_KEYS:
            rows = [s[key] for s in slots]
        elif key in ATOM_INDEX_KEYS:
            rows = [(r + o).astype(r.dtype) for r, o in zip(rows, atom_off, strict=True)]
        elif key == "torsion_quad":
            rows = [(r + o).astype(r.dtype) for r, o in zip(rows, quad_off, strict=True)]
        own[key] = np.concatenate(rows)
    element = None
    if all(c.element_masses is not None for c in chains):
        element = np.concatenate([c.element_masses for c in chains])
    return TableParts(chains[0].shared, own, com, element)


def _check_parts(systems: Sequence[TableParts]) -> list[TableParts]:
    if isinstance(systems, TableParts) or not all(isinstance(p, TableParts) for p in systems):
        raise TypeError("expected a sequence of TableParts (table_parts(params), join_table_parts(chains))")
    if not systems:
        raise ValueError("no systems")
    return list(systems)


def _sizes(own: Mapping[str, np.ndarray]) -> dict[str, int]:
    pairs = own["constraint_pairs"]
    degree = max(1, int(np.bincount(pairs.reshape(-1), minlength=1).max())) if len(pairs) else 0
    return dict(energy_sizes(own), n_constraints=len(pairs), constraint_degree=degree)


def system_sizes(systems: Sequence[TableParts]) -> dict:
    """Elementwise max over ``systems`` of the sizes their tables need: ``energy.energy_sizes``' keys,
    n_constraints / constraint_degree (the largest number of constraints on one atom; 0 without constraints) and the
    Pallas bonded kernel's slot sizes (``slot_*``; a spec with the XLA bonded kernel ignores them). Pass it (of a whole
    dataset) to ``make_spec`` as ``sizes``, so that every system of the dataset fits the spec.
    """
    out = []
    for p in _check_parts(systems):
        sizes = _sizes(p.own)
        out.append(dict(sizes, **{f"slot_{k}": v for k, v in slot_sizes(p.own, sizes).items()}))
    return max_sizes(out)


# ================================================================================================ spec and tables
def _spec(
    shared: Mapping[str, np.ndarray],
    sizes: Mapping[str, int],
    dtype: str,
    pair_mode: str,
    bonded: str,
    constraint_kernel: str | None,
    com: bool,
) -> BatchSpec:
    energy = energy_spec(shared, sizes, dtype, pair_mode, bonded)
    if constraint_kernel not in (None, "float32", "float64"):
        raise ValueError(f"constraint_kernel {constraint_kernel!r}: expected None, 'float32' or 'float64'")
    n_c = int(sizes.get("n_constraints", 0))
    dims = (n_c, int(sizes["constraint_degree"])) if n_c else None
    keep = lambda k: k not in CONSTRAINT_KEYS and (bonded == "pallas" or not k.startswith("slot_"))
    table_sizes = tuple(sorted((k, int(v)) for k, v in sizes.items() if keep(k)))
    return BatchSpec(energy, table_sizes, dims, com, constraint_kernel if dims is not None else None)


def _one_system_tables(spec: BatchSpec, parts: TableParts) -> dict:
    """One system's tables for ``spec``, without the Pallas bonded slots."""
    e, sizes, own, com = spec.energy, spec.size_dict, parts.own, parts.com
    need = _sizes(own)
    if any(need[k] > sizes.get(k, 0) for k in CONSTRAINT_KEYS if need[k]):
        raise ValueError(f"the system's constraints do not fit the spec: {need} > {sizes}")
    if com is not None and not spec.com:
        raise ValueError("a system has a COM restraint but the spec was made without one (make_spec(com=True))")
    n, n_real = e.n_atoms, parts.n_atoms
    energy = energy_tables(e, parts.shared, own, sizes)
    if spec.com:
        pad = lambda a: np.concatenate([np.asarray(a, float), np.zeros(n - len(a))])
        if com is None:
            com = dict(wa=np.zeros(n_real), wb=np.zeros(n_real), r0=0.0, k=0.0)
        energy["com"] = dict(
            wa=pad(com["wa"]), wb=pad(com["wb"]), r0=np.asarray(com["r0"], float), k=np.asarray(com["k"], float)
        )
    sd = np.dtype(spec.state_dtype)
    masses = np.concatenate([own["masses"], np.zeros(n - n_real)])  # ghosts: massless
    mobile = masses > 0
    inv_mass = np.where(mobile, 1.0 / np.where(mobile, masses, 1.0), 0.0)
    dyn = dict(
        mass=np.asarray(masses, sd),
        inv_mass=np.asarray(inv_mass[:, None], sd),
        sqrt_kb_inv_mass=np.asarray(np.sqrt(KB * inv_mass)[:, None], sd),
        mass_frac=np.asarray((np.where(mobile, masses, 0.0) / masses[mobile].sum())[:, None], sd),
        mob=mobile[:, None],
        n_real=np.asarray(n_real, np.int32),
    )
    if spec.constraint_dims is not None:
        dyn["constraints"] = constraint_tables(
            own["constraint_pairs"],
            own["constraint_distances"],
            inv_mass,
            sd,
            n,
            *spec.constraint_dims,
            kernel=spec.constraint_kernel,
        )
    return dict(energy=energy, dyn=dyn)


def make_spec(
    systems: Sequence[TableParts],
    dtype: str = "mixed",
    pair_mode: str = "dense",
    bonded: str = "xla",
    constraint_kernel: str | None = None,
    atom_multiple: int = ATOM_MULTIPLE,
    sizes: dict | None = None,
    com: bool | None = None,
) -> BatchSpec:
    """The spec of tables for ``systems`` (``TableParts``; one force field, any sizes): padded to the largest
    system (at least ``sizes``), the atom count rounded up to a multiple of ``atom_multiple`` (1: no rounding).
    ``make_atom_tables(spec, ...)`` gives the tables of these or any other systems that fit; everything
    compiled for the spec serves them all.

    dtype: "mixed" (float32 forces and noise, float64 state and energy sums), "float64" or "float32" (the first two
    need ``jax_enable_x64``). pair_mode: "dense" / "unique" (XLA) or "pallas" (GPU, float32 compute); bonded: "xla" or
    "pallas" (its slot sizes are the max over ``systems`` and ``sizes``' ``slot_*``); constraint_kernel: None (XLA
    SHAKE/RATTLE sweeps), "float32" or "float64" (Pallas, GPU). sizes: lower bounds on the padded sizes
    (``system_sizes`` of a whole dataset, slot sizes included, a spec's ``size_dict``, or just ``{"n_atoms": N}``;
    n_constraints > 0 gives constraint tables), so that other systems fit the same spec; com: carry COM restraint
    tables even if none of these systems has one (default: only if one does).

    Every replica of a batch costs as much as one of its largest system (O(n_atoms^2) pair terms): batch systems of
    similar size.

    Raises:
        ValueError: the systems are of different force fields, an option is not one of those above, or ``dtype``
            needs float64 and ``jax_enable_x64`` is off.
    """
    parts = _check_parts(systems)
    for p in parts[1:]:
        diff = [k for k in SPEC_KEYS if p.shared[f"spec_{k}"].item() != parts[0].shared[f"spec_{k}"].item()]
        if diff:
            raise ValueError(f"systems differ in force-field constants ({diff}) and cannot share a spec")
    floor = dict(sizes or {})
    used = max_sizes([_sizes(p.own) for p in parts])
    used = {k: max(v, int(floor.get(k, 0))) for k, v in used.items()}
    used["n_atoms"] = -(-used["n_atoms"] // atom_multiple) * atom_multiple
    com = any(p.com is not None for p in parts) if com is None else com
    spec = _spec(parts[0].shared, used, dtype, pair_mode, bonded, constraint_kernel, com)
    check_x64(dtype)
    if bonded == "pallas":  # slot sizes: the max over these systems' (padded to the spec) and the floor's
        lists = [slot_sizes(p.own, used) for p in parts]
        slot = {k: max([s[k] for s in lists] + [int(floor.get(f"slot_{k}", 0))]) for k in lists[0]}
        used.update({f"slot_{k}": v for k, v in slot.items()})
        spec = _spec(parts[0].shared, used, dtype, pair_mode, bonded, constraint_kernel, com)
    return spec


def make_atom_tables(spec: BatchSpec, systems: Sequence[TableParts]) -> dict:
    """The tables of ``systems`` (``TableParts``) for ``spec`` (``make_spec``), stacked along a leading system
    axis (row s: system s): numpy, per atom and per term (nothing per pair), built on the host without touching JAX;
    ``pair_tables`` puts them on the device. Tables of the same spec stack: a data loader can build one system per
    sample (from cached ``TableParts``, joined per sample by ``join_table_parts``) and concatenate rows.

    Raises:
        ValueError: a system does not fit the spec's sizes, is of another force field, or has a COM restraint or
            constraints the spec has no tables for.
    """
    parts = _check_parts(systems)
    if spec.constraint_dims is None and any(len(p.own["constraint_pairs"]) for p in parts):
        raise ValueError("a system has distance constraints but the spec was made without any")
    tables = [_one_system_tables(spec, p) for p in parts]
    if spec.energy.bonded == "pallas":
        sizes = {k[5:]: v for k, v in spec.size_dict.items() if k.startswith("slot_")}
        for t, p in zip(tables, parts, strict=True):
            need = slot_sizes(p.own, spec.size_dict)
            if any(v > sizes[k] for k, v in need.items()):
                raise ValueError(f"a system does not fit the spec's slot sizes: {need} > {sizes}")
            t["energy"]["slots"] = bonded_slots(t["energy"], p.own, spec.energy.n_torsion_quads, sizes)
    return jax.tree.map(lambda *a: np.stack(a), *tables)


@functools.partial(jax.jit, static_argnums=0)
def _pair_tables(spec: BatchSpec, tables: dict) -> dict:
    energy = jax.vmap(lambda t: atom_to_pair_tables(spec.energy, t))(tables["energy"])
    return {**tables, "energy": energy}


def pair_tables(spec: BatchSpec, tables: dict) -> dict:
    """``tables`` (``make_atom_tables``: per atom, numpy) on the device with the nonbonded pair matrices
    formed (``energy.atom_to_pair_tables`` per system): what every function built from ``spec`` takes (energies,
    forces, MD / REMD). Formed once per set of systems; (n_atoms, n_atoms) matrices per system on the device.
    """
    if "nb" not in tables["energy"]:
        raise ValueError("tables already through pair_tables")
    return _pair_tables(spec, jax.device_put(tables))


def n_systems(tables: dict) -> int:
    return int(tables["dyn"]["mob"].shape[0])


def system_tables(tables: dict, s: int | jax.Array) -> dict:
    """System ``s``'s slice of ``tables`` (``s``: an int or a traced index)."""
    return jax.tree.map(lambda a: a[s], tables)


def map_rows(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``call(tables, system_index, *rows)``: ``fn(one system's tables, *row arguments)`` over the rows, each with its
    system's tables. ``system_index`` None: row i <-> system i (one ``vmap`` over tables and rows together), or every
    row the only system (its tables unbatched under the ``vmap``); otherwise a host integer array, each row gathering
    its system's tables.

    Raises:
        ValueError: the rows are not one per system (without ``system_index``), or ``system_index`` is not one valid
            system per row.
    """
    direct = jax.jit(jax.vmap(fn))

    @jax.jit
    def one_system(tables: dict, *rows: jax.Array) -> Any:
        system = system_tables(tables, 0)
        return jax.vmap(lambda *r: fn(system, *r))(*rows)

    @jax.jit
    def gathered(tables: dict, index: jax.Array, *rows: jax.Array) -> Any:
        return jax.vmap(lambda s, *r: fn(system_tables(tables, s), *r))(index, *rows)

    def call(tables: dict, system_index: ArrayLike | None, *rows: jax.Array) -> Any:
        n, s = rows[0].shape[0], n_systems(tables)
        if system_index is not None:
            index = np.asarray(system_index)
            if index.shape != (n,) or index.min(initial=0) < 0 or index.max(initial=0) >= s:
                raise ValueError(f"system_index: expected one system (0..{s - 1}) per row ({n} rows), got {index}")
            return gathered(tables, jnp.asarray(index, jnp.int32), *rows)
        if s == 1:
            return one_system(tables, *rows)
        if n != s:
            raise ValueError(f"{n} rows for tables of {s} systems: pass one row per system, or a system_index")
        return direct(tables, *rows)

    return call


def pad_positions(positions: Iterable[ArrayLike], n_atoms: int, dtype: DTypeLike | None = None) -> np.ndarray:
    """Structures of different sizes (each (..., n_i, 3), same leading shape) as one array (len, ..., n_atoms, 3),
    zero-padded: every entry point (the energy / force functions, ``make_md`` / ``make_remd`` ``init``) moves padding
    atoms to the ghost positions itself (``place_ghosts``).
    """
    pad = lambda x: np.concatenate([x, np.zeros((*x.shape[:-2], n_atoms - x.shape[-2], 3), x.dtype)], -2)
    out = np.stack([pad(np.asarray(x)) for x in positions])
    return out if dtype is None else out.astype(dtype)


def place_ghosts_row(x: jax.Array, n_real: jax.Array) -> jax.Array:
    """``place_ghosts`` of one row ``x`` (n_atoms, 3)."""
    index = jnp.arange(x.shape[0])
    real = (index < n_real)[:, None]
    centroid = jnp.where(real, x, 0.0).sum(0) / n_real.astype(x.dtype)
    k = (index - n_real).astype(x.dtype)
    offset = jnp.stack([GHOST_DISTANCE + GHOST_SPACING * k, jnp.zeros_like(k), jnp.zeros_like(k)], -1)
    return jnp.where(real, x, centroid + offset)


_place_ghosts = jax.jit(jax.vmap(place_ghosts_row))


def place_ghosts(positions: ArrayLike, n_real: ArrayLike) -> jax.Array:
    """``positions`` (rows, n_atoms, 3) with row i's atoms from ``n_real[i]`` on (a scalar: every row) at the ghost
    positions, whatever they held: the centroid of the row's real atoms + (GHOST_DISTANCE + k GHOST_SPACING, 0, 0),
    k = 0, 1, ..., where they contribute exactly nothing and never sit on top of each other. The one ghost rule,
    applied at every entry point: the energy / force functions per call, ``make_md`` / ``make_remd`` ``init`` on the
    starting positions (the integrator then never moves the massless ghosts).
    """
    x = jnp.asarray(positions)
    n_real = jnp.broadcast_to(jnp.asarray(n_real, jnp.int32), x.shape[:1])
    return _place_ghosts(x, n_real)
