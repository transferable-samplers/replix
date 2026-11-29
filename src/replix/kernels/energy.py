"""The potential energy and its analytic gradient in JAX: the force terms of OpenMM's GB99dms, ff14SBonlysc +
implicit/gbn2 or amber14-all + implicit/obc1 System, plus the flat-bottom chirality / omega restraints, checked
against OpenMM Reference.

    energy_and_grad = bonded (bonded.py: bonds, angles, torsions, restraints; XLA or Pallas)
                    + nonbonded (nonbonded.py: LJ, Coulomb, GB implicit solvent; dense XLA, unique-pair XLA or Pallas)

(plus the flat-bottom COM restraint between the chains of a dimer, ``com_energy_and_grad``; the distance constraints
are the integrator's, ``constraints.py``). Each term module has one handoff function (``make_bonded``,
``make_nonbonded``) choosing the implementation from the ``EnergySpec``, with the implementations side by side.

The gradient is computed analytically alongside the energy instead of by reverse-mode autodiff, and nothing in the
force path scatters. Parameters live in a dict of device arrays (``energy_tables``) passed to a pure function of
(tables, positions) (``energy_and_grad_fn``), so that systems of different sizes can share one ``vmap``: a system's
parameters come apart into ``energy_parts`` (unpadded, per atom and per term; parts concatenate with indices offset, so
a system is any join of its chains'), and ``energy_tables`` pads them to common sizes with non-interacting ghost atoms
and inert bonded terms (``batch`` stacks systems and adds the Pallas bonded slots of a fixed batch).

The tables hold nothing per pair: the nonbonded ones (``tables["nb"]``) are per atom, per excluded pair / exception
and the force field's scalars, O(n_atoms). ``atom_to_pair_tables`` (jittable) forms the pair matrices the kernels read,
once per set of systems, and ``energy_and_grad_fn`` takes only those (``batch.pair_tables`` for a batch). Systems whose
force fields differ only in those scalars and per-atom parameters (GB99dms and ff14SBonlysc/GBn2) share a spec, so one
batch.
Units: nm, kJ/mol. Parameters come as the dict produced by ``openmm_system.extract_amber_params``; the batch builder
(``system.batch``) turns systems into tables. ``energy_and_grad_fn`` has two consumers: ``replix.potential`` (the
energy / force functions of a batch) and the integrator (``simulation.dynamics``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..constants import PRECISIONS
from .bonded import bonded_parts, bonded_sizes, bonded_tables, make_bonded
from .nonbonded import (
    make_nonbonded,
    nonbonded_atom_tables,
    nonbonded_pair_tables,
    nonbonded_parts,
    nonbonded_sizes,
)


@dataclass(frozen=True)
class EnergySpec:
    """What the systems of one padded batch must share (the term modules branch or slice on it): the precision,
    implementations, padded atom count, number of periodic-torsion quads (the restraint quads follow them) and the
    force field's global constants.
    """

    dtype: str
    pair_mode: str  # "dense", "unique" or "pallas" (nonbonded.make_nonbonded)
    n_atoms: int
    n_torsion_quads: int
    use_cut: bool
    cutoff: float
    krf: float
    crf: float
    kappa: float
    inv_ein: float  # 1/solute and 1/solvent dielectric, used only with kappa > 0
    inv_eout: float
    gb_cut: bool
    gb_cutoff: float
    neck: bool
    bonded: str = "xla"  # "xla" or "pallas" (bonded.make_bonded)


def check_x64(dtype: str) -> None:
    """Raise if ``dtype`` needs float64 and ``jax_enable_x64`` is off."""
    if "float64" in PRECISIONS[dtype] and not jax.config.jax_enable_x64:
        raise ValueError(f"dtype {dtype!r} needs float64: jax.config.update('jax_enable_x64', True)")


# The EnergySpec fields that are the force field's (``nonbonded_parts``' constants), kept in ``energy_parts``' shared
# arrays as ``spec_<name>``.
SPEC_KEYS = ("use_cut", "cutoff", "krf", "crf", "kappa", "inv_ein", "inv_eout", "gb_cut", "gb_cutoff", "neck")


def energy_parts(p: dict, restraints: tuple | None = None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """``(shared, own)`` of ``p`` (and ``restraints``): ``shared`` the force field's constants (numpy; the same for
    every system of a force field; ``spec_<name>`` the ``EnergySpec`` ones), ``own`` the system's unpadded numpy
    arrays per atom and per term, atom indices its own (``bonded_parts`` and ``nonbonded_parts``). Nothing in ``own``
    crosses parts, so the ``own`` of several chains concatenate (indices offset) into their system's.
    """
    constants, shared, nb = nonbonded_parts(p)
    own = {**bonded_parts(p, restraints), **nb}
    return {**{f"spec_{k}": np.asarray(constants[k]) for k in SPEC_KEYS}, **shared}, own


def energy_sizes(own: dict) -> dict:
    """Sizes of the energy tables of ``energy_parts``' ``own``. A batch is padded to their elementwise max
    (``max_sizes``).
    """
    return dict(n_atoms=len(own["sigma"]), **bonded_sizes(own), **nonbonded_sizes(own))


def max_sizes(sizes: list[dict]) -> dict:
    return {k: max(s[k] for s in sizes) for k in sizes[0]}


def energy_spec(
    shared: dict, sizes: dict, dtype: str = "float32", pair_mode: str = "dense", bonded: str = "xla"
) -> EnergySpec:
    """The ``EnergySpec`` of tables of ``shared``'s force field padded to ``sizes`` (``energy_sizes`` keys)."""
    for name, value, known in (
        ("dtype", dtype, tuple(PRECISIONS)),
        ("pair_mode", pair_mode, ("dense", "unique", "pallas")),
        ("bonded", bonded, ("xla", "pallas")),
    ):
        if value not in known:
            raise ValueError(f"{name} {value!r}: expected one of {known}")
    if bonded == "pallas" and PRECISIONS[dtype][0] != "float32":
        raise ValueError("the bonded kernel computes in float32 (dtype 'float32' or 'mixed')")
    constants = {k: shared[f"spec_{k}"].item() for k in SPEC_KEYS}
    n, nq = int(sizes["n_atoms"]), int(sizes["n_torsion_quads"])
    return EnergySpec(dtype=dtype, pair_mode=pair_mode, n_atoms=n, n_torsion_quads=nq, bonded=bonded, **constants)


def energy_tables(spec: EnergySpec, shared: dict, own: dict, sizes: dict) -> dict[str, Any]:
    """The tables of ``energy_parts``' ``shared`` / ``own`` for ``energy_and_grad_fn(spec)`` (after
    ``atom_to_pair_tables``), host (numpy) arrays padded to ``sizes`` (``energy_sizes`` keys, at least ``own``'s; atoms:
    ``spec.n_atoms``). Padding atoms are ghosts (``GHOST_OFFSET_RADIUS``); padding bonds, angles, torsion quads and
    restraints are zero-force-constant copies of a real term, left out of the per-atom gather table. Tables of systems
    padded to the same sizes stack along a new leading axis. Without the Pallas bonded kernel's slot tables
    (``bonded.bonded_slots``: ``batch`` adds them for a fixed batch). Nothing here touches a JAX device.

    Raises:
        ValueError: ``shared`` is another force field than ``spec``'s, or ``own`` does not fit ``sizes``.
    """
    for k in SPEC_KEYS:
        if shared[f"spec_{k}"].item() != getattr(spec, k):
            raise ValueError(f"the force field's {k} is {shared[f'spec_{k}'].item()}, the spec's {getattr(spec, k)}")
    sizes = dict(sizes, n_atoms=spec.n_atoms)
    need = energy_sizes(own)
    if any(need[k] > sizes[k] for k in need):
        raise ValueError(f"the system does not fit the sizes: {need} > {sizes}")
    jd, acc = (np.dtype(d) for d in PRECISIONS[spec.dtype])
    t = bonded_tables(own, jd, sizes)
    t["nb"] = nonbonded_atom_tables(own, shared, spec.n_atoms, sizes, acc)
    return t


def atom_to_pair_tables(spec: EnergySpec, t: dict) -> dict:
    """One system's tables (``energy_tables``, or one row of a batch's) with the per-atom nonbonded
    tables ``t["nb"]`` replaced by the pair tables the kernels read (``nonbonded.nonbonded_pair_tables``), for
    ``energy_and_grad_fn``. Jittable; every other entry (bonded, COM restraint) passes through.
    """
    out = {k: v for k, v in t.items() if k != "nb"}
    out.update(nonbonded_pair_tables(spec, t["nb"]))
    return out


def energy_and_grad_fn(spec: EnergySpec, com: bool = False) -> Callable[[dict, jax.Array], tuple[jax.Array, jax.Array]]:
    """``f(pair tables, pos[n_atoms, 3]) -> (energy, dE/dpos)`` for one conformation, tables from
    ``atom_to_pair_tables`` of one system's ``energy_tables`` (or one row of a batch's): the bonded and
    the nonbonded terms, each through the implementation ``spec`` names, and with ``com`` the two-chain COM restraint of
    ``tables["com"]`` (a ``BatchSpec``'s ``com``). Per-atom tables raise (at trace time).
    """
    jd, acc = (jnp.dtype(d) for d in PRECISIONS[spec.dtype])
    esum = lambda a: a.astype(acc).sum()  # energy reductions only; the force path stays in jd
    bonded = make_bonded(spec, acc, esum)
    pairs = make_nonbonded(spec, jd, acc, esum)

    def energy_and_grad(t: dict, pos: jax.Array) -> tuple[jax.Array, jax.Array]:
        if "nb" in t:
            raise ValueError("per-atom tables: form the pair matrices first (atom_to_pair_tables, batch.pair_tables)")
        pos = pos.astype(jd)
        e_b, g_b = bonded(t, pos)
        e_p, g_p = pairs(t, pos)
        e, g = e_b + e_p, g_b + g_p
        e = jnp.where(jnp.isfinite(e), e, jnp.inf)
        if com:
            e_c, g_c = com_energy_and_grad(t["com"], pos)
            e, g = e + e_c.astype(e.dtype), g + g_c.astype(g.dtype)
        return e, g

    return energy_and_grad


def com_energy_and_grad(com: dict[str, jax.Array], pos: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Energy and gradient of the two-chain COM restraint for one conformation ``pos`` (n_atoms, 3); ``com`` from
    ``openmm_system.extract_com_restraint`` (normalized weights wa / wb over the atoms, r0, k), computed in pos's dtype.
    """
    wa, wb = (com[k].astype(pos.dtype) for k in ("wa", "wb"))
    d = (wb[:, None] * pos).sum(0) - (wa[:, None] * pos).sum(0)
    r2 = (d * d).sum()
    # a system without the restraint in a batch that has one: zero weights, r = 0 (the inner where keeps the square
    # root's derivative finite there, for second derivatives of the energy)
    r = jnp.where(r2 > 0, jnp.sqrt(jnp.where(r2 > 0, r2, 1.0)), 0.0)
    excess = jnp.maximum(0.0, r - com["r0"].astype(pos.dtype))
    k = com["k"].astype(pos.dtype)
    f = (k * excess / jnp.maximum(r, 1e-12)) * d  # dE/d(COM_B - COM_A)
    return 0.5 * k * excess**2, (wb - wa)[:, None] * f[None, :]
