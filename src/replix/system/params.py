"""A system as plain numpy arrays.

``SystemParams`` is everything Replix needs to know about one system (force-field parameters, flat-bottom torsion
restraints, the two-chain COM restraint, masses, element masses, distance constraints), with no OpenMM object behind
it: build one with ``SystemParams.from_openmm(system, topology)`` or ``SystemParams.from_pdb(path, forcefield)`` (both
import openmm lazily), or ``load`` one saved earlier. ``batch.table_parts`` turns it into the table builder's form
(``TableParts``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from os import PathLike

    from openmm import app


@dataclass(frozen=True)
class SystemParams:
    """One system. ``ff``: ``openmm_system.extract_amber_params``'s dict (numpy arrays, Python scalars, None for
    absent terms); ``restraints``: (quads (n_r, 4), theta0, tol, k) flat-bottom torsion restraints; ``com``:
    {wa, wb (n_atoms,), r0, k} or None; ``masses``: (n_atoms,) daltons, the System's particle masses (the
    integrator's; after hydrogen mass repartitioning, if any); ``constraints``: (pairs (n_c, 2), distances (n_c,) nm)
    or None; ``element_masses``: (n_atoms,) daltons or None, OpenMM's element masses of the topology's atoms
    (``element_masses``), the COM restraint's weights. Units: nm, kJ/mol, daltons, radians.

    The two masses differ even without repartitioning: OpenMM's element table (standard atomic weights, H 1.007947,
    C 12.01078, N 14.00672, O 15.99943) is not the Amber force fields' (H 1.008, C 12.01, N 14.01, O 16.00).
    ``openmm_build.add_com_restraint`` weights the COM restraint by the element masses, so composing a system from
    chains (``batch.join_table_parts``) needs them to give the same restraint.
    """

    ff: dict
    restraints: tuple
    com: dict | None
    masses: np.ndarray
    constraints: tuple | None
    element_masses: np.ndarray | None = None

    @property
    def n_atoms(self) -> int:
        return int(self.ff["n_atoms"])

    @classmethod
    def from_openmm(cls, system: Any, topology: app.Topology | None = None) -> SystemParams:
        """From an OpenMM ``System`` (GB99dms, ff14SBonlysc/GBn2 or ff14SB/OBC1, optionally with ``openmm_build``'s
        restraints) and its ``topology`` (for the element masses; None: none, and the system cannot take part in a
        COM restraint made by ``batch.join_table_parts``).
        """
        from . import openmm_system as om

        _require_openmm()
        masses = om.particle_masses(system)
        element = None if topology is None else element_masses(topology)
        if element is not None and len(element) != len(masses):
            raise ValueError(f"topology has {len(element)} atoms, the System {len(masses)} particles")
        return cls(
            ff=om.extract_amber_params(system),
            restraints=om.extract_flat_bottom_restraints(system),
            com=om.extract_com_restraint(system),
            masses=masses,
            constraints=om.distance_constraints(system) if system.getNumConstraints() else None,
            element_masses=element,
        )

    @classmethod
    def from_pdb(
        cls, pdb_path: str | PathLike, forcefield: str, **kwargs: Any
    ) -> tuple[SystemParams, app.Topology, np.ndarray]:
        """``(params, topology, positions_nm)`` from a PDB: ``openmm_build.build_system(pdb_path, forcefield,
        **kwargs)`` then ``from_openmm``.
        """
        from .openmm_build import build_system

        _require_openmm()
        system, topology, positions = build_system(pdb_path, forcefield, **kwargs)
        return cls.from_openmm(system, topology), topology, positions

    # ------------------------------------------------------------------ flat form: {name: array}
    def flat(self) -> dict:
        """Every present entry as ``{"ff/<key>" | "restraints/<i>" | "com/<key>" | "masses" | "constraints/<i>" |
        "element_masses": array}`` (absent ones left out); ``from_flat`` inverts it.
        """
        out = {f"ff/{k}": np.asarray(v) for k, v in self.ff.items() if v is not None}
        out.update({f"restraints/{i}": np.asarray(a) for i, a in enumerate(self.restraints)})
        if self.com is not None:
            out.update({f"com/{k}": np.asarray(v) for k, v in self.com.items()})
        out["masses"] = np.asarray(self.masses)
        if self.constraints is not None:
            out.update({f"constraints/{i}": np.asarray(a) for i, a in enumerate(self.constraints)})
        if self.element_masses is not None:
            out["element_masses"] = np.asarray(self.element_masses)
        return out

    @classmethod
    def from_flat(cls, flat: dict) -> SystemParams:
        from .openmm_system import ARRAY_KEYS

        group = lambda name: {k.split("/", 1)[1]: v for k, v in flat.items() if k.startswith(name + "/")}
        ff = dict.fromkeys(ARRAY_KEYS)
        for k, v in group("ff").items():  # scalars back to Python scalars, as extract_amber_params gives them
            ff[k] = v.item() if np.ndim(v) == 0 else v
        seq = lambda g: tuple(g[str(i)] for i in range(len(g)))
        return cls(
            ff=ff,
            restraints=seq(group("restraints")),
            com=group("com") or None,
            masses=flat["masses"],
            constraints=seq(group("constraints")) or None,
            element_masses=flat.get("element_masses"),
        )

    def save(self, path: str | PathLike) -> None:
        np.savez(path, **self.flat())

    @classmethod
    def load(cls, path: str | PathLike) -> SystemParams:
        with np.load(path) as f:
            return cls.from_flat({k: f[k] for k in f.files})


def _require_openmm() -> None:
    try:
        import openmm  # noqa: F401
    except ImportError as err:
        raise ImportError('building a system needs OpenMM: pip install "replix[openmm]"') from err


def element_masses(topology: app.Topology) -> np.ndarray:
    """(n_atoms,) daltons: OpenMM's element mass of every atom of ``topology`` (``atom.element.mass``, as
    ``openmm_build.add_com_restraint`` weights the COM restraint), not the force field's particle masses.

    Raises:
        ValueError: an atom has no element.
    """
    out = []
    for atom in topology.atoms():
        if atom.element is None:
            raise ValueError(f"atom {atom.index} ({atom.name}, residue {atom.residue.name}) has no element")
        out.append(atom.element.mass.value_in_unit(atom.element.mass.unit))  # as openmm_build.add_com_restraint
    return np.array(out)
