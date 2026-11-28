"""Build the OpenMM ``System`` replix simulates, with the chirality and omega restraints on by default.

Copied from md-runner's ``src/generate_remd.py`` (``get_system``, ``add_chirality_restraints``,
``add_omega_restraints``, ``validate_native_geometry`` and their helpers) so replix does not depend on it;
the two produce identical Systems. Angles are in degrees and force
constants in kcal/mol/rad^2 (generate_remd's config units). openmm is only imported inside the functions.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .openmm_system import COM_RESTRAINT_EXPR, FLAT_BOTTOM_TORSION_EXPR

if TYPE_CHECKING:
    from os import PathLike

    import openmm
    from jax.typing import ArrayLike
    from openmm import app

# (Calpha,N,C,Cbeta)/(Calpha,N,C,Halpha) improper convention: +35/-35 deg for L-amino acids in ideal
# tetrahedral geometry, independent of residue (generate_remd.CHIRALITY_PHI0).
CHIRALITY_PHI0_DEG = 35.0
KCAL_TO_KJ = 4.184
# name -> (ForceField files, default implicitSolventKappa in 1/nm). GB99dms (Greener, Chem. Sci. 2024,
# github.com/greener-group/GB99dms, MIT licence in forcefields/) holds protein and GBNeck2 solvent parameters in one
# file; it was trained at kappa = 0.7/nm (~100 mM salt at 300 K) and needs OpenMM >= 8.0.
FORCEFIELDS = {
    # ff14SB (OpenMM's amber14-all.xml) + OBC1 (implicit/obc1.xml), no salt: ManyPeptidesMD's force field.
    "ff14sb-obc1": (("amber14-all.xml", "implicit/obc1.xml"), None),
    "gb99dms": ((str(Path(__file__).parent / "forcefields" / "GB99dms.xml"),), 0.7),
    # ff14SBonlysc (ff99SB backbone torsions + ff14SB side chains; Nguyen et al. 2014's implicit-solvent choice) + GBn2
    # (OpenMM's implicit/gbn2.xml: GBNeck2 like GB99dms, mbondi3 radii, ACE surface term) at GB99dms' kappa.
    # forcefields/protein.ff14SBonlysc.xml is openmmforcefields'
    # conversion of AmberTools 24.8 leaprc.protein.ff14SBonlysc (MIT licence in forcefields/), checked against tleap
    # prmtops.
    "ff14sbonlysc": (
        (str(Path(__file__).parent / "forcefields" / "protein.ff14SBonlysc.xml"), "implicit/gbn2.xml"),
        0.7,
    ),
}


def _dihedral_angle(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Torsion angle (radians, OpenMM's atan2 convention) for four position vectors."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))


def _residue_atom_indices(residue: app.Residue) -> dict[str, int]:
    return {atom.name: atom.index for atom in residue.atoms()}


def _flat_bottom_torsion_force() -> openmm.CustomTorsionForce:
    import openmm

    force = openmm.CustomTorsionForce(FLAT_BOTTOM_TORSION_EXPR)
    force.addGlobalParameter("twopi", 2 * np.pi)
    force.addPerTorsionParameter("theta0")
    force.addPerTorsionParameter("tol")
    force.addPerTorsionParameter("k")
    return force


def chirality_entries(topology: app.Topology) -> list[tuple[str, tuple[int, int, int, int], float]]:
    """Stereocenter impropers as (kind, atom quad, theta0 rad): heavy-atom substituent at +35 deg, hydrogen
    substituent at -35 deg, for every Calpha (Gly skipped) and the Thr/Ile Cbeta.
    """
    phi0 = np.radians(CHIRALITY_PHI0_DEG)
    entries = []
    for residue in topology.residues():
        if residue.name == "GLY":
            continue
        atoms = _residue_atom_indices(residue)
        if not {"N", "CA", "C", "CB"} <= atoms.keys():
            continue
        entries.append(("CA", (atoms["CA"], atoms["N"], atoms["C"], atoms["CB"]), phi0))
        if "HA" in atoms:
            entries.append(("HA", (atoms["CA"], atoms["N"], atoms["C"], atoms["HA"]), -phi0))
        if residue.name == "THR" and {"OG1", "CG2"} <= atoms.keys():
            entries.append(("THR_CB", (atoms["CB"], atoms["CA"], atoms["OG1"], atoms["CG2"]), phi0))
            if "HB" in atoms:
                entries.append(("THR_HB", (atoms["CB"], atoms["CA"], atoms["OG1"], atoms["HB"]), -phi0))
        elif residue.name == "ILE" and {"CG1", "CG2"} <= atoms.keys():
            entries.append(("ILE_CB", (atoms["CB"], atoms["CA"], atoms["CG1"], atoms["CG2"]), phi0))
            if "HB" in atoms:
                entries.append(("ILE_HB", (atoms["CB"], atoms["CA"], atoms["CG1"], atoms["HB"]), -phi0))
    return entries


def omega_quads(topology: app.Topology, skip_pro: bool = False) -> list[tuple[int, int, int, int]]:
    """Backbone omega quads (CA_i, C_i, N_i+1, CA_i+1), optionally skipping X-Pro bonds. The caps' methyl carbons
    stand in for CA: ACE CH3 on the ACE-X1 bond, NME C (OpenMM's name for its methyl) on the Xn-NME bond; NHE (-NH2)
    has no heavy atom past N, so the Xn-NHE bond gets none.
    """
    quads = []
    for chain in topology.chains():
        residues = list(chain.residues())
        for res_i, res_j in zip(residues[:-1], residues[1:], strict=False):
            if skip_pro and res_j.name == "PRO":
                continue
            atoms_i, atoms_j = _residue_atom_indices(res_i), _residue_atom_indices(res_j)
            ca_i = atoms_i.get("CH3") if res_i.name == "ACE" else atoms_i.get("CA")
            ca_j = atoms_j.get("C") if res_j.name == "NME" else atoms_j.get("CA")
            if ca_i is None or ca_j is None or "C" not in atoms_i or "N" not in atoms_j:
                continue
            quads.append((ca_i, atoms_i["C"], atoms_j["N"], ca_j))
    return quads


def separate_chains(
    topology: app.Topology, positions_nm: ArrayLike, min_nm: float, step_nm: float = 0.05
) -> tuple[np.ndarray, float]:
    """``(positions, shift_nm)``: the last chain translated rigidly away from the others, along the line between their
    centres of mass (z if they coincide), in ``step_nm`` steps until no two atoms of different chains are closer than
    ``min_nm``. A rigid move keeps each chain's geometry and pulls apart any inter-chain ring spear. Unchanged (shift
    0) for one chain or chains already that far apart.
    """
    pos = np.array(positions_nm, dtype=float)
    chains = [[a.index for a in c.atoms()] for c in topology.chains()]
    if len(chains) < 2:
        return pos, 0.0
    rest, last = [i for c in chains[:-1] for i in c], chains[-1]
    axis = pos[last].mean(0) - pos[rest].mean(0)
    axis = axis / np.linalg.norm(axis) if np.linalg.norm(axis) > 1e-6 else np.array([0.0, 0.0, 1.0])
    shift = 0.0
    while np.linalg.norm(pos[rest][:, None] - (pos[last] + shift * axis)[None], axis=-1).min() < min_nm:
        shift += step_nm
    pos[last] += shift * axis
    return pos, shift


def validate_native_geometry(
    topology: app.Topology,
    positions_nm: ArrayLike,
    chirality_tol_deg: float = 15.0,
    omega_tol_deg: float = 30.0,
    allow_cis_pro: bool = False,
) -> None:
    """Raise if the starting structure is not all-L, all-trans omega (X-Pro included unless ``allow_cis_pro``: X-Pro
    omegas are unrestrained (add_omega_restraints), so cis-Pro is a valid state, e.g. after minimization).
    """
    pos = np.asarray(positions_nm, dtype=float)
    for kind, quad, theta0 in chirality_entries(topology):
        native = np.degrees(_dihedral_angle(*(pos[i] for i in quad)))
        if abs(native - np.degrees(theta0)) > chirality_tol_deg:
            raise ValueError(
                f"Native {kind} chirality improper is {native:.1f} deg, expected ~{np.degrees(theta0):.1f} deg -- "
                "structure may contain a D-amino acid or permuted atom ordering."
            )
    for quad in omega_quads(topology, skip_pro=allow_cis_pro):
        native = np.degrees(_dihedral_angle(*(pos[i] for i in quad)))
        if abs(abs(native) - 180.0) > omega_tol_deg:
            raise ValueError(
                f"Native omega dihedral is {native:.1f} deg, expected ~180 deg (trans) -- "
                "structure may contain a cis peptide bond (including X-Pro)."
            )


def add_chirality_restraints(
    system: openmm.System,
    topology: app.Topology,
    positions_nm: ArrayLike,
    tol_deg: float = 25.0,
    k_kcal: float = 576.5,
) -> None:
    """Flat-bottom impropers against Calpha and Thr/Ile Cbeta inversion (generate_remd.add_chirality_restraints)."""
    entries = chirality_entries(topology)
    if not entries:
        return
    pos = np.asarray(positions_nm, dtype=float)
    for kind, quad, theta0 in entries:  # a large deviation means permuted atom ordering: fail, don't warn
        native = np.degrees(_dihedral_angle(*(pos[i] for i in quad)))
        if abs(native - np.degrees(theta0)) > 15.0:
            raise ValueError(
                f"Native {kind} chirality improper is {native:.1f} deg, expected ~{np.degrees(theta0):.1f} deg -- "
                "check atom ordering for the offending residue."
            )
    force = _flat_bottom_torsion_force()
    for _, quad, theta0 in entries:
        force.addTorsion(*quad, [theta0, np.radians(tol_deg), k_kcal * KCAL_TO_KJ])
    system.addForce(force)


def add_omega_restraints(
    system: openmm.System, topology: app.Topology, tol_deg: float = 80.0, k_kcal: float = 576.5
) -> None:
    """Flat-bottom restraint at trans (pi) on every non-X-Pro omega (generate_remd.add_omega_restraints)."""
    quads = omega_quads(topology, skip_pro=True)
    if not quads:
        return
    force = _flat_bottom_torsion_force()
    for quad in quads:
        force.addTorsion(*quad, [np.pi, np.radians(tol_deg), k_kcal * KCAL_TO_KJ])
    system.addForce(force)


# COM restraint radius: COM_R0_FACTOR x (Rg_A + Rg_B), each chain's Rg the random-coil RG0_NM * n^RG_NU over its
# residues (caps included). Rg_A + Rg_B is the COM distance at which the chains touch. 2.3 is the factor the
# representative-set dimers ran at (as 3 x the pooled Rg, 2.27-2.38 x the sum over 4-20-residue chains), where chains
# never touched near the wall at any length or force field. Floored at
# COM_R0_MIN_NM (after the factor, so after any jitter): below it (equal-length capped dimers shorter than 4 residues,
# a capped 1mer with a partner under ~7) the random-coil Rg is extrapolated past the 4-20-residue chains it was checked
# on, the wall sits within about a Debye length of contact, and the concentration climbs past ~30 mM.
COM_R0_FACTOR, RG0_NM, RG_NU, COM_R0_MIN_NM = 2.3, 0.2, 0.6, 2.5


def com_restraint_r0(topology: app.Topology, factor: float = COM_R0_FACTOR) -> float | None:
    """Default flat-bottom radius (nm) of the two-chain COM restraint, ``max(factor * (Rg_A + Rg_B), COM_R0_MIN_NM)``
    (default factor COM_R0_FACTOR); None unless the topology has exactly two chains.
    """
    chains = list(topology.chains())
    if len(chains) != 2:
        return None
    return max(factor * sum(RG0_NM * len(list(c.residues())) ** RG_NU for c in chains), COM_R0_MIN_NM)


def legacy_com_restraint_r0(topology: app.Topology) -> float:
    """The default radius before 2026-10-29: 3 x the random-coil Rg of both chains' residues pooled, 3 * 0.2 * N^0.6.
    Used only to recognise runs started with it (run_simulation's resume check).
    """
    return 3 * RG0_NM * topology.getNumResidues() ** RG_NU


def add_com_restraint(
    system: openmm.System,
    topology: app.Topology,
    r0_nm: float | None = None,
    k: float = 1000.0,
    r0_factor: float = COM_R0_FACTOR,
) -> float | None:
    """Flat-bottom harmonic restraint 0.5*k*max(0, |COM_A - COM_B| - r0)^2 (k in kJ/mol/nm^2) between the two chains
    of a dimer, keeping them within a sphere of radius r0 (default ``com_restraint_r0``): a finite concentration,
    unbiased inside. COMs weighted by element masses, so hydrogen mass repartitioning leaves the Hamiltonian
    unchanged. No-op for one chain; returns r0, or None if nothing was added.
    """
    import openmm

    chains = [[a.index for a in c.atoms()] for c in topology.chains()]
    if len(chains) < 2:
        return None
    if len(chains) > 2:
        raise ValueError(f"COM restraint is defined for two chains, got {len(chains)}")
    r0_nm = com_restraint_r0(topology, r0_factor) if r0_nm is None else r0_nm
    atoms = list(topology.atoms())
    force = openmm.CustomCentroidBondForce(2, COM_RESTRAINT_EXPR)
    force.addPerBondParameter("r0")
    force.addPerBondParameter("k")
    for c in chains:
        force.addGroup(c, [atoms[i].element.mass.value_in_unit(atoms[i].element.mass.unit) for i in c])
    force.addBond([0, 1], [r0_nm, k])
    system.addForce(force)
    return r0_nm


def build_system(
    pdb_path: str | PathLike,
    forcefield: str,
    implicit_solvent_kappa: float | None = None,
    constraints: str | None = "HBonds",
    chirality_restraint: bool = True,
    chirality_tol_deg: float = 25.0,
    chirality_k_kcal: float = 576.5,
    omega_restraint: bool = True,
    omega_tol_deg: float = 80.0,
    omega_k_kcal: float = 576.5,
    hydrogen_mass: float | None = None,
    com_restraint: bool = False,
    com_r0_nm: float | None = None,
    com_k: float = 1000.0,
    com_r0_factor: float = COM_R0_FACTOR,
    allow_cis_pro: bool = False,
) -> tuple[Any, Any, np.ndarray]:
    """``(system, topology, positions_nm)`` from a PDB, as ``generate_remd.get_system`` builds it (CutoffNonPeriodic,
    2 nm cutoff, no COM restraint) but with the chirality and omega restraints on by default. The starting
    structure is validated (all-L, all-trans omega) first. ``constraints``: None or "HBonds";
    ``SystemParams.from_openmm`` reads them. ``hydrogen_mass`` (daltons): hydrogen mass
    repartitioning, OpenMM's ``createSystem(hydrogenMass=...)`` (mass moved from each hydrogen's heavy atom).
    ``forcefield``: a key of ``FORCEFIELDS`` ("gb99dms", "ff14sbonlysc" or "ff14sb-obc1"). ``implicit_solvent_kappa``
    (1/nm): Debye-Hueckel screening, None for the force field's default (0.7; none for "ff14sb-obc1").
    ``com_restraint``: for two chains, ``add_com_restraint`` with ``com_r0_nm`` / ``com_k`` / ``com_r0_factor`` (no-op
    for one chain). ``allow_cis_pro``: the structure check accepts a cis X-Pro omega (a minimized structure,
    ``validate_native_geometry``).
    """
    from openmm import app, unit

    pdb = app.PDBFile(str(pdb_path))
    topology = pdb.getTopology()
    positions = np.array(pdb.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    validate_native_geometry(topology, positions, allow_cis_pro=allow_cis_pro)
    system = create_system(
        topology,
        positions,
        forcefield,
        implicit_solvent_kappa=implicit_solvent_kappa,
        constraints=constraints,
        chirality_restraint=chirality_restraint,
        chirality_tol_deg=chirality_tol_deg,
        chirality_k_kcal=chirality_k_kcal,
        omega_restraint=omega_restraint,
        omega_tol_deg=omega_tol_deg,
        omega_k_kcal=omega_k_kcal,
        hydrogen_mass=hydrogen_mass,
        com_restraint=com_restraint,
        com_r0_nm=com_r0_nm,
        com_k=com_k,
        com_r0_factor=com_r0_factor,
    )
    return system, topology, positions


def create_system(
    topology: app.Topology,
    positions_nm: ArrayLike,
    forcefield: str,
    implicit_solvent_kappa: float | None = None,
    constraints: str | None = "HBonds",
    chirality_restraint: bool = True,
    chirality_tol_deg: float = 25.0,
    chirality_k_kcal: float = 576.5,
    omega_restraint: bool = True,
    omega_tol_deg: float = 80.0,
    omega_k_kcal: float = 576.5,
    hydrogen_mass: float | None = None,
    com_restraint: bool = False,
    com_r0_nm: float | None = None,
    com_k: float = 1000.0,
    com_r0_factor: float = COM_R0_FACTOR,
) -> openmm.System:
    """``build_system``'s System of an OpenMM ``topology`` (e.g. one chain of a PDB, via ``app.Modeller``), without
    its structure check (``validate_native_geometry``); ``positions_nm`` are read only by the chirality restraint's
    own check of the native impropers. The arguments are ``build_system``'s.
    """
    from openmm import app, unit

    if forcefield not in FORCEFIELDS:
        raise ValueError(f"Unknown forcefield {forcefield!r}; expected one of {list(FORCEFIELDS)}")
    forcefield_files, default_kappa = FORCEFIELDS[forcefield]
    kappa = default_kappa if implicit_solvent_kappa is None else implicit_solvent_kappa
    kappa_kw = {} if kappa is None else {"implicitSolventKappa": kappa / unit.nanometer}
    constraint_map = {None: None, "None": None, "HBonds": app.HBonds}
    if constraints not in constraint_map:
        raise ValueError(
            f"constraints {constraints!r} not supported; expected None or 'HBonds' (the SHAKE/RATTLE solver handles "
            "constrained bonds to hydrogens only)"
        )
    positions = np.asarray(positions_nm, dtype=float)
    system = app.ForceField(*forcefield_files).createSystem(
        topology,
        nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=2.0 * unit.nanometer,
        constraints=constraint_map[constraints],
        hydrogenMass=None if hydrogen_mass is None else hydrogen_mass * unit.amu,
        **kappa_kw,
    )
    if chirality_restraint:
        add_chirality_restraints(system, topology, positions, chirality_tol_deg, chirality_k_kcal)
    if omega_restraint:
        add_omega_restraints(system, topology, omega_tol_deg, omega_k_kcal)
    if com_restraint:
        add_com_restraint(system, topology, com_r0_nm, com_k, com_r0_factor)
    return system
