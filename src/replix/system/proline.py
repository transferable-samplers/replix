"""X-Pro cis/trans starting states: find the X-Pro peptide bonds of a topology, draw each one cis with probability
``P_CIS[X]`` (X the residue before the proline), and set the drawn bonds to omega = 0 by rigidly rotating the smaller
side of the chain about the C-N bond. A rigid rotation of one side keeps every bond length, angle, chirality and every
other omega; only contacts between the two sides change (minimize afterwards).

In idealized builds (e.g. WDS_NEW_DATASET_PDBS) the flip lands X's side chain on the Pro CA for every X in F/H/N/W/Y
(heavy atoms 0.05-0.07 nm apart; the other X never come closer than ~0.18 nm), so ``flip_cis`` retries a clashing flip
with X's chi1 turned by 120 and 240 deg (and, for aromatic X, each of those with chi2 turned by 180 deg), and rejects
the
flip (the bond stays trans) only if every try clashes or a bond ends up through a ring (``ring_spears``). With chi1
alone 3 of 26 W-Pro flips were rejected (12%, so P_cis 0.377 -> ~0.33), and 2 of 205 P-Pro; every other X passed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .build import _dihedral_angle, _residue_atom_indices

if TYPE_CHECKING:
    from jax.typing import ArrayLike
    from openmm import app

# P(cis) of the X-Pro bond by residue X, from Reimer, Scherer, Drewello, Kruber, Schutkowski & Fischer, "Side-chain
# Effects on Peptidyl-prolyl cis/trans Isomerisation", J. Mol. Biol. 279, 449-460 (1998).
P_CIS = {
    "A": 0.077,
    "R": 0.072,
    "N": 0.116,
    "D": 0.073,
    "C": 0.087,
    "Q": 0.115,
    "E": 0.090,
    "G": 0.137,
    "H": 0.095,
    "I": 0.120,
    "L": 0.120,
    "K": 0.068,
    "M": 0.100,
    "F": 0.230,
    "P": 0.060,
    "S": 0.103,
    "T": 0.094,
    "W": 0.377,
    "Y": 0.240,
    "V": 0.104,
}
ONE_LETTER = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "ASH": "D",
    "CYS": "C",
    "CYX": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLH": "E",
    "GLY": "G",
    "HIS": "H",
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "LYN": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}
BACKBONE = {"N", "H", "H1", "H2", "H3", "CA", "HA", "HA2", "HA3", "C", "O", "OXT", "CB"}
AROMATIC = {"F", "Y", "W", "H"}  # chi2 also turned by 180 deg when a flip clashes
CLASH_NM = 0.15  # heavy atoms more than 3 bonds apart


class XProBond(NamedTuple):
    label: str  # e.g. "I2-P3"
    p_cis: float  # P_CIS[X]
    quad: tuple  # omega atoms (CA_i, C_i, N_j, CA_j)
    side: np.ndarray  # atoms rotated by the flip: the smaller of residues <= i and residues >= j of the chain
    chi_axis: tuple | None  # (CA, CB) of X, None for Gly/Ala/Pro
    chi_atoms: np.ndarray  # X's side-chain atoms beyond CB (turned about chi_axis)
    chi2_axis: tuple | None  # (CB, CG) of an aromatic X, else None
    chi2_atoms: np.ndarray  # X's side-chain atoms beyond CG (turned about chi2_axis)


def xpro_bonds(topology: app.Topology) -> list[XProBond]:
    """The X-Pro bonds (X a standard residue) of ``topology``, as ``XProBond``."""
    bonds = []
    for chain in topology.chains():
        residues = list(chain.residues())
        for k in range(len(residues) - 1):
            res_i, res_j = residues[k], residues[k + 1]
            if res_j.name != "PRO" or res_i.name not in ONE_LETTER:
                continue
            ai, aj = _residue_atom_indices(res_i), _residue_atom_indices(res_j)
            up = [a.index for r in residues[: k + 1] for a in r.atoms()]
            down = [a.index for r in residues[k + 1 :] for a in r.atoms()]
            x = ONE_LETTER[res_i.name]
            chi_atoms = np.array([i for n, i in ai.items() if n not in BACKBONE], int)
            chi_axis = (ai["CA"], ai["CB"]) if len(chi_atoms) and x != "P" else None
            chi2_atoms = np.array(
                [i for n, i in ai.items() if n not in BACKBONE and n != "CG" and not n.startswith("HB")], int
            )
            chi2_axis = (ai["CB"], ai["CG"]) if x in AROMATIC else None
            bonds.append(
                XProBond(
                    f"{x}{k + 1}-P{k + 2}",
                    P_CIS[x],
                    (ai["CA"], ai["C"], aj["N"], aj["CA"]),
                    np.array(min(up, down, key=len)),
                    chi_axis,
                    chi_atoms,
                    chi2_axis,
                    chi2_atoms,
                )
            )
    return bonds


def _rotate(x: ArrayLike, atoms: ArrayLike | Sequence[int], a: int, b: int, angle: float) -> np.ndarray:
    """``x`` with ``atoms`` rotated by ``angle`` (rad, right-handed) about the axis from x[a] to x[b]."""
    x = np.array(x, dtype=float)
    axis = (x[b] - x[a]) / np.linalg.norm(x[b] - x[a])
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    x[atoms] = (x[atoms] - x[a]) @ R.T + x[a]
    return x


def set_omega(
    positions_nm: ArrayLike, quad: tuple[int, int, int, int], side: ArrayLike | Sequence[int], target_rad: float
) -> np.ndarray:
    """Copy of ``positions_nm`` with the omega of ``quad`` set to ``target_rad`` by rotating the atoms ``side`` (all
    on one side of the C-N bond quad[1]-quad[2]) about that bond.
    """
    _, c, n, _ = quad
    delta = target_rad - _dihedral_angle(*(np.asarray(positions_nm)[i] for i in quad))
    if quad[0] in side:  # rotating the C side by -delta changes omega by +delta
        delta = -delta
    return _rotate(positions_nm, side, c, n, delta)


def omegas(positions_nm: ArrayLike, bonds: Sequence[XProBond]) -> np.ndarray:
    """Omega (rad) of each X-Pro bond of ``xpro_bonds``."""
    x = np.asarray(positions_nm, dtype=float)
    return np.array([_dihedral_angle(*(x[i] for i in b.quad)) for b in bonds])


def far_heavy_pairs(topology: app.Topology) -> np.ndarray:
    """(n, n) bool: both atoms heavy and more than 3 bonds apart."""
    n = topology.getNumAtoms()
    adj = np.zeros((n, n), bool)
    for b in topology.bonds():
        adj[b[0].index, b[1].index] = adj[b[1].index, b[0].index] = True
    near = np.eye(n, dtype=bool)
    for _ in range(3):
        near |= (near.astype(int) @ adj.astype(int)) > 0
    heavy = np.array([a.element is not None and a.element.symbol != "H" for a in topology.atoms()])
    return ~near & np.outer(heavy, heavy)


def clashes(positions_nm: ArrayLike, far: np.ndarray) -> set[tuple[int, int]]:
    """Set of heavy-atom pairs (i < j) more than 3 bonds apart and closer than CLASH_NM."""
    x = np.asarray(positions_nm, dtype=float)
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    return set(zip(*np.nonzero(np.triu(far & (d < CLASH_NM), 1)), strict=False))


def flip_cis(
    topology: app.Topology,
    positions_nm: ArrayLike,
    bonds: Sequence[XProBond],
    cis: ArrayLike | Sequence[bool],
    far: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Set the bonds where ``cis`` is True to omega = 0, one at a time. A flip that makes a new clash (``clashes``,
    against the structure before it) or a new ring spear is retried with X's chi1 turned by 120 and then 240 deg, then
    (aromatic X) with chi2 turned by 180 deg at each chi1 turn, and rejected (left trans) if every try fails. Returns
    (positions, accepted (n_bonds,) bool, side-chain turn per bond: chi1 deg 0/120/240, plus 1000 if chi2 was turned
    by 180, -1 where not flipped).
    """
    far = far_heavy_pairs(topology) if far is None else far
    x = np.asarray(positions_nm, dtype=float)
    accepted, turn = np.zeros(len(bonds), bool), np.full(len(bonds), -1)
    for k, (b, c) in enumerate(zip(bonds, cis, strict=False)):
        if not c:
            continue
        before_clash, before_spear = clashes(x, far), set(ring_spears(topology, x))
        chi1 = (0, 120, 240) if b.chi_axis is not None else (0,)
        chi2 = (0, 180) if b.chi2_axis is not None else (0,)
        for t2 in chi2:
            for t1 in chi1:
                y = _rotate(x, b.chi2_atoms, *b.chi2_axis, np.pi) if t2 else x  # chi2 first: its axis moves with chi1
                y = _rotate(y, b.chi_atoms, *b.chi_axis, np.radians(t1)) if t1 else y
                y = set_omega(y, b.quad, b.side, 0.0)
                if clashes(y, far) <= before_clash and set(ring_spears(topology, y)) <= before_spear:
                    x, accepted[k], turn[k] = y, True, t1 + (1000 if t2 else 0)
                    break
            if accepted[k]:
                break
    return x, accepted, turn


RINGS = {  # residue -> ring atom cycles
    "PHE": [("CG", "CD1", "CE1", "CZ", "CE2", "CD2")],
    "TYR": [("CG", "CD1", "CE1", "CZ", "CE2", "CD2")],
    "TRP": [("CG", "CD1", "NE1", "CE2", "CD2"), ("CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3")],
    "HIS": [("CG", "ND1", "CE1", "NE2", "CD2")],
    "HID": [("CG", "ND1", "CE1", "NE2", "CD2")],
    "HIE": [("CG", "ND1", "CE1", "NE2", "CD2")],
    "HIP": [("CG", "ND1", "CE1", "NE2", "CD2")],
    "PRO": [("N", "CA", "CB", "CG", "CD")],
}


def ring_spears(topology: app.Topology, positions_nm: ArrayLike) -> list[tuple[str, str]]:
    """Bonds that pass through a ring (Phe/Tyr/Trp/His/Pro), as (bond label, ring label): segment-triangle tests
    against each ring's fan of triangles about its centroid, bonds sharing an atom with the ring skipped. A rigid
    flip (``set_omega``) can thread one side of the chain through a ring of the other; minimization and MD cannot undo
    that, so it has to be caught before the run.
    """
    x = np.asarray(positions_nm, dtype=float)
    atoms = list(topology.atoms())
    label = lambda i: f"{atoms[i].residue.name}{atoms[i].residue.index + 1}:{atoms[i].name}"
    bonds = np.array([(b[0].index, b[1].index) for b in topology.bonds()])
    rings = []
    for res in topology.residues():
        names = _residue_atom_indices(res)
        for cycle in RINGS.get(res.name, []):
            if set(cycle) <= names.keys():
                rings.append(([names[n] for n in cycle], f"{res.name}{res.index + 1}"))
    found = []
    p, q = x[bonds[:, 0]], x[bonds[:, 1]]
    d = q - p
    for idx, ring_label in rings:
        keep = ~np.isin(bonds, idx).any(1)
        ctr = x[idx].mean(0)
        hit = np.zeros(len(bonds), bool)
        for a, b in zip(idx, idx[1:] + idx[:1], strict=False):  # Moller-Trumbore, segment parameter t in [0, 1]
            e1, e2 = x[a] - ctr, x[b] - ctr
            h = np.cross(d, e2)
            det = h @ e1
            ok = np.abs(det) > 1e-12
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            s = p - ctr
            u = inv * np.einsum("ij,ij->i", s, h)
            qv = np.cross(s, e1)
            v = inv * np.einsum("ij,ij->i", d, qv)
            t = inv * (qv @ e2)
            hit |= ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)
        for k in np.flatnonzero(hit & keep):
            found.append((f"{label(bonds[k, 0])}-{label(bonds[k, 1])}", ring_label))
    return found
