"""Geometry helpers on a topology and its positions (numpy, host side): torsion angles, rigid rotations about a bond
and the check for bonds threaded through rings.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from jax.typing import ArrayLike
    from openmm import app


def dihedral_angle(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Torsion angle (radians, OpenMM's atan2 convention) for four position vectors."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))


def residue_atom_indices(residue: app.Residue) -> dict[str, int]:
    return {atom.name: atom.index for atom in residue.atoms()}


def rotate_about_bond(x: ArrayLike, atoms: ArrayLike | Sequence[int], a: int, b: int, angle: float) -> np.ndarray:
    """``x`` with ``atoms`` rotated by ``angle`` (rad, right-handed) about the axis from x[a] to x[b]."""
    x = np.array(x, dtype=float)
    axis = (x[b] - x[a]) / np.linalg.norm(x[b] - x[a])
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    x[atoms] = (x[atoms] - x[a]) @ R.T + x[a]
    return x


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
    against each ring's fan of triangles about its centroid, bonds sharing an atom with the ring skipped.
    Minimization or a hot anneal can thread a bond through a ring; nothing afterwards undoes that, so it has to be
    caught before the run.
    """
    x = np.asarray(positions_nm, dtype=float)
    atoms = list(topology.atoms())
    label = lambda i: f"{atoms[i].residue.name}{atoms[i].residue.index + 1}:{atoms[i].name}"
    bonds = np.array([(b[0].index, b[1].index) for b in topology.bonds()])
    rings = []
    for res in topology.residues():
        names = residue_atom_indices(res)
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
