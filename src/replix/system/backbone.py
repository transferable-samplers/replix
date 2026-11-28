"""Starting backbone for production runs: tleap builds every chain fully extended (phi = psi = 180), where a residue's
side chain overlaps the next residue (a proline's ring CD on its N, an NME methyl, ...); minimizing such a start
occasionally jams a proline CA flat (HA pushed into the N-CA-C plane) or pushes an omega toward cis, which the
post-minimization geometry check rejects. ``set_backbone`` resets every residue's phi / psi (default polyproline II,
phi -75, psi 145; a proline keeps its ring-fixed phi) by rigid rotations of the rest of the chain about the N-CA /
CA-C bonds: bond lengths, angles, omegas, side chains and stereochemistry unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .build import _dihedral_angle, _residue_atom_indices
from .proline import _rotate

if TYPE_CHECKING:
    from jax.typing import ArrayLike
    from openmm import app

PPII_PHI_DEG, PPII_PSI_DEG = -75.0, 145.0


def _bond_graph(topology: app.Topology) -> list[set[int]]:
    adj = [set() for _ in range(topology.getNumAtoms())]
    for a, b in topology.bonds():
        adj[a.index].add(b.index)
        adj[b.index].add(a.index)
    return adj


def _near_mask(adj: list[set[int]], min_bonds: int) -> np.ndarray:
    """(n, n) bool: pairs fewer than ``min_bonds`` bonds apart (self included)."""
    n = len(adj)
    near = np.zeros((n, n), bool)
    for i in range(n):
        front, seen = {i}, {i}
        for _ in range(min_bonds - 1):
            front = {k for j in front for k in adj[j]} - seen
            seen |= front
        near[i, list(seen)] = True
    return near


def _side(adj: list[set[int]], a: int, b: int) -> list[int] | None:
    """Atoms reachable from b without crossing the a-b bond (b included); None if a is reachable (a ring bond)."""
    seen, stack = {b}, [b]
    while stack:
        i = stack.pop()
        for j in adj[i]:
            if i == b and j == a:
                continue
            if j == a:
                return None
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return sorted(seen)


def backbone_torsions(topology: app.Topology) -> list[tuple[str, tuple[int, int, int, int]]]:
    """[(kind, quad)] for every defined phi (C_{i-1}, N, CA, C) and psi (N, CA, C, N_{i+1}) of standard residues
    (caps supply C_{i-1} / N_{i+1}; a charged terminus has no phi / psi on its open side). Proline phi included
    (``set_backbone`` leaves it).
    """
    out = []
    for chain in topology.chains():
        res = list(chain.residues())
        for k, r in enumerate(res):
            at = _residue_atom_indices(r)
            if not {"N", "CA", "C"} <= at.keys():
                continue
            prev = _residue_atom_indices(res[k - 1]) if k > 0 else {}
            nxt = _residue_atom_indices(res[k + 1]) if k + 1 < len(res) else {}
            if "C" in prev:
                out.append(("phi" if r.name != "PRO" else "phi_pro", (prev["C"], at["N"], at["CA"], at["C"])))
            if "N" in nxt:
                out.append(("psi", (at["N"], at["CA"], at["C"], nxt["N"])))
    return out


def set_backbone(
    topology: app.Topology, positions_nm: ArrayLike, phi_deg: float = PPII_PHI_DEG, psi_deg: float = PPII_PSI_DEG
) -> np.ndarray:
    """Copy of ``positions_nm`` with every phi / psi set (proline phi kept), rotating the C-terminal side of each
    bond. In chain order, so each rotation carries the residues already set downstream rigidly.
    """
    x = np.array(positions_nm, dtype=float)
    adj = _bond_graph(topology)
    for kind, q in backbone_torsions(topology):
        if kind == "phi_pro":
            continue
        target = np.radians(phi_deg if kind == "phi" else psi_deg)
        side = _side(adj, q[1], q[2])
        if side is None:
            continue
        delta = target - _dihedral_angle(*(x[i] for i in q))
        if q[0] in side:
            delta = -delta
        x = _rotate(x, side, q[1], q[2], delta)
    return x


def closest_far_pair(topology: app.Topology, positions_nm: ArrayLike, min_bonds: int = 4) -> tuple[float, int, int]:
    """(distance nm, i, j) of the closest pair of atoms at least ``min_bonds`` bonds apart (or in different chains)."""
    x = np.asarray(positions_nm, dtype=float)
    adj = _bond_graph(topology)
    near = _near_mask(adj, min_bonds)
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    d[near] = np.inf
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return float(d[i, j]), int(i), int(j)


# side-chain chi1 / chi2: (rotated bond's far atom names, 4th atom names), first present wins
_CHI = [(("CB",), ("CG", "CG1", "OG", "OG1", "SG")), (("CG", "CG1"), ("CD", "CD1", "OD1", "ND1", "SD"))]
_AROMATIC = {"PHE", "TYR", "TRP", "HIS", "HIE", "HID", "HIP"}


def chi_quads(topology: app.Topology) -> dict[int, list[tuple[int, int, int, int]]]:
    """{residue index: [chi1 quad, chi2 quad (if any)]} for standard non-Pro residues with a side chain past CB."""
    out = {}
    for r in topology.residues():
        if r.name == "PRO":
            continue
        at = _residue_atom_indices(r)
        prev = ("N", "CA")
        quads = []
        for far, fourth in _CHI:
            b = next((n for n in far if n in at), None)
            d = next((n for n in fourth if n in at), None)
            if b is None or d is None or not all(n in at for n in prev):
                break
            quads.append((at[prev[0]], at[prev[1]], at[b], at[d]))
            prev = (prev[1], b)
        if quads:
            out[r.index] = quads
    return out


def relieve_side_chains(
    topology: app.Topology, positions_nm: ArrayLike, target_nm: float = 0.15, rounds: int = 4, min_bonds: int = 4
) -> np.ndarray:
    """Copy of ``positions_nm`` with side-chain rotamers (chi1 in -60/180/60, chi2 in -60/180/60, +-90 for aromatic
    rings) chosen, residue by residue, to maximize the closest distance of the residue's side chain to atoms at least
    ``min_bonds`` bonds away in the same chain (other chains are ignored: run_simulation moves them apart with
    build.separate_chains before minimizing), for residues with such a contact below ``target_nm``; a few rounds, as
    one residue's choice changes its neighbours' room. Rigid rotations about CA-CB / CB-CG: bonds, angles, chirality
    unchanged.
    """
    x = np.array(positions_nm, dtype=float)
    adj = _bond_graph(topology)
    near = _near_mask(adj, min_bonds)
    chain = np.array([a.residue.chain.index for a in topology.atoms()])
    near |= chain[:, None] != chain[None]  # intra-chain only: run_simulation separates the chains before minimizing
    names = {r.index: r.name for r in topology.residues()}
    chis = chi_quads(topology)
    sides = {ri: [_side(adj, q[1], q[2]) for q in qs] for ri, qs in chis.items()}

    def room(xx: np.ndarray, atoms: list[int]) -> float:
        d = np.linalg.norm(xx[atoms][:, None] - xx[None], axis=-1)
        d[near[atoms]] = np.inf
        return d.min()

    def set_chi(xx: np.ndarray, q: tuple[int, int, int, int], side: list[int], target: float) -> np.ndarray:
        delta = np.radians(target) - _dihedral_angle(*(xx[i] for i in q))
        if q[0] in side:
            delta = -delta
        return _rotate(xx, side, q[1], q[2], delta)

    for _ in range(rounds):
        changed = False
        for ri, qs in chis.items():
            if any(s is None for s in sides[ri]):
                continue
            moving = sides[ri][0]
            if room(x, moving) >= target_nm:
                continue
            chi2_opts = ([90.0, -90.0] if names[ri] in _AROMATIC else [-60.0, 180.0, 60.0]) if len(qs) > 1 else [None]
            best, best_room = None, room(x, moving)
            for c1 in (-60.0, 180.0, 60.0):
                for c2 in chi2_opts:
                    y = set_chi(x, qs[0], sides[ri][0], c1)
                    if c2 is not None:
                        y = set_chi(y, qs[1], sides[ri][1], c2)
                    r_ = room(y, moving)
                    if r_ > best_room + 1e-6:
                        best, best_room = y, r_
            if best is not None:
                x, changed = best, True
        if not changed:
            break
    return x


def production_start(topology: app.Topology, positions_nm: ArrayLike) -> np.ndarray:
    """PPII backbone, then side-chain rotamers relieved: the start run_simulation minimizes."""
    return relieve_side_chains(topology, set_backbone(topology, positions_nm))
