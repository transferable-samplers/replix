"""Bonded terms: harmonic bonds, harmonic angles, periodic torsions and flat-bottom torsion restraints (the chirality
and omega restraints of ``openmm_build``), as energy and analytic gradient of one conformation.

    make_bonded(spec, acc, esum) -> bonded(t, pos) -> (energy, gradient (n_atoms, 3))
        spec.bonded == "xla"     bonded_xla      per-term gradient rows, gathered per atom
        spec.bonded == "pallas"  bonded_pallas   one fused GPU kernel (float32 compute)

Both evaluate the same per-term formulas, written side by side below for each term (``bonds_xla`` / ``bond_pallas``,
``angles_xla`` / ``angle_pallas``, ``torsions_xla`` / ``quad_pallas``); they differ in how a term's gradient reaches
its atoms, which is why the terms share one driver per backend instead of a file each:

* XLA (``bonded_xla``): every term writes its gradient on each of its atoms as a row; one precomputed gather table
  then sums, per atom, the rows it appears in (no scatter). Torsions that share an atom quadruple (several
  periodicities) evaluate the dihedral once.
* Pallas (``bonded_pallas``): XLA runs the above as ~27 kernels that write every per-term gradient row to memory and
  gather them back (100 MB per call for 553 replicas of 120 atoms, a third of an 8-mer REMD step on an L40S). The
  kernel instead lists the terms an atom belongs to (and its role in each) in fixed-width "virtual rows" of ``W``
  slots (an atom with more terms of a kind gets several rows), recomputes each term's gradient on that atom directly
  and sums along the row, so only one partial gradient per virtual row leaves the kernel, and a small gather table
  adds an atom's rows. No scatter, no atomics: deterministic. A bond is evaluated twice, an angle three times and a
  torsion quad four times, which costs little next to the memory traffic saved. Each term's energy is counted on its
  first atom's slot. The periodic torsions of one quad (up to 11 terms in GB99dms / ff14SBonlysc, periodicities 1-6)
  are folded into one Fourier series sum_n (c_n cos n phi + s_n sin n phi) + e0, evaluated from cos phi, sin phi by
  the angle-addition recurrence: no transcendental beyond sqrt (``atan2`` only for the restraint quads). Same energy
  and forces as the XLA path up to float32 rounding.

Tables: ``bonded_parts`` (a system's or a chain's terms, unpadded; parts concatenate), ``bonded_tables`` (XLA, padded
to a batch's sizes: padding terms are zero-force-constant copies of a real term, left out of the gather table) and,
for Pallas, ``bonded_slots`` built from them and from the parts' cached virtual rows (``slot_parts``), padded to slot
sizes that depend on every system of the batch.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from .util import as_float, next_pow2, pad_rows

if TYPE_CHECKING:
    from .energy import EnergySpec

# Pallas launch: slots per virtual row (angles and quads; bonds use one row of WB per atom), slot columns per
# inner-loop chunk (wider chunks spill registers), warps, virtual rows per program. RB: a replica's rows spread over
# several programs; one program per replica left most of the GPU idle for large systems with few replicas: 210
# replicas of a 552-atom dimer 282 -> 73 us on an L40S (8-mer, 1111 replicas: 85 -> 77 us; CIPQ, 3906: 129 -> 116 us)
W = 8
WB = 4
C = 2
NUM_WARPS = 2
RB = 128
_PI = float(np.pi)


# ================================================================================================ handoff
def make_bonded(
    spec: EnergySpec, acc: np.dtype, esum: Callable[[jax.Array], jax.Array]
) -> Callable[[dict, jax.Array], tuple[jax.Array, jax.Array]]:
    """``bonded(t, pos) -> (energy, gradient)`` for ``spec.bonded``: "xla" (``bonded_xla`` on ``bonded_tables``) or
    "pallas" (``bonded_pallas`` on the ``slots`` table). ``acc``: energy accumulation dtype; ``esum``: the XLA path's
    energy reduction in it.
    """
    n_uq = spec.n_torsion_quads
    if spec.bonded == "pallas":
        return lambda t, pos: bonded_pallas(t["slots"], pos, n_uq, acc.name)

    def bonded(t: dict, pos: jax.Array) -> tuple[jax.Array, jax.Array]:
        e_ba, e_tors, e_restr, g = bonded_xla(t, pos, n_uq, esum)
        return e_ba + e_tors + e_restr, g

    return bonded


# ================================================================================================ the terms
# Each term twice: XLA on whole arrays of terms (per-term energies and gradient rows), Pallas on one block of slots
# (term index ``b`` / ``a`` / ``q`` and the atom's ``role`` in it, ``ok`` False on empty slots): the gradient on the
# slot's atom and the term's energy. Pallas helpers: positions are (3, n_atoms) refs, vectors lists of 3 components.
def _X(x_ref: Any, idx: jax.Array) -> list[jax.Array]:
    return [x_ref[c, idx] for c in range(3)]


def _sub(u: list[jax.Array], w: list[jax.Array]) -> list[jax.Array]:
    return [u[c] - w[c] for c in range(3)]


def _dot(u: list[jax.Array], w: list[jax.Array]) -> jax.Array:
    return u[0] * w[0] + u[1] * w[1] + u[2] * w[2]


def _cross(u: list[jax.Array], w: list[jax.Array]) -> list[jax.Array]:
    return [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]


# ------------------------------------------------------------------------------------------------ bonds
# E = 0.5 k (r - r0)^2, r = |x_j - x_i|; dE/dx_j = k (r - r0) / r (x_j - x_i), dE/dx_i its negative.
def bonds_xla(t: dict, pos: jax.Array) -> tuple[jax.Array, jax.Array]:
    """(energy per bond, gradient on atom j; atom i gets the negative)."""
    bond_k, bond_r0 = t["bond_k"], t["bond_r0"]
    d = pos[t["bond_j"]] - pos[t["bond_i"]]
    r = jnp.sqrt((d * d).sum(-1))
    return 0.5 * bond_k * (r - bond_r0) ** 2, (bond_k * (r - bond_r0) / r)[:, None] * d


def bond_pallas(
    x_ref: Any, i_ref: Any, p_ref: Any, b: jax.Array, role: jax.Array, ok: jax.Array
) -> tuple[list[jax.Array], jax.Array]:
    """(gradient on atom ``role`` (0: i, 1: j) of bond ``b``, the bond's energy)."""
    xi, xj = _X(x_ref, i_ref[0, b]), _X(x_ref, i_ref[1, b])
    k, r0 = p_ref[0, b], p_ref[1, b]
    d = _sub(xj, xi)
    r = jnp.sqrt(jnp.where(ok, _dot(d, d), 1.0))
    coef = k * (r - r0) / r * jnp.where(role == 0, -1.0, 1.0)
    return [coef * d[c] for c in range(3)], 0.5 * k * (r - r0) ** 2


# ------------------------------------------------------------------------------------------------ angles
# E = 0.5 k (theta - theta0)^2 at the vertex b of a-b-c. theta and its gradient from n = ra x rc (ra = a - b,
# rc = c - b): accurate to epsilon / sin(theta) near 0 and 180 deg, where arccos(cos) and 1 - cos^2 lose
# ~epsilon / sin(theta)^2 (in float32, 0.5 relative force error at 179.9 deg). The gradients on a and c lie in the
# plane, perpendicular to their arm, away from the other; b gets minus their sum. Exactly linear: no plane, no force.
def angles_xla(t: dict, pos: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(energy per angle, gradient on atom a, gradient on atom c; atom b gets minus their sum)."""
    angle_k, angle_t0 = t["angle_k"], t["angle_t0"]
    ra, rc = pos[t["ang_a"]] - pos[t["ang_b"]], pos[t["ang_c"]] - pos[t["ang_b"]]
    n = jnp.cross(ra, rc)
    s = jnp.sqrt((n * n).sum(-1))
    theta = jnp.arctan2(s, (ra * rc).sum(-1))
    coef = angle_k * (theta - angle_t0) / jnp.where(s > 0, s, 1.0)
    ga = (coef / (ra * ra).sum(-1))[:, None] * jnp.cross(ra, n)
    gc = (coef / (rc * rc).sum(-1))[:, None] * jnp.cross(n, rc)
    return 0.5 * angle_k * (theta - angle_t0) ** 2, ga, gc


def angle_pallas(
    x_ref: Any, i_ref: Any, p_ref: Any, a: jax.Array, role: jax.Array, ok: jax.Array
) -> tuple[list[jax.Array], jax.Array]:
    """(gradient on atom ``role`` (0: a, 1: b, 2: c) of angle ``a``, the angle's energy)."""
    pa, pb, pc = _X(x_ref, i_ref[0, a]), _X(x_ref, i_ref[1, a]), _X(x_ref, i_ref[2, a])
    k, t0 = p_ref[0, a], p_ref[1, a]
    ra, rc = _sub(pa, pb), _sub(pc, pb)
    n = _cross(ra, rc)
    s = jnp.sqrt(_dot(n, n))
    theta = jnp.arctan2(s, _dot(ra, rc))
    coef = k * (theta - t0) / jnp.where(ok & (s > 0), s, 1.0)
    ca, cc = coef / jnp.where(ok, _dot(ra, ra), 1.0), coef / jnp.where(ok, _dot(rc, rc), 1.0)
    ua, uc = _cross(ra, n), _cross(n, rc)
    ga = [ca * ua[c] for c in range(3)]
    gc = [cc * uc[c] for c in range(3)]
    g = [jnp.where(role == 0, ga[c], jnp.where(role == 1, -(ga[c] + gc[c]), gc[c])) for c in range(3)]
    return g, 0.5 * k * (theta - t0) ** 2


# ------------------------------------------------------------------------------------------------ torsions + restraints
# One dihedral phi per atom quadruple (OpenMM's sign convention), its gradient on the four atoms after Blondel &
# Karplus 1996 (F = p0 - p1, G = p1 - p2, H = p3 - p2, A = F x G, B = H x G). Periodic torsions of the quad:
# E = sum k (1 + cos(n phi - phase)). Flat-bottom restraints (quads after the torsion quads):
# E = 0.5 k max(0, min(d, 2 pi - d) - tol)^2, d = |phi - phi0|.
def _dihedral_and_grad(
    pos: jax.Array, quads: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Dihedral and its gradient with respect to the four atoms of each quad."""
    p0, p1, p2, p3 = pos[quads[:, 0]], pos[quads[:, 1]], pos[quads[:, 2]], pos[quads[:, 3]]
    F, G, H = p0 - p1, p1 - p2, p3 - p2
    A, B = jnp.cross(F, G), jnp.cross(H, G)
    g_norm = jnp.sqrt((G * G).sum(-1))
    a2, b2 = (A * A).sum(-1), (B * B).sum(-1)
    phi = jnp.arctan2((jnp.cross(B, A) * G).sum(-1) / g_norm, (A * B).sum(-1))
    a = (g_norm / a2)[:, None] * A
    b = (g_norm / b2)[:, None] * B
    fg = ((F * G).sum(-1) / (a2 * g_norm))[:, None] * A
    hg = ((H * G).sum(-1) / (b2 * g_norm))[:, None] * B
    return phi, (-a, a + fg - hg, -b - fg + hg, b)


def torsions_xla(
    t: dict, pos: jax.Array, n_uq: int
) -> tuple[jax.Array, jax.Array, jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    """(energy per periodic-torsion term (quads, periodicities), energy per restraint, dE/dphi per quad (quads, 1),
    dphi/dx of the four atoms). ``n_uq``: number of torsion quads (the restraint quads follow them).
    """
    tk, tn, r_k = t["tk"], t["tn"], t["r_k"]
    phi, dphi = _dihedral_and_grad(pos, t["quads"])
    ph = phi[:n_uq, None]
    arg = tn * ph - t["tph"]
    e_tors = tk * (1.0 + jnp.cos(arg))
    de_dphi = (-tk * tn * jnp.sin(arg)).sum(-1)
    dth = phi[n_uq:] - t["r_t0"]
    adth = jnp.abs(dth)
    wrapped = adth > jnp.pi
    dev = jnp.maximum(0.0, jnp.where(wrapped, 2.0 * jnp.pi - adth, adth) - t["r_tol"])
    e_restr = 0.5 * r_k * dev * dev
    de_dphi = jnp.concatenate([de_dphi, r_k * dev * jnp.sign(dth) * jnp.where(wrapped, -1.0, 1.0)])[:, None]
    return e_tors, e_restr, de_dphi, dphi


def quad_pallas(
    x_ref: Any, i_ref: Any, p_ref: Any, q: jax.Array, role: jax.Array, ok: jax.Array, *, nmax: int, n_uq: int
) -> tuple[list[jax.Array], jax.Array]:
    """(gradient on atom ``role`` (0-3) of quad ``q``, the quad's energy): its periodic torsions as one Fourier series
    (coefficients from ``bonded_slots``) for q < n_uq, else its flat-bottom restraint.
    """
    p0, p1, p2, p3 = (_X(x_ref, i_ref[c, q]) for c in range(4))
    Fv, G, H = _sub(p0, p1), _sub(p1, p2), _sub(p3, p2)
    A, B = _cross(Fv, G), _cross(H, G)
    g_norm = jnp.sqrt(jnp.where(ok, _dot(G, G), 1.0))
    a2, b2 = jnp.where(ok, _dot(A, A), 1.0), jnp.where(ok, _dot(B, B), 1.0)
    y, x = _dot(_cross(B, A), G) / g_norm, _dot(A, B)
    inv_ab = 1.0 / jnp.sqrt(a2 * b2)  # |A||B| = sqrt(x^2 + y^2)
    c1, s1 = x * inv_ab, y * inv_ab  # cos phi, sin phi
    # periodic torsions: Fourier series in phi, cos/sin of n phi by angle addition
    e = p_ref[2 * nmax, q]
    de = jnp.zeros_like(c1)
    cn, sn = c1, s1
    for p in range(1, nmax + 1):
        a_, b_ = p_ref[p - 1, q], p_ref[nmax + p - 1, q]
        e = e + a_ * cn + b_ * sn
        de = de + p * (b_ * cn - a_ * sn)
        cn, sn = cn * c1 - sn * s1, sn * c1 + cn * s1
    # flat-bottom restraints
    phi = jnp.arctan2(y, x)
    r_t0, r_tol, r_k = p_ref[2 * nmax + 1, q], p_ref[2 * nmax + 2, q], p_ref[2 * nmax + 3, q]
    dth = phi - r_t0
    adth = jnp.abs(dth)
    wrapped = adth > _PI
    dev = jnp.maximum(0.0, jnp.where(wrapped, 2.0 * _PI - adth, adth) - r_tol)
    is_t = q < n_uq
    de = jnp.where(is_t, de, r_k * dev * jnp.sign(dth) * jnp.where(wrapped, -1.0, 1.0))
    e = jnp.where(is_t, e, 0.5 * r_k * dev * dev)
    sa, sb = g_norm / a2, g_norm / b2
    fg, hg = _dot(Fv, G) / (a2 * g_norm), _dot(H, G) / (b2 * g_norm)
    g = []
    for c in range(3):
        ga, gb_, fgv, hgv = sa * A[c], sb * B[c], fg * A[c], hg * B[c]
        g.append(
            de
            * jnp.where(
                role == 0, -ga, jnp.where(role == 1, ga + fgv - hgv, jnp.where(role == 2, -gb_ - fgv + hgv, gb_))
            )
        )
    return g, e


# ================================================================================================ XLA driver
def bonded_xla(
    t: dict, pos: jax.Array, n_uq: int, esum: Callable[[jax.Array], jax.Array]
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Bonds, angles, periodic torsions and flat-bottom restraints of ``bonded_tables`` ``t``: (energy of the bonds
    and angles, of the periodic torsions, of the restraints, gradient (n_atoms, 3) of their sum). ``n_uq``: number of
    torsion quads (the restraint quads follow them); ``esum``: energy reduction (accumulation dtype).
    """
    e_bond, g_bond = bonds_xla(t, pos)
    e_angle, ga, gc = angles_xla(t, pos)
    e_tors, e_restr, de_dphi, (g0, g1, g2, g3) = torsions_xla(t, pos, n_uq)
    # gradient rows in ``bonded_tables``' row layout, then each atom sums the rows it owns (the appended zero row:
    # padding)
    rows = jnp.concatenate(
        [
            -g_bond,
            g_bond,
            ga,
            -(ga + gc),
            gc,
            de_dphi * g0,
            de_dphi * g1,
            de_dphi * g2,
            de_dphi * g3,
            jnp.zeros((1, 3), pos.dtype),
        ]
    )
    return esum(e_bond) + esum(e_angle), esum(e_tors), esum(e_restr), rows[t["table"]].sum(1)


# ================================================================================================ Pallas driver
@functools.partial(jax.jit, static_argnames=("n_uq", "acc"))
def bonded_pallas(slots: dict, pos: jax.Array, n_uq: int, acc: str = "float32") -> tuple[jax.Array, jax.Array]:
    """``(energy, gradient (n_atoms, 3) float32)`` of the bonded terms at ``pos`` (n_atoms, 3), ``slots`` from
    ``bonded_slots``. ``n_uq``: number of periodic-torsion quads (the restraint quads follow them).
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n = pos.shape[0]
    acc = jnp.dtype(acc)
    f32 = jnp.float32
    npad = next_pow2(n)
    soa = jnp.zeros((3, npad), f32).at[:, :n].set(pos.astype(f32).T)
    nmax = (slots["quad_p"].shape[0] - 4) // 2

    def kind(
        fn: Callable[..., tuple[list[jax.Array], jax.Array]], tab: jax.Array, idx: jax.Array, par: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """One kind of term: a grid over blocks of RB virtual rows (each row's slots summed in order):
        (gradient per virtual row (3, R), energy per block).
        """
        R, width = tab.shape
        rb = min(RB, R)

        def kernel(x_ref: Any, tab_ref: Any, i_ref: Any, p_ref: Any, g_ref: Any, e_ref: Any) -> None:
            def body(k: jax.Array, carry: tuple[list[jax.Array], jax.Array]) -> tuple[list[jax.Array], jax.Array]:
                g0, e0 = carry
                s = tab_ref[:, pl.ds(k * C, C)]  # (rb, C)
                ok = s >= 0
                term, role = jnp.where(ok, s // 4, 0), s % 4
                g, e = fn(x_ref, i_ref, p_ref, term, role, ok)
                return [g0[c] + jnp.where(ok, g[c], 0.0).sum(1) for c in range(3)], e0 + jnp.where(
                    ok & (role == 0), e, 0.0
                ).astype(acc).sum()

            zero = jnp.zeros((rb,), f32)
            g, e = jax.lax.fori_loop(0, width // C, body, ([zero, zero, zero], jnp.zeros((), acc)))
            for c in range(3):
                g_ref[c, :] = g[c]
            e_ref[0] = e

        full = lambda a: pl.BlockSpec(a.shape, lambda i: (0,) * a.ndim)
        return pl.pallas_call(
            kernel,
            grid=(R // rb,),
            out_shape=(jax.ShapeDtypeStruct((3, R), f32), jax.ShapeDtypeStruct((R // rb,), acc)),
            in_specs=[full(soa), pl.BlockSpec((rb, width), lambda i: (i, 0)), full(idx), full(par)],
            out_specs=(pl.BlockSpec((3, rb), lambda i: (0, i)), pl.BlockSpec((1,), lambda i: (i,))),
            compiler_params=plt.CompilerParams(num_warps=NUM_WARPS, num_stages=1),
        )(soa, tab, idx, par)

    parts = [
        kind(bond_pallas, slots["bond"], slots["bond_idx"], slots["bond_p"]),
        kind(angle_pallas, slots["angle"], slots["ang_idx"], slots["ang_p"]),
        kind(functools.partial(quad_pallas, nmax=nmax, n_uq=n_uq), slots["quad"], slots["quad_idx"], slots["quad_p"]),
    ]
    g = jnp.concatenate([p[0] for p in parts], 1)
    e = sum(p[1].sum() for p in parts)
    g = jnp.concatenate([g.T, jnp.zeros((1, 3), f32)])
    return e, g[slots["gather"]].sum(1)


# ================================================================================================ tables
def _torsion_groups(p: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Periodic torsions grouped by atom quadruple: (unique quads, group of each torsion, slot in its group, max group
    size).
    """
    t_idx = np.asarray(p["torsion_indices"])
    uq, inv = np.unique(t_idx, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    slot = np.zeros(len(t_idx), dtype=int)
    counts = np.zeros(len(uq), dtype=int)
    for i, q in enumerate(inv):
        slot[i] = counts[q]
        counts[q] += 1
    return uq, inv, slot, int(counts.max())


def _restraint_quads(restraints: tuple | None) -> np.ndarray:
    if restraints is not None and len(restraints[0]):
        return np.asarray(restraints[0]).reshape(-1, 4)
    return np.zeros((0, 4), dtype=int)


def bonded_parts(p: dict, restraints: tuple | None = None) -> dict[str, np.ndarray]:
    """``p``'s bonded terms (and ``restraints``) as unpadded numpy arrays, atom indices its own: bonds, angles, the
    periodic torsions grouped by atom quadruple (``quads``; each torsion's ``torsion_quad`` and ``torsion_slot`` in its
    group), the restraint quads, and the Pallas kernel's virtual rows (``slot_parts``). Parts concatenate (indices
    offset) into a larger system's.
    """
    uq, inv, slot, _ = _torsion_groups(p)
    r_idx = _restraint_quads(restraints)
    r_vals = [as_float(a) for a in restraints[1:]] if len(r_idx) else [np.zeros(0)] * 3
    own = dict(
        bond_idx=np.asarray(p["bond_indices"], np.int32).reshape(-1, 2),
        bond_k=as_float(p["bond_k"]),
        bond_r0=as_float(p["bond_r0"]),
        angle_idx=np.asarray(p["angle_indices"], np.int32).reshape(-1, 3),
        angle_k=as_float(p["angle_k"]),
        angle_t0=as_float(p["angle_theta0"]),
        quads=np.asarray(uq, np.int32).reshape(-1, 4),
        torsion_quad=np.asarray(inv, np.int32),
        torsion_slot=np.asarray(slot, np.int32),
        torsion_k=as_float(p["torsion_k"]),
        torsion_n=as_float(p["torsion_n"]),
        torsion_phase=as_float(p["torsion_phase"]),
        restraint_quads=np.asarray(r_idx, np.int32).reshape(-1, 4),
        restraint_t0=r_vals[0],
        restraint_tol=r_vals[1],
        restraint_k=r_vals[2],
    )
    return {**own, **slot_parts(own, int(p["n_atoms"]))}


def _bonded_rows(own: dict) -> np.ndarray:
    """The atom of every row of the bonded gradient layout (bonds' two columns, angles' three, quads' and restraint
    quads' four), unpadded.
    """
    quads = np.concatenate([own["quads"], own["restraint_quads"]])
    return np.concatenate([*own["bond_idx"].T, *own["angle_idx"].T, *quads.T])


def bonded_sizes(own: dict) -> dict:
    """Sizes of the bonded tables of ``bonded_parts`` ``own`` (term counts, periodicities per quad, the gather table's
    width).
    """
    return dict(
        n_bonds=len(own["bond_idx"]),
        n_angles=len(own["angle_idx"]),
        n_torsion_quads=len(own["quads"]),
        n_periodicities=int(own["torsion_slot"].max(initial=-1)) + 1,
        n_restraints=len(own["restraint_quads"]),
        bonded_width=int(np.bincount(_bonded_rows(own), minlength=1).max()),
    )


def bonded_tables(own: dict, jd: DTypeLike, sizes: dict) -> dict:
    """Host (numpy) arrays of the bonded terms of ``bonded_parts`` ``own`` for ``bonded_xla``, padded to ``sizes``
    (see ``energy.energy_tables``): padding bonds, angles, torsion quads and restraints are zero-force-constant copies
    of a real term, left out of the per-atom gather table.
    """
    n = sizes["n_atoms"]
    J = lambda a: np.asarray(a, jd)
    I = lambda a: np.asarray(a, np.int32)  # noqa: E741
    nb, na, nq, nr = (sizes[k] for k in ("n_bonds", "n_angles", "n_torsion_quads", "n_restraints"))
    bond_idx, angle_idx = own["bond_idx"], own["angle_idx"]
    bond_real, angle_real = np.arange(nb) < len(bond_idx), np.arange(na) < len(angle_idx)
    bond_idx, angle_idx = pad_rows(bond_idx, nb, bond_idx[0]), pad_rows(angle_idx, na, angle_idx[0])
    # periodic torsions grouped by atom quadruple: dihedral evaluated once, periodicities padded to M
    uq, inv, slot = own["quads"], own["torsion_quad"], own["torsion_slot"]
    tk, tn, tph = (np.zeros((nq, sizes["n_periodicities"])) for _ in range(3))
    tk[inv, slot], tn[inv, slot], tph[inv, slot] = own["torsion_k"], own["torsion_n"], own["torsion_phase"]
    r_idx = own["restraint_quads"]
    r_t0, r_tol, r_k = (pad_rows(own[f"restraint_{k}"], nr) for k in ("t0", "tol", "k"))
    quad_real = np.concatenate([np.arange(nq) < len(uq), np.arange(nr) < len(r_idx)])
    quads = np.concatenate([pad_rows(uq, nq, uq[0]), pad_rows(r_idx, nr, uq[0])])
    # Row layout of the per-term gradient contributions (bonded_xla); each atom then gathers the rows it owns, in
    # ascending order (padding rows: none).
    own_rows = lambda idx, real: [np.where(real, c, -1) for c in idx.T]
    row_atom = np.concatenate(
        [*own_rows(bond_idx, bond_real), *own_rows(angle_idx, angle_real), *own_rows(quads, quad_real)]
    )
    n_rows = len(row_atom)
    real_rows = np.flatnonzero(row_atom >= 0)
    order = np.argsort(row_atom[real_rows], kind="stable")
    row_sorted, atom_sorted = real_rows[order], row_atom[real_rows][order]
    rank = np.arange(len(atom_sorted)) - np.searchsorted(atom_sorted, atom_sorted)
    table = np.full((n, sizes["bonded_width"]), n_rows, dtype=np.int32)  # n_rows -> appended zero row
    table[atom_sorted, rank] = row_sorted
    return dict(
        table=table,
        bond_i=I(bond_idx[:, 0]),
        bond_j=I(bond_idx[:, 1]),
        bond_k=J(pad_rows(own["bond_k"], nb)),
        bond_r0=J(pad_rows(own["bond_r0"], nb)),
        ang_a=I(angle_idx[:, 0]),
        ang_b=I(angle_idx[:, 1]),
        ang_c=I(angle_idx[:, 2]),
        angle_k=J(pad_rows(own["angle_k"], na)),
        angle_t0=J(pad_rows(own["angle_t0"], na)),
        quads=I(quads),
        tk=J(tk),
        tn=J(tn),
        tph=J(tph),
        r_t0=J(r_t0),
        r_tol=J(r_tol),
        r_k=J(r_k),
    )


# The Pallas kernel's "virtual rows", cached per system (or chain) in its parts: for each atom the terms it belongs to
# and its role in each, as codes term * 4 + role in the order of the XLA gather table (by role, then term; the
# restraint quads after the periodic-torsion quads). Bonds: one row of WB codes per atom (``slot_bond``); angles and
# quads: rows of W codes, an atom with more terms getting several (``slot_angle`` / ``slot_quad``, each row's atom in
# ``slot_angle_atom`` / ``slot_quad_atom``). Empty slots are -1. Atom and term indices are the parts' own, so parts
# join by offsetting them (``shift_slot_parts``). A restraint quad's code c is stored as -c - 2, because its place
# among the quads (after a batch's padded periodic-torsion quads) is only known when the tables are built.
SLOT_KEYS = ("slot_bond", "slot_angle_atom", "slot_angle", "slot_quad_atom", "slot_quad")


def _virtual_rows(atoms: np.ndarray, codes: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """(atom of each row (n_rows,), rows (n_rows, width) of codes, -1 where empty) from one code per (atom, term):
    every atom's codes, in the order given, in rows of ``width``; the atoms ascending.
    """
    order = np.argsort(atoms, kind="stable")
    atoms, codes = atoms[order].astype(np.int64), codes[order]
    rank = np.arange(len(atoms)) - np.searchsorted(atoms, atoms)  # position among its atom's codes
    stride = len(atoms) + 1
    row_keys, row = np.unique(atoms * stride + rank // width, return_inverse=True)
    rows = np.full((len(row_keys), width), -1, np.int32)
    rows[row.reshape(-1), rank % width] = codes
    return (row_keys // stride).astype(np.int32), rows


def slot_parts(own: dict, n_atoms: int) -> dict[str, np.ndarray]:
    """The virtual rows (``SLOT_KEYS``) of the terms ``own`` (``bonded_parts``' arrays) of a system of ``n_atoms``
    atoms: the slow part of the Pallas tables, done once per system or chain.
    """

    def by_role(idx: np.ndarray, restraint: bool = False) -> list[tuple[np.ndarray, np.ndarray]]:
        # per role (column of idx): (atom, code) of every term
        code = np.arange(len(idx), dtype=np.int32) * 4
        return [(idx[:, r], -(code + r) - 2 if restraint else code + r) for r in range(idx.shape[1])]

    def rows_of(per_role: list[tuple[np.ndarray, np.ndarray]], width: int) -> tuple[np.ndarray, np.ndarray]:
        atoms, codes = (np.concatenate(a) for a in zip(*per_role, strict=True))
        return _virtual_rows(atoms, codes, width)

    bond_atom, bond_rows = rows_of(by_role(own["bond_idx"]), WB)
    if len(np.unique(bond_atom)) != len(bond_atom):
        raise ValueError(f"an atom with more than {WB} bonds: the bonded kernel holds {WB} per atom")
    slot_bond = np.full((n_atoms, WB), -1, np.int32)
    slot_bond[bond_atom] = bond_rows
    angle_atom, angle_rows = rows_of(by_role(own["angle_idx"]), W)
    # role by role, the periodic-torsion quads before the restraint quads
    quads, restraints = by_role(own["quads"]), by_role(own["restraint_quads"], restraint=True)
    quad_atom, quad_rows = rows_of([pair for both in zip(quads, restraints, strict=True) for pair in both], W)
    return dict(
        slot_bond=slot_bond,
        slot_angle_atom=angle_atom,
        slot_angle=angle_rows,
        slot_quad_atom=quad_atom,
        slot_quad=quad_rows,
    )


def shift_slot_parts(
    own: dict, atoms: int, bonds: int, angles: int, quads: int, restraints: int
) -> dict[str, np.ndarray]:
    """``own``'s virtual rows (``SLOT_KEYS``) with atom indices offset by ``atoms`` and term indices by ``bonds``,
    ``angles``, ``quads`` (periodic-torsion quads) and ``restraints``: a chain's, as part of a larger system.
    """
    shift = lambda rows, by: np.where(rows >= 0, rows + 4 * by, rows).astype(np.int32)
    quad = own["slot_quad"]
    return dict(
        slot_bond=shift(own["slot_bond"], bonds),
        slot_angle_atom=(own["slot_angle_atom"] + atoms).astype(np.int32),
        slot_angle=shift(own["slot_angle"], angles),
        slot_quad_atom=(own["slot_quad_atom"] + atoms).astype(np.int32),
        slot_quad=np.where(quad <= -2, quad - 4 * restraints, shift(quad, quads)).astype(np.int32),
    )


def slot_sizes(own: dict, sizes: dict) -> dict[str, int]:
    """Sizes of the Pallas kernel tables (``bonded_slots``) of a system's parts ``own`` padded to ``sizes`` (n_atoms
    and ``bonded_sizes``' term counts): virtual rows and terms per kind, each a power of two, and the width of the
    table gathering an atom's rows.

    Raises:
        ValueError: ``own`` has no virtual rows (parts made before ``TABLE_PARTS_VERSION`` 2).
    """
    if "slot_bond" not in own:
        raise ValueError("TableParts without the bonded kernel's virtual rows (an older format): rebuild them")
    rows_per_atom = np.ones(len(own["slot_bond"]), np.int64)  # its bond row, then its angle and quad rows
    for key in ("slot_angle_atom", "slot_quad_atom"):
        rows_per_atom += np.bincount(own[key], minlength=len(rows_per_atom))
    return dict(
        rows_b=next_pow2(sizes["n_atoms"]),
        rows_a=next_pow2(len(own["slot_angle"])),
        rows_q=next_pow2(len(own["slot_quad"])),
        gather_width=int(rows_per_atom.max()),
        n_bonds=next_pow2(sizes["n_bonds"]),
        n_angles=next_pow2(sizes["n_angles"]),
        n_quads=next_pow2(sizes["n_torsion_quads"] + sizes["n_restraints"]),
    )


def bonded_slots(t: dict, own: dict, n_uq: int, sizes: dict | None = None) -> dict:
    """Kernel tables for ``bonded_pallas`` from one system's ``bonded_tables`` ``t`` (host arrays) and its virtual
    rows (``own``'s ``SLOT_KEYS``), padded to ``sizes`` (``slot_sizes``, max over a batch) so that several systems'
    tables stack. ``n_uq``: number of periodic-torsion quads of ``t`` (the restraint quads follow them).
    """
    n = np.asarray(t["table"]).shape[0]
    need = slot_sizes(
        own,
        dict(
            n_atoms=n,
            n_bonds=len(t["bond_k"]),
            n_angles=len(t["angle_k"]),
            n_torsion_quads=n_uq,
            n_restraints=len(t["quads"]) - n_uq,
        ),
    )
    sizes = need if sizes is None else sizes
    assert all(sizes[k] >= need[k] for k in need), (need, sizes)
    quad = own["slot_quad"]
    quad = np.where(quad <= -2, -quad - 2 + 4 * n_uq, quad)  # restraint quad i is quad n_uq + i of t
    out = {}
    row_atom, row_index, offset = [], [], 0
    for name, rows, atoms, width, R in (
        ("bond", own["slot_bond"], np.arange(n), WB, sizes["rows_b"]),  # a row for every atom, padding atoms' empty
        ("angle", own["slot_angle"], own["slot_angle_atom"], W, sizes["rows_a"]),
        ("quad", quad, own["slot_quad_atom"], W, sizes["rows_q"]),
    ):
        tab = np.full((R, width), -1, np.int32)
        tab[: len(rows)] = rows
        out[name] = tab
        row_atom.append(atoms)
        row_index.append(offset + np.arange(len(atoms)))
        offset += R
    # each atom's rows (its bond row, then its angle rows, then its quad rows); offset -> appended zero row
    row_atom, row_index = np.concatenate(row_atom), np.concatenate(row_index)
    order = np.argsort(row_atom, kind="stable")
    row_atom = row_atom[order]
    g = np.full((n, sizes["gather_width"]), offset, np.int32)
    g[row_atom, np.arange(len(order)) - np.searchsorted(row_atom, row_atom)] = row_index[order]
    out["gather"] = g

    f = lambda k: np.asarray(t[k], np.float64)
    pad = lambda a, k: np.concatenate([a, np.zeros((k - a.shape[0],) + a.shape[1:], a.dtype)])
    NB, NA, NQ = sizes["n_bonds"], sizes["n_angles"], sizes["n_quads"]
    out["bond_idx"] = pad(np.stack([np.asarray(t["bond_i"]), np.asarray(t["bond_j"])], 1).astype(np.int32), NB).T.copy()
    out["bond_p"] = pad(np.stack([f("bond_k"), f("bond_r0")], 1), NB).T.astype(np.float32)
    out["ang_idx"] = pad(
        np.stack([np.asarray(t[k]) for k in ("ang_a", "ang_b", "ang_c")], 1).astype(np.int32), NA
    ).T.copy()
    out["ang_p"] = pad(np.stack([f("angle_k"), f("angle_t0")], 1), NA).T.astype(np.float32)
    quads = np.asarray(t["quads"]).astype(np.int32)
    out["quad_idx"] = pad(quads, NQ).T.copy()
    # Fourier coefficients of each torsion quad: k (1 + cos(n phi - ph)) = k + k cos(ph) cos(n phi) + k sin(ph) sin(n
    # phi)
    tk, tn, tph = f("tk"), f("tn"), f("tph")
    nmax = 6  # amber periodicities are 1-6
    assert np.all((tn[tk != 0] >= 1) & (tn[tk != 0] <= nmax) & (tn[tk != 0] == np.round(tn[tk != 0])))
    coef = np.zeros((2 * nmax + 1 + 3, len(quads)))
    for j in range(tk.shape[1]):
        k, nn, ph = tk[:, j], np.round(tn[:, j]).astype(int), tph[:, j]
        for p in range(1, nmax + 1):
            sel = (nn == p) & (k != 0)
            coef[p - 1, :n_uq] += np.where(sel, k * np.cos(ph), 0.0)
            coef[nmax + p - 1, :n_uq] += np.where(sel, k * np.sin(ph), 0.0)
        coef[2 * nmax, :n_uq] += k
    coef[2 * nmax + 1 :, n_uq:] = np.stack([f("r_t0"), f("r_tol"), f("r_k")])
    out["quad_p"] = pad(coef.T, NQ).T.astype(np.float32)
    return out
