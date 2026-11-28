"""Nonbonded terms: Lennard-Jones, Coulomb (reaction field with the cutoff), 1-4 exceptions, and generalized-Born
implicit solvent (GBNeck2: OBC-style Born radii with per-atom tanh coefficients, the neck correction to the Born
integral, Debye-Hueckel salt screening; or plain OBC: no neck, no salt; the surface term sa / B^6), as energy and
analytic gradient of one conformation.

    make_nonbonded(spec, jd, acc, esum) -> pairs(t, pos) -> (energy, gradient (n_atoms, 3))
        spec.pair_mode == "dense"   pairs_dense    XLA on the full (n, n) pair matrices
        spec.pair_mode == "unique"  pairs_unique   XLA on the n(n-1)/2 unique pairs, gathered back per atom
        spec.pair_mode == "pallas"  pairs_pallas   three fused GPU kernels (float32 compute)

LJ, Coulomb and GB live in one file because every implementation evaluates them in the same sweep over the pairs. All
three compute, in this order:

1. Born integral I_i = sum_j over the pairs (with the neck term) -> Born radius B_i and dB_i/dI_i
   (dense / unique: inline / ``born_terms``, then ``_born_radii_xla``; Pallas: pass 1, ``_born_term_pallas``);
2. LJ, Coulomb and the GB pair term with B_i B_j: the energy, the symmetric coefficient matrix
   S_ij = (dE/dr_ij) / r_ij and dE/dB_i (shared: ``_gb_self``; ``_gb_pair_xla`` / ``_gb_pair_pallas``; Pallas: pass 2);
3. the Born-radius chain rule dE/dB_i dB_i/dI_i dI_i/dr_ij as a second, non-symmetric coefficient matrix W, and
   grad_i = sum_j (S_ij + W_ij + W_ji) (x_i - x_j) (Pallas: pass 3, recomputing dI/dr in both directions).

No scatter in any of them. "unique" gives the same result as "dense" (1e-16 relative in float64) but was about 2x
slower on an L40S (267 atoms, batch 26-128): the gathers cost more than the halved arithmetic saves. The Pallas path is
the same arithmetic as "dense" with the sums in a different order and the per-pair reciprocals, logs and exps through
the hardware approximations (``FAST_MATH``), so it agrees to float32 rounding; see the Pallas section for its design.

Tables: ``nonbonded_parts`` (unpadded, per atom and per excluded pair / exception; parts concatenate),
``nonbonded_atom_tables`` (host: those padded, and the force field's scalars) and
``nonbonded_pair_tables`` (jittable: the pair matrices formed from them, per-atom GB parameters; unique-pair copies for
"unique", tile-padded copies (``kernel_tables``) for "pallas"). Padding atoms are ghosts (``GHOST_OFFSET_RADIUS``).
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from .util import PRECISIONS, as_float, pad_rows

if TYPE_CHECKING:
    from .energy import EnergySpec

ONE_4PI_EPS0 = 138.93545764438198  # kJ*nm/(mol*e^2), OpenMM >= 8.0 (CODATA 2018; older OpenMM used 138.935456)
# Padding atoms ("ghosts", so systems of different sizes can share a batch): no bonded terms, charge, LJ or surface
# term, scaled radius 0 (adds exactly nothing to any Born integral), zero tanh coefficients (Born radius = this offset
# radius, with zero derivative). They contribute exactly zero energy and force as long as they sit far from every
# other atom (dynamics.place_ghosts), where their zero pair coefficients multiply finite powers of 1/r.
GHOST_OFFSET_RADIUS = 0.1  # nm


# ================================================================================================ handoff
def make_nonbonded(
    spec: EnergySpec, jd: np.dtype, acc: np.dtype, esum: Callable[[jax.Array], jax.Array]
) -> Callable[[dict, jax.Array], tuple[jax.Array, jax.Array]]:
    """``pairs(t, pos) -> (energy, gradient)`` for ``spec.pair_mode`` ("dense", "unique" or "pallas"), tables from
    ``nonbonded_pair_tables``. ``jd``: compute dtype; ``acc``: energy accumulation dtype; ``esum``: the XLA paths'
    energy reduction in it.
    """
    if spec.pair_mode == "pallas":
        kernel = make_pairs_pallas(spec, acc)
        return lambda t, pos: kernel(t["kt"], pos)
    if spec.pair_mode == "dense":
        return pairs_dense(spec, jd, esum)
    return pairs_unique(spec, jd, esum)


# ================================================================================================ per-pair formulas
# XLA (dense and unique share these) next to the Pallas versions, which differ only in FAST_MATH reciprocals, logs and
# exps (``ops``), explicit products instead of powers, and the GB pair term's screening written in f = 1 / inv_f.
def _neck_xla(r: jax.Array, m0: jax.Array, d0: jax.Array, include: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Neck term of the Born integral and its r-derivative, masked: m0 / (1 + 100 dd^2 + 3e5 dd^6), dd = r - d0."""
    dd = r - d0
    dd2 = dd * dd
    inv_den = 1.0 / (1.0 + 100.0 * dd2 + 3e5 * dd2 * dd2 * dd2)
    term = m0 * inv_den
    dterm = -term * inv_den * dd * (200.0 + 1.8e6 * dd2 * dd2)
    return jnp.where(include, term, 0.0), jnp.where(include, dterm, 0.0)


def _born_term_pallas(
    spec: EnergySpec,
    ops: SimpleNamespace,
    r: jax.Array,
    inv_r: jax.Array,
    inv_r2: jax.Array,
    o_i: jax.Array,
    s_j: jax.Array,
    include: jax.Array,
    m0: jax.Array | None,
    d0: jax.Array | None,
    rmax: jax.Array | None,
    with_value: bool,
) -> tuple[jax.Array | None, jax.Array]:
    """One direction of the Born integral (i integrating over j, neck included) and its r-derivative, masked
    (``with_value`` False: the derivative only). The XLA versions: the "GB: Born radii" blocks of ``pairs_dense`` and
    ``pairs_unique`` (``born_terms``), with ``_neck_xla``.
    """
    upper = r + s_j
    dmin = r - s_j
    admin = jnp.abs(dmin)
    inc = include & (o_i < upper)
    if spec.gb_cut:
        inc = inc & (r < spec.gb_cutoff)
    lower = jnp.maximum(o_i, admin)
    inv_l, inv_u = ops.rcp(lower), ops.rcp(upper)
    log_lu = ops.log(lower * inv_u)
    s2 = s_j * s_j
    term = None
    if with_value:
        term = 0.5 * (inv_l - inv_u + 0.25 * (r - s2 * inv_r) * (inv_u * inv_u - inv_l * inv_l) + 0.5 * log_lu * inv_r)
        term = jnp.where(inc, term, 0.0)
    lp = jnp.where(admin > o_i, jnp.where(dmin > 0, 1.0, jnp.where(dmin < 0, -1.0, 0.0)), 0.0)
    dterm = 0.5 * (
        -lp * inv_l * inv_l
        + inv_u * inv_u
        + 0.25 * (1.0 + s2 * inv_r2) * (inv_u * inv_u - inv_l * inv_l)
        + 0.5 * (r - s2 * inv_r) * (lp * inv_l * inv_l * inv_l - inv_u * inv_u * inv_u)
        + 0.5 * ((lp * inv_l - inv_u) * inv_r - log_lu * inv_r2)
    )
    dterm = jnp.where(inc, dterm, 0.0)
    if spec.neck:
        ninc = include & (r < rmax)
        if spec.gb_cut:
            ninc = ninc & (r < spec.gb_cutoff)
        dd = r - d0
        dd2 = dd * dd
        inv_den = ops.rcp(1.0 + 100.0 * dd2 + 3e5 * dd2 * dd2 * dd2)
        nt = m0 * inv_den
        ndt = -nt * inv_den * dd * (200.0 + 1.8e6 * dd2 * dd2)
        if with_value:
            term = term + jnp.where(ninc, nt, 0.0)
        dterm = dterm + jnp.where(ninc, ndt, 0.0)
    return term, dterm


def _born_radii_xla(t: dict, integral: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Born radius B_i and dB_i/dI_i from the Born integral (GBNeck2's tanh rescaling). Pallas: in pass 1."""
    orad, alpha, beta, gamma, radius = (t[k] for k in ("orad", "alpha", "beta", "gamma", "radius"))
    psi = integral * orad
    th = jnp.tanh(alpha * psi - beta * psi**2 + gamma * psi**3)
    born = 1.0 / jnp.maximum(1.0 / orad - th / radius, 1e-8)
    db_di = orad * born * born * (1.0 - th * th) * (alpha - 2.0 * beta * psi + 3.0 * gamma * psi**2) / radius
    return born, db_di


def _gb_self(spec: EnergySpec, self_q2: jax.Array, inv_b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """GB self energy per atom and its B-derivative (every implementation):
    -0.5 K q^2 (1/eps_in - exp(-kappa B)/eps_out) / B, or with kappa = 0 the prefactor folded into ``self_q2``.
    """
    if spec.kappa > 0:
        ek = jnp.exp(-spec.kappa / inv_b) * spec.inv_eout
        screen = spec.inv_ein - ek
        return self_q2 * screen * inv_b, self_q2 * inv_b * (spec.kappa * ek - screen * inv_b)
    return self_q2 * inv_b, -self_q2 * inv_b * inv_b


def _gb_pair_xla(spec: EnergySpec, inv_f: jax.Array, pq_: jax.Array) -> tuple[jax.Array, jax.Array]:
    """GB pair energy (``pq_`` zero where masked) and (dE/df)/f, f = sqrt(r^2 + B_i B_j exp(-r^2 / 4 B_i B_j))."""
    h = inv_f - (1.0 / spec.gb_cutoff if spec.gb_cut else 0.0)
    if spec.kappa > 0:
        ek = jnp.exp(-spec.kappa / inv_f) * spec.inv_eout
        screen = spec.inv_ein - ek
        return pq_ * screen * h, pq_ * inv_f * (spec.kappa * ek * h - screen * inv_f * inv_f)
    return pq_ * h, -pq_ * inv_f**3


def _gb_pair_pallas(
    spec: EnergySpec, ops: SimpleNamespace, inv_f: jax.Array, f: jax.Array, pq_: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """``_gb_pair_xla`` in the kernel (``f`` passed in, FAST_MATH exp)."""
    h = inv_f - (1.0 / spec.gb_cutoff if spec.gb_cut else 0.0)
    if spec.kappa > 0:
        ek = ops.exp(-spec.kappa * f) * spec.inv_eout
        screen = spec.inv_ein - ek
        return pq_ * screen * h, pq_ * inv_f * (spec.kappa * ek * h - screen * inv_f * inv_f)
    return pq_ * h, -pq_ * inv_f * inv_f * inv_f


# ================================================================================================ XLA: dense
def pairs_dense(
    spec: EnergySpec, jd: np.dtype, esum: Callable[[jax.Array], jax.Array]
) -> Callable[[dict, jax.Array], tuple[jax.Array, jax.Array]]:
    """``pairs(t, pos)`` on the full (n, n) matrices: grad_i = sum_j S_ij (x_i - x_j) + the Born chain rule W."""
    use_cut, cutoff, krf, crf = spec.use_cut, spec.cutoff, spec.krf, spec.crf
    gb_cut, gb_cutoff, neck = spec.gb_cut, spec.gb_cutoff, spec.neck
    eye = jnp.eye(spec.n_atoms, dtype=bool)

    def pairs(t: dict, pos: jax.Array) -> tuple[jax.Array, jax.Array]:
        a12, b6, qq_rf, qq_all, orad, srad = (t[k] for k in ("a12", "b6", "qq_rf", "qq_all", "orad", "srad"))
        sa = t["sa"]
        # ------------------------------------------------ LJ, Coulomb, 1-4 exceptions
        diff = pos[:, None, :] - pos[None, :, :]
        r2 = jnp.where(eye, 1.0, (diff * diff).sum(-1))
        inv_r = jax.lax.rsqrt(r2)
        r = r2 * inv_r
        inv_r2 = inv_r * inv_r
        inv_r6 = inv_r2 * inv_r2 * inv_r2
        cut = (r < cutoff).astype(jd) if use_cut else 1.0
        lj12, lj6 = a12 * inv_r6 * inv_r6, b6 * inv_r6
        e = 0.5 * esum(cut * (lj12 - lj6 + qq_all * inv_r + qq_rf * (krf * r2 - crf)))
        s = cut * ((6.0 * lj6 - 12.0 * lj12) * inv_r2 - qq_all * inv_r * inv_r2 + 2.0 * krf * qq_rf)
        # ------------------------------------------------ GB: Born radii
        o_i, s_j = orad[:, None], srad[None, :]
        upper = r + s_j
        dmin = r - s_j
        admin = jnp.abs(dmin)
        include = ~eye & (o_i < upper)
        if gb_cut:
            include = include & (r < gb_cutoff)
        lower = jnp.maximum(o_i, admin)
        inv_l, inv_u = 1.0 / lower, 1.0 / upper
        log_lu = jnp.log(lower * inv_u)
        s2 = s_j * s_j
        term = 0.5 * (inv_l - inv_u + 0.25 * (r - s2 * inv_r) * (inv_u * inv_u - inv_l * inv_l) + 0.5 * log_lu * inv_r)
        integral = jnp.where(include, term, 0.0).sum(-1)
        lp = jnp.where(admin > o_i, jnp.sign(dmin), 0.0)  # dL/dr
        dterm = 0.5 * (
            -lp * inv_l * inv_l
            + inv_u * inv_u
            + 0.25 * (1.0 + s2 * inv_r2) * (inv_u * inv_u - inv_l * inv_l)
            + 0.5 * (r - s2 * inv_r) * (lp * inv_l**3 - inv_u**3)
            + 0.5 * ((lp * inv_l - inv_u) * inv_r - log_lu * inv_r2)
        )
        dterm = jnp.where(include, dterm, 0.0)
        if neck:
            neck_inc = ~eye & (r < t["neck_rmax"])
            if gb_cut:
                neck_inc = neck_inc & (r < gb_cutoff)
            nt, ndt = _neck_xla(r, t["neck_m0"], t["neck_d0"], neck_inc)
            integral = integral + nt.sum(-1)
            dterm = dterm + ndt
        born, db_di = _born_radii_xla(t, integral)
        inv_b = 1.0 / born
        e_self, de_db_self = _gb_self(spec, t["self_q2"], inv_b)
        e = e + esum(e_self) + esum(sa * inv_b**6)
        # ------------------------------------------------ GB: pair term
        alpha2 = born[:, None] * born[None, :]
        q4 = r2 / (4.0 * alpha2)
        ex = jnp.exp(-q4)
        inv_f = jax.lax.rsqrt(r2 + alpha2 * ex)
        gcut = (~eye & (r < gb_cutoff)).astype(jd) if gb_cut else (~eye).astype(jd)
        e_pair, x = _gb_pair_xla(spec, inv_f, gcut * t["pq"])
        e = e + 0.5 * esum(e_pair)
        s = s + x * (1.0 - 0.25 * ex)
        # ------------------------------------------------ GB: Born-radius chain rule
        de_db = de_db_self - 6.0 * sa * inv_b**7 + 0.5 * (x * ex * (1.0 + q4) * born[None, :]).sum(-1)
        w = (de_db * db_di)[:, None] * dterm * inv_r
        # grad_i = sum_j (S_ij + W_ij + W_ji) (x_i - x_j). The W_ji half is summed over the other axis
        # instead of adding W.T to S: on the XLA GPU backend the batched transpose made the whole force
        # kernel 3-6x slower at some batch sizes (52-80 replicas of 267 atoms).
        return e, ((s + w)[:, :, None] * diff).sum(1) - (w[:, :, None] * diff).sum(0)

    return pairs


# ================================================================================================ XLA: unique pairs
def pairs_unique(
    spec: EnergySpec, jd: np.dtype, esum: Callable[[jax.Array], jax.Array]
) -> Callable[[dict, jax.Array], tuple[jax.Array, jax.Array]]:
    """``pairs(t, pos)`` on the unique pairs ii < jj (the symmetric terms once per pair, the two directions of the Born
    integral sharing the distance), positions gathered per pair and the sums gathered back per atom.
    """
    n = spec.n_atoms
    use_cut, cutoff, krf, crf = spec.use_cut, spec.cutoff, spec.krf, spec.crf
    gb_cut, gb_cutoff, neck = spec.gb_cut, spec.gb_cutoff, spec.neck
    ii, jj = np.triu_indices(n, 1)
    n_pairs = len(ii)
    # per atom: the unique pairs it belongs to, as first member (index k) or second member (index k + n_pairs)
    k_all = np.arange(n_pairs)
    pair_table = jnp.asarray(
        np.stack([np.concatenate([k_all[ii == a], k_all[jj == a] + n_pairs]) for a in range(n)]).astype(np.int32)
    )
    ii_j, jj_j = jnp.asarray(ii), jnp.asarray(jj)

    def pairs(t: dict, pos: jax.Array) -> tuple[jax.Array, jax.Array]:
        sa = t["sa"]
        # ------------------------------------------------ LJ, Coulomb, 1-4 exceptions
        d = pos[ii_j] - pos[jj_j]
        r2 = (d * d).sum(-1)
        inv_r = jax.lax.rsqrt(r2)
        r = r2 * inv_r
        inv_r2 = inv_r * inv_r
        inv_r6 = inv_r2 * inv_r2 * inv_r2
        cut = (r < cutoff).astype(jd) if use_cut else 1.0
        lj12, lj6 = t["a12_u"] * inv_r6 * inv_r6, t["b6_u"] * inv_r6
        qq_all_u, qq_rf_u = t["qq_all_u"], t["qq_rf_u"]
        e = esum(cut * (lj12 - lj6 + qq_all_u * inv_r + qq_rf_u * (krf * r2 - crf)))
        s = cut * ((6.0 * lj6 - 12.0 * lj12) * inv_r2 - qq_all_u * inv_r * inv_r2 + 2.0 * krf * qq_rf_u)

        # ------------------------------------------------ GB: Born radii
        def born_terms(
            o: jax.Array, sr: jax.Array, m0: jax.Array | None = None, d0: jax.Array | None = None
        ) -> tuple[jax.Array, jax.Array]:  # one direction of the Born integral and its r-derivative, masked
            upper = r + sr
            dmin = r - sr
            admin = jnp.abs(dmin)
            include = o < upper
            if gb_cut:
                include = include & (r < gb_cutoff)
            lower = jnp.maximum(o, admin)
            inv_l, inv_u = 1.0 / lower, 1.0 / upper
            log_lu = jnp.log(lower * inv_u)
            s2 = sr * sr
            term = 0.5 * (
                inv_l - inv_u + 0.25 * (r - s2 * inv_r) * (inv_u * inv_u - inv_l * inv_l) + 0.5 * log_lu * inv_r
            )
            lp = jnp.where(admin > o, jnp.sign(dmin), 0.0)
            dterm = 0.5 * (
                -lp * inv_l * inv_l
                + inv_u * inv_u
                + 0.25 * (1.0 + s2 * inv_r2) * (inv_u * inv_u - inv_l * inv_l)
                + 0.5 * (r - s2 * inv_r) * (lp * inv_l**3 - inv_u**3)
                + 0.5 * ((lp * inv_l - inv_u) * inv_r - log_lu * inv_r2)
            )
            term, dterm = jnp.where(include, term, 0.0), jnp.where(include, dterm, 0.0)
            if neck:
                rmax_u = t["rmax_u"]
                neck_inc = (r < rmax_u) & (r < gb_cutoff) if gb_cut else r < rmax_u
                nt, ndt = _neck_xla(r, m0, d0, neck_inc)
                term, dterm = term + nt, dterm + ndt
            return term, dterm

        term_a, dterm_a = born_terms(t["o_a"], t["s_a"], *((t["m0_a"], t["d0_a"]) if neck else ()))
        term_b, dterm_b = born_terms(t["o_b"], t["s_b"], *((t["m0_b"], t["d0_b"]) if neck else ()))
        integral = jnp.concatenate([term_a, term_b])[pair_table].sum(1)
        born, db_di = _born_radii_xla(t, integral)
        inv_b = 1.0 / born
        e_self, de_db_self = _gb_self(spec, t["self_q2"], inv_b)
        e = e + esum(e_self) + esum(sa * inv_b**6)
        # ------------------------------------------------ GB: pair term
        b_i, b_j = born[ii_j], born[jj_j]
        alpha2 = b_i * b_j
        q4 = r2 / (4.0 * alpha2)
        ex = jnp.exp(-q4)
        inv_f = jax.lax.rsqrt(r2 + alpha2 * ex)
        gcut = (r < gb_cutoff).astype(jd) if gb_cut else 1.0
        e_pair, x = _gb_pair_xla(spec, inv_f, gcut * t["pq_u"])
        e = e + esum(e_pair)
        s = s + x * (1.0 - 0.25 * ex)
        # ------------------------------------------------ GB: Born-radius chain rule
        x = x * ex * (1.0 + q4)
        de_db = de_db_self - 6.0 * sa * inv_b**7 + 0.5 * jnp.concatenate([x * b_j, x * b_i])[pair_table].sum(1)
        chain = de_db * db_di
        c = (s + (chain[ii_j] * dterm_a + chain[jj_j] * dterm_b) * inv_r)[:, None] * d
        return e, jnp.concatenate([c, -c])[pair_table].sum(1)

    return pairs


# ================================================================================================ Pallas
# XLA evaluates the dense pair terms as a handful of kernels that write (n, n) intermediates (distances, the
# coefficient matrices S and W, the Born-integral derivative) to memory and read them back: memory-bound at the GPU's
# bandwidth (294 MB per call for 553 replicas of 120 atoms on an L40S). Here three passes over the pairs (the three
# steps of the module docstring), each a grid of row tiles x chunks of columns, recompute the distances in registers
# and pass only per-atom vectors between them.
#
# The function is written for one conformation and batched by ``jax.custom_batching.custom_vmap``: under ``vmap`` over
# replicas (tables unbatched) one grid covers the whole batch, ``G`` replicas of a system per program (their table
# strip then comes from L1 after the first; on an L40S this did not pay, G = 1 is fastest); any other batching (tables
# batched too) falls back to one replica per program through Pallas' own batching rule.
#
# Passes 2 and 3 are symmetric in (i, j) and visit each pair once (row tiles against the column chunks from their
# diagonal block on, column contributions as per-row-tile partials summed afterwards, no atomics); pass 1 (I_i and I_j
# use different radii) visits every ordered pair. Every launch shape (row tile, column chunk, warps, stages) lands
# within 10%: the kernels are bound by their arithmetic, not by memory.
#
# Tile skipping: with both cutoffs on (nonbonded and GB), every term of a pair beyond the cutoff is exactly zero. Per
# replica and call, XLA builds (``tile_lists``) each row tile's list of near column chunks: those whose axis-aligned
# bounding boxes (real atoms only; ghosts and padding contribute nothing) come within the cutoff plus SKIP_MARGIN (on a
# 16x16 dimer boxes skip 45% of the tile pairs, bounding spheres 40%, the exact minimum distance 49.5%). The passes
# loop over their row tile's list only, and pass 2 and 3 write column partials only for listed chunks; a small kernel
# per column chunk then sums the partials of the row tiles that listed it, in ascending row tile order (passes 2 and
# 3's column sums, deterministic). Exact: with every tile pair listed (``LIST_ALL``) the result is bitwise the same.
BI, BJ = 16, 16  # row tile, column chunk (BI a multiple of BJ)
G = 1  # replicas per program (same system)
NUM_WARPS = 2
NUM_STAGES = 1
# Per-pair reciprocals, logs and exps through the hardware approximations (rcp.approx, lg2.approx, ex2.approx: a few
# ulp, as OpenMM's CUDA platform) instead of IEEE division and libdevice; the kernels are compute-bound and these were
# most of the instructions.
FAST_MATH = True
SKIP = True  # skip tile pairs beyond the cutoff through near-chunk lists
SKIP_MIN_ATOMS = 256  # only for batches padded to at least this many atoms: smaller molecules rarely have a tile pair
# beyond 2 nm, and the in-kernel test cost the 120-atom 8-mer ~2% (16x16 dimer, 552 atoms: pair kernels 765 -> 538 us)
SKIP_MARGIN = 1e-3  # nm added to the cutoff in the tile test, against float32 rounding of the box distances
LIST_ALL = False  # testing: list every tile pair (the list path skipping nothing)
PAD_SPACING = 7.0  # nm between the extra padding atoms (beyond the batch's ghosts), all far from everything

PAIR_KEYS = ("a12", "b6", "qq_rf", "qq_all", "pq")
NECK_KEYS = ("neck_m0", "neck_d0", "neck_rmax")
ATOM_KEYS = ("orad", "srad", "alpha", "beta", "gamma", "radius", "sa", "self_q2")


def _math_ops(plt: ModuleType) -> SimpleNamespace:
    """rcp / log / exp for the kernels: FAST_MATH hardware approximations, else IEEE division and libdevice."""
    if not FAST_MATH:
        return SimpleNamespace(rcp=lambda x: 1.0 / x, log=jnp.log, exp=jnp.exp)

    def asm(op: str, x: jax.Array) -> jax.Array:
        return plt.elementwise_inline_asm(
            f"{op} $0, $1;",
            args=[x],
            constraints="=r,r",
            pack=1,
            result_shape_dtypes=[jax.ShapeDtypeStruct(x.shape, x.dtype)],
        )[0]

    return SimpleNamespace(
        rcp=lambda x: asm("rcp.approx.ftz.f32", x),
        log=lambda x: asm("lg2.approx.ftz.f32", x) * float(np.log(2.0)),
        exp=lambda x: asm("ex2.approx.ftz.f32", x * float(np.log2(np.e))),
    )


def tile_boxes(x: jax.Array, real: jax.Array, T: int) -> jax.Array:
    """(B, 6, npad // T): lower and upper corner of the axis-aligned box of each T-atom tile's real atoms, for x
    (B, 3, npad) and the ``real`` mask of ``kernel_tables`` (no real atom: lower +inf, upper -inf).
    """
    B, _, npad = x.shape
    xt = x.reshape(B, 3, npad // T, T)
    m = real.reshape(npad // T, T) > 0
    lo = jnp.where(m, xt, jnp.inf).min(-1)
    hi = jnp.where(m, xt, -jnp.inf).max(-1)
    return jnp.concatenate([lo, hi], 1)


def near_tiles(br: jax.Array, bc: jax.Array, cut: float) -> jax.Array:
    """(B, row tiles, column chunks) bool: the two boxes come within ``cut`` (both non-empty). A NaN or inf
    coordinate makes its tile near everything, so the kernels still evaluate it and the NaN reaches the result.
    """
    gap = jnp.maximum(
        0.0, jnp.maximum(bc[:, :3, None, :] - br[:, 3:, :, None], br[:, :3, :, None] - bc[:, 3:, None, :])
    )
    empty = (br[:, 0, :, None] > br[:, 3, :, None]) | (bc[:, 0, None, :] > bc[:, 3, None, :])
    return ~empty & ~((gap * gap).sum(1) > cut * cut)  # not "<=": NaN gaps count as near


def _compact(mask: jax.Array) -> jax.Array:
    """Indices of the True entries along the last axis first, in ascending order (the rest of the row: 0, never
    read). A cumulative sum gives each True entry its own slot and each False entry its own out-of-range index
    (dropped),
    so the scatter indices are unique and every slot is written at most once (deterministic); argsort did the same in
    ~27 us per list for a 210-replica dimer batch.
    """
    n = mask.shape[-1]
    k = jnp.broadcast_to(jnp.arange(n, dtype=jnp.int32), mask.shape)
    slot = jnp.where(mask, jnp.cumsum(mask, -1, dtype=jnp.int32) - 1, n + k)  # n + k: dropped, distinct
    flat = lambda a: a.reshape(-1, n)
    rows = jnp.arange(flat(mask).shape[0])[:, None]
    out = jnp.zeros(flat(mask).shape, jnp.int32).at[rows, flat(slot)].set(flat(k), mode="drop", unique_indices=True)
    return out.reshape(mask.shape)


def tile_lists(near: jax.Array) -> dict[str, jax.Array]:
    """Per replica, from ``near`` (B, row tiles, column chunks): pass 1's list (every near chunk) with bounds
    (B, tiles, 2) [0, count]; passes 2 and 3's list (near chunks of the row tile's diagonal block, then near chunks
    right of it) with bounds (B, tiles, 3) [0, diagonal count, total]; and per column chunk the row tiles whose
    pass 2 / 3 list has it right of their diagonal block, ascending, with counts (B, chunks).
    """
    nt, nc = near.shape[1:]
    rpt = nc // nt  # column chunks per row tile
    t, k = jnp.arange(nt)[:, None], jnp.arange(nc)[None, :]
    diag, upper = near & (k // rpt == t), near & (k // rpt > t)
    nd, nu = diag.sum(-1, dtype=jnp.int32), upper.sum(-1, dtype=jnp.int32)
    zero = jnp.zeros_like(nd)
    return dict(
        l1=_compact(near),
        b1=jnp.stack([zero, near.sum(-1, dtype=jnp.int32)], -1),
        l2=_compact(diag | upper),
        b2=jnp.stack([zero, nd, nd + nu], -1),
        inv=_compact(jnp.swapaxes(upper, 1, 2)),
        ninv=upper.sum(1, dtype=jnp.int32),
    )


def skips(spec: EnergySpec, npad: int) -> bool:
    """Whether the kernels skip far tile pairs for this force field (both cutoffs on) and padded atom count."""
    return SKIP and spec.use_cut and spec.gb_cut and npad >= SKIP_MIN_ATOMS


def make_pairs_pallas(
    spec: EnergySpec, acc: DTypeLike
) -> Callable[[dict[str, jax.Array], jax.Array], tuple[jax.Array, jax.Array]]:
    """``pairs(kt, pos) -> (energy, gradient (n_atoms, 3) float32)`` for one conformation, ``kt`` from
    ``kernel_tables``; ``spec`` an ``energy.EnergySpec`` (cutoffs, GB constants, neck). Under ``vmap`` over
    ``pos`` alone it runs ``G`` replicas per program.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    f32 = jnp.float32
    acc = jnp.dtype(acc)
    use_cut, cutoff, krf, crf = spec.use_cut, spec.cutoff, spec.krf, spec.crf
    gb_cut, gb_cutoff, neck = spec.gb_cut, spec.gb_cutoff, spec.neck
    params = plt.CompilerParams(num_warps=NUM_WARPS, num_stages=NUM_STAGES)
    ops = _math_ops(plt)
    rcp, exp = ops.rcp, ops.exp
    born_term = functools.partial(_born_term_pallas, spec, ops)
    pair_terms = functools.partial(_gb_pair_pallas, spec, ops)
    skip_cut = max(cutoff, gb_cutoff) + SKIP_MARGIN

    def chunk_loop(
        lists: tuple | None, g: jax.Array, part: int, dense: tuple, body: Callable[[Any, Any], Any], carry: Any
    ) -> Any:
        """fori_loop of ``body(k, carry)`` over column chunks: without ``lists`` the chunks ``dense`` = (lo, hi); with
        (list ref, bounds ref) the listed chunks between bounds ``part`` and ``part + 1`` of this program's row tile.
        """
        if lists is None:
            return jax.lax.fori_loop(*dense, body, carry)
        l_ref, b_ref = lists
        t = pl.program_id(1)
        return jax.lax.fori_loop(b_ref[g, t, part], b_ref[g, t, part + 1], lambda s, c: body(l_ref[g, t, s], c), carry)

    def each_replica(n_rep: int, one: Callable[[jax.Array], None]) -> None:
        """Run ``one(g)`` for the program's replicas g = 0 .. n_rep - 1."""
        jax.lax.fori_loop(0, n_rep, lambda g, c: (one(g), c)[1], 0)

    def geometry(
        x_ref: Any, g: jax.Array, i0: jax.Array, j0: jax.Array
    ) -> tuple[list[jax.Array], jax.Array, jax.Array, jax.Array, jax.Array]:
        """d (3 tiles, x_i - x_j), r2, inv_r, r, off-diagonal mask for replica g, row tile i0, column chunk j0."""
        xi = [x_ref[g, c, pl.ds(i0, BI)] for c in range(3)]
        xj = [x_ref[g, c, pl.ds(j0, BJ)] for c in range(3)]
        d = [xi[c][:, None] - xj[c][None, :] for c in range(3)]
        ii = i0 + jax.lax.broadcasted_iota(jnp.int32, (BI, BJ), 0)
        jj = j0 + jax.lax.broadcasted_iota(jnp.int32, (BI, BJ), 1)
        off = ii != jj
        r2 = jnp.where(off, d[0] * d[0] + d[1] * d[1] + d[2] * d[2], 1.0)
        inv_r = jax.lax.rsqrt(r2)
        return d, r2, inv_r, r2 * inv_r, off

    def neck_tiles(refs: Sequence[Any], i0: jax.Array, j0: jax.Array) -> tuple:
        if not neck:
            return None, None, None
        return tuple(r[pl.ds(i0, BI), pl.ds(j0, BJ)] for r in refs)

    def split_lists(
        skip: bool, refs: tuple
    ) -> tuple[tuple | None, tuple]:  # (list and bounds refs or None, the other refs)
        return (tuple(refs[:2]), refs[2:]) if skip else (None, refs)

    # ------------------------------------------------ pass 1: Born integral -> Born radius, dB/dI
    def pass1(skip: bool, x_ref: Any, at_ref: Any, *refs: Any) -> None:
        lists, refs = split_lists(skip, refs)
        neck_refs, (b_ref, db_ref) = refs[: 3 * neck], refs[3 * neck :]
        n_rep, npad = x_ref.shape[0], x_ref.shape[2]
        i0 = pl.program_id(1) * BI
        o_i = at_ref[0, pl.ds(i0, BI)]
        alpha, beta, gamma, radius = (at_ref[c, pl.ds(i0, BI)] for c in (2, 3, 4, 5))

        def one(g: jax.Array) -> None:
            def body(k: jax.Array, integral: jax.Array) -> jax.Array:
                j0 = k * BJ
                d, r2, inv_r, r, off = geometry(x_ref, g, i0, j0)
                s_j = at_ref[1, pl.ds(j0, BJ)]
                m0, d0, rmax = neck_tiles(neck_refs, i0, j0)
                term, _ = born_term(r, inv_r, inv_r * inv_r, o_i[:, None], s_j[None, :], off, m0, d0, rmax, True)
                return integral + term

            integral = chunk_loop(lists, g, 0, (0, npad // BJ), body, jnp.zeros((BI, BJ), f32)).sum(1)
            psi = integral * o_i
            th = jnp.tanh(alpha * psi - beta * psi * psi + gamma * psi * psi * psi)
            born = 1.0 / jnp.maximum(1.0 / o_i - th / radius, 1e-8)
            b_ref[g, :] = born
            db_ref[g, :] = (
                o_i * born * born * (1.0 - th * th) * (alpha - 2.0 * beta * psi + 3.0 * gamma * psi * psi) / radius
            )

        each_replica(n_rep, one)

    # Passes 2 and 3 are symmetric in (i, j): a program (row tile i0) visits the column chunks of its diagonal block
    # (every ordered pair inside the block, rows only) and the chunks right of it, adding each pair to its row atom
    # and, negated, to a column partial (row tile, channel, atom) that ``run`` sums over the row tiles. Chunks left
    # of the block belong to earlier row tiles. Half the pair evaluations, no atomics.

    # ------------------------------------------------ pass 2: LJ, Coulomb, GB pair term, dE/dB
    def pass2(skip: bool, x_ref: Any, at_ref: Any, *refs: Any) -> None:
        lists, refs = split_lists(skip, refs)
        b_ref, db_ref, a12_ref, b6_ref, qrf_ref, qall_ref, pq_ref, g_ref, dedb_ref, e_ref, col_ref = refs
        n_rep, npad = x_ref.shape[0], x_ref.shape[2]
        i0 = pl.program_id(1) * BI
        sa, self_q2 = at_ref[6, pl.ds(i0, BI)], at_ref[7, pl.ds(i0, BI)]
        tile = lambda ref, j0: ref[pl.ds(i0, BI), pl.ds(j0, BJ)]

        def one(g: jax.Array) -> None:
            born_i = b_ref[g, pl.ds(i0, BI)]

            def terms(k: jax.Array) -> tuple[jax.Array, list[jax.Array], jax.Array, jax.Array, jax.Array, jax.Array]:
                j0 = k * BJ
                d, r2, inv_r, r, off = geometry(x_ref, g, i0, j0)
                inv_r2 = inv_r * inv_r
                inv_r6 = inv_r2 * inv_r2 * inv_r2
                cut = (r < cutoff).astype(f32) if use_cut else 1.0
                a12, b6, qrf, qall = (tile(ref, j0) for ref in (a12_ref, b6_ref, qrf_ref, qall_ref))
                lj12, lj6 = a12 * inv_r6 * inv_r6, b6 * inv_r6
                e_nb = cut * (lj12 - lj6 + qall * inv_r + qrf * (krf * r2 - crf))
                s = cut * ((6.0 * lj6 - 12.0 * lj12) * inv_r2 - qall * inv_r * inv_r2 + 2.0 * krf * qrf)
                born_j = b_ref[g, pl.ds(j0, BJ)]
                alpha2 = born_i[:, None] * born_j[None, :]
                q4 = 0.25 * r2 * rcp(alpha2)
                ex = exp(-q4)
                f2 = r2 + alpha2 * ex
                inv_f = jax.lax.rsqrt(f2)
                gmask = (off & (r < gb_cutoff)) if gb_cut else off
                e_pair, xx = pair_terms(inv_f, f2 * inv_f, jnp.where(gmask, tile(pq_ref, j0), 0.0))
                s = jnp.where(off, s + xx * (1.0 - 0.25 * ex), 0.0)
                e_ij = jnp.where(off, e_nb + e_pair, 0.0)
                q = 0.5 * xx * ex * (1.0 + q4)  # dE/dB_i = sum_j q_ij B_j, dE/dB_j = sum_i q_ij B_i
                return j0, d, s, e_ij, q, born_j

            def diag(
                k: jax.Array, carry: tuple
            ) -> tuple[
                list[jax.Array], jax.Array, jax.Array
            ]:  # inside the diagonal block: every ordered pair, rows only
                gr, dedb, e = carry
                j0, d, s, e_ij, q, born_j = terms(k)
                return [gr[c] + s * d[c] for c in range(3)], dedb + q * born_j[None, :], e + 0.5 * e_ij

            def upper(
                k: jax.Array, carry: tuple
            ) -> tuple[
                list[jax.Array], jax.Array, jax.Array
            ]:  # right of it: each pair once, to the row and (negated) to the column partial
                gr, dedb, e = carry
                j0, d, s, e_ij, q, born_j = terms(k)
                sd = [s * d[c] for c in range(3)]
                for c in range(3):
                    col_ref[g, 0, c, pl.ds(j0, BJ)] = -sd[c].sum(0)
                col_ref[g, 0, 3, pl.ds(j0, BJ)] = (q * born_i[:, None]).sum(0)
                return [gr[c] + sd[c] for c in range(3)], dedb + q * born_j[None, :], e + e_ij

            # accumulated per (row, column-in-chunk) in registers, reduced over the columns once at the end (the
            # energy: in float32 over the chunks, then in acc)
            z = jnp.zeros((BI, BJ), f32)
            carry = chunk_loop(lists, g, 0, (i0 // BJ, (i0 + BI) // BJ), diag, ([z, z, z], z, z))
            gr, dedb, e = chunk_loop(lists, g, 1, ((i0 + BI) // BJ, npad // BJ), upper, carry)
            gr, dedb, e = [a.sum(1) for a in gr], dedb.sum(1), e.astype(acc).sum(1)
            inv_b = 1.0 / born_i
            e_self, dedb_self = _gb_self(spec, self_q2, inv_b)
            inv_b2 = inv_b * inv_b
            inv_b6 = inv_b2 * inv_b2 * inv_b2
            e = e + e_self.astype(acc) + (sa * inv_b6).astype(acc)
            for c in range(3):
                g_ref[g, c, :] = gr[c]
            dedb_ref[g, :] = dedb + dedb_self - 6.0 * sa * inv_b6 * inv_b
            e_ref[g, :] = e

        each_replica(n_rep, one)

    # ------------------------------------------------ pass 3: Born-radius chain rule
    def pass3(skip: bool, x_ref: Any, at_ref: Any, *refs: Any) -> None:
        lists, (c_ref, *refs) = split_lists(skip, refs)
        neck_refs, neck_t_refs, (g_ref, col_ref) = refs[: 3 * neck], refs[3 * neck : 6 * neck], refs[6 * neck :]
        n_rep, npad = x_ref.shape[0], x_ref.shape[2]
        i0 = pl.program_id(1) * BI
        o_i, s_i = at_ref[0, pl.ds(i0, BI)], at_ref[1, pl.ds(i0, BI)]

        def one(g: jax.Array) -> None:
            c_i = c_ref[g, pl.ds(i0, BI)]

            def wd(k: jax.Array) -> tuple[jax.Array, list[jax.Array]]:
                j0 = k * BJ
                d, r2, inv_r, r, off = geometry(x_ref, g, i0, j0)
                inv_r2 = inv_r * inv_r
                o_j, s_j, c_j = at_ref[0, pl.ds(j0, BJ)], at_ref[1, pl.ds(j0, BJ)], c_ref[g, pl.ds(j0, BJ)]
                m0, d0, rmax = neck_tiles(neck_refs, i0, j0)
                _, dt_ij = born_term(r, inv_r, inv_r2, o_i[:, None], s_j[None, :], off, m0, d0, rmax, False)
                m0, d0, rmax = neck_tiles(neck_t_refs, i0, j0)  # [i, j] of the transposed tables: j's integral over i
                _, dt_ji = born_term(r, inv_r, inv_r2, o_j[None, :], s_i[:, None], off, m0, d0, rmax, False)
                w = (c_i[:, None] * dt_ij + c_j[None, :] * dt_ji) * inv_r
                return j0, [w * d[c] for c in range(3)]

            def diag(k: jax.Array, gr: list[jax.Array]) -> list[jax.Array]:
                _, v = wd(k)
                return [gr[c] + v[c] for c in range(3)]

            def upper(k: jax.Array, gr: list[jax.Array]) -> list[jax.Array]:
                j0, v = wd(k)
                for c in range(3):
                    col_ref[g, 0, c, pl.ds(j0, BJ)] = -v[c].sum(0)
                return [gr[c] + v[c] for c in range(3)]

            z = jnp.zeros((BI, BJ), f32)
            gr = chunk_loop(lists, g, 0, (i0 // BJ, (i0 + BI) // BJ), diag, [z, z, z])
            gr = chunk_loop(lists, g, 1, ((i0 + BI) // BJ, npad // BJ), upper, gr)
            for c in range(3):
                g_ref[g, c, :] = gr[c].sum(1)

        each_replica(n_rep, one)

    # ------------------------------------------------ launches
    def run(kt: dict[str, jax.Array], x: jax.Array, group: int) -> tuple[jax.Array, jax.Array]:
        """The three passes on ``x`` (B, 3, npad), B a multiple of ``group``: (energy per replica, gradient
        (B, 3, npad)).
        """
        assert BI % BJ == 0, (BI, BJ)
        B, _, npad = x.shape
        n_tiles = npad // BI
        grid = (B // group, n_tiles)
        full = lambda shape: pl.BlockSpec(shape, lambda b, i: (0,) * len(shape))
        xs = pl.BlockSpec((group, 3, npad), lambda b, i: (b, 0, 0))
        row = pl.BlockSpec((group, BI), lambda b, i: (b, i))
        rows3 = pl.BlockSpec((group, 3, BI), lambda b, i: (b, 0, i))
        vec = pl.BlockSpec((group, npad), lambda b, i: (b, 0))
        cols = lambda ch: pl.BlockSpec((group, 1, ch, npad), lambda b, i: (b, i, 0, 0))
        out_vec = jax.ShapeDtypeStruct((B, npad), f32)
        out3 = jax.ShapeDtypeStruct((B, 3, npad), f32)
        out_cols = lambda ch: jax.ShapeDtypeStruct((B, n_tiles, ch, npad), f32)
        mat = full((npad, npad))
        at = kt["atoms"]
        neck_in = [kt[k] for k in NECK_KEYS] if neck else []
        neck_t_in = [kt[k + "_T"] for k in NECK_KEYS] if neck else []
        # column partials: row tile t wrote the atoms right of its diagonal block; the rest of the buffer is unset
        written = jnp.arange(npad)[None, :] >= (jnp.arange(n_tiles)[:, None] + 1) * BI
        col_sum = lambda col: jnp.where(written[None, :, None, :], col, 0.0).sum(1)

        skip = skips(spec, npad)  # the near-chunk lists are built and passed only then
        if skip:
            near = near_tiles(tile_boxes(x, kt["real"], BI), tile_boxes(x, kt["real"], BJ), skip_cut)
            lst = tile_lists(near | LIST_ALL)
        whole = lambda a: pl.BlockSpec((group,) + a.shape[1:], lambda b, i: (b,) + (0,) * (a.ndim - 1))
        with_list = lambda l, b: ([lst[l], lst[b]], [whole(lst[l]), whole(lst[b])]) if skip else ([], [])
        kernel = lambda f: functools.partial(f, skip)
        l1, l1_specs = with_list("l1", "b1")
        l2, l2_specs = with_list("l2", "b2")
        born, db = pl.pallas_call(
            kernel(pass1),
            out_shape=(out_vec, out_vec),
            grid=grid,
            compiler_params=params,
            in_specs=[xs, full(at.shape)] + l1_specs + [mat] * len(neck_in),
            out_specs=(row, row),
        )(x, at, *l1, *neck_in)
        g2, dedb, e, col2 = pl.pallas_call(
            kernel(pass2),
            out_shape=(out3, out_vec, jax.ShapeDtypeStruct((B, npad), acc), out_cols(4)),
            grid=grid,
            compiler_params=params,
            in_specs=[xs, full(at.shape)] + l2_specs + [vec, vec] + [mat] * len(PAIR_KEYS),
            out_specs=(rows3, row, row, cols(4)),
        )(x, at, *l2, born, db, *(kt[k] for k in PAIR_KEYS))
        if skip:
            chain, g = column_sums(lst, col2, [g2, dedb, db], group)
        else:
            col2 = col_sum(col2)
            chain, g = (dedb + col2[:, 3]) * db, g2 + col2[:, :3]
        g3, col3 = pl.pallas_call(
            kernel(pass3),
            out_shape=(out3, out_cols(3)),
            grid=grid,
            compiler_params=params,
            in_specs=[xs, full(at.shape)] + l2_specs + [vec] + [mat] * (2 * len(neck_in)),
            out_specs=(rows3, cols(3)),
        )(x, at, *l2, chain, *neck_in, *neck_t_in)
        if skip:
            return e.sum(1), column_sums(lst, col3, [g, g3], group)
        return e.sum(1), g + g3 + col_sum(col3)

    def column_sums(lst: dict[str, jax.Array], col: jax.Array, extra: list[jax.Array], group: int) -> Any:
        """Sum of the column partials ``col`` (B, row tiles, channels, npad) per column chunk over the row tiles
        that listed it (ascending), one program per (replica group, column chunk). After pass 2 (``extra`` = g2, dE/dB,
        dB/dI): (chain factor, g2 + columns); after pass 3 (``extra`` = that gradient, g3): the gradient + g3 + columns.
        """
        B, n_tiles, ch, npad = col.shape
        after2 = ch == 4

        def red(inv_ref: Any, ninv_ref: Any, col_ref: Any, *refs: Any) -> None:
            j = pl.program_id(1)
            j0 = j * BJ

            def one(g: jax.Array) -> None:
                def add(s: jax.Array, a: list[jax.Array]) -> list[jax.Array]:
                    t = inv_ref[g, j, s]
                    return [a[c] + col_ref[g, t, c, pl.ds(j0, BJ)] for c in range(ch)]

                a = jax.lax.fori_loop(0, ninv_ref[g, j], add, [jnp.zeros((BJ,), f32)] * ch)
                if after2:
                    g2_ref, dedb_ref, db_ref, chain_ref, out_ref = refs
                    chain_ref[g, :] = (dedb_ref[g, :] + a[3]) * db_ref[g, :]
                    for c in range(3):
                        out_ref[g, c, :] = g2_ref[g, c, :] + a[c]
                else:
                    gp_ref, g3_ref, out_ref = refs
                    for c in range(3):
                        out_ref[g, c, :] = gp_ref[g, c, :] + g3_ref[g, c, :] + a[c]

            each_replica(group, one)

        whole = lambda a: pl.BlockSpec((group,) + a.shape[1:], lambda b, j: (b,) + (0,) * (a.ndim - 1))
        chunk = pl.BlockSpec((group, BJ), lambda b, j: (b, j))
        chunk3 = pl.BlockSpec((group, 3, BJ), lambda b, j: (b, 0, j))
        out3 = jax.ShapeDtypeStruct((B, 3, npad), f32)
        specs = [chunk3, chunk, chunk] if after2 else [chunk3, chunk3]
        out = pl.pallas_call(
            red,
            grid=(B // group, npad // BJ),
            compiler_params=plt.CompilerParams(num_warps=1, num_stages=1),
            out_shape=(jax.ShapeDtypeStruct((B, npad), f32), out3) if after2 else out3,
            in_specs=[whole(lst["inv"]), whole(lst["ninv"]), whole(col)] + specs,
            out_specs=(chunk, chunk3) if after2 else chunk3,
        )(lst["inv"], lst["ninv"], col, *extra)
        return out

    def to_soa(
        kt: dict[str, jax.Array], pos: jax.Array
    ) -> jax.Array:  # (..., n, 3) -> (..., 3, npad), extra padding atoms far from everything and each other
        n, npad = pos.shape[-2], kt["a12"].shape[-1]
        far = jnp.zeros((npad - n, 3), f32).at[:, 0].set(-1e3 - PAD_SPACING * jnp.arange(npad - n, dtype=f32))
        far = jnp.broadcast_to(far, pos.shape[:-2] + far.shape)
        return jnp.swapaxes(jnp.concatenate([pos.astype(f32), far], -2), -1, -2)

    @jax.custom_batching.custom_vmap
    def pairs_pallas(kt: dict[str, jax.Array], pos: jax.Array) -> tuple[jax.Array, jax.Array]:
        e, g = run(kt, to_soa(kt, pos)[None], 1)
        return e[0], g[0, :, : pos.shape[0]].T

    @pairs_pallas.def_vmap
    def pairs_vmap(
        axis_size: int, in_batched: Sequence[Any], kt: dict[str, jax.Array], pos: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array], tuple[bool, bool]]:
        kt_batched, pos_batched = in_batched
        if any(jax.tree.leaves(kt_batched)) or not pos_batched:  # one replica per program
            kt_b = jax.tree.map(lambda a, b: a if b else jnp.broadcast_to(a, (axis_size,) + a.shape), kt, kt_batched)
            pos_b = pos if pos_batched else jnp.broadcast_to(pos, (axis_size,) + pos.shape)
            out = jax.vmap(lambda k, p: (lambda e, g: (e[0], g[0]))(*run(k, to_soa(k, p)[None], 1)))(kt_b, pos_b)
            n = pos.shape[-2]
            return (out[0], jnp.swapaxes(out[1][:, :, :n], 1, 2)), (True, True)
        B, n = pos.shape[0], pos.shape[1]
        group = min(G, B)
        Bp = -(-B // group) * group
        x = to_soa(kt, jnp.concatenate([pos, jnp.broadcast_to(pos[:1], (Bp - B,) + pos.shape[1:])]))
        e, g = run(kt, x, group)
        return (e[:B], jnp.swapaxes(g[:B, :, :n], 1, 2)), (True, True)

    return pairs_pallas


# ================================================================================================ tables
def neck_matrix(table: np.ndarray, index: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """(n, n) neck parameter, [i, j] = get*(radindex_i, radindex_j): OpenMM's ``_createUniqueTable``'s bilinear
    interpolation of ``table`` (21 x 21) between atom j's (first) and atom i's (second) table positions, in the same
    order of operations.
    """
    (a1, a2), (wa1, wa2) = (index[None, :, k] for k in (0, 1)), (weight[None, :, k] for k in (0, 1))
    (b1, b2), (wb1, wb2) = (index[:, None, k] for k in (0, 1)), (weight[:, None, k] for k in (0, 1))
    return wa1 * wb1 * table[a1, b1] + wa1 * wb2 * table[a1, b2] + wa2 * wb1 * table[a2, b1] + wa2 * wb2 * table[a2, b2]


NB_ATOM_KEYS = ("sigma", "epsilon", "charge", "gb_charge", "orad", "srad", "alpha", "beta", "gamma")
NB_SHARED_KEYS = (
    "pref", "dielectric_offset", "sa_factor", "probe_radius",
    "neck_m0_table", "neck_d0_table", "neck_offset", "neck_cut", "neck_scale",
)  # fmt: skip


def nonbonded_parts(p: dict) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """``(constants, shared, own)`` of ``p``'s nonbonded terms: ``constants`` the force field's global ones that the
    kernels branch on (``energy.EnergySpec`` fields), ``shared`` its other constants (float64 scalars, the 21 x 21 neck
    tables), ``own`` unpadded numpy arrays per atom (LJ, charges, GB radii and tanh coefficients, neck table positions)
    and per excluded pair / 1-4 exception (atom indices its own). Parts concatenate (indices offset) into a larger
    system's: nothing here is per pair.
    """
    excluded = np.asarray(p["nb_exclusions"], np.int32).reshape(-1, 2)
    if p["exc_indices"] is None:
        exc_ij, exc = np.zeros((0, 2), np.int32), [np.zeros(0)] * 3
    else:
        exc_ij = np.asarray(p["exc_indices"], np.int32).reshape(-1, 2)
        exc = [as_float(p[k]) for k in ("exc_sigma", "exc_epsilon", "exc_chargeprod")]
    kappa = float(p["gb_kappa"])
    if kappa > 0:  # E_self = -0.5*K*q^2*(1/eps_in - exp(-kappa*B)/eps_out)/B; pair the same with B -> f
        inv_ein, inv_eout = 1.0 / float(p["gb_solute_dielectric"]), 1.0 / float(p["gb_solvent_dielectric"])
        pref = -float(p["gb_electric_constant"])
    else:  # (1/eps_in - 1/eps_out) folded into the prefactor
        inv_ein = inv_eout = 0.0
        pref = float(p["gb_prefactor"])
    use_cut = bool(p["nb_use_cutoff"])
    neck = p.get("gb_neck_m0_table") is not None
    own = dict(
        sigma=as_float(p["nb_sigma"]),
        epsilon=as_float(p["nb_epsilon"]),
        charge=as_float(p["nb_charge"]),
        gb_charge=as_float(p["gb_charge"]),
        orad=as_float(p["gb_offset_radius"]),
        srad=as_float(p["gb_scaled_radius"]),
        **{k: as_float(p[f"gb_{k}"]) for k in ("alpha", "beta", "gamma")},
        exclusions=excluded,
        exc_ij=exc_ij,
        exc_sigma=exc[0],
        exc_epsilon=exc[1],
        exc_chargeprod=exc[2],
    )
    shared = dict(
        pref=np.float64(pref),
        dielectric_offset=np.float64(p["gb_dielectric_offset"]),
        sa_factor=np.float64(p["gb_sa_factor"]),
        probe_radius=np.float64(p["gb_probe_radius"]),
    )
    if neck:
        own.update(neck_index=np.asarray(p["gb_neck_index"], np.int32), neck_weight=as_float(p["gb_neck_weight"]))
        shared.update(
            neck_m0_table=as_float(p["gb_neck_m0_table"]),
            neck_d0_table=as_float(p["gb_neck_d0_table"]),
            neck_offset=np.float64(p["gb_neck_offset"]),
            neck_cut=np.float64(p["gb_neck_cut"]),
            neck_scale=np.float64(p["gb_neck_scale"]),
        )
    constants = dict(
        use_cut=use_cut,
        cutoff=float(p["nb_cutoff"]),
        krf=float(p["nb_krf"]) if use_cut else 0.0,
        crf=float(p["nb_crf"]) if use_cut else 0.0,
        kappa=kappa,
        inv_ein=inv_ein,
        inv_eout=inv_eout,
        gb_cut=bool(p["gb_use_cutoff"]),
        gb_cutoff=float(p["gb_cutoff"]),
        neck=neck,
    )
    return constants, shared, own


def nonbonded_sizes(own: dict) -> dict:
    """Sizes of the per-term nonbonded tables of ``nonbonded_parts`` ``own`` (excluded pairs, 1-4 exceptions)."""
    return dict(n_exclusions=len(own["exclusions"]), n_exceptions=len(own["exc_ij"]))


def nonbonded_atom_tables(own: dict, shared: dict, n: int, sizes: dict, wd: DTypeLike) -> dict[str, Any]:
    """The nonbonded tables of ``nonbonded_parts`` ``own`` / ``shared``, padded to ``n`` atoms (ghosts) and ``sizes``
    (``nonbonded_sizes`` keys; excluded pairs and exceptions padded with the pair (0, 0), which sets nothing off the
    diagonal), host (numpy) arrays in ``wd`` (the energy accumulation dtype: the pair matrices are formed in it, then
    cast to the compute dtype). ``nonbonded_pair_tables`` forms the pair matrices from them on the device.
    """
    W = lambda a: np.asarray(a, wd)
    I = lambda a: np.asarray(a, np.int32)  # noqa: E741
    nx = sizes["n_exceptions"]
    # ghosts: offset radius GHOST_OFFSET_RADIUS, scaled radius 0 (nothing added to any Born integral), tanh(0)
    t = {k: W(pad_rows(own[k], n, GHOST_OFFSET_RADIUS if k == "orad" else 0)) for k in NB_ATOM_KEYS}
    t.update(
        n_real=I(len(own["sigma"])),
        exclusions=I(pad_rows(own["exclusions"], sizes["n_exclusions"])),
        exc_ij=I(pad_rows(own["exc_ij"], nx)),
        **{k: W(pad_rows(own[k], nx)) for k in ("exc_sigma", "exc_epsilon", "exc_chargeprod")},
        **{k: W(shared[k]) for k in NB_SHARED_KEYS if k in shared},
    )
    if "neck_index" in own:  # ghosts: weight 0 (and cut out of the pair tables)
        t.update(neck_index=I(pad_rows(own["neck_index"], n)), neck_weight=W(pad_rows(own["neck_weight"], n)))
    return t


def nonbonded_pair_tables(spec: EnergySpec, a: dict[str, jax.Array]) -> dict[str, jax.Array]:
    """The tables ``make_nonbonded`` reads, from one system's ``nonbonded_atom_tables`` ``a`` (jittable): dense pair
    matrices ("dense"), their unique-pair copies ("unique") or ``kernel_tables`` ("pallas"), and the per-atom GB
    parameters, in the compute dtype of ``spec.dtype``. The pair matrices are formed in ``a``'s dtype and then cast;
    every pair with a ghost is zero.
    """
    jd = jnp.dtype(PRECISIONS[spec.dtype][0])
    n = spec.n_atoms
    real = jnp.arange(n) < a["n_real"]
    real2 = real[:, None] & real[None, :]
    zero = jnp.zeros((), a["sigma"].dtype)
    # ---------------------------------------------------------------- LJ, Coulomb, 1-4 exceptions
    ex = a["exclusions"]
    mask = jnp.triu(real2, k=1).at[ex[:, 0], ex[:, 1]].set(False)  # exclusions are (i < j)
    mask = mask | mask.T  # non-excluded pairs, symmetric, zero diagonal
    sigma, epsilon, charge = a["sigma"], a["epsilon"], a["charge"]
    sig = (sigma[None, :] + sigma[:, None]) / 2.0  # Lorentz-Berthelot
    eps = jnp.sqrt(epsilon[None, :] * epsilon[:, None])
    qq = charge[None, :] * charge[:, None]
    a12 = jnp.where(mask, 4.0 * eps * sig**12, zero)
    b6 = jnp.where(mask, 4.0 * eps * sig**6, zero)
    qq_rf = jnp.where(mask, ONE_4PI_EPS0 * qq, zero)  # pairs that get the reaction-field form
    # pairs that get 1/r: the same plus the 1-4 exceptions (disjoint from `mask`; always far inside the cutoff)
    i, j = a["exc_ij"][:, 0], a["exc_ij"][:, 1]
    sym = lambda m, v: m.at[i, j].set(v).at[j, i].set(v)
    es, ee = a["exc_sigma"], a["exc_epsilon"]
    a12 = sym(a12, 4.0 * ee * es**12)
    b6 = sym(b6, 4.0 * ee * es**6)
    qq_all = sym(qq_rf, ONE_4PI_EPS0 * a["exc_chargeprod"])
    # ------------------------------------------------- GB: GBNeck2 (GB99dms, GBn2) with the neck term and kappa > 0;
    # without a neck, plain OBC
    J = lambda x: x.astype(jd)
    pref, gb_charge = a["pref"], a["gb_charge"]
    pq = jnp.where(real2, pref * (gb_charge[None, :] * gb_charge[:, None]), zero)
    orad, srad = J(a["orad"]), J(a["srad"])
    radius = orad + J(a["dielectric_offset"])
    sa = J(a["sa_factor"]) * (radius + J(a["probe_radius"])) ** 2 * radius**6  # E_sa = sa / B^6
    sa = jnp.where(real, sa, 0.0)
    t = dict(
        orad=orad,
        radius=radius,
        sa=sa,
        self_q2=J(0.5 * pref * gb_charge**2),
        **{k: J(a[k]) for k in ("alpha", "beta", "gamma")},
    )  # ghosts: tanh(0), B = orad
    if spec.neck:  # [i, j]: atom i's Born integral picks up neckScale*m0_ij/(1 + 100 dd^2 + 3e5 dd^6), dd = r - d0_ij
        index, weight = a["neck_index"], a["neck_weight"]
        m0, d0 = (neck_matrix(a[k], index, weight) for k in ("neck_m0_table", "neck_d0_table"))
        neck_radius = a["orad"] + a["neck_offset"]
        rmax = neck_radius[:, None] + neck_radius[None, :] + a["neck_cut"]
        neck_m0 = jnp.where(real2, a["neck_scale"] * m0, zero)
        neck_d0, neck_rmax = jnp.where(real2, d0, zero), jnp.where(real2, rmax, zero)
    if spec.pair_mode in ("dense", "pallas"):
        t.update(a12=J(a12), b6=J(b6), qq_rf=J(qq_rf), qq_all=J(qq_all), srad=srad, pq=J(pq))
        if spec.neck:
            t.update(neck_m0=J(neck_m0), neck_d0=J(neck_d0), neck_rmax=J(neck_rmax))
    else:
        ii, jj = np.triu_indices(n, 1)  # unique pairs, ii < jj
        t.update(
            a12_u=J(a12[ii, jj]),
            b6_u=J(b6[ii, jj]),
            qq_rf_u=J(qq_rf[ii, jj]),
            qq_all_u=J(qq_all[ii, jj]),
            pq_u=J(pq[ii, jj]),
            o_a=orad[ii],
            s_a=srad[jj],
            o_b=orad[jj],
            s_b=srad[ii],
        )  # a: ii integrates over jj; b: reverse
        if spec.neck:
            t.update(
                m0_a=J(neck_m0[ii, jj]),
                d0_a=J(neck_d0[ii, jj]),
                m0_b=J(neck_m0[jj, ii]),
                d0_b=J(neck_d0[jj, ii]),
                rmax_u=J(neck_rmax[ii, jj]),
            )
    if spec.pair_mode == "pallas":
        assert jd == jnp.float32, "the pair kernels compute in float32 (dtype 'float32' or 'mixed')"
        t["kt"] = kernel_tables(t, spec.neck, GHOST_OFFSET_RADIUS, a["n_real"], a["dielectric_offset"])
        for k in PAIR_KEYS + (NECK_KEYS if spec.neck else ()):  # only their padded copies in kt are used
            del t[k]
    return t


def kernel_tables(
    t: dict,
    neck: bool,
    ghost_offset_radius: float,
    n_real: int | jax.Array | None = None,
    dielectric_offset: float | jax.Array | None = None,
) -> dict:
    """The dense tables of ``nonbonded_pair_tables`` padded to a whole number of tiles (padding atoms: ghosts), with
    the neck tables also transposed (the j -> i direction of the Born integral, pass 3), and ``real``: 1 for the
    system's ``n_real`` real atoms (default all), 0 for ghosts and padding (left out of the tile boxes).
    ``dielectric_offset``: the force field's (default: read off atom 0, on the host).
    """
    n = t["a12"].shape[0]
    npad = -(-n // max(BI, BJ)) * max(
        BI, BJ
    )  # a whole number of tiles (not a power of two: 552 atoms -> 560, not 1024)
    p2 = lambda a: jnp.zeros((npad, npad), jnp.float32).at[:n, :n].set(a.astype(jnp.float32))
    p1 = lambda a, fill=0.0: jnp.full((npad,), fill, jnp.float32).at[:n].set(a.astype(jnp.float32))
    out = {k: p2(t[k]) for k in PAIR_KEYS}
    if neck:
        for k in NECK_KEYS:
            out[k] = p2(t[k])
            out[k + "_T"] = p2(t[k].T)
    # rows: ATOM_KEYS. Padding atoms are ghosts: offset radius GHOST_OFFSET_RADIUS (radius = that + the dielectric
    # offset), everything else zero.
    if dielectric_offset is None:
        dielectric_offset = float(np.asarray(t["radius"][0] - t["orad"][0]))
    fill = dict(orad=ghost_offset_radius, radius=ghost_offset_radius + dielectric_offset)
    out["atoms"] = jnp.stack([p1(t[k], fill.get(k, 0.0)) for k in ATOM_KEYS])
    out["real"] = (jnp.arange(npad) < (n if n_real is None else n_real)).astype(jnp.float32)
    return out
