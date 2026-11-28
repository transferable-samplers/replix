"""Pairwise distance constraints (``HBonds``): SHAKE on positions and RATTLE on velocities, by Jacobi sweeps (every
constraint updated at once, so the solve vectorises), standing in for OpenMM's CCMA.

    make_constraint_solver(dt, tolerance, max_iterations, state_dtype, n_sweeps, kernel) -> (shake, rattle)
        shake(c, x_ref, x) -> x         rattle(c, x, v, step=None) -> v
        kernel None                  shake_xla / rattle_xla        XLA sweeps, fused into the integrator step
        kernel "float32"/"float64"   shake_pallas / rattle_pallas  one GPU program per replica, multipliers in
                                                                   that dtype

Both run the same sweep, side by side below: SHAKE moves along the *reference* bond vectors (the pre-step positions),
RATTLE removes the relative velocity along each bond (as ``minimize.shake_positions``). Either a fixed number of
sweeps (``n_sweeps``) or sweeps until the largest relative violation (|r - d0| / d0; RATTLE |r . dv| step / r^2) is at
most the tolerance, each replica on its own (as OpenMM, which iterates to its tolerance: 1e-8 in openmmtools'
LangevinDynamicsMove). Each sweep shrinks the error by about the coupling between constraints sharing a heavy atom
(inv_mass_heavy cos(angle) / reduced inv_mass, ~0.03 for CH3), so a few sweeps reach float32 resolution for HBonds.
The per-atom corrections are gathered (each atom sums the corrections of the constraints it is in, from a padded
per-atom table, ``constraint_tables``) rather than scattered, in both.

* XLA: the fixed sweeps are unrolled into the step, so XLA fuses them into the integrator; the tolerance mode is a
  ``lax.while_loop``.
* Pallas: XLA runs every sweep as separate kernels that gather the constrained atoms per constraint, write the
  corrections to memory, gather them back per atom and transpose them into the state's layout: ~35 us per solve for
  553 replicas of 120 atoms with 61 HBond constraints on an L40S, about a quarter of an 8-mer REMD step once the forces
  run in Pallas. The arithmetic is negligible even in float64. The kernel keeps the working vector and the
  per-constraint corrections of one replica in a scratch buffer (L1-resident), separated by thread barriers, with the
  same per-atom gather-sum (same table, same order): float64 multipliers give the XLA result bit for bit; float32
  ones (bond vectors still differenced in the state's dtype) are ~2x cheaper with the same residuals, and in the
  tolerance mode hand over to float64 sweeps below float32 resolution (``stages_for``). Batched over replicas by
  Pallas' vmap rule.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike, DTypeLike

from .util import next_pow2

NUM_WARPS = None  # Pallas; None: 2 up to 256 padded atom rows, 4 above (L40S: 210 replicas of a 552-atom dimer 3.2x
# faster with 4 than 1; 64-120 atoms best with 2, 4 up to 1.9x slower)
# Below this relative violation float32 multipliers stop helping (float32 resolution of the bond vector); in the
# tolerance mode the float32 stage stops here and float64 sweeps take over if the tolerance is tighter.
F32_TOLERANCE = 1e-6


# ================================================================================================ handoff
def make_constraint_solver(
    dt: float,
    tol: float,
    max_iterations: int,
    state_dtype: str,
    n_sweeps: int | None = None,
    kernel: str | None = None,
) -> tuple[Callable[[dict, jax.Array, jax.Array], jax.Array], Callable[..., jax.Array]]:
    """``(shake, rattle)`` on ``constraint_tables`` ``c`` (with its ``kt`` entry, ``kernel_tables``, for Pallas):
    ``n_sweeps`` fixed sweeps, or (None) sweeps to the relative tolerance ``tol``, at most ``max_iterations``. ``dt``:
    the timestep (ps), RATTLE's default ``step``. ``kernel``: None for XLA, else the Pallas multipliers' dtype.
    """
    if kernel is None:
        jd = jnp.dtype(state_dtype)
        dt = jnp.asarray(dt, jd)
        shake = lambda c, x_ref, x: shake_xla(c, x_ref, x, tol, max_iterations, n_sweeps)
        rattle = lambda c, x, v, step=None: rattle_xla(
            c, x, v, dt if step is None else step, tol, max_iterations, n_sweeps
        )
        return shake, rattle
    stages = stages_for(kernel, state_dtype, n_sweeps, tol, max_iterations)
    shake = lambda c, x_ref, x: shake_pallas(c["kt"], x_ref, x, stages)
    rattle = lambda c, x, v, step=None: rattle_pallas(c["kt"], x, v, stages, dt if step is None else step)
    return shake, rattle


# ================================================================================================ SHAKE
def _apply(c: dict, x: jax.Array, delta: jax.Array) -> jax.Array:
    """x + inv_mass * (sum of signed constraint corrections ``delta``), gathered per atom."""
    return x + (jnp.concatenate([delta, jnp.zeros((1, 3), x.dtype)])[c["table"]] * c["sign_w"]).sum(1)


def _sweeps(
    sweep: Callable[[tuple[jax.Array, ArrayLike]], tuple[jax.Array, ArrayLike]],
    violation: Callable[[jax.Array], jax.Array],
    a: jax.Array,
    tol: float,
    max_iterations: int,
    n_sweeps: int | None,
) -> jax.Array:
    """``a`` after ``n_sweeps`` sweeps (unrolled), or while ``violation(a) > tol``, at most ``max_iterations``."""
    if n_sweeps is not None:
        for _ in range(n_sweeps):
            a, _ = sweep((a, 0))
        return a
    a, _ = jax.lax.while_loop(lambda s: (s[1] < max_iterations) & (violation(s[0]) > tol), sweep, (a, 0))
    return a


def shake_xla(
    c: dict, x_ref: jax.Array, x: jax.Array, tol: float, max_iterations: int, n_sweeps: int | None = None
) -> jax.Array:
    """SHAKE of ``x`` (n_atoms, 3) against the reference positions ``x_ref``: per sweep and constraint,
    g = (d0^2 - r^2) / (2 red_inv_mass r . r_ref), x += inv_mass g r_ref (signed per atom).
    """
    ci, cj, d0, d0sq, red_inv_mass = c["ci"], c["cj"], c["d0"], c["d0sq"], c["red_inv_mass"]
    r_ref = x_ref[ci] - x_ref[cj]

    def violation(x: jax.Array) -> jax.Array:
        r = x[ci] - x[cj]
        return jnp.max(jnp.where(c["real"], jnp.abs(jnp.sqrt((r * r).sum(1)) - d0) / d0, 0.0))

    def sweep(carry: tuple[jax.Array, ArrayLike]) -> tuple[jax.Array, ArrayLike]:
        x, k = carry
        r = x[ci] - x[cj]
        g = (d0sq - (r * r).sum(1)) / (2.0 * red_inv_mass * (r * r_ref).sum(1))
        return _apply(c, x, g[:, None] * r_ref), k + 1

    return _sweeps(sweep, violation, x, tol, max_iterations, n_sweeps)


def shake_pallas(
    kt: dict,
    x_ref: jax.Array,
    x: jax.Array,
    stages: tuple[tuple[Any, float | None, int], ...],
    return_sweeps: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """``shake_xla`` in the kernel (``_solve``), sweeps in ``stages`` (``stages_for``)."""
    out, k = _solve(kt, x_ref, x, "shake", stages)
    return (out, k) if return_sweeps else out


# ================================================================================================ RATTLE
def rattle_xla(
    c: dict,
    x: jax.Array,
    v: jax.Array,
    step: ArrayLike,
    tol: float,
    max_iterations: int,
    n_sweeps: int | None = None,
) -> jax.Array:
    """RATTLE of the velocities ``v`` at positions ``x``: per sweep and constraint,
    k = r . (v_i - v_j) / (r^2 red_inv_mass), v -= inv_mass k r. ``step``: this replica's timestep (scales the
    convergence test only).
    """
    ci, cj, red_inv_mass = c["ci"], c["cj"], c["red_inv_mass"]
    r = x[ci] - x[cj]
    rsq = (r * r).sum(1)

    def violation(v: jax.Array) -> jax.Array:
        return jnp.max(jnp.where(c["real"], jnp.abs((r * (v[ci] - v[cj])).sum(1)) * step / rsq, 0.0))

    def sweep(carry: tuple[jax.Array, ArrayLike]) -> tuple[jax.Array, ArrayLike]:
        v, k = carry
        k_lag = (r * (v[ci] - v[cj])).sum(1) / (rsq * red_inv_mass)
        return _apply(c, v, -k_lag[:, None] * r), k + 1

    return _sweeps(sweep, violation, v, tol, max_iterations, n_sweeps)


def rattle_pallas(
    kt: dict,
    x: jax.Array,
    v: jax.Array,
    stages: tuple[tuple[Any, float | None, int], ...],
    step: ArrayLike | None = None,
    return_sweeps: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """``rattle_xla`` in the kernel (``_solve``); ``step``: the replica's timestep (scales the tolerance test only)."""
    out, k = _solve(kt, x, v, "rattle", stages, step)
    return (out, k) if return_sweeps else out


# ================================================================================================ Pallas kernel
def stages_for(
    compute: DTypeLike,
    state_dtype: DTypeLike,
    n_sweeps: int | None = None,
    tolerance: float | None = None,
    max_sweeps: int = 150,
) -> tuple[tuple[Any, float | None, int], ...]:
    """Sweep stages for ``_solve``: ``n_sweeps`` fixed sweeps in ``compute``; or to ``tolerance`` (at most
    ``max_sweeps`` per stage), with ``compute`` float32 under a float64 state: float32 sweeps to F32_TOLERANCE, then
    float64 sweeps to the tolerance (the same converged result as float64 throughout, fewer float64 sweeps).
    """
    compute, state = jnp.dtype(compute), jnp.dtype(state_dtype)
    if n_sweeps is not None:
        return ((compute, None, n_sweeps),)
    if compute == jnp.float32 and state == jnp.float64 and tolerance < F32_TOLERANCE:
        return ((jnp.float32, F32_TOLERANCE, max_sweeps), (jnp.float64, tolerance, max_sweeps))
    return ((compute, tolerance, max_sweeps),)


def _solve(
    kt: dict,
    a_ref_vec: jax.Array,
    a: jax.Array,
    kind: str,
    stages: tuple[tuple[Any, float | None, int], ...],
    step: ArrayLike | None = None,
) -> tuple[jax.Array, jax.Array]:
    """``kind`` "shake": a = positions, a_ref_vec = reference positions; "rattle": a = velocities, a_ref_vec =
    positions. ``stages``: ((compute dtype, tolerance or None, sweeps), ...) run in order; with a tolerance, sweeps
    while the largest relative violation (as ``shake_xla`` / ``rattle_xla``) exceeds it, at most ``sweeps``; without,
    exactly ``sweeps``. Multipliers and corrections are computed in the stage's dtype; bond vectors are differences
    taken in the state's dtype, corrections added to it. Returns (result, sweeps done per stage).
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt

    n = a.shape[0]
    dt = a.dtype
    cp = kt["ci"].shape[0]
    npad, dp = kt["table"].shape
    step = jnp.ones((1,), dt) if step is None else jnp.reshape(jnp.asarray(step, dt), (1,))
    cdt = [jnp.dtype(c) for c, _, _ in stages]
    wide = max(cdt, key=lambda d: d.itemsize)  # scratch dtype for the corrections

    def kernel(
        ref_ref: Any,
        a_ref: Any,
        ci_ref: Any,
        cj_ref: Any,
        d0_ref: Any,
        d0sq_ref: Any,
        red_ref: Any,
        real_ref: Any,
        tab_ref: Any,
        sw_ref: Any,
        h_ref: Any,
        out_ref: Any,
        dr_ref: Any,
        k_ref: Any,
    ) -> None:
        ci, cj = ci_ref[...], cj_ref[...]
        atoms = jnp.arange(npad, dtype=jnp.int32)
        in_range = atoms < n
        safe = jnp.minimum(atoms, n - 1)
        rr_wide = [ref_ref[ci * 3 + c] - ref_ref[cj * 3 + c] for c in range(3)]  # fixed direction, state dtype
        # working vector: out_ref (flat n * 3), starts as a
        for c in range(3):
            plt.store(out_ref.at[safe * 3 + c], a_ref[safe * 3 + c], mask=in_range)
        plt.debug_barrier()
        tab = tab_ref[...]

        for si, ((_, tol, max_sweeps), ct) in enumerate(zip(stages, cdt, strict=False)):
            rr = [r.astype(ct) for r in rr_wide]
            rsq = rr[0] * rr[0] + rr[1] * rr[1] + rr[2] * rr[2]
            real, red = real_ref[...].astype(ct), red_ref[...].astype(ct)
            d0, d0sq = d0_ref[...].astype(ct), d0sq_ref[...].astype(ct)
            sw = sw_ref[...].astype(ct)
            h = h_ref[0].astype(ct)

            def bond() -> list[jax.Array]:
                return [(out_ref[ci * 3 + c] - out_ref[cj * 3 + c]).astype(ct) for c in range(3)]

            def violation(w: list[jax.Array]) -> jax.Array:
                if kind == "shake":
                    v = jnp.abs(jnp.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]) - d0) / d0
                else:
                    v = jnp.abs(rr[0] * w[0] + rr[1] * w[1] + rr[2] * w[2]) * h / rsq
                return jnp.max(jnp.where(real > 0, v, 0.0))

            def sweep(w: list[jax.Array]) -> None:
                if kind == "shake":  # SHAKE along the reference bond vectors
                    ww = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
                    g = (d0sq - ww) / (2.0 * red * (w[0] * rr[0] + w[1] * rr[1] + w[2] * rr[2]))
                else:  # RATTLE: remove the relative velocity along each bond
                    g = -(rr[0] * w[0] + rr[1] * w[1] + rr[2] * w[2]) / (rsq * red)
                # padding constraints (every atom's spare table entries point at one) give exactly 0, never 0 * inf
                g = jnp.where(real > 0, g, 0.0)
                for c in range(3):
                    dr_ref[c, :] = (g * rr[c]).astype(wide)  # this sweep's correction per constraint
                plt.debug_barrier()
                new = [out_ref[safe * 3 + c] + (dr_ref[c, tab].astype(ct) * sw).sum(1).astype(dt) for c in range(3)]
                plt.debug_barrier()  # every read of out_ref and dr_ref before they are overwritten
                for c in range(3):
                    plt.store(out_ref.at[safe * 3 + c], new[c], mask=in_range)
                plt.debug_barrier()

            if tol is None:
                for _ in range(max_sweeps):
                    sweep(bond())
                k_ref[si] = jnp.int32(max_sweeps)
            else:

                def body(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
                    k, _ = carry
                    sweep(bond())
                    return k + 1, violation(bond())

                k, _ = jax.lax.while_loop(
                    lambda c: (c[0] < max_sweeps) & (c[1] > tol), body, (jnp.int32(0), violation(bond()))
                )
                k_ref[si] = k

    out, _, k = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n * 3,), dt),
            jax.ShapeDtypeStruct((3, cp), wide),
            jax.ShapeDtypeStruct((len(stages),), jnp.int32),
        ),
        compiler_params=plt.CompilerParams(num_warps=NUM_WARPS or (2 if npad <= 256 else 4), num_stages=1),
    )(
        a_ref_vec.reshape(-1),
        a.reshape(-1),
        kt["ci"],
        kt["cj"],
        kt["d0"].astype(dt),
        kt["d0sq"].astype(dt),
        kt["red"].astype(dt),
        kt["real"].astype(dt),
        kt["table"],
        kt["sign_w"].astype(dt),
        step,
    )
    return out.reshape(n, 3), k


# ================================================================================================ tables
def constraint_tables(
    pairs: ArrayLike,
    distances: ArrayLike,
    inv_mass: np.ndarray,
    dtype: DTypeLike,
    n_atoms: int | None = None,
    n_constraints: int | None = None,
    degree: int | None = None,
    kernel: str | None = None,
) -> dict:
    """Host (numpy) arrays for the solvers, optionally padded to ``n_atoms`` / ``n_constraints`` / ``degree`` (the
    largest number of constraints on one atom) so that several systems' tables stack. Padding constraints are copies
    of the first real one (or a unit-length 0-1 pair if there is none) that no atom gathers, masked out of the
    convergence test. ``kernel`` (not None): also ``kt``, the Pallas kernel's copy (``kernel_tables``).

    Per-atom table of (constraint, sign): row a of ``delta`` moves atom i_a by +inv_mass*delta and atom j_a by
    -inv_mass*delta. Padded with a zero constraint (index n_c) up to the largest degree.
    """
    jd = np.dtype(dtype)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    distances = np.asarray(distances, dtype=float).reshape(-1)
    n0, c0 = len(inv_mass), len(pairs)
    n_atoms, n_c = n0 if n_atoms is None else n_atoms, c0 if n_constraints is None else n_constraints
    inv_mass = np.concatenate([inv_mass, np.zeros(n_atoms - n0)])
    members = [[] for _ in range(n_atoms)]
    for a, (i, j) in enumerate(pairs):
        members[i].append((a, 1.0))
        members[j].append((a, -1.0))
    own_degree = max(1, max(len(m) for m in members))
    degree = own_degree if degree is None else degree
    assert n_c >= c0 and degree >= own_degree, (n_c, c0, degree, own_degree)
    table = np.full((n_atoms, degree), n_c, dtype=int)
    sign = np.zeros((n_atoms, degree))
    for atom, m in enumerate(members):
        for k, (a, sg) in enumerate(m):
            table[atom, k], sign[atom, k] = a, sg
    fill_pair, fill_d = (pairs[0], distances[0]) if c0 else (np.array([0, 1]), 1.0)
    pairs = np.concatenate([pairs, np.broadcast_to(fill_pair, (n_c - c0, 2))])
    distances = np.concatenate([distances, np.full(n_c - c0, fill_d)])
    red_inv_mass = inv_mass[pairs[:, 0]] + inv_mass[pairs[:, 1]]
    red_inv_mass = np.where(np.arange(n_c) < c0, red_inv_mass, 1.0)
    d0 = np.asarray(distances, jd)
    c = dict(
        ci=np.asarray(pairs[:, 0], np.int32),
        cj=np.asarray(pairs[:, 1], np.int32),
        d0=d0,
        d0sq=d0 * d0,
        red_inv_mass=np.asarray(red_inv_mass, jd),
        real=np.asarray(np.arange(n_c) < c0),
        table=np.asarray(table, np.int32),
        sign_w=np.asarray(sign * inv_mass[:, None], jd)[..., None],
    )  # (n_atoms, degree, 1), zero on padding
    if kernel is not None:
        c["kt"] = kernel_tables(c)
    return c


def kernel_tables(c: dict) -> dict:
    """Power-of-two padded copies (numpy) of ``constraint_tables`` ``c`` (one system) for ``_solve``: constraints
    padded with inert copies (``real`` 0, so their correction is 0), the per-atom table's sentinel and padding pointing
    at one.
    """
    n_c = c["ci"].shape[0]
    n, deg = c["table"].shape
    cp, npad, dp = next_pow2(n_c + 1), next_pow2(n), next_pow2(deg)
    pad1 = lambda a, k, fill: np.concatenate([a, np.full((k - a.shape[0],) + a.shape[1:], fill, a.dtype)])
    # sentinel n_c -> an inert padding constraint
    table = np.where(c["table"] >= n_c, cp - 1, c["table"]).astype(np.int32)
    table = np.pad(table, ((0, npad - n), (0, dp - deg)), constant_values=cp - 1)
    sign_w = np.pad(c["sign_w"][..., 0], ((0, npad - n), (0, dp - deg)))
    return dict(
        ci=pad1(c["ci"], cp, 0),
        cj=pad1(c["cj"], cp, 1),
        d0=pad1(c["d0"], cp, 1.0),
        d0sq=pad1(c["d0sq"], cp, 1.0),
        red=pad1(c["red_inv_mass"], cp, 1.0),
        real=pad1(c["real"].astype(c["d0sq"].dtype), cp, 0.0),
        table=table,
        sign_w=sign_w,
    )
