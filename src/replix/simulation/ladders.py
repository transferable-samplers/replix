"""Temperature ladders (and the per-sequence COM restraint factor): geometric ladders, optionally with endpoints
drawn per sequence from the sequence's own random stream (``streams.LADDER`` / ``COM_RADIUS``), so that they depend
only on the sequence name and are shared by all its seeds.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .streams import COM_RADIUS, LADDER, derive_key, run_key


def geometric_temps(min_temp: float, max_temp: float, n_states: int) -> np.ndarray:
    """Geometric temperature ladder in Kelvin (generate_remd.geometric_temps), rounded to the nearest 0.1 K."""
    return np.round(np.geomspace(min_temp, max_temp, n_states), 1)


def draw_temp_range(
    sequence: str,
    min_temp: float,
    min_temp_to: float,
    max_temp_lo: float,
    max_temp: float,
    max_temp_hi: float,
    seed: int = 0,
) -> tuple[float, float]:
    """Per-sequence pseudorandom (T_min, T_max) in Kelvin for a jittered ladder (generate_remd.draw_temp_range's
    distributions, not its numpy draws).

    T_min: density decaying linearly from its maximum at ``min_temp`` to zero at ``min_temp_to``.
    T_max: triangular on [max_temp_lo, max_temp_hi] peaking at ``max_temp``.
    Two uniforms from the LADDER stream of ``run_key(seed, sequence)``, so the ladder depends only on the sequence
    and the jitter seed and shares nothing with the REMD streams (other purposes of the same key).
    """
    assert min_temp < min_temp_to <= max_temp_lo < max_temp <= max_temp_hi
    u_min, u_max = np.asarray(jax.random.uniform(derive_key(run_key(seed, sequence), LADDER), (2,), jnp.float32), float)
    t_min = min_temp_to - (min_temp_to - min_temp) * np.sqrt(u_min)
    lo, mode, hi = max_temp_lo, max_temp, max_temp_hi  # triangular inverse CDF
    if u_max < (mode - lo) / (hi - lo):
        t_max = lo + np.sqrt(u_max * (hi - lo) * (mode - lo))
    else:
        t_max = hi - np.sqrt((1.0 - u_max) * (hi - lo) * (hi - mode))
    return float(t_min), float(t_max)


def temperature_ladder(
    sequence: str,
    n_states: int,
    min_temp: float = 300.0,
    max_temp: float = 450.0,
    jitter: bool = False,
    jitter_seed: int = 0,
    jitter_min_to: float = 320.0,
    jitter_max_lo: float = 430.0,
    jitter_max_hi: float = 470.0,
) -> np.ndarray:
    """Geometric ladder (0.1 K rounding) between min_temp and max_temp, or, with ``jitter``, between endpoints from
    ``draw_temp_range(sequence, min_temp, jitter_min_to, jitter_max_lo, max_temp, jitter_max_hi, jitter_seed)``
    (generate_remd's temp_jitter options and defaults; same distributions, different draws).
    """
    if jitter:
        min_temp, max_temp = draw_temp_range(
            sequence, min_temp, jitter_min_to, jitter_max_lo, max_temp, jitter_max_hi, jitter_seed
        )
    return geometric_temps(min_temp, max_temp, n_states)


def triangular(u: float, lo: float, mode: float, hi: float) -> float:
    """Inverse CDF of the triangular distribution on [lo, hi] peaking at ``mode`` (lo <= mode <= hi, lo < hi)."""
    if u < (mode - lo) / (hi - lo):
        return lo + np.sqrt(u * (hi - lo) * (mode - lo))
    return hi - np.sqrt((1.0 - u) * (hi - lo) * (hi - mode))


def production_jitter_ladder(
    sequence: str,
    n_states: int,
    min_temp: float = 295.0,
    min_temp_mode: float = 300.0,
    min_temp_to: float = 310.0,
    max_temp_lo: float = 975.0,
    max_temp: float = 1000.0,
    seed: int = 0,
) -> np.ndarray:
    """Geometric ladder (0.1 K rounding) with per-sequence pseudorandom endpoints (production, 2026-10-29). T_min
    triangular on [min_temp, min_temp_to] peaking at ``min_temp_mode`` (min_temp_to 310 K: past 304 K, the second rung
    of the 295-1000 K ladder of the largest production systems, ~700 atoms / 42 rungs). T_max: density rising linearly
    from zero at ``max_temp_lo`` to ``max_temp``. Two uniforms from the LADDER stream of ``run_key(seed, sequence)`` (as
    draw_temp_range), independent of the REMD streams.
    """
    assert n_states > 1 and min_temp <= min_temp_mode <= min_temp_to < max_temp_lo < max_temp and min_temp < min_temp_to
    u_min, u_max = np.asarray(jax.random.uniform(derive_key(run_key(seed, sequence), LADDER), (2,), jnp.float32), float)
    t_min = triangular(u_min, min_temp, min_temp_mode, min_temp_to)
    t_max = triangular(u_max, max_temp_lo, max_temp, max_temp)
    return geometric_temps(float(t_min), float(t_max), n_states)


def jittered_com_r0_factor(sequence: str, lo: float = 2.2, hi: float = 2.4, seed: int = 0) -> float:
    """Per-sequence pseudorandom COM restraint factor (radius = factor x (Rg_A + Rg_B), build.com_restraint_r0),
    uniform on [lo, hi], from the COM_RADIUS stream of ``run_key(seed, sequence)`` (independent of the ladder and
    REMD streams).
    """
    assert lo <= hi
    u = float(jax.random.uniform(derive_key(run_key(seed, sequence), COM_RADIUS), (), jnp.float32))
    return lo + (hi - lo) * u
