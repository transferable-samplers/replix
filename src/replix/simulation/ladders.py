"""Temperature ladders: geometric ladders, optionally with endpoints drawn per sequence from the sequence's own random
stream (``streams.LADDER``), so that they depend only on the sequence name and are shared by all its seeds.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .streams import LADDER, derive_key, run_key


def geometric_temps(min_temp: float, max_temp: float, n_states: int) -> np.ndarray:
    """Geometric temperature ladder in Kelvin, rounded to the nearest 0.1 K."""
    return np.round(np.geomspace(min_temp, max_temp, n_states), 1)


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
    from zero at ``max_temp_lo`` to ``max_temp``. Two uniforms from the LADDER stream of ``run_key(seed, sequence)``, so
    the ladder depends only on the sequence and the seed and is independent of the REMD streams.

    Raises:
        ValueError: the endpoints' ranges are not ordered as above, or ``n_states`` < 2.
    """
    ordered = min_temp <= min_temp_mode <= min_temp_to < max_temp_lo < max_temp and min_temp < min_temp_to
    if n_states < 2 or not ordered:
        raise ValueError(
            f"jittered ladder of {n_states} rungs: expected more than one rung and min_temp ({min_temp}) <= "
            f"min_temp_mode ({min_temp_mode}) <= min_temp_to ({min_temp_to}) < max_temp_lo ({max_temp_lo}) < max_temp "
            f"({max_temp}), with min_temp < min_temp_to"
        )
    u_min, u_max = np.asarray(jax.random.uniform(derive_key(run_key(seed, sequence), LADDER), (2,), jnp.float32), float)
    t_min = triangular(u_min, min_temp, min_temp_mode, min_temp_to)
    t_max = triangular(u_max, max_temp_lo, max_temp, max_temp)
    return geometric_temps(float(t_min), float(t_max), n_states)
