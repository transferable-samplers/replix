"""Small helpers shared by the force-term modules (``bonded``, ``nonbonded``, ``constraints``) and ``energy``."""

from __future__ import annotations

import numpy as np
from jax.typing import ArrayLike

# dtype -> (compute, energy accumulation) of the force terms. "mixed" mirrors OpenMM CUDA Precision=mixed for the force
# side: every term and the whole gradient in float32, the energy summed in float64. (The integrator's own split, noise
# vs state dtype, is ``batch.PRECISIONS``.)
PRECISIONS = {"float32": ("float32", "float32"), "mixed": ("float32", "float64"), "float64": ("float64", "float64")}


def as_float(a: ArrayLike | None) -> np.ndarray | None:
    """``a`` as a float64 numpy array (None stays None)."""
    return None if a is None else np.asarray(a, dtype=float)


def pad_rows(a: ArrayLike, length: int, fill: ArrayLike = 0) -> np.ndarray:
    """``a`` padded along axis 0 to ``length`` with ``fill`` (a scalar or a row)."""
    a = np.asarray(a)
    return np.concatenate([a, np.broadcast_to(np.asarray(fill, a.dtype), (length - len(a),) + a.shape[1:])])


def next_pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())
