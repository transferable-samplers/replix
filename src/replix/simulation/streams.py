"""Counter-based random streams: every random number of a run comes from its root key by ``fold_in`` chains.

Run k has one root key (``run_key(seed, name)``): ``(PROPAGATE, phase, iteration, attempt)`` split over the replicas
for the Langevin noise of one swap interval (then ``fold_in(step)`` inside the scan), ``(SWAP, phase, iteration)``
for the swap uniforms, phase = WARMUP / PRODUCTION (the warmup has its own counter). No generator state: a run is
fixed by its root key, its sampler state and the iteration number, so resuming from a checkpoint continues exactly,
no stream is reused across replicas, iterations, phases or retries, and a run's streams do not depend on which other
runs share its batch or where it sits in it.
"""

from __future__ import annotations

import functools
import hashlib

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike


def stable_hash(s: str) -> int:
    """generate_remd.stable_hash: process-independent (unlike ``hash``)."""
    return int(hashlib.sha1(s.encode()).hexdigest(), 16)  # noqa: S324 (seeding, not security)


# Random streams: everything is a fold_in chain off a run's root key, first by purpose, then phase, then counter.
# 4 and 5 are reserved (a since-removed reservoir mode), so the other streams are unchanged. SCRAMBLE: run_simulation's
# --anneal start trajectories (named for the since-removed --scramble; kept at 2 so anneal streams are unchanged).
# LADDER / COM_RADIUS: per-sequence
# jittered ladder endpoints and COM restraint radius (drawn with seed 0, so all seeds of a sequence share them).
# VELOCITY: ``remd.make_remd``'s Maxwell-Boltzmann starting velocities.
PROPAGATE, SWAP, SCRAMBLE, LADDER, COM_RADIUS, VELOCITY = 0, 1, 2, 3, 6, 7
WARMUP, PRODUCTION = 0, 1


def run_key(seed: int, sequence: str | None = None) -> jax.Array:
    """Root key of a run: PRNGKey(seed), folded with the low 64 bits of stable_hash(sequence) if given, so runs of
    different sequences never share streams.
    """
    key = jax.random.PRNGKey(seed)
    if sequence is not None:
        h = stable_hash(sequence)
        key = jax.random.fold_in(jax.random.fold_in(key, h & 0xFFFFFFFF), (h >> 32) & 0xFFFFFFFF)
    return key


@jax.jit
def derive_key(key: ArrayLike, *path: ArrayLike) -> jax.Array:
    """fold_in(...fold_in(key, path[0])..., path[-1])."""
    for p in path:
        key = jax.random.fold_in(key, p)
    return key


@functools.partial(jax.jit, static_argnames=("kind", "n"))
def keyed_draws(keys: jax.Array, path: jax.Array, kind: str, n: int) -> jax.Array:
    """For every key of ``keys`` (R, 2): ``derive_key(key, *path)``, then ``split(., n)`` (kind "split") or float32
    ``uniform(., (n,))`` (kind "uniform"; n = 0: a scalar), in one device call. Key by key equal to the unbatched calls.
    """

    def one(k: jax.Array) -> jax.Array:
        for i in range(path.shape[0]):
            k = jax.random.fold_in(k, path[i])
        if kind == "split":
            return jax.random.split(k, n)
        return jax.random.uniform(k, (n,) if n else (), jnp.float32)

    return jax.vmap(one)(keys)
