from __future__ import annotations

import jax.numpy as jnp
from jax import Array, random
from scipy.stats import qmc

from bofun.data import ContinuousSearchSpace


def sample_uniform(
    key: Array,
    search_space: ContinuousSearchSpace,
    num_points: int,
) -> Array:
    if num_points < 1:
        raise ValueError("num_points must be at least 1.")
    u = random.uniform(key, shape=(num_points, search_space.dim))
    return search_space.lower_bounds + u * (
        search_space.upper_bounds - search_space.lower_bounds
    )


def sample_latin_hypercube(
    key: Array,
    search_space: ContinuousSearchSpace,
    num_points: int,
) -> Array:
    if num_points < 1:
        raise ValueError("num_points must be at least 1.")

    keys = random.split(key, search_space.dim + 1)
    samples = []
    for dim_index in range(search_space.dim):
        perm = random.permutation(keys[dim_index], num_points)
        jitter = random.uniform(keys[-1], shape=(num_points,))
        coords = (perm + jitter) / float(num_points)
        samples.append(coords)

    unit = jnp.stack(samples, axis=1)
    return search_space.lower_bounds + unit * (
        search_space.upper_bounds - search_space.lower_bounds
    )


def sample_sobol(
    search_space: ContinuousSearchSpace,
    num_points: int,
    *,
    scramble: bool = True,
    seed: int | None = 0,
) -> Array:
    """Sample points from a Sobol low-discrepancy sequence."""
    if num_points < 1:
        raise ValueError("num_points must be at least 1.")

    sampler = qmc.Sobol(d=search_space.dim, scramble=scramble, seed=seed)
    unit = jnp.asarray(sampler.random(n=num_points))
    return search_space.lower_bounds + unit * (
        search_space.upper_bounds - search_space.lower_bounds
    )
