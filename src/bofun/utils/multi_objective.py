from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike


def _as_2d_array(values: ArrayLike, *, name: str) -> Array:
    array = jnp.asarray(values)
    if array.ndim != 2:
        raise ValueError(f"{name} must be rank-2, got shape {array.shape}.")
    return array


def _as_1d_array(values: ArrayLike, *, name: str) -> Array:
    array = jnp.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be rank-1, got shape {array.shape}.")
    return array


@dataclass(frozen=True, slots=True)
class ReferencePoint:
    """Reference point for multi-objective hypervolume calculations."""

    value: Array

    def __post_init__(self) -> None:
        value = _as_1d_array(self.value, name="reference_point")
        object.__setattr__(self, "value", value)

    @property
    def dim(self) -> int:
        return int(self.value.shape[0])

    @classmethod
    def from_observations(
        cls,
        y: ArrayLike,
        *,
        margin: float = 0.1,
        minimum_offset: float = 1e-6,
    ) -> "ReferencePoint":
        y = _as_2d_array(y, name="y")
        nadir = jnp.max(y, axis=0)
        spread = jnp.max(y, axis=0) - jnp.min(y, axis=0)
        offset = jnp.maximum(margin * spread, minimum_offset)
        return cls(nadir + offset)


def dominates(a: ArrayLike, b: ArrayLike) -> bool:
    """Return True when point `a` weakly dominates `b` for minimization."""
    a = _as_1d_array(a, name="a")
    b = _as_1d_array(b, name="b")
    if a.shape != b.shape:
        raise ValueError(f"a and b must have the same shape, got {a.shape} and {b.shape}.")
    return bool(jnp.all(a <= b) and jnp.any(a < b))


def is_non_dominated(y: ArrayLike) -> Array:
    """Boolean mask of non-dominated points under minimization."""
    y = _as_2d_array(y, name="y")
    n = y.shape[0]
    mask = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if dominates(y[j], y[i]):
                dominated = True
                break
        mask.append(not dominated)
    return jnp.asarray(mask, dtype=bool)


def pareto_front(y: ArrayLike) -> Array:
    """Extract the non-dominated front under minimization."""
    y = _as_2d_array(y, name="y")
    return y[is_non_dominated(y)]


def hypervolume(y: ArrayLike, reference_point: ArrayLike) -> Array:
    """Compute dominated hypervolume under minimization.

    Public API is dimension-agnostic. Current implementation supports 2 objectives.
    """
    y = _as_2d_array(y, name="y")
    reference_point = _as_1d_array(reference_point, name="reference_point")
    if y.shape[1] != reference_point.shape[0]:
        raise ValueError(
            "y and reference_point must agree on objective dimension, got "
            f"{y.shape[1]} and {reference_point.shape[0]}."
        )

    front = pareto_front(y)
    m = front.shape[1]
    if m == 2:
        return _hypervolume_2d(front, reference_point)
    raise NotImplementedError(
        "General hypervolume is not implemented yet; current implementation "
        "supports exactly 2 objectives."
    )


def _hypervolume_2d(front: Array, reference_point: Array) -> Array:
    valid = jnp.all(front <= reference_point[None, :], axis=1)
    front = front[valid]
    if front.shape[0] == 0:
        return jnp.asarray(0.0)

    order = jnp.argsort(front[:, 0])
    sorted_front = front[order]

    hv = 0.0
    best_second = reference_point[1]
    for point in sorted_front[::-1]:
        width = reference_point[0] - point[0]
        height = best_second - point[1]
        if width > 0.0 and height > 0.0:
            hv = hv + width * height
        best_second = jnp.minimum(best_second, point[1])
    return jnp.asarray(hv)
