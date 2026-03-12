from __future__ import annotations

from typing import Literal, Protocol

from jax import Array

from bofun.data import ObservationBatch
from bofun.utils.sampling import (
    sample_latin_hypercube,
    sample_sobol,
    sample_uniform,
)


SamplingMethod = Literal["uniform", "latin_hypercube", "sobol"]


class SingleTaskProblem(Protocol):
    search_space: object
    outputs: tuple

    def evaluate(self, x: Array) -> Array: ...


def sample_initial_points(
    *,
    search_space,
    num_points: int,
    method: SamplingMethod = "sobol",
    key: Array | None = None,
    seed: int | None = 0,
):
    """Generate initial design points for a continuous search space."""
    if method == "sobol":
        return sample_sobol(search_space, num_points, seed=seed)

    if key is None:
        raise ValueError(f"Sampling method {method!r} requires a JAX PRNG key.")

    if method == "uniform":
        return sample_uniform(key, search_space, num_points)
    if method == "latin_hypercube":
        return sample_latin_hypercube(key, search_space, num_points)

    raise ValueError(f"Unknown sampling method: {method!r}.")


def evaluate_initial_design(
    problem: SingleTaskProblem,
    x_init: Array,
) -> ObservationBatch:
    """Evaluate a single-task problem on an initial design."""
    y_init = problem.evaluate(x_init)
    return ObservationBatch(x=x_init, y=y_init, outputs=problem.outputs)


def generate_initial_design(
    problem: SingleTaskProblem,
    *,
    num_points: int,
    method: SamplingMethod = "sobol",
    key: Array | None = None,
    seed: int | None = 0,
) -> ObservationBatch:
    """Sample and evaluate an initial design for a single-task problem."""
    x_init = sample_initial_points(
        search_space=problem.search_space,
        num_points=num_points,
        method=method,
        key=key,
        seed=seed,
    )
    return evaluate_initial_design(problem, x_init)
