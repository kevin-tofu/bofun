from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from jax import Array
import jax.numpy as jnp
from jax.typing import ArrayLike

from bofun.data import ObservationBatch


@dataclass(frozen=True, slots=True)
class SurrogatePosterior:
    """Posterior moments arranged as (task, point, output)."""

    mean: Array
    std: Array
    covariance: dict[tuple[int, int], Array]
    task_order: tuple[int, ...]
    output_order: tuple[int, ...]

    @property
    def num_tasks(self) -> int:
        return len(self.task_order)

    @property
    def num_outputs(self) -> int:
        return len(self.output_order)

    @property
    def num_points(self) -> int:
        return int(self.mean.shape[1])


class SurrogateModel(ABC):
    """Backend-independent interface used by BO logic and acquisitions."""

    @abstractmethod
    def fit(self, data: ObservationBatch) -> "SurrogateModel":
        """Train the surrogate on observed data."""

    @abstractmethod
    def predict(self, x_test: ArrayLike) -> SurrogatePosterior:
        """Return posterior moments at test inputs."""

    def posterior_mean(self, x_test: ArrayLike) -> Array:
        return self.predict(x_test).mean

    def posterior_std(self, x_test: ArrayLike) -> Array:
        return self.predict(x_test).std


def diagonal_std_from_covariance(
    covariance: dict[tuple[int, int], Array],
    *,
    task_order: tuple[int, ...],
    output_order: tuple[int, ...],
) -> Array:
    """Extract pointwise standard deviations from per-(task, output) covariance."""

    std_blocks = []
    for task_index in task_order:
        output_blocks = []
        for output_index in output_order:
            cov = covariance[(task_index, output_index)]
            output_blocks.append(jnp.sqrt(jnp.clip(jnp.diag(cov), a_min=0.0)))
        std_blocks.append(jnp.stack(output_blocks, axis=-1))
    return jnp.stack(std_blocks, axis=0)
