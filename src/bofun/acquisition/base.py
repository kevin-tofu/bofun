from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from jax import Array
import jax.numpy as jnp

from bofun.models import SurrogatePosterior
from bofun.utils.multi_objective import ReferencePoint


@dataclass(frozen=True, slots=True)
class MultiObjectiveAcquisitionContext:
    """Shared context for multi-objective acquisition research.

    This keeps the public acquisition API stable while letting implementations
    swap in different samplers, baselines, or reference-point strategies.
    """

    pareto_y: Array | None = None
    reference_point: ReferencePoint | Array | None = None
    baseline_posterior: SurrogatePosterior | None = None
    observed_y: Array | None = None
    objective_indices: tuple[int, ...] | None = None
    constraint_indices: tuple[int, ...] | None = None
    constraint_thresholds: Array | None = None
    task_index: int = 0

    def reference_array(self) -> Array:
        if self.reference_point is None:
            raise ValueError("reference_point must be provided in acquisition context.")
        if isinstance(self.reference_point, ReferencePoint):
            return self.reference_point.value
        return jnp.asarray(self.reference_point)

    def objective_index_tuple(self) -> tuple[int, ...]:
        if self.objective_indices is None:
            raise ValueError("objective_indices must be provided in acquisition context.")
        return self.objective_indices

    def constraint_index_tuple(self) -> tuple[int, ...]:
        if self.constraint_indices is None:
            raise ValueError("constraint_indices must be provided in acquisition context.")
        return self.constraint_indices

    def constraint_threshold_array(self) -> Array:
        if self.constraint_thresholds is None:
            raise ValueError(
                "constraint_thresholds must be provided in acquisition context."
            )
        return jnp.asarray(self.constraint_thresholds)


class AcquisitionFunction(ABC):
    """Abstract acquisition function interface."""

    @abstractmethod
    def evaluate(
        self,
        posterior: SurrogatePosterior,
        context: MultiObjectiveAcquisitionContext,
    ) -> Array:
        """Evaluate the acquisition on the supplied posterior."""

    def __call__(
        self,
        posterior: SurrogatePosterior,
        context: MultiObjectiveAcquisitionContext,
    ) -> Array:
        return self.evaluate(posterior, context)


@dataclass(frozen=True, slots=True)
class MonteCarloAcquisition(AcquisitionFunction):
    """Base class for Monte Carlo acquisitions."""

    num_samples: int = 1024
    seed: int = 0
