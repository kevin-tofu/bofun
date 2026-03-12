from __future__ import annotations

from dataclasses import dataclass

from jax import Array, random
import jax.numpy as jnp
from jax.scipy.special import ndtr

from bofun.models import SurrogatePosterior
from bofun.utils.multi_objective import ReferencePoint, hypervolume
from bofun.acquisition.base import (
    MonteCarloAcquisition,
    MultiObjectiveAcquisitionContext,
)


def _reference_array(reference_point: ReferencePoint | Array) -> Array:
    if isinstance(reference_point, ReferencePoint):
        return reference_point.value
    return jnp.asarray(reference_point)


def _posterior_task_slice(
    posterior: SurrogatePosterior,
    *,
    task_index: int,
) -> tuple[Array, Array]:
    return posterior.mean[task_index], posterior.std[task_index]


def _select_output_block(values: Array, indices: tuple[int, ...]) -> Array:
    return values[:, jnp.asarray(indices, dtype=jnp.int32)]


def _normal_pdf(z: Array) -> Array:
    return jnp.exp(-0.5 * z**2) / jnp.sqrt(2.0 * jnp.pi)


def _probability_feasible(
    posterior: SurrogatePosterior,
    *,
    context: MultiObjectiveAcquisitionContext,
) -> Array:
    mean, std = _posterior_task_slice(posterior, task_index=context.task_index)
    constraint_mean = _select_output_block(mean, context.constraint_index_tuple())
    constraint_std = _select_output_block(std, context.constraint_index_tuple())
    thresholds = context.constraint_threshold_array()
    if thresholds.ndim == 0:
        thresholds = thresholds[None]
    if thresholds.shape[0] != constraint_mean.shape[1]:
        raise ValueError(
            "constraint_thresholds must align with constraint_indices, got "
            f"{thresholds.shape[0]} and {constraint_mean.shape[1]}."
        )
    safe_std = jnp.maximum(constraint_std, 1e-12)
    z = (thresholds[None, :] - constraint_mean) / safe_std
    return jnp.prod(ndtr(z), axis=1)


def _best_feasible_objective(
    observed_y: Array,
    *,
    objective_indices: tuple[int, ...],
    constraint_indices: tuple[int, ...],
    constraint_thresholds: Array,
) -> float | None:
    if len(objective_indices) != 1:
        raise ValueError("ConstrainedExpectedImprovement currently supports 1 objective.")

    thresholds = jnp.asarray(constraint_thresholds)
    if thresholds.ndim == 0:
        thresholds = thresholds[None]
    feasible_mask = jnp.all(
        observed_y[:, jnp.asarray(constraint_indices, dtype=jnp.int32)]
        <= thresholds[None, :],
        axis=1,
    )
    if not bool(jnp.any(feasible_mask)):
        return None
    feasible_objective = observed_y[
        feasible_mask, jnp.asarray(objective_indices[0], dtype=jnp.int32)
    ]
    return float(jnp.min(feasible_objective))


def _sample_independent_posterior(
    posterior: SurrogatePosterior,
    *,
    task_index: int,
    num_samples: int,
    key: Array,
) -> Array:
    mean = posterior.mean[task_index]
    std = posterior.std[task_index]
    eps = random.normal(key, shape=(num_samples,) + mean.shape)
    return mean[None, :, :] + eps * std[None, :, :]


@dataclass(frozen=True, slots=True)
class ExpectedHypervolumeImprovement(MonteCarloAcquisition):
    """Monte Carlo EHVI for independent candidate scoring."""

    def evaluate(
        self,
        posterior: SurrogatePosterior,
        context: MultiObjectiveAcquisitionContext,
    ) -> Array:
        if context.pareto_y is None:
            raise ValueError("pareto_y must be provided for EHVI.")
        reference = context.reference_array()
        current_hv = hypervolume(context.pareto_y, reference)
        samples = _sample_independent_posterior(
            posterior,
            task_index=context.task_index,
            num_samples=self.num_samples,
            key=random.key(self.seed),
        )

        improvements = []
        for candidate_index in range(samples.shape[1]):
            candidate_samples = samples[:, candidate_index, :]
            sample_hv = []
            for sample in candidate_samples:
                augmented = jnp.concatenate([context.pareto_y, sample[None, :]], axis=0)
                sample_hv.append(
                    jnp.maximum(hypervolume(augmented, reference) - current_hv, 0.0)
                )
            improvements.append(jnp.mean(jnp.asarray(sample_hv)))
        return jnp.asarray(improvements)


@dataclass(frozen=True, slots=True)
class QExpectedHypervolumeImprovement(MonteCarloAcquisition):
    """Monte Carlo qEHVI for a batch of candidates."""

    def evaluate(
        self,
        posterior: SurrogatePosterior,
        context: MultiObjectiveAcquisitionContext,
    ) -> Array:
        if context.pareto_y is None:
            raise ValueError("pareto_y must be provided for qEHVI.")
        reference = context.reference_array()
        current_hv = hypervolume(context.pareto_y, reference)
        samples = _sample_independent_posterior(
            posterior,
            task_index=context.task_index,
            num_samples=self.num_samples,
            key=random.key(self.seed),
        )

        hv_improvements = []
        for batch_sample in samples:
            augmented = jnp.concatenate([context.pareto_y, batch_sample], axis=0)
            hv_improvements.append(
                jnp.maximum(hypervolume(augmented, reference) - current_hv, 0.0)
            )
        return jnp.mean(jnp.asarray(hv_improvements))


@dataclass(frozen=True, slots=True)
class QNoisyExpectedHypervolumeImprovement(MonteCarloAcquisition):
    """Monte Carlo qNEHVI with an uncertain baseline."""

    def evaluate(
        self,
        posterior: SurrogatePosterior,
        context: MultiObjectiveAcquisitionContext,
    ) -> Array:
        if context.baseline_posterior is None:
            raise ValueError("baseline_posterior must be provided for qNEHVI.")
        reference = context.reference_array()
        key_baseline, key_candidate = random.split(random.key(self.seed))
        baseline_samples = _sample_independent_posterior(
            context.baseline_posterior,
            task_index=context.task_index,
            num_samples=self.num_samples,
            key=key_baseline,
        )
        candidate_samples = _sample_independent_posterior(
            posterior,
            task_index=context.task_index,
            num_samples=self.num_samples,
            key=key_candidate,
        )

        hv_improvements = []
        for baseline_sample, candidate_sample in zip(
            baseline_samples, candidate_samples, strict=True
        ):
            hv_before = hypervolume(baseline_sample, reference)
            hv_after = hypervolume(
                jnp.concatenate([baseline_sample, candidate_sample], axis=0),
                reference,
            )
            hv_improvements.append(jnp.maximum(hv_after - hv_before, 0.0))
        return jnp.mean(jnp.asarray(hv_improvements))


@dataclass(frozen=True, slots=True)
class ProbabilityOfFeasibility(MonteCarloAcquisition):
    """Analytic probability of satisfying independent Gaussian constraints."""

    def evaluate(
        self,
        posterior: SurrogatePosterior,
        context: MultiObjectiveAcquisitionContext,
    ) -> Array:
        return _probability_feasible(posterior, context=context)


@dataclass(frozen=True, slots=True)
class ConstrainedExpectedImprovement(MonteCarloAcquisition):
    """Expected improvement weighted by feasibility probability.

    This currently supports a single minimization objective with one or more
    independent constraints defined by `constraint <= threshold`.
    """

    def evaluate(
        self,
        posterior: SurrogatePosterior,
        context: MultiObjectiveAcquisitionContext,
    ) -> Array:
        if context.observed_y is None:
            raise ValueError("observed_y must be provided for constrained EI.")

        objective_indices = context.objective_index_tuple()
        constraint_indices = context.constraint_index_tuple()
        thresholds = context.constraint_threshold_array()
        mean, std = _posterior_task_slice(posterior, task_index=context.task_index)
        objective_mean = _select_output_block(mean, objective_indices)
        objective_std = _select_output_block(std, objective_indices)

        if objective_mean.shape[1] != 1:
            raise ValueError(
                "ConstrainedExpectedImprovement currently supports exactly 1 objective."
            )

        best_feasible = _best_feasible_objective(
            context.observed_y,
            objective_indices=objective_indices,
            constraint_indices=constraint_indices,
            constraint_thresholds=thresholds,
        )
        probability_feasible = _probability_feasible(posterior, context=context)
        if best_feasible is None:
            return probability_feasible

        mu = objective_mean[:, 0]
        sigma = jnp.maximum(objective_std[:, 0], 1e-12)
        z = (best_feasible - mu) / sigma
        expected_improvement = (best_feasible - mu) * ndtr(z) + sigma * _normal_pdf(z)
        return probability_feasible * expected_improvement


def expected_hypervolume_improvement(
    posterior: SurrogatePosterior,
    pareto_y: Array,
    reference_point: ReferencePoint | Array,
    *,
    task_index: int = 0,
    num_samples: int = 1024,
    seed: int = 0,
) -> Array:
    return ExpectedHypervolumeImprovement(
        num_samples=num_samples,
        seed=seed,
    ).evaluate(
        posterior,
        MultiObjectiveAcquisitionContext(
            pareto_y=pareto_y,
            reference_point=reference_point,
            task_index=task_index,
        ),
    )


def q_expected_hypervolume_improvement(
    posterior: SurrogatePosterior,
    pareto_y: Array,
    reference_point: ReferencePoint | Array,
    *,
    task_index: int = 0,
    num_samples: int = 1024,
    seed: int = 0,
) -> Array:
    return QExpectedHypervolumeImprovement(
        num_samples=num_samples,
        seed=seed,
    ).evaluate(
        posterior,
        MultiObjectiveAcquisitionContext(
            pareto_y=pareto_y,
            reference_point=reference_point,
            task_index=task_index,
        ),
    )


def q_noisy_expected_hypervolume_improvement(
    candidate_posterior: SurrogatePosterior,
    baseline_posterior: SurrogatePosterior,
    reference_point: ReferencePoint | Array,
    *,
    task_index: int = 0,
    num_samples: int = 1024,
    seed: int = 0,
) -> Array:
    return QNoisyExpectedHypervolumeImprovement(
        num_samples=num_samples,
        seed=seed,
    ).evaluate(
        candidate_posterior,
        MultiObjectiveAcquisitionContext(
            reference_point=reference_point,
            baseline_posterior=baseline_posterior,
            task_index=task_index,
        ),
    )


def probability_of_feasibility(
    posterior: SurrogatePosterior,
    *,
    constraint_indices: tuple[int, ...] = (1,),
    constraint_thresholds: Array | float = 0.0,
    task_index: int = 0,
) -> Array:
    return ProbabilityOfFeasibility().evaluate(
        posterior,
        MultiObjectiveAcquisitionContext(
            constraint_indices=constraint_indices,
            constraint_thresholds=jnp.asarray(constraint_thresholds),
            task_index=task_index,
        ),
    )


def constrained_expected_improvement(
    posterior: SurrogatePosterior,
    observed_y: Array,
    *,
    objective_indices: tuple[int, ...] = (0,),
    constraint_indices: tuple[int, ...] = (1,),
    constraint_thresholds: Array | float = 0.0,
    task_index: int = 0,
) -> Array:
    return ConstrainedExpectedImprovement().evaluate(
        posterior,
        MultiObjectiveAcquisitionContext(
            observed_y=jnp.asarray(observed_y),
            objective_indices=objective_indices,
            constraint_indices=constraint_indices,
            constraint_thresholds=jnp.asarray(constraint_thresholds),
            task_index=task_index,
        ),
    )
