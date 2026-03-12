from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import gpjax
import optax
from gpjax.gps import ConjugatePosterior, Prior
from gpjax.likelihoods import Gaussian
from jax import Array, random
import jax.numpy as jnp
from jax.typing import ArrayLike

from bofun.data import ObservationBatch
from bofun.models import (
    SurrogateModel,
    SurrogatePosterior,
    diagonal_std_from_covariance,
)

GPJaxObjective = Callable[[Any, gpjax.Dataset], Array | float]
GPJaxModelBuilder = Callable[
    [ObservationBatch, gpjax.Dataset, int, int | None],
    "GPJaxModelSpec",
]


@dataclass(frozen=True, slots=True)
class GPJaxTrainingConfig:
    """Training hyperparameters for a conjugate GPJax regressor."""

    num_iters: int = 200
    learning_rate: float = 1e-2
    seed: int = 0
    log_rate: int = 50
    verbose: bool = False


@dataclass(frozen=True, slots=True)
class GPJaxPrediction:
    """Posterior moments for one queried output."""

    mean: Array
    covariance: Array


@dataclass(frozen=True, slots=True)
class GPJaxModelSpec:
    """Data-dependent GPJax training components for one submodel."""

    prior: Prior
    likelihood: Gaussian
    objective: GPJaxObjective
    optimizer: optax.GradientTransformation
@dataclass(slots=True)
class GPJaxSingleOutputRegressor:
    """Thin wrapper that trains one GPJax conjugate GP on one output."""

    output_index: int = 0
    training: GPJaxTrainingConfig = field(default_factory=GPJaxTrainingConfig)
    task_index: int | None = None
    include_task_feature: bool = False
    model_builder: GPJaxModelBuilder | None = None
    posterior: ConjugatePosterior | None = field(init=False, default=None)
    train_data: gpjax.Dataset | None = field(init=False, default=None)
    history: Array | None = field(init=False, default=None)
    model_spec: GPJaxModelSpec | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        from bofun.backends.gpjax.builders import build_default_model_spec

        if self.model_builder is None:
            learning_rate = self.training.learning_rate
            self.model_builder = lambda data, train_data, output_index, task_index: (
                build_default_model_spec(
                    data,
                    train_data,
                    output_index,
                    task_index,
                    learning_rate=learning_rate,
                )
            )

    def fit(self, data: ObservationBatch) -> "GPJaxSingleOutputRegressor":
        if data.output_dim <= self.output_index:
            raise ValueError(
                f"Requested output_index={self.output_index}, but dataset has "
                f"{data.output_dim} outputs."
            )
        train_data = data.to_gpjax_dataset(
            output_index=self.output_index,
            task_index=self.task_index,
            include_task_feature=self.include_task_feature,
        )
        model_spec = self.model_builder(
            data,
            train_data,
            self.output_index,
            self.task_index,
        )
        posterior = model_spec.prior * model_spec.likelihood

        trained_posterior, history = gpjax.fit(
            model=posterior,
            objective=model_spec.objective,
            train_data=train_data,
            optim=model_spec.optimizer,
            key=random.key(self.training.seed),
            num_iters=self.training.num_iters,
            log_rate=self.training.log_rate,
            verbose=self.training.verbose,
        )

        self.posterior = trained_posterior
        self.train_data = train_data
        self.history = history
        self.model_spec = model_spec
        return self

    def predict(
        self, x_test: ArrayLike, *, return_covariance_type: str = "diagonal"
    ) -> GPJaxPrediction:
        if self.posterior is None or self.train_data is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        predictive = self.posterior.predict(
            x_test,
            self.train_data,
            return_covariance_type=return_covariance_type,
        )
        return GPJaxPrediction(
            mean=predictive.mean,
            covariance=predictive.covariance_matrix,
        )


@dataclass(slots=True)
class GPJaxIndependentMultiTaskRegressor(SurrogateModel):
    """Independent GP per (task, output) pair.

    This is the current practical multi-task/multi-output baseline on top of GPJax.
    """

    training: GPJaxTrainingConfig = field(default_factory=GPJaxTrainingConfig)
    model_builder: GPJaxModelBuilder | None = None
    models: dict[tuple[int, int], GPJaxSingleOutputRegressor] = field(
        init=False, default_factory=dict
    )
    task_order: tuple[int, ...] = field(init=False, default=())
    output_order: tuple[int, ...] = field(init=False, default=())

    def __post_init__(self) -> None:
        from bofun.backends.gpjax.builders import build_default_model_spec

        if self.model_builder is None:
            learning_rate = self.training.learning_rate
            self.model_builder = lambda data, train_data, output_index, task_index: (
                build_default_model_spec(
                    data,
                    train_data,
                    output_index,
                    task_index,
                    learning_rate=learning_rate,
                )
            )

    def fit(self, data: ObservationBatch) -> "GPJaxIndependentMultiTaskRegressor":
        task_order = (
            tuple(task.index for task in data.tasks)
            if data.task_indices is not None
            else (0,)
        )
        output_order = tuple(range(data.output_dim))

        models: dict[tuple[int, int], GPJaxSingleOutputRegressor] = {}
        for task_index in task_order:
            for output_index in output_order:
                model = GPJaxSingleOutputRegressor(
                    output_index=output_index,
                    task_index=task_index if data.task_indices is not None else None,
                    training=self.training,
                    model_builder=self.model_builder,
                )
                model.fit(data)
                models[(task_index, output_index)] = model

        self.models = models
        self.task_order = task_order
        self.output_order = output_order
        return self

    def predict(
        self, x_test: ArrayLike, *, return_covariance_type: str = "diagonal"
    ) -> SurrogatePosterior:
        if not self.models:
            raise RuntimeError("Model must be fitted before calling predict().")

        means = []
        covariances: dict[tuple[int, int], Array] = {}
        for task_index in self.task_order:
            task_means = []
            for output_index in self.output_order:
                prediction = self.models[(task_index, output_index)].predict(
                    x_test, return_covariance_type=return_covariance_type
                )
                task_means.append(prediction.mean)
                covariances[(task_index, output_index)] = prediction.covariance
            means.append(jnp.stack(task_means, axis=-1))

        mean = jnp.stack(means, axis=0)
        return SurrogatePosterior(
            mean=mean,
            std=diagonal_std_from_covariance(
                covariances,
                task_order=self.task_order,
                output_order=self.output_order,
            ),
            covariance=covariances,
            task_order=self.task_order,
            output_order=self.output_order,
        )
