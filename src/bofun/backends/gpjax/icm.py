from __future__ import annotations

from dataclasses import dataclass, field

import gpjax
import jax.numpy as jnp
import optax
from gpjax import mean_functions, objectives
from gpjax.gps import ConjugatePosterior, Prior
from gpjax.kernels import AbstractKernel, RBF
from gpjax.kernels.computations import DenseKernelComputation
from gpjax.likelihoods import Gaussian
from gpjax.parameters import PositiveReal, Real
from jax import Array, random
from jax.typing import ArrayLike

from bofun.data import ObservationBatch
from bofun.models import SurrogateModel, SurrogatePosterior


class ICMKernel(AbstractKernel):
    """Intrinsic coregionalization kernel for stacked multi-output inputs."""

    base_kernel: AbstractKernel
    mixing_matrix: Real[Array]
    diagonal_shift: PositiveReal[Array]
    name: str = "ICMKernel"

    def __init__(
        self,
        *,
        base_kernel: AbstractKernel,
        num_outputs: int,
        rank: int = 1,
    ) -> None:
        super().__init__(
            active_dims=slice(None),
            n_dims=(base_kernel.n_dims + 1) if base_kernel.n_dims is not None else None,
            compute_engine=DenseKernelComputation(),
        )
        if num_outputs < 2:
            raise ValueError("ICMKernel requires at least two outputs.")
        if rank < 1:
            raise ValueError("ICMKernel rank must be at least 1.")

        self.base_kernel = base_kernel
        self.mixing_matrix = Real(0.1 * jnp.ones((num_outputs, rank)))
        self.diagonal_shift = PositiveReal(0.1 * jnp.ones((num_outputs,)))
        self.num_outputs = num_outputs
        self.rank = rank

    @property
    def coregionalization_matrix(self) -> Array:
        return self.mixing_matrix[...] @ self.mixing_matrix[...].T + jnp.diag(
            self.diagonal_shift[...]
        )

    def __call__(self, x: Array, y: Array) -> Array:
        x_input = x[:-1]
        y_input = y[:-1]
        x_output = jnp.asarray(x[-1], dtype=jnp.int32)
        y_output = jnp.asarray(y[-1], dtype=jnp.int32)
        return self.base_kernel(x_input, y_input) * self.coregionalization_matrix[
            x_output, y_output
        ]


@dataclass(frozen=True, slots=True)
class GPJaxICMTrainingConfig:
    """Training configuration for the ICM multi-output regressor."""

    num_iters: int = 300
    learning_rate: float = 1e-2
    seed: int = 0
    log_rate: int = 50
    verbose: bool = False
    rank: int = 1


@dataclass(slots=True)
class GPJaxICMMultiOutputRegressor(SurrogateModel):
    """Single-task multi-output GP built from an ICM kernel."""

    training: GPJaxICMTrainingConfig = field(default_factory=GPJaxICMTrainingConfig)
    base_kernel_factory: type[AbstractKernel] = RBF
    posterior: ConjugatePosterior | None = field(init=False, default=None)
    train_data: gpjax.Dataset | None = field(init=False, default=None)
    history: Array | None = field(init=False, default=None)
    output_dim: int | None = field(init=False, default=None)

    def fit(self, data: ObservationBatch) -> "GPJaxICMMultiOutputRegressor":
        if data.task_indices is not None:
            raise NotImplementedError(
                "GPJaxICMMultiOutputRegressor currently supports single-task data only."
            )
        if data.output_dim < 2:
            raise ValueError("ICM requires at least two outputs.")

        train_data = data.to_gpjax_multioutput_dataset()
        kernel = ICMKernel(
            base_kernel=self.base_kernel_factory(n_dims=data.input_dim),
            num_outputs=data.output_dim,
            rank=self.training.rank,
        )
        posterior = Prior(mean_function=mean_functions.Zero(), kernel=kernel) * Gaussian(
            num_datapoints=train_data.n
        )

        trained_posterior, history = gpjax.fit(
            model=posterior,
            objective=objectives.conjugate_mll,
            train_data=train_data,
            optim=optax.adam(self.training.learning_rate),
            key=random.key(self.training.seed),
            num_iters=self.training.num_iters,
            log_rate=self.training.log_rate,
            verbose=self.training.verbose,
        )

        self.posterior = trained_posterior
        self.train_data = train_data
        self.history = history
        self.output_dim = data.output_dim
        return self

    def predict(self, x_test: ArrayLike) -> SurrogatePosterior:
        if self.posterior is None or self.train_data is None or self.output_dim is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        x_test = jnp.asarray(x_test)
        if x_test.ndim != 2:
            raise ValueError(f"x_test must be rank-2, got {x_test.shape}.")

        num_points = x_test.shape[0]
        augmented_inputs = []
        for output_index in range(self.output_dim):
            output_column = jnp.full((num_points, 1), output_index, dtype=x_test.dtype)
            augmented_inputs.append(jnp.concatenate([x_test, output_column], axis=1))
        stacked_x_test = jnp.concatenate(augmented_inputs, axis=0)

        predictive = self.posterior.predict(
            stacked_x_test,
            self.train_data,
            return_covariance_type="dense",
        )
        mean_flat = predictive.mean
        covariance = predictive.covariance_matrix

        means = []
        stds = []
        marginal_covariances: dict[tuple[int, int], Array] = {}
        for output_index in range(self.output_dim):
            start = output_index * num_points
            stop = (output_index + 1) * num_points
            block = covariance[start:stop, start:stop]
            means.append(mean_flat[start:stop])
            stds.append(jnp.sqrt(jnp.clip(jnp.diag(block), a_min=0.0)))
            marginal_covariances[(0, output_index)] = block

        return SurrogatePosterior(
            mean=jnp.stack(means, axis=-1)[None, :, :],
            std=jnp.stack(stds, axis=-1)[None, :, :],
            covariance=marginal_covariances,
            task_order=(0,),
            output_order=tuple(range(self.output_dim)),
        )
