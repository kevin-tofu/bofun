from __future__ import annotations

from typing import Literal

import gpjax
import optax
from gpjax import mean_functions, objectives
from gpjax.gps import Prior
from gpjax.kernels import Matern32, RBF
from gpjax.likelihoods import Gaussian

from bofun.data import ObservationBatch

from .regression import GPJaxModelBuilder, GPJaxModelSpec


def build_default_model_spec(
    data: ObservationBatch,
    train_data: gpjax.Dataset,
    output_index: int,
    task_index: int | None,
    *,
    learning_rate: float = 1e-2,
) -> GPJaxModelSpec:
    """Default RBF GP builder used by bofun."""
    del data, output_index, task_index
    return GPJaxModelSpec(
        prior=Prior(mean_function=mean_functions.Zero(), kernel=RBF()),
        likelihood=Gaussian(num_datapoints=train_data.n),
        objective=objectives.conjugate_mll,
        optimizer=optax.adam(learning_rate),
    )


def make_stationary_model_builder(
    kernel: Literal["rbf", "matern32"] = "rbf",
    *,
    learning_rate: float = 1e-2,
) -> GPJaxModelBuilder:
    """Create a reusable model builder for common stationary kernels."""
    kernel_cls = RBF if kernel == "rbf" else Matern32

    def builder(
        data: ObservationBatch,
        train_data: gpjax.Dataset,
        output_index: int,
        task_index: int | None,
    ) -> GPJaxModelSpec:
        del data, output_index, task_index
        return GPJaxModelSpec(
            prior=Prior(mean_function=mean_functions.Zero(), kernel=kernel_cls()),
            likelihood=Gaussian(num_datapoints=train_data.n),
            objective=objectives.conjugate_mll,
            optimizer=optax.adam(learning_rate),
        )

    return builder
