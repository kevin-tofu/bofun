"""GPJax backend adapters."""

from bofun.backends.gpjax.builders import (
    build_default_model_spec,
    make_stationary_model_builder,
)
from bofun.backends.gpjax.icm import (
    GPJaxICMMultiOutputRegressor,
    GPJaxICMTrainingConfig,
    ICMKernel,
)
from bofun.backends.gpjax.regression import (
    GPJaxIndependentMultiTaskRegressor,
    GPJaxModelSpec,
    GPJaxPrediction,
    GPJaxSingleOutputRegressor,
    GPJaxTrainingConfig,
)

__all__ = [
    "GPJaxICMMultiOutputRegressor",
    "GPJaxICMTrainingConfig",
    "GPJaxIndependentMultiTaskRegressor",
    "ICMKernel",
    "GPJaxModelSpec",
    "GPJaxPrediction",
    "GPJaxSingleOutputRegressor",
    "GPJaxTrainingConfig",
    "build_default_model_spec",
    "make_stationary_model_builder",
]
