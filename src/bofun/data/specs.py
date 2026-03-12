from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import gpjax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike


def _as_2d_array(values: ArrayLike, *, name: str) -> Array:
    array = jnp.asarray(values)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a rank-2 array, got shape {array.shape}.")
    return array


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    """Describes a single continuous input dimension."""

    name: str
    lower: float
    upper: float
    log_scale: bool = False

    def __post_init__(self) -> None:
        if self.lower >= self.upper:
            raise ValueError(
                f"Parameter {self.name!r} must satisfy lower < upper, got "
                f"{self.lower} >= {self.upper}."
            )


@dataclass(frozen=True, slots=True)
class OutputSpec:
    """Metadata for one modeled output."""

    name: str
    sense: Literal["min", "max"] = "min"
    noise_free: bool = False

    def __post_init__(self) -> None:
        if self.sense not in {"min", "max"}:
            raise ValueError(f"Unsupported optimization sense: {self.sense!r}.")


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """Metadata for one task in a multi-task setting."""

    name: str
    index: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"Task index must be non-negative, got {self.index}.")


@dataclass(frozen=True, slots=True)
class ContinuousSearchSpace:
    """Continuous box constraints over named parameters."""

    parameters: tuple[ParameterSpec, ...]

    def __post_init__(self) -> None:
        if not self.parameters:
            raise ValueError("Search space must contain at least one parameter.")

        names = [parameter.name for parameter in self.parameters]
        if len(set(names)) != len(names):
            raise ValueError(f"Parameter names must be unique, got {names}.")

    @property
    def dim(self) -> int:
        return len(self.parameters)

    @property
    def lower_bounds(self) -> Array:
        return jnp.asarray([parameter.lower for parameter in self.parameters])

    @property
    def upper_bounds(self) -> Array:
        return jnp.asarray([parameter.upper for parameter in self.parameters])

    def validate_points(self, x: ArrayLike) -> Array:
        points = _as_2d_array(x, name="x")
        if points.shape[1] != self.dim:
            raise ValueError(
                f"x must have shape (n, {self.dim}), got {tuple(points.shape)}."
            )
        return points


@dataclass(frozen=True, slots=True)
class ObservationBatch:
    """Training data shared between BO logic and surrogate backends."""

    x: Array
    y: Array
    outputs: tuple[OutputSpec, ...]
    tasks: tuple[TaskSpec, ...] = ()
    task_indices: Array | None = None

    def __post_init__(self) -> None:
        x = _as_2d_array(self.x, name="x")
        y = _as_2d_array(self.y, name="y")

        if x.shape[0] != y.shape[0]:
            raise ValueError(
                f"x and y must have the same number of rows, got {x.shape[0]} and "
                f"{y.shape[0]}."
            )
        if y.shape[1] != len(self.outputs):
            raise ValueError(
                f"y columns must match outputs, got {y.shape[1]} columns for "
                f"{len(self.outputs)} outputs."
            )

        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)

        if self.task_indices is None:
            return

        task_indices = jnp.asarray(self.task_indices)
        if task_indices.ndim != 1:
            raise ValueError(
                "task_indices must be a rank-1 array with one task index per row."
            )
        if task_indices.shape[0] != x.shape[0]:
            raise ValueError(
                f"task_indices must have length {x.shape[0]}, got "
                f"{task_indices.shape[0]}."
            )
        if self.tasks:
            allowed = {task.index for task in self.tasks}
            present = {int(index) for index in task_indices.tolist()}
            if not present.issubset(allowed):
                raise ValueError(
                    f"task_indices contain values {sorted(present - allowed)} not "
                    f"present in task metadata."
                )
        elif self.task_indices is not None:
            unique_indices = {int(index) for index in task_indices.tolist()}
            tasks = tuple(
                TaskSpec(name=f"task_{index}", index=index)
                for index in sorted(unique_indices)
            )
            object.__setattr__(self, "tasks", tasks)
        object.__setattr__(self, "task_indices", task_indices)

    @property
    def n(self) -> int:
        return int(self.x.shape[0])

    @property
    def input_dim(self) -> int:
        return int(self.x.shape[1])

    @property
    def output_dim(self) -> int:
        return int(self.y.shape[1])

    @property
    def num_tasks(self) -> int:
        return len(self.tasks) if self.tasks else 1

    @property
    def is_multi_task(self) -> bool:
        return self.task_indices is not None

    def select_output(self, output_index: int) -> "ObservationBatch":
        if not 0 <= output_index < self.output_dim:
            raise IndexError(
                f"output_index must be in [0, {self.output_dim}), got {output_index}."
            )
        return ObservationBatch(
            x=self.x,
            y=self.y[:, output_index : output_index + 1],
            outputs=(self.outputs[output_index],),
            tasks=self.tasks,
            task_indices=self.task_indices,
        )

    def select_task(self, task_index: int) -> "ObservationBatch":
        if self.task_indices is None:
            raise ValueError("This batch does not include task indices.")
        mask = self.task_indices == task_index
        if not bool(jnp.any(mask)):
            raise ValueError(f"No observations found for task_index={task_index}.")
        matching_tasks = tuple(task for task in self.tasks if task.index == task_index)
        return ObservationBatch(
            x=self.x[mask],
            y=self.y[mask],
            outputs=self.outputs,
            tasks=matching_tasks,
            task_indices=self.task_indices[mask],
        )

    def to_gpjax_dataset(
        self,
        output_index: int = 0,
        *,
        task_index: int | None = None,
        include_task_feature: bool = False,
    ) -> gpjax.Dataset:
        """Convert observations into a GPJax dataset.

        For multi-task data, either select one task explicitly or append the task
        index as an extra feature.
        """
        selected = self.select_output(output_index)
        if selected.task_indices is not None:
            if task_index is not None:
                selected = selected.select_task(task_index)
            elif include_task_feature:
                x = jnp.concatenate(
                    [selected.x, selected.task_indices[:, None]], axis=1
                )
                return gpjax.Dataset(X=x, y=selected.y)
            else:
                raise ValueError(
                    "Multi-task data requires task_index selection or "
                    "include_task_feature=True."
                )
        return gpjax.Dataset(X=selected.x, y=selected.y)

    def to_gpjax_multioutput_dataset(self) -> gpjax.Dataset:
        """Convert single-task multi-output data into a stacked GPJax dataset."""
        if self.task_indices is not None:
            raise NotImplementedError(
                "Stacked GPJax multi-output conversion is not implemented for "
                "task-indexed data."
            )

        x_blocks = []
        y_blocks = []
        for output_index in range(self.output_dim):
            output_column = jnp.full((self.n, 1), output_index, dtype=self.x.dtype)
            x_blocks.append(jnp.concatenate([self.x, output_column], axis=1))
            y_blocks.append(self.y[:, output_index : output_index + 1])

        return gpjax.Dataset(
            X=jnp.concatenate(x_blocks, axis=0),
            y=jnp.concatenate(y_blocks, axis=0),
        )
