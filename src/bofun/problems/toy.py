from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from bofun.data import (
    ContinuousSearchSpace,
    ObservationBatch,
    OutputSpec,
    ParameterSpec,
    TaskSpec,
)


def _as_column(values: ArrayLike, *, name: str) -> Array:
    array = jnp.asarray(values)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[1] != 1:
        raise ValueError(f"{name} must have shape (n,) or (n, 1), got {array.shape}.")
    return array


def _as_points(values: ArrayLike, *, name: str, dim: int) -> Array:
    array = jnp.asarray(values)
    if array.ndim != 2 or array.shape[1] != dim:
        raise ValueError(f"{name} must have shape (n, {dim}), got {array.shape}.")
    return array


@dataclass(frozen=True, slots=True)
class MultiTaskSineProblem:
    """Simple 1D, 2-task, 2-output regression problem.

    Output 0 is a task-shifted oscillatory objective.
    Output 1 is a smooth constraint-like signal correlated through the shared input.
    """

    noise_std: float = 0.0
    constraint_threshold: float = 0.0

    @property
    def search_space(self) -> ContinuousSearchSpace:
        return ContinuousSearchSpace(
            parameters=(ParameterSpec(name="x", lower=0.0, upper=1.0),)
        )

    @property
    def outputs(self) -> tuple[OutputSpec, ...]:
        return (
            OutputSpec(name="objective", sense="min"),
            OutputSpec(name="constraint", sense="max"),
        )

    @property
    def tasks(self) -> tuple[TaskSpec, ...]:
        return (
            TaskSpec(name="task_0", index=0),
            TaskSpec(name="task_1", index=1),
        )

    def evaluate(self, x: ArrayLike, task_index: int) -> Array:
        x = _as_column(x, name="x")
        if task_index not in {task.index for task in self.tasks}:
            raise ValueError(f"Unknown task_index={task_index}.")

        phase = 0.0 if task_index == 0 else 0.35
        amplitude = 1.0 if task_index == 0 else 0.8

        objective = amplitude * jnp.sin(2.0 * jnp.pi * (x + phase)) + 0.15 * x
        constraint = jnp.cos(jnp.pi * (x - phase)) - 0.25 * (x - 0.5) ** 2
        y = jnp.concatenate([objective, constraint], axis=1)

        if self.noise_std > 0.0:
            # Deterministic pseudo-noise to keep the toy problem reproducible.
            noise = self.noise_std * jnp.concatenate(
                [
                    jnp.sin(11.0 * x + task_index),
                    jnp.cos(7.0 * x - task_index),
                ],
                axis=1,
            )
            y = y + noise
        return y

    def sample_grid(self, num_points_per_task: int = 8) -> ObservationBatch:
        if num_points_per_task < 1:
            raise ValueError("num_points_per_task must be at least 1.")

        x_grid = jnp.linspace(
            self.search_space.lower_bounds[0],
            self.search_space.upper_bounds[0],
            num_points_per_task,
        )[:, None]

        x_blocks = []
        y_blocks = []
        task_blocks = []
        for task in self.tasks:
            x_blocks.append(x_grid)
            y_blocks.append(self.evaluate(x_grid, task.index))
            task_blocks.append(
                jnp.full((num_points_per_task,), task.index, dtype=jnp.int32)
            )

        return ObservationBatch(
            x=jnp.concatenate(x_blocks, axis=0),
            y=jnp.concatenate(y_blocks, axis=0),
            outputs=self.outputs,
            tasks=self.tasks,
            task_indices=jnp.concatenate(task_blocks, axis=0),
        )

    def constraint_values(self, x: ArrayLike, task_index: int) -> Array:
        return self.evaluate(x, task_index)[:, 1:2]

    def is_feasible(self, x: ArrayLike, task_index: int) -> Array:
        return self.constraint_values(x, task_index) <= self.constraint_threshold


@dataclass(frozen=True, slots=True)
class MultiTaskBraninProblem:
    """2D, 2-task, 1-output problem with related but distinct task surfaces."""

    noise_std: float = 0.0

    @property
    def search_space(self) -> ContinuousSearchSpace:
        return ContinuousSearchSpace(
            parameters=(
                ParameterSpec(name="x1", lower=-5.0, upper=10.0),
                ParameterSpec(name="x2", lower=0.0, upper=15.0),
            )
        )

    @property
    def outputs(self) -> tuple[OutputSpec, ...]:
        return (OutputSpec(name="objective", sense="min"),)

    @property
    def tasks(self) -> tuple[TaskSpec, ...]:
        return (
            TaskSpec(name="task_0", index=0),
            TaskSpec(name="task_1", index=1),
        )

    def evaluate(self, x: ArrayLike, task_index: int) -> Array:
        x = _as_points(x, name="x", dim=2)
        if task_index not in {task.index for task in self.tasks}:
            raise ValueError(f"Unknown task_index={task_index}.")

        x1 = x[:, 0:1]
        x2 = x[:, 1:2]

        if task_index == 0:
            shift_x1 = 0.0
            shift_x2 = 0.0
            scale = 1.0
            bias = 0.0
        else:
            shift_x1 = 0.6
            shift_x2 = -0.8
            scale = 0.9
            bias = 4.0

        u = x1 + shift_x1
        v = x2 + shift_x2

        a = 1.0
        b = 5.1 / (4.0 * jnp.pi**2)
        c = 5.0 / jnp.pi
        r = 6.0
        s = 10.0
        t = 1.0 / (8.0 * jnp.pi)

        branin = a * (v - b * u**2 + c * u - r) ** 2 + s * (1.0 - t) * jnp.cos(u) + s
        ripple = 0.75 * jnp.sin(0.5 * u + 0.25 * v)
        y = scale * branin + ripple + bias

        if self.noise_std > 0.0:
            noise = self.noise_std * jnp.sin(0.7 * x1 - 0.35 * x2 + task_index)
            y = y + noise

        return y

    def sample_grid(self, num_points_per_axis: int = 12) -> ObservationBatch:
        if num_points_per_axis < 2:
            raise ValueError("num_points_per_axis must be at least 2.")

        x1 = jnp.linspace(
            self.search_space.parameters[0].lower,
            self.search_space.parameters[0].upper,
            num_points_per_axis,
        )
        x2 = jnp.linspace(
            self.search_space.parameters[1].lower,
            self.search_space.parameters[1].upper,
            num_points_per_axis,
        )
        x1_mesh, x2_mesh = jnp.meshgrid(x1, x2, indexing="xy")
        grid = jnp.stack([x1_mesh.reshape(-1), x2_mesh.reshape(-1)], axis=1)

        x_blocks = []
        y_blocks = []
        task_blocks = []
        for task in self.tasks:
            x_blocks.append(grid)
            y_blocks.append(self.evaluate(grid, task.index))
            task_blocks.append(jnp.full((grid.shape[0],), task.index, dtype=jnp.int32))

        return ObservationBatch(
            x=jnp.concatenate(x_blocks, axis=0),
            y=jnp.concatenate(y_blocks, axis=0),
            outputs=self.outputs,
            tasks=self.tasks,
            task_indices=jnp.concatenate(task_blocks, axis=0),
        )


@dataclass(frozen=True, slots=True)
class MultiOutputBraninProblem:
    """2D, 2-output, single-task problem for general multi-output BO."""

    noise_std: float = 0.0
    constraint_threshold: float = 0.0

    @property
    def search_space(self) -> ContinuousSearchSpace:
        return ContinuousSearchSpace(
            parameters=(
                ParameterSpec(name="x1", lower=-5.0, upper=10.0),
                ParameterSpec(name="x2", lower=0.0, upper=15.0),
            )
        )

    @property
    def outputs(self) -> tuple[OutputSpec, ...]:
        return (
            OutputSpec(name="objective", sense="min"),
            OutputSpec(name="constraint", sense="max"),
        )

    def evaluate(self, x: ArrayLike) -> Array:
        x = _as_points(x, name="x", dim=2)

        x1 = x[:, 0:1]
        x2 = x[:, 1:2]

        a = 1.0
        b = 5.1 / (4.0 * jnp.pi**2)
        c = 5.0 / jnp.pi
        r = 6.0
        s = 10.0
        t = 1.0 / (8.0 * jnp.pi)

        objective = (
            a * (x2 - b * x1**2 + c * x1 - r) ** 2
            + s * (1.0 - t) * jnp.cos(x1)
            + s
        )
        objective = objective + 0.6 * jnp.sin(0.4 * x1 + 0.3 * x2)

        constraint = (
            2.2 * jnp.exp(-((x1 - 2.5) ** 2) / 16.0 - ((x2 - 8.0) ** 2) / 10.0)
            + 0.7 * jnp.cos(0.35 * x1 - 0.2 * x2)
            - 0.04 * ((x1 + 1.0) ** 2 + (x2 - 6.0) ** 2)
        )

        y = jnp.concatenate([objective, constraint], axis=1)

        if self.noise_std > 0.0:
            noise = self.noise_std * jnp.concatenate(
                [
                    jnp.sin(0.7 * x1 - 0.35 * x2),
                    jnp.cos(0.4 * x1 + 0.2 * x2),
                ],
                axis=1,
            )
            y = y + noise

        return y

    def sample_grid(self, num_points_per_axis: int = 12) -> ObservationBatch:
        if num_points_per_axis < 2:
            raise ValueError("num_points_per_axis must be at least 2.")

        x1 = jnp.linspace(
            self.search_space.parameters[0].lower,
            self.search_space.parameters[0].upper,
            num_points_per_axis,
        )
        x2 = jnp.linspace(
            self.search_space.parameters[1].lower,
            self.search_space.parameters[1].upper,
            num_points_per_axis,
        )
        x1_mesh, x2_mesh = jnp.meshgrid(x1, x2, indexing="xy")
        grid = jnp.stack([x1_mesh.reshape(-1), x2_mesh.reshape(-1)], axis=1)

        return ObservationBatch(
            x=grid,
            y=self.evaluate(grid),
            outputs=self.outputs,
        )

    def constraint_values(self, x: ArrayLike) -> Array:
        return self.evaluate(x)[:, 1:2]

    def is_feasible(self, x: ArrayLike) -> Array:
        return self.constraint_values(x) <= self.constraint_threshold


@dataclass(frozen=True, slots=True)
class BraninCurrinProblem:
    """Standard 2-input, 2-objective benchmark on the unit square."""

    noise_std: float = 0.0

    @property
    def search_space(self) -> ContinuousSearchSpace:
        return ContinuousSearchSpace(
            parameters=(
                ParameterSpec(name="x1", lower=0.0, upper=1.0),
                ParameterSpec(name="x2", lower=0.0, upper=1.0),
            )
        )

    @property
    def outputs(self) -> tuple[OutputSpec, ...]:
        return (
            OutputSpec(name="branin", sense="min"),
            OutputSpec(name="currin", sense="min"),
        )

    def evaluate(self, x: ArrayLike) -> Array:
        x = _as_points(x, name="x", dim=2)
        x1 = x[:, 0:1]
        x2 = x[:, 1:2]

        x1_b = 15.0 * x1 - 5.0
        x2_b = 15.0 * x2

        a = 1.0
        b = 5.1 / (4.0 * jnp.pi**2)
        c = 5.0 / jnp.pi
        r = 6.0
        s = 10.0
        t = 1.0 / (8.0 * jnp.pi)
        branin = (
            a * (x2_b - b * x1_b**2 + c * x1_b - r) ** 2
            + s * (1.0 - t) * jnp.cos(x1_b)
            + s
        )

        currin_num = 2300.0 * x1**3 + 1900.0 * x1**2 + 2092.0 * x1 + 60.0
        currin_den = 100.0 * x1**3 + 500.0 * x1**2 + 4.0 * x1 + 20.0
        currin_base = 1.0 - jnp.exp(-1.0 / (2.0 * x2))
        currin = currin_base * (currin_num / currin_den)

        y = jnp.concatenate([branin, currin], axis=1)
        if self.noise_std > 0.0:
            noise = self.noise_std * jnp.concatenate(
                [
                    jnp.sin(7.0 * x1 - 3.0 * x2),
                    jnp.cos(5.0 * x1 + 4.0 * x2),
                ],
                axis=1,
            )
            y = y + noise
        return y

    def sample_grid(self, num_points_per_axis: int = 21) -> ObservationBatch:
        if num_points_per_axis < 2:
            raise ValueError("num_points_per_axis must be at least 2.")

        x1 = jnp.linspace(0.0, 1.0, num_points_per_axis)
        x2 = jnp.linspace(0.0, 1.0, num_points_per_axis)
        x1_mesh, x2_mesh = jnp.meshgrid(x1, x2, indexing="xy")
        grid = jnp.stack([x1_mesh.reshape(-1), x2_mesh.reshape(-1)], axis=1)

        return ObservationBatch(
            x=grid,
            y=self.evaluate(grid),
            outputs=self.outputs,
        )
