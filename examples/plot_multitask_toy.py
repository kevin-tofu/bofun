from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import jax.numpy as jnp

from bofun import (
    GPJaxIndependentMultiTaskRegressor,
    MultiTaskSineProblem,
    make_stationary_model_builder,
)

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "output" / "multitask_toy.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the multi-task multi-output toy problem and GP posterior."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output image path.",
    )
    parser.add_argument(
        "--num-train",
        type=int,
        default=8,
        help="Number of training points per task.",
    )
    parser.add_argument(
        "--num-test",
        type=int,
        default=200,
        help="Number of test points for plotting.",
    )
    parser.add_argument(
        "--kernel",
        choices=("rbf", "matern32"),
        default="rbf",
        help="Kernel used by the GPJax model builder.",
    )
    return parser.parse_args()
def main() -> None:
    args = parse_args()

    problem = MultiTaskSineProblem(noise_std=0.01)
    train_data = problem.sample_grid(num_points_per_task=args.num_train)
    x_test = jnp.linspace(0.0, 1.0, args.num_test)[:, None]

    model = GPJaxIndependentMultiTaskRegressor(
        model_builder=make_stationary_model_builder(args.kernel)
    )
    model.fit(train_data)
    posterior = model.predict(x_test)

    fig, axes = plt.subplots(
        nrows=len(problem.tasks),
        ncols=len(problem.outputs),
        figsize=(10, 6),
        sharex=True,
        constrained_layout=True,
    )

    legend_handles = None
    legend_labels = None

    for task_row, task in enumerate(problem.tasks):
        task_batch = train_data.select_task(task.index)
        truth = problem.evaluate(x_test, task.index)

        for output_col, output in enumerate(problem.outputs):
            ax = axes[task_row, output_col]
            mean = posterior.mean[task_row, :, output_col]
            std = posterior.std[task_row, :, output_col]

            truth_line = ax.plot(
                x_test[:, 0],
                truth[:, output_col],
                color="black",
                lw=1.5,
                ls="--",
                label="ground truth",
            )[0]
            mean_line = ax.plot(
                x_test[:, 0],
                mean,
                color=f"C{output_col}",
                lw=2.0,
                label="posterior mean",
            )[0]
            band = ax.fill_between(
                x_test[:, 0],
                mean - 1.96 * std,
                mean + 1.96 * std,
                color=f"C{output_col}",
                alpha=0.2,
                label="95% interval",
            )
            points = ax.scatter(
                task_batch.x[:, 0],
                task_batch.y[:, output_col],
                color=f"C{output_col}",
                edgecolor="white",
                linewidth=0.5,
                s=42,
                zorder=3,
                label="observations",
            )
            ax.set_title(f"{task.name} / {output.name}")
            ax.grid(alpha=0.2)

            if legend_handles is None:
                legend_handles = [truth_line, mean_line, band, points]
                legend_labels = [
                    "ground truth",
                    "posterior mean",
                    "95% interval",
                    "observations",
                ]

            if output_col == 0:
                ax.set_ylabel(f"{task.name}\nvalue")
            if task_row == len(problem.tasks) - 1:
                ax.set_xlabel("x")

    if legend_handles is not None and legend_labels is not None:
        fig.legend(legend_handles, legend_labels, loc="upper center", ncols=4)

    fig.suptitle(
        f"bofun toy problem with independent GPJax surrogates ({args.kernel})"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
