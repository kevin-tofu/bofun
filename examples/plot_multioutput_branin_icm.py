from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import jax.numpy as jnp

from bofun import GPJaxICMMultiOutputRegressor, MultiOutputBraninProblem

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "output" / "multioutput_branin_icm.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit an ICM multi-output GPJax model on the Branin-style toy problem."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--num-train", type=int, default=9)
    parser.add_argument("--num-test", type=int, default=60)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    problem = MultiOutputBraninProblem(noise_std=0.02)
    train_data = problem.sample_grid(num_points_per_axis=args.num_train)

    x1 = jnp.linspace(-5.0, 10.0, args.num_test)
    x2 = jnp.linspace(0.0, 15.0, args.num_test)
    x1_mesh, x2_mesh = jnp.meshgrid(x1, x2, indexing="xy")
    x_test = jnp.stack([x1_mesh.reshape(-1), x2_mesh.reshape(-1)], axis=1)

    model = GPJaxICMMultiOutputRegressor()
    model.fit(train_data)
    posterior = model.predict(x_test)

    truth = problem.evaluate(x_test)
    truth_constraint = truth[:, 1].reshape(args.num_test, args.num_test)
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(12, 9),
        constrained_layout=True,
    )

    for output_index, output in enumerate(problem.outputs):
        truth_surface = truth[:, output_index].reshape(args.num_test, args.num_test)
        mean_surface = posterior.mean[0, :, output_index].reshape(
            args.num_test, args.num_test
        )
        std_surface = posterior.std[0, :, output_index].reshape(
            args.num_test, args.num_test
        )

        ax_truth = axes[0, output_index]
        contour_truth = ax_truth.contourf(
            x1_mesh, x2_mesh, truth_surface, levels=24, cmap="viridis"
        )
        ax_truth.scatter(train_data.x[:, 0], train_data.x[:, 1], c="white", s=10)
        if output.name == "objective":
            ax_truth.contour(
                x1_mesh,
                x2_mesh,
                truth_constraint,
                levels=[problem.constraint_threshold],
                colors="red",
                linewidths=1.8,
            )
        ax_truth.set_title(f"{output.name}: ground truth")
        ax_truth.set_xlabel("x1")
        ax_truth.set_ylabel("x2")
        fig.colorbar(contour_truth, ax=ax_truth, shrink=0.9)

        ax_mean = axes[1, output_index]
        contour_mean = ax_mean.contourf(
            x1_mesh, x2_mesh, mean_surface, levels=24, cmap="viridis"
        )
        ax_mean.scatter(train_data.x[:, 0], train_data.x[:, 1], c="white", s=10)
        if output.name == "objective":
            predicted_constraint = posterior.mean[0, :, 1].reshape(
                args.num_test, args.num_test
            )
            ax_mean.contour(
                x1_mesh,
                x2_mesh,
                predicted_constraint,
                levels=[problem.constraint_threshold],
                colors="red",
                linewidths=1.8,
            )
        ax_mean.contour(
            x1_mesh,
            x2_mesh,
            std_surface,
            levels=10,
            colors="black",
            alpha=0.45,
            linewidths=0.6,
        )
        ax_mean.set_title(f"{output.name}: ICM posterior mean")
        ax_mean.set_xlabel("x1")
        ax_mean.set_ylabel("x2")
        fig.colorbar(contour_mean, ax=ax_mean, shrink=0.9)

    fig.suptitle("ICM multi-output GP on the Branin-style toy problem (red: constraint = 0)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
