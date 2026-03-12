from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import jax.numpy as jnp

from bofun import MultiTaskBraninProblem

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "output" / "multitask_branin.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the 2D, 2-task Branin-style toy problem."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output image path.",
    )
    parser.add_argument(
        "--num-grid",
        type=int,
        default=100,
        help="Number of evaluation points per axis.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    problem = MultiTaskBraninProblem()

    x1 = jnp.linspace(-5.0, 10.0, args.num_grid)
    x2 = jnp.linspace(0.0, 15.0, args.num_grid)
    x1_mesh, x2_mesh = jnp.meshgrid(x1, x2, indexing="xy")
    points = jnp.stack([x1_mesh.reshape(-1), x2_mesh.reshape(-1)], axis=1)

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(problem.tasks),
        figsize=(12, 4.8),
        constrained_layout=True,
    )

    contour_ref = None
    for ax, task in zip(axes, problem.tasks, strict=True):
        z = problem.evaluate(points, task.index).reshape(args.num_grid, args.num_grid)
        contour_ref = ax.contourf(x1_mesh, x2_mesh, z, levels=24, cmap="viridis")
        ax.contour(x1_mesh, x2_mesh, z, levels=12, colors="white", alpha=0.35, linewidths=0.6)
        ax.set_title(f"{task.name}: objective surface")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")

    if contour_ref is not None:
        fig.colorbar(contour_ref, ax=axes, shrink=0.92, label="objective")

    fig.suptitle("Task-specific 2D objective surfaces")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
