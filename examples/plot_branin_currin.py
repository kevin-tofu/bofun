from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import jax.numpy as jnp

from bofun import BraninCurrinProblem

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "output" / "branin_currin.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the Branin-Currin two-objective benchmark."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--num-grid", type=int, default=140)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    problem = BraninCurrinProblem()

    x1 = jnp.linspace(0.0, 1.0, args.num_grid)
    x2 = jnp.linspace(0.0, 1.0, args.num_grid)
    x1_mesh, x2_mesh = jnp.meshgrid(x1, x2, indexing="xy")
    points = jnp.stack([x1_mesh.reshape(-1), x2_mesh.reshape(-1)], axis=1)
    values = problem.evaluate(points)

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(12, 4.8),
        constrained_layout=True,
    )

    for output_index, (ax, output) in enumerate(zip(axes, problem.outputs, strict=True)):
        z = values[:, output_index].reshape(args.num_grid, args.num_grid)
        contour = ax.contourf(x1_mesh, x2_mesh, z, levels=24, cmap="viridis")
        ax.contour(
            x1_mesh,
            x2_mesh,
            z,
            levels=12,
            colors="white",
            alpha=0.35,
            linewidths=0.6,
        )
        ax.set_title(f"{output.name} objective")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        fig.colorbar(contour, ax=ax, shrink=0.92)

    fig.suptitle("Branin-Currin benchmark")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
