import jax.numpy as jnp
from jax.scipy.special import ndtr

from bofun.acquisition import (
    constrained_expected_improvement,
    probability_of_feasibility,
)
from bofun.models import SurrogatePosterior


def _posterior(mean, std) -> SurrogatePosterior:
    return SurrogatePosterior(
        mean=jnp.asarray(mean, dtype=float),
        std=jnp.asarray(std, dtype=float),
        covariance={},
        task_order=(0,),
        output_order=(0, 1),
    )


def test_probability_of_feasibility_matches_gaussian_cdf_product():
    posterior = _posterior(
        mean=[[[1.0, -0.5], [0.2, 0.25]]],
        std=[[[0.5, 0.25], [0.1, 0.5]]],
    )

    actual = probability_of_feasibility(
        posterior,
        constraint_indices=(1,),
        constraint_thresholds=0.0,
    )
    expected = jnp.asarray(
        [
            ndtr((0.0 - (-0.5)) / 0.25),
            ndtr((0.0 - 0.25) / 0.5),
        ]
    )

    assert jnp.allclose(actual, expected)


def test_constrained_expected_improvement_uses_best_feasible_observation():
    posterior = _posterior(
        mean=[[[0.8, -0.2], [1.4, -0.1]]],
        std=[[[0.4, 0.2], [0.3, 0.1]]],
    )
    observed_y = jnp.asarray(
        [
            [1.2, -0.3],
            [0.9, 0.4],
            [1.0, -0.1],
        ]
    )

    actual = constrained_expected_improvement(
        posterior,
        observed_y,
        objective_indices=(0,),
        constraint_indices=(1,),
        constraint_thresholds=0.0,
    )

    best_feasible = 1.0
    z0 = (best_feasible - 0.8) / 0.4
    z1 = (best_feasible - 1.4) / 0.3
    expected_ei = jnp.asarray(
        [
            (best_feasible - 0.8) * ndtr(z0)
            + 0.4 * jnp.exp(-0.5 * z0**2) / jnp.sqrt(2.0 * jnp.pi),
            (best_feasible - 1.4) * ndtr(z1)
            + 0.3 * jnp.exp(-0.5 * z1**2) / jnp.sqrt(2.0 * jnp.pi),
        ]
    )
    expected_pf = jnp.asarray(
        [
            ndtr((0.0 - (-0.2)) / 0.2),
            ndtr((0.0 - (-0.1)) / 0.1),
        ]
    )

    assert jnp.allclose(actual, expected_ei * expected_pf)


def test_constrained_expected_improvement_falls_back_to_feasibility_when_needed():
    posterior = _posterior(
        mean=[[[0.8, -0.2], [1.4, 0.3]]],
        std=[[[0.4, 0.2], [0.3, 0.5]]],
    )
    observed_y = jnp.asarray(
        [
            [1.2, 0.3],
            [0.9, 0.4],
        ]
    )

    actual = constrained_expected_improvement(
        posterior,
        observed_y,
        objective_indices=(0,),
        constraint_indices=(1,),
        constraint_thresholds=0.0,
    )
    expected = jnp.asarray(
        [
            ndtr((0.0 - (-0.2)) / 0.2),
            ndtr((0.0 - 0.3) / 0.5),
        ]
    )

    assert jnp.allclose(actual, expected)
