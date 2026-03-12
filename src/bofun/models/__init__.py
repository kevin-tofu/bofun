"""Surrogate model interfaces and implementations."""

from bofun.models.surrogates import (
    SurrogateModel,
    SurrogatePosterior,
    diagonal_std_from_covariance,
)

__all__ = [
    "SurrogateModel",
    "SurrogatePosterior",
    "diagonal_std_from_covariance",
]
