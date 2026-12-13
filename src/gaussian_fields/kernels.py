"""Covariance (kernel) functions. Each takes squared distance Q and length scale L."""
from __future__ import annotations

import numpy as np


def rbf(Q: float | np.ndarray, L: float) -> float | np.ndarray:
    """Squared-exponential covariance: exp(-Q / (2 L^2))."""
    return np.exp(-Q / (2 * L**2))


def exponential(Q: float | np.ndarray, L: float) -> float | np.ndarray:
    """Exponential covariance: exp(-r / L), with r = sqrt(Q). Rough fields."""
    return np.exp(-np.sqrt(Q) / L)


def matern32(Q: float | np.ndarray, L: float) -> float | np.ndarray:
    """Matern 3/2 covariance: (1 + a) exp(-a), with a = sqrt(3 Q) / L."""
    a = np.sqrt(3 * Q) / L
    return (1 + a) * np.exp(-a)
