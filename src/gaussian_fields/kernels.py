"""Covariance (kernel) functions. Each takes squared distance Q and length scale L."""
from __future__ import annotations

import numpy as np


def rbf(Q: float | np.ndarray, L: float) -> float | np.ndarray:
    """Squared-exponential covariance: exp(-Q / (2 L^2))."""
    return np.exp(-Q / (2 * L**2))
