"""Covariance (kernel) functions. Each takes squared distance Q and length scale L."""
import numpy as np


def rbf(Q, L):
    """Squared-exponential covariance: exp(-Q / (2 L^2))."""
    return np.exp(-Q / (2 * L**2))
