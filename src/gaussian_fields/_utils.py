"""Internal helpers."""
import math
import numbers

import numpy as np


def get_rng(seed):
    """Return a numpy Generator from a seed, an existing Generator, or None."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def check_size(name, value):
    """Check that a grid size is a positive integer and return it as int."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return int(value)


def check_real(name, value, positive=False):
    """Check that a parameter is a finite real number (and > 0 if positive)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def check_func(func):
    """Check that the covariance function is callable."""
    if not callable(func):
        raise TypeError(f"func must be callable, got {type(func).__name__}")


def scale(z, V, normalize):
    """Multiply by V, standardising to mean 0 and std 1 first if normalize."""
    if normalize:
        z = z - z.mean()
        sd = z.std()
        if sd > 0:
            z = z / sd
    return V * z
