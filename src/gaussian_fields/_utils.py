"""Internal helpers."""
import math
import numbers
from typing import Any, Callable, Optional, Union

import numpy as np

# A covariance function: takes squared distance Q and length scale L.
Kernel = Callable[[np.ndarray, float], Any]
# Anything accepted as a seed: an int, a Generator, or None.
Seed = Optional[Union[int, np.random.Generator]]


def get_rng(seed: Seed) -> np.random.Generator:
    """Return a numpy Generator from a seed, an existing Generator, or None."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def check_size(name: str, value: Any) -> int:
    """Check that a grid size is a positive integer and return it as int."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return int(value)


def check_real(name: str, value: Any, positive: bool = False) -> None:
    """Check that a parameter is a finite real number (and > 0 if positive)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def check_func(func: Any) -> None:
    """Check that the covariance function is callable."""
    if not callable(func):
        raise TypeError(f"func must be callable, got {type(func).__name__}")


def scale(z: np.ndarray, V: float, normalize: bool) -> np.ndarray:
    """Multiply by V, standardising to mean 0 and std 1 first if normalize."""
    if normalize:
        z = z - z.mean()
        sd = z.std()
        if sd > 0:
            z = z / sd
    return V * z
