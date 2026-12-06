"""2D autocorrelated fields (e.g. spatial variation) via FFT."""
import numpy as np
from .kernels import rbf
from ._utils import get_rng


def gaussian_field_2d(extent_x, extent_y, V, L, func=rbf, seed=None):
    """Generate a 2D autocorrelated field with periodic boundaries.

    Parameters
    ----------
    extent_x, extent_y : int
        Grid size (number of cells) along x and y.
    V : float
        Scaling applied to the field.
    L : float
        Length scale of the covariance function.
    func : callable
        Covariance function ``func(Q, L)`` where Q is squared distance.
    seed : int, numpy.random.Generator or None
        Seed or generator for reproducibility.

    Returns
    -------
    numpy.ndarray, shape (extent_y, extent_x)
    """
    rng = get_rng(seed)

    y = np.arange(extent_y)[:, None]
    x = np.arange(extent_x)[None, :]
    y_r = extent_y - y
    x_r = extent_x - x

    # sum of the four reflected quadrants -> periodic covariance
    K = (func(y**2 + x**2, L) + func(y**2 + x_r**2, L)
         + func(y_r**2 + x_r**2, L) + func(y_r**2 + x**2, L))

    noise = rng.normal(size=K.shape) + 1j * rng.normal(size=K.shape)
    Z = np.fft.ifft2(noise * np.sqrt(np.abs(np.fft.fft2(K))))
    return V * Z.real
