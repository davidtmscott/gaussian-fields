"""1D autocorrelated series (e.g. temporal variation) via FFT."""
import numpy as np
from .kernels import rbf
from ._utils import get_rng


def gaussian_field_1d(n_years, V, L, func=rbf, seed=None):
    """Generate a 1D autocorrelated series with periodic boundaries.

    Parameters
    ----------
    n_years : int
        Length of the series.
    V : float
        Scaling applied to the series.
    L : float
        Length scale of the covariance function.
    func : callable
        Covariance function ``func(Q, L)`` where Q is squared distance.
    seed : int, numpy.random.Generator or None
        Seed or generator for reproducibility.

    Returns
    -------
    numpy.ndarray, shape (n_years,)
    """
    rng = get_rng(seed)

    d = np.arange(n_years)
    d_r = n_years - d
    K = func(d**2, L) + func(d_r**2, L)

    noise = rng.normal(size=n_years) + 1j * rng.normal(size=n_years)
    Z = np.fft.ifft(noise * np.sqrt(np.abs(np.fft.fft(K))))
    return V * Z.real
