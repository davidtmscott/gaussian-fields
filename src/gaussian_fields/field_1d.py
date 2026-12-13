"""1D autocorrelated series (e.g. temporal variation) via FFT."""
import numpy as np
from .kernels import rbf
from ._utils import check_func, check_real, check_size, get_rng


def gaussian_field_1d(n, V, L, func=rbf, seed=None):
    """Generate a 1D autocorrelated series with periodic boundaries.

    Parameters
    ----------
    n : int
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
    numpy.ndarray, shape (n,)

    Raises
    ------
    TypeError
        If ``n`` is not an integer, ``V`` or ``L`` is not a real number,
        or ``func`` is not callable.
    ValueError
        If ``n`` is not positive, ``V`` is not finite, or ``L`` is not
        positive and finite.
    """
    n = check_size("n", n)
    check_real("V", V)
    check_real("L", L, positive=True)
    check_func(func)
    rng = get_rng(seed)

    d = np.arange(n)
    d_r = n - d
    K = func(d**2, L) + func(d_r**2, L)

    noise = rng.normal(size=n) + 1j * rng.normal(size=n)
    Z = np.fft.ifft(noise * np.sqrt(np.abs(np.fft.fft(K))))
    return V * Z.real
