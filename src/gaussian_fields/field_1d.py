"""1D autocorrelated series (e.g. temporal variation) via FFT."""
from __future__ import annotations

import numpy as np
from .kernels import rbf
from ._utils import Kernel, Seed, check_func, check_real, check_size, get_rng, scale


def gaussian_field_1d(
    n: int,
    V: float,
    L: float,
    func: Kernel = rbf,
    seed: Seed = None,
    *,
    normalize: bool = False,
) -> np.ndarray:
    """Generate a 1D autocorrelated series with periodic boundaries.

    Parameters
    ----------
    n : int
        Length of the series.
    V : float
        If ``normalize`` is False, a scale factor applied to the output (not
        the standard deviation; see Notes). If ``normalize`` is True, the
        standard deviation of the output.
    L : float
        Length scale of the covariance function.
    func : callable
        Covariance function ``func(Q, L)`` where Q is squared distance.
    seed : int, numpy.random.Generator or None
        Seed or generator for reproducibility.
    normalize : bool, default False
        If True, standardise the output to mean 0 and standard deviation
        ``V`` (keyword-only).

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

    Notes
    -----
    With ``normalize=False`` the FFT is unnormalised, so the spread of the
    output depends on ``L`` and the grid size as well as ``V``. With
    ``normalize=True`` each output is rescaled using its own sample mean and
    standard deviation, so it has exactly mean 0 and standard deviation
    ``|V|``. A single cell has no spread, so a size-1 output is all zeros.
    """
    n = check_size("n", n)
    check_real("V", V)
    check_real("L", L, positive=True)
    check_func(func)
    rng = get_rng(seed)

    # float, so squared distances cannot overflow (int32 on Windows, NumPy 1.x)
    d = np.arange(n, dtype=float)
    d_r = n - d
    K = func(d**2, L) + func(d_r**2, L)

    noise = rng.normal(size=n) + 1j * rng.normal(size=n)
    Z = np.fft.ifft(noise * np.sqrt(np.abs(np.fft.fft(K))))
    return scale(Z.real, V, normalize)
