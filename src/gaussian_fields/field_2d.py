"""2D autocorrelated fields (e.g. spatial variation) via FFT."""
from __future__ import annotations

import numpy as np
from .kernels import rbf
from ._utils import Kernel, Seed, check_func, check_real, check_size, get_rng, scale


def gaussian_field_2d(
    extent_x: int,
    extent_y: int,
    V: float,
    L: float,
    func: Kernel = rbf,
    seed: Seed = None,
    *,
    normalize: bool = False,
) -> np.ndarray:
    """Generate a 2D autocorrelated field with periodic boundaries.

    Parameters
    ----------
    extent_x, extent_y : int
        Grid size (number of cells) along x and y.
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
    numpy.ndarray, shape (extent_y, extent_x)

    Raises
    ------
    TypeError
        If ``extent_x`` or ``extent_y`` is not an integer, ``V`` or ``L`` is
        not a real number, or ``func`` is not callable.
    ValueError
        If ``extent_x`` or ``extent_y`` is not positive, ``V`` is not finite,
        or ``L`` is not positive and finite.

    Notes
    -----
    With ``normalize=False`` the FFT is unnormalised, so the spread of the
    output depends on ``L`` and the grid size as well as ``V``. With
    ``normalize=True`` each output is rescaled using its own sample mean and
    standard deviation, so it has exactly mean 0 and standard deviation
    ``|V|``. A single cell has no spread, so a 1 x 1 output is all zeros.
    """
    extent_x = check_size("extent_x", extent_x)
    extent_y = check_size("extent_y", extent_y)
    check_real("V", V)
    check_real("L", L, positive=True)
    check_func(func)
    rng = get_rng(seed)

    # float, so squared distances cannot overflow (int32 on Windows, NumPy 1.x)
    y = np.arange(extent_y, dtype=float)[:, None]
    x = np.arange(extent_x, dtype=float)[None, :]
    y_r = extent_y - y
    x_r = extent_x - x

    # sum of the four reflected quadrants -> periodic covariance
    K = (func(y**2 + x**2, L) + func(y**2 + x_r**2, L)
         + func(y_r**2 + x_r**2, L) + func(y_r**2 + x**2, L))

    noise = rng.normal(size=K.shape) + 1j * rng.normal(size=K.shape)
    Z = np.fft.ifft2(noise * np.sqrt(np.abs(np.fft.fft2(K))))
    return scale(Z.real, V, normalize)
