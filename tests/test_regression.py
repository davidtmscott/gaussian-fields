"""Pin reference outputs so the same seed keeps giving the same field.

The values were recorded with the original implementation. A small tolerance
allows for floating-point differences between FFT backends and platforms.
"""
import numpy as np
from gaussian_fields import gaussian_field_1d, gaussian_field_2d

EXPECTED_1D = np.array([
    -0.02296591749177949, 0.05221389452903208, 0.05535416295762367,
    0.21630424733387796, 0.2092061402115571, 0.19466852873868273,
    0.0667117103045593, 0.06067374450999199,
])

EXPECTED_2D = np.array([
    [-0.00885086346294463, -0.15439582987621767, 0.03263808154982354, 0.01003314250982486],
    [0.188264994733008, 0.01287440831884904, 0.179065958100392, 0.2283850490113132],
    [0.2509694271570656, 0.09926669883744343, 0.2474267005082207, 0.2937345983090438],
])


def test_1d_matches_reference():
    z = gaussian_field_1d(8, 1.0, 3.0, seed=42)
    np.testing.assert_allclose(z, EXPECTED_1D, rtol=1e-10, atol=1e-12)


def test_2d_matches_reference():
    z = gaussian_field_2d(4, 3, 1.0, 2.0, seed=42)
    np.testing.assert_allclose(z, EXPECTED_2D, rtol=1e-10, atol=1e-12)


class RecordingKernel:
    """rbf kernel that remembers every Q it was called with."""

    def __init__(self):
        self.Qs = []

    def __call__(self, Q, L):
        self.Qs.append(np.asarray(Q))
        return np.exp(-Q / (2 * L**2))


def test_1d_squared_distances_are_float_and_do_not_overflow():
    # 50_000**2 > 2**31 - 1, which overflows int32 (the default integer
    # type on Windows with NumPy 1.x).
    n = 50_000
    k = RecordingKernel()
    z = gaussian_field_1d(n, 1.0, 5.0, func=k, seed=0)
    assert all(np.issubdtype(Q.dtype, np.floating) for Q in k.Qs)
    assert min(Q.min() for Q in k.Qs) >= 0
    assert max(Q.max() for Q in k.Qs) == float(n) ** 2
    assert np.all(np.isfinite(z))


def test_2d_squared_distances_are_float_and_do_not_overflow():
    extent_x = 50_000
    k = RecordingKernel()
    z = gaussian_field_2d(extent_x, 1, 1.0, 5.0, func=k, seed=0)
    assert all(np.issubdtype(Q.dtype, np.floating) for Q in k.Qs)
    assert min(Q.min() for Q in k.Qs) >= 0
    assert max(Q.max() for Q in k.Qs) == float(extent_x) ** 2 + 1
    assert np.all(np.isfinite(z))
