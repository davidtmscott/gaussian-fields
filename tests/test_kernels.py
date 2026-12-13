import numpy as np
import pytest
from gaussian_fields import exponential, matern32, rbf


def test_rbf_is_one_at_zero_distance():
    assert rbf(0.0, 5.0) == pytest.approx(1.0)


@pytest.mark.parametrize("L", [0.5, 1.0, 10.0])
def test_rbf_decreases_with_distance(L):
    Q = np.array([0.0, 1.0, 4.0, 25.0])  # squared distances
    k = rbf(Q, L)
    assert np.all(np.diff(k) < 0)


def test_rbf_longer_length_scale_means_higher_correlation():
    assert rbf(25.0, 10.0) > rbf(25.0, 2.0)


KERNELS = [rbf, exponential, matern32]


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_is_one_at_zero_distance(kernel):
    assert kernel(0.0, 5.0) == pytest.approx(1.0)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("L", [0.5, 1.0, 10.0])
def test_kernel_decreases_with_distance(kernel, L):
    k = kernel(np.array([0.0, 1.0, 4.0, 25.0]), L)
    assert np.all(np.diff(k) < 0)
    assert np.all(k > 0)


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_longer_length_scale_means_higher_correlation(kernel):
    assert kernel(25.0, 10.0) > kernel(25.0, 2.0)


def test_exponential_known_value():
    # r = 2, L = 4 -> exp(-0.5)
    assert exponential(4.0, 4.0) == pytest.approx(np.exp(-0.5))


def test_matern32_known_value():
    # r = 1, L = sqrt(3) -> a = 1 -> 2 / e
    assert matern32(1.0, np.sqrt(3)) == pytest.approx(2 / np.e)


@pytest.mark.parametrize("kernel", [exponential, matern32])
def test_kernel_works_in_fields(kernel):
    import gaussian_fields as gf
    z1 = gf.gaussian_field_1d(500, 1.0, 10.0, func=kernel, seed=0)
    z2 = gf.gaussian_field_2d(50, 40, 1.0, 5.0, func=kernel, seed=0)
    assert np.all(np.isfinite(z1)) and np.all(np.isfinite(z2))
    assert np.corrcoef(z1[:-1], z1[1:])[0, 1] > 0.5


def test_kernels_are_exported():
    import gaussian_fields as gf
    assert {"rbf", "exponential", "matern32"} <= set(gf.__all__)
