import numpy as np
import pytest
from gaussian_fields import gaussian_field_1d, rbf


@pytest.mark.parametrize("n", [1, 2, 50, 101])
def test_shape(n):
    assert gaussian_field_1d(n, 1.0, 3.0).shape == (n,)


def test_length_keyword_is_n():
    z = gaussian_field_1d(n=20, V=1.0, L=3.0, seed=0)
    np.testing.assert_array_equal(z, gaussian_field_1d(20, 1.0, 3.0, seed=0))


def test_output_is_real_and_finite():
    z = gaussian_field_1d(100, 1.0, 5.0, seed=0)
    assert np.isrealobj(z)
    assert np.all(np.isfinite(z))


def test_same_seed_is_reproducible():
    a = gaussian_field_1d(50, 1.0, 3.0, seed=1)
    b = gaussian_field_1d(50, 1.0, 3.0, seed=1)
    np.testing.assert_array_equal(a, b)


def test_different_seeds_differ():
    a = gaussian_field_1d(50, 1.0, 3.0, seed=1)
    b = gaussian_field_1d(50, 1.0, 3.0, seed=2)
    assert not np.allclose(a, b)


def test_accepts_generator():
    rng = np.random.default_rng(0)
    a = gaussian_field_1d(50, 1.0, 3.0, seed=rng)
    b = gaussian_field_1d(50, 1.0, 3.0, seed=rng)  # generator advances
    assert not np.allclose(a, b)


@pytest.mark.parametrize("V", [0.5, 2.0, 10.0])
def test_V_scales_output_linearly(V):
    base = gaussian_field_1d(100, 1.0, 5.0, seed=3)
    scaled = gaussian_field_1d(100, V, 5.0, seed=3)
    np.testing.assert_allclose(scaled, V * base)


def test_zero_V_gives_zeros():
    z = gaussian_field_1d(100, 0.0, 5.0, seed=0)
    np.testing.assert_array_equal(z, 0.0)


def _lag1_corr(z):
    return np.corrcoef(z[:-1], z[1:])[0, 1]


def test_strongly_autocorrelated_for_long_length_scale():
    z = gaussian_field_1d(2000, 1.0, 10.0, seed=0)
    assert _lag1_corr(z) > 0.8


def test_longer_length_scale_gives_more_autocorrelation():
    short = gaussian_field_1d(5000, 1.0, 1.0, seed=0)
    long_ = gaussian_field_1d(5000, 1.0, 10.0, seed=0)
    assert _lag1_corr(long_) > _lag1_corr(short)


def test_custom_kernel_is_used():
    def white(Q, L):          # only non-zero at zero distance
        return (Q == 0).astype(float)

    z = gaussian_field_1d(5000, 1.0, 1.0, func=white, seed=0)
    assert abs(_lag1_corr(z)) < 0.1


def test_explicit_default_kernel_matches_default():
    a = gaussian_field_1d(50, 1.0, 3.0, seed=4)
    b = gaussian_field_1d(50, 1.0, 3.0, func=rbf, seed=4)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("V", [0.5, 1.0, 3.0])
@pytest.mark.parametrize("L", [1.0, 5.0, 20.0])
def test_normalize_gives_mean_zero_and_std_V(V, L):
    z = gaussian_field_1d(200, V, L, seed=0, normalize=True)
    assert z.mean() == pytest.approx(0.0, abs=1e-12)
    assert z.std() == pytest.approx(V)


def test_normalize_preserves_shape_of_series():
    raw = gaussian_field_1d(100, 1.0, 5.0, seed=0)
    norm = gaussian_field_1d(100, 2.0, 5.0, seed=0, normalize=True)
    assert np.corrcoef(raw, norm)[0, 1] == pytest.approx(1.0)


def test_normalize_false_is_default():
    a = gaussian_field_1d(50, 2.0, 3.0, seed=0)
    b = gaussian_field_1d(50, 2.0, 3.0, seed=0, normalize=False)
    np.testing.assert_array_equal(a, b)


def test_normalize_length_one_gives_zero():
    z = gaussian_field_1d(1, 2.0, 3.0, seed=0, normalize=True)
    np.testing.assert_array_equal(z, 0.0)


def test_normalize_is_keyword_only():
    with pytest.raises(TypeError):
        gaussian_field_1d(50, 1.0, 3.0, rbf, 0, True)
