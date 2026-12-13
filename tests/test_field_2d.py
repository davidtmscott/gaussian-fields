import numpy as np
import pytest
from gaussian_fields import gaussian_field_2d, rbf


@pytest.mark.parametrize(
    "extent_x, extent_y",
    [(30, 20), (20, 30), (16, 16), (1, 10)],
)
def test_shape_is_rows_by_columns(extent_x, extent_y):
    z = gaussian_field_2d(extent_x, extent_y, 1.0, 5.0)
    assert z.shape == (extent_y, extent_x)


def test_output_is_real_and_finite():
    z = gaussian_field_2d(30, 20, 1.0, 5.0, seed=0)
    assert np.isrealobj(z)
    assert np.all(np.isfinite(z))


def test_same_seed_is_reproducible():
    a = gaussian_field_2d(30, 20, 1.0, 5.0, seed=1)
    b = gaussian_field_2d(30, 20, 1.0, 5.0, seed=1)
    np.testing.assert_array_equal(a, b)


def test_different_seeds_differ():
    a = gaussian_field_2d(30, 20, 1.0, 5.0, seed=1)
    b = gaussian_field_2d(30, 20, 1.0, 5.0, seed=2)
    assert not np.allclose(a, b)


@pytest.mark.parametrize("V", [0.5, 2.0, 10.0])
def test_V_scales_output_linearly(V):
    base = gaussian_field_2d(30, 20, 1.0, 5.0, seed=3)
    scaled = gaussian_field_2d(30, 20, V, 5.0, seed=3)
    np.testing.assert_allclose(scaled, V * base)


def _corr(a, b):
    return np.corrcoef(a.ravel(), b.ravel())[0, 1]


def test_autocorrelated_in_both_directions():
    z = gaussian_field_2d(200, 200, 1.0, 10.0, seed=0)
    assert _corr(z[:, :-1], z[:, 1:]) > 0.8   # along x
    assert _corr(z[:-1, :], z[1:, :]) > 0.8   # along y


def test_longer_length_scale_gives_more_autocorrelation():
    short = gaussian_field_2d(100, 100, 1.0, 1.0, seed=0)
    long_ = gaussian_field_2d(100, 100, 1.0, 10.0, seed=0)
    assert _corr(long_[:, :-1], long_[:, 1:]) > _corr(short[:, :-1], short[:, 1:])


def test_periodic_boundaries():
    """Correlation across the wrap-around edge should be as high as inside."""
    z = gaussian_field_2d(200, 200, 1.0, 10.0, seed=0)
    wrap = _corr(z[:, -1], z[:, 0])
    assert wrap > 0.8


def test_custom_kernel_is_used():
    def white(Q, L):
        return (Q == 0).astype(float)

    z = gaussian_field_2d(100, 100, 1.0, 1.0, func=white, seed=0)
    assert abs(_corr(z[:, :-1], z[:, 1:])) < 0.1


def test_explicit_default_kernel_matches_default():
    a = gaussian_field_2d(20, 20, 1.0, 3.0, seed=4)
    b = gaussian_field_2d(20, 20, 1.0, 3.0, func=rbf, seed=4)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("V", [0.5, 1.0, 3.0])
@pytest.mark.parametrize("L", [1.0, 5.0, 20.0])
def test_normalize_gives_mean_zero_and_std_V(V, L):
    z = gaussian_field_2d(60, 40, V, L, seed=0, normalize=True)
    assert z.mean() == pytest.approx(0.0, abs=1e-12)
    assert z.std() == pytest.approx(V)


def test_normalize_false_is_default():
    a = gaussian_field_2d(20, 20, 2.0, 3.0, seed=0)
    b = gaussian_field_2d(20, 20, 2.0, 3.0, seed=0, normalize=False)
    np.testing.assert_array_equal(a, b)


def test_normalize_single_cell_gives_zero():
    z = gaussian_field_2d(1, 1, 2.0, 3.0, seed=0, normalize=True)
    np.testing.assert_array_equal(z, 0.0)
