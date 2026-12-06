import numpy as np
import pytest
from gaussian_fields import rbf


def test_rbf_is_one_at_zero_distance():
    assert rbf(0.0, 5.0) == pytest.approx(1.0)


@pytest.mark.parametrize("L", [0.5, 1.0, 10.0])
def test_rbf_decreases_with_distance(L):
    Q = np.array([0.0, 1.0, 4.0, 25.0])  # squared distances
    k = rbf(Q, L)
    assert np.all(np.diff(k) < 0)


def test_rbf_longer_length_scale_means_higher_correlation():
    assert rbf(25.0, 10.0) > rbf(25.0, 2.0)
    