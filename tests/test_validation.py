import numpy as np
import pytest
from gaussian_fields import gaussian_field_1d, gaussian_field_2d


def call_1d(size=10, V=1.0, L=2.0, func=None):
    kwargs = {} if func is None else {"func": func}
    return gaussian_field_1d(size, V, L, seed=0, **kwargs)


def call_2d_x(size=10, V=1.0, L=2.0, func=None):
    kwargs = {} if func is None else {"func": func}
    return gaussian_field_2d(size, 10, V, L, seed=0, **kwargs)


def call_2d_y(size=10, V=1.0, L=2.0, func=None):
    kwargs = {} if func is None else {"func": func}
    return gaussian_field_2d(10, size, V, L, seed=0, **kwargs)


CALLERS = [call_1d, call_2d_x, call_2d_y]


@pytest.mark.parametrize("call", CALLERS)
@pytest.mark.parametrize("size", [0, -1, -100])
def test_non_positive_size_raises_value_error(call, size):
    with pytest.raises(ValueError, match="positive integer"):
        call(size=size)


@pytest.mark.parametrize("call", CALLERS)
@pytest.mark.parametrize("size", [10.0, 2.5, "10", None, True])
def test_non_integer_size_raises_type_error(call, size):
    with pytest.raises(TypeError, match="must be an integer"):
        call(size=size)


@pytest.mark.parametrize("call", CALLERS)
def test_numpy_integer_size_is_accepted(call):
    z = call(size=np.int64(10))
    assert z.size in (10, 100)


@pytest.mark.parametrize("call", [call_1d, call_2d_x])
@pytest.mark.parametrize("L", [0, 0.0, -1.0, np.inf, -np.inf, np.nan])
def test_bad_L_raises_value_error(call, L):
    with pytest.raises(ValueError, match="L must be"):
        call(L=L)


@pytest.mark.parametrize("call", [call_1d, call_2d_x])
@pytest.mark.parametrize("L", ["5", None, [5.0]])
def test_non_numeric_L_raises_type_error(call, L):
    with pytest.raises(TypeError, match="L must be a real number"):
        call(L=L)


@pytest.mark.parametrize("call", [call_1d, call_2d_x])
@pytest.mark.parametrize("V", [np.inf, -np.inf, np.nan])
def test_non_finite_V_raises_value_error(call, V):
    with pytest.raises(ValueError, match="V must be finite"):
        call(V=V)


@pytest.mark.parametrize("call", [call_1d, call_2d_x])
@pytest.mark.parametrize("V", ["1", None, [1.0]])
def test_non_numeric_V_raises_type_error(call, V):
    with pytest.raises(TypeError, match="V must be a real number"):
        call(V=V)


@pytest.mark.parametrize("call", [call_1d, call_2d_x])
@pytest.mark.parametrize("func", ["rbf", 1.0, np.array([1.0])])
def test_non_callable_func_raises_type_error(call, func):
    with pytest.raises(TypeError, match="func must be callable"):
        call(func=func)
