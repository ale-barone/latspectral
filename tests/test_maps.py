import numpy as np
import pytest
from numpy.testing import assert_allclose

from latspectral.polynomials import _maps
from latspectral.polynomials import chebyshev as ch


def test_unknown_map():
    with pytest.raises(ValueError, match="Map 'log' not available"):
        _maps.get_map("log")


@pytest.mark.parametrize("b", [3.0, np.inf])
def test_exp_map_interval_ends(b):
    exp_map = _maps.ExpMap(0.5, b)
    assert_allclose([exp_map.h(0.5), exp_map.h(b)], [1, -1], rtol=1e-12)


def test_exp_map_infinite_interval():
    # B rounded away from -1 would make the last extremum nan.
    for a in np.arange(1, 400)/100:
        assert _maps.ExpMap(a, np.inf).B == -1


@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_extrema_infinite_interval():
    for a in np.arange(1, 400)/100:
        extrema = ch.ChebyshevPolynomials(a, np.inf, "exp").extrema(10)
        assert np.all(np.isfinite(extrema[:-1]))
        assert extrema[-1] == np.inf


@pytest.mark.parametrize("map_id", ["exp", "lin"])
@pytest.mark.parametrize("a, b", [(1.0, 0.5), (0.5, 0.5), (0.5, np.nan), (np.nan, 1.0)])
def test_empty_interval(map_id, a, b):
    with pytest.raises(ValueError, match="b > a"):
        ch.ChebyshevPolynomials(a, b, map_id)


def test_lin_map_infinite_interval():
    with pytest.raises(ValueError, match="finite b"):
        ch.ChebyshevPolynomials(0.5, np.inf, "lin")
