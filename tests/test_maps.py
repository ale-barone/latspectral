import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import eval_chebyt

from latspectral.polynomials import _maps
from latspectral.polynomials import chebyshev as ch

INTERVALS = [
    (0.5, np.inf, "exp"),
    (0.3, np.inf, "exp"),
    (0.5, 3.0, "exp"),
    (0.5, 3.0, "lin"),
    (-1.0, 1.0, "lin"),
    (0.1, 7.3, "lin"),
]

# T_n(h(x)) at the ends, where its slope is n^2: up to 600 times the
# rounding of h(x) for n < 25.
TOL_EXTREMA = 1e-12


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


def test_extrema_infinite_interval():
    # The last extremum is set, not computed as log(0) with a warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for a in np.arange(1, 400)/100:
            extrema = ch.ChebyshevPolynomials(a, np.inf, "exp").extrema(10)
            assert np.all(np.isfinite(extrema[:-1]))
            assert extrema[-1] == np.inf


# On lin [0.5, 3] h_inv(-1) is 0.4999999999999998, outside the interval.
@pytest.mark.parametrize("a, b, map_id", INTERVALS)
def test_extrema_ends(a, b, map_id):
    chebpol = ch.ChebyshevPolynomials(a, b, map_id)
    ends = [a, b] if map_id == "exp" else [b, a]
    for n in range(1, 25):
        extrema = chebpol.extrema(n)
        assert extrema.shape == (n+1,)
        assert list(extrema[[0, -1]]) == ends
        assert np.all((a <= extrema) & (extrema <= b))
        signs = (-1.0)**np.arange(n+1)
        assert_allclose(chebpol.polynomial(n)(extrema), signs, rtol=0, atol=TOL_EXTREMA)


def test_extrema_degree_zero():
    with pytest.raises(ValueError, match="n >= 1, got 0"):
        ch.ChebyshevPolynomials(0.5, 3.0, "lin").extrema(0)


@pytest.mark.parametrize("map_id", ["exp", "lin"])
@pytest.mark.parametrize("a, b", [(1.0, 0.5), (0.5, 0.5), (0.5, np.nan), (np.nan, 1.0)])
def test_empty_interval(map_id, a, b):
    with pytest.raises(ValueError, match="b > a"):
        ch.ChebyshevPolynomials(a, b, map_id)


def test_lin_map_infinite_interval():
    with pytest.raises(ValueError, match="finite b"):
        ch.ChebyshevPolynomials(0.5, np.inf, "lin")


@pytest.mark.parametrize("a, b, map_id", INTERVALS)
def test_polynomial_inside(a, b, map_id):
    chebpol = ch.ChebyshevPolynomials(a, b, map_id)
    # The ends, as extrema gives them, and the points project uses.
    x = chebpol.extrema(7)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chebpol.polynomial(3)(x)
        chebpol.polynomial(3)(a)
        chebpol.polynomial_list(3)(x)
        chebpol.scalar_product(5, 5)


@pytest.mark.parametrize("a, b, map_id", INTERVALS)
def test_polynomial_outside(a, b, map_id):
    chebpol = ch.ChebyshevPolynomials(a, b, map_id)
    outside = [[a, a - 0.1], [np.nan, a]]
    if np.isfinite(b):
        outside.append([b + 0.1, a])
    for x in map(np.array, outside):
        expected = [eval_chebyt(k, chebpol.h(x)) for k in range(4)]
        with pytest.warns(UserWarning, match=r"x lies outside the domain \["):
            result = chebpol.polynomial(3)(x)
        assert_array_equal(result, expected[3])
        with pytest.warns(UserWarning, match=r"x lies outside the domain \["):
            result = chebpol.polynomial_list(3)(x)
        assert_array_equal(result, expected)
