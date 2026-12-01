import numpy as np
import pytest
from numpy.testing import assert_allclose

from latspectral.polynomials import chebyshev as ch

DEGREE = 10
TOL = 1e-12

X = np.linspace(0.5, 3.0, 26)


def assert_close(result, exact):
    # The terms of the sums cancel, so small values lose relative
    # accuracy: the tolerance is relative to the largest value.
    assert np.shape(result) == np.shape(exact)
    assert_allclose(result, exact, rtol=0, atol=TOL*np.abs(exact).max())


@pytest.mark.parametrize("n", range(DEGREE+1))
def test_power_map(basis, n):
    chebpol, _ = basis
    Tn = chebpol.polynomial_list(DEGREE)(X)
    assert_close(ch.ChebyshevPower(chebpol)._power_map(Tn, n), chebpol.h(X)**n)


@pytest.mark.parametrize("n", range(DEGREE+1))
def test_power(basis, n):
    chebpol, base_variable = basis
    assert_close(ch.ChebyshevPower(chebpol).power(n)(X), base_variable(X)**n)


def test_power_list(basis):
    chebpol, base_variable = basis
    result = ch.ChebyshevPower(chebpol).power_list(DEGREE)(X)
    assert len(result) == DEGREE+1
    for n in range(DEGREE+1):
        assert_close(result[n], base_variable(X)**n)


def test_power_of_number(basis):
    chebpol, _ = basis
    power_list = ch.ChebyshevPower(chebpol).power_list(DEGREE)
    assert power_list(X[3]).shape == (DEGREE+1,)
    assert_close(power_list(X[3]), power_list(X)[:, 3])


def test_power_list_shape(basis):
    chebpol, _ = basis
    n = 4
    power_list = ch.ChebyshevPower(chebpol).power_list(n)
    x = X[:10]
    reference = power_list(x)

    # One row per polynomial and one per point must not be confused.
    for shape in (n+1, 2), (2, n+1):
        result = power_list(x.reshape(shape))
        assert result.shape == (n+1, *shape)
        assert_close(result, reference.reshape(n+1, *shape))


def test_power_list_high_degree(basis):
    chebpol, base_variable = basis
    n = 20
    result = ch.ChebyshevPower(chebpol).power_list(n)(X)
    for m in range(n+1):
        assert_close(result[m], base_variable(X)**m)


def test_power_list_loop(basis):
    chebpol, _ = basis
    power = ch.ChebyshevPower(chebpol)
    result = power.power_list(DEGREE)(X)
    loop = power._power_list_loop(DEGREE)(X)
    for m in range(DEGREE+1):
        assert_close(result[m], loop[m])
