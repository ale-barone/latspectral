import numpy as np
import pytest
from numpy.testing import assert_allclose

from latspectral.polynomials import chebyshev as ch

DEGREE = 10
TOL = 1e-12

# Interval end, map and its base variable a(x).
BASES = {
    "exp_inf": (np.inf, "exp", lambda x: np.exp(-x)),
    "exp_fin": (3.0, "exp", lambda x: np.exp(-x)),
    "lin_fin": (3.0, "lin", lambda x: x),
}
X = np.linspace(0.5, 3.0, 26)


@pytest.fixture(params=BASES)
def basis(request):
    b, map_id, base_variable = BASES[request.param]
    return ch.ChebPol(0.5, b, map_id), base_variable


def assert_close(result, exact):
    # The terms of the sums cancel, so small values lose relative
    # accuracy: the tolerance is relative to the largest value.
    assert np.shape(result) == np.shape(exact)
    assert_allclose(result, exact, rtol=0, atol=TOL*np.abs(exact).max())


@pytest.mark.parametrize("n", range(DEGREE+1))
def test_power_map(basis, n):
    pol, _ = basis
    Tn = pol.pol_list(DEGREE)(X)
    assert_close(ch.ChebPower(pol)._power_map(Tn, n), pol.h(X)**n)


@pytest.mark.parametrize("n", range(DEGREE+1))
def test_power(basis, n):
    pol, base_variable = basis
    assert_close(ch.ChebPower(pol).power(n)(X), base_variable(X)**n)


def test_power_list(basis):
    pol, base_variable = basis
    result = ch.ChebPower(pol).power_list(DEGREE)(X)
    assert len(result) == DEGREE+1
    for n in range(DEGREE+1):
        assert_close(result[n], base_variable(X)**n)


def test_power_of_number(basis):
    pol, _ = basis
    power_list = ch.ChebPower(pol).power_list(DEGREE)
    assert power_list(X[3]).shape == (DEGREE+1,)
    assert_close(power_list(X[3]), power_list(X)[:, 3])


def test_power_coeff(basis):
    pol, _ = basis
    power = ch.ChebPower(pol)
    n = 5

    # The same powers from the matrix of coefficients.
    assert_close(power.coeff_matrix(n) @ pol.pol_list(n)(X), power.power_list(n)(X))
