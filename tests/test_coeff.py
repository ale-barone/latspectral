"""Cross-checks of the coefficients, computed as products of matrices."""

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import binom

from latspectral.polynomials import chebyshev as ch

DEGREE = 10
TOL = 1e-12

# The matrices are inverted numerically and are ill conditioned.
TOL_POWER = 1e-9


def pascal_matrix(n):
    c = np.zeros(shape=(n+1, n+1))
    for i in range(n+1):
        for j in range(i+1):
            c[i, j] = binom(i, j)
    return c


def expansion_matrix(pol, n):
    """Coefficients of h(x)^i = (Aa(x) + B)^i in the powers of a(x)."""
    A, B = pol.map.A, pol.map.B
    c = np.zeros(shape=(n+1, n+1))
    for i in range(n+1):
        for j in range(i+1):
            c[i, j] = A**j * B**(i-j) * binom(i, j)
    return c


def expansion_matrix_pascal(pol, n):
    """Same as expansion_matrix, from the Pascal matrix."""
    A, B = pol.map.A, pol.map.B
    Adiag = np.diag(np.array([(A/B)**i for i in range(n+1)]))
    Bdiag = np.diag(np.array([(B)**i for i in range(n+1)]))
    P = pascal_matrix(n)
    return Bdiag @ P @ Adiag


def assert_close(result, reference, tol=TOL):
    atol = tol * np.abs(reference).max()
    assert_allclose(result, reference, rtol=0, atol=atol)


def test_expansion_matrix(basis):
    pol, _ = basis
    result = expansion_matrix_pascal(pol, DEGREE)
    assert_close(result, expansion_matrix(pol, DEGREE))


def test_coeff(basis):
    pol, _ = basis
    result = pol._coeff_standard_matrix(DEGREE) @ expansion_matrix(pol, DEGREE)
    assert_close(result, pol.coeff_matrix(DEGREE))


def test_coeff_pascal(basis):
    pol, _ = basis
    result = pol._coeff_standard_matrix(DEGREE) @ expansion_matrix_pascal(pol, DEGREE)
    assert_close(result, pol.coeff_matrix(DEGREE))


def test_power_coeff(basis):
    pol, _ = basis
    result = (
        np.linalg.inv(expansion_matrix(pol, DEGREE))
        @ np.linalg.inv(pol._coeff_standard_matrix(DEGREE))
    )
    reference = ch.ChebPower(pol).coeff_matrix(DEGREE)
    assert_close(result, reference, tol=TOL_POWER)
