"""Cross-checks of the coefficients, as products of matrices."""

from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import binom

from latspectral.polynomials import chebyshev as ch

DEGREE = 10
TOL = 1e-12

# The matrices are inverted numerically and are ill conditioned.
TOL_POWER = 1e-9

# Entry by entry, against exact arithmetic.
TOL_EXACT = 1e-14

# Entry by entry, relative to the sum of the sizes of the terms.
TOL_INVERSE = 1e-14

# The coefficients of every basis overflow from n = 325-650, depending
# on the map and on the matrix.
N_OVERFLOW = 700


def pascal_matrix(n):
    c = np.zeros(shape=(n+1, n+1))
    for i in range(n+1):
        for j in range(i+1):
            c[i, j] = binom(i, j)
    return c


def expansion_matrix(chebpol, n):
    """Coefficients of h(x)^i = (Aa(x) + B)^i in the powers of a(x)."""
    A, B = chebpol.map.A, chebpol.map.B
    c = np.zeros(shape=(n+1, n+1))
    for i in range(n+1):
        for j in range(i+1):
            c[i, j] = A**j * B**(i-j) * binom(i, j)
    return c


def expansion_matrix_pascal(chebpol, n):
    """Same as expansion_matrix, from the Pascal matrix."""
    A, B = chebpol.map.A, chebpol.map.B
    Adiag = np.diag(np.array([(A/B)**i for i in range(n+1)]))
    Bdiag = np.diag(np.array([(B)**i for i in range(n+1)]))
    P = pascal_matrix(n)
    return Bdiag @ P @ Adiag


def assert_close(result, reference, tol=TOL):
    atol = tol * np.abs(reference).max()
    assert_allclose(result, reference, rtol=0, atol=atol)


def test_expansion_matrix(basis):
    chebpol, _ = basis
    result = expansion_matrix_pascal(chebpol, DEGREE)
    assert_close(result, expansion_matrix(chebpol, DEGREE))


def test_coeff(basis):
    chebpol, _ = basis
    result = chebpol._coeff_standard_matrix(DEGREE) @ expansion_matrix(chebpol, DEGREE)
    assert_close(result, chebpol.coeff_matrix(DEGREE))


def test_coeff_pascal(basis):
    chebpol, _ = basis
    result = chebpol._coeff_standard_matrix(DEGREE) @ expansion_matrix_pascal(chebpol, DEGREE)
    assert_close(result, chebpol.coeff_matrix(DEGREE))


def test_power_coeff(basis):
    chebpol, _ = basis
    result = (
        np.linalg.inv(expansion_matrix(chebpol, DEGREE))
        @ np.linalg.inv(chebpol._coeff_standard_matrix(DEGREE))
    )
    reference = ch.ChebyshevPower(chebpol).coeff_matrix(DEGREE)
    assert_close(result, reference, tol=TOL_POWER)


def exact_power_matrix(chebpol, n):
    """Inverse of the matrix of the polynomials, in exact arithmetic."""
    A, B = Fraction(float(chebpol.map.A)), Fraction(float(chebpol.map.B))

    # T_{k+1} = 2 h T_k - T_{k-1}, coefficients in the powers of a.
    T = [[Fraction(1)], [B, A]]
    while len(T) <= n:
        new = [Fraction(0)]*(len(T[-1]) + 1)
        for j, c in enumerate(T[-1]):
            new[j] += 2*B*c
            new[j+1] += 2*A*c
        for j, c in enumerate(T[-2]):
            new[j] -= c
        T.append(new)

    # Inverse of a lower triangular matrix, by forward substitution.
    inverse = []
    for i in range(n+1):
        row = [Fraction(int(i == k)) for k in range(n+1)]
        for t in range(i):
            row = [r - T[i][t]*p for r, p in zip(row, inverse[t])]
        inverse.append([r/T[i][i] for r in row])
    return np.array(inverse, dtype=float)


@pytest.mark.parametrize("n", [1, 8, 15, 20])
def test_power_matrix_exact(basis, n):
    chebpol, _ = basis
    result = ch.ChebyshevPower(chebpol).coeff_matrix(n)
    assert_allclose(result, exact_power_matrix(chebpol, n), rtol=TOL_EXACT, atol=0)


@pytest.mark.parametrize("n", [1, 8, 15, 20])
def test_matrices_are_inverses(basis, n):
    chebpol, _ = basis
    C = chebpol.coeff_matrix(n)
    P = ch.ChebyshevPower(chebpol).coeff_matrix(n)

    # The terms of the products cancel: at n = 20 rounding alone can
    # change C @ P by O(1), so an absolute tolerance would not work.
    for X, Y in (C, P), (P, C):
        size = np.abs(X) @ np.abs(Y)
        assert np.all(np.abs(X @ Y - np.eye(n+1)) <= TOL_INVERSE*size)


def test_power_matrix_degree_zero(basis):
    chebpol, _ = basis
    np.testing.assert_array_equal(ch.ChebyshevPower(chebpol).coeff_matrix(0), [[1]])


def test_overflow(basis):
    chebpol, _ = basis
    with pytest.raises(ValueError, match="overflow at degree"):
        chebpol.coeff(N_OVERFLOW)
    with pytest.raises(ValueError, match="overflow at degree"):
        ch.ChebyshevPower(chebpol).coeff_matrix(N_OVERFLOW)


def test_overflow_python_float():
    # On [0, 1], A = 2 is a Python float: 2.0**1024 raises
    # OverflowError before numpy sees an overflow.
    power = ch.ChebyshevPower(ch.ChebyshevPolynomials(0, 1, "lin"))
    with pytest.raises(ValueError, match="overflow at degree 1024"):
        power.coeff_matrix(1024)
