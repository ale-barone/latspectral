import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from latspectral.polynomials import chebyshev as ch

DEGREE = 3
TOL = 1e-12
X = np.linspace(0.5, 3.0, 26)

# Orders asked one after the other: up and down, with a repeat.
ORDERS = [5, 2, 9, 9, 0, 12, 7]


def test_coeff_high_order(generating_function):
    # The integrand in theta is the same for all bases: one is enough.
    chebpol = ch.ChebyshevPolynomials(0.5, np.inf, "exp")
    n = 400
    r = 0.9

    app = ch.ChebyshevApprox(chebpol, generating_function(chebpol, r))
    assert_allclose(app.coeff(n), 2*r**np.arange(n+1), rtol=0, atol=TOL)


@pytest.mark.parametrize("n", range(6))
def test_eval_of_polynomial(basis, n):
    chebpol, _ = basis
    func = chebpol.polynomial(DEGREE)

    # The coefficients of T_3 are 0, except c_3 = 1.
    exact = np.zeros(len(X)) if n < DEGREE else func(X)
    assert_allclose(ch.ChebyshevApprox(chebpol, func).eval(n, X), exact, rtol=0, atol=TOL)


def test_eval_shapes(basis, kernel, kernel_args):
    chebpol, _ = basis
    app = ch.ChebyshevApprox(chebpol, kernel, *kernel_args)
    n = 4
    x = X[:10]
    reference = app.eval(n, x)

    assert app.eval(n, x[3]) == reference[3]
    np.testing.assert_array_equal(app.eval(n, list(x)), reference)
    # One row per polynomial and one per point must not be confused.
    for shape in (n+1, 2), (2, n+1):
        result = app.eval(n, x.reshape(shape))
        np.testing.assert_array_equal(result, reference.reshape(shape))


def test_eval_outside_interval(basis):
    chebpol, _ = basis
    app = ch.ChebyshevApprox(chebpol, np.exp)
    with pytest.raises(ValueError, match="x must lie in"):
        app.eval(2, [1.0, 0.4])
    if np.isfinite(chebpol.b):
        with pytest.raises(ValueError, match="x must lie in"):
            app.eval(2, [1.0, chebpol.b + 0.1])


@pytest.mark.parametrize("n", range(6))
def test_diff_function(basis, n):
    chebpol, _ = basis
    func = chebpol.polynomial(DEGREE)
    app = ch.ChebyshevApprox(chebpol, func)

    exact = func(X) if n < DEGREE else np.zeros(len(X))
    assert_allclose(app.diff_function(n, X), exact, rtol=0, atol=TOL)
    assert_allclose(app.diff_function(n, X[3]), exact[3], rtol=0, atol=TOL)


def test_keyword_arguments(basis, kernel, kernel_args):
    """Keyword arguments reach func, as positional ones do."""
    chebpol, _ = basis
    cut, sigma = kernel_args
    expected = ch.ChebyshevApprox(chebpol, kernel, cut, sigma)
    app = ch.ChebyshevApprox(chebpol, kernel, cut, sigma=sigma)
    n = 6
    assert_array_equal(app.coeff(n), expected.coeff(n))
    assert_array_equal(app.diff_function(n, X), expected.diff_function(n, X))


def count_projections(chebpol, monkeypatch):
    """The orders k of the calls to chebpol.project, as they come."""
    calls = []
    project = chebpol.project

    def counted(k, *args):
        calls.append(k)
        return project(k, *args)
    monkeypatch.setattr(chebpol, "project", counted)
    return calls


def test_coeff_cache(basis, kernel, kernel_args):
    """
    The coefficients are those computed anew, bit for bit, whatever
    the orders asked before.
    """
    chebpol, _ = basis
    app = ch.ChebyshevApprox(chebpol, kernel, *kernel_args)
    for n in ORDERS:
        expected = ch.ChebyshevApprox(chebpol, kernel, *kernel_args).coeff(n)
        assert_array_equal(app.coeff(n), expected)


def test_coeff_integrals(basis, kernel, kernel_args, monkeypatch):
    """Each c_k is integrated once, also for eval and the others."""
    chebpol, _ = basis
    calls = count_projections(chebpol, monkeypatch)
    app = ch.ChebyshevApprox(chebpol, kernel, *kernel_args)
    for n in ORDERS:
        app.coeff(n)
    n_max = max(ORDERS)
    assert sorted(calls) == list(range(n_max + 1))

    app.eval(n_max, X[:3])
    app.coeff_bar(n_max)
    app.diff_function(n_max, X[:3])
    assert len(calls) == n_max + 1


def test_coeff_copy(basis, kernel, kernel_args):
    """Changing the result does not change the cache."""
    chebpol, _ = basis
    app = ch.ChebyshevApprox(chebpol, kernel, *kernel_args)
    result = app.coeff(4)
    expected = result.copy()
    result[0] /= 2
    assert_array_equal(app.coeff(4), expected)
    assert_array_equal(app.coeff(2), expected[:3])
