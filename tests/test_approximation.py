import numpy as np
import pytest
from numpy.testing import assert_allclose

from latspectral.polynomials import chebyshev as ch

DEGREE = 3
TOL = 1e-12
X = np.linspace(0.5, 3.0, 26)


def test_coeff_high_order():
    # The integrand in theta is the same for all bases: one is enough.
    pol = ch.ChebPol(0.5, np.inf, "exp")
    n = 1000
    r = 0.9

    # Generating function: f = 1 + 2 sum_k r^k T_k.
    def func(x):
        return (1 - r**2)/(1 - 2*r*pol.h(x) + r**2)

    exact = 2*r**np.arange(n+1)
    assert_allclose(ch.ChebApp(pol, func).coeff(n), exact, rtol=0, atol=TOL)


@pytest.mark.parametrize("n", range(6))
def test_eval_of_polynomial(basis, n):
    pol, _ = basis
    func = pol.pol(DEGREE)

    # The coefficients of T_3 are 0, except c_3 = 1.
    exact = np.zeros(len(X)) if n < DEGREE else func(X)
    assert_allclose(ch.ChebApp(pol, func).eval(n, X), exact, rtol=0, atol=TOL)


def test_eval_shapes(basis, kernel, kernel_args):
    pol, _ = basis
    app = ch.ChebApp(pol, kernel, *kernel_args)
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
    pol, _ = basis
    app = ch.ChebApp(pol, np.exp)
    with pytest.raises(AssertionError):
        app.eval(2, [1.0, 0.4])
    if np.isfinite(pol.b):
        with pytest.raises(AssertionError):
            app.eval(2, [1.0, pol.b + 0.1])


@pytest.mark.parametrize("n", range(6))
def test_diff_function(basis, n):
    pol, _ = basis
    func = pol.pol(DEGREE)
    app = ch.ChebApp(pol, func)

    exact = func(X) if n < DEGREE else np.zeros(len(X))
    assert_allclose(app.diff_function(n, X), exact, rtol=0, atol=TOL)
    assert_allclose(app.diff_function(n, X[3]), exact[3], rtol=0, atol=TOL)
