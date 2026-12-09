import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from latspectral.polynomials import chebyshev as ch

TOL = 1e-12
DEGREE = 5

# The weight diverges at the ends of the interval, so the integral over
# x is less accurate.
TOL_WEIGHT = 1e-9

# Norm of the polynomials: pi for T_0, pi/2 for the others.
NORM = np.array([np.pi] + DEGREE*[np.pi/2])


def scalar_products(chebpol):
    return [
        [chebpol.scalar_product(n, m) for m in range(DEGREE+1)]
        for n in range(DEGREE+1)
    ]


def test_scalar_product(basis):
    chebpol, _ = basis
    assert_allclose(scalar_products(chebpol), np.diag(NORM), rtol=0, atol=TOL)


# Far from a, h(x) rounds to -1, where the weight diverges.
@pytest.mark.parametrize("b", [20.0, 30.0, 60.0])
def test_scalar_product_large_interval(b):
    chebpol = ch.ChebyshevPolynomials(0.5, b, "exp")
    assert_allclose(scalar_products(chebpol), np.diag(NORM), rtol=0, atol=TOL)


@pytest.mark.parametrize("n", range(DEGREE+1))
def test_project_polynomial(basis, n):
    chebpol, _ = basis
    exact = NORM[3] if n == 3 else 0
    assert_allclose(chebpol.project(n, chebpol.polynomial(3)), exact, rtol=0, atol=TOL)


@pytest.mark.parametrize("n", range(DEGREE+1))
@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
def test_project_weight(basis, kernel, kernel_args, n):
    chebpol, _ = basis

    def integrand(x):
        return chebpol.weight(x) * kernel(x, *kernel_args) * chebpol.polynomial(n)(x)

    # The kernel is negligible beyond x = 30.
    exact = quad(integrand, chebpol.a, min(chebpol.b, 30))[0]
    result = chebpol.project(n, kernel, *kernel_args)
    assert_allclose(result, exact, rtol=0, atol=TOL_WEIGHT)


@pytest.mark.parametrize("n", range(3))
def test_project_keyword_arguments(basis, kernel, kernel_args, n):
    """Keyword arguments reach func, as positional ones do."""
    chebpol, _ = basis
    cut, sigma = kernel_args
    expected = chebpol.project(n, kernel, cut, sigma)
    assert chebpol.project(n, kernel, cut, sigma=sigma) == expected


@pytest.mark.parametrize("n", [0, 1, 100, 400, 1000])
def test_project_high_order(basis, generating_function, n):
    chebpol, _ = basis
    r = 0.9
    result = chebpol.project(n, generating_function(chebpol, r))
    assert_allclose(result, np.pi * r**n, rtol=0, atol=TOL)


@pytest.mark.parametrize("n, m", [(400, 400), (896, 896), (300, 200)])
def test_scalar_product_high_order(basis, n, m):
    chebpol, _ = basis
    exact = np.pi/2 if n == m else 0
    assert_allclose(chebpol.scalar_product(n, m), exact, rtol=0, atol=TOL)
