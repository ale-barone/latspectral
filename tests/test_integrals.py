import numpy as np
import pytest
from numpy.testing import assert_allclose

from latspectral.polynomials import chebyshev as ch

TOL = 1e-12
DEGREE = 5

# Norm of the polynomials: pi for T_0, pi/2 for the others.
NORM = np.array([np.pi] + DEGREE*[np.pi/2])


def scalar_products(pol):
    return [
        [ch.scalar_product(pol, n, m) for m in range(DEGREE+1)]
        for n in range(DEGREE+1)
    ]


def test_scalar_product(basis):
    pol, _ = basis
    assert_allclose(scalar_products(pol), np.diag(NORM), rtol=0, atol=TOL)


# Far from a, h(x) rounds to -1, where the weight diverges.
@pytest.mark.parametrize("b", [20.0, 30.0, 60.0])
def test_scalar_product_large_interval(b):
    pol = ch.ChebPol(0.5, b, "exp")
    assert_allclose(scalar_products(pol), np.diag(NORM), rtol=0, atol=TOL)


@pytest.mark.parametrize("n", range(DEGREE+1))
def test_project_polynomial(basis, n):
    pol, _ = basis
    exact = NORM[3] if n == 3 else 0
    assert_allclose(ch.project(pol, n, pol.pol(3)), exact, rtol=0, atol=TOL)
