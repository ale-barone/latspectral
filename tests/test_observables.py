import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from latspectral.polynomials import chebyshev as ch
from latspectral.reconstruction.chebyshev import observables

# Spectral density sum_i w_i delta(omega - E_i), with sum_i w_i = 1.
ENERGIES = np.array([0.7, 1.3, 2.1])
WEIGHTS = np.array([0.5, 0.3, 0.2])
EMIN = 0.5
N = 8

# Cut and width of the test kernel.
KERNEL_ARGS = (1.5, 0.2)

# The coefficients are integrals by quad, accurate to about 1e-14.
TOL = 1e-12

# Relative to the largest entry. All samples at once and one at a time
# differ by the order of the sums only.
TOL_ROUNDING = 1e-12


@pytest.fixture(scope="module")
def chebpol():
    return ch.ChebyshevPolynomials(EMIN, np.inf, "exp")


@pytest.fixture(scope="module")
def cheb_matrix_elements(chebpol):
    """<T_k> = sum_i w_i T_k(E_i), k = 0, ..., N."""
    return chebpol.polynomial_list(N)(ENERGIES) @ WEIGHTS


@pytest.fixture(scope="module")
def approx(chebpol, kernel):
    return ch.ChebyshevApprox(chebpol, kernel, *KERNEL_ARGS)


@pytest.mark.parametrize("m", range(N+1))
def test_polynomial(chebpol, cheb_matrix_elements, m):
    """
    The observable of K = T_m is <T_m>: c_k = 0 except c_m = 1, and
    c_0 = 2 for m = 0, which the observable halves.
    """
    approx = ch.ChebyshevApprox(chebpol, chebpol.polynomial(m))
    result = observables.observable(approx, cheb_matrix_elements)
    assert_allclose(result, cheb_matrix_elements[m], rtol=0, atol=TOL)


@pytest.mark.parametrize("n", [2, 5, N])
def test_spectral_density(approx, cheb_matrix_elements, n):
    """
    For sum_i w_i delta(omega - E_i), sum_i w_i K_n(E_i), with K_n the
    approximation of K at the order n of the matrix elements.
    """
    expected = WEIGHTS @ approx.eval(n, ENERGIES)
    result = observables.observable(approx, cheb_matrix_elements[:n+1])
    assert_allclose(result, expected, rtol=0, atol=TOL)


def test_samples(approx, cheb_matrix_elements):
    rng = np.random.default_rng(1)
    samples = cheb_matrix_elements * (1 + 0.01*rng.normal(size=(5, N+1)))
    result = observables.observable(approx, samples)
    assert result.shape == (5,)

    rows = [observables.observable(approx, row) for row in samples]
    assert np.ndim(rows[0]) == 0
    assert_allclose(result, rows, rtol=0, atol=TOL_ROUNDING*np.abs(rows).max())


def test_without_shape(approx, cheb_matrix_elements):
    """Objects without a shape, as labc's DataStats, give N by len."""
    expected = observables.observable(approx, cheb_matrix_elements)
    result = observables.observable(approx, list(cheb_matrix_elements))
    assert_array_equal(result, expected)
