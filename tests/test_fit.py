import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from latspectral.polynomials import chebyshev as ch
from latspectral.reconstruction.chebyshev import fit

# Spectral density sum_i w_i delta(omega - E_i), with sum_i w_i = 1.
ENERGIES = np.array([0.7, 1.3, 2.1])
WEIGHTS = np.array([0.5, 0.3, 0.2])
EMIN = 0.5
N = 8

# With relative errors of 1e-10 on the correlator, the fit is within
# 4e-11 of the exact matrix elements at N = 8.
REL_ERR = 1e-10
TOL = 1e-9


def exact_corr():
    """Correlator at t = 0, ..., N."""
    t = np.arange(N+1)
    return np.exp(-np.outer(t, ENERGIES)) @ WEIGHTS


@pytest.fixture(scope="module")
def resampled():
    """Correlator with 10 resamples and errors of 1%; its covariance."""
    corr = exact_corr()
    rng = np.random.default_rng(1)
    data = corr * (1 + 0.01*rng.normal(size=(11, N+1)))
    # Normalised: corr[0] = 1 in every sample.
    data[:, 0] = 1
    return data, np.diag((0.01*corr)**2)


def test_exact():
    corr = exact_corr()
    cov = np.diag((REL_ERR*corr)**2)
    chebpol = ch.ChebyshevPolynomials(EMIN, np.inf, "exp")
    exact = chebpol.polynomial_list(N)(ENERGIES) @ WEIGHTS
    result = fit.fit_cheb_matrix_elements(corr, cov, Emin=EMIN)
    assert_allclose(result, exact, rtol=0, atol=TOL)


def test_samples(resampled):
    corr, cov = resampled
    result = fit.fit_cheb_matrix_elements(corr, cov, Emin=EMIN)
    assert result.shape == (len(corr), N+1)
    assert np.all(result[:, 0] == 1)

    # Each sample is fitted on its own: the central value alone gives
    # the same.
    central = fit.fit_cheb_matrix_elements(corr[0], cov, Emin=EMIN)
    assert central.shape == (N+1,)
    assert_array_equal(central, result[0])


def test_times(resampled):
    corr, cov = resampled
    result = fit.fit_cheb_matrix_elements(corr, cov, Emin=EMIN)
    # N defaults to T-1.
    assert_array_equal(fit.fit_cheb_matrix_elements(corr, cov, N=N, Emin=EMIN), result)

    # Times after N, and the covariance outside t = 1, ..., N, are not
    # used: nan there would show in the result.
    longer = np.hstack([corr, np.full((len(corr), 3), np.nan)])
    cov_longer = np.full((N+4, N+4), np.nan)
    cov_longer[1:N+1, 1:N+1] = cov[1:, 1:]
    assert_array_equal(
        fit.fit_cheb_matrix_elements(longer, cov_longer, N=N, Emin=EMIN),
        result,
    )


def test_seed(resampled):
    corr, cov = resampled
    result = fit.fit_cheb_matrix_elements(corr, cov, Emin=EMIN, seed=0)
    assert_array_equal(fit.fit_cheb_matrix_elements(corr, cov, Emin=EMIN, seed=0), result)

    # Other prior draws change the samples only: the prior of the
    # central value is centred at 0.
    other = fit.fit_cheb_matrix_elements(corr, cov, Emin=EMIN, seed=1)
    assert_array_equal(other[0], result[0])
    assert not np.allclose(other[1:], result[1:])
