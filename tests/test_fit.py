import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import erf, erfinv
from scipy.stats import norm

from latspectral.polynomials import chebyshev as ch
from latspectral.reconstruction.chebyshev import fit

# Spectral density sum_i w_i delta(omega - E_i), with sum_i w_i = 1.
ENERGIES = np.array([0.7, 1.3, 2.1])
WEIGHTS = np.array([0.5, 0.3, 0.2])
EMIN = 0.5
N = 8
TSHIFT = 3

# With relative errors of 1e-10 on the correlator, the fit is within
# 4e-11 of the exact matrix elements at N = 8.
REL_ERR = 1e-10
TOL = 1e-9

# Relative to the largest entry. Central differences agree with the
# analytic Jacobian to 5e-10.
TOL_JACOBIAN = 1e-8

# In units of the statistical error, on the data of resampled(). The
# fit stops when chi^2 changes by less than 1e-12 of itself; the
# central value is then 3e-7 from the minimum. scipy's numerical
# derivatives move the fit by 1e-7 (3-point) and 2e-6 (2-point).
TOL_MINIMUM = 1e-6
TOL_NUMERICAL = {"3-point": 1e-6, "2-point": 1e-5}

# With data of no weight, the error of <T_k> comes from the prior
# alone: for bootstrap, the standard deviation of the flat prior on
# (-1, 1); for jackknife, which linearises around the central value
# <T_k> = 0, the slope of erf(t/sqrt2) there. Statistical: with 1000
# samples the errors are within 2%.
PRIOR_ERROR = {"bootstrap": 1/np.sqrt(3), "jackknife": np.sqrt(2/np.pi)}
TOL_PRIOR_ERROR = 0.05


def exact_correlator():
    """Correlator at t = 0, ..., N."""
    t = np.arange(N+1)
    return np.exp(-np.outer(t, ENERGIES)) @ WEIGHTS


@pytest.fixture(scope="module")
def resampled():
    """Correlator with 10 resamples and errors of 1%; its covariance."""
    correlator = exact_correlator()
    rng = np.random.default_rng(1)
    data = correlator * (1 + 0.01*rng.normal(size=(11, N+1)))
    # Normalised: correlator[0] = 1 in every sample.
    data[:, 0] = 1
    return data, np.diag((0.01*correlator)**2)


def test_exact():
    correlator = exact_correlator()
    cov = np.diag((REL_ERR*correlator)**2)
    chebpol = ch.ChebyshevPolynomials(EMIN, np.inf, "exp")
    exact = chebpol.polynomial_list(N)(ENERGIES) @ WEIGHTS
    result = fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN)
    assert_allclose(result, exact, rtol=0, atol=TOL)


def test_samples(resampled):
    correlator, cov = resampled
    result = fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN)
    assert result.shape == (len(correlator), N+1)
    assert np.all(result[:, 0] == 1)

    # Each sample is fitted on its own: the central value alone gives
    # the same.
    central = fit.fit_cheb_matrix_elements(correlator[0], cov, Emin=EMIN)
    assert central.shape == (N+1,)
    assert_array_equal(central, result[0])


def test_times(resampled):
    correlator, cov = resampled
    result = fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN, seed=0)
    # N defaults to T-1.
    assert_array_equal(
        fit.fit_cheb_matrix_elements(correlator, cov, N=N, Emin=EMIN, seed=0),
        result,
    )

    # Times after N, and the covariance outside t = 1, ..., N, are not
    # used: nan there would show in the result.
    longer = np.hstack([correlator, np.full((len(correlator), 3), np.nan)])
    cov_longer = np.full((N+4, N+4), np.nan)
    cov_longer[1:N+1, 1:N+1] = cov[1:, 1:]
    assert_array_equal(
        fit.fit_cheb_matrix_elements(longer, cov_longer, N=N, Emin=EMIN, seed=0),
        result,
    )


def test_seed(resampled):
    correlator, cov = resampled
    result = fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN, seed=0)
    assert_array_equal(fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN, seed=0), result)

    # Other prior draws change the samples only: the prior of the
    # central value is centred at 0.
    other = fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN, seed=1)
    assert_array_equal(other[0], result[0])
    assert not np.allclose(other[1:], result[1:])

    # Without a seed, new draws at every call.
    first = fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN)
    second = fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN)
    assert_array_equal(first[0], second[0])
    assert not np.allclose(first[1:], second[1:])


def test_global_random_state(resampled):
    """The fit leaves numpy's global random state alone."""
    correlator, cov = resampled
    before = np.random.get_state()
    fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN)
    after = np.random.get_state()
    assert_array_equal(after[1], before[1])
    assert after[2:] == before[2:]


def test_seed_from_string():
    # The first 4 bytes of sha256("channel A"): the same in every
    # process and version of Python.
    assert fit.seed_from_string("channel A") == 0x84fcf05a
    assert fit.seed_from_string("channel B") != fit.seed_from_string("channel A")


def test_seed_string(resampled):
    """A string seed goes through seed_from_string."""
    correlator, cov = resampled
    result = fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN, seed="A")
    seed = fit.seed_from_string("A")
    assert_array_equal(fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN, seed=seed), result)


def error(x, resampling):
    """
    labc's error of the samples x[1:] around the central value x[0]:
    sqrt(f mean((x[1:] - x[0])^2)), f = 1 for bootstrap and n - 1 for
    jackknife with n samples.
    """
    num_bins = len(x) - 1
    prefactor = 1 if resampling == "bootstrap" else num_bins - 1
    return np.sqrt(prefactor*np.mean((x[1:] - x[0])**2, axis=0))


@pytest.mark.filterwarnings("ignore:jackknife is linear")
def test_draw_priors():
    num_bins, sigma = 40000, 2
    draws = {
        resampling: fit._draw_priors(
            num_bins,
            N,
            sigma=sigma,
            seed=0,
            resampling=resampling,
        )
        for resampling in ("bootstrap", "jackknife")
    }
    assert draws["bootstrap"].shape == draws["jackknife"].shape == (num_bins, N)
    # The same draws, narrower by sqrt(num_bins - 1) for jackknife,
    assert_allclose(draws["jackknife"]*np.sqrt(num_bins - 1), draws["bootstrap"], rtol=1e-14)
    # so that the error formula of either gives back sigma (statistical:
    # within 0.5% for 40000 draws).
    for resampling, centres in draws.items():
        samples = np.vstack([np.zeros(N), centres])
        assert_allclose(error(samples, resampling), sigma, rtol=0.02)


def random_resampled(num_bins=20, T=5):
    """Random (1+num_bins, T) data, rows of different scales."""
    rng = np.random.default_rng(2)
    return rng.normal(size=(1+num_bins, T))*np.arange(1, T+1)


@pytest.mark.parametrize("resampling", ["bootstrap", "jackknife"])
def test_covariance(resampling):
    data = random_resampled()
    cov = fit._covariance(data, resampling)
    num_bins = len(data) - 1
    prefactor = 1 if resampling == "bootstrap" else num_bins - 1
    by_hand = sum(np.outer(x - data[0], x - data[0]) for x in data[1:])*prefactor/num_bins
    assert cov.shape == (data.shape[1],)*2
    assert_allclose(cov, by_hand, rtol=0, atol=1e-14*np.abs(by_hand).max())
    # Its diagonal is labc's error squared.
    assert_allclose(np.diag(cov), error(data, resampling)**2, rtol=1e-14)


@pytest.mark.parametrize("resampling, stats_id", [("bootstrap", "Boot"), ("jackknife", "Jack")])
def test_covariance_labc(resampling, stats_id):
    labc_data = pytest.importorskip("labc.data")
    labc_stats = pytest.importorskip("labc.stats")
    data = random_resampled()
    datastats = labc_data.DataStats(data[0], data[1:], labc_stats.StatsType(stats_id))
    expected = datastats.cov
    result = fit._covariance(data, resampling)
    assert_allclose(result, expected, rtol=0, atol=1e-14*np.abs(expected).max())


def test_covariance_input():
    data = random_resampled()
    with pytest.raises(ValueError, match="shape"):
        fit._covariance(data[0])
    with pytest.raises(ValueError, match="shape"):
        fit._covariance(data[:1])
    with pytest.raises(ValueError, match="resampling"):
        fit._covariance(data, "jacknife")


@pytest.mark.filterwarnings("ignore:jackknife is linear")
@pytest.mark.parametrize("resampling", ["bootstrap", "jackknife"])
def test_cov_from_samples(resampled, resampling):
    """Without cov, the fit uses _covariance() of its samples."""
    correlator, _ = resampled
    cov = fit._covariance(correlator, resampling)
    expected = fit.fit_cheb_matrix_elements(
        correlator,
        cov,
        Emin=EMIN,
        seed=0,
        resampling=resampling,
    )
    result = fit.fit_cheb_matrix_elements(correlator, Emin=EMIN, seed=0, resampling=resampling)
    assert_array_equal(result, expected)


def test_cov_required(resampled):
    correlator, _ = resampled
    for no_samples in (correlator[0], correlator[:1]):
        with pytest.raises(ValueError, match="cov is required"):
            fit.fit_cheb_matrix_elements(no_samples, Emin=EMIN)


@pytest.mark.filterwarnings("error")
def test_resampling_input(resampled):
    correlator, cov = resampled
    # Without samples no draws, also for jackknife: no sqrt(-1), and no
    # warning, since jackknife changes nothing.
    central = fit.fit_cheb_matrix_elements(correlator[0], cov, Emin=EMIN)
    jackknife = fit.fit_cheb_matrix_elements(correlator[0], cov, Emin=EMIN, resampling="jackknife")
    assert_array_equal(jackknife, central)

    with pytest.raises(ValueError, match="resampling"):
        fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN, resampling="jacknife")


def test_normalisation(resampled):
    correlator, cov = resampled
    # Each row is normalised by its own C(0). Powers of 2 are exact in
    # floating point: the result does not change at all.
    data = correlator * 2.0**np.arange(len(correlator))[:, None]
    assert_array_equal(
        fit.fit_cheb_matrix_elements(data, cov, Emin=EMIN, seed=0),
        fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN, seed=0),
    )


def test_tshift():
    # Correlator at t = 0, ..., N + TSHIFT, not normalised.
    t = np.arange(N+1+TSHIFT)
    weights = 3.7*WEIGHTS
    correlator = np.exp(-np.outer(t, ENERGIES)) @ weights
    correlator_bar = correlator[TSHIFT:]/correlator[TSHIFT]
    cov = np.diag((REL_ERR*correlator_bar)**2)
    # rho_bar = rho exp(-omega t_s)/C(t_s)
    weights_bar = weights*np.exp(-ENERGIES*TSHIFT)/correlator[TSHIFT]
    chebpol = ch.ChebyshevPolynomials(EMIN, np.inf, "exp")
    exact = chebpol.polynomial_list(N)(ENERGIES) @ weights_bar

    result = fit.fit_cheb_matrix_elements(correlator, cov, tshift=TSHIFT, Emin=EMIN)
    assert result.shape == (N+1,)
    assert_allclose(result, exact, rtol=0, atol=TOL)
    assert_array_equal(result, fit.fit_cheb_matrix_elements(correlator_bar, cov, Emin=EMIN))


def test_tshift_samples():
    # Each row is shifted and normalised by its own C(t_s), as by hand;
    # the default cov is that of the samples of Cbar.
    t = np.arange(N+1+TSHIFT)
    correlator = np.exp(-np.outer(t, ENERGIES)) @ (3.7*WEIGHTS)
    rng = np.random.default_rng(1)
    data = correlator * (1 + 0.01*rng.normal(size=(11, N+1+TSHIFT)))
    data_bar = data[:, TSHIFT:]/data[:, TSHIFT:TSHIFT+1]
    assert_array_equal(
        fit.fit_cheb_matrix_elements(data, tshift=TSHIFT, Emin=EMIN, seed=0),
        fit.fit_cheb_matrix_elements(data_bar, Emin=EMIN, seed=0),
    )


def test_tshift_input(resampled):
    correlator, cov = resampled
    for tshift in (-1, N+1, 1.0):
        with pytest.raises(ValueError, match="tshift"):
            fit.fit_cheb_matrix_elements(correlator, cov, tshift=tshift, Emin=EMIN)
    # Zero or not finite at tshift: one sample is enough.
    for value in (0, np.nan, np.inf):
        data = correlator.copy()
        data[2, 1] = value
        with pytest.raises(ValueError, match="non-zero at tshift"):
            fit.fit_cheb_matrix_elements(data, tshift=1, Emin=EMIN)
    # A covariance of C rather than of Cbar, with tshift > 0.
    with pytest.raises(ValueError, match="cov must be the covariance of the normalised"):
        fit.fit_cheb_matrix_elements(correlator, cov, tshift=1, Emin=EMIN)


def test_jackknife_warning(resampled):
    correlator, cov = resampled
    with pytest.warns(UserWarning, match="bootstrap is preferred"):
        fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN, resampling="jackknife")


@pytest.mark.filterwarnings("ignore:jackknife is linear")
@pytest.mark.parametrize("resampling", PRIOR_ERROR)
def test_prior_error(resampling):
    # N = 2 to keep 1000 fits fast; the prior is the same for all k.
    correlator = exact_correlator()
    samples = np.tile(correlator, (1001, 1))
    no_weight = np.diag((1e6*correlator)**2)
    result = fit.fit_cheb_matrix_elements(
        samples,
        no_weight,
        N=2,
        Emin=EMIN,
        seed=0,
        resampling=resampling,
    )
    assert_allclose(result[0], [1, 0, 0], atol=1e-12)
    assert_allclose(error(result, resampling)[1:], PRIOR_ERROR[resampling], rtol=TOL_PRIOR_ERROR)


def central_differences(func, x, *args, h=1e-6):
    """Jacobian of func(x, *args) in x, column by column."""
    columns = [
        (func(x + h*step, *args) - func(x - h*step, *args))/(2*h)
        for step in np.eye(len(x))
    ]
    return np.column_stack(columns)


@pytest.mark.parametrize("sigma", [1, 2])
def test_erf_wrapper(sigma):
    """
    2 Phi(x/sigma) - 1, Phi the cumulative normal distribution, and its
    derivative, which acts on each entry of x alone.
    """
    x = np.linspace(-3*sigma, 3*sigma, 13)
    assert_allclose(fit.erf_wrapper(x, sigma), 2*norm.cdf(x/sigma) - 1, rtol=0, atol=1e-15)
    expected = central_differences(fit.erf_wrapper, x, sigma)
    atol = TOL_JACOBIAN*np.abs(expected).max()
    assert_allclose(np.diag(fit.erf_wrapper_derivative(x, sigma)), expected, rtol=0, atol=atol)


def chi2_minimum(correlator, cov, cheb_matrix_elements):
    """
    Central value at the minimum of chi^2, by Newton's method with the
    exact Hessian, from cheb_matrix_elements. Written out here, apart
    from the fit:
        chi^2 = |L^T (C erf(t/sqrt2) + c_0 - correlator)|^2 + |t|^2,
    with L L^T = cov^-1, c_0 and C the columns of the power matrix
    for T_0 and T_1, ..., T_N, and the prior centred at 0, width 1.
    """
    chebpol = ch.ChebyshevPolynomials(EMIN, np.inf, "exp")
    coeff = ch.ChebyshevPower(chebpol).coeff_matrix(N)
    L = np.linalg.cholesky(np.linalg.inv(cov[1:, 1:]))
    A = L.T @ coeff[1:, 1:]
    b = L.T @ (coeff[1:, 0] - correlator[1:])

    t = np.sqrt(2)*erfinv(cheb_matrix_elements[1:])
    for _ in range(20):
        # First and second derivative of erf(t/sqrt2).
        d1 = np.sqrt(2/np.pi)*np.exp(-t**2/2)
        d2 = -t*d1
        r = A @ erf(t/np.sqrt(2)) + b
        J = A*d1
        gradient = J.T @ r + t
        hessian = J.T @ J + np.diag((A.T @ r)*d2) + np.eye(N)
        t = t - np.linalg.solve(hessian, gradient)
    return np.append(1, erf(t/np.sqrt(2)))


def test_jacobian(resampled, monkeypatch):
    """The Jacobian the fit gives least_squares, for every sample."""
    correlator, cov = resampled
    problems = []
    least_squares = fit.least_squares

    def keep_problem(residual, guess, **kwargs):
        problems.append((residual, kwargs["jac"], kwargs["args"]))
        return least_squares(residual, guess, **kwargs)

    monkeypatch.setattr(fit, "least_squares", keep_problem)
    fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN)
    assert len(problems) == len(correlator)

    rng = np.random.default_rng(2)
    for residual, jacobian, args in problems:
        for tn in (np.zeros(N), rng.normal(size=N)):
            expected = central_differences(residual, tn, *args)
            atol = TOL_JACOBIAN*np.abs(expected).max()
            assert_allclose(jacobian(tn, *args), expected, rtol=0, atol=atol)


def test_minimum(resampled):
    correlator, cov = resampled
    result = fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN, seed=0)
    err = result[1:].std(axis=0)
    minimum = chi2_minimum(correlator[0], cov, result[0])
    assert np.all(np.abs(result[0] - minimum) <= TOL_MINIMUM*err)


@pytest.mark.parametrize("jac", TOL_NUMERICAL)
def test_numerical_jacobian(resampled, jac):
    """scipy's numerical derivatives, selected with jac."""
    correlator, cov = resampled
    result = fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN, seed=0)
    numerical = fit.fit_cheb_matrix_elements(correlator, cov, Emin=EMIN, seed=0, jac=jac)
    err = result[1:].std(axis=0)
    assert np.all(np.abs(numerical - result) <= TOL_NUMERICAL[jac]*err)
    # Equal only if jac were ignored.
    assert not np.array_equal(numerical, result)
