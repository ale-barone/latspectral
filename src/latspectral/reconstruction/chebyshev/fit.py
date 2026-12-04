import hashlib
import warnings

import numpy as np
from scipy.linalg import cholesky
from scipy.optimize import least_squares
from scipy.special import erf

from latspectral.polynomials import chebyshev as ch


# sha256 rather than hash(), which Python salts anew in every process.
def seed_from_string(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:4], "big")


def _draw_priors(num_bins, N, *, sigma, seed, resampling):
    # Centres of the priors of the samples, (num_bins, N). Their width
    # is such that the error formula of the resampling gives back
    # sigma: bootstrap takes the spread of the samples, jackknife
    # multiplies it by sqrt(num_bins - 1).
    if resampling not in ('bootstrap', 'jackknife'):
        raise ValueError(
            f"resampling must be 'bootstrap' or 'jackknife', not {resampling!r}",
        )
    if num_bins == 0:
        return np.empty((0, N))
    # The jackknife sees erf only near the central value: where the
    # prior dominates it gives sqrt(2/pi), not the 1/sqrt(3) of the
    # flat prior on (-1, 1).
    if resampling == 'jackknife':
        warnings.warn(
            "jackknife is linear error propagation and overestimates "
            "prior-dominated errors; bootstrap is preferred",
            stacklevel=3,
        )

    # Without a seed, new draws at every call. Channels fitted with the
    # same seed get the same draws, which correlates their samples; a
    # string, e.g. the name of the channel, gives each its own seed.
    if isinstance(seed, str):
        seed = seed_from_string(seed)
    rng = np.random.default_rng(seed)
    width = sigma if resampling == 'bootstrap' else sigma/np.sqrt(num_bins - 1)
    return rng.normal(scale=width, size=(num_bins, N))


def fit_cheb_matrix_elements(
    corr,
    cov,
    *,
    N=None,
    Emin=0,
    seed=None,
    resampling='bootstrap',
    jac='analytic',
):
    # (T,) or (1+n, T). t = 0 is 1 by normalisation and is not fitted.
    corr = np.asarray(corr)
    if N is None:
        N = corr.shape[-1] - 1
    corr_fit = np.atleast_2d(corr)[:, 1:N+1]

    # cov is (T, T), as labc's corr.cov: the block of t = 1, ..., N.
    cov = np.asarray(cov)[1:N+1, 1:N+1]
    cov_inv = np.linalg.inv(cov)
    cov_inv_sqrt = cholesky(cov_inv)

    num_bins = len(corr_fit) - 1

    # CHEB POLYNOMIALS
    chebpol = ch.ChebyshevPolynomials(Emin, np.inf, 'exp')
    chebpower = ch.ChebyshevPower(chebpol)

    coeff = chebpower.coeff_matrix(N)

    # FIT FUNC
    # corr(t) = sum_k coeff[t, k] <T_k>, k = 0, ..., N, from the power
    # matrix: e^(-omega t) = sum_k coeff[t, k] T_k(omega).
    # <T_0> = 1: its column of coeff is a constant term.
    def cheb_fit_func(cheb_matrix_elements):
        return np.dot(coeff[1:, 1:], cheb_matrix_elements) + coeff[1:, 0]

    # PRIOR
    sigma = 1
    prior_mean = np.zeros(N)
    prior_bins = _draw_priors(num_bins, N, sigma=sigma, seed=seed, resampling=resampling)

    def make_prior(mu):
        def prior(tn):
            return (mu-tn)/sigma
        return prior

    # WRAPPER
    def wrapper(x):
        return erf(x/(sigma*np.sqrt(2)))

    # d wrapper(tn)/d tn = sqrt(2/pi)/sigma exp(-tn^2/(2 sigma^2))
    def wrapper_derivative(x):
        return np.sqrt(2/np.pi)/sigma*np.exp(-x**2/(2*sigma**2))

    # FITTER
    guess = np.zeros(N)

    def eval_fit(data, prior):
        # least_squares minimises chi^2 = sum_i residual_i^2 over the N
        # parameters tn, with <T_k> = erf(tn_k/(sigma sqrt2)) so that
        # |<T_k>| <= 1. The 2N residuals are
        #   data, t = 1, ..., N:    U (corr(t) - data(t)),
        #   priors, k = 1, ..., N:  (mu_k - tn_k)/sigma,
        # with corr from cheb_fit_func and U = cov_inv_sqrt, the upper
        # Cholesky factor of cov^-1: U^T U = cov^-1, so the data add
        # (corr - data)^T cov^-1 (corr - data) to chi^2. The prior
        # centre mu is 0 for the central value, a Gaussian draw of
        # width sigma for each sample.
        def residual(tn):
            cheb_matrix_elements = wrapper(tn)
            fit_func = cheb_fit_func(cheb_matrix_elements)
            out = np.append(np.dot(cov_inv_sqrt, fit_func-data), prior(tn))
            return out

        # Jacobian, d residual_i / d tn_k, (2N, N):
        #   data rows:   U coeff[1:, 1:] diag(d wrapper(tn)/d tn),
        #   prior rows:  -1/sigma on the diagonal.
        # least_squares calls it with tn of shape (N,).
        def jacobian(tn):
            data_rows = np.dot(cov_inv_sqrt, coeff[1:, 1:]) * wrapper_derivative(tn)
            return np.vstack([data_rows, -np.eye(N)/sigma])

        # Other values of jac select scipy's numerical derivatives.
        fit = least_squares(
            residual,
            guess,
            jac=jacobian if jac == 'analytic' else jac,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        return wrapper(fit.x)

    # MEAN
    out_mean = eval_fit(corr_fit[0], make_prior(prior_mean))

    # BINS
    out_bins = np.zeros(shape=(num_bins, N))
    for idxb, bin in enumerate(corr_fit[1:]):
        prior = make_prior(prior_bins[idxb])
        out_bins[idxb] = eval_fit(bin, prior)

    # <T_0> = 1 in front: (1+n, N+1).
    out = np.vstack([out_mean, out_bins])
    out = np.hstack([np.ones((1+num_bins, 1)), out])

    return out if corr.ndim == 2 else out[0]
