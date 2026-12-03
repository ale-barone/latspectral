import numpy as np
from scipy.linalg import cholesky
from scipy.optimize import least_squares
from scipy.special import erf

from latspectral.polynomials import chebyshev as ch


def fit_cheb_matrix_elements(corr, cov, *, N=None, Emin=0, seed=0):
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
    # <T_0> = 1: its column of coeff is a constant term.
    def cheb_fit_func(cheb_matrix_elements):
        return np.dot(coeff[1:, 1:], cheb_matrix_elements) + coeff[1:, 0]

    # PRIOR
    sigma = 1
    prior_mean = np.zeros(N)
    np.random.seed(seed)
    prior_bins = np.random.normal(size=(num_bins, N))

    def make_prior(mu):
        def prior(tn):
            return (mu-tn)/sigma
        return prior

    # WRAPPER
    def wrapper(x):
        return erf(x/np.sqrt(2))

    # FITTER
    guess = np.zeros(N)

    def eval_fit(data, prior):
        def residual(tn):
            cheb_matrix_elements = wrapper(tn)
            fit_func = cheb_fit_func(cheb_matrix_elements)
            out = np.append(np.dot(cov_inv_sqrt, fit_func-data), prior(tn))
            return out

        fit = least_squares(residual, guess, ftol=1e-12, xtol=1e-12, gtol=1e-12)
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
