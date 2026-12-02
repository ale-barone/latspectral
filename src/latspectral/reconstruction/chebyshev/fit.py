import numpy as np
from labc import data as dM
from scipy.linalg import block_diag, cholesky
from scipy.optimize import least_squares
from scipy.special import erf

from latspectral.polynomials import chebyshev as ch


def fit_cheb_matrix_elements(N: int, corr_dict: dict, omega0, seed=0):
    gammas_list = list(corr_dict.keys())
    num_gammas = len(gammas_list)
    corr_list = list(corr_dict.values())
    corr_list = [_corr[1:N+1] for _corr in corr_list]

    corr = dM.merge(corr_list)
    statsType = corr.statsType

    cov = statsType.cov_blocks_diag(*corr_list)
    cov_inv = np.linalg.inv(cov)
    cov_inv_sqrt = cholesky(cov_inv)

    num_bins = len(corr.bins)

    # CHEB POLYNOMIALS
    chebpol = ch.ChebyshevPolynomials(omega0, np.inf, 'exp')
    chebpower = ch.ChebyshevPower(chebpol)

    coeff = chebpower.coeff_matrix(N)
    coeff_tot = block_diag(*num_gammas*[coeff[1:, 1:]])
    Tn0_coeff_tot = np.tile(coeff[1:, 0], num_gammas)

    # FIT FUNC
    def cheb_fit_func(cheb_matrix_elements):
        return np.dot(coeff_tot, cheb_matrix_elements) + Tn0_coeff_tot

    # PRIOR
    sigma = 1
    prior_mean = np.zeros(N*num_gammas)
    np.random.seed(seed)
    prior_bins = np.random.normal(size=(num_bins, N*num_gammas))

    def make_prior(mu):
        def prior(tn):
            return (mu-tn)/sigma
        return prior

    # WRAPPER
    def wrapper(x):
        return erf(x/np.sqrt(2))

    # FITTER
    guess = np.zeros(N*num_gammas)

    def eval_fit(data, prior):
        def residual(tn):
            cheb_matrix_elements = wrapper(tn)
            fit_func = cheb_fit_func(cheb_matrix_elements)
            out = np.append(np.dot(cov_inv_sqrt, fit_func-data), prior(tn))
            return out

        fit = least_squares(residual, guess, ftol=1e-12, xtol=1e-12, gtol=1e-12)
        return wrapper(fit.x)

    # MEAN
    out_mean = eval_fit(corr.mean, make_prior(prior_mean))

    # BINS
    out_bins = np.zeros(shape=(num_bins, N*num_gammas))
    for idxb, bin in enumerate(corr.bins):
        prior = make_prior(prior_bins[idxb])
        out_bins[idxb] = eval_fit(bin, prior)

    out = dM.DataStats(out_mean, out_bins, statsType)
    one = dM.ones(1, statsType)
    out = {
        gammas: dM.merge([one, out[i*N:(i*N+N)]])
        for i, gammas in enumerate(gammas_list)
    }

    return out
