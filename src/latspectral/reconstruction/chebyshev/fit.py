import numpy as np

from latspectral.polynomials import chebyshev as ch
from labc import data as dM
from scipy.linalg import cholesky
from scipy.optimize import least_squares
from scipy.special import erf
from scipy.linalg import block_diag


class ChebLinSys:
    """Chebyshev approximation for CJJbar."""
    
    def __init__(self, a, b):
        self.ChebPol = ch.ChebPol(a, b, 'exp')
        self.ChebPower = ch.ChebPower(self.ChebPol)     
        
    # linear system
    def eval(self, CJJbar):
        N = len(CJJbar)-1
        
        @dM.dataStats_args
        def linear_system_solver(Amat, Bvec):
            """Solves linear system Amat@x=Bvec and return x."""
            out = np.linalg.lstsq(Amat, Bvec, rcond=None)[0]
            return out

        Amatrix = self.ChebPower.coeff_matrix(N)
        Tn_list = linear_system_solver(Amatrix, CJJbar)
        return Tn_list
       
    def CJJbar_from_Tn(self, Tn):
        T = len(Tn) 
        CJJbar_fit = 0.*Tn # to be compatible with whatever type Tn is
        for t in range(T):
            coeff = self.ChebPower.coeff(t)
            aux = 0
            for i in range(len(coeff)):
                aux += coeff[i]*Tn[i]
            CJJbar_fit[t] = aux
        return CJJbar_fit

    def check_CJJbar(self, CJJbar, Tn=None):
        T = len(CJJbar)
        if Tn==None:
            Tn = self.eval(CJJbar)
        
        CJJbar_fit = 0*CJJbar
        for t in range(T):
            coeff = self.ChebPower.coeff(t)
            aux = 0 
            for i in range(len(coeff)):
                aux += coeff[i]*Tn[i]
            CJJbar_fit[t] = aux
        return CJJbar_fit.rel_diff(CJJbar)







# def make_priors(N, num_bins, num_gammas, seed=0):
#     np.random.seed(seed)
#     mu_bins = np.random.normal(size=(num_bins, N*num_gammas))
#     sigma = 1
#     def func_prior(p):
#         return (mu_bins-p)/sigma
#     return func_prior


def chebfit(N: int, CJJbar_dict: dict, omega0, seed=0):

    gammas_list = list(CJJbar_dict.keys())
    num_gammas = len(gammas_list)
    CJJbar_list = list(CJJbar_dict.values())
    CJJbar_list = [_CJJbar[1:N+1] for _CJJbar in CJJbar_list]

    CJJbar = dM.merge(CJJbar_list)
    statsType = CJJbar.statsType

    cov = statsType.cov_blocks_diag(*CJJbar_list)
    cov_inv = np.linalg.inv(cov)
    cov_inv_sqrt = cholesky(cov_inv)

    num_bins = len(CJJbar.bins)

    

    # CHEB POLYNOMIALS
    ChebPol = ch.ChebPol(omega0, np.inf, 'exp')
    ChebPower = ch.ChebPower(ChebPol)
    
    coeff = ChebPower.coeff_matrix(N)
    coeff_tot = block_diag(*num_gammas*[coeff[1:,1:]])
    # Tn0_coeff = coeff[1:,0]
    Tn0_coeff_tot = np.tile(coeff[1:,0], num_gammas)

    # FIT FUNC
    def cheb_fit_func(Tn):
        return np.dot(coeff_tot, Tn) + Tn0_coeff_tot
    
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
            Tn = wrapper(tn)
            fit_func = cheb_fit_func(Tn)
            out = np.append(np.dot(cov_inv_sqrt, fit_func-data), prior(tn))
            return out
    
        fit = least_squares(residual, guess, ftol=1e-12, xtol=1e-12, gtol=1e-12)
        return wrapper(fit.x)
    
    # MEAN
    out_mean = eval_fit(CJJbar.mean, make_prior(prior_mean))

    # BINS
    out_bins = np.zeros(shape=(num_bins, N*num_gammas))
    for idxb, bin in enumerate(CJJbar.bins):
        prior = make_prior(prior_bins[idxb])
        out_bins[idxb] = eval_fit(bin, prior)

    out = dM.DataStats(out_mean, out_bins, statsType)
    one = dM.ones(1, statsType)
    out = {
        gammas: dM.merge([one, out[i*N:(i*N+N)]])
        for i, gammas in enumerate(gammas_list)
    }

    return out
