import numpy as np

from latspectral.polynomials import chebyshev as ch


class ChebyshevLinearSolver:
    """Chebyshev approximation for CJJbar."""

    def __init__(self, a, b):
        self.chebpol = ch.ChebyshevPolynomials(a, b, 'exp')
        self.chebpower = ch.ChebyshevPower(self.chebpol)

    def eval(self, CJJbar):
        N = np.shape(CJJbar)[-1]-1
        # Inverse of chebpower.coeff_matrix(N), the matrix of the system
        coeff = self.chebpol.coeff_matrix(N)
        # Time is the last axis of CJJbar: hence the transpose.
        return CJJbar @ coeff.T

    def CJJbar_from_Tn(self, Tn):
        T = np.shape(Tn)[-1]
        coeff = self.chebpower.coeff_matrix(T-1)
        return Tn @ coeff.T

    def check_CJJbar(self, CJJbar, Tn=None):
        T = np.shape(CJJbar)[-1]
        if Tn is None:
            Tn = self.eval(CJJbar)

        # Times up to T-1 need T_k up to k = T-1 only.
        fit = self.CJJbar_from_Tn(np.asarray(Tn)[..., :T])
        # Relative difference as in labc's rel_diff
        return (fit - CJJbar)/fit
