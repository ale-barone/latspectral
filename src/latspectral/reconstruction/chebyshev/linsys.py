from latspectral.polynomials import chebyshev as ch


class ChebyshevLinearSolver:
    """Chebyshev approximation for CJJbar."""

    def __init__(self, a, b):
        self.chebpol = ch.ChebyshevPolynomials(a, b, 'exp')
        self.chebpower = ch.ChebyshevPower(self.chebpol)

    def eval(self, CJJbar):
        N = len(CJJbar)-1
        # Inverse of chebpower.coeff_matrix(N), the matrix of the system
        coeff = self.chebpol.coeff_matrix(N)
        # Time is the last axis of CJJbar: hence the transpose.
        return CJJbar @ coeff.T

    def CJJbar_from_Tn(self, Tn):
        T = len(Tn)
        CJJbar_fit = 0.*Tn  # to be compatible with whatever type Tn is
        for t in range(T):
            coeff = self.chebpower.coeff(t)
            aux = 0
            for i in range(len(coeff)):
                aux += coeff[i]*Tn[i]
            CJJbar_fit[t] = aux
        return CJJbar_fit

    def check_CJJbar(self, CJJbar, Tn=None):
        T = len(CJJbar)
        if Tn is None:
            Tn = self.eval(CJJbar)

        CJJbar_fit = 0*CJJbar
        for t in range(T):
            coeff = self.chebpower.coeff(t)
            aux = 0
            for i in range(len(coeff)):
                aux += coeff[i]*Tn[i]
            CJJbar_fit[t] = aux
        return CJJbar_fit.rel_diff(CJJbar)
