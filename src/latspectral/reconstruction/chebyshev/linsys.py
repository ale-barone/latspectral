import numpy as np

from latspectral.polynomials import chebyshev as ch
from labc import data as dM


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
        if Tn is None:
            Tn = self.eval(CJJbar)
        
        CJJbar_fit = 0*CJJbar
        for t in range(T):
            coeff = self.ChebPower.coeff(t)
            aux = 0 
            for i in range(len(coeff)):
                aux += coeff[i]*Tn[i]
            CJJbar_fit[t] = aux
        return CJJbar_fit.rel_diff(CJJbar)
