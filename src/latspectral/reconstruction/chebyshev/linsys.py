import numpy as np

from latspectral.polynomials import chebyshev as ch


class ChebyshevLinearSolver:
    """Chebyshev approximation for corr."""

    def __init__(self, a: float, b: float) -> None:
        self.chebpol = ch.ChebyshevPolynomials(a, b, 'exp')
        self.chebpower = ch.ChebyshevPower(self.chebpol)

    def eval(self, corr: np.ndarray) -> np.ndarray:
        # As in the fit, <T_0> = 1. The solver is linear: a correlator
        # not normalised would give all <T_k> times corr[0].
        if not np.all(np.asarray(corr)[..., 0] == 1):
            raise ValueError("corr must be normalised: corr[..., 0] == 1 in every sample.")
        N = np.shape(corr)[-1]-1
        # Inverse of chebpower.coeff_matrix(N), the matrix of the system
        coeff = self.chebpol.coeff_matrix(N)
        # Time is the last axis of corr: hence the transpose.
        return corr @ coeff.T

    def corr_from_cheb_matrix_elements(self, cheb_matrix_elements: np.ndarray) -> np.ndarray:
        T = np.shape(cheb_matrix_elements)[-1]
        coeff = self.chebpower.coeff_matrix(T-1)
        return cheb_matrix_elements @ coeff.T

    def check_corr(
        self,
        corr: np.ndarray,
        cheb_matrix_elements: np.ndarray | None = None,
    ) -> np.ndarray:
        T = np.shape(corr)[-1]
        if cheb_matrix_elements is None:
            cheb_matrix_elements = self.eval(corr)

        # Times up to T-1 need T_k up to k = T-1 only.
        fit = self.corr_from_cheb_matrix_elements(
            np.asarray(cheb_matrix_elements)[..., :T],
        )
        # Relative difference as in labc's rel_diff
        return (fit - corr)/fit
