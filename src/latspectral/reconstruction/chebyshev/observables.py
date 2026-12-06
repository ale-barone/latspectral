import numpy as np

from latspectral.polynomials.chebyshev import ChebyshevApprox


# The kernel K(omega) ~ c_0/2 + sum_{k>=1} c_k T_k(omega) integrated
# over the spectral density of the normalised correlator, whose
# moments are the matrix elements <T_k>, <T_0> = 1:
#   c_0/2 + sum_{k>=1} c_k <T_k>.
# approx is the ChebyshevApprox of K on the interval of the matrix
# elements (Emin of the fit, a of the linear solver); its coeff gives
# c_0 without the factor 1/2. cheb_matrix_elements is (N+1,) or
# (1+n, N+1), k on the last axis; the result is a number or (1+n,).
# No np.asarray, so labc's DataStats works without a wrapper and stays
# a DataStats; the hints name arrays only.
def observable(approx: ChebyshevApprox, cheb_matrix_elements: np.ndarray) -> float | np.ndarray:
    # N from the last axis. DataStats has no shape; its len is the
    # number of <T_k>.
    if hasattr(cheb_matrix_elements, 'shape'):
        N = cheb_matrix_elements.shape[-1] - 1
    else:
        N = len(cheb_matrix_elements) - 1
    coeff = approx.coeff(N)
    return cheb_matrix_elements @ np.concatenate([[coeff[0]/2], coeff[1:]])
