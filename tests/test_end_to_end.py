import numpy as np
import pytest
from numpy.testing import assert_array_less

from latspectral.kernels.delta import delta_smeared_gaussian
from latspectral.kernels.heaviside import heaviside_smeared_logistic
from latspectral.kernels.window import window_smeared_gaussian
from latspectral.polynomials import chebyshev as ch
from latspectral.reconstruction.chebyshev.fit import fit_cheb_matrix_elements
from latspectral.reconstruction.chebyshev.linsys import ChebyshevLinearSolver
from latspectral.reconstruction.chebyshev.observables import observable

# Spectral density sum_i w_i delta(omega - E_i), with sum_i w_i = 1 and
# every E_i above EMIN: the correlator sum_i w_i e^(-E_i t) is
# normalised, and |<T_k>| <= 1.
ENERGIES = np.array([0.7, 1.3, 2.1])
WEIGHTS = np.array([0.5, 0.3, 0.2])
EMIN = 0.5

# Orders N of the reconstruction. Even with exact data the matrix
# elements lose about a digit per order to rounding, 1e-9 at N = 12 and
# 1e-2 at N = 20: up to 12 the truncation of the kernel dominates.
ORDERS = range(2, 13, 2)

# Relative error of the data in the fit, as in test_fit.
REL_ERR = 1e-10

# The Chebyshev series of the kernels up to K_MAX: its last
# coefficients are below TOL_SERIES, and the rest of the series is
# negligible next to the bounds, 1e-5 or more.
K_MAX = 80
TOL_SERIES = 1e-11

# Kernel and its arguments: a step, a peak and a window, each smooth on
# the scale of the energies.
KERNELS = {
    "step": (heaviside_smeared_logistic, (0.3, 1.0)),
    "peak": (delta_smeared_gaussian, (0.3, 1.3)),
    "window": (window_smeared_gaussian, (0.2, (0.9, 1.6))),
}


def linear_solver(correlator):
    return ChebyshevLinearSolver(EMIN, np.inf).eval(correlator)


def fit(correlator):
    cov = np.diag((REL_ERR*correlator)**2)
    return fit_cheb_matrix_elements(correlator, cov, Emin=EMIN)


@pytest.mark.parametrize("method", [linear_solver, fit])
@pytest.mark.parametrize("name", KERNELS)
def test_convergence(name, method):
    """
    From the correlator at t = 0, ..., N to sum_i w_i K(E_i). The series
    truncated at N misses sum_{k>N} c_k <T_k>, at most sum_{k>N} |c_k|
    since |<T_k>| <= 1: the error stays below this bound, which falls
    with N.
    """
    kernel, args = KERNELS[name]
    chebpol = ch.ChebyshevPolynomials(EMIN, np.inf, "exp")
    approx = ch.ChebyshevApprox(chebpol, kernel, *args)
    coeff = approx.coeff(K_MAX)
    assert np.abs(coeff[-10:]).max() < TOL_SERIES

    exact = WEIGHTS @ kernel(ENERGIES, *args)
    errors = []
    bounds = []
    for N in ORDERS:
        correlator = WEIGHTS @ np.exp(-np.outer(ENERGIES, np.arange(N + 1)))
        result = observable(approx, method(correlator))
        errors.append(abs(result - exact))
        bounds.append(np.abs(coeff[N+1:]).sum())
    assert_array_less(errors, bounds)
    assert np.all(np.diff(bounds) < 0)
