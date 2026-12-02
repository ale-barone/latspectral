import numpy as np
import pytest
from numpy.testing import assert_allclose

from latspectral.reconstruction.chebyshev import linsys

# Spectral density sum_i w_i delta(omega - E_i), with sum_i w_i = 1.
ENERGIES = np.array([0.7, 1.3, 2.1])
WEIGHTS = np.array([0.5, 0.3, 0.2])
N = 8

# The linear system is ill conditioned: at N = 8 the rounding of the
# correlator gives errors of about 2e-11 in the matrix elements.
TOL = 1e-9

# Relative to the largest entry. All samples at once and one at a time
# differ by the order of the sums only.
TOL_ROUNDING = 1e-12


@pytest.fixture(scope="module")
def solver():
    return linsys.ChebyshevLinearSolver(0.5, np.inf)


@pytest.fixture(scope="module")
def exact(solver):
    """Correlator at t = 0, ..., N and matrix elements up to T_N."""
    t = np.arange(N+1)
    corr = np.exp(-np.outer(t, ENERGIES)) @ WEIGHTS
    Tn = solver.chebpol.polynomial_list(N)(ENERGIES) @ WEIGHTS
    return corr, Tn


def test_eval(solver, exact):
    corr, Tn = exact
    assert_allclose(solver.eval(corr), Tn, rtol=0, atol=TOL)


def test_corr_from_Tn(solver, exact):
    corr, Tn = exact
    assert_allclose(solver.CJJbar_from_Tn(Tn), corr, rtol=0, atol=TOL)


def test_check_corr(solver, exact):
    corr, Tn = exact
    assert_allclose(solver.check_CJJbar(corr), 0, atol=TOL)
    # Only the matrix elements up to T_4 enter the first five times.
    assert_allclose(solver.check_CJJbar(corr[:5], Tn), 0, atol=TOL)


# With N+1 samples the matrix is square: a product over the wrong axis
# runs, but gives wrong results.
@pytest.mark.parametrize("num_samples", [4, N, 20])
def test_samples(solver, exact, num_samples):
    corr, _ = exact
    rng = np.random.default_rng(1)
    data = corr * (1 + 0.01*rng.normal(size=(1+num_samples, N+1)))
    Tn = solver.eval(data)

    for func, x in (solver.eval, data), (solver.CJJbar_from_Tn, Tn):
        result = func(x)
        assert result.shape == x.shape
        rows = np.array([func(row) for row in x])
        assert_allclose(result, rows, rtol=0, atol=TOL_ROUNDING*np.abs(rows).max())

    result = solver.check_CJJbar(data)
    assert result.shape == data.shape
    assert_allclose(result, 0, atol=TOL)
