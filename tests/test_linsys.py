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
def linear_solver():
    return linsys.ChebyshevLinearSolver(0.5, np.inf)


@pytest.fixture(scope="module")
def exact(linear_solver):
    """Correlator at t = 0, ..., N and matrix elements up to T_N."""
    t = np.arange(N+1)
    correlator = np.exp(-np.outer(t, ENERGIES)) @ WEIGHTS
    cheb_matrix_elements = linear_solver.chebpol.polynomial_list(N)(ENERGIES) @ WEIGHTS
    return correlator, cheb_matrix_elements


def test_eval(linear_solver, exact):
    correlator, cheb_matrix_elements = exact
    assert_allclose(linear_solver.eval(correlator), cheb_matrix_elements, rtol=0, atol=TOL)


def test_correlator_from_cheb_matrix_elements(linear_solver, exact):
    correlator, cheb_matrix_elements = exact
    assert_allclose(
        linear_solver.correlator_from_cheb_matrix_elements(cheb_matrix_elements),
        correlator,
        rtol=0,
        atol=TOL,
    )


def test_check_correlator(linear_solver, exact):
    correlator, cheb_matrix_elements = exact
    assert_allclose(linear_solver.check_correlator(correlator), 0, atol=TOL)
    # Only the matrix elements up to T_4 enter the first five times.
    assert_allclose(
        linear_solver.check_correlator(correlator[:5], cheb_matrix_elements),
        0,
        atol=TOL,
    )


def test_normalisation(linear_solver, exact):
    correlator, _ = exact
    with pytest.raises(ValueError, match="normalised"):
        linear_solver.eval(2*correlator)
    # One sample is enough.
    data = np.tile(correlator, (4, 1))
    data[2, 0] = 1 + 1e-15
    with pytest.raises(ValueError, match="normalised"):
        linear_solver.eval(data)


# With N+1 samples the matrix is square: a product over the wrong axis
# runs, but gives wrong results.
@pytest.mark.parametrize("num_samples", [4, N, 20])
def test_samples(linear_solver, exact, num_samples):
    correlator, _ = exact
    rng = np.random.default_rng(1)
    data = correlator * (1 + 0.01*rng.normal(size=(1+num_samples, N+1)))
    # Normalised: correlator[0] = 1 in every sample.
    data[:, 0] = 1
    cheb_matrix_elements = linear_solver.eval(data)

    for func, x in (
        (linear_solver.eval, data),
        (linear_solver.correlator_from_cheb_matrix_elements, cheb_matrix_elements),
    ):
        result = func(x)
        assert result.shape == x.shape
        rows = np.array([func(row) for row in x])
        assert_allclose(result, rows, rtol=0, atol=TOL_ROUNDING*np.abs(rows).max())

    result = linear_solver.check_correlator(data)
    assert result.shape == data.shape
    assert_allclose(result, 0, atol=TOL)
