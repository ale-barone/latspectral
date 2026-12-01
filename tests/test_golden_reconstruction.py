import numpy as np
import pytest
from numpy.testing import assert_allclose

from latspectral.polynomials import chebyshev as ch

labc_data = pytest.importorskip("labc.data")
labc_stats = pytest.importorskip("labc.stats")

from latspectral.reconstruction.chebyshev import fit, linsys  # noqa: E402

# The linear system is ill conditioned, so the tolerance is relative to
# the largest entry.
TOL_LINSYS = 1e-9

# In units of the statistical error. The minimiser stops a few 1e-5
# errors away from the minimum, depending on rounding.
TOL_FIT = 1e-4

CHANNELS = ["A", "B"]


def to_data_stats(x):
    num_bins = len(x) - 1
    stats_type = labc_stats.StatsType.Boot(
        num_config=num_bins,
        num_bins=num_bins,
    )
    return labc_data.DataStats(x[0], x[1:], stats_type)


def stack(x):
    return np.concatenate([
        np.reshape(x.mean, (1, -1)),
        np.reshape(x.bins, (len(x.bins), -1)),
    ])


def assert_golden_linsys(result, reference):
    atol = TOL_LINSYS * np.abs(reference).max()
    assert_allclose(result, reference, rtol=0, atol=atol)


def assert_golden_fit(result, reference):
    err = reference[1:].std(axis=0)
    assert result.shape == reference.shape
    assert np.all(np.abs(result - reference) <= TOL_FIT*err)


@pytest.fixture(scope="module")
def corr(golden):
    return {name: to_data_stats(golden[f"corr_{name}"]) for name in CHANNELS}


@pytest.fixture(scope="module")
def Tn_fit(golden, corr):
    return fit.fit_matrix_elements(int(golden["N"]), corr, float(golden["omega0"]), seed=0)


@pytest.fixture(scope="module")
def Tn_linsys(golden, corr):
    cheb = linsys.ChebyshevLinearSolver(float(golden["omega0"]), np.inf)
    N = int(golden["N"])
    return {name: cheb.eval(corr[name][:N+1]) for name in CHANNELS}


@pytest.fixture(scope="module")
def kernel_coeff(golden, kernel, kernel_args):
    chebpol = ch.ChebyshevPolynomials(float(golden["omega0"]), np.inf, "exp")
    coeff = ch.ChebyshevApprox(chebpol, kernel, *kernel_args).coeff(int(golden["N"]))
    coeff[0] = coeff[0]/2
    return coeff


@pytest.mark.parametrize("name", CHANNELS)
def test_linear_system(golden, Tn_linsys, name):
    assert_golden_linsys(stack(Tn_linsys[name]), golden[f"Tn_linsys_{name}"])


@pytest.mark.parametrize("name", CHANNELS)
def test_fit(golden, Tn_fit, name):
    assert_golden_fit(stack(Tn_fit[name]), golden[f"Tn_fit_{name}"])


@pytest.mark.parametrize("name", CHANNELS)
def test_corr_from_Tn(golden, Tn_fit, name):
    cheb = linsys.ChebyshevLinearSolver(float(golden["omega0"]), np.inf)
    result = cheb.CJJbar_from_Tn(Tn_fit[name])
    assert_golden_fit(stack(result), golden[f"corr_from_Tn_{name}"])


@pytest.mark.parametrize("name", CHANNELS)
def test_observable(golden, kernel_coeff, Tn_fit, Tn_linsys, name):
    obs_fit = np.sum(kernel_coeff*Tn_fit[name])
    obs_linsys = np.sum(kernel_coeff*Tn_linsys[name])

    assert_golden_fit(stack(obs_fit), golden[f"obs_fit_{name}"])
    assert_golden_linsys(stack(obs_linsys), golden[f"obs_linsys_{name}"])


@pytest.mark.parametrize("name", CHANNELS)
def test_check_corr(golden, corr, Tn_linsys, name):
    cheb = linsys.ChebyshevLinearSolver(float(golden["omega0"]), np.inf)
    data = corr[name][:int(golden["N"])+1]

    # The linear system is solved exactly: no difference from the data.
    for result in cheb.check_CJJbar(data), cheb.check_CJJbar(data, Tn_linsys[name]):
        assert_allclose(stack(result), 0, atol=TOL_LINSYS)
