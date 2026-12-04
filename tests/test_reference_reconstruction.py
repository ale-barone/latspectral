from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from latspectral.polynomials import chebyshev as ch
from latspectral.reconstruction.chebyshev import fit, linsys

# The linear system is ill conditioned, so the tolerance is relative to
# the largest entry.
TOL_LINSYS = 1e-9

# In units of the statistical error. The minimiser stops a few 1e-5
# errors away from the minimum, depending on rounding.
TOL_FIT = 1e-4

CHANNELS = ["A", "B"]


def to_datastats(x):
    labc_data = pytest.importorskip("labc.data")
    labc_stats = pytest.importorskip("labc.stats")
    num_bins = len(x) - 1
    stats_type = labc_stats.StatsType.Boot(
        num_config=num_bins,
        num_bins=num_bins,
    )
    return labc_data.DataStats(x[0], x[1:], stats_type)


def to_array(x):
    """DataStats as a (1+n, T) array; arrays unchanged."""
    if hasattr(x, "bins"):
        return np.vstack([x.mean, x.bins])
    return np.asarray(x)


def covariance(reference, corr, name):
    """
    labc's corr.cov, as labc users pass it. For arrays: the reference
    block for t = 1, ..., N and the identity elsewhere, which the fit
    must not use.
    """
    if hasattr(corr, "cov"):
        return corr.cov
    N = int(reference["N"])
    cov = np.eye(np.shape(corr)[-1])
    cov[1:N+1, 1:N+1] = reference[f"cov_{name}"]
    return cov


def observable(kernel_coeff, cheb_matrix_elements):
    return np.sum(kernel_coeff*to_array(cheb_matrix_elements), axis=-1, keepdims=True)


def assert_close_linsys(result, reference):
    atol = TOL_LINSYS * np.abs(reference).max()
    assert_allclose(result, reference, rtol=0, atol=atol)


def assert_close_fit(result, reference):
    err = reference[1:].std(axis=0)
    assert result.shape == reference.shape
    assert np.all(np.abs(result - reference) <= TOL_FIT*err)


@pytest.fixture(scope="module")
def corr(reference, data_format):
    return {name: data_format.data(reference[f"corr_{name}"]) for name in CHANNELS}


@pytest.fixture(scope="module")
def cheb_matrix_elements_fit(reference, data_format, corr):
    """
    The fit with the prior draws of the reference fit, which drew them
    for all channels at once: a stand-in for the generator returns
    them instead.
    """
    fit_cheb_matrix_elements = data_format.wrap(fit.fit_cheb_matrix_elements)
    out = {}
    for name in CHANNELS:
        draws = reference[f"prior_draws_{name}"]

        def stored_draws(size):
            assert size == draws.shape
            return draws

        generator = SimpleNamespace(normal=stored_draws)
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(np.random, "default_rng", lambda seed: generator)
            out[name] = fit_cheb_matrix_elements(
                corr[name],
                covariance(reference, corr[name], name),
                N=int(reference["N"]),
                Emin=float(reference["omega0"]),
            )
    return out


@pytest.fixture(scope="module", params=["array", "labc"])
def data_format(request):
    """
    Plain arrays, or labc's DataStats with the functions wrapped by
    labc's decorator, as labc users call them.
    """
    if request.param == "array":
        return SimpleNamespace(data=np.asarray, wrap=lambda func: func)
    labc_data = pytest.importorskip("labc.data")
    return SimpleNamespace(data=to_datastats, wrap=labc_data.dataStats_vectorized_args)


@pytest.fixture(scope="module")
def linear_solver(reference, data_format):
    linear_solver = linsys.ChebyshevLinearSolver(float(reference["omega0"]), np.inf)
    return SimpleNamespace(
        eval=data_format.wrap(linear_solver.eval),
        check_corr=data_format.wrap(linear_solver.check_corr),
    )


@pytest.fixture(scope="module")
def corr_linsys(reference, data_format):
    """Correlators up to t = N."""
    N = int(reference["N"])
    return {name: data_format.data(reference[f"corr_{name}"][:, :N+1]) for name in CHANNELS}


@pytest.fixture(scope="module")
def cheb_matrix_elements_linsys(linear_solver, corr_linsys):
    return {name: linear_solver.eval(corr_linsys[name]) for name in CHANNELS}


@pytest.fixture(scope="module")
def kernel_coeff(reference, kernel, kernel_args):
    chebpol = ch.ChebyshevPolynomials(float(reference["omega0"]), np.inf, "exp")
    coeff = ch.ChebyshevApprox(chebpol, kernel, *kernel_args).coeff(int(reference["N"]))
    coeff[0] = coeff[0]/2
    return coeff


@pytest.mark.parametrize("name", CHANNELS)
def test_linear_system(reference, corr_linsys, cheb_matrix_elements_linsys, name):
    assert type(cheb_matrix_elements_linsys[name]) is type(corr_linsys[name])
    assert_close_linsys(
        to_array(cheb_matrix_elements_linsys[name]),
        reference[f"Tn_linsys_{name}"],
    )


@pytest.mark.parametrize("name", CHANNELS)
def test_fit(reference, corr, cheb_matrix_elements_fit, name):
    assert type(cheb_matrix_elements_fit[name]) is type(corr[name])
    assert_close_fit(to_array(cheb_matrix_elements_fit[name]), reference[f"Tn_fit_{name}"])


@pytest.mark.parametrize("name", CHANNELS)
def test_corr_from_cheb_matrix_elements(reference, cheb_matrix_elements_fit, name):
    linear_solver = linsys.ChebyshevLinearSolver(float(reference["omega0"]), np.inf)
    result = linear_solver.corr_from_cheb_matrix_elements(
        to_array(cheb_matrix_elements_fit[name]),
    )
    assert_close_fit(result, reference[f"corr_from_Tn_{name}"])


@pytest.mark.parametrize("name", CHANNELS)
def test_observable_fit(reference, kernel_coeff, cheb_matrix_elements_fit, name):
    result = observable(kernel_coeff, cheb_matrix_elements_fit[name])
    assert_close_fit(result, reference[f"obs_fit_{name}"])


@pytest.mark.parametrize("name", CHANNELS)
def test_observable_linsys(reference, kernel_coeff, cheb_matrix_elements_linsys, name):
    result = observable(kernel_coeff, cheb_matrix_elements_linsys[name])
    assert_close_linsys(result, reference[f"obs_linsys_{name}"])


@pytest.mark.parametrize("name", CHANNELS)
def test_check_corr(linear_solver, corr_linsys, cheb_matrix_elements_linsys, name):
    data = corr_linsys[name]

    # The linear system is solved exactly: no difference from the data.
    for result in (
        linear_solver.check_corr(data),
        linear_solver.check_corr(data, cheb_matrix_elements_linsys[name]),
    ):
        assert_allclose(to_array(result), 0, atol=TOL_LINSYS)


@pytest.mark.parametrize("name", CHANNELS)
def test_check_corr_fit(reference, linear_solver, corr_linsys, name):
    result = linear_solver.check_corr(corr_linsys[name], reference[f"Tn_fit_{name}"])

    # The fit does not reproduce the data: (fit - data)/fit, up to 5e-3.
    # The reference fit was computed with an older power matrix, which
    # differs by up to 2e-13: that is the error of the difference.
    fit = reference[f"corr_from_Tn_{name}"]
    data = to_array(corr_linsys[name])
    assert type(result) is type(corr_linsys[name])
    assert_allclose(to_array(result), (fit - data)/fit, rtol=0, atol=1e-11)
