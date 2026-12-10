import numpy as np
import pytest
from numpy.testing import assert_array_equal, assert_array_less

from latspectral.kernels.delta import delta_smeared, delta_smeared_gaussian
from latspectral.polynomials import chebyshev as ch
from latspectral.reconstruction.chebyshev import ChebyshevReconstruction
from latspectral.reconstruction.chebyshev.fit import fit_cheb_matrix_elements
from latspectral.reconstruction.chebyshev.observables import observable

# Spectral density sum_i w_i delta(omega - E_i), every E_i above EMIN.
# sum_i w_i = 3.7: the correlator is not normalised.
ENERGIES = np.array([0.7, 1.3, 2.1])
WEIGHTS = 3.7*np.array([0.5, 0.3, 0.2])
EMIN = 0.5
TSHIFT = 2
N = 8

# Width and centre of the kernel, a peak smooth on the scale of the
# energies.
KERNEL_ARGS = (0.3, 1.3)

# As in test_end_to_end: orders N, relative error of the data, and the
# series of the kernel up to K_MAX, whose last coefficients are below
# TOL_SERIES. With the factor e^(omega t_s) the series converges more
# slowly: the bounds fall from 9 to 0.2 over the orders.
ORDERS = range(2, 13, 2)
REL_ERR = 1e-10
K_MAX = 80
TOL_SERIES = 1e-11


def correlator(T):
    """Correlator at t = 0, ..., T - 1."""
    return WEIGHTS @ np.exp(-np.outer(ENERGIES, np.arange(T)))


@pytest.fixture(scope="module")
def resampled():
    """Correlator at t = 0, ..., N + TSHIFT, with 10 resamples."""
    rng = np.random.default_rng(1)
    return correlator(N+1+TSHIFT) * (1 + 0.01*rng.normal(size=(11, N+1+TSHIFT)))


def test_convergence():
    """
    O = C(t_s) <K> converges to sum_i w_i K(E_i) as the order grows,
    N = T - 1 - t_s by default. The series truncated at N misses
    C(t_s) sum_{k>N} c_k <T_k>, at most C(t_s) sum_{k>N} |c_k| since
    |<T_k>| <= 1 for rho_bar.
    """
    exact = WEIGHTS @ delta_smeared_gaussian(ENERGIES, *KERNEL_ARGS)
    errors = []
    bounds = []
    for order in ORDERS:
        data = correlator(order+1+TSHIFT)
        data_bar = data[TSHIFT:]/data[TSHIFT]
        cov = np.diag((REL_ERR*data_bar)**2)
        reconstruction = ChebyshevReconstruction(data, cov, tshift=TSHIFT, Emin=EMIN)
        approx = reconstruction.approx(delta_smeared_gaussian, *KERNEL_ARGS)
        coeff = approx.coeff(K_MAX)
        assert np.abs(coeff[-10:]).max() < TOL_SERIES

        result = reconstruction.observable(approx)
        assert np.ndim(result) == 0
        errors.append(abs(result - exact))
        bounds.append(data[TSHIFT]*np.abs(coeff[order+1:]).sum())
    assert_array_less(errors, bounds)
    assert np.all(np.diff(bounds) < 0)


def test_by_hand(resampled):
    """The same as the fit, ChebyshevApprox and observable by hand."""
    data = resampled
    reconstruction = ChebyshevReconstruction(data, tshift=TSHIFT, Emin=EMIN, seed=0)
    cheb_matrix_elements = fit_cheb_matrix_elements(data, tshift=TSHIFT, Emin=EMIN, seed=0)
    assert_array_equal(reconstruction.cheb_matrix_elements, cheb_matrix_elements)
    assert_array_equal(reconstruction.norm, data[:, TSHIFT])
    assert (reconstruction.tshift, reconstruction.N, reconstruction.Emin) == (TSHIFT, N, EMIN)

    # Keyword arguments reach the kernel too.
    sigma, center = KERNEL_ARGS
    approx = reconstruction.approx(delta_smeared, sigma, center=center, smearing="gaussian")
    chebpol = ch.ChebyshevPolynomials(EMIN, np.inf, "exp")

    def kernel_shifted(omega):
        return np.exp(omega*TSHIFT)*delta_smeared_gaussian(omega, sigma, center)
    approx_by_hand = ch.ChebyshevApprox(chebpol, kernel_shifted)
    assert_array_equal(approx.coeff(N), approx_by_hand.coeff(N))

    result = reconstruction.observable(approx)
    assert result.shape == (len(data),)
    assert_array_equal(result, data[:, TSHIFT]*observable(approx_by_hand, cheb_matrix_elements))
    # Truncated at n: the first n+1 matrix elements only.
    for n in (0, 3, N):
        assert_array_equal(
            reconstruction.observable(approx, n),
            data[:, TSHIFT]*observable(approx_by_hand, cheb_matrix_elements[:, :n+1]),
        )


def test_reuse(resampled):
    """An approximation serves any reconstruction with its tshift and
    Emin, e.g. another channel, as if made there."""
    reconstruction = ChebyshevReconstruction(resampled, tshift=TSHIFT, Emin=EMIN, seed=0)
    # Another channel: the samples in reverse order.
    other = ChebyshevReconstruction(resampled[::-1], tshift=TSHIFT, Emin=EMIN, seed=1)
    approx = reconstruction.approx(delta_smeared_gaussian, *KERNEL_ARGS)
    reconstruction.observable(approx)
    assert_array_equal(
        other.observable(approx),
        other.observable(other.approx(delta_smeared_gaussian, *KERNEL_ARGS)),
    )


def test_input(resampled):
    data = resampled
    # tshift is checked by the fit, before C(t_s) is taken.
    with pytest.raises(ValueError, match="tshift"):
        ChebyshevReconstruction(data, tshift=N+1+TSHIFT, Emin=EMIN)

    reconstruction = ChebyshevReconstruction(data, tshift=TSHIFT, Emin=EMIN, seed=0)
    approx = reconstruction.approx(delta_smeared_gaussian, *KERNEL_ARGS)
    for n in (-1, N+1, 1.0):
        with pytest.raises(ValueError, match="n must be"):
            reconstruction.observable(approx, n)

    # Built by hand, even on the right interval: the factor
    # e^(omega t_s) cannot be checked.
    chebpol = ch.ChebyshevPolynomials(EMIN, np.inf, "exp")
    approx_by_hand = ch.ChebyshevApprox(chebpol, delta_smeared_gaussian, *KERNEL_ARGS)
    with pytest.raises(TypeError, match="approx must come from"):
        reconstruction.observable(approx_by_hand)

    # From a reconstruction with another tshift or Emin.
    for tshift, Emin in ((TSHIFT-1, EMIN), (0, EMIN), (TSHIFT, EMIN+0.1)):
        other = ChebyshevReconstruction(data, tshift=tshift, Emin=Emin, seed=0)
        approx_other = other.approx(delta_smeared_gaussian, *KERNEL_ARGS)
        with pytest.raises(ValueError, match="approx must have"):
            reconstruction.observable(approx_other)
