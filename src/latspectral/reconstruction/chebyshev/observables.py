r"""
Observables from the Chebyshev matrix elements.
"""
import numpy as np

from latspectral.polynomials.chebyshev import ChebyshevApprox


def observable(approx: ChebyshevApprox, cheb_matrix_elements: np.ndarray) -> float | np.ndarray:
    r"""
    Kernel integrated over the spectral density.

    The kernel :math:`K(\omega) \approx c_0/2 + \sum_{k \geq 1} c_k
    \tilde{T}_k(\omega)` integrated over the spectral density
    :math:`\bar{\rho}(\omega) = \rho(\omega)\, e^{-\omega t_s}/C(t_s)`
    of the shifted and normalised correlator
    :math:`\bar{C}(t) = C(t + t_s)/C(t_s)`, whose moments are the
    matrix elements :math:`\langle \tilde{T}_k \rangle`,
    :math:`\langle \tilde{T}_0 \rangle = 1`:

    .. math::

        \int d\omega\, \bar{\rho}(\omega)\, K(\omega) \approx
        \frac{c_0}{2} + \sum_{k=1}^N c_k \langle \tilde{T}_k \rangle.

    For the observable :math:`\int d\omega\, \rho(\omega)\, K(\omega)`
    itself, approximate :math:`K(\omega; t_s) = e^{\omega t_s}
    K(\omega)` and multiply the result by :math:`C(t_s)`, as
    :class:`~latspectral.reconstruction.chebyshev.ChebyshevReconstruction`
    does.

    Parameters
    ----------
    approx : ChebyshevApprox
        Chebyshev approximation of :math:`K` on the interval of the
        matrix elements: :math:`[E_\mathrm{min}, \infty)` of the fit,
        :math:`[a, b]` of the linear solver, with the map ``'exp'``.
        Its :meth:`~.ChebyshevApprox.coeff` gives :math:`c_0` without
        the factor 1/2, which is applied here.
    cheb_matrix_elements : np.ndarray
        :math:`\langle \tilde{T}_0 \rangle, \dots, \langle
        \tilde{T}_N \rangle`, of shape ``(N+1,)`` or ``(1+n, N+1)``,
        :math:`k` on the last axis; :math:`N` follows from it. labc's
        ``DataStats`` works too.

    Returns
    -------
    float or np.ndarray
        The observable: a number for ``(N+1,)``, ``(1+n,)`` for
        ``(1+n, N+1)``, a ``DataStats`` for a ``DataStats``.

    Notes
    -----
    If :math:`|\langle \tilde{T}_k \rangle| \leq 1` for every
    :math:`k`, as for a non-negative spectral density with no weight
    below the interval, the truncation at :math:`N` changes the
    observable by at most :math:`\sum_{k > N} |c_k|`.
    """
    # No np.asarray, so labc's DataStats works without a wrapper and
    # stays a DataStats; the hints name arrays only.
    # N from the last axis. DataStats has no shape; its len is the
    # number of <T_k>.
    if hasattr(cheb_matrix_elements, 'shape'):
        N = cheb_matrix_elements.shape[-1] - 1
    else:
        N = len(cheb_matrix_elements) - 1
    coeff = approx.coeff(N)
    return cheb_matrix_elements @ np.concatenate([[coeff[0]/2], coeff[1:]])
