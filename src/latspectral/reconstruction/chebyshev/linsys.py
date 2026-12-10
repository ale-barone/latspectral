r"""
Chebyshev matrix elements of a correlator from a linear system.

The matrix elements are solved for exactly, one per time, with no
bound imposed on them.
"""
import numpy as np

from latspectral.polynomials import chebyshev as ch
from latspectral.reconstruction.chebyshev.fit import _normalise


class ChebyshevLinearSolver:
    r"""
    Chebyshev matrix elements of a correlator, by a linear solve.

    For the correlator
    :math:`C(t) = \int d\omega\, \rho(\omega)\, e^{-\omega t}`, shifted
    by :math:`t_s` and normalised,
    :math:`\bar{C}(t) = C(t + t_s)/C(t_s)
    = \int d\omega\, \bar{\rho}(\omega)\, e^{-\omega t}` with
    :math:`\bar{\rho}(\omega) = \rho(\omega)\, e^{-\omega t_s}/C(t_s)`,
    and the Chebyshev polynomials
    :math:`\tilde{T}_k(\omega) = \sum_{t=0}^k \tilde{t}_t^{(k)}
    e^{-\omega t}` on :math:`[a, b]` with the map ``'exp'``,

    .. math::

        \langle \tilde{T}_k \rangle
        = \int d\omega\, \bar{\rho}(\omega)\, \tilde{T}_k(\omega)
        = \sum_{t=0}^k \tilde{t}_t^{(k)} \bar{C}(t).

    Unlike :func:`fit_cheb_matrix_elements <.fit_cheb_matrix_elements>`,
    it imposes no bound: with noisy data
    :math:`|\langle \tilde{T}_k \rangle|` can exceed 1.

    Parameters
    ----------
    a, b : float
        Ends of the interval of the spectral density, in lattice units,
        with ``b > a``. ``b`` may be ``np.inf``.

    Attributes
    ----------
    chebpol : ChebyshevPolynomials
        The polynomials :math:`\tilde{T}_k` on :math:`[a, b]`.
    chebpower : ChebyshevPower
        The powers :math:`e^{-\omega t}` in terms of them.

    Raises
    ------
    ValueError
        If not ``b > a``.
    """

    def __init__(self, a: float, b: float) -> None:
        self.chebpol = ch.ChebyshevPolynomials(a, b, 'exp')
        self.chebpower = ch.ChebyshevPower(self.chebpol)

    def eval(self, correlator: np.ndarray, *, tshift: int = 0) -> np.ndarray:
        r"""
        Chebyshev matrix elements of a correlator.

        Parameters
        ----------
        correlator : np.ndarray
            Correlator :math:`C(t)` at :math:`t = 0, 1, \dots, T - 1`,
            of shape ``(T,)``, or ``(1+n, T)`` with the central value
            in row 0 and ``n`` samples below. It need not be
            normalised: each row is shifted and normalised by its own
            :math:`C(t_s)`.
        tshift : int, optional
            The shift :math:`t_s = 2t_0`, a number of time slices in
            ``[0, T)``. Default 0, for :math:`\bar{C}(t) = C(t)/C(0)`.

        Returns
        -------
        np.ndarray
            :math:`\langle \tilde{T}_0 \rangle = 1, \dots,
            \langle \tilde{T}_{T-1-t_s} \rangle`, of shape
            ``(T - tshift,)`` or ``(1+n, T - tshift)``.

        Raises
        ------
        ValueError
            If ``tshift`` is not an integer in ``[0, T)``,
            ``correlator`` is zero or not finite at ``tshift`` in a
            row, or the coefficients :math:`\tilde{t}_t^{(k)}` overflow
            (for ``T`` of a few hundred).
        """
        # As in the fit, <T_0> = 1, which matches Cbar(0) = 1.
        correlator = _normalise(correlator, tshift)
        N = np.shape(correlator)[-1]-1
        # Inverse of chebpower.coeff_matrix(N), the matrix of the system
        coeff = self.chebpol.coeff_matrix(N)
        # Time is the last axis of correlator: hence the transpose.
        return correlator @ coeff.T

    def correlator_from_cheb_matrix_elements(self, cheb_matrix_elements: np.ndarray) -> np.ndarray:
        r"""
        Correlator from the Chebyshev matrix elements.

        The inverse of :meth:`eval`: with :math:`e^{-\omega t} =
        \sum_k a_k^{(t)} \tilde{T}_k(\omega)`
        (:meth:`ChebyshevPower.coeff_matrix
        <latspectral.polynomials.chebyshev.ChebyshevPower.coeff_matrix>`),

        .. math::

            \bar{C}(t) = \sum_{k=0}^t a_k^{(t)}
            \langle \tilde{T}_k \rangle.

        Parameters
        ----------
        cheb_matrix_elements : np.ndarray
            :math:`\langle \tilde{T}_0 \rangle, \dots,
            \langle \tilde{T}_{T-1} \rangle`, of shape ``(T,)`` or
            ``(1+n, T)``.

        Returns
        -------
        np.ndarray
            The normalised correlator :math:`\bar{C}(t)` at
            :math:`t = 0, \dots, T - 1`, of the shape of
            ``cheb_matrix_elements``.

        Raises
        ------
        ValueError
            If the coefficients :math:`a_k^{(t)}` overflow (for ``T`` of
            several hundred).
        """
        T = np.shape(cheb_matrix_elements)[-1]
        coeff = self.chebpower.coeff_matrix(T-1)
        return cheb_matrix_elements @ coeff.T

    def check_correlator(
        self,
        correlator: np.ndarray,
        cheb_matrix_elements: np.ndarray | None = None,
        *,
        tshift: int = 0,
    ) -> np.ndarray:
        r"""
        Relative difference between a correlator and its reconstruction.

        .. math::

            \frac{\bar{C}'(t) - \bar{C}(t)}{\bar{C}'(t)},

        with :math:`\bar{C}'` from
        :meth:`correlator_from_cheb_matrix_elements`, as labc's
        ``rel_diff``.

        Parameters
        ----------
        correlator : np.ndarray
            Correlator :math:`C(t)`, of shape ``(T,)`` or ``(1+n, T)``.
            It need not be normalised, as in :meth:`eval`.
        cheb_matrix_elements : np.ndarray, optional
            At least ``T - tshift`` matrix elements, of which the first
            ``T - tshift`` are used, e.g. from a fit with the same
            ``tshift``. Default ``self.eval(correlator,
            tshift=tshift)``, which checks the linear solve itself.
        tshift : int, optional
            The shift :math:`t_s`, as in :meth:`eval`. Default 0.

        Returns
        -------
        np.ndarray
            The relative difference, of shape ``(T - tshift,)`` or
            ``(1+n, T - tshift)``.

        Raises
        ------
        ValueError
            As :meth:`eval`.
        """
        correlator = _normalise(correlator, tshift)
        T = np.shape(correlator)[-1]
        if cheb_matrix_elements is None:
            cheb_matrix_elements = self.eval(correlator)

        # Times up to T-1 need T_k up to k = T-1 only.
        fit = self.correlator_from_cheb_matrix_elements(
            np.asarray(cheb_matrix_elements)[..., :T],
        )
        # Relative difference as in labc's rel_diff
        return (fit - correlator)/fit
