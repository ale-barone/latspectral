r"""
Chebyshev matrix elements of a correlator from a linear system.

The matrix elements are solved for exactly, one per time, with no
bound imposed on them.
"""
import numpy as np

from latspectral.polynomials import chebyshev as ch


class ChebyshevLinearSolver:
    r"""
    Chebyshev matrix elements of a correlator, by a linear solve.

    For a normalised correlator
    :math:`C(t) = \int d\omega\, \rho(\omega)\, e^{-\omega t}`,
    :math:`C(0) = 1`, and the Chebyshev polynomials
    :math:`\tilde{T}_k(\omega) = \sum_{t=0}^k \tilde{t}_t^{(k)}
    e^{-\omega t}` on :math:`[a, b]` with the map ``'exp'``,

    .. math::

        \langle \tilde{T}_k \rangle
        = \int d\omega\, \rho(\omega)\, \tilde{T}_k(\omega)
        = \sum_{t=0}^k \tilde{t}_t^{(k)} C(t).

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

    def eval(self, corr: np.ndarray) -> np.ndarray:
        r"""
        Chebyshev matrix elements of corr.

        Parameters
        ----------
        corr : np.ndarray
            Correlator at :math:`t = 0, 1, \dots, T - 1`, of shape
            ``(T,)``, or ``(1+n, T)`` with the central value in row 0
            and ``n`` samples below. Normalised: ``corr[..., 0] == 1``
            in every row.

        Returns
        -------
        np.ndarray
            :math:`\langle \tilde{T}_0 \rangle = 1, \dots,
            \langle \tilde{T}_{T-1} \rangle`, of the shape of
            ``corr``.

        Raises
        ------
        ValueError
            If ``corr`` is not normalised, or the coefficients
            :math:`\tilde{t}_t^{(k)}` overflow (for ``T`` of a few
            hundred).
        """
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
        r"""
        Correlator from the Chebyshev matrix elements.

        The inverse of :meth:`eval`: with :math:`e^{-\omega t} =
        \sum_k a_k^{(t)} \tilde{T}_k(\omega)`
        (:meth:`ChebyshevPower.coeff_matrix
        <latspectral.polynomials.chebyshev.ChebyshevPower.coeff_matrix>`),

        .. math::

            C(t) = \sum_{k=0}^t a_k^{(t)} \langle \tilde{T}_k \rangle.

        Parameters
        ----------
        cheb_matrix_elements : np.ndarray
            :math:`\langle \tilde{T}_0 \rangle, \dots,
            \langle \tilde{T}_{T-1} \rangle`, of shape ``(T,)`` or
            ``(1+n, T)``.

        Returns
        -------
        np.ndarray
            :math:`C(t)` at :math:`t = 0, \dots, T - 1`, of the shape
            of ``cheb_matrix_elements``.

        Raises
        ------
        ValueError
            If the coefficients :math:`a_k^{(t)}` overflow (for ``T`` of
            several hundred).
        """
        T = np.shape(cheb_matrix_elements)[-1]
        coeff = self.chebpower.coeff_matrix(T-1)
        return cheb_matrix_elements @ coeff.T

    def check_corr(
        self,
        corr: np.ndarray,
        cheb_matrix_elements: np.ndarray | None = None,
    ) -> np.ndarray:
        r"""
        Relative difference between a correlator and its reconstruction.

        .. math::

            \frac{C'(t) - C(t)}{C'(t)},

        with :math:`C'` from :meth:`corr_from_cheb_matrix_elements`, as
        labc's ``rel_diff``.

        Parameters
        ----------
        corr : np.ndarray
            Correlator :math:`C(t)`, of shape ``(T,)`` or ``(1+n, T)``.
        cheb_matrix_elements : np.ndarray, optional
            At least :math:`T` matrix elements, of which the first
            :math:`T` are used, e.g. from a fit. Default
            ``self.eval(corr)``, which checks the linear solve itself.

        Returns
        -------
        np.ndarray
            The relative difference, of the shape of ``corr``.
        """
        T = np.shape(corr)[-1]
        if cheb_matrix_elements is None:
            cheb_matrix_elements = self.eval(corr)

        # Times up to T-1 need T_k up to k = T-1 only.
        fit = self.corr_from_cheb_matrix_elements(
            np.asarray(cheb_matrix_elements)[..., :T],
        )
        # Relative difference as in labc's rel_diff
        return (fit - corr)/fit
