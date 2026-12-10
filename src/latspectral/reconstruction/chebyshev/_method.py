r"""
The Chebyshev method in one object: from the correlator to observables.
"""
from collections.abc import Callable
from typing import Any

import numpy as np

from latspectral.polynomials.chebyshev import ChebyshevApprox, ChebyshevPolynomials
from latspectral.reconstruction.chebyshev.fit import fit_cheb_matrix_elements
from latspectral.reconstruction.chebyshev.observables import observable


class _ShiftedApprox(ChebyshevApprox):
    # Approximation of K(omega; t_s) = e^(omega t_s) K(omega) that keeps
    # t_s: observable refuses one made for another shift, which would
    # be off by e^(omega (t_s - t_s')) without any sign of it.

    def __init__(
        self,
        chebpol: ChebyshevPolynomials,
        tshift: int,
        func: Callable[..., float | np.ndarray],
        *func_args: Any,
        **func_kwargs: Any,
    ) -> None:
        def kernel(omega: float | np.ndarray) -> float | np.ndarray:
            return np.exp(omega*tshift)*func(omega, *func_args, **func_kwargs)
        super().__init__(chebpol, kernel)
        self.tshift = tshift


class ChebyshevReconstruction:
    r"""
    Observables from a correlator by the Chebyshev method.

    The correlator
    :math:`C(t) = \int d\omega\, \rho(\omega)\, e^{-\omega t}` is
    shifted by :math:`t_s` and normalised,
    :math:`\bar{C}(t) = C(t + t_s)/C(t_s)`, and the matrix elements
    :math:`\langle \tilde{T}_k \rangle` of
    :math:`\bar{\rho}(\omega) = \rho(\omega)\, e^{-\omega t_s}/C(t_s)`
    are fitted once, by :func:`fit_cheb_matrix_elements
    <.fit_cheb_matrix_elements>`. An observable is then

    .. math::

        O = \int d\omega\, \rho(\omega)\, K(\omega)
        = C(t_s) \int d\omega\, \bar{\rho}(\omega)\, K(\omega; t_s)
        \approx C(t_s) \left[ \frac{c_0}{2}
        + \sum_{k=1}^N c_k \langle \tilde{T}_k \rangle \right],

    with :math:`c_k` the Chebyshev coefficients of
    :math:`K(\omega; t_s) = e^{\omega t_s} K(\omega)`, from
    :meth:`approx`, and the sum from :meth:`observable`.

    Parameters
    ----------
    correlator : np.ndarray
        Correlator :math:`C(t)` at :math:`t = 0, 1, \dots, T - 1`, of
        shape ``(T,)``, or ``(1+n, T)`` with the central value in row 0
        and ``n`` bootstrap or jackknife samples below. It need not be
        normalised.
    cov : np.ndarray or None, optional
        Covariance of the normalised correlator :math:`\bar{C}`, of
        shape ``(T - tshift, T - tshift)``. ``None``, the default,
        computes it from the samples.
    tshift : int, optional
        The shift :math:`t_s`, a number of time slices in
        ``[0, T)``. Default 0.
    N : int, optional
        Highest degree fitted, at most ``T - 1 - tshift``. Default
        ``T - 1 - tshift``.
    Emin : float, optional
        Lower end :math:`E_\mathrm{min}` of the spectral density, in
        lattice units. Default 0.
    seed : int or str or None, optional
        Seed of the prior centres of the fit.
    resampling : {'bootstrap', 'jackknife'}, optional
        How the samples were made. Default ``'bootstrap'``.
    jac : str, optional
        Jacobian of the fit. Default ``'analytic'``.

    The last five are those of :func:`fit_cheb_matrix_elements
    <.fit_cheb_matrix_elements>`, which gives the details.

    Attributes
    ----------
    tshift : int
        The shift :math:`t_s`.
    N : int
        Highest degree fitted.
    Emin : float
        Lower end :math:`E_\mathrm{min}` of the spectral density.
    chebpol : ChebyshevPolynomials
        The polynomials :math:`\tilde{T}_k` on
        :math:`[E_\mathrm{min}, \infty)` with the map ``'exp'``.
    norm : float or np.ndarray
        :math:`C(t_s)`: a number for ``(T,)``, ``(1+n,)`` for
        ``(1+n, T)``.
    cheb_matrix_elements : np.ndarray
        :math:`\langle \tilde{T}_0 \rangle = 1, \dots,
        \langle \tilde{T}_N \rangle`, of shape ``(N+1,)`` or
        ``(1+n, N+1)``.

    Raises
    ------
    ValueError
        As :func:`fit_cheb_matrix_elements <.fit_cheb_matrix_elements>`.
    """

    def __init__(
        self,
        correlator: np.ndarray,
        cov: np.ndarray | None = None,
        *,
        tshift: int = 0,
        N: int | None = None,
        Emin: float = 0,
        seed: int | str | None = None,
        resampling: str = 'bootstrap',
        jac: str = 'analytic',
    ) -> None:
        # The fit checks tshift and the correlator first: C(t_s) is
        # taken only once both are valid.
        self.cheb_matrix_elements = fit_cheb_matrix_elements(
            correlator,
            cov,
            tshift=tshift,
            N=N,
            Emin=Emin,
            seed=seed,
            resampling=resampling,
            jac=jac,
        )
        self.norm = np.asarray(correlator, dtype=float)[..., tshift]
        self.tshift = tshift
        self.N = self.cheb_matrix_elements.shape[-1] - 1
        self.Emin = Emin
        self.chebpol = ChebyshevPolynomials(Emin, np.inf, 'exp')

    def approx(
        self,
        func: Callable[..., float | np.ndarray],
        *func_args: Any,
        **func_kwargs: Any,
    ) -> ChebyshevApprox:
        r"""
        Chebyshev approximation of a kernel, with the shift.

        The kernel to approximate is
        :math:`K(\omega; t_s) = e^{\omega t_s} K(\omega)`, which
        compensates the shift of the correlator.

        Parameters
        ----------
        func : callable
            The kernel :math:`K`, called as
            ``func(omega, *func_args, **func_kwargs)`` with one number
            ``omega`` at a time.
        *func_args
            Further arguments of ``func``.
        **func_kwargs
            Keyword arguments of ``func``.

        Returns
        -------
        ChebyshevApprox
            The approximation of :math:`K(\omega; t_s)` with the
            polynomials ``chebpol``, for :meth:`observable`. It keeps
            ``tshift``, which :meth:`observable` checks, and its
            coefficients: reused for several orders, or for another
            reconstruction with the same ``tshift`` and ``Emin``, it
            computes no integral twice.
        """
        return _ShiftedApprox(self.chebpol, self.tshift, func, *func_args, **func_kwargs)

    def observable(self, approx: ChebyshevApprox, n: int | None = None) -> float | np.ndarray:
        r"""
        Observable of a kernel, sample by sample.

        .. math::

            O \approx C(t_s) \left[ \frac{c_0}{2}
            + \sum_{k=1}^n c_k \langle \tilde{T}_k \rangle \right].

        Parameters
        ----------
        approx : ChebyshevApprox
            Approximation of :math:`K(\omega; t_s) = e^{\omega t_s}
            K(\omega)`, from :meth:`approx` of a reconstruction with
            the same ``tshift`` and ``Emin``, such as this one. One
            built by hand is refused, since the factor
            :math:`e^{\omega t_s}` cannot be checked: for it, use
            :func:`observable <.observables.observable>` times
            :math:`C(t_s)`, ``norm``.
        n : int, optional
            Order of the truncation, in ``[0, N]``. Default ``N``.

        Returns
        -------
        float or np.ndarray
            The observable :math:`O`: a number for a correlator of
            shape ``(T,)``, else one value per row of the correlator.

        Raises
        ------
        TypeError
            If ``approx`` does not come from :meth:`approx`.
        ValueError
            If ``approx`` has another ``tshift`` or ``Emin``, or ``n``
            is not an integer in ``[0, N]``.
        """
        if not isinstance(approx, _ShiftedApprox):
            raise TypeError(
                "approx must come from ChebyshevReconstruction.approx, which includes the "
                "factor e^(omega tshift)",
            )
        if (approx.tshift, approx.a) != (self.tshift, self.Emin):
            raise ValueError(
                f"approx must have tshift = {self.tshift} and Emin = {self.Emin}, "
                f"not {approx.tshift} and {approx.a}",
            )
        if n is None:
            n = self.N
        if not isinstance(n, (int, np.integer)) or not 0 <= n <= self.N:
            raise ValueError(f"n must be an integer in [0, {self.N}], not {n!r}")
        return self.norm*observable(approx, self.cheb_matrix_elements[..., :n+1])
