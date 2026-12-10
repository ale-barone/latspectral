r"""
Fit of the Chebyshev matrix elements to a correlator.

The matrix elements :math:`\langle \tilde{T}_k \rangle` are fitted to
the correlator with the bound
:math:`|\langle \tilde{T}_k \rangle| \leq 1` built in: each is
:func:`erf_wrapper` of a parameter with a Gaussian prior, which makes
the prior on :math:`\langle \tilde{T}_k \rangle` flat on
:math:`(-1, 1)`.
"""
import hashlib
import warnings

import numpy as np
from scipy.linalg import cholesky
from scipy.optimize import least_squares
from scipy.special import erf

from latspectral.polynomials import chebyshev as ch


def seed_from_string(s: str) -> int:
    """
    Seed for a random generator from a string.

    Parameters
    ----------
    s : str
        Any string, e.g. the name of a channel.

    Returns
    -------
    int
        The first 4 bytes of the SHA-256 hash of ``s``, an integer in
        :math:`[0, 2^{32})`: the same in every process.
    """
    # sha256 rather than hash(), which Python salts anew in every
    # process.
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:4], "big")


def _check_resampling(resampling: str) -> None:
    if resampling not in ('bootstrap', 'jackknife'):
        raise ValueError(
            f"resampling must be 'bootstrap' or 'jackknife', not {resampling!r}",
        )


def _draw_priors(
    num_bins: int,
    N: int,
    *,
    sigma: float,
    seed: int | str | None,
    resampling: str,
) -> np.ndarray:
    # Centres of the priors of the samples, (num_bins, N), with a width
    # such that the error formula of the resampling gives back sigma.
    # Bootstrap samples spread as much as the error. Jackknife samples
    # are leave-one-out averages, sqrt(num_bins - 1) closer to the
    # central value than the error, and the jackknife error multiplies
    # their spread by sqrt(num_bins - 1): their prior centres are drawn
    # with width sigma/sqrt(num_bins - 1).
    _check_resampling(resampling)
    if num_bins == 0:
        return np.empty((0, N))
    # The jackknife sees erf only near the central value: where the
    # prior dominates it gives sqrt(2/pi), not the 1/sqrt(3) of the
    # flat prior on (-1, 1).
    if resampling == 'jackknife':
        warnings.warn(
            "jackknife is linear error propagation and overestimates "
            "prior-dominated errors; bootstrap is preferred",
            stacklevel=3,
        )

    # Without a seed, new draws at every call. Channels fitted with the
    # same seed get the same draws, which correlates their samples; a
    # string, e.g. the name of the channel, gives each its own seed.
    if isinstance(seed, str):
        seed = seed_from_string(seed)
    rng = np.random.default_rng(seed)
    width = sigma if resampling == 'bootstrap' else sigma/np.sqrt(num_bins - 1)
    return rng.normal(scale=width, size=(num_bins, N))


def erf_wrapper(x: np.ndarray, sigma: float = 1) -> np.ndarray:
    r"""
    Map from a Gaussian prior to a flat prior on (-1, 1).

    .. math::

        g(x) = \mathrm{erf}\frac{x}{\sigma\sqrt{2}}
        = 2\Phi\left(\frac{x}{\sigma}\right) - 1,

    with :math:`\Phi` the cumulative normal distribution: it maps the
    Gaussian prior :math:`N(0, \sigma^2)` on :math:`x` to the flat
    prior on :math:`(-1, 1)`.

    Parameters
    ----------
    x : np.ndarray
        Parameters of the fit.
    sigma : float, optional
        Width :math:`\sigma` of their prior. Default 1.

    Returns
    -------
    np.ndarray
        :math:`g(x)`, in :math:`[-1, 1]`, of the shape of ``x``.
    """
    return erf(x/(sigma*np.sqrt(2)))


def erf_wrapper_derivative(x: np.ndarray, sigma: float = 1) -> np.ndarray:
    r"""
    Derivative of :func:`erf_wrapper`.

    .. math::

        g'(x) = \frac{1}{\sigma}\sqrt{\frac{2}{\pi}}\,
        e^{-x^2/(2\sigma^2)}.

    Parameters
    ----------
    x : np.ndarray
        Parameters of the fit.
    sigma : float, optional
        Width :math:`\sigma` of their prior. Default 1.

    Returns
    -------
    np.ndarray
        :math:`g'(x)`, of the shape of ``x``.
    """
    return np.sqrt(2/np.pi)/sigma*np.exp(-x**2/(2*sigma**2))


def _covariance(data: np.ndarray, resampling: str = 'bootstrap') -> np.ndarray:
    r"""
    Covariance of resampled data, as labc's ``DataStats.cov``.

    .. math::

        \mathrm{cov}(t, t') = \frac{f}{n} \sum_{b=1}^n
        \left(x_b(t) - x_0(t)\right) \left(x_b(t') - x_0(t')\right),

    with :math:`x_0` the central value, :math:`x_b` the :math:`n`
    resamples, and :math:`f = 1` for bootstrap, :math:`f = n - 1` for
    jackknife. The deviations are taken from the central value, not
    from the average of the resamples.

    Parameters
    ----------
    data : np.ndarray
        Of shape ``(1+n, T)``: the central value in row 0, the
        resamples in rows :math:`1, \dots, n`, with :math:`n \geq 1`.
    resampling : str, optional
        ``'bootstrap'`` (default) or ``'jackknife'``.

    Returns
    -------
    np.ndarray
        The covariance, of shape ``(T, T)``.

    Raises
    ------
    ValueError
        If ``data`` is not of shape ``(1+n, T)`` with
        :math:`n \geq 1`, or ``resampling`` is unknown.
    """
    _check_resampling(resampling)
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or len(data) < 2:
        raise ValueError(
            f"data must be of shape (1+n, T) with n >= 1 resamples, not {data.shape}",
        )
    num_bins = len(data) - 1
    prefactor = 1 if resampling == 'bootstrap' else num_bins - 1
    deviations = data[1:] - data[0]
    return prefactor*(deviations.T @ deviations)/num_bins


def _normalise(correlator: np.ndarray, tshift: int) -> np.ndarray:
    # Cbar(t) = C(t + tshift)/C(tshift), each row by its own C(tshift):
    # the column tshift:tshift+1 keeps the axis. Cbar(0) = x/x = 1
    # exactly, so a correlator already normalised comes back unchanged.
    correlator = np.asarray(correlator, dtype=float)
    T = correlator.shape[-1]
    if not isinstance(tshift, (int, np.integer)) or not 0 <= tshift < T:
        raise ValueError(f"tshift must be an integer in [0, {T}), not {tshift!r}")
    norm = correlator[..., tshift:tshift+1]
    if not np.all(np.isfinite(norm) & (norm != 0)):
        raise ValueError("correlator must be finite and non-zero at tshift in every sample.")
    return correlator[..., tshift:]/norm


def fit_cheb_matrix_elements(
    correlator: np.ndarray,
    cov: np.ndarray | None = None,
    *,
    tshift: int = 0,
    N: int | None = None,
    Emin: float = 0,
    seed: int | str | None = None,
    resampling: str = 'bootstrap',
    jac: str = 'analytic',
) -> np.ndarray:
    r"""
    Fit the Chebyshev matrix elements, bounded by 1, to a correlator.

    The correlator
    :math:`C(t) = \int d\omega\, \rho(\omega)\, e^{-\omega t}` is
    shifted by :math:`t_s` and normalised, each row by its own
    :math:`C(t_s)`,

    .. math::

        \bar{C}(t) = \frac{C(t + t_s)}{C(t_s)}
        = \int d\omega\, \bar{\rho}(\omega)\, e^{-\omega t},
        \qquad \bar{\rho}(\omega)
        = \frac{\rho(\omega)\, e^{-\omega t_s}}{C(t_s)},

    so that :math:`\bar{C}(0) = 1`. The matrix elements are
    :math:`\langle \tilde{T}_k \rangle = \int d\omega\,
    \bar{\rho}(\omega)\, \tilde{T}_k(\omega)`, with
    :math:`\tilde{T}_k` the Chebyshev polynomials on
    :math:`[E_\mathrm{min}, \infty)` with the map ``'exp'``. From
    :math:`e^{-\omega t} = \sum_k a_k^{(t)} \tilde{T}_k(\omega)`
    (:meth:`ChebyshevPower.coeff_matrix
    <latspectral.polynomials.chebyshev.ChebyshevPower.coeff_matrix>`),

    .. math::

        \bar{C}(t) = \sum_{k=0}^N a_k^{(t)} \langle \tilde{T}_k \rangle,
        \qquad \langle \tilde{T}_0 \rangle = 1,

    fitted to the data at :math:`t = 1, \dots, N` with
    :math:`\langle \tilde{T}_k \rangle = g(\tau_k)`, :math:`g` the
    :func:`erf_wrapper` with :math:`\sigma = 1`, by minimising

    .. math::

        \chi^2 = (\bar{C} - d)^T \mathrm{cov}^{-1} (\bar{C} - d)
        + \sum_{k=1}^N \frac{(\tau_k - \mu_k)^2}{\sigma^2}

    over the :math:`\tau_k`. The prior on each
    :math:`\langle \tilde{T}_k \rangle` is flat on :math:`(-1, 1)`.

    Parameters
    ----------
    correlator : np.ndarray
        Correlator :math:`C(t)` at :math:`t = 0, 1, \dots, T - 1`, of
        shape ``(T,)``, or ``(1+n, T)`` with the central value in row 0
        and ``n`` bootstrap or jackknife samples below. It need not be
        normalised.
    cov : np.ndarray or None, optional
        Covariance of the normalised correlator :math:`\bar{C}`, of
        shape ``(T - tshift, T - tshift)``, as labc's
        ``DataStats.cov``. Only the block of :math:`t = 1, \dots, N` is
        used, the same for every row; it must be positive definite.
        ``None``, the default, computes it from the samples of
        :math:`\bar{C}` as labc does,
        :math:`\frac{f}{n} \sum_{b=1}^n (x_b - x_0)(x_b - x_0)^T`,
        with :math:`x_0` the central value, :math:`x_b` the :math:`n`
        samples, and :math:`f = 1` for bootstrap, :math:`f = n - 1` for
        jackknife: a correlator without samples needs it.
    tshift : int, optional
        The shift :math:`t_s`, a number of time slices in
        ``[0, T)``. Default 0, for :math:`\bar{C}(t) = C(t)/C(0)`.
    N : int, optional
        Highest degree fitted, at most ``T - 1 - tshift``. Default
        ``T - 1 - tshift``.
    Emin : float, optional
        Lower end :math:`E_\mathrm{min}` of the spectral density, in
        lattice units. Default 0.
    seed : int or str or None, optional
        Seed of the prior centres of the samples: a string, e.g. the
        name of the channel, is turned into one by
        :func:`seed_from_string`. ``None``, the default, draws new
        centres at every call.
    resampling : str, optional
        ``'bootstrap'`` (default) or ``'jackknife'``, the resampling of
        the samples in ``correlator``. It sets the width of the prior
        centres, and the covariance when ``cov`` is ``None``.
    jac : str, optional
        ``'analytic'`` (default) for the exact Jacobian, or a
        finite-difference scheme of
        :func:`scipy.optimize.least_squares`, e.g. ``'2-point'`` or
        ``'3-point'``.

    Returns
    -------
    np.ndarray
        :math:`\langle \tilde{T}_0 \rangle = 1, \langle \tilde{T}_1
        \rangle, \dots, \langle \tilde{T}_N \rangle`: of shape
        ``(N+1,)`` for ``correlator`` of shape ``(T,)``, ``(1+n, N+1)``
        for ``(1+n, T)``, each row fitted to the same row of
        ``correlator``.

    Raises
    ------
    ValueError
        If ``tshift`` is not an integer in ``[0, T)``, ``correlator``
        is zero or not finite at ``tshift`` in a row, ``cov`` is not of
        shape ``(T - tshift, T - tshift)``, ``resampling`` is unknown,
        ``cov`` is ``None`` for a correlator without samples, or the
        coefficients :math:`a_k^{(t)}` overflow (for ``N`` of several
        hundred).

    Warns
    -----
    UserWarning
        For jackknife samples: see Notes.

    Notes
    -----
    The bound :math:`|\langle \tilde{T}_k \rangle| \leq 1` holds for a
    non-negative spectral density with no weight below
    :math:`E_\mathrm{min}`.

    The central value has prior centres :math:`\mu_k = 0`. Each sample
    has its own, drawn from :math:`N(0, \sigma^2)` for bootstrap and
    :math:`N(0, \sigma^2/(n-1))` for jackknife, so that the error
    formula of the resampling gives back :math:`\sigma` where the prior
    dominates. Each sample is fitted with its data, its prior centres
    and the same ``cov``.

    The jackknife is linear error propagation: where the prior
    dominates, it gives the slope of :math:`g` at 0,
    :math:`\sqrt{2/\pi}`, instead of the standard deviation of the flat
    prior, :math:`1/\sqrt{3}`, and so overestimates those errors by
    38%. Bootstrap is preferred.

    The minimum is found by :func:`scipy.optimize.least_squares` with
    tolerances ``ftol``, ``xtol`` and ``gtol`` of 1e-12.
    """
    # (T,) or (1+n, T), shifted and normalised: the fit sets <T_0> = 1,
    # which matches Cbar(0) = 1, and t = 0 is not fitted.
    correlator = _normalise(correlator, tshift)
    T = correlator.shape[-1]
    if N is None:
        N = T - 1
    correlator_fit = np.atleast_2d(correlator)[:, 1:N+1]

    # cov is (T, T) for Cbar, as labc's DataStats.cov, by default
    # computed the same way from the samples: the block of
    # t = 1, ..., N.
    if cov is None:
        if correlator.ndim != 2 or len(correlator) < 2:
            raise ValueError("cov is required for a correlator without samples.")
        cov = _covariance(correlator, resampling)
    elif np.shape(cov) != (T, T):
        raise ValueError(
            f"cov must be the covariance of the normalised correlator, of shape {(T, T)}, "
            f"not {np.shape(cov)}",
        )
    cov = np.asarray(cov)[1:N+1, 1:N+1]
    cov_inv = np.linalg.inv(cov)
    cov_inv_sqrt = cholesky(cov_inv)

    num_bins = len(correlator_fit) - 1

    # CHEB POLYNOMIALS
    chebpol = ch.ChebyshevPolynomials(Emin, np.inf, 'exp')
    chebpower = ch.ChebyshevPower(chebpol)

    coeff = chebpower.coeff_matrix(N)

    # FIT FUNC
    # correlator(t) = sum_k coeff[t, k] <T_k>, k = 0, ..., N, from the
    # power matrix: e^(-omega t) = sum_k coeff[t, k] T_k(omega).
    # <T_0> = 1: its column of coeff is a constant term.
    def cheb_fit_func(cheb_matrix_elements: np.ndarray) -> np.ndarray:
        return np.dot(coeff[1:, 1:], cheb_matrix_elements) + coeff[1:, 0]

    # PRIOR
    sigma = 1
    prior_mean = np.zeros(N)
    prior_bins = _draw_priors(num_bins, N, sigma=sigma, seed=seed, resampling=resampling)

    # FITTER
    guess = np.zeros(N)

    # least_squares minimises chi^2 = sum_i residual_i^2 over the N
    # parameters tn, with <T_k> = erf_wrapper(tn_k) so that
    # |<T_k>| <= 1. The 2N residuals are
    #   data, t = 1, ..., N:    U (correlator(t) - data(t)),
    #   priors, k = 1, ..., N:  (mu_k - tn_k)/sigma,
    # with correlator from cheb_fit_func and U = cov_inv_sqrt, the upper
    # Cholesky factor of cov^-1: U^T U = cov^-1, so the data add
    # (correlator - data)^T cov^-1 (correlator - data) to chi^2. The
    # prior centre mu is 0 for the central value and from _draw_priors
    # for each sample; data and mu are the only inputs that change
    # between samples.
    def residual(tn: np.ndarray, data: np.ndarray, mu: np.ndarray) -> np.ndarray:
        cheb_matrix_elements = erf_wrapper(tn, sigma)
        fit_func = cheb_fit_func(cheb_matrix_elements)
        out = np.append(np.dot(cov_inv_sqrt, fit_func-data), (mu-tn)/sigma)
        return out

    # Jacobian, d residual_i / d tn_k, (2N, N):
    #   data rows:   U coeff[1:, 1:] diag(d erf_wrapper(tn)/d tn),
    #   prior rows:  -1/sigma on the diagonal.
    # least_squares calls it with tn of shape (N,) and the arguments
    # of residual, data and mu, which it does not depend on.
    def jacobian(tn: np.ndarray, *args: np.ndarray) -> np.ndarray:
        data_rows = np.dot(cov_inv_sqrt, coeff[1:, 1:]) * erf_wrapper_derivative(tn, sigma)
        return np.vstack([data_rows, -np.eye(N)/sigma])

    def eval_fit(data: np.ndarray, mu: np.ndarray) -> np.ndarray:
        # Other values of jac select scipy's numerical derivatives.
        fit = least_squares(
            residual,
            guess,
            jac=jacobian if jac == 'analytic' else jac,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            args=(data, mu),
        )
        return erf_wrapper(fit.x, sigma)

    # MEAN
    out_mean = eval_fit(correlator_fit[0], prior_mean)

    # BINS
    out_bins = np.zeros(shape=(num_bins, N))
    for idxb, bin in enumerate(correlator_fit[1:]):
        out_bins[idxb] = eval_fit(bin, prior_bins[idxb])

    # <T_0> = 1 in front: (1+n, N+1).
    out = np.vstack([out_mean, out_bins])
    out = np.hstack([np.ones((1+num_bins, 1)), out])

    return out if correlator.ndim == 2 else out[0]
