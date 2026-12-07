r"""
Smeared Dirac deltas.

Approximations of the Dirac delta :math:`\delta(x - x_0)`, with
:math:`x_0` the ``center``, one for each smearing scheme: densities
symmetric about :math:`x_0`, where they peak, with unit area and width
:math:`\sigma`, and :math:`\delta(x - x_0)` for :math:`\sigma \to 0`.
``delta_smeared_X`` is the derivative of ``heaviside_smeared_X`` in
:mod:`latspectral.kernels.heaviside`. Each scheme is named after its
distribution: logistic, gaussian, and cauchyn as in arXiv:2111.12774,
eq. (19), with :math:`\sigma` their :math:`\epsilon`. ``sigma = 0``
raises: the Dirac delta has no values to give.
"""
import numpy as np
from scipy.special import expit

from latspectral.kernels._checks import check_sigma, pick_smearing


def delta_smeared_logistic(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    r"""
    Dirac delta smeared with the logistic distribution.

    .. math::

        f(x) = \frac{1}{4\sigma}
        \,\mathrm{sech}^2\frac{x - x_0}{2\sigma},

    the logistic distribution of scale :math:`\sigma` and standard
    deviation :math:`\pi\sigma/\sqrt{3}`.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma > 0`.
    center : float, optional
        Position :math:`x_0` of the peak. Default 0.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is not positive, nan included.
    """
    check_sigma(sigma)
    y = (x - center)/sigma
    # As a product of two logistic functions it neither overflows nor
    # loses the tails.
    return expit(y)*expit(-y)/sigma


def delta_smeared_gaussian(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    r"""
    Dirac delta smeared with the normal distribution.

    .. math::

        f(x) = \frac{1}{\sigma\sqrt{2\pi}}\,
        e^{-(x - x_0)^2/(2\sigma^2)},

    the normal distribution of standard deviation :math:`\sigma`.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma > 0`.
    center : float, optional
        Position :math:`x_0` of the peak. Default 0.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is not positive, nan included.
    """
    check_sigma(sigma)
    return np.exp(-((x - center)/sigma)**2/2)/(sigma*np.sqrt(2*np.pi))


# 1/(1 + ((x - center)/sigma)^2), the shape of the Cauchy densities
# sigma^(2n+1)/((x - center)^2 + sigma^2)^(n+1), up to sigma^-1.
def _cauchy_shape(x: float | np.ndarray, sigma: float, center: float) -> float | np.ndarray:
    check_sigma(sigma)
    return 1/(1 + ((x - center)/sigma)**2)


def delta_smeared_cauchy0(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    r"""
    Dirac delta smeared with the Cauchy distribution.

    .. math::

        f(x) = \frac{1}{\pi}\,\frac{\sigma}{(x - x_0)^2 + \sigma^2},

    the Cauchy distribution: :math:`\sigma` is its half width at half
    maximum.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma > 0`.
    center : float, optional
        Position :math:`x_0` of the peak. Default 0.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is not positive, nan included.
    """
    return _cauchy_shape(x, sigma, center)/(np.pi*sigma)


def delta_smeared_cauchy1(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    r"""
    Dirac delta smeared with the cauchy1 density.

    .. math::

        f(x) = \frac{2}{\pi}\,
        \frac{\sigma^3}{((x - x_0)^2 + \sigma^2)^2}.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma > 0`.
    center : float, optional
        Position :math:`x_0` of the peak. Default 0.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is not positive, nan included.
    """
    return 2*_cauchy_shape(x, sigma, center)**2/(np.pi*sigma)


def delta_smeared_cauchy2(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    r"""
    Dirac delta smeared with the cauchy2 density.

    .. math::

        f(x) = \frac{8}{3\pi}\,
        \frac{\sigma^5}{((x - x_0)^2 + \sigma^2)^3}.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma > 0`.
    center : float, optional
        Position :math:`x_0` of the peak. Default 0.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is not positive, nan included.
    """
    return 8*_cauchy_shape(x, sigma, center)**3/(3*np.pi*sigma)


_SMEARED = {
    'logistic': delta_smeared_logistic,
    'gaussian': delta_smeared_gaussian,
    'cauchy0': delta_smeared_cauchy0,
    'cauchy1': delta_smeared_cauchy1,
    'cauchy2': delta_smeared_cauchy2,
}


def delta_smeared(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
    *,
    smearing: str,
) -> float | np.ndarray:
    r"""
    Dirac delta smeared with the scheme named by smearing.

    ``delta_smeared(x, sigma, center, smearing='X')`` is
    ``delta_smeared_X(x, sigma, center)``.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma > 0`.
    center : float, optional
        Position :math:`x_0` of the peak. Default 0.
    smearing : str
        ``'logistic'``, ``'gaussian'``, ``'cauchy0'``, ``'cauchy1'`` or
        ``'cauchy2'``. Keyword only and without a default, so that
        every call names its scheme.

    Returns
    -------
    float or np.ndarray
        The smeared delta at ``x``, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``smearing`` names no scheme, or ``sigma`` is not positive,
        nan included.
    """
    return pick_smearing(_SMEARED, smearing)(x, sigma, center)
