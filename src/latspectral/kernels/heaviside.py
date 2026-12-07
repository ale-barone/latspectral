r"""
Smeared Heaviside steps.

Approximations of the Heaviside step :math:`\theta(x - x_0)`, with
:math:`x_0` the ``center``, one for each smearing scheme.
``heaviside_smeared_X`` is the cumulative distribution of
``delta_smeared_X`` in :mod:`latspectral.kernels.delta`, symmetric
about :math:`x_0` with width :math:`\sigma`:

.. math::

    f(x_0) = \frac{1}{2}, \qquad f(x_0 - y) = 1 - f(x_0 + y).

``sigma = 0`` gives :func:`heaviside` itself, with
:math:`\theta(0) = 1` although the limit there is 1/2. ``sigma < 0``
is not a step falling at :math:`x_0`: that is
``f(-x, sigma, -center)``. The formulas keep the relative precision
of the tail where :math:`f` is close to 0.
"""
import numpy as np
from scipy.special import expit, ndtr, stdtr

from latspectral.kernels._checks import check_sigma, pick_smearing

# sigma = 0 is handled apart: (x - center)/sigma would give nan, and
# warnings. scipy.special rather than scipy.stats, which costs 200
# times more per call: quad calls a kernel with one number at a time.


def heaviside(x: float | np.ndarray, center: float = 0) -> float | np.ndarray:
    r"""
    Heaviside step, :math:`\theta(x - x_0)`, with :math:`\theta(0) = 1`.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    center : float, optional
        Position :math:`x_0` of the step. Default 0.

    Returns
    -------
    float or np.ndarray
        1 for :math:`x \geq x_0`, 0 otherwise, of the shape of ``x``.
    """
    return np.heaviside(x - center, 1.0)


def heaviside_smeared_logistic(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    r"""
    Heaviside step smeared with the logistic distribution.

    .. math::

        f(x) = \frac{1}{1 + e^{-(x - x_0)/\sigma}},

    the logistic function, the usual "sigmoid", although every smeared
    step is one. :math:`\sigma` is the scale of the logistic
    distribution; its standard deviation is :math:`\pi\sigma/\sqrt{3}`.
    :math:`(1 + \tanh(kx))/2` is
    ``heaviside_smeared_logistic(x, 1/(2k))``.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma \geq 0`; 0 gives :func:`heaviside`.
    center : float, optional
        Position :math:`x_0` of the step. Default 0.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan.
    """
    check_sigma(sigma, allow_zero=True)
    if sigma == 0:
        return heaviside(x, center)
    return expit((x - center)/sigma)


def heaviside_smeared_gaussian(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    r"""
    Heaviside step smeared with the normal distribution.

    .. math::

        f(x) = \frac{1}{2}
        \left(1 + \mathrm{erf}\frac{x - x_0}{\sigma\sqrt{2}}\right),

    the normal distribution of standard deviation :math:`\sigma`.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma \geq 0`; 0 gives :func:`heaviside`.
    center : float, optional
        Position :math:`x_0` of the step. Default 0.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan.
    """
    check_sigma(sigma, allow_zero=True)
    if sigma == 0:
        return heaviside(x, center)
    return ndtr((x - center)/sigma)


def heaviside_smeared_cauchy0(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    r"""
    Heaviside step smeared with the Cauchy distribution.

    .. math::

        f(x) = \frac{1}{2}
        + \frac{1}{\pi} \arctan\frac{x - x_0}{\sigma},

    the Cauchy distribution of half width at half maximum
    :math:`\sigma`.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma \geq 0`; 0 gives :func:`heaviside`.
    center : float, optional
        Position :math:`x_0` of the step. Default 0.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan.
    """
    check_sigma(sigma, allow_zero=True)
    if sigma == 0:
        return heaviside(x, center)
    # As written, the tail x -> -inf would subtract two numbers close
    # to 1/2; arctan2 gives the same function without it.
    return np.arctan2(1, (center - x)/sigma)/np.pi


# The Student t distribution with nu degrees of freedom at
# t = sqrt(nu) (x - center)/sigma: cauchy1 and cauchy2 for nu = 3, 5.
# As written, their tail x -> -inf would subtract two numbers close to
# 1/2; stdtr does not. Not for cauchy0, nu = 1: there stdtr is off by
# up to 2e-9 near 0 (scipy 1.17).
def _student_t(nu: int, x: float | np.ndarray, sigma: float, center: float) -> float | np.ndarray:
    check_sigma(sigma, allow_zero=True)
    if sigma == 0:
        return heaviside(x, center)
    return stdtr(nu, np.sqrt(nu)*(x - center)/sigma)


def heaviside_smeared_cauchy1(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    r"""
    Heaviside step smeared with the cauchy1 density.

    With :math:`u = (x - x_0)/\sigma`,

    .. math::

        f(x) = \frac{1}{2}
        + \frac{1}{\pi}\left(\arctan u + \frac{u}{1 + u^2}\right),

    the Student t distribution with 3 degrees of freedom at
    :math:`t = \sqrt{3}\,u`; the cumulative distribution of
    :func:`~latspectral.kernels.delta.delta_smeared_cauchy1`.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma \geq 0`; 0 gives :func:`heaviside`.
    center : float, optional
        Position :math:`x_0` of the step. Default 0.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan.
    """
    return _student_t(3, x, sigma, center)


def heaviside_smeared_cauchy2(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    r"""
    Heaviside step smeared with the cauchy2 density.

    With :math:`u = (x - x_0)/\sigma`,

    .. math::

        f(x) = \frac{1}{2} + \frac{1}{\pi}\left(\arctan u
        + \frac{u}{1 + u^2} + \frac{2u}{3(1 + u^2)^2}\right),

    the Student t distribution with 5 degrees of freedom at
    :math:`t = \sqrt{5}\,u`; the cumulative distribution of
    :func:`~latspectral.kernels.delta.delta_smeared_cauchy2`.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma \geq 0`; 0 gives :func:`heaviside`.
    center : float, optional
        Position :math:`x_0` of the step. Default 0.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan.
    """
    return _student_t(5, x, sigma, center)


_SMEARED = {
    'logistic': heaviside_smeared_logistic,
    'gaussian': heaviside_smeared_gaussian,
    'cauchy0': heaviside_smeared_cauchy0,
    'cauchy1': heaviside_smeared_cauchy1,
    'cauchy2': heaviside_smeared_cauchy2,
}


def heaviside_smeared(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
    *,
    smearing: str,
) -> float | np.ndarray:
    r"""
    Heaviside step smeared with the scheme named by smearing.

    ``heaviside_smeared(x, sigma, center, smearing='X')`` is
    ``heaviside_smeared_X(x, sigma, center)``.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma \geq 0`; 0 gives :func:`heaviside`.
    center : float, optional
        Position :math:`x_0` of the step. Default 0.
    smearing : str
        ``'logistic'``, ``'gaussian'``, ``'cauchy0'``, ``'cauchy1'`` or
        ``'cauchy2'``. Keyword only and without a default, so that
        every call names its scheme.

    Returns
    -------
    float or np.ndarray
        The smeared step at ``x``, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``smearing`` names no scheme, or ``sigma`` is negative or
        nan.
    """
    return pick_smearing(_SMEARED, smearing)(x, sigma, center)
