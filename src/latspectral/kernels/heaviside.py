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
:math:`\theta(0) = 1` although the limit there is 1/2.
``reverse=True`` gives the step falling at :math:`x_0`, 1 below it
and 0 above: ``f(x, sigma, center, reverse=True)`` is
``f(-x, sigma, -center)``, exactly. ``sigma < 0`` is not a falling
step. The formulas keep the relative precision of the tail where
:math:`f` is close to 0, also for the falling step.
"""
import numpy as np
from scipy.special import expit, ndtr, stdtr

from latspectral.kernels._checks import check_sigma, pick_smearing

# sigma = 0 is handled apart: (x - center)/sigma would give nan, and
# warnings. scipy.special rather than scipy.stats, which costs 200
# times more per call: quad calls a kernel with one number at a time.


def _distance(x: float | np.ndarray, center: float, reverse: bool) -> float | np.ndarray:
    # center - x is exactly -(x - center), so the falling step is the
    # rising one mirrored, with no 1 - f that would lose its tail.
    return center - x if reverse else x - center


def heaviside(
    x: float | np.ndarray,
    center: float = 0,
    *,
    reverse: bool = False,
) -> float | np.ndarray:
    r"""
    Heaviside step, :math:`\theta(x - x_0)`, with :math:`\theta(0) = 1`.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    center : float, optional
        Position :math:`x_0` of the step. Default 0.
    reverse : bool, optional
        If True, the step falling at :math:`x_0`,
        :math:`\theta(x_0 - x)`. Default False.

    Returns
    -------
    float or np.ndarray
        1 for :math:`x \geq x_0`, or :math:`x \leq x_0` with
        ``reverse``, 0 otherwise, of the shape of ``x``.
    """
    return np.heaviside(_distance(x, center, reverse), 1.0)


def heaviside_smeared_logistic(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
    *,
    reverse: bool = False,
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
    reverse : bool, optional
        If True, the step falling at :math:`x_0`, :math:`1 - f(x)`,
        with the precision of its tail. Default False.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, or :math:`1 - f(x)` with ``reverse``, of the
        shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan.
    """
    check_sigma(sigma, allow_zero=True)
    if sigma == 0:
        return heaviside(x, center, reverse=reverse)
    return expit(_distance(x, center, reverse)/sigma)


def heaviside_smeared_gaussian(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
    *,
    reverse: bool = False,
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
    reverse : bool, optional
        If True, the step falling at :math:`x_0`, :math:`1 - f(x)`,
        with the precision of its tail. Default False.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, or :math:`1 - f(x)` with ``reverse``, of the
        shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan.
    """
    check_sigma(sigma, allow_zero=True)
    if sigma == 0:
        return heaviside(x, center, reverse=reverse)
    return ndtr(_distance(x, center, reverse)/sigma)


def heaviside_smeared_cauchy0(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
    *,
    reverse: bool = False,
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
    reverse : bool, optional
        If True, the step falling at :math:`x_0`, :math:`1 - f(x)`,
        with the precision of its tail. Default False.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, or :math:`1 - f(x)` with ``reverse``, of the
        shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan.
    """
    check_sigma(sigma, allow_zero=True)
    if sigma == 0:
        return heaviside(x, center, reverse=reverse)
    # As written, the tail x -> -inf would subtract two numbers close
    # to 1/2; arctan2 gives the same function without it.
    return np.arctan2(1, -_distance(x, center, reverse)/sigma)/np.pi


# The Student t distribution with nu degrees of freedom at
# t = sqrt(nu) (x - center)/sigma: cauchy1 and cauchy2 for nu = 3, 5.
# As written, their tail x -> -inf would subtract two numbers close to
# 1/2; stdtr does not. Not for cauchy0, nu = 1: there stdtr is off by
# up to 2e-9 near 0 (scipy 1.17).
def _student_t(
    nu: int,
    x: float | np.ndarray,
    sigma: float,
    center: float,
    reverse: bool,
) -> float | np.ndarray:
    check_sigma(sigma, allow_zero=True)
    if sigma == 0:
        return heaviside(x, center, reverse=reverse)
    return stdtr(nu, np.sqrt(nu)*_distance(x, center, reverse)/sigma)


def heaviside_smeared_cauchy1(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
    *,
    reverse: bool = False,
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
    reverse : bool, optional
        If True, the step falling at :math:`x_0`, :math:`1 - f(x)`,
        with the precision of its tail. Default False.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, or :math:`1 - f(x)` with ``reverse``, of the
        shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan.
    """
    return _student_t(3, x, sigma, center, reverse)


def heaviside_smeared_cauchy2(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
    *,
    reverse: bool = False,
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
    reverse : bool, optional
        If True, the step falling at :math:`x_0`, :math:`1 - f(x)`,
        with the precision of its tail. Default False.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, or :math:`1 - f(x)` with ``reverse``, of the
        shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan.
    """
    return _student_t(5, x, sigma, center, reverse)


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
    reverse: bool = False,
) -> float | np.ndarray:
    r"""
    Heaviside step smeared with the scheme named by smearing.

    ``heaviside_smeared(x, sigma, center, smearing='X', reverse=r)``
    is ``heaviside_smeared_X(x, sigma, center, reverse=r)``.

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
    reverse : bool, optional
        If True, the step falling at :math:`x_0`. Default False.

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
    return pick_smearing(_SMEARED, smearing)(x, sigma, center, reverse=reverse)
