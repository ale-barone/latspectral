r"""
Smeared boxes, or windows.

Approximations of the box, 1 for ``low < x < high`` and 0 outside,
one for each smearing scheme. ``window_smeared_X`` is the box smeared
with ``delta_smeared_X`` in :mod:`latspectral.kernels.delta`,

.. math::

    \int_\mathrm{low}^\mathrm{high} dE\, \delta_\sigma(x - E)
    = \theta_\sigma(x - \mathrm{low})
    - \theta_\sigma(x - \mathrm{high}),

with :math:`\theta_\sigma` = ``heaviside_smeared_X`` in
:mod:`latspectral.kernels.heaviside`. ``cuts = (low, high)`` place
the box, so there is no ``center`` argument; an infinite cut gives
one step. ``sigma = 0`` gives the box itself, 1 on ``[low, high]``
with both ends: :math:`\theta(0) = 1` on either side of the middle.
"""
from collections.abc import Callable

import numpy as np

from latspectral.kernels._checks import pick_smearing
from latspectral.kernels.heaviside import (
    heaviside_smeared_cauchy0,
    heaviside_smeared_cauchy1,
    heaviside_smeared_cauchy2,
    heaviside_smeared_gaussian,
    heaviside_smeared_logistic,
)


def _smeared_box(
    step: Callable[[float | np.ndarray, float], float | np.ndarray],
    x: float | np.ndarray,
    sigma: float,
    cuts: tuple[float, float],
) -> float | np.ndarray:
    low, high = cuts
    # Not low >= high: nan must fail too.
    if not low < high:
        raise ValueError(f"cuts must have low < high, got {cuts}.")
    # On the right of the box both steps are close to 1, and their
    # difference would lose every digit. With theta(-x) = 1 - theta(x)
    # the same difference is theta(high - x) - theta(low - x), of two
    # terms close to 0 there. The Cauchy steps fall only as a power of
    # 1/x: far from the box their two terms differ by about
    # (high - low)/|x| relative, and the result has a relative error of
    # about 1e-16 |x|/(high - low).
    middle = (low + high)/2
    left = step(x - low, sigma) - step(x - high, sigma)
    right = step(high - x, sigma) - step(low - x, sigma)
    # [()] turns the 0-d array np.where gives for a number back into a
    # number.
    return np.where(x < middle, left, right)[()]


def window_smeared_logistic(
    x: float | np.ndarray,
    sigma: float,
    cuts: tuple[float, float],
) -> float | np.ndarray:
    r"""
    Box on [low, high] smeared with the logistic distribution.

    .. math::

        f(x) = \theta_\sigma(x - \mathrm{low})
        - \theta_\sigma(x - \mathrm{high}),

    with :math:`\theta_\sigma` =
    :func:`~latspectral.kernels.heaviside.heaviside_smeared_logistic`.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma \geq 0`; 0 gives the box itself.
    cuts : tuple[float, float]
        Ends ``(low, high)`` of the box, with ``low < high``; either
        may be infinite.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan, or if not ``low < high``.
    """
    return _smeared_box(heaviside_smeared_logistic, x, sigma, cuts)


def window_smeared_gaussian(
    x: float | np.ndarray,
    sigma: float,
    cuts: tuple[float, float],
) -> float | np.ndarray:
    r"""
    Box on [low, high] smeared with the normal distribution.

    .. math::

        f(x) = \theta_\sigma(x - \mathrm{low})
        - \theta_\sigma(x - \mathrm{high}),

    with :math:`\theta_\sigma` =
    :func:`~latspectral.kernels.heaviside.heaviside_smeared_gaussian`.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma \geq 0`; 0 gives the box itself.
    cuts : tuple[float, float]
        Ends ``(low, high)`` of the box, with ``low < high``; either
        may be infinite.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan, or if not ``low < high``.
    """
    return _smeared_box(heaviside_smeared_gaussian, x, sigma, cuts)


def window_smeared_cauchy0(
    x: float | np.ndarray,
    sigma: float,
    cuts: tuple[float, float],
) -> float | np.ndarray:
    r"""
    Box on [low, high] smeared with the Cauchy distribution.

    .. math::

        f(x) = \theta_\sigma(x - \mathrm{low})
        - \theta_\sigma(x - \mathrm{high}),

    with :math:`\theta_\sigma` =
    :func:`~latspectral.kernels.heaviside.heaviside_smeared_cauchy0`.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma \geq 0`; 0 gives the box itself.
    cuts : tuple[float, float]
        Ends ``(low, high)`` of the box, with ``low < high``; either
        may be infinite.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan, or if not ``low < high``.
    """
    return _smeared_box(heaviside_smeared_cauchy0, x, sigma, cuts)


def window_smeared_cauchy1(
    x: float | np.ndarray,
    sigma: float,
    cuts: tuple[float, float],
) -> float | np.ndarray:
    r"""
    Box on [low, high] smeared with the cauchy1 density.

    .. math::

        f(x) = \theta_\sigma(x - \mathrm{low})
        - \theta_\sigma(x - \mathrm{high}),

    with :math:`\theta_\sigma` =
    :func:`~latspectral.kernels.heaviside.heaviside_smeared_cauchy1`.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma \geq 0`; 0 gives the box itself.
    cuts : tuple[float, float]
        Ends ``(low, high)`` of the box, with ``low < high``; either
        may be infinite.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan, or if not ``low < high``.
    """
    return _smeared_box(heaviside_smeared_cauchy1, x, sigma, cuts)


def window_smeared_cauchy2(
    x: float | np.ndarray,
    sigma: float,
    cuts: tuple[float, float],
) -> float | np.ndarray:
    r"""
    Box on [low, high] smeared with the cauchy2 density.

    .. math::

        f(x) = \theta_\sigma(x - \mathrm{low})
        - \theta_\sigma(x - \mathrm{high}),

    with :math:`\theta_\sigma` =
    :func:`~latspectral.kernels.heaviside.heaviside_smeared_cauchy2`.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma \geq 0`; 0 gives the box itself.
    cuts : tuple[float, float]
        Ends ``(low, high)`` of the box, with ``low < high``; either
        may be infinite.

    Returns
    -------
    float or np.ndarray
        :math:`f(x)`, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``sigma`` is negative or nan, or if not ``low < high``.
    """
    return _smeared_box(heaviside_smeared_cauchy2, x, sigma, cuts)


_SMEARED = {
    'logistic': window_smeared_logistic,
    'gaussian': window_smeared_gaussian,
    'cauchy0': window_smeared_cauchy0,
    'cauchy1': window_smeared_cauchy1,
    'cauchy2': window_smeared_cauchy2,
}


def window_smeared(
    x: float | np.ndarray,
    sigma: float,
    cuts: tuple[float, float],
    *,
    smearing: str,
) -> float | np.ndarray:
    r"""
    Box on [low, high] smeared with the scheme named by smearing.

    ``window_smeared(x, sigma, cuts, smearing='X')`` is
    ``window_smeared_X(x, sigma, cuts)``.

    Parameters
    ----------
    x : float or np.ndarray
        Points.
    sigma : float
        Width :math:`\sigma \geq 0`; 0 gives the box itself.
    cuts : tuple[float, float]
        Ends ``(low, high)`` of the box, with ``low < high``; either
        may be infinite.
    smearing : str
        ``'logistic'``, ``'gaussian'``, ``'cauchy0'``, ``'cauchy1'`` or
        ``'cauchy2'``. Keyword only and without a default, so that
        every call names its scheme.

    Returns
    -------
    float or np.ndarray
        The smeared box at ``x``, of the shape of ``x``.

    Raises
    ------
    ValueError
        If ``smearing`` names no scheme, ``sigma`` is negative or nan,
        or not ``low < high``.
    """
    return pick_smearing(_SMEARED, smearing)(x, sigma, cuts)
