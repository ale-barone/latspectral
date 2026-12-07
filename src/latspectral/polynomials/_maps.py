r"""
Maps of an interval [a, b] onto [-1, 1].

Each map has the form :math:`h(x) = A\,a(x) + B`, with
:math:`a(x) = x` for :class:`LinMap` and :math:`a(x) = e^{-x}` for
:class:`ExpMap`. A polynomial in :math:`h(x)` is then a polynomial in
:math:`a(x)`.
"""
from abc import ABC, abstractmethod

import numpy as np



class Map(ABC):
    r"""
    Map h: [a, b] -> [-1, 1] in the form h(x) = Aa(x) + B.

    Parameters
    ----------
    a, b : float
        Ends of the interval, with ``b > a``.

    Attributes
    ----------
    a, b : float
        Ends of the interval.
    A, B : float
        Constants of the map, set by each map.

    Raises
    ------
    ValueError
        If not ``b > a``, ``nan`` included.
    """

    # Set by each map.
    A: float
    B: float

    def __init__(self, a: float, b: float) -> None:
        # Not b <= a: nan must fail too.
        if not b > a:
            raise ValueError(f"The interval needs b > a, got a={a}, b={b}.")
        self.a = a
        self.b = b

    @abstractmethod
    def h(self, x: float | np.ndarray) -> float | np.ndarray:
        r"""
        The map, :math:`h(x) = A\,a(x) + B`.

        Parameters
        ----------
        x : float or np.ndarray
            Points in :math:`[a, b]`.

        Returns
        -------
        float or np.ndarray
            :math:`h(x)`, in :math:`[-1, 1]`, of the shape of ``x``.
        """

    @abstractmethod
    def der_h(self, x: float | np.ndarray) -> float | np.ndarray:
        r"""
        Derivative of the map, :math:`h'(x) = A\,a'(x)`.

        Parameters
        ----------
        x : float or np.ndarray
            Points in :math:`[a, b]`.

        Returns
        -------
        float or np.ndarray
            :math:`h'(x)`.
        """

    @abstractmethod
    def h_inv(self, y: float | np.ndarray) -> float | np.ndarray:
        r"""
        Inverse of map h.

        Parameters
        ----------
        y : float or np.ndarray
            Points in :math:`[-1, 1]`.

        Returns
        -------
        float or np.ndarray
            :math:`h^{-1}(y)`, in :math:`[a, b]`, of the shape of ``y``.
        """


class LinMap(Map):
    r"""
    Linear map, with :math:`a(x) = x`.

    .. math::

        A = \frac{2}{b - a}, \qquad B = -\frac{b + a}{b - a},

    so that :math:`h(a) = -1` and :math:`h(b) = 1`.

    Parameters
    ----------
    a, b : float
        Ends of the interval, with ``b > a`` and ``b`` finite.

    Raises
    ------
    ValueError
        If ``b`` is infinite, or if not ``b > a``.
    """

    def __init__(self, a: float, b: float) -> None:
        if np.isinf(b):
            raise ValueError(f"The linear map needs a finite b, got b={b}.")
        super().__init__(a, b)
        self.A = 2/(b-a)
        self.B = -(b+a)/(b-a)

    def h(self, x: float | np.ndarray) -> float | np.ndarray:
        r"""
        Linear map h: [a, b] -> [-1, 1].

        .. math::

            h(x) = \frac{2x}{b-a} - \frac{b+a}{b-a}.

        Parameters
        ----------
        x : float or np.ndarray
            Points in :math:`[a, b]`.

        Returns
        -------
        float or np.ndarray
            :math:`h(x)`, of the shape of ``x``.
        """
        return self.A*x + self.B

    def der_h(self, x: float | np.ndarray) -> float | np.ndarray:
        r"""
        Derivative of the map, :math:`h'(x) = A = 2/(b-a)`.

        Parameters
        ----------
        x : float or np.ndarray
            Points in :math:`[a, b]`; not used.

        Returns
        -------
        float
            :math:`A`, one number whatever the shape of ``x``.
        """
        return self.A

    def h_inv(self, y: float | np.ndarray) -> float | np.ndarray:
        r"""
        Inverse of map h, :math:`h^{-1}(y) = (y - B)/A`.

        Parameters
        ----------
        y : float or np.ndarray
            Points in :math:`[-1, 1]`.

        Returns
        -------
        float or np.ndarray
            :math:`h^{-1}(y)`, of the shape of ``y``.
        """
        return 1/self.A*y - self.B/self.A


class ExpMap(Map):
    r"""
    Exponential map, with :math:`a(x) = e^{-x}`.

    .. math::

        A = \frac{2}{e^{-a} - e^{-b}}, \qquad
        B = -\frac{e^{-a} + e^{-b}}{e^{-a} - e^{-b}},

    so that :math:`h(a) = 1` and :math:`h(b) = -1`: :math:`h`
    decreases. For :math:`b = \infty`, :math:`A = 2e^a` and
    :math:`B = -1`.

    Parameters
    ----------
    a, b : float
        Ends of the interval, with ``b > a``. ``b`` may be ``np.inf``.

    Raises
    ------
    ValueError
        If not ``b > a``.
    """

    def __init__(self, a: float, b: float) -> None:
        super().__init__(a, b)
        ea, eb = np.exp(-a), np.exp(-b)  # eb = 0 for b = np.inf
        self.A = 2 / (ea - eb)
        self.B = -(ea + eb) / (ea - eb)

    def h(self, x: float | np.ndarray) -> float | np.ndarray:
        r"""
        Exponential map h: [a, b] -> [-1, 1].

        .. math::

            h(x) = \frac{2e^{-x}}{e^{-a} - e^{-b}}
            - \frac{e^{-a} + e^{-b}}{e^{-a} - e^{-b}}.

        For ``b = np.inf``, :math:`h(x) = 2e^{a-x} - 1`.

        Parameters
        ----------
        x : float or np.ndarray
            Points in :math:`[a, b]`.

        Returns
        -------
        float or np.ndarray
            :math:`h(x)`, of the shape of ``x``.
        """
        return self.A*np.exp(-x) + self.B

    def der_h(self, x: float | np.ndarray) -> float | np.ndarray:
        r"""
        Derivative of the map, :math:`h'(x) = -A e^{-x}`.

        Parameters
        ----------
        x : float or np.ndarray
            Points in :math:`[a, b]`.

        Returns
        -------
        float or np.ndarray
            :math:`h'(x)`, of the shape of ``x``.
        """
        return -self.A*np.exp(-x)

    def h_inv(self, y: float | np.ndarray) -> float | np.ndarray:
        r"""
        Inverse of map h, :math:`h^{-1}(y) = -\log((y - B)/A)`.

        Parameters
        ----------
        y : float or np.ndarray
            Points in :math:`[-1, 1]`.

        Returns
        -------
        float or np.ndarray
            :math:`h^{-1}(y)`, of the shape of ``y``. For
            ``b = np.inf``, :math:`h^{-1}(-1)` is ``inf``, and numpy
            warns of a division by zero in the logarithm.
        """
        return -np.log((y-self.B)/self.A)


_MAPS: dict[str, type[Map]] = {
    'exp': ExpMap,
    'lin': LinMap,
}


def get_map(map_id: str) -> type[Map]:
    """
    Class of the map named map_id.

    Parameters
    ----------
    map_id : str
        ``'exp'`` for :class:`ExpMap`, ``'lin'`` for :class:`LinMap`.

    Returns
    -------
    type[Map]
        The class, not an instance.

    Raises
    ------
    ValueError
        If ``map_id`` names no map.
    """
    if map_id not in _MAPS:
        raise ValueError(f"Map '{map_id}' not available. Defined maps are {list(_MAPS)}")
    return _MAPS[map_id]
