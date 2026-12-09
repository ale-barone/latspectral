r"""
Chebyshev polynomials on an interval [a, b].

The polynomials are shifted to :math:`[a, b]` by a map
:math:`h: [a, b] \to [-1, 1]` of the form :math:`h(x) = A\,a(x) + B`,
with :math:`a(x) = x` (map ``'lin'``) or :math:`a(x) = e^{-x}` (map
``'exp'``). The module gives the polynomials, their coefficients in
powers of :math:`a(x)`, these powers in terms of the polynomials, and
the approximation of a function by a truncated Chebyshev series.
"""
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.special import binom, eval_chebyt

from latspectral.polynomials._maps import get_map


@contextmanager
def _raise_on_overflow(n: int) -> Iterator[None]:
    # The coefficients grow exponentially with the degree and overflow
    # from a few hundred on, depending on the map: to inf, nan, or wrong
    # finite values, e.g. 0 after dividing by an overflowed power. numpy
    # raises instead of warning; Python's float powers raise
    # OverflowError. Underflow is harmless.
    try:
        with np.errstate(all='raise', under='ignore'):
            yield
    except (FloatingPointError, OverflowError) as err:
        raise ValueError(f"The coefficients overflow at degree {n}.") from err


class ChebyshevPolynomials:
    r"""
    Generic shifted Chebyshev polynomials on [a, b].

    The polynomial of degree :math:`n` is

    .. math::

        \tilde{T}_n(x) = T_n(h(x)),

    with :math:`T_n` the Chebyshev polynomial of the first kind on
    :math:`[-1, 1]` and :math:`h(x) = A\,a(x) + B` the map named by
    ``map_id``. :math:`\tilde{T}_n` is a polynomial of degree :math:`n`
    in :math:`a(x)`: in :math:`x` for ``'lin'``, in :math:`e^{-x}` for
    ``'exp'``. The polynomials are orthogonal with the weight
    :math:`w(x) = |h'(x)|/\sqrt{1 - h(x)^2}`,

    .. math::

        \int_a^b dx\, w(x)\, \tilde{T}_n(x)\, \tilde{T}_m(x) =
        \begin{cases}
            \pi & n = m = 0, \\
            \pi/2 & n = m \neq 0, \\
            0 & n \neq m.
        \end{cases}

    Parameters
    ----------
    a, b : float
        Ends of the interval, with ``b > a``. ``b`` may be ``np.inf``
        for the map ``'exp'``.
    map_id : str
        The map, ``'lin'`` or ``'exp'``.

    Attributes
    ----------
    a, b : float
        Ends of the interval.
    map_id : str
        Name of the map.
    map : Map
        The map :math:`h`, with its constants ``map.A`` and ``map.B``.
    h, h_inv : callable
        The map :math:`h` and its inverse, ``map.h`` and ``map.h_inv``.

    Raises
    ------
    ValueError
        If ``map_id`` is unknown, if not ``b > a``, or if ``b`` is
        infinite for ``'lin'``.
    """

    def __init__(self, a: float, b: float, map_id: str) -> None:
        self.a = a
        self.b = b
        self.map_id = map_id
        self.map = get_map(map_id)(a, b)
        self.h = self.map.h
        self.h_inv = self.map.h_inv

    @staticmethod
    def _coeff_standard(n: int) -> np.ndarray:
        r"""
        Standard Chebyshev polynomial coefficients.

        The :math:`t_j^{(n)}` such that
        :math:`T_n(y) = \sum_{j=0}^n t_j^{(n)} y^j`, with
        :math:`y \in [-1, 1]`:

        .. math::

            t_j^{(n)} = (-1)^{(n-j)/2}\, 2^{j-1}\, \frac{2n}{n+j}
            \binom{(n+j)/2}{(n-j)/2}

        for :math:`j \geq 1` and :math:`n - j` even,
        :math:`t_0^{(n)} = (-1)^{n/2}` for :math:`n` even, and 0
        otherwise.

        Parameters
        ----------
        n : int
            Degree.

        Returns
        -------
        np.ndarray
            :math:`t_0^{(n)}, \dots, t_n^{(n)}`, of shape ``(n+1,)``.
        """
        rest = n % 2
        powers = np.arange(n+1)[rest::2]
        even = not bool(rest)

        if even:
            t0 = (-1)**(n/2)
        else:
            t0 = 0

        out = np.array([t0])
        for j in range(1, n+1):
            if j not in powers:
                tj = 0
            else:
                tj = (-1)**((n-j)/2) * 2**(j-1) * n/((n+j)/2) * binom((n+j)/2, (n-j)/2)
            out = np.append(out, tj)
        return out

    def _coeff_standard_matrix(self, n: int) -> np.ndarray:
        r"""
        The :math:`t_j^{(m)}` of :math:`T_0, \dots, T_n`, laid out as
        in :meth:`coeff_matrix`.
        """
        return np.array([
            np.append(self._coeff_standard(k), [0 for i in range(n-k)])
            for k in range(n+1)
        ])

    def coeff(self, n: int) -> np.ndarray:
        r"""
        Coefficients of the polynomial of degree n in powers of a(x).

        Generic shifted Chebyshev polynomial coefficients
        :math:`\tilde{t}_k^{(n)}`, such that

        .. math::

            \tilde{T}_n(x) = \sum_{k=0}^n \tilde{t}_k^{(n)} a(x)^k,

        with :math:`x \in [a, b]` and the map
        :math:`h(x) = A\,a(x) + B`. Expanding
        :math:`T_n(h) = \sum_j t_j^{(n)} h^j` in powers of :math:`a(x)`
        gives

        .. math::

            \tilde{t}_k^{(n)} = A^k \sum_{j=k}^n \binom{j}{k}\,
            t_j^{(n)} B^{j-k},

        with :math:`t_j^{(n)}` the coefficients of :math:`T_n(y)` in
        powers of :math:`y`.

        Parameters
        ----------
        n : int
            Degree.

        Returns
        -------
        np.ndarray
            :math:`\tilde{t}_0^{(n)}, \dots, \tilde{t}_n^{(n)}`, of
            shape ``(n+1,)``.

        Raises
        ------
        ValueError
            If the coefficients overflow, from a degree of a few hundred
            on, depending on the map.

        Notes
        -----
        The terms of the sum alternate in sign. The error stays about
        1e-16 of the largest coefficient, but the small coefficients
        lose their relative precision. Compared with exact values, the
        largest relative error is, for the map ``'exp'`` on
        :math:`[0.5, \infty)`, 1.5e-11 at :math:`n = 15` and 5e-7 at
        :math:`n = 30`, and at :math:`n = 50` some coefficients have no
        correct digit. On :math:`[0.5, 3]` it is 5e-12 at
        :math:`n = 30` for ``'exp'`` and 1.5e-13 for ``'lin'``. To
        evaluate the polynomials, use :meth:`polynomial`.
        """
        A, B = self.map.A, self.map.B
        with _raise_on_overflow(n):
            tn = self._coeff_standard(n)

            out = np.array([])
            for k in range(n+1):
                tk_tilde = A**k * sum(binom(j, k) * tn[j] * B**(j-k) for j in range(k, n+1))
                out = np.append(out, tk_tilde)
        return out

    def coeff_matrix(self, n: int) -> np.ndarray:
        r"""
        Matrix of the coefficients of the polynomials in powers of a(x).

        Parameters
        ----------
        n : int
            Highest degree.

        Returns
        -------
        np.ndarray
            Lower triangular matrix of shape ``(n+1, n+1)``. Row ``m``
            holds the coefficients of :math:`\tilde{T}_m`, as
            :meth:`coeff`: element ``[m, k]`` is
            :math:`\tilde{t}_k^{(m)}`, and 0 for :math:`k > m`.

        Raises
        ------
        ValueError
            If the coefficients overflow; see :meth:`coeff`.
        """
        return np.array([
            np.append(self.coeff(k), [0 for i in range(n-k)])
            for k in range(n+1)
        ])

    def _contains(self, x: float | np.ndarray) -> bool:
        # Not x < a or x > b: nan is outside too.
        return bool(np.all((self.a <= x) & (x <= self.b)))

    def _warn_outside(self, x: float | np.ndarray) -> None:
        # Outside [a, b] the polynomials are defined but not bounded by
        # 1, and a mistake is likely: computed, with a warning. eval
        # raises instead. stacklevel 3 points at the caller of the
        # function returned by polynomial or polynomial_list.
        if not self._contains(x):
            warnings.warn(
                f"x lies outside the domain [{self.a}, {self.b}]",
                stacklevel=3,
            )

    def _polynomial_fun(self, n: int, x: float | np.ndarray) -> float | np.ndarray:
        y = self.map.h(x)
        return eval_chebyt(n, y)

    def polynomial(self, n: int) -> Callable[[float | np.ndarray], float | np.ndarray]:
        r"""
        Chebyshev polynomial of degree n.

        Parameters
        ----------
        n : int
            Degree.

        Returns
        -------
        callable
            The function :math:`x \mapsto \tilde{T}_n(x) = T_n(h(x))`,
            which returns a number or an array of the shape of ``x``.
            Outside :math:`[a, b]`, where :math:`|\tilde{T}_n|` can
            exceed 1, it warns and computes all the same.
        """
        def polynomial_fun(x: float | np.ndarray) -> float | np.ndarray:
            self._warn_outside(x)
            return self._polynomial_fun(n, x)
        return polynomial_fun

    def polynomial_list(self, n: int) -> Callable[[float | np.ndarray], np.ndarray]:
        r"""
        List of Chebyshev polynomials up to degree n.

        Parameters
        ----------
        n : int
            Highest degree.

        Returns
        -------
        callable
            The function
            :math:`x \mapsto [\tilde{T}_0(x), \dots, \tilde{T}_n(x)]`,
            which returns an array of shape ``(n+1, *np.shape(x))``.
            Outside :math:`[a, b]`, where :math:`|\tilde{T}_k|` can
            exceed 1, it warns and computes all the same.
        """
        def polynomial_list_fun(x: float | np.ndarray) -> np.ndarray:
            self._warn_outside(x)
            return np.array([self._polynomial_fun(k, x) for k in range(n+1)])
        return polynomial_list_fun

    def zeros(self, n: int) -> np.ndarray:
        r"""
        Zeros of the Chebyshev polynomial of degree n.

        .. math::

            x_k = h^{-1}\left(\cos\frac{\pi (k + 1/2)}{n}\right),
            \qquad k = 0, \dots, n - 1.

        Parameters
        ----------
        n : int
            Degree.

        Returns
        -------
        np.ndarray
            The :math:`x_k`, of shape ``(n,)``: increasing for the map
            ``'exp'``, decreasing for ``'lin'``.
        """
        zeros_standard = np.cos([(k+0.5)*np.pi/n for k in range(n)])
        # h_inv of an array is an array; np.asarray says so to mypy.
        out = np.asarray(self.h_inv(zeros_standard))
        return out

    def extrema(self, n: int) -> np.ndarray:
        r"""
        Extrema of the Chebyshev polynomial of degree n.

        .. math::

            x_k = h^{-1}\left(\cos\frac{\pi k}{n}\right),
            \qquad k = 0, \dots, n,

        where :math:`\tilde{T}_n(x_k) = (-1)^k`. They include the ends
        of :math:`[a, b]`.

        Parameters
        ----------
        n : int
            Degree, at least 1.

        Returns
        -------
        np.ndarray
            The :math:`x_k`, of shape ``(n+1,)``: from :math:`a` to
            :math:`b` for the map ``'exp'``, from :math:`b` to
            :math:`a` for ``'lin'``. The ends are exactly :math:`a` and
            :math:`b`, ``inf`` for :math:`b = \infty`.

        Raises
        ------
        ValueError
            If ``n < 1``.
        """
        if n < 1:
            raise ValueError(f"extrema needs n >= 1, got {n}.")
        # h_inv(1) and h_inv(-1) give the ends only up to rounding,
        # which can put them just outside [a, b]; for b = inf,
        # h_inv(-1) also warns of log(0). So the ends are set exactly,
        # and only the inner points computed.
        extrema_standard = np.cos([k*np.pi/n for k in range(1, n)])
        inner = np.asarray(self.h_inv(extrema_standard))
        # x_0 is where h = 1: at a if h decreases (exp), at b if it
        # increases (lin).
        if self.map.der_h(self.a) < 0:
            first, last = self.a, self.b
        else:
            first, last = self.b, self.a
        return np.concatenate([[first], inner, [last]])

    @staticmethod
    def _weight_standard(y: float | np.ndarray) -> float | np.ndarray:
        r"""
        Weight of the standard polynomials, :math:`1/\sqrt{1-y^2}`.
        """
        return 1/np.sqrt(1-y**2)

    def weight(self, x: float | np.ndarray) -> float | np.ndarray:
        r"""
        Weight of the scalar product on [a, b].

        .. math::

            w(x) = \frac{|h'(x)|}{\sqrt{1 - h(x)^2}}.

        It diverges, integrably, at :math:`a` and at a finite :math:`b`.

        Parameters
        ----------
        x : float or np.ndarray
            Points in :math:`[a, b]`.

        Returns
        -------
        float or np.ndarray
            :math:`w(x)`, of the shape of ``x``.
        """
        return self._weight_standard(self.h(x)) * np.abs(self.map.der_h(x))

    def project(
        self,
        n: int,
        func: Callable[..., float | np.ndarray],
        *func_args: Any,
        **func_kwargs: Any,
    ) -> float:
        r"""
        Projection of func on the polynomial of degree n.

        .. math::

            \int_a^b dx\, w(x)\, f(x)\, \tilde{T}_n(x)
            = \int_0^\pi d\theta\, f(h^{-1}(\cos\theta))
            \cos(n\theta).

        It is computed with :math:`x = h^{-1}(\cos\theta)`, where
        :math:`\tilde{T}_n(x) = \cos(n\theta)` and
        :math:`w(x)\,|dx| = d\theta`: the weight, which diverges at the
        ends of the interval, cancels.

        Parameters
        ----------
        n : int
            Degree.
        func : callable
            The function :math:`f`, called as
            ``func(x, *func_args, **func_kwargs)`` with one number ``x``
            in :math:`[a, b]` at a time.
        *func_args
            Further arguments of ``func``.
        **func_kwargs
            Keyword arguments of ``func``.

        Returns
        -------
        float
            The integral, by :func:`scipy.integrate.quad` with its
            default tolerances.
        """
        def integrand(theta: float) -> float:
            return func(self.h_inv(np.cos(theta)), *func_args, **func_kwargs) * np.cos(n*theta)

        # The default limit, 50 subdivisions, is too low for the
        # oscillations of cos(n*theta) at large n.
        return quad(integrand, 0, np.pi, limit=1000)[0]

    def scalar_product(self, n: int, m: int) -> float:
        r"""
        Scalar product of two polynomials.

        .. math::

            \int_a^b dx\, w(x)\, \tilde{T}_n(x)\, \tilde{T}_m(x),

        computed by :meth:`project`: :math:`\pi` for :math:`n = m = 0`,
        :math:`\pi/2` for :math:`n = m \neq 0`, and 0 otherwise, up to
        the accuracy of the integral.

        Parameters
        ----------
        n, m : int
            Degrees.

        Returns
        -------
        float
            The scalar product.
        """
        return self.project(n, self.polynomial(m))


class ChebyshevPower:
    r"""
    Power representation of a Chebyshev polynomial.

    The powers of :math:`a(x)` in terms of the polynomials
    :math:`\tilde{T}_k` of ``chebpol``,

    .. math::

        a(x)^m = \sum_{k=0}^m a_k^{(m)}\, \tilde{T}_k(x),

    the inverse of the expansion of :math:`\tilde{T}_k` in powers of
    :math:`a(x)` (:meth:`ChebyshevPolynomials.coeff`).

    Parameters
    ----------
    chebpol : ChebyshevPolynomials
        The polynomials, and their map :math:`h(x) = A\,a(x) + B`.

    Attributes
    ----------
    chebpol : ChebyshevPolynomials
        The polynomials.
    polynomial_list : callable
        ``chebpol.polynomial_list``.
    """

    def __init__(self, chebpol: ChebyshevPolynomials) -> None:
        self.chebpol = chebpol
        self.polynomial_list = chebpol.polynomial_list

    def _power_map(self, Tn: np.ndarray, n: int) -> float | np.ndarray:
        r"""
        Power of the map, h(x)^n, from the polynomials.

        For the map :math:`h(x) = A\,a(x) + B`,

        .. math::

            h(x)^n = 2^{1-n}
            \sum_{\substack{j=0 \\ n-j\ \mathrm{even}}}^n
            \binom{n}{(n-j)/2}\, \tilde{T}_j(x),

        with the :math:`j = 0` term halved.

        Parameters
        ----------
        Tn : np.ndarray
            The polynomials
            :math:`[\tilde{T}_0(x), \tilde{T}_1(x), \dots]`, from
            :meth:`ChebyshevPolynomials.polynomial_list`. Their highest
            degree is ``len(Tn) - 1``, so ``len(Tn)`` must be > ``n``.
        n : int
            The power.

        Returns
        -------
        float or np.ndarray
            :math:`h(x)^n`, of the shape of ``Tn[0]``.
        """
        out = 0
        for j in range(n+1):
            if (n-j) % 2 == 0:
                if j == 0:
                    out += 1/2**(-1+n) * binom(n, (n-j)/2) * Tn[j] / 2
                else:
                    out += 1/2**(-1+n) * binom(n, (n-j)/2) * Tn[j]
        return out

    def power(self, n: int) -> Callable[[float | np.ndarray], float | np.ndarray]:
        r"""
        Power a(x)^n of the variable of the map h(x) = A a(x) + B.

        Parameters
        ----------
        n : int
            The power.

        Returns
        -------
        callable
            The function :math:`x \mapsto a(x)^n`, computed by
            :meth:`power_list` from the Chebyshev polynomials
            :math:`\tilde{T}_0(x), \dots, \tilde{T}_n(x)` of
            :meth:`ChebyshevPolynomials.polynomial_list`. It returns a
            number or an array of the shape of ``x``.
        """
        def power_fun(x: float | np.ndarray) -> float | np.ndarray:
            return self.power_list(n)(x)[n]
        return power_fun

    def power_list(self, n: int) -> Callable[[float | np.ndarray], np.ndarray]:
        r"""
        Powers a(x)^0, ..., a(x)^n of the variable of the map.

        Parameters
        ----------
        n : int
            Highest power.

        Returns
        -------
        callable
            The function :math:`x \mapsto [a(x)^0, \dots, a(x)^n]`,
            computed as
            :math:`a(x)^m = \sum_k a_k^{(m)} \tilde{T}_k(x)` from the
            coefficients of :meth:`coeff_matrix`. It returns an array of
            shape ``(n+1, *np.shape(x))``.

        Raises
        ------
        ValueError
            If the coefficients overflow; see :meth:`coeff_matrix`.
        """
        coeff = self.coeff_matrix(n)

        def power_list_fun(x: float | np.ndarray) -> np.ndarray:
            Tn = self.polynomial_list(n)(x)
            return np.array([
                sum(ak*Tk for ak, Tk in zip(row, Tn))
                for row in coeff
            ])
        return power_list_fun

    def _power_list_loop(self, n: int) -> Callable[[float | np.ndarray], np.ndarray]:
        """
        Same as power_list, with a loop over the powers instead of the
        matrix of coefficients. Kept as a check.
        """
        A, B = self.chebpol.map.A, self.chebpol.map.B

        def power_list_fun(x: float | np.ndarray) -> np.ndarray:
            Tn = self.polynomial_list(n)(x)
            # (Aa)^m is h^m minus the lower powers in (Aa+B)^m
            Aa: list[float | np.ndarray] = []
            for m in range(n+1):
                lower = sum(binom(m, k) * Aa[k] * B**(m-k) for k in range(m))
                Aa.append(self._power_map(Tn, m) - lower)
            return np.array([Aa[m]/A**m for m in range(n+1)])
        return power_list_fun

    def coeff_matrix(self, n: int) -> np.ndarray:
        r"""
        Coefficients of the powers up to a(x)^n in the polynomials.

        Given the map :math:`h(x) = A\,a(x) + B`, the matrix
        :math:`M_{mk} = a_k^{(m)}` of

        .. math::

            a(x)^m = \sum_{k=0}^m a_k^{(m)}\, \tilde{T}_k(x),

        computed as :math:`M = DH` from

        .. math::

            a^i = \frac{(h - B)^i}{A^i} = \sum_m D_{im}\, h^m, \qquad
            h^m = \sum_j H_{mj}\, \tilde{T}_j,

        with :math:`D_{im} = \binom{i}{m} (-B)^{i-m}/A^i` and
        :math:`H_{mj} = 2^{1-m} \binom{m}{(m-j)/2}` for :math:`m - j`
        even, halved for :math:`j = 0`, and 0 otherwise. :math:`M` is
        the inverse of :meth:`ChebyshevPolynomials.coeff_matrix`.

        Parameters
        ----------
        n : int
            Highest power.

        Returns
        -------
        np.ndarray
            Lower triangular matrix of shape ``(n+1, n+1)``. Row ``m``
            holds the coefficients of :math:`a(x)^m`: element ``[m, k]``
            is :math:`a_k^{(m)}`, and 0 for :math:`k > m`.

        Raises
        ------
        ValueError
            If the coefficients overflow, from a power of a few hundred
            on, depending on the map.
        """
        A, B = self.chebpol.map.A, self.chebpol.map.B
        D = np.zeros(shape=(n+1, n+1))  # a^i = (h-B)^i/A^i = sum_m D[i,m] h^m
        H = np.zeros(shape=(n+1, n+1))  # h^m = sum_j H[m,j] T_j
        with _raise_on_overflow(n):
            for i in range(n+1):
                for j in range(i+1):
                    D[i, j] = binom(i, j) * (-B)**(i-j) / A**i
                    if (i-j) % 2 == 0:
                        H[i, j] = 2.0**(1-i) * binom(i, (i-j)/2)
                H[i, 0] /= 2
            return D @ H

    def coeff(self, n: int) -> np.ndarray:
        r"""
        Coefficients of the power a(x)^n in the polynomials.

        Given the map :math:`h(x) = A\,a(x) + B`, the coefficients of

        .. math::

            a(x)^n = \sum_{k=0}^n a_k^{(n)}\, \tilde{T}_k(x).

        Parameters
        ----------
        n : int
            The power.

        Returns
        -------
        np.ndarray
            :math:`a_0^{(n)}, \dots, a_n^{(n)}`, of shape ``(n+1,)``:
            row ``n`` of :meth:`coeff_matrix`.

        Raises
        ------
        ValueError
            If the coefficients overflow; see :meth:`coeff_matrix`.
        """
        mat = self.coeff_matrix(n)
        return mat[n]


class ChebyshevApprox:
    r"""
    Chebyshev approximation of a function on [a, b].

    The truncated Chebyshev series of order :math:`n`,

    .. math::

        f(x) \approx f_n(x) = \frac{c_0}{2}
        + \sum_{k=1}^n c_k\, \tilde{T}_k(x), \qquad
        c_k = \frac{2}{\pi} \int_a^b dx\, w(x)\, f(x)\, \tilde{T}_k(x),

    with the polynomials :math:`\tilde{T}_k` and the weight :math:`w`
    of ``chebpol``.

    Parameters
    ----------
    chebpol : ChebyshevPolynomials
        The polynomials.
    func : callable
        The function :math:`f`, called as
        ``func(x, *func_args, **func_kwargs)``: with one number ``x`` at
        a time by :meth:`coeff`, and with ``x`` as given to
        :meth:`diff_function`.
    *func_args
        Further arguments of ``func``.
    **func_kwargs
        Keyword arguments of ``func``.

    Attributes
    ----------
    chebpol : ChebyshevPolynomials
        The polynomials.
    a, b : float
        Ends of the interval, those of ``chebpol``.
    func_internal : callable
        :math:`f` as a function of ``x`` alone,
        ``func(x, *func_args, **func_kwargs)``.
    """

    def __init__(
        self,
        chebpol: ChebyshevPolynomials,
        func: Callable[..., float | np.ndarray],
        *func_args: Any,
        **func_kwargs: Any,
    ) -> None:
        self.chebpol = chebpol
        self.a = self.chebpol.a
        self.b = self.chebpol.b

        def func_internal(x: float | np.ndarray) -> float | np.ndarray:
            return func(x, *func_args, **func_kwargs)
        self.func_internal = func_internal

        # c_0, c_1, ... computed so far. Each c_k is its own integral,
        # so a higher order only adds to them, and they are the same
        # bit for bit as computed anew.
        self._coeff: list[float] = []

    def coeff(self, n: int) -> np.ndarray:
        r"""
        Calculate coefficients of the approximation.

        The coefficients of the series up to order :math:`n`,

        .. math::

            c_k = \frac{2}{\pi} \int_a^b dx\, w(x)\, f(x)\,
            \tilde{T}_k(x),

        by :meth:`ChebyshevPolynomials.project`. :math:`c_0` is
        returned before the factor 1/2 of the series.

        Parameters
        ----------
        n : int
            Order of the approximation.

        Returns
        -------
        np.ndarray
            :math:`c_0, \dots, c_n`, of shape ``(n+1,)``: a new array at
            each call.

        Notes
        -----
        Each :math:`c_k` is computed once per instance and kept: a
        higher order computes only the new ones, and the results are
        the same, bit for bit.
        """
        # Only the c_k not computed yet: observables for several
        # channels or orders cost no new integrals.
        for k in range(len(self._coeff), n+1):
            self._coeff.append(2/np.pi * self.chebpol.project(k, self.func_internal))
        # A new array, so that changing it does not change the cache.
        return np.array(self._coeff[:n+1])

    def coeff_bar(self, n: int) -> np.ndarray:
        r"""
        Coefficients of the approximation in powers of a(x).

        The approximation of order :math:`n` as a polynomial in
        :math:`a(x)`,

        .. math::

            f_n(x) = \sum_{k=0}^n \bar{c}_k\, a(x)^k, \qquad
            \bar{c}_k = \sum_{j=k}^n c'_j\, \tilde{t}_k^{(j)},

        with :math:`c'_0 = c_0/2`, :math:`c'_j = c_j` otherwise, and
        the :math:`\tilde{t}_k^{(j)}` of
        :meth:`ChebyshevPolynomials.coeff_matrix`.

        Parameters
        ----------
        n : int
            Order of the approximation.

        Returns
        -------
        np.ndarray
            :math:`\bar{c}_0, \dots, \bar{c}_n`, of shape ``(n+1,)``.

        Raises
        ------
        ValueError
            If the :math:`\tilde{t}_k^{(j)}` overflow.

        Notes
        -----
        The sum in powers of :math:`a(x)` loses precision fast as
        :math:`n` grows. For :math:`f(x) = e^{-x}/(1 + e^{(x-1.5)/0.2})`
        with the map ``'exp'`` on :math:`[0.5, \infty)`, it differs from
        :meth:`eval` by up to 7e-13 at :math:`n = 10`, 2e-7 at
        :math:`n = 20`, and 0.2 at :math:`n = 30`, for
        :math:`0.5 \leq x \leq 4`. To evaluate :math:`f_n`, use
        :meth:`eval`.
        """
        c = self.coeff(n)
        c = np.concatenate([[c[0]/2], c[1:]])
        tn_mat = self.chebpol.coeff_matrix(n).T

        cbar = np.empty(n+1)
        for k in range(n+1):
            tk = tn_mat[k]
            cbar[k] = sum(c[j]*tk[j] for j in range(k, n+1))
        return cbar

    def eval(self, n: int, x: float | np.ndarray) -> float | np.ndarray:
        r"""
        Evaluate the Chebyshev approximation of order n at the points x.

        The approximation of ``func``,

        .. math::

            f_n(x) = \frac{c_0}{2} + \sum_{k=1}^n c_k\, \tilde{T}_k(x).

        Parameters
        ----------
        n : int
            Order of the approximation.
        x : float or np.ndarray
            Points in :math:`[a, b]`.

        Returns
        -------
        float or np.ndarray
            :math:`f_n(x)`, of the shape of ``x``.

        Raises
        ------
        ValueError
            If any ``x`` lies outside :math:`[a, b]`.
        """
        x = np.asarray(x)
        if not self.chebpol._contains(x):
            raise ValueError(f"x must lie in [a, b] = [{self.a}, {self.b}].")

        coeff = self.coeff(n)
        coeff = np.concatenate([[coeff[0]/2], coeff[1:]])
        Tn = self.chebpol.polynomial_list(n)(x)
        return sum(ck*Tk for ck, Tk in zip(coeff, Tn))

    def diff_function(self, n: int, x: float | np.ndarray) -> float | np.ndarray:
        r"""
        Error of the approximation of order n at the points x.

        Parameters
        ----------
        n : int
            Order of the approximation.
        x : float or np.ndarray
            Points in :math:`[a, b]`, passed to ``func`` as they are.

        Returns
        -------
        float or np.ndarray
            :math:`f(x) - f_n(x)`, of the shape of ``x``.

        Raises
        ------
        ValueError
            If any ``x`` lies outside :math:`[a, b]`.
        """
        return self.func_internal(x) - self.eval(n, x)
