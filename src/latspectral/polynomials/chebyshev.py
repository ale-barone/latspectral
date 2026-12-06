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
    """Generic shifted Chebyshev polynomial in [a, b]."""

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
        Standard Chebyshev polynomial coefficients t_k, s.t.
        T_n(x) = \sum_k t_k x^k, with x \in [-1, 1].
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
        return np.array([
            np.append(self._coeff_standard(k), [0 for i in range(n-k)])
            for k in range(n+1)
        ])

    def coeff(self, n: int) -> np.ndarray:
        r"""
        Generic shifted Chebyshev polynomial coefficients \tilde{t}_k,
        s.t. \tilde{T}_n(x) = \sum_k \tilde{t}_k a(x)^k, with
        x \in [a, b] and the map h(x) = Aa(x) + B.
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
        return np.array([
            np.append(self.coeff(k), [0 for i in range(n-k)])
            for k in range(n+1)
        ])

    def _polynomial_fun(self, n: int, x: float | np.ndarray) -> float | np.ndarray:
        y = self.map.h(x)
        return eval_chebyt(n, y)

    def polynomial(self, n: int) -> Callable[[float | np.ndarray], float | np.ndarray]:
        """Chebyshev polynomial of degree n."""
        def polynomial_fun(x: float | np.ndarray) -> float | np.ndarray:
            return self._polynomial_fun(n, x)
        return polynomial_fun

    def polynomial_list(self, n: int) -> Callable[[float | np.ndarray], np.ndarray]:
        """List of Chebyshev polynomials up to degree n."""
        def polynomial_list_fun(x: float | np.ndarray) -> np.ndarray:
            return np.array([self._polynomial_fun(k, x) for k in range(n+1)])
        return polynomial_list_fun

    def zeros(self, n: int) -> np.ndarray:
        """Zeros of the Chebyshev polynomial of degree n."""
        zeros_standard = np.cos([(k+0.5)*np.pi/n for k in range(n)])
        # h_inv of an array is an array; np.asarray says so to mypy.
        out = np.asarray(self.h_inv(zeros_standard))
        return out

    def extrema(self, n: int) -> np.ndarray:
        """Extrema of the Chebyshev polynomial of degree n."""
        extrema_standard = np.cos([k*np.pi/n for k in range(n+1)])
        out = np.asarray(self.h_inv(extrema_standard))
        return out

    @staticmethod
    def _weight_standard(y: float | np.ndarray) -> float | np.ndarray:
        r"""Weight of the standard polynomials, 1/\sqrt{1-y^2}."""
        return 1/np.sqrt(1-y**2)

    def weight(self, x: float | np.ndarray) -> float | np.ndarray:
        r"""
        Weight of the scalar product on [a, b],
        w(x) = |h'(x)| / \sqrt{1-h(x)^2}.
        """
        return self._weight_standard(self.h(x)) * np.abs(self.map.der_h(x))

    def project(self, n: int, func: Callable[..., float | np.ndarray], *func_args: Any) -> float:
        r"""
        Projection of func on the polynomial of degree n,
        \int_a^b dx w(x) f(x) \tilde{T}_n(x).
        It is computed with x = h^{-1}(cos(theta)), where
        \tilde{T}_n(x) = cos(n*theta) and w(x) |dx| = dtheta: the
        weight, which diverges at the ends of the interval, cancels.
        """
        def integrand(theta: float) -> float:
            return func(self.h_inv(np.cos(theta)), *func_args) * np.cos(n*theta)

        # The default limit, 50 subdivisions, is too low for the
        # oscillations of cos(n*theta) at large n.
        return quad(integrand, 0, np.pi, limit=1000)[0]

    def scalar_product(self, n: int, m: int) -> float:
        r"""
        Scalar product of two polynomials,
        \int_a^b dx w(x) \tilde{T}_n(x) \tilde{T}_m(x).
        """
        return self.project(n, self.polynomial(m))


class ChebyshevPower:
    """Power representation of a Chebyshev polynomial."""

    def __init__(self, chebpol: ChebyshevPolynomials) -> None:
        self.chebpol = chebpol
        self.polynomial_list = chebpol.polynomial_list

    def _power_map(self, Tn: np.ndarray, n: int) -> float | np.ndarray:
        """
        Power representation of the Chebyshev polynomial. Given a map
        h(x) = Aa(x) + B, this function returns h(x)^n.
        It takes the polynomial list from ChebyshevPolynomials
        as a numpy.ndarray Tn = array([T_0, T_1, ..., T_n]).
        NB: The highest degree of the Chebyshev polynomials in 'Tn' is
        n_max = len(Tn)-1. Hence, len(Tn) must be > n.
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
        """
        Given the map h(x) = Aa(x) + B, this function returns
        the function a(x)^n, computed from the array of Chebyshev
        polynomials Tn=[T0, T1, ..., Tn] obtained from
        ChebyshevPolynomials.
        """
        def power_fun(x: float | np.ndarray) -> float | np.ndarray:
            return self.power_list(n)(x)[n]
        return power_fun

    def power_list(self, n: int) -> Callable[[float | np.ndarray], np.ndarray]:
        r"""
        Given the map h(x) = Aa(x) + B, this function returns
        the function [a(x)^0, a(x), ..., a(x)^n], computed as
        a(x)^m = \sum_k a_k^{(m)} \tilde{T}_k(x) from the coefficients
        of coeff_matrix.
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
        Given a map h(x) = Aa(x) + B and its power representation
        a(x), this function computes the matrix of coefficients
        [[a_0^{(0)}, ...], [a_0^{(1)}, ...], ..., [a_0^{(n)}, ...]] of
        a(x)^n = \sum_k a_k^{(n)} \tilde{T}_k(x)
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
        Given a map h(x) = Aa(x) + B and its power representation
        a(x), this function computes the coefficients of
        a(x)^n = \sum_k a_k^{(n)} \tilde{T}_k(x)
        """
        mat = self.coeff_matrix(n)
        return mat[n]


class ChebyshevApprox:

    def __init__(
        self,
        chebpol: ChebyshevPolynomials,
        func: Callable[..., float | np.ndarray],
        *func_args: Any,
    ) -> None:
        self.chebpol = chebpol
        self.a = self.chebpol.a
        self.b = self.chebpol.b

        def func_internal(x: float | np.ndarray) -> float | np.ndarray:
            return func(x, *func_args)
        self.func_internal = func_internal

        # c_0, c_1, ... computed so far. Each c_k is its own integral,
        # so a higher order only adds to them, and they are the same
        # bit for bit as computed anew.
        self._coeff: list[float] = []

    def coeff(self, n: int) -> np.ndarray:
        """Calculate coefficients of the approximation."""
        # Only the c_k not computed yet: observables for several
        # channels or orders cost no new integrals.
        for k in range(len(self._coeff), n+1):
            self._coeff.append(2/np.pi * self.chebpol.project(k, self.func_internal))
        # A new array, so that changing it does not change the cache.
        return np.array(self._coeff[:n+1])

    def coeff_bar(self, n: int) -> np.ndarray:
        """Coefficients of the approximation in powers of a(x)."""
        c = self.coeff(n)
        c = np.concatenate([[c[0]/2], c[1:]])
        tn_mat = self.chebpol.coeff_matrix(n).T

        cbar = np.empty(n+1)
        for k in range(n+1):
            tk = tn_mat[k]
            cbar[k] = sum(c[j]*tk[j] for j in range(k, n+1))
        return cbar

    def eval(self, n: int, x: float | np.ndarray) -> float | np.ndarray:
        """
        Evaluate the Chebyshev approximation of order n of the function
        func at the points x.
        """
        x = np.asarray(x)
        if not np.all((self.a <= x) & (x <= self.b)):
            raise ValueError(f"x must lie in [a, b] = [{self.a}, {self.b}].")

        coeff = self.coeff(n)
        coeff = np.concatenate([[coeff[0]/2], coeff[1:]])
        Tn = self.chebpol.polynomial_list(n)(x)
        return sum(ck*Tk for ck, Tk in zip(coeff, Tn))

    def diff_function(self, n: int, x: float | np.ndarray) -> float | np.ndarray:
        return self.func_internal(x) - self.eval(n, x)
