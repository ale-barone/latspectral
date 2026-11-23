import numpy as np
import inspect
from scipy.special import eval_chebyt as chebStandard
from scipy.integrate import quad
from scipy.special import binom 

class _map:
    """Map h: [a, b] -> [-1, 1] in the form h(x) = Aa(x) + B."""

    class lin:
        def __init__(self, a, b):
            self.a = a
            self.b = b
            self.A = 2/(b-a)
            self.B = -(b+a)/(b-a)
            
            def h(x):
                """
                Linear map h: [a, b] -> [-1, 1]
                h(x) = 2x/(b-a) - (b+a)/(b-a)
                """
                # assert(self.a<=x<=self.b), "x=" + str(x) +" is not in [a,b]=[" + str(self.a) + "," + str(self.b) + "]"
                return self.A*x + self.B
            self.h = h

            def der_h(x):
                return self.A
            self.der_h = der_h

            def h_inv(y):
                """Inverse of map h."""
                return 1/self.A*y - self.B/self.A  
            self.h_inv = h_inv
    
    class exp:
        def __init__(self, a, b): 
            if not b=='inf': assert(b>a)
            self.a = a
            self.b = b
            if b=='inf':
                self.A = + 2 / np.exp(-a)
                self.B = - self.A*(np.exp(-a)) / 2
            else:
                self.A = 2 / (np.exp(-a)-np.exp(-b)) 
                self.B = -(np.exp(-a)+np.exp(-b)) / (np.exp(-a)-np.exp(-b))
        
            def h(x):
                """
                Exponential map h: [a, b] -> [-1, 1]
                h(x) = 2x/(exp(-a)-exp(-b) -(exp(-a)+exp(-b)) / (exp(-a)-exp(-b))
                """
                return self.A*np.exp(-x) + self.B
            self.h = h

            def der_h(x):
                return -self.A*np.exp(-x)
            self.der_h = der_h

            def h_inv(x):
                return -np.log((x-self.B)/self.A)  
            self.h_inv = h_inv

def _get_inner_classes(cls):
    return [inner for inner in dir(cls) 
            if inspect.isclass(getattr(cls, inner))
            and not inner == '__class__']

def get_map(mapID: str) -> _map:
    list_map = _get_inner_classes(_map)
    if mapID not in list_map:
        raise ValueError(f"Map '{mapID}' not available. Defined map are {list_map}")
    map = getattr(_map, mapID)
    return map


class ChebPol:
    """Generic shifted Chebyshev polynomial in [a, b]."""

    def __init__(self, a: float, b: float, mapID: str):
        if not b=='inf': assert(b>a)
        self.a = a
        self.b = b
        self.mapID = mapID
        map = get_map(mapID)
        self.map = map(a, b)
        self.h = self.map.h 
        self.h_inv = self.map.h_inv

    @staticmethod
    def _coeff_standard(n):
        """
        Standard Chebhyshev polynomial coefficients t_k, s.t.
        T_n = \sum_k t_k x^k, with x \in [-1,1].
        """
        rest   = n%2
        powers = np.arange(n+1)[rest::2]
        even   = not bool(rest)
        
        if even: t0 = (-1)**(n/2)
        else: t0 = 0
        
        out = np.array([t0])
        for j in range(1, n+1):
            if not j in powers:
                tj = 0
            else:
                tj = (-1)**((n-j)/2) * 2**(j-1) * n/((n+j)/2) * binom((n+j)/2, (n-j)/2)        
            out = np.append(out, tj)
        return out

    def _coeff_standard_matrix(self, n):
        return np.array([np.append(self._coeff_standard(k), [0 for i in range(n-k)] ) for k in range(n+1)])

    def coeff(self, n):
        """
        Generic shifted Chebhyshev polynomial coefficients \tilde{t}_k, s.t.
        \tilde{T}_n = \sum_k \tilde{t}_k x^k, with x \in [a, b].
        """
        A, B = self.map.A, self.map.B
        tn = self._coeff_standard(n)
        
        out = np.array([])
        for k in range(n+1):
            tk_tilde = A**k * sum( binom(j, k) * tn[j] * B**(j-k) for j in range(k, n+1) )
            out = np.append(out, tk_tilde)        
        return out

    def _pascal_matrix(self, n):
        c = np.zeros(shape=(n+1, n+1))
        for i in range(n+1):
            for j in range(i+1):
                c[i,j] = binom(i, j)
        return c

    def _boh_c(self, n):
        A, B = self.map.A, self.map.B
        c = np.zeros(shape=(n+1, n+1))
        for i in range(n+1):
            for j in range(i+1):
                c[i,j] = A**j * B**(i-j) * binom(i, j)
        
        return c

    def _cross_check_coeff(self, n):
        A, B = self.map.A, self.map.B
        c = np.zeros(shape=(n+1, n+1))
        tn_matrix = np.zeros(shape=(n+1, n+1))
        for i in range(n+1):
            tn_matrix[i] = np.append(self._coeff_standard(i), np.zeros(n-i))
            for j in range(i+1):
                c[i,j] = A**j * B**(i-j) * binom(i, j)
        
        return tn_matrix@c
    
    def _cross_check_coeff_pascal(self, n):
        A, B = self.map.A, self.map.B
        Adiag = np.diag(np.array([(A/B)**i for i in range(n+1)]))
        Bdiag = np.diag(np.array([(B)**i for i in range(n+1)]))
        P  = self._pascal_matrix(n)
        tn_matrix = np.zeros(shape=(n+1, n+1))
        for i in range(n+1):
            tn_matrix[i] = np.append(self._coeff_standard(i), np.zeros(n-i))

        return tn_matrix@Bdiag@P@Adiag

    def _BPA(self, n):
        A, B = self.map.A, self.map.B
        Adiag = np.diag(np.array([(A/B)**i for i in range(n+1)]))
        Bdiag = np.diag(np.array([(B)**i for i in range(n+1)]))
        P  = self._pascal_matrix(n)
        return Bdiag@P@Adiag


    def _cross_check_coeff_power(self, n):
        A, B = self.map.A, self.map.B
        c = np.zeros(shape=(n+1, n+1))
        tn_matrix = np.zeros(shape=(n+1, n+1))
        for i in range(n+1):
            tn_matrix[i] = np.append(self._coeff_standard(i), np.zeros(n-i))
            for j in range(i+1):
                c[i,j] = A**j * B**(i-j) * binom(i, j)
        
        return np.linalg.inv(c)@np.linalg.inv(tn_matrix)

    def coeff_matrix(self, n):
        return np.array([np.append(self.coeff(k), [0 for i in range(n-k)] ) for k in range(n+1)])

    def _pol_fun(self, n: int, x: float):
        #assert(self.a<=x<=self.b), f"'x' must be in the interval [a, b]=[{self.a}, {self.b}]."
        y = self.map.h(x)
        return chebStandard(n, y)

    def pol(self, n: int): 
        """Chebyshev polynomial of degree n."""
        def pol_fun(x):
            return self._pol_fun(n, x)
        return pol_fun
        
    def pol_list(self, n: int):
        """List of Chebyshev polynomial up to degree n."""
        def pol_list_fun(x):
            return np.array([self._pol_fun(k, x) for k in range(n+1)]) 
        return pol_list_fun
    
    def zeros(self, n: int):
        """Zeros of the Chebyshev polynomial of degree n."""
        zeros_standard = np.cos([(k+0.5)*np.pi/(n) for k in range(n)])
        out = self.h_inv(zeros_standard)
        return out
    
    def extrema(self, n: int):
        """Extrema of the Chebyshev polynomial of degree n."""
        extrema_standard = np.cos([k*np.pi/n for k in range(n+1)])
        out = self.h_inv(extrema_standard)
        return out


def _standard_weight(x):
    return 1/np.sqrt(1-x**2)

def weight(a, b , mapID):
    map = get_map(mapID)
    map = map(a, b)
    def func(x):
        h = map.h
        der_h = map.der_h
        out = _standard_weight(h(x)) * np.abs(der_h(x))
        return out
    return func

def scalar_product(chebPol, n, m):
    a, b = (chebPol.a, chebPol.b)
    mapID = chebPol.mapID
    chebPol_n = chebPol.pol(n)
    chebPol_m = chebPol.pol(m)
    omega = weight(a, b, mapID)

    def product(x):
        return chebPol_n(x)*chebPol_m(x)*omega(x)
    
    out = quad(product, a, b)[0]

    if out < 1e-10:
        out = 0
    return out

def project(chebPol, n, func, *func_args):
    a, b = (chebPol.a, chebPol.b)
    chebPol_n = chebPol.pol(n)
    mapID = chebPol.mapID
    omega = weight(a, b, mapID)

    def func_internal(x):
        return func(x, *func_args)
    def integrand(x):
        return func_internal(x)*chebPol_n(x)*omega(x)
    
    out = quad(integrand, a, b)[0]
    return out

class ChebPower:
    """Power representation of a Chebyshev polynomial."""

    def __init__(self, ChebPol):
        self.ChebPol = ChebPol
        self.pol_list = ChebPol.pol_list
    
    def _power_map(self, n):
        """
        Power representation of the Chebyshev polynomial. Given a map
        h(x) = Aa(x) + B, this function returns (h(x)^n)
        It takes the polynomial list from ChebPol
        as a numpy.ndarray Tn = array([T_0, T_1, ..., T_n]).
        NB: The highest degree of Chebyshev polynomial in 'Tn' is n_max=len(Tn)-1.
        Hence, len(Tn) must be > than 'n'.
        """  
        Tn = self.pol_list(n)
        out=0
        for j in range(n+1):
            if (n-j)%2==0:
                if j==0:
                    out += 1/2**(-1+n) * binom(n, (n-j)/2) * Tn[j] /2
                else:
                    out += 1/2**(-1+n) * binom(n, (n-j)/2) * Tn[j] 
        return out

    def power(self, n):
        """
        Given the map h(x) = Aa(x) + B, this function returns
        a(x)^n given the array of Chebyshev polynomial
        Tn=[T0, T1, ..., Tn].
        """
        A, B = self.ChebPol.A, self.ChebPol.B
        Tn = self.ChebPol.pol_list(n)
        # def of A(x) (it probably doesn't make sense to have it on his own)
        def Ax(Tn, n):  
            Tn = Tn[:n+1]
            if n==0:
                out = 1
            else:
                out = self.ChebPol.pn(Tn, n) - sum(binom(n,k) * Ax(Tn[:(k+1)], k) * B**(n-k)  for k in range(n))
            return out
        return Ax(Tn, n)/A**n

    def power_list(self, n):
        """
        Given the map h(x) = Aa(x) + B, this function returns
        the numpy.ndarray [a(x)^0, a(x), ..., a(x)^n] given the array
        of Chebyshev polynomial Tn=[T0, T1, ..., Tn] obtained from ChebPol.
        """
        out = np.array([])
        for d in range(n+1):
            out = np.append(out, self.power(d))
        return out
    
    def coeff_matrix(self, n):
        """
        Given a map h(x) = Aa(x) + B and its power represantation
        a(x), this function computes the matrix coefficients of
        [ [a_1^{(0)}, ...], [a_0^{(1)},], ..., [a_0^{(n)}, ...] ]
        a(x)^n = \sum_k a_k^{(n)} \tilde{T}_k(x)
        """
        inv = self.ChebPol.coeff_matrix(n)
        mat = np.linalg.inv(inv)
        return mat 

    def coeff(self, n):
        """
        Given a map h(x) = Aa(x) + B and its power represantation
        a(x), this function computes the coefficients of
        a(x)^n = \sum_k a_k^{(n)} \tilde{T}_k(x)
        """
        mat = self.coeff_matrix(n)
        return mat[n]


class ChebApp:

    def __init__(self, ChebPol, func, *func_args):
        self.ChebPol = ChebPol
        self.a = self.ChebPol.a
        self.b = self.ChebPol.b
        self.h_inv = self.ChebPol.h_inv

        def func_internal(x):
            return func(x, *func_args)
        self.func_internal = func_internal

    def coeff(self, n: int):
        """Calculate coefficients of the approximation."""
        def integrand(theta, k):
            return  2/np.pi * self.func_internal(self.h_inv(np.cos(theta))) * np.cos(k*theta)
        out = np.array([quad(integrand, 0, np.pi, args=k)[0] for k in range(n+1)])
        return out
    
    def coeff_bar(self, n):
        """Coefficients of the approximation in base variable 'x'."""
        c = self.coeff(n) 
        c = np.concatenate([[c[0]/2], c[1:]])
        tn_mat = self.ChebPol.coeff_matrix(n).T
        
        cbar = np.empty(n+1)
        for k in range(n+1):
            tk = tn_mat[k]
            cbar[k] = sum(c[j]*tk[j] for j in range(k, n+1))
        return cbar
   
    def eval(self, n: int, x: np.ndarray):
        # FIXME: speed me up, avoid appending
        """
        Evaluate Chebyshev approximation of order n at the points x
        of the function func.
        """
        coeff = self.coeff(n)
        coeff = np.concatenate([[coeff[0]/2], coeff[1:]])
        Sn_a = np.array([])
        for v in x:
            if self.b=='inf':
                assert(self.a <= v)
            else:
                assert(self.a <= v <= self.b)
            Sn = 0
            # TODO: could probably reimplement this using tensordot
            for k, c in enumerate(coeff):
                Sn += c*self.ChebPol.pol(k)(v)
            Sn_a = np.append(Sn_a, Sn)
        return Sn_a

    def diff_function(self, n: int, x):
        coeff = self.coeff(n)
        coeff = np.concatenate([[coeff[0]/2], coeff[1:]])
        app = np.sum(coeff*self.ChebPol.pol(n)(x))
        return self.func_internal(x)-app
