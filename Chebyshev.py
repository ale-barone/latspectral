import numpy as np
import inspect
from scipy.special import eval_chebyt as chebStandard
from scipy.integrate import quad

class _map:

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


class chebPol:
    """Approximate a function with Chebyshev polynomial."""

    def __init__(self, a: float, b: float, mapID: str):
        assert(b>a)
        self.a = a
        self.b = b
        map = get_map(mapID)
        self.map = map(a, b)
        self.h = self.map.h 
        self.h_inv = self.map.h_inv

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

class chebApp:

    def __init__(self, chebPol, func, *func_args):
        self.chebPol = chebPol
        self.a = self.chebPol.a
        self.b = self.chebPol.b
        self.h_inv = self.chebPol.h_inv

        def func_internal(x):
            return func(x, *func_args)
        self.func_internal = func_internal

    def coeff(self, n: int):
        """Calculate coefficients of the approximation."""
        def integrand(theta, k):
            return  2/np.pi * self.func_internal(self.h_inv(np.cos(theta))) * np.cos(k*theta)
        out = [quad(integrand, 0, np.pi, args=k)[0] for k in range(n+1)] 
        return out
 
    
    def eval(self, n: int, x: np.ndarray):
        coeff = self.coeff(n)
        coeff = np.concatenate([[coeff[0]/2], coeff[1:]])
        Sn_a = np.array([])
        for v in x:
            if self.b=='inf':
                assert(self.a <= v)
            else:
                assert(self.a <= v <= self.b)
            Sn = 0
            for k, c in enumerate(coeff):
                Sn += c*self.chebPol.pol(k)(v)
            Sn_a = np.append(Sn_a, Sn)
        return Sn_a



