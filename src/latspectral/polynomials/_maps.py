from abc import ABC, abstractmethod

import numpy as np


class Map(ABC):
    """Map h: [a, b] -> [-1, 1] in the form h(x) = Aa(x) + B."""

    def __init__(self, a, b):
        self.a = a
        self.b = b

    @abstractmethod
    def h(self, x): ...

    @abstractmethod
    def der_h(self, x): ...

    @abstractmethod
    def h_inv(self, y):
        """Inverse of map h."""


class LinMap(Map):

    def __init__(self, a, b):
        super().__init__(a, b)
        self.A = 2/(b-a)
        self.B = -(b+a)/(b-a)

    def h(self, x):
        """
        Linear map h: [a, b] -> [-1, 1]
        h(x) = 2x/(b-a) - (b+a)/(b-a)
        """
        return self.A*x + self.B

    def der_h(self, x):
        return self.A

    def h_inv(self, y):
        """Inverse of map h."""
        return 1/self.A*y - self.B/self.A


class ExpMap(Map):

    def __init__(self, a, b):
        if not b=='inf': assert(b>a)
        super().__init__(a, b)
        if b=='inf':
            self.A = + 2 / np.exp(-a)
            self.B = - self.A*(np.exp(-a)) / 2
        else:
            self.A = 2 / (np.exp(-a)-np.exp(-b))
            self.B = -(np.exp(-a)+np.exp(-b)) / (np.exp(-a)-np.exp(-b))

    def h(self, x):
        """
        Exponential map h: [a, b] -> [-1, 1]
        h(x) = 2x/(exp(-a)-exp(-b) -(exp(-a)+exp(-b)) / (exp(-a)-exp(-b))
        """
        return self.A*np.exp(-x) + self.B

    def der_h(self, x):
        return -self.A*np.exp(-x)

    def h_inv(self, y):
        return -np.log((y-self.B)/self.A)


_MAPS = {
    'exp': ExpMap,
    'lin': LinMap,
}


def get_map(mapID: str) -> type[Map]:
    if mapID not in _MAPS:
        raise ValueError(f"Map '{mapID}' not available. Defined map are {list(_MAPS)}")
    return _MAPS[mapID]
