from abc import ABC, abstractmethod

import numpy as np



class Map(ABC):
    """Map h: [a, b] -> [-1, 1] in the form h(x) = Aa(x) + B."""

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
    def h(self, x: float | np.ndarray) -> float | np.ndarray: ...

    @abstractmethod
    def der_h(self, x: float | np.ndarray) -> float | np.ndarray: ...

    @abstractmethod
    def h_inv(self, y: float | np.ndarray) -> float | np.ndarray:
        """Inverse of map h."""


class LinMap(Map):

    def __init__(self, a: float, b: float) -> None:
        if np.isinf(b):
            raise ValueError(f"The linear map needs a finite b, got b={b}.")
        super().__init__(a, b)
        self.A = 2/(b-a)
        self.B = -(b+a)/(b-a)

    def h(self, x: float | np.ndarray) -> float | np.ndarray:
        """
        Linear map h: [a, b] -> [-1, 1]
        h(x) = 2x/(b-a) - (b+a)/(b-a)
        """
        return self.A*x + self.B

    def der_h(self, x: float | np.ndarray) -> float | np.ndarray:
        return self.A

    def h_inv(self, y: float | np.ndarray) -> float | np.ndarray:
        """Inverse of map h."""
        return 1/self.A*y - self.B/self.A


class ExpMap(Map):

    def __init__(self, a: float, b: float) -> None:
        super().__init__(a, b)
        ea, eb = np.exp(-a), np.exp(-b)  # eb = 0 for b = np.inf
        self.A = 2 / (ea - eb)
        self.B = -(ea + eb) / (ea - eb)

    def h(self, x: float | np.ndarray) -> float | np.ndarray:
        """
        Exponential map h: [a, b] -> [-1, 1]
        h(x) = 2exp(-x)/(exp(-a)-exp(-b))
               - (exp(-a)+exp(-b))/(exp(-a)-exp(-b))
        For b = np.inf, h(x) = 2exp(a-x) - 1.
        """
        return self.A*np.exp(-x) + self.B

    def der_h(self, x: float | np.ndarray) -> float | np.ndarray:
        return -self.A*np.exp(-x)

    def h_inv(self, y: float | np.ndarray) -> float | np.ndarray:
        return -np.log((y-self.B)/self.A)


_MAPS: dict[str, type[Map]] = {
    'exp': ExpMap,
    'lin': LinMap,
}


def get_map(map_id: str) -> type[Map]:
    if map_id not in _MAPS:
        raise ValueError(f"Map '{map_id}' not available. Defined maps are {list(_MAPS)}")
    return _MAPS[map_id]
