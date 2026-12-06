from collections.abc import Callable

import numpy as np


# sigma is the width of every approximation in this package; sigma = 0
# is allowed where it gives the function itself. Written as not
# sigma > 0 (>= 0) so that nan fails too.
def check_sigma(sigma: float, *, allow_zero: bool = False) -> None:
    if allow_zero:
        if not sigma >= 0:
            raise ValueError(f"sigma must be positive or 0, got {sigma}.")
    elif not sigma > 0:
        raise ValueError(f"sigma must be positive, got {sigma}.")


# The function named smearing in functions, a dict of them by name.
def pick_smearing(
    functions: dict[str, Callable[..., float | np.ndarray]],
    smearing: str,
) -> Callable[..., float | np.ndarray]:
    if smearing not in functions:
        names = ', '.join(repr(name) for name in functions)
        raise ValueError(f"smearing must be one of {names}, got {smearing!r}.")
    return functions[smearing]
