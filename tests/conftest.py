from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from latspectral.polynomials import chebyshev as ch

# A .npz file is numpy's archive of named arrays, a zip of .npy files.
# Open it with np.load(path); data.files lists the names.
REFERENCE = Path(__file__).parent / "data" / "reference_v0.npz"

# Interval end, map and its base variable a(x).
BASES = {
    "exp_inf": (np.inf, "exp", lambda x: np.exp(-x)),
    "exp_fin": (3.0, "exp", lambda x: np.exp(-x)),
    "lin_fin": (3.0, "lin", lambda x: x),
}


@pytest.fixture(scope="session")
def reference() -> dict[str, np.ndarray]:
    """Reference results. Resampled quantities are (1+n, T) arrays."""
    with np.load(REFERENCE) as data:
        return dict(data)


@pytest.fixture(scope="session")
def kernel():
    """Kernel of the reference results: exponential times sigmoid."""
    def func(omega, cut, sigma):
        return np.exp(-omega) * expit((cut - omega)/sigma)
    return func


@pytest.fixture(scope="session")
def kernel_args(reference) -> tuple[float, float]:
    """Cut and width of the kernel."""
    return float(reference["cut"]), float(reference["sigma"])


@pytest.fixture(params=BASES)
def basis(request):
    """Polynomials on [0.5, b] and the base variable of their map."""
    b, map_id, base_variable = BASES[request.param]
    return ch.ChebyshevPolynomials(0.5, b, map_id), base_variable


@pytest.fixture(scope="session")
def generating_function():
    """Function with known coefficients: f = 1 + 2 sum_k r^k T_k."""
    def make(chebpol, r):
        def func(x):
            return (1 - r**2)/(1 - 2*r*chebpol.h(x) + r**2)
        return func
    return make
