from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

GOLDEN = Path(__file__).parent / "data" / "golden_v0.npz"


@pytest.fixture(scope="session")
def golden() -> dict[str, np.ndarray]:
    """Reference results. Resampled quantities are (1+n, T) arrays."""
    with np.load(GOLDEN) as data:
        return dict(data)


@pytest.fixture(scope="session")
def kernel():
    """Kernel of the reference results: exponential cut off by a sigmoid."""
    def func(omega, cut, sigma):
        return np.exp(-omega) * expit((cut - omega)/sigma)
    return func


@pytest.fixture(scope="session")
def kernel_args(golden) -> tuple[float, float]:
    """Cut and width of the kernel."""
    return float(golden["cut"]), float(golden["sigma"])
