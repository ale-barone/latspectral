import numpy as np
from scipy.special import expit

from latspectral.kernels._checks import check_sigma, pick_smearing

# Approximations of the Dirac delta(x - center), one for each smearing
# scheme: densities symmetric about center, where they peak, with unit
# area and width sigma, and delta(x - center) for sigma -> 0.
# delta_smeared_X is the derivative of heaviside_smeared_X in
# heaviside.py. Each scheme is named after its distribution: logistic,
# gaussian, and cauchyn as in arXiv:2111.12774, eq. (19), with sigma
# their epsilon. sigma = 0 raises: the Dirac delta has no values to
# give.


# sech^2((x - center)/(2 sigma))/(4 sigma), the logistic distribution
# of scale sigma and standard deviation pi sigma/sqrt(3). As a product
# of two logistic functions it neither overflows nor loses the tails.
def delta_smeared_logistic(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    check_sigma(sigma)
    y = (x - center)/sigma
    return expit(y)*expit(-y)/sigma


# exp(-(x - center)^2/(2 sigma^2))/(sigma sqrt(2 pi)), the normal
# distribution.
def delta_smeared_gaussian(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    check_sigma(sigma)
    return np.exp(-((x - center)/sigma)**2/2)/(sigma*np.sqrt(2*np.pi))


# 1/(1 + ((x - center)/sigma)^2), the shape of the Cauchy densities
# sigma^(2n+1)/((x - center)^2 + sigma^2)^(n+1), up to sigma^-1.
def _cauchy_shape(x: float | np.ndarray, sigma: float, center: float) -> float | np.ndarray:
    check_sigma(sigma)
    return 1/(1 + ((x - center)/sigma)**2)


# The Cauchy distribution: sigma is its half width at half maximum.
def delta_smeared_cauchy0(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    return _cauchy_shape(x, sigma, center)/(np.pi*sigma)


def delta_smeared_cauchy1(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    return 2*_cauchy_shape(x, sigma, center)**2/(np.pi*sigma)


def delta_smeared_cauchy2(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    return 8*_cauchy_shape(x, sigma, center)**3/(3*np.pi*sigma)


_SMEARED = {
    'logistic': delta_smeared_logistic,
    'gaussian': delta_smeared_gaussian,
    'cauchy0': delta_smeared_cauchy0,
    'cauchy1': delta_smeared_cauchy1,
    'cauchy2': delta_smeared_cauchy2,
}


# delta_smeared_X for smearing = 'X'. Keyword only and without a
# default, so that every call names its scheme.
def delta_smeared(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
    *,
    smearing: str,
) -> float | np.ndarray:
    return pick_smearing(_SMEARED, smearing)(x, sigma, center)
