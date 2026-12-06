import numpy as np
from scipy.special import expit, ndtr, stdtr

from latspectral.kernels._checks import check_sigma, pick_smearing

# Approximations of the Heaviside step theta(x - center), one for each
# smearing scheme: heaviside_smeared_X is the cumulative distribution
# of delta_smeared_X in delta.py, symmetric about center with width
# sigma: f(center) = 1/2 and f(center - y) = 1 - f(center + y).
# sigma = 0 gives heaviside(x, center) itself, with theta(0) = 1
# although the limit there is 1/2; (x - center)/sigma would give nan,
# and warnings. sigma < 0 is not a step falling at center: that is
# f(-x, sigma, -center). The formulas keep the relative precision of
# the tail where f is close to 0. scipy.special rather than
# scipy.stats, which costs 200 times more per call: quad calls a kernel
# with one number at a time.


# theta(x - center), with theta(0) = 1 as in the original step_unit.
def heaviside(x: float | np.ndarray, center: float = 0) -> float | np.ndarray:
    return np.heaviside(x - center, 1.0)


# The logistic function 1/(1 + e^(-(x - center)/sigma)), the usual
# "sigmoid", although every smeared step is one. sigma is the scale of
# the logistic distribution; its standard deviation is pi sigma/sqrt(3).
# (1 + tanh(k x))/2 is heaviside_smeared_logistic(x, 1/(2k)).
def heaviside_smeared_logistic(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    check_sigma(sigma, allow_zero=True)
    if sigma == 0:
        return heaviside(x, center)
    return expit((x - center)/sigma)


# (1 + erf((x - center)/(sigma sqrt(2))))/2, the normal distribution of
# standard deviation sigma.
def heaviside_smeared_gaussian(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    check_sigma(sigma, allow_zero=True)
    if sigma == 0:
        return heaviside(x, center)
    return ndtr((x - center)/sigma)


# The Cauchy distribution, 1/2 + arctan((x - center)/sigma)/pi. As
# written, the tail x -> -inf would subtract two numbers close to 1/2;
# arctan2 gives the same function without it.
def heaviside_smeared_cauchy0(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    check_sigma(sigma, allow_zero=True)
    if sigma == 0:
        return heaviside(x, center)
    return np.arctan2(1, (center - x)/sigma)/np.pi


# With u = (x - center)/sigma,
#   cauchy1: 1/2 + (arctan(u) + u/(1 + u^2))/pi,
#   cauchy2: 1/2 + (arctan(u) + u/(1 + u^2) + 2u/(3 (1 + u^2)^2))/pi,
# the Student t distribution with nu = 3 and 5 degrees of freedom at
# t = sqrt(nu) u. As written, the tail x -> -inf would subtract two
# numbers close to 1/2; stdtr does not. Not for cauchy0, nu = 1: there
# stdtr is off by up to 2e-9 near 0 (scipy 1.17).
def _student_t(nu: int, x: float | np.ndarray, sigma: float, center: float) -> float | np.ndarray:
    check_sigma(sigma, allow_zero=True)
    if sigma == 0:
        return heaviside(x, center)
    return stdtr(nu, np.sqrt(nu)*(x - center)/sigma)


def heaviside_smeared_cauchy1(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    return _student_t(3, x, sigma, center)


def heaviside_smeared_cauchy2(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
) -> float | np.ndarray:
    return _student_t(5, x, sigma, center)


_SMEARED = {
    'logistic': heaviside_smeared_logistic,
    'gaussian': heaviside_smeared_gaussian,
    'cauchy0': heaviside_smeared_cauchy0,
    'cauchy1': heaviside_smeared_cauchy1,
    'cauchy2': heaviside_smeared_cauchy2,
}


# heaviside_smeared_X for smearing = 'X'. Keyword only and without a
# default, so that every call names its scheme.
def heaviside_smeared(
    x: float | np.ndarray,
    sigma: float,
    center: float = 0,
    *,
    smearing: str,
) -> float | np.ndarray:
    return pick_smearing(_SMEARED, smearing)(x, sigma, center)
