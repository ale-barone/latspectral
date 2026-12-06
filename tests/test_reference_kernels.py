import pytest
from numpy.testing import assert_allclose, assert_array_equal

from latspectral.kernels.heaviside import heaviside, heaviside_smeared_logistic
from latspectral.kernels.window import window_smeared_logistic

# The reference was computed with mpmath at 55 digits.
TOL = 1e-12

# Steepness k of the original windows, (1 + tanh(k x))/2.
WINDOW_STEEP = 15


def sigma_from_steep(steep):
    """(1 + tanh(k x))/2 = 1/(1 + e^(-2 k x)): sigma = 1/(2k)."""
    return 1/(2*steep)


def old_functions(reference):
    """The original step and window functions, from the new modules."""
    sigma = float(reference["step_sigma"])
    sigma_tanh = sigma_from_steep(float(reference["step_steep"]))
    sigma_window = sigma_from_steep(WINDOW_STEEP)
    low, high = reference["window_cuts"]
    return {
        "step_exp": lambda omega: heaviside_smeared_logistic(omega, sigma),
        "step_exp_rev": lambda omega: heaviside_smeared_logistic(-omega, sigma),
        "step_tanh": lambda omega: heaviside_smeared_logistic(omega, sigma_tanh),
        "window_low": lambda omega: heaviside_smeared_logistic(high - omega, sigma_window),
        "window_high": lambda omega: heaviside_smeared_logistic(omega, sigma_window, low),
        "window": lambda omega: window_smeared_logistic(omega, sigma_window, (low, high)),
    }


def test_step_unit(reference):
    omega = reference["steps_omega"]
    assert_array_equal(heaviside(omega), reference["step_unit"])


@pytest.mark.parametrize(
    "name",
    ["step_exp", "step_exp_rev", "step_tanh", "window_low", "window_high", "window"],
)
def test_old_function(reference, name):
    """
    The original window is a product of two steps, the new one the box
    smeared with the density: they differ by e^(-(high - low)/sigma)
    relative, 1e-13 here.
    """
    omega = reference["steps_omega"]
    result = old_functions(reference)[name](omega)
    assert_allclose(result, reference[name], rtol=TOL, atol=0)
