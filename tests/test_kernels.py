import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad
from scipy.special import binom, erfc

from latspectral.kernels import delta, heaviside, window
from latspectral.kernels.delta import delta_smeared
from latspectral.kernels.heaviside import heaviside_smeared
from latspectral.kernels.window import window_smeared

# Every scheme has a function in each of the three modules.
NAMES = ["logistic", "gaussian", "cauchy0", "cauchy1", "cauchy2"]

SIGMA = 0.3
CUTS = (0.5, 1.5)
X = np.linspace(-3, 5, 81)

# Centers of the steps and densities.
CENTERS = [-1.3, 0, 2.5]

# quad with epsrel 1e-13; it converges to a few 1e-14.
TOL_QUAD = 1e-12

# Central differences with h = 1e-6, relative to the largest value:
# rounding 1e-16/h and truncation h^2/sigma^3, both below 1e-9.
TOL_DERIVATIVE = 1e-9

# Tails, relative. The Gaussian one changes by about y^2 1e-16 under
# a rounding of y = -x/sigma: 2e-13 at y = 30.
TOL_TAIL = 1e-12

# Densities against the formulas of the paper: exp turns a rounding of
# its argument, up to 140 here, into about 3e-14 relative.
TOL_PAPER = 1e-13

# Distance from 0 in units of sigma for the tails.
Y_TAIL = np.array([5, 30, 300, 1e8])


def cauchy_tail(n, y):
    """
    Area of the cauchyn density beyond u = y >= 5: with v = 1/u,
    4^n/(pi C(2n, n)) int_0^(1/y) dv v^(2n) (1 + v^2)^-(n+1), an
    alternating series in 1/y^2.
    """
    w = 1/y
    k = np.arange(40)[:, None]
    terms = (-1)**k*binom(k + n, n)*w**(2*k + 2*n + 1)/(2*k + 2*n + 1)
    return 4**n/(np.pi*binom(2*n, n))*terms.sum(axis=0)


# Tails written without subtractions: f(-y sigma) for y > 0.
TAILS = {
    "logistic": lambda y: np.exp(-y)/(1 + np.exp(-y)),
    "gaussian": lambda y: erfc(y/np.sqrt(2))/2,
    "cauchy0": lambda y: cauchy_tail(0, y),
    "cauchy1": lambda y: cauchy_tail(1, y),
    "cauchy2": lambda y: cauchy_tail(2, y),
}


def functions(name):
    """The scheme called name: delta, step and window."""
    return (
        getattr(delta, f"delta_smeared_{name}"),
        getattr(heaviside, f"heaviside_smeared_{name}"),
        getattr(window, f"window_smeared_{name}"),
    )


@pytest.mark.parametrize("name", NAMES)
def test_normalisation(name):
    density, _, _ = functions(name)
    area, _ = quad(density, -np.inf, np.inf, args=(SIGMA,), epsabs=0, epsrel=1e-13)
    assert_allclose(area, 1, rtol=TOL_QUAD, atol=0)


@pytest.mark.parametrize("name", NAMES)
def test_derivative(name):
    """The density is the derivative of the step."""
    density, step, _ = functions(name)
    h = 1e-6
    derivative = (step(X + h, SIGMA) - step(X - h, SIGMA))/(2*h)
    expected = density(X, SIGMA)
    assert_allclose(derivative, expected, rtol=0, atol=TOL_DERIVATIVE*expected.max())


@pytest.mark.parametrize("name", NAMES)
def test_symmetry(name):
    """Even density, step with f(0) = 1/2 and f(-x) = 1 - f(x)."""
    density, step, _ = functions(name)
    assert_array_equal(density(-X, SIGMA), density(X, SIGMA))
    assert step(0, SIGMA) == 0.5
    assert_allclose(step(-X, SIGMA), 1 - step(X, SIGMA), rtol=0, atol=1e-15)


@pytest.mark.parametrize("name", NAMES)
def test_tail(name):
    """
    Far below 0 the step keeps its relative precision, which 1 - f(-x)
    would lose, and the Cauchy closed forms, 1/2 + arctan(x/sigma)/pi
    plus rational terms.
    """
    _, step, _ = functions(name)
    assert_allclose(step(-Y_TAIL*SIGMA, SIGMA), TAILS[name](Y_TAIL), rtol=TOL_TAIL, atol=0)


@pytest.mark.parametrize("name", NAMES)
def test_no_warnings(name):
    """No overflow far from 0."""
    x = np.array([-1000, 1000])*SIGMA
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for func in functions(name)[:2]:
            func(x, SIGMA)
        functions(name)[2](x, SIGMA, CUTS)


@pytest.mark.parametrize("name", NAMES)
def test_window(name):
    """The box smeared with the density, also far from the box."""
    density, _, box = functions(name)
    expected = [
        quad(lambda E: density(x - E, SIGMA), *CUTS, epsabs=0, epsrel=1e-13)[0]
        for x in X
    ]
    assert_allclose(box(X, SIGMA, CUTS), expected, rtol=TOL_QUAD, atol=0)


@pytest.mark.parametrize("name", NAMES)
def test_window_one_sided(name):
    """An infinite cut gives a single step."""
    _, step, box = functions(name)
    low, high = CUTS
    assert_array_equal(box(X, SIGMA, (low, np.inf)), step(X - low, SIGMA))
    assert_array_equal(box(X, SIGMA, (-np.inf, high)), step(high - X, SIGMA))


@pytest.mark.parametrize("center", CENTERS)
def test_heaviside(center):
    """theta(x - center), theta(0) = 1 as in the original step_unit."""
    x = center + np.array([-1.0, 0.0, 1.0])
    assert_array_equal(heaviside.heaviside(x, center), [0, 1, 1])
    assert_array_equal(heaviside.heaviside(x, center, reverse=True), [1, 1, 0])
    assert_array_equal(heaviside.heaviside(X, center), heaviside.heaviside(X - center))
    assert not isinstance(heaviside.heaviside(1.0, center), np.ndarray)
    assert heaviside.heaviside(X.reshape(9, 9), center).shape == (9, 9)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("center", CENTERS)
def test_center(name, center):
    """
    f(x, sigma, center) is f(x - center, sigma), exactly: the density
    peaks at center, where the step is 1/2. The step falling at center
    is f(-x, sigma, -center).
    """
    density, step, _ = functions(name)
    for func in (density, step):
        assert_array_equal(func(X, SIGMA, center), func(X - center, SIGMA))
        assert_array_equal(func(X, SIGMA, center=center), func(X, SIGMA, center))
    assert step(center, SIGMA, center) == 0.5
    assert_array_equal(step(-X, SIGMA, -center), step(center - X, SIGMA))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("center", CENTERS)
def test_reverse(name, center):
    """
    reverse=True is the step falling at center, f(-x, sigma, -center),
    exactly, also with sigma = 0 and through heaviside_smeared: 1 - f
    with the precision of its tail, 1/2 at center, or 1 for sigma = 0.
    By keyword only.
    """
    _, step, _ = functions(name)
    for sigma in (SIGMA, 0):
        expected = step(-X, sigma, -center)
        assert_array_equal(step(X, sigma, center, reverse=True), expected)
        assert_array_equal(
            heaviside_smeared(X, sigma, center, smearing=name, reverse=True),
            expected,
        )
        assert_array_equal(step(X, sigma, center, reverse=False), step(X, sigma, center))
    reversed_step = step(X, SIGMA, center, reverse=True)
    assert_allclose(reversed_step, 1 - step(X, SIGMA, center), rtol=0, atol=1e-15)
    assert step(center, SIGMA, center, reverse=True) == 0.5
    assert step(center, 0, center, reverse=True) == 1
    tail = step(Y_TAIL*SIGMA, SIGMA, reverse=True)
    assert_allclose(tail, TAILS[name](Y_TAIL), rtol=TOL_TAIL, atol=0)
    with pytest.raises(TypeError):
        step(X, SIGMA, center, True)


# arXiv:2111.12774, eq. (19), as written there.
PAPER = {
    "gaussian": lambda x, eps: np.exp(-x**2/(2*eps**2))/(np.sqrt(2*np.pi)*eps),
    "cauchy0": lambda x, eps: eps/(np.pi*(x**2 + eps**2)),
    "cauchy1": lambda x, eps: 2/np.pi*eps**3/(x**2 + eps**2)**2,
    "cauchy2": lambda x, eps: 8/(3*np.pi)*eps**5/(x**2 + eps**2)**3,
}


@pytest.mark.parametrize("name", list(PAPER))
def test_paper(name):
    """The densities of arXiv:2111.12774, with epsilon = sigma."""
    density, _, _ = functions(name)
    assert_allclose(density(X, SIGMA), PAPER[name](X, SIGMA), rtol=TOL_PAPER, atol=0)


@pytest.mark.parametrize("name", NAMES)
def test_dispatch(name):
    """smearing="X" gives the function of scheme X, exactly."""
    density, step, box = functions(name)
    for dispatch, func in ((delta_smeared, density), (heaviside_smeared, step)):
        for center in CENTERS:
            expected = func(X, SIGMA, center)
            assert_array_equal(dispatch(X, SIGMA, center, smearing=name), expected)
    assert_array_equal(window_smeared(X, SIGMA, CUTS, smearing=name), box(X, SIGMA, CUTS))


@pytest.mark.parametrize(
    "dispatch, args",
    [(delta_smeared, (0,)), (heaviside_smeared, (0,)), (window_smeared, (CUTS,))],
)
def test_smearing_argument(dispatch, args):
    """One of the schemes, by keyword only and without a default."""
    names = ", ".join(repr(name) for name in NAMES)
    with pytest.raises(ValueError, match=f"smearing must be one of {names}, got 'lorentzian'"):
        dispatch(X, SIGMA, *args, smearing="lorentzian")
    with pytest.raises(TypeError):
        dispatch(X, SIGMA, *args, "gaussian")
    with pytest.raises(TypeError):
        dispatch(X, SIGMA, *args)


@pytest.mark.parametrize("name", NAMES)
def test_shapes(name):
    """A number gives a number, not a 0-d array; an array its shape."""
    density, step, box = functions(name)
    for result in (density(1.0, SIGMA), step(1.0, SIGMA), box(1.0, SIGMA, CUTS)):
        assert not isinstance(result, np.ndarray)
        assert np.ndim(result) == 0
    x = X.reshape(9, 9)
    for result in (density(x, SIGMA), step(x, SIGMA), box(x, SIGMA, CUTS)):
        assert result.shape == x.shape


@pytest.mark.parametrize("name", NAMES)
def test_sigma_zero(name):
    """
    sigma = 0 gives the functions themselves, exactly and without
    warnings: theta with theta(0) = 1, and the box 1 on [low, high]
    with both ends.
    """
    _, step, box = functions(name)
    low, high = CUTS
    x = np.concatenate([X, [0, low, high]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_array_equal(step(x, 0), heaviside.heaviside(x))
        assert_array_equal(box(x, 0, CUTS), (low <= x) & (x <= high))
        assert not isinstance(step(0.0, 0), np.ndarray)
        assert step(0.0, 0) == 1
        for center in CENTERS:
            assert_array_equal(step(x, 0, center), heaviside.heaviside(x, center))
            assert step(center, 0, center) == 1
        assert box(low, 0, CUTS) == box(high, 0, CUTS) == 1


@pytest.mark.parametrize("name", NAMES)
def test_delta_sigma_zero(name):
    """The Dirac delta has no values to give."""
    density, _, _ = functions(name)
    with pytest.raises(ValueError, match="sigma must be positive, got 0"):
        density(X, 0)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("sigma", [-0.3, np.nan])
def test_invalid_sigma(name, sigma):
    """sigma < 0 is not a falling step: f(-x, sigma, -center) is."""
    density, step, box = functions(name)
    with pytest.raises(ValueError, match="sigma must be positive, got"):
        density(X, sigma)
    for call in (lambda: step(X, sigma), lambda: box(X, sigma, CUTS)):
        with pytest.raises(ValueError, match="sigma must be positive or 0"):
            call()


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("cuts", [(1.5, 0.5), (1.0, 1.0), (np.nan, 1.0), (0.5, np.nan)])
def test_invalid_cuts(name, cuts):
    _, _, box = functions(name)
    with pytest.raises(ValueError, match="low < high"):
        box(X, SIGMA, cuts)
