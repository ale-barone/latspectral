import numpy as np
import pytest
from numpy.testing import assert_allclose

from latspectral.polynomials import chebyshev as ch

TOL = 1e-12

# The reference was inverted numerically and is ill conditioned, so the
# tolerance is relative to its largest entry.
TOL_POWER_MATRIX = 1e-9

# Name in the reference file -> (finite interval, map).
BASES = {
    "exp_inf": (False, "exp"),
    "exp_fin": (True, "exp"),
    "lin_fin": (True, "lin"),
}


def make_chebpol(reference, name):
    finite, map_id = BASES[name]
    b = float(reference["b_finite"]) if finite else np.inf
    return ch.ChebyshevPolynomials(float(reference["omega0"]), b, map_id)


def assert_close(result, reference):
    assert_allclose(result, reference, rtol=TOL, atol=TOL)


@pytest.mark.parametrize("name", BASES)
def test_map(reference, name):
    chebpol = make_chebpol(reference, name)
    x, y = reference["poly_x"], reference["poly_y"]

    assert_close([chebpol.map.A, chebpol.map.B], reference[f"{name}_map_AB"])
    assert_close(chebpol.h(x), reference[f"{name}_h"])
    assert_close(chebpol.h_inv(y), reference[f"{name}_h_inv"])
    assert_close(chebpol.map.der_h(x), reference[f"{name}_der_h"])


@pytest.mark.parametrize("name", BASES)
@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_polynomials(reference, name):
    chebpol = make_chebpol(reference, name)
    n = int(reference["degree"])

    assert_close(chebpol.coeff_matrix(n), reference[f"{name}_coeff_matrix"])
    assert_close(chebpol.polynomial_list(n)(reference["poly_x"]), reference[f"{name}_pol_list"])
    assert_close(chebpol.zeros(n), reference[f"{name}_zeros"])
    # With b = inf the last extremum is infinite: log(0) is expected.
    assert_close(chebpol.extrema(n), reference[f"{name}_extrema"])


@pytest.mark.parametrize("name", BASES)
def test_power_coeff_matrix(reference, name):
    power = ch.ChebyshevPower(make_chebpol(reference, name))
    expected = reference[f"{name}_power_coeff_matrix"]

    result = power.coeff_matrix(int(reference["degree"]))
    atol = TOL_POWER_MATRIX * np.abs(expected).max()
    assert_allclose(result, expected, rtol=0, atol=atol)


@pytest.mark.parametrize("name", BASES)
def test_weight(reference, name):
    chebpol = make_chebpol(reference, name)

    # The weight diverges at the ends of the interval.
    x = reference["poly_x"][1:-1]
    assert_close(chebpol.weight(x), reference[f"{name}_weight"])


@pytest.mark.parametrize("name", BASES)
def test_approximation(reference, kernel, kernel_args, name):
    chebpol = make_chebpol(reference, name)
    app = ch.ChebyshevApprox(chebpol, kernel, *kernel_args)
    n = int(reference["degree"])

    assert_close(app.coeff(n), reference[f"{name}_app_coeff"])
    assert_close(app.coeff_bar(n), reference[f"{name}_app_coeff_bar"])
    assert_close(app.eval(n, reference["poly_x"]), reference[f"{name}_app_eval"])


@pytest.mark.parametrize("name", BASES)
def test_project(reference, kernel, kernel_args, name):
    chebpol = make_chebpol(reference, name)
    result = [chebpol.project(n, kernel, *kernel_args) for n in range(4)]

    # The coefficients are the projections divided by the norm, pi/2.
    assert_close(result, np.pi/2 * reference[f"{name}_app_coeff"][:4])
