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


def make_chebpol(golden, name):
    finite, map_id = BASES[name]
    b = float(golden["b_finite"]) if finite else np.inf
    return ch.ChebyshevPolynomials(float(golden["omega0"]), b, map_id)


def assert_golden(result, reference):
    assert_allclose(result, reference, rtol=TOL, atol=TOL)


@pytest.mark.parametrize("name", BASES)
def test_map(golden, name):
    chebpol = make_chebpol(golden, name)
    x, y = golden["poly_x"], golden["poly_y"]

    assert_golden([chebpol.map.A, chebpol.map.B], golden[f"{name}_map_AB"])
    assert_golden(chebpol.h(x), golden[f"{name}_h"])
    assert_golden(chebpol.h_inv(y), golden[f"{name}_h_inv"])
    assert_golden(chebpol.map.der_h(x), golden[f"{name}_der_h"])


@pytest.mark.parametrize("name", BASES)
@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_polynomials(golden, name):
    chebpol = make_chebpol(golden, name)
    n = int(golden["degree"])

    assert_golden(chebpol.coeff_matrix(n), golden[f"{name}_coeff_matrix"])
    assert_golden(chebpol.polynomial_list(n)(golden["poly_x"]), golden[f"{name}_pol_list"])
    assert_golden(chebpol.zeros(n), golden[f"{name}_zeros"])
    # With b = inf the last extremum is infinite: log(0) is expected.
    assert_golden(chebpol.extrema(n), golden[f"{name}_extrema"])


@pytest.mark.parametrize("name", BASES)
def test_power_coeff_matrix(golden, name):
    power = ch.ChebyshevPower(make_chebpol(golden, name))
    reference = golden[f"{name}_power_coeff_matrix"]

    result = power.coeff_matrix(int(golden["degree"]))
    atol = TOL_POWER_MATRIX * np.abs(reference).max()
    assert_allclose(result, reference, rtol=0, atol=atol)


@pytest.mark.parametrize("name", BASES)
def test_weight(golden, name):
    chebpol = make_chebpol(golden, name)

    # The weight diverges at the ends of the interval.
    x = golden["poly_x"][1:-1]
    assert_golden(chebpol.weight(x), golden[f"{name}_weight"])


@pytest.mark.parametrize("name", BASES)
def test_approximation(golden, kernel, kernel_args, name):
    chebpol = make_chebpol(golden, name)
    app = ch.ChebyshevApprox(chebpol, kernel, *kernel_args)
    n = int(golden["degree"])

    assert_golden(app.coeff(n), golden[f"{name}_app_coeff"])
    assert_golden(app.coeff_bar(n), golden[f"{name}_app_coeff_bar"])
    assert_golden(app.eval(n, golden["poly_x"]), golden[f"{name}_app_eval"])


@pytest.mark.parametrize("name", BASES)
def test_project(golden, kernel, kernel_args, name):
    chebpol = make_chebpol(golden, name)
    result = [chebpol.project(n, kernel, *kernel_args) for n in range(4)]

    # The coefficients are the projections divided by the norm, pi/2.
    assert_golden(result, np.pi/2 * golden[f"{name}_app_coeff"][:4])
