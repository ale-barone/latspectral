import numpy as np
import pytest
from numpy.testing import assert_allclose

from latspectral.polynomials import chebyshev as ch

TOL = 1e-12

# The matrix is inverted numerically and is ill conditioned, so the
# tolerance is relative to its largest entry.
TOL_POWER_MATRIX = 1e-9

# Name in the reference file -> (interval end, map).
BASES = {
    "exp_inf": ("inf", "exp"),
    "exp_fin": ("finite", "exp"),
    "lin_fin": ("finite", "lin"),
}


def make_pol(golden, name):
    end, map_id = BASES[name]
    b = "inf" if end == "inf" else float(golden["b_finite"])
    return ch.ChebPol(float(golden["omega0"]), b, map_id)


def assert_golden(result, reference):
    assert_allclose(result, reference, rtol=TOL, atol=TOL)


@pytest.mark.parametrize("name", BASES)
def test_map(golden, name):
    pol = make_pol(golden, name)
    x, y = golden["poly_x"], golden["poly_y"]

    assert_golden([pol.map.A, pol.map.B], golden[f"{name}_map_AB"])
    assert_golden(pol.h(x), golden[f"{name}_h"])
    assert_golden(pol.h_inv(y), golden[f"{name}_h_inv"])
    assert_golden(pol.map.der_h(x), golden[f"{name}_der_h"])


@pytest.mark.parametrize("name", BASES)
@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_polynomials(golden, name):
    pol = make_pol(golden, name)
    n = int(golden["degree"])

    assert_golden(pol.coeff_matrix(n), golden[f"{name}_coeff_matrix"])
    assert_golden(pol.pol_list(n)(golden["poly_x"]), golden[f"{name}_pol_list"])
    assert_golden(pol.zeros(n), golden[f"{name}_zeros"])
    # With b = inf the last extremum is infinite: log(0) is expected.
    assert_golden(pol.extrema(n), golden[f"{name}_extrema"])


@pytest.mark.parametrize("name", BASES)
def test_power_coeff_matrix(golden, name):
    power = ch.ChebPower(make_pol(golden, name))
    reference = golden[f"{name}_power_coeff_matrix"]

    result = power.coeff_matrix(int(golden["degree"]))
    atol = TOL_POWER_MATRIX * np.abs(reference).max()
    assert_allclose(result, reference, rtol=0, atol=atol)


@pytest.mark.parametrize("name", BASES)
def test_weight(golden, name):
    pol = make_pol(golden, name)
    weight = ch.weight(pol.a, pol.b, pol.mapID)

    # The weight diverges at the ends of the interval.
    x = golden["poly_x"][1:-1]
    assert_golden(weight(x), golden[f"{name}_weight"])


@pytest.mark.parametrize("name", BASES)
def test_approximation(golden, kernel, kernel_args, name):
    pol = make_pol(golden, name)
    app = ch.ChebApp(pol, kernel, *kernel_args)
    n = int(golden["degree"])

    assert_golden(app.coeff(n), golden[f"{name}_app_coeff"])
    assert_golden(app.coeff_bar(n), golden[f"{name}_app_coeff_bar"])
    assert_golden(app.eval(n, golden["poly_x"]), golden[f"{name}_app_eval"])


@pytest.mark.parametrize("name", ["exp_fin", "lin_fin"])
def test_scalar_product(golden, name):
    pol = make_pol(golden, name)
    result = [
        [ch.scalar_product(pol, n, m) for m in range(4)] for n in range(4)
    ]
    assert_golden(result, golden[f"{name}_scalar_product"])


@pytest.mark.parametrize("name", ["exp_fin", "lin_fin"])
def test_project(golden, kernel, kernel_args, name):
    pol = make_pol(golden, name)
    result = [ch.project(pol, n, kernel, *kernel_args) for n in range(4)]
    assert_golden(result, golden[f"{name}_project"])
