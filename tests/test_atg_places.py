"""Independent checks for the finite calculations in chapters 11–13."""

from fractions import Fraction
from math import comb, isclose, log2, sqrt

from experiments.arithmetic_tensor_geometry.places import examples


def test_quadratic_transfer_and_cubic_trace():
    data = examples()
    quad = data["quadratic_transfer"]["result"]
    # Expand (1 + sqrt(2))^(2k) directly by the binomial theorem.
    n = 2 * quad["k"]
    coeff = [sum(comb(n, j) * 2 ** (j // 2) for j in range(i, n + 1, 2))
             for i in (0, 1)]
    assert quad["unit_coefficients"] == coeff
    assert quad["unit_norm"] == 1
    assert quad["unit_trace"] == 2 * coeff[0]
    assert isclose(quad["relative_error_at_each_embedding"], (1 + sqrt(2))**-n)
    assert quad["trace_coefficient"] % 2 == 0
    assert quad["trace_coefficient"] - quad["V_coefficient"] == 1
    assert quad["combined_error_coefficient"] == 0
    for row in data["cubic_trace"]["result"]["samples"]:
        a, _, _ = row["coefficients"]
        assert row["trace"] == 3 * a
        assert (row["mod_4"] == 0) == (a % 4 == 0)


def test_slice_bound_and_denominator_cost():
    data = examples()
    assert data["slice_bounds"]["result"]["bounds"] == [
        {"t": "1/18", "exponent": "1/4", "minimum": 38},
        {"t": "1/8", "exponent": "-1/16", "minimum": 1},
    ]
    case = data["single_slice"]["result"]
    assert case["flattening_ranks"] == [1, 1, 1]
    assert case["recovered_diagonal"] and case["divisible"]
    d, q = case["d"], case["q"]
    assert case["denominator_bits"] == q * (d**2 - 1)
    assert Fraction(case["denominator_penalty"]) == 1 - Fraction(1, d**2)
    assert 0 < Fraction(case["relative_error_squared"]) <= Fraction(d, 2**q)**2


def test_product_formula_and_height():
    data = examples()
    scalar = data["product_formula"]["result"]
    assert scalar["absolute_values"] == {
        "infinity": "45/28", "2": "4", "3": "1/9", "5": "1/5", "7": "7"
    }
    assert scalar["product"] == "1"
    vector = data["rational_height"]["result"]
    assert vector["primitive"] == [2, 3, 4]
    assert isclose(vector["height_bits"], 0.5 * log2(29))
    assert isclose(vector["sum_bits"], vector["height_bits"])


def test_diagonal_prices_and_total_gap():
    matrix = examples()["diagonal_prices"]["result"]
    prices = matrix["local_bits"]
    assert isclose(prices["infinity"], 1.5 * log2(1 + 2 ** (4 / 3)))
    assert isclose(prices["2"], log2(5 / 4))
    assert prices["odd"] == matrix["global_bits"] == 1
    height = matrix["height_bits"]
    gap = matrix["sum_of_gaps_bits"]
    assert isclose(height, log2(17) / 2)
    assert 0 < gap < height
    assert isclose(gap + matrix["sum_of_differences_bits"], height)
