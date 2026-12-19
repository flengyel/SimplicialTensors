"""Direct checks of the finite constructions from the applications chapters."""

from fractions import Fraction
from math import comb, log2, sqrt

import numpy as np
import pytest

from experiments.arithmetic_tensor_geometry import applications


@pytest.fixture(scope="module")
def results():
    return {name: item["result"] for name, item in applications.examples().items()}


def test_stations(results):
    for row in results["midpoint"]["rows"]:
        h = row["h"]
        assert h*h/3 <= row["saving"] <= h*h/2
        if h > 1e-8:
            assert row["saving"] == pytest.approx(sqrt(1 + h*h) - 1)
    r = results["parity_station"]
    assert sorted(r["endpoint_permutation"]) == list(range(4))
    assert [r["parities"][i] for i in r["endpoint_permutation"]] == [0, 0, 1, 1]
    assert r["flattening_ranks"] == [2, 4, 4]
    assert r["unit_triangle_bits"] == pytest.approx(2.5)


def test_guess_and_erasure(results):
    r = results["radical"]
    assert r["radical"] == 30
    assert r["max_eta"] == pytest.approx(1 - log2(30)/7)
    for row in results["positions"]["cases"]:
        m = comb(row["slots"], row["weight"])
        np.testing.assert_array_equal(row["test_matrix"], np.eye(m))
        np.testing.assert_array_equal(row["erased_matrix"], np.eye(m))
        assert row["retained_ranks"] == [m]*3
        assert row["erased_rank"] == m
        assert row["extra_bits_with_register"] == pytest.approx(log2(m)/2)
        assert row["extra_bits_after_erasure"] == 0


def test_digit_reports(results):
    r = results["reduction"]
    assert r["rows_Q_and_Fq"] == [2, 1] and r["labels_Q_and_Fq"] == [2, 2]
    assert r["interpolation_denominator"] == r["prime"]
    r = results["digits"]["observations"]
    for key in ["first", "second"]:
        assert r[key]["fiber_sizes"] == [5]
        assert r[key]["gain_bits"] == pytest.approx(log2(5))
    assert r["both"]["reports"] == 25
    assert r["both"]["fiber_sizes"] == [1] and r["both"]["gain_bits"] == 0


def test_orders_and_interpolation(results):
    rows = results["filtration"]["rows"]
    assert [r["dimensions"] for r in rows] == [[3, 2, 2, 1, 1, 1], [3, 2, 2]]
    for r, value in zip(rows, ["2", "7/5"]):
        assert r["mean_from_orders"] == r["mean_from_dimensions"] == value
    g = results["grid"]
    assert (g["rank_Q"], g["rank_F2"], g["determinant"]) == (9, 4, 64)
    coeff = list(map(Fraction, g["last_column_of_inverse"]))
    for x, y in g["nodes"]:
        value = sum(c*x**i*y**j for c, (i, j) in zip(coeff, g["nodes"]))
        assert value == int(x == y == 2)
