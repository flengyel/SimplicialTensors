"""Independent calculations for planar examples in the tensor geometry study."""

from fractions import Fraction
from itertools import product
from math import dist, isclose, log2

from experiments.arithmetic_tensor_geometry.plane import examples


def test_corner_weights_and_copying():
    row = examples()["triangle_cuts"]["result"]
    a, b, c = row["weights_ABC"]
    assert min(a, b, c) >= 0
    assert [a + b, b + c, c + a] == row["lengths_AB_BC_CA"]
    assert a + b + c == row["lower_bound_per_bit"] == 6
    assert row["detour_gain_at_C"] == 1 < row["nearer_wire_cost"] == 3
    assert row["detour_gain_at_midpoint"] == 0


def test_shadow_integral_agrees_with_half_perimeter():
    row = examples()["shadow_width"]["result"]
    for key, points in [("width", row["sites_ABC"]), ("midpoint_width", row["midpoints"])]:
        perimeter = sum(dist(p, q) for p, q in zip(points, points[1:] + points[:1]))
        assert isclose(2 * row[key], perimeter, rel_tol=1e-12)
    assert isclose(row["midpoint_width"], 3)
    assert isclose(row["total_cost"], 6 * 3 + 3 * 2)
    assert isclose(row["doubled_cost"], 48)


def test_adjacent_wires_have_opposite_expensive_cuts():
    row = examples()["wire_direct_sum"]["result"]
    d = row["wire_dimension"]
    assert row["left"]["interval_ranks"] == [d, 1]
    assert row["right"]["interval_ranks"] == [1, d]
    assert row["direct_sum"]["interval_ranks"] == [d + 1, d + 1]
    assert row["direct_sum"]["J"] == 2 * log2(d + 1)


def test_parity_is_one_shared_bit_and_two_private_to_the_base():
    row = examples()["parity_reader"]["result"]
    assert row["cut_ranks_CAB"] == [2, 8, 8]
    assert row["parities"] == [1, 0] * 4
    assert row["fiber_sizes"] == [4, 4]
    assert isclose(row["cost"], 1.5 * log2(2) + log2(4))
    assert isclose(row["additional_cost"], 0.5)


def test_placements_against_grid_containing_all_three_optimizers():
    rows = examples()["triangle_placement"]["result"]["cases"]
    grid = [s for s in product(range(1, 31), repeat=3) if sum(s) == 60]
    assert [r["upper_bound_on_d"] for r in rows] == [243, 27, None]
    for row in rows:
        weights = row["exponents_AB_BC_CA"]
        sides = list(map(Fraction, row["sides_AB_BC_CA"]))
        assert sum(sides) == 2 and 0 < min(sides) <= max(sides) <= 1
        t = Fraction(row["optimum"])
        assert max(a*x for a, x in zip(weights, sides)) == t
        assert min(max(a*x for a, x in zip(weights, s)) for s in grid) == 30 * t
