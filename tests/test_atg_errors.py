"""Independent checks for the arithmetic restrictions in Chapters 8–10."""

import json
import math
from fractions import Fraction
from itertools import combinations, product

from experiments.arithmetic_tensor_geometry.errors import examples


def test_rank_one_grid_and_errors():
    data = examples()
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    matrices = data["rank_one_impostor"]["result"]
    for name, bits in (("uniform", 9), ("unequal", 18)):
        row = matrices[name]
        assert row["on_dyadic_grid"] and row["divisible"] and row["identity_recovered"]
        assert row["rank_over_Q"] == 1
        assert row["denominator_bits"] == bits
        z = [[Fraction(x) for x in r] for r in row["Z"]]
        assert z[0][-1] == Fraction(1, 2**bits)
        assert all(z[i][i] == 1 for i in range(4))
        assert all(z[i][j] % 8 == 0 for j, i in combinations(range(4), 2))
        norm = sum(z[i][j]**2 for i, j in combinations(range(4), 2)) / 4
        assert norm == Fraction(row["relative_squared_error"]) < Fraction(1, 63)
        assert row["below_geometric_bound"]
    assert norm < Fraction(matrices["uniform"]["relative_squared_error"])


def test_bound_enclosures():
    # A separate numerical evaluation of each displayed formula checks the
    # rational enclosures used to justify rounding in the implementation.
    data = examples()
    cut = data["cut_rank_bound"]["result"]
    assert cut["rank_Z_plus_G_at_least"] == 99 and cut["rank_Z_at_least"] == 88
    lo, hi = map(Fraction, cut["rank_bound_interval"])
    assert 87 < lo < 99 * (9 - math.log2(1 + 0.1 / math.sqrt(0.99))) / 10 < hi < 88

    triangle = data["triangle_wire_bound"]["result"]
    assert len(triangle["cases"]) == 2
    for case, b, expected in zip(triangle["cases"], (1, 10), (1419, 1051)):
        assert case["b"] == b
        lo, hi = map(Fraction, case["wire_bound_interval"])
        value = 1500 - 4500 * (math.log2(1.003) + b/(b+99)) - 1.5 * math.log2(3072)
        assert expected - 1 < lo < value < hi < expected
        assert case["largest_summand_bits_at_least"] == expected
        assert case["rules_out_1400_binary_wires"] == (expected > 1400)


def test_nearest_divisible_error_and_gram():
    data = examples()
    scalar = data["nearest_multiple"]["result"]
    assert scalar["G"] == -64 and scalar["L"] == "-1/8"
    assert Fraction(scalar["Z"]) + scalar["G"] + Fraction(scalar["L"]) == 1
    gram = data["signed_gram"]["result"]
    assert gram["gram"] == [[4, 2], [2, 2]]
    assert gram["signed_permutations"] == 8
    assert gram["mean_gram"] == [["3", "0"], ["0", "3"]]


def test_check_network_by_exhaustive_equations():
    network = examples()["modular_checks"]["result"]
    # Test both equations directly on all 5^5 tuples, without solving for z or s.
    solutions = [(u, v, w, z, s) for u, v, w, z, s in product(range(5), repeat=5)
                 if (u + v + z) % 5 == (z + w + s) % 5 == 0]
    assert len(solutions) == network["count"] == 125
    assert network["sample"] == [1, 3, 4, 1, 0]
    for triple in combinations(range(5), 3):
        label = "".join("uvwzs"[i] for i in triple)
        n = len({tuple(r[i] for i in triple) for r in solutions})
        assert (n == 125) == (label in network["determining_triples"])
    assert len(network["determining_triples"]) == 8
