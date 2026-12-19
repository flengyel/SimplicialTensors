"""Independent checks of the concrete tensor examples and the boundary study."""

import json
from fractions import Fraction
from itertools import product
from math import factorial

import numpy as np
import pytest

from experiments.arithmetic_tensor_geometry import tensors


@pytest.fixture(scope="module")
def data():
    return json.loads(json.dumps(tensors.examples(), allow_nan=False))


def test_local_linear_maps(data):
    chain = data["middle_site"]["result"]
    assert chain["wire_ranks"] == [2, 4, 2]
    assert chain["shared_ranks"] == [2, 2, 2]
    for i, j, k in product(range(2), repeat=3):
        assert chain["middle_map"][k][2 * i + j] == int(i == j == k)
    contraction = data["contraction"]["result"]
    assert contraction["contracted"] == np.diag([1, 0, -1, 2]).tolist()
    assert contraction["recovered_Q"] == np.eye(3, dtype=int).tolist()
    assert (contraction["rank_Q"], contraction["rank_F2"]) == (3, 2)


def test_matching_ranks_and_boundary_histograms(data):
    cuts = data["matching_cuts"]["result"]
    assert cuts["triangle_ranks"] == cuts["shared_ranks"] == [4, 4, 4]
    assert (cuts["triangle_support"], cuts["shared_support"]) == (8, 4)
    orbit = data["boundary_orbit"]["result"]
    triangle, shared = orbit["triangle"], orbit["shared"]
    assert triangle["initial_boundary_ranks"] == [3, 3, 2]
    assert shared["initial_boundary_ranks"] == [0, 0, 0]
    assert [triangle["min_norm_squared"], shared["min_norm_squared"]] == [2, 0]
    assert [triangle["zero_boundaries"], shared["zero_boundaries"]] == [0, 384]
    for result in orbit.values():
        counts = dict(result["squared_norm_counts"])
        assert sum(counts.values()) == result["permutation_triples"] == factorial(4)**3
        assert min(counts) == result["min_norm_squared"]
        assert counts.get(0, 0) == result["zero_boundaries"]


def test_signed_and_nonnegative_addition(data):
    result = data["bit_sum"]["result"]
    assert result["signed_terms"] == result["output_cut_rank"] == 3
    assert result["nonnegative_terms"] == 4
    inputs, outputs = result["input_map"], result["output_map"]
    for i, j in product(range(2), repeat=2):
        for k in range(3):
            terms = zip(inputs[i], inputs[j], outputs[k])
            assert sum(x * y * z for x, y, z in terms) == int(i + j == k)


def test_interpolation_of_three_ternary_digits(data):
    result = data["three_digit_sum"]["result"]
    assert result["flattening_ranks"] == [3, 3, 3, 7]
    assert result["output_multiplicities"] == [1, 3, 6, 7, 6, 3, 1]


def test_interpolation_of_two_copies(data):
    result = data["two_copies"]["result"]
    assert result["W_tensor_rank"] == 3
    assert result["W_flattening_ranks"] == [2, 2, 2]
    assert result["two_copy_shape"] == [4, 4, 4]
    assert result["two_copy_support"] == 9
    weights = [Fraction(c) for c in result["degree_two_weights"]]
    points = result["sample_points"]
    assert len(weights) == len(set(points)) == 7
    # The interpolation functional must work on the entire monomial basis.
    for d in range(7):
        assert sum(w * t**d for w, t in zip(weights, points)) == int(d == 2)
