"""Compare the interval evaluator with exact expanded Lie boundaries."""

from collections import Counter
from itertools import product, repeat

import numpy as np
import pytest
import sympy as sp

from simplicial_tensors.lie_boundary_probes import LieBoundaryProbes
from simplicial_tensors.sphere_cuts import normalized_word_boundary


def boundary_of_comb(source, degree):
    bracket = {source[:1]: 1}
    for letter in source[1:]:
        expanded = Counter()
        for word, coefficient in bracket.items():
            expanded[word + (letter,)] += coefficient
            expanded[(letter,) + word] -= coefficient
        bracket = expanded

    boundary = Counter()
    for word, coefficient in bracket.items():
        for target, sign in normalized_word_boundary(word, degree).items():
            boundary[target] += sign * coefficient
    return boundary


def test_factored_lie_boundary_polynomial_has_exact_coefficients():
    a, b = (1,), (2,)
    # All words in these products cover the two target cuts.
    products = (((a, b), (a,), (b,)), ((a,), (b,), (a, b)))
    evaluator = LieBoundaryProbes(products, 2)
    for source in product(evaluator.alphabet, repeat=3):
        expanded = boundary_of_comb(source, 3)
        for p in (2, 5):
            assignments = ([int(v == selected) for v in evaluator.alphabet] for selected in source)
            expected = tuple(sum(expanded[word] for word in product(*factors)) % p
                             for factors in products)
            assert evaluator.evaluate(assignments, p) == expected


def test_subtraction_removes_degenerate_word_in_terminal_product():
    a, b = (1,), (2,)
    factored = (((a,), (a, b)), ((a,), (a,)))
    evaluator = LieBoundaryProbes(factored, 2)
    single_word = LieBoundaryProbes.from_words(((a, b),), 2)
    alphabet = sorted(set(evaluator.alphabet) | set(single_word.alphabet))
    for source in product(alphabet, repeat=2):
        def assignments(probe):
            return ([int(v == selected) for v in probe.alphabet] for selected in source)
        left, right = evaluator.evaluate(assignments(evaluator), 5)
        want, = single_word.evaluate(assignments(single_word), 5)
        assert (left - right) % 5 == want


def test_lie_boundary_probes_exact_large_and_int8_evaluations():
    probe = LieBoundaryProbes.from_words((((1,), (1, 2)),), 2)
    x, y = 2**100 + 3, -7
    rows = [
        [x if c == (1,) else 0 for c in probe.alphabet],
        [y if c == (2, 3) else 0 for c in probe.alphabet],
    ]
    assert probe.evaluate(iter(rows), 5) == (3,)
    assert probe.evaluate(iter(rows), 128) == (21,)
    # Non-iterator sequence is also accepted.
    assert probe.evaluate(rows, 6) == ((-x * y) % 6,)

    rows_int8 = [
        np.array([3 if c == (1,) else 0 for c in probe.alphabet], dtype=np.int8),
        np.array([-7 if c == (2, 3) else 0 for c in probe.alphabet], dtype=np.int8),
    ]
    assert probe.evaluate(iter(rows_int8), 128) == (21,)

    # Object-dtype arrays of exact integers and SymPy/NumPy integers.
    rows_obj = [
        np.array([sp.Integer(x) if c == (1,) else 0 for c in probe.alphabet], dtype=object),
        np.array([np.int64(y) if c == (2, 3) else 0 for c in probe.alphabet], dtype=object),
    ]
    assert probe.evaluate(rows_obj, 128) == (21,)


def test_lie_boundary_probes_seeded_random_row_is_deterministic():
    probe = LieBoundaryProbes.from_words((((1,), (1, 2)),), 2)
    first = probe.random_row(np.random.default_rng(12345), 12)
    second = probe.random_row(np.random.default_rng(12345), 12)
    assert first == second
    assert len(first) == 1 and 0 <= first[0] < 12


def test_lie_boundary_probes_constructor_validation():
    # Invalid choice comparing equal to a valid choice must be rejected before deduplication.
    with pytest.raises(TypeError):
        LieBoundaryProbes([(((1,), (True,)),)], 2)
    with pytest.raises(TypeError):
        LieBoundaryProbes([(((1,), (np.bool_(True),)),)], 2)
    with pytest.raises(TypeError):
        LieBoundaryProbes([(((1,), (1.0,)),)], 2)
    with pytest.raises(TypeError):
        LieBoundaryProbes.from_words((((True,),),), 2)
    with pytest.raises(TypeError):
        LieBoundaryProbes.from_words((((1.0,),),), 2)
    with pytest.raises(TypeError):
        LieBoundaryProbes.from_words((((1,),),), True)
    with pytest.raises(TypeError):
        LieBoundaryProbes.from_words((((1,),),), 2.0)

    for bad_cut in ((0,), (3,), (1, 1), (2, 1)):
        with pytest.raises(ValueError):
            LieBoundaryProbes.from_words(((bad_cut,),), 2)
    with pytest.raises(ValueError):
        LieBoundaryProbes.from_words((((1,),),), -1)


def test_lie_boundary_probes_evaluate_validation():
    probe = LieBoundaryProbes.from_words((((1,), (1, 2)),), 2)
    n = len(probe.alphabet)
    good_row = [0] * n

    # Invalid moduli.
    for bad_mod in (1, 129, 0, -5):
        with pytest.raises(ValueError):
            probe.evaluate([good_row, good_row], bad_mod)
    for bad_mod in (True, np.bool_(True), 5.0):
        with pytest.raises(TypeError):
            probe.evaluate([good_row, good_row], bad_mod)

    # Too few rows.
    with pytest.raises(ValueError):
        probe.evaluate(iter([good_row]), 5)

    # Extra rows, verifying at most one extra iterator read on an infinite iterator.
    reads = 0

    def infinite_rows():
        nonlocal reads
        for row in repeat(good_row):
            reads += 1
            yield row

    with pytest.raises(ValueError):
        probe.evaluate(infinite_rows(), 5)
    assert reads == probe.weight + 1

    # Short, long, and nested rows.
    with pytest.raises(ValueError):
        probe.evaluate([[0] * (n - 1), good_row], 5)
    with pytest.raises(ValueError):
        probe.evaluate([[0] * (n + 1), good_row], 5)
    with pytest.raises(ValueError):
        probe.evaluate([[good_row], good_row], 5)
    with pytest.raises(ValueError):
        probe.evaluate([[[0] for _ in range(n)], good_row], 5)
    with pytest.raises(ValueError):
        probe.evaluate([np.zeros((1, n), dtype=int), good_row], 5)

    # Mixed Python rows with floats or Booleans must fail before NumPy promotion.
    for bad_scalar in (True, False, np.bool_(True), 0.0, 1.5, "1"):
        bad_row = [bad_scalar] + [0] * (n - 1)
        with pytest.raises(TypeError):
            probe.evaluate([bad_row, good_row], 5)
    with pytest.raises(TypeError):
        probe.evaluate([np.zeros(n, dtype=float), good_row], 5)
    with pytest.raises(TypeError):
        probe.evaluate([np.zeros(n, dtype=bool), good_row], 5)


def test_lie_boundary_probes_reject_unordered_containers_and_masked_rows():
    probe = LieBoundaryProbes.from_words((((1,), (1, 2)),), 2)
    positions = range(len(probe.alphabet))
    second = [7 if c == (2, 3) else 0 for c in probe.alphabet]

    # Review follow-up: mappings and sets must be rejected as TypeError.
    with pytest.raises(TypeError):
        probe.evaluate([{i: "bad" for i in positions}, second], 5)
    with pytest.raises(TypeError):
        probe.evaluate([set(positions), second], 5)
    with pytest.raises(TypeError):
        probe.evaluate({0: list(positions), 1: second}, 5)

    # Masked rows with missing entries must be rejected before the numeric path.
    with pytest.raises(ValueError, match="masked"):
        probe.evaluate([np.ma.array(list(positions), mask=True), second], 5)
    partial_mask = [True] + [False] * (len(probe.alphabet) - 1)
    with pytest.raises(ValueError, match="masked"):
        probe.evaluate([np.ma.array(list(positions), mask=partial_mask), second], 5)

    # Unordered containers in constructor and from_words.
    with pytest.raises(TypeError):
        LieBoundaryProbes({(((1,),),): "bad"}, 2)
    with pytest.raises(TypeError):
        LieBoundaryProbes([{(1,): "bad"}], 2)
    with pytest.raises(TypeError):
        LieBoundaryProbes([({(1,)},)], 2)
    with pytest.raises(TypeError):
        LieBoundaryProbes([(({1: "bad"},),)], 2)
    with pytest.raises(TypeError):
        LieBoundaryProbes.from_words({((1,),)}, 2)
    with pytest.raises(TypeError):
        LieBoundaryProbes.from_words([{(1,)}], 2)
    with pytest.raises(TypeError):
        LieBoundaryProbes.from_words([({1: "bad"},)], 2)
