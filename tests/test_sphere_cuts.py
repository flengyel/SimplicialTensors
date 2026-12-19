"""Compare compressed sphere cuts with the coordinate tensor operations."""

from collections import Counter
from itertools import combinations, product

import numpy as np
import pytest
import sympy as sp

from simplicial_tensors.rank_shifted import SparseTensor
from simplicial_tensors.sphere_cuts import (
    contraction_preimages,
    cut_degeneracy,
    cut_face,
    cut_face_preimages,
    cut_word_face,
    normalized_word_boundary,
)


def interval_tensor(cuts, degree):
    endpoints = (0, *cuts, degree + 1)
    intervals = [range(left, right) for left, right in zip(endpoints, endpoints[1:])]
    entries = {position: 1 for position in product(*intervals)}
    return SparseTensor(degree, (0,) * len(intervals), entries)


def word_tensor(word, degree):
    first, *rest = word
    tensor = interval_tensor(first, degree)
    for factor in rest:
        tensor = tensor.outer(interval_tensor(factor, degree))
    return tensor


def test_cut_maps_agree_with_sparse_tensor_maps():
    for degree in range(1, 6):
        for dimension in range(degree + 1):
            for cuts in combinations(range(1, degree + 1), dimension):
                source = interval_tensor(cuts, degree)
                for index in range(degree + 1):
                    face = cut_face(cuts, degree, index)
                    expected = (
                        SparseTensor.zero(degree - 1, source.shifts)
                        if face is None else interval_tensor(face, degree - 1)
                    )
                    assert source.face(index) == expected

                    degeneracy = cut_degeneracy(cuts, degree, index)
                    assert source.degeneracy(index) == interval_tensor(degeneracy, degree + 1)


def test_cut_face_preimages_are_exact_for_all_small_targets():
    for degree in range(1, 6):
        for dimension in range(degree):
            sources = tuple(combinations(range(1, degree + 1), dimension))
            for index in range(degree + 1):
                for target in combinations(range(1, degree), dimension):
                    expected = tuple(cuts for cuts in sources
                                     if cut_face(cuts, degree, index) == target)
                    assert tuple(cut_face_preimages(target, degree, index)) == expected


def sparse_normalized_boundary(word, degree):
    source = word_tensor(word, degree)
    possible_cuts = [
        tuple(combinations(range(1, degree), len(factor))) for factor in word
    ]
    target_words = {
        word_tensor(target, degree - 1): target for target in product(*possible_cuts)
    }

    result = Counter()
    for index in range(degree + 1):
        face = source.face(index)
        if face:
            target = target_words[face]
            if set().union(*target) == set(range(1, degree)):
                result[target] += (-1) ** index
    return {target: coefficient for target, coefficient in result.items() if coefficient}


def test_normalized_boundary_agrees_with_coordinate_tensor_faces():
    for word, degree in [(((1, 3), (2, 4)), 4), (((1, 2, 4), (2, 3, 5)), 5)]:
        expected = sparse_normalized_boundary(word, degree)
        assert expected
        assert normalized_word_boundary(word, degree) == expected


def test_normalized_boundary_squares_to_zero():
    word = ((1, 3), (2, 4))
    first_boundary = normalized_word_boundary(word, 4)
    assert first_boundary

    result = Counter()
    for target, coefficient in first_boundary.items():
        for term, sign in normalized_word_boundary(target, 3).items():
            result[term] += coefficient * sign
    assert result
    assert not any(result.values())


def test_sphere_cuts_controls():
    assert cut_degeneracy((), 0, 0) == ()
    assert list(cut_face_preimages((1,), 3, 1)) == [(1,), (2,)]
    assert normalized_word_boundary(((1,), (1,)), 2) == {}
    assert list(contraction_preimages(((1,), (1,)), 2)) == []
    assert list(contraction_preimages(((2,), (1,)), 2)) == [(((1,), (1,)), -1)]
    assert cut_word_face(((1,),), 2, 1, normalized=True) == ((1,),)


def test_sphere_cuts_accept_numpy_and_sympy_integers():
    assert cut_face((np.int64(1),), sp.Integer(2), np.int32(1)) == (1,)
    assert cut_degeneracy((sp.Integer(1),), np.int64(2), sp.Integer(0)) == (2,)
    assert list(cut_face_preimages((np.int64(1),), sp.Integer(3), np.int64(1))) == [(1,), (2,)]
    assert normalized_word_boundary(((sp.Integer(1),), (np.int64(2),)), sp.Integer(2)) == {
        ((1,), (1,)): -1
    }


@pytest.mark.parametrize(
    "call",
    [
        lambda: list(contraction_preimages(((0,), (1,)), 2)),
        lambda: list(contraction_preimages(((1, 1), (2,)), 2)),
        lambda: list(cut_face_preimages((-1,), 3, 0)),
        lambda: list(cut_face_preimages((3,), 3, 0)),
        lambda: cut_word_face(((1,), (0,)), 2, 0),
        lambda: normalized_word_boundary(((2, 1), ()), 3),
        # Upper endpoints + 1, negative indices, zero degree, repeated/descending/late invalid factors.
        lambda: cut_face((1,), 0, 0),
        lambda: cut_face((), 0, 0),
        lambda: cut_face((1,), 2, -1),
        lambda: cut_face((1,), 2, 3),
        lambda: cut_face((0,), 2, 0),
        lambda: cut_face((3,), 2, 0),
        lambda: cut_face((1, 1), 2, 0),
        lambda: cut_face((2, 1), 2, 0),
        lambda: cut_degeneracy((), -1, 0),
        lambda: cut_degeneracy((1,), 0, 0),
        lambda: cut_degeneracy((1,), 2, -1),
        lambda: cut_degeneracy((1,), 2, 3),
        lambda: cut_degeneracy((3,), 2, 0),
        lambda: list(cut_face_preimages((), 0, 0)),
        lambda: list(cut_face_preimages((1,), 1, 0)),
        lambda: list(cut_face_preimages((1,), 3, -1)),
        lambda: list(cut_face_preimages((1,), 3, 4)),
        lambda: list(cut_face_preimages((0,), 3, 0)),
        lambda: list(cut_face_preimages((1, 1), 3, 0)),
        lambda: list(cut_face_preimages((2, 1), 3, 0)),
        # Earlier factor maps to None (basepoint), late factor is still invalid.
        lambda: cut_word_face(((1,), (3,)), 2, 0),
        # Degenerate word with invalid late factor.
        lambda: normalized_word_boundary(((1,), (0,)), 2),
        lambda: normalized_word_boundary(((),), 0),
        lambda: list(contraction_preimages(((1,), (3,)), 2)),
        lambda: list(contraction_preimages(((),), 0)),
    ],
)
def test_sphere_cuts_reject_invalid_ranges_order_and_multiplicity(call):
    with pytest.raises(ValueError):
        call()


def test_sphere_cuts_reject_bool_and_float_even_with_warmed_cache():
    # Warm the cache first.
    assert cut_face((1,), 2, 1) == (1,)
    assert cut_degeneracy((1,), 2, 1) == (1,)
    assert list(cut_face_preimages((1,), 3, 1)) == [(1,), (2,)]

    for bad in (True, False, np.bool_(True), 1.0, "1"):
        with pytest.raises(TypeError):
            cut_face((1,), 2, bad)
        with pytest.raises(TypeError):
            cut_face((1,), bad, 1)
        with pytest.raises(TypeError):
            cut_face((bad,), 2, 1)
        with pytest.raises(TypeError):
            cut_degeneracy((1,), 2, bad)
        with pytest.raises(TypeError):
            cut_degeneracy((1,), bad, 1)
        with pytest.raises(TypeError):
            cut_degeneracy((bad,), 2, 1)
        with pytest.raises(TypeError):
            list(cut_face_preimages((1,), 3, bad))
        with pytest.raises(TypeError):
            list(cut_face_preimages((bad,), 3, 1))
        with pytest.raises(TypeError):
            cut_word_face(((1,), (bad,)), 2, 1)
        with pytest.raises(TypeError):
            normalized_word_boundary(((1,), (bad,)), 2)
        with pytest.raises(TypeError):
            list(contraction_preimages(((1,), (bad,)), 2))


def test_normalized_boundary_squares_to_zero_exhaustively_degrees_2_to_4():
    total_words = 0
    saw_canceling_terms = False
    for degree in range(2, 5):
        all_cuts = [
            cuts
            for size in range(degree + 1)
            for cuts in combinations(range(1, degree + 1), size)
        ]
        words = [(c,) for c in all_cuts] + list(product(all_cuts, repeat=2))
        total_words += len(words)
        for word in words:
            first = normalized_word_boundary(word, degree)
            second: Counter = Counter()
            nonzero_contributions = 0
            for target, coeff in first.items():
                for term, sign in normalized_word_boundary(target, degree - 1).items():
                    second[term] += coeff * sign
                    nonzero_contributions += 1
            if nonzero_contributions > 0:
                saw_canceling_terms = True
            assert not any(second.values())
    assert total_words == 364
    assert saw_canceling_terms


def test_sphere_cuts_reject_unordered_containers_and_keep_ordered_iterators():
    for bad_cuts in ({1: "bad"}, {1}, frozenset({1}), {1: 2}.keys()):
        with pytest.raises(TypeError):
            cut_face(bad_cuts, 2, 1)
        with pytest.raises(TypeError):
            cut_degeneracy(bad_cuts, 2, 1)
        with pytest.raises(TypeError):
            list(cut_face_preimages(bad_cuts, 3, 1))
        with pytest.raises(TypeError):
            cut_word_face((bad_cuts,), 2, 1)
        with pytest.raises(TypeError):
            normalized_word_boundary((bad_cuts,), 2)
        with pytest.raises(TypeError):
            list(contraction_preimages((bad_cuts,), 2))

    for bad_word in ({(1,): "bad"}, {(1,)}, frozenset({(1,)})):
        with pytest.raises(TypeError):
            cut_word_face(bad_word, 2, 1)
        with pytest.raises(TypeError):
            normalized_word_boundary(bad_word, 2)
        with pytest.raises(TypeError):
            list(contraction_preimages(bad_word, 2))

    # Ordered iterators remain accepted.
    assert cut_face(iter((1,)), 2, 1) == (1,)
    assert cut_word_face(iter(((1,),)), 2, 1, normalized=True) == ((1,),)


def test_high_degree_sparse_word_avoids_dense_range_allocation_and_validates_late_factor():
    import tracemalloc

    tracemalloc.start()
    try:
        assert normalized_word_boundary(((),), 100000) == {}
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 100_000

    with pytest.raises(ValueError):
        normalized_word_boundary(((), (0,)), 100000)
    with pytest.raises(ValueError):
        normalized_word_boundary(((), (100001,)), 100000)
