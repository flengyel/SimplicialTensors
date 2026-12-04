"""Compare compressed sphere cuts with the coordinate tensor operations."""

from collections import Counter
from itertools import combinations, product

from simplicial_tensors.rank_shifted import SparseTensor
from simplicial_tensors.sphere_cuts import (
    cut_degeneracy,
    cut_face,
    cut_face_preimages,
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
