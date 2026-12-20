"""Sparse faces and normalized boundaries for ordered sphere tensors.

A nonbasepoint degree-q simplex of the standard simplicial r-sphere is
given by r cuts in 1, ..., q. The cuts partition the q+1 vertices into
r+1 nonempty intervals. It is represented by the tensor product of the
interval indicator vectors in the unshifted SparseTensor module.
"""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, MappingView, Set
from fractions import Fraction
from functools import lru_cache
from itertools import product
import operator
from typing import SupportsIndex

from .rank_shifted import SparseTensor


CutSet = tuple[int, ...]
CutWord = tuple[CutSet, ...]

__all__ = [
    "cut_face", "cut_degeneracy", "cut_face_preimages", "cut_word_face",
    "normalized_word_boundary", "contraction_preimages",
]


def _exact_int(value: object, name: str) -> int:
    if isinstance(value, bool) or getattr(getattr(value, "dtype", None), "kind", None) == "b":
        raise TypeError(f"{name} must be an exact integer, not a Boolean")
    if not isinstance(value, SupportsIndex):
        raise TypeError(f"{name} must be an exact integer")
    return operator.index(value)


def _ordered_iterable(value: object, name: str) -> Iterable[object]:
    if isinstance(value, (str, bytes, bytearray, Mapping, Set, MappingView)):
        raise TypeError(f"{name} must be an ordered positional sequence or iterator")
    if not isinstance(value, Iterable):
        raise TypeError(f"{name} must be an ordered positional sequence or iterator")
    return value


def _validate_degree(degree: object, *, min_degree: int) -> int:
    q = _exact_int(degree, "degree")
    if q < min_degree:
        raise ValueError(f"degree must be at least {min_degree}, got {q}")
    return q


def _validate_index(index: object, degree: int) -> int:
    i = _exact_int(index, "simplicial index")
    if not 0 <= i <= degree:
        raise ValueError(f"simplicial index {i} out of bounds for degree {degree}")
    return i


def _validate_cuts(cuts: object, max_cut: int) -> CutSet:
    values = tuple(_exact_int(cut, "cut") for cut in _ordered_iterable(cuts, "cuts"))
    if any(cut < 1 or cut > max_cut for cut in values):
        raise ValueError(f"cuts must lie in 1, ..., {max_cut}")
    if any(left >= right for left, right in zip(values, values[1:])):
        raise ValueError("cuts must be strictly increasing without duplicates")
    return values


def _validate_word(word: object, max_cut: int) -> CutWord:
    return tuple(_validate_cuts(cuts, max_cut) for cuts in _ordered_iterable(word, "word"))


@lru_cache(maxsize=32)
def _vertex_labels(degree: int) -> SparseTensor:
    # Use positive labels so vertex zero still has a nonzero coordinate.
    return SparseTensor(degree, (0,), {(j,): Fraction(j + 1) for j in range(degree + 1)})


@lru_cache(maxsize=512)
def _vertex_pullback(degree: int, index: int, repeat: bool) -> tuple[int, ...]:
    axis = _vertex_labels(degree)
    image = axis.degeneracy(index) if repeat else axis.face(index)
    return tuple(int(image.entries[(j,)]) for j in range(image.degree + 1))


def _apply_cut_face(cuts: CutSet, vertices: tuple[int, ...]) -> CutSet | None:
    image = tuple(bisect_right(vertices, cut) for cut in cuts)
    if image and (image[0] == 0 or image[-1] == len(vertices)
                  or len(set(image)) != len(cuts)):
        return None
    return image


def cut_face(cuts: CutSet, degree: int, index: int) -> CutSet | None:
    """Apply d_index to increasing cuts in 1, ..., degree.

    Return None if deletion makes an interval empty. The empty cut set
    represents the nonbasepoint of the simplicial 0-sphere.
    """
    q = _validate_degree(degree, min_degree=1)
    i = _validate_index(index, q)
    validated = _validate_cuts(cuts, q)
    vertices = _vertex_pullback(q, i, repeat=False)
    return _apply_cut_face(validated, vertices)


def cut_degeneracy(cuts: CutSet, degree: int, index: int) -> CutSet:
    """Apply s_index to increasing cuts in 1, ..., degree."""
    q = _validate_degree(degree, min_degree=0)
    i = _validate_index(index, q)
    validated = _validate_cuts(cuts, q)
    vertices = _vertex_pullback(q, i, repeat=True)
    return tuple(bisect_right(vertices, cut) for cut in validated)


def cut_face_preimages(cuts: CutSet, degree: int, index: int) -> Iterator[CutSet]:
    """Enumerate degree-q cut sets whose d_index is the given cut set.

    The target cuts lie in 1, ..., degree - 1. A new cut must separate
    the old vertices on either side of the corresponding target cut.
    """
    q = _validate_degree(degree, min_degree=1)
    i = _validate_index(index, q)
    validated = _validate_cuts(cuts, q - 1)
    vertices = _vertex_pullback(q, i, repeat=False)
    return product(*(range(vertices[cut - 1], vertices[cut]) for cut in validated))


def _covers_degree(word: CutWord, degree: int) -> bool:
    # After full cut validation every entry lies in 1, ..., degree, so
    # union cardinality tests full coverage without allocating range(1, degree + 1).
    return len(set().union(*word)) == degree


def cut_word_face(
    word: CutWord, degree: int, index: int, *, normalized: bool = False,
) -> CutWord | None:
    """Apply a face factorwise to an ordered tensor monomial.

    With normalized=True, discard a degenerate image in the normalized
    chains, which are the quotient by the degenerate monomials.
    """
    q = _validate_degree(degree, min_degree=1)
    i = _validate_index(index, q)
    validated = _validate_word(word, q)
    vertices = _vertex_pullback(q, i, repeat=False)
    factors = []
    for cuts in validated:
        image = _apply_cut_face(cuts, vertices)
        if image is None:
            return None
        factors.append(image)
    result = tuple(factors)
    if normalized and not _covers_degree(result, q - 1):
        return None
    return result


def normalized_word_boundary(word: CutWord, degree: int) -> dict[CutWord, int]:
    """Return the signed boundary of a tensor monomial in positive degree.

    Monomials need not have the same number of cuts in every factor.
    The result is an integer coefficient map on ordered nondegenerate
    monomials. Degenerate inputs represent zero.
    """
    q = _validate_degree(degree, min_degree=1)
    validated = _validate_word(word, q)
    if not _covers_degree(validated, q):
        return {}
    result: dict[CutWord, int] = defaultdict(int)
    for index in range(q + 1):
        image = cut_word_face(validated, q, index, normalized=True)
        if image is not None:
            result[image] += (-1) ** index
    return {term: value for term, value in result.items() if value}


def _pivot(columns: tuple[int, ...], standard: tuple[int, ...]) -> tuple[int, int] | None:
    for prefix, (column, bit) in enumerate(zip(columns, standard)):
        if column != bit:
            return bit, next(j for j in range(prefix, len(columns)) if columns[j] & bit)
    return None


def _cuts_from_columns(columns: tuple[int, ...], factors: int) -> CutWord:
    rows: list[list[int]] = [[] for _ in range(factors)]
    for column, mask in enumerate(columns, 1):
        while mask:
            bit = mask & -mask
            rows[bit.bit_length() - 1].append(column)
            mask ^= bit
    return tuple(tuple(row) for row in rows)


def _contraction_preimages_iter(probe: CutWord, degree: int) -> Iterator[tuple[CutWord, int]]:
    masks = [0] * degree
    for i, cuts in enumerate(probe):
        for cut in cuts:
            masks[cut - 1] |= 1 << i
    if not all(masks):
        return

    upper = tuple(masks)
    standard = tuple(1 << i for i, cuts in enumerate(probe) for _ in cuts)
    coefficient = 1
    while (pivot := _pivot(upper, standard)) is not None:
        bit, position = pivot
        if upper[position] != bit:
            break

        lower = upper[:position - 1] + (upper[position - 1] | bit,) + upper[position + 1:]
        coefficient *= (-1) ** position
        yield _cuts_from_columns(lower, len(probe)), coefficient

        # The only other upper word whose boundary could contain this lower
        # word places the pivot singleton on the other side of the split.
        upper = lower[:position - 1] + (bit, upper[position - 1]) + lower[position:]
        coefficient *= -(-1) ** position


def contraction_preimages(probe: CutWord, degree: int) -> Iterator[tuple[CutWord, int]]:
    """Evaluate the transpose of the ordered cut contraction at one probe.

    Return signed degree-(degree-1) words that contribute to the selected
    coefficient in the given degree. The matching sorts singleton cut columns
    by factor order and splits the first required factor off to the right.
    A degenerate probe has no preimages in the normalized quotient.
    """
    q = _validate_degree(degree, min_degree=1)
    validated = _validate_word(probe, q)
    return _contraction_preimages_iter(validated, q)
