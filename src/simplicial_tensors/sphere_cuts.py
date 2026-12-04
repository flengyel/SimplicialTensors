"""Sparse faces and normalized boundaries for ordered sphere tensors.

A nonbasepoint degree-q simplex of the standard simplicial r-sphere is
given by r cuts in 1, ..., q. The cuts partition the q+1 vertices into
r+1 nonempty intervals. It is represented by the tensor product of the
interval indicator vectors in the unshifted SparseTensor module.
"""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterator
from functools import lru_cache
from itertools import product

from .rank_shifted import SparseTensor


CutSet = tuple[int, ...]
CutWord = tuple[CutSet, ...]

__all__ = [
    "cut_face", "cut_degeneracy", "cut_face_preimages", "cut_word_face",
    "normalized_word_boundary", "contraction_preimages",
]


@lru_cache(maxsize=32)
def _vertex_labels(degree: int) -> SparseTensor:
    # Use positive labels so vertex zero still has a nonzero coordinate.
    return SparseTensor(degree, (0,), {(j,): j + 1 for j in range(degree + 1)})


@lru_cache(maxsize=512)
def _vertex_pullback(degree: int, index: int, repeat: bool) -> tuple[int, ...]:
    axis = _vertex_labels(degree)
    image = axis.degeneracy(index) if repeat else axis.face(index)
    return tuple(int(image.entries[(j,)]) for j in range(image.degree + 1))


def cut_face(cuts: CutSet, degree: int, index: int) -> CutSet | None:
    """Apply d_index to increasing cuts in 1, ..., degree.

    Return None if deletion makes an interval empty. The empty cut set
    represents the nonbasepoint of the simplicial 0-sphere.
    """
    vertices = _vertex_pullback(degree, index, repeat=False)
    image = tuple(bisect_right(vertices, cut) for cut in cuts)
    if image and (image[0] == 0 or image[-1] == len(vertices)
                  or len(set(image)) != len(cuts)):
        return None
    return image


def cut_degeneracy(cuts: CutSet, degree: int, index: int) -> CutSet:
    """Apply s_index to increasing cuts in 1, ..., degree."""
    vertices = _vertex_pullback(degree, index, repeat=True)
    return tuple(bisect_right(vertices, cut) for cut in cuts)


def cut_face_preimages(cuts: CutSet, degree: int, index: int) -> Iterator[CutSet]:
    """Enumerate degree-q cut sets whose d_index is the given cut set.

    The target cuts lie in 1, ..., degree - 1. A new cut must separate
    the old vertices on either side of the corresponding target cut.
    """
    vertices = _vertex_pullback(degree, index, repeat=False)
    return product(*(range(vertices[cut - 1], vertices[cut]) for cut in cuts))


def _covers_degree(word: CutWord, degree: int) -> bool:
    # A common missing cut means that every factor repeats the same vertex.
    return len(set().union(*word)) == degree


def cut_word_face(
    word: CutWord, degree: int, index: int, *, normalized: bool = False,
) -> CutWord | None:
    """Apply a face factorwise to an ordered tensor monomial.

    With normalized=True, discard a degenerate image in the normalized
    chains, which are the quotient by the degenerate monomials.
    """
    factors = []
    for cuts in word:
        image = cut_face(cuts, degree, index)
        if image is None:
            return None
        factors.append(image)
    result = tuple(factors)
    if normalized and not _covers_degree(result, degree - 1):
        return None
    return result


def normalized_word_boundary(word: CutWord, degree: int) -> dict[CutWord, int]:
    """Return the signed boundary of a tensor monomial in positive degree.

    Monomials need not have the same number of cuts in every factor.
    The result is an integer coefficient map on ordered nondegenerate
    monomials. Degenerate inputs represent zero.
    """
    if degree <= 0:
        raise ValueError("the normalized boundary requires positive degree")
    if not _covers_degree(word, degree):
        return {}
    result: dict[CutWord, int] = defaultdict(int)
    for index in range(degree + 1):
        image = cut_word_face(word, degree, index, normalized=True)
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


def contraction_preimages(probe: CutWord, degree: int) -> Iterator[tuple[CutWord, int]]:
    """Evaluate the transpose of the ordered cut contraction at one probe.

    Return signed degree-(degree-1) words that contribute to the selected
    coefficient in the given degree. The matching sorts singleton cut columns
    by factor order and splits the first required factor off to the right.
    A degenerate probe has no preimages in the normalized quotient.
    """
    if degree <= 0:
        raise ValueError("the contraction probe requires positive degree")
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
