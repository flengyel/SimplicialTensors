"""Reduce the weight-125 Curtis cycle by first-cut multiplicities over F_5.

Use PYTHONPATH=src and run from the repository root. The measured side
coefficients concern subtraction of the marked multidegree's boundary only.
"""
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations, product
from math import comb

import numpy as np

from curtis_weight125_outer_masks import target_coefficients
from curtis_weight125_reduced_unit import (
    is_matched_upper,
    marked_reduced_word,
    possible_upper_alphabets,
)
from curtis_weight125_tensor_readout import interval_axes
from simplicial_tensors.sphere_cuts import cut_degeneracy, normalized_word_boundary
from simplicial_tensors.tensor_ops import degen, face


def first_cut_choice(word):
    """Choose a name, a number of copies to mark, and the signed lift scalar."""
    carriers = Counter(letter for letter in word if letter[0] == 1)
    copies, name = min((copies, name) for name, copies in carriers.items())
    k = 1
    while copies % (5 * k) == 0:
        k *= 5
    if k == carriers.total():
        return None
    return name, k, -pow(comb(copies, k), -1, 5) % 5


def word_lift(word, degree, choice):
    """Expand the coefficient of t^k in the two tensor degeneracies on a word."""
    name, k, scalar = choice
    copies = [j for j, x in enumerate(word) if x == name]
    base = [cut_degeneracy(x, degree, 0) for x in word]
    selected = cut_degeneracy(name, degree, 1)
    for positions in combinations(copies, k):
        upper = base.copy()
        for j in positions:
            upper[j] = selected
        yield tuple(upper), scalar


def boundary(chain, degree):
    result = Counter()
    for word, c in chain.items():
        for output, sign in normalized_word_boundary(word, degree).items():
            result[output] += c * sign
    return {word: c % 5 for word, c in result.items() if c % 5}


def verify_small():
    """Check the projection wordwise and the cycle property on entire boundaries."""
    alphabet = list(combinations(range(1, 4), 2))
    checked = 0
    for word in product(alphabet, repeat=5):
        if len(set().union(*word)) != 3:
            continue
        choice = first_cut_choice(word)
        if choice:
            output = Counter(boundary(dict(word_lift(word, 3, choice)), 4))
            assert output.pop(word) == 1
            assert all(first_cut_choice(other) is None for other in output)
        checked += 1

    # Take an actual cycle: the whole boundary of a degree-four input.
    alphabet = list(combinations(range(1, 5), 2))
    cycles = 0
    for generators in combinations(alphabet, 4):
        cycle = boundary({generators: 1}, 4)
        if not cycle:
            continue
        residual = Counter(cycle)
        for word, coeff in cycle.items():
            if (choice := first_cut_choice(word)) is not None:
                correction = boundary(dict(word_lift(word, 3, choice)), 4)
                residual.subtract({v: coeff * c for v, c in correction.items()})
        residual = {v: c % 5 for v, c in residual.items() if c % 5}
        assert all(first_cut_choice(v) is None for v in residual)
        assert boundary(residual, 3) == {}
        cycles += 1
    assert checked and cycles
    print(f"Projection checked on {checked} normalized small words and {cycles} cycles.")


@cache
def native_lift(cuts, degree, selected):
    return tuple(degen(axis, int(selected)) for axis in interval_axes(cuts, degree))


@cache
def native_image(cuts, degree, selected, i):
    axes = [face(axis, i) for axis in native_lift(cuts, degree, selected)]
    if not all(axis.any() for axis in axes):
        return None
    return tuple(int(np.flatnonzero(axis)[0]) for axis in axes[1:])


def normalized(image, degree):
    return None not in image and len(set().union(*image)) == degree


def verify_higher_powers():
    # Symmetry lets one test a representative of all binomial(m,k) markings.
    # A circle word in degree 3 has every non-endpoint face available here.
    for copies, expected_k in ((10, 5), (50, 25)):
        ordinary = ((1,),)*copies + ((2,), (3,))
        name, k, scalar = first_cut_choice(ordinary)
        assert name == (1,) and k == expected_k
        assert -scalar * comb(copies, k) % 5 == 1
        for i in range(5):
            image = tuple(native_image(c, 3, j < k, i) for j, c in enumerate(ordinary))
            if i == 1:
                assert image == ordinary
            elif i in (2, 3):
                assert normalized(image, 3)
                carriers = [c for c in image if c[0] == 1]
                assert len(carriers) == k and len(set(carriers)) == 1
                assert first_cut_choice(image) is None
            else:
                assert not normalized(image, 3)


def verify_side_prism(image):
    """Exclude contributions from the support-39 prism on this entire multidegree."""
    counts = Counter(image)
    assert [x[:2] for x in counts if x[0] == 1] == [(1, 3)]
    assert len({x[:x.index(3) + 1] for x in counts if 3 in x}) >= 2
    # Face 4 and later leave these prefixes unchanged in every preimage.
    # The second prefix (1,3) is misplaced, but its level is shared: it
    # cannot be the isolated prefix required by the prism's upper matching.
    for i in range(1, 4):
        assert not any(is_matched_upper(upper, 47, 39)
                       for upper in possible_upper_alphabets(counts, i, 39))


def verify_marked_component():
    word = marked_reduced_word()
    degree = 46
    name, k, scalar = first_cut_choice(word)
    positions = [j for j, x in enumerate(word) if x == name]
    assert k == 1 and len(positions) == 4 and scalar == 1
    assert sum(x[0] == 1 for x in word) == 16
    assert target_coefficients(word)[1] == 1
    # Apply the actual tensor degeneracies and all 48 diagonal faces.
    sectors = defaultdict(list)
    for i in range(degree + 2):
        for pos in positions:
            image = tuple(native_image(x, degree, j == pos, i) for j, x in enumerate(word))
            if normalized(image, degree):
                sectors[tuple(sorted(Counter(image).items()))].append((i, image))
    side_values = Counter()
    surviving = []
    for sector, images in sectors.items():
        i, _ = images[0]
        assert len(images) == 4 and all(j == i for j, _ in images)
        if i == 1:
            assert all(image == word for _, image in images)
            assert -len(images) * scalar % 5 == 1
            continue
        surviving.append(i)
        # The 36 images of decorated names are distinct in this sector.
        # Each measured sequence thus recovers its unique input and marking.
        ordinary = {native_image(x, degree, False, i) for x in word}
        marked = native_image(name, degree, True, i)
        assert len(ordinary) == 35 and marked not in ordinary
        assert len(sector) == 36 and len({v for _, v in images}) == 4
        verify_side_prism(images[0][1])
        for _, image in images:
            assert sum(x[0] == 1 for x in image) == 1
            assert target_coefficients(image)[1] == 0
            side_values[-((-1) ** i) * scalar % 5] += 1
    assert sorted(surviving) == [3, 4, 6, 8, 10, 11, 23, 31, 34, 38]
    assert side_values == {1: 16, 4: 24}
    print("After subtracting the marked component's correction: target word 1 -> 0.")
    print("Forty side probes in ten sectors, previously zero in the prism-reduced cycle:", dict(side_values))


def verify_single_leaf_controls():
    # At a pure power of five, averaging over identical leaves fails.
    # With an explicit Lie tree, choose one occurrence before taking faces.
    degree = 46
    first = tuple(range(1, 9))
    others = [tuple(range(j, j + 8)) for j in (2, 9, 16, 23, 30, 37, 39)]
    for copies in (5, 25):
        # The leading name occurs only once, so its leading ordered word
        # has coefficient one in this left-nested commutator.
        word = tuple(others + [others[-1]]*(125 - copies - len(others)) + [first]*copies)
        assert len(word) == 125 and word.count(word[0]) == 1
        assert first_cut_choice(word) is None
        factors = {(x, j == 124) for j, x in enumerate(word)}
        for i in range(degree + 2):
            if i == 1:
                assert all(native_image(x, degree, sel, i) == x for x, sel in factors)
            else:
                assert any(native_image(x, degree, sel, i) is None for x, sel in factors)
    print("A single marked leaf gives complete Lie fillings of the two weight-125 controls.")


if __name__ == "__main__":
    verify_small()
    verify_higher_powers()
    verify_marked_component()
    verify_single_leaf_controls()
