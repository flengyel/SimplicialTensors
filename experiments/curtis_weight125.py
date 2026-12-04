"""Test the weight-125 obstruction and an order-five control in the same Lie power.

The stem-39 calculation uses the first differential in lambda coordinates.
The ordered tensor calculation uses a different chain, in degree 999 on S^8.
"""
from collections import Counter
from itertools import combinations, permutations, product
from math import comb, factorial

from curtis_lambda_at_five import LAMBDA, MU, PRIME, basis, differential, rank
from simplicial_tensors.sphere_cuts import (
    cut_face_preimages, cut_word_face, normalized_word_boundary,
)


def check_source():
    source = basis(39, 2, 4)
    target = basis(38, 3, 4)
    assert source == tuple(((MU, i), (LAMBDA, 5 - i)) for i in range(1, 5))
    matrix = {w: tuple(differential(v).get(w, 0) for v in source) for w in target}
    rows = [matrix[((LAMBDA, i), (MU, 4 - i), (LAMBDA, 1))] for i in (1, 2, 3)]
    assert rows == [(1, 0, 0, 1), (0, 1, 0, 4), (0, 0, 1, 1)]

    def values(rows, coordinates):
        return tuple(sum(x*y for x, y in zip(row, coordinates)) % PRIME for row in rows)

    kernel = []
    for c in product(range(PRIME), repeat=4):
        vanishes = not any(values(rows, c))
        assert vanishes == (not any(values(matrix.values(), c)))
        if vanishes:
            kernel.append(c)
    assert kernel == [(k, -k % PRIME, k, -k % PRIME) for k in range(PRIME)]
    assert values(rows, (1, 1, 1, 1)) == (2, 0, 2)
    print("Stem 39: three coordinates suffice; the kernel is the alternating line.")


def check_configuration_layers():
    """Ordered configurations of two and three points in the open 2-cell."""
    for support, expected in [(2, {3: 1, 4: 1}), (3, {4: 2, 5: 3, 6: 1})]:
        rows = {}
        dimensions = {}
        ranks = {}
        for q in range(1, 2 * support + 1):
            cuts = combinations(range(1, q + 1), 2)
            words = [w for w in permutations(cuts, support) if len(set().union(*w)) == q]
            columns = []
            for w in words:
                col = [0] * len(rows)
                for v, coefficient in normalized_word_boundary(w, q).items():
                    if len(set(v)) == support:
                        col[rows[v]] = coefficient % PRIME
                columns.append(col)
            dimensions[q] = len(words)
            ranks[q] = rank(columns)
            rows = {w: i for i, w in enumerate(words)}
        homology = {q: dim - ranks[q] - ranks.get(q + 1, 0) for q, dim in dimensions.items()}
        assert {q: dim for q, dim in homology.items() if dim} == expected
    print("Exact-support cut complexes on S²: calculated mod-5 ranks for two and three points.")


def top_coefficient(word):
    """Coefficient of the integral left-comb lift on a top cut partition."""
    cuts = [c for block in word for c in block]
    assert sorted(cuts) == list(range(1, len(cuts) + 1))
    inversions = sum(a > b for i, a in enumerate(cuts) for b in cuts[i+1:])
    pivot = next(i for i, block in enumerate(word) if 1 in block)
    return (-1)**(inversions + pivot) * comb(len(word) - 1, pivot)


def check_shuffle_control():
    weight, cuts_per_slot = 125, 8
    degree = weight * cuts_per_slot
    # The Lie shuffle relation has exactly one term per interleaving.
    shuffles = comb(weight, 25)
    multiplier, remainder = divmod(shuffles - PRIME, weight)
    assert remainder == 0 and multiplier == 1040438732307841539647300

    # The pivot slot contains cut 1. Swapping cuts 1 and 2 can change it.
    coefficients = [(-1)**j * comb(weight - 1, j) for j in range(weight)]
    assert all(c % PRIME == 1 for c in coefficients)
    assert Counter(c % 25 for c in coefficients) == {1: 50, 21: 50, 6: 25}
    pairs = sum((a-b) % 25 != 0 for a, b in combinations(coefficients, 2))
    assert pairs == 5000
    arrangements, remainder = divmod(factorial(degree - 2),
                                     factorial(7)**2 * factorial(8)**123)
    assert remainder == 0
    print(f"Degree 999 control: {pairs} slot pairs; "
          f"the number of nonzero coordinates mod 5 has {len(str(pairs * arrangements))} digits.")

    # Fix the first two cut colors to be 0 and 25, then sort the others.
    slots = [0, 25]
    for slot in range(weight):
        count = cuts_per_slot - int(slot in (0, 25))
        slots.extend([slot] * count)
    word = tuple(tuple(i for i, color in enumerate(slots, 1) if color == slot)
                 for slot in range(weight))
    face = cut_word_face(word, degree, 1, normalized=True)
    assert face is not None
    preimages = product(*(cut_face_preimages(block, degree, 1) for block in face))
    lifts = [w for w in preimages if len(set().union(*w)) == degree]
    assert len(lifts) == 2 and word in lifts
    numerator = -sum(top_coefficient(w) for w in lifts)
    coefficient, remainder = divmod(numerator, PRIME)
    assert remainder == 0 and coefficient == 20808774646156830792946001
    assert coefficient % PRIME == 1 and shuffles % 25 == 5
    print(f"Two ordered preimages give coefficient {coefficient}, congruent to 1 mod 5.")


if __name__ == "__main__":
    check_source()
    check_configuration_layers()
    check_shuffle_control()
