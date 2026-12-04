"""Evaluate ordered fibers of the graded weight-25 and weight-125 sources.

Only mu prefixes are used, with a terminal lambda for each source. The
polynomials are chosen representatives up to the scales of the lambda basis.
"""

from functools import cache
from itertools import product
from math import comb, prod

from simplicial_tensors.sphere_cuts import cut_face_preimages

from curtis_lambda_at_five import LAMBDA, MU, PRIME, basis

INPUT_DIMENSION = 8


def shuffle_coefficient(word, base):
    """Coefficient of the signed sum of left combs over one shuffle."""
    if any(len(cuts) != base for cuts in word):
        return 0
    partition = sorted(word)
    flat = tuple(cut for row in partition for cut in row)
    if sorted(flat) != list(range(1, PRIME * base + 1)):
        return 0
    sign = (-1) ** sum(a > b for i, a in enumerate(flat) for b in flat[i + 1:])
    position = word.index(partition[0])
    # Sum over all combs with the least set as their first variable.
    return sign * (-1) ** position * comb(PRIME - 1, position)


def suspension_coefficient(word, base_degree, coefficient):
    """Evaluate a symbol suspended by appending a common terminal interval."""
    degree = max(max(cuts) for cuts in word)
    assert degree >= base_degree
    suffix = tuple(range(base_degree + 1, degree + 1))
    if any(any(cut not in cuts for cut in suffix) for cuts in word):
        return 0
    return coefficient(tuple(tuple(cut for cut in cuts if cut <= base_degree) for cuts in word))


def bockstein_coefficient(word, base):
    """Coefficient of the integral boundary of a shuffle lift divided by p."""
    multiplicities = [sum(j in cuts for cuts in word) for j in range(1, PRIME * base)]
    if (any(len(cuts) != base for cuts in word) or min(multiplicities) != 1
            or max(multiplicities) != 2 or multiplicities.count(2) != 1):
        return 0
    face = 1 + multiplicities.index(2)
    preimages = (cut_face_preimages(cuts, PRIME * base, face) for cuts in word)
    total = (-1) ** face * sum(
        shuffle_coefficient(lift, base) for lift in product(*preimages)
    )
    assert total % PRIME == 0
    return total // PRIME


def stage_degrees(symbols):
    degree = INPUT_DIMENSION
    yield degree
    for kind, index in symbols:
        degree += (2 * PRIME - 2) * index - (kind == LAMBDA)
        yield degree


def composite_coefficient(word, symbols):
    """Coefficient of an ordered monomial in a normalized composite."""
    *_, domain, degree = stage_degrees(symbols)
    if len(word) != PRIME ** len(symbols) or max(max(cuts) for cuts in word) != degree:
        return 0
    block_length = PRIME ** (len(symbols) - 1)
    blocks = [word[i:i + block_length] for i in range(0, len(word), block_length)]
    outer = tuple(tuple(sorted(set().union(*block))) for block in blocks)
    if any(len(cuts) != domain for cuts in outer):
        return 0
    assert all(kind == MU for kind, _ in symbols[:-1])
    kind, index = symbols[-1]
    base = 2 * index
    if kind == LAMBDA:
        outer_factor = suspension_coefficient(
            outer, PRIME * base - 1, lambda rows: bockstein_coefficient(rows, base)
        )
    else:
        outer_factor = suspension_coefficient(
            outer, PRIME * base, lambda rows: shuffle_coefficient(rows, base)
        )
    if not outer_factor or len(symbols) == 1:
        return outer_factor
    inner_factors = []
    for cuts, block in zip(outer, blocks):
        coordinates = {cut: i for i, cut in enumerate(cuts, 1)}
        reindexed = tuple(tuple(coordinates[cut] for cut in row) for row in block)
        inner_factors.append(composite_coefficient(reindexed, symbols[:-1]))
    return prod(inner_factors) * outer_factor


@cache
def marked_word(symbols):
    """Build a full-coverage word adapted to the given multistage split."""
    *_, domain, degree = stage_degrees(symbols)
    kind, index = symbols[-1]
    base = 2 * index
    if kind == LAMBDA:
        outer_degree = PRIME * base - 1
        outer_partition = (
            (1, *range(2, base + 1)),
            (1, *range(base + 1, 2 * base)),
            *(tuple(range(base * k, base * (k + 1))) for k in range(2, PRIME)),
        )
    else:
        outer_degree = PRIME * base
        outer_partition = tuple(tuple(range(base * k + 1, base * (k + 1) + 1))
                                for k in range(PRIME))
    suffix = tuple(range(outer_degree + 1, degree + 1))
    outer_cuts = tuple(cuts + suffix for cuts in outer_partition)
    assert all(len(cuts) == domain for cuts in outer_cuts)
    if len(symbols) == 1:
        return outer_cuts
    inner = marked_word(symbols[:-1])
    word = tuple(tuple(cuts[i - 1] for i in row)
                 for cuts in outer_cuts for row in inner)
    assert len(word) == PRIME ** len(symbols)
    assert all(len(cuts) == INPUT_DIMENSION for cuts in word)
    assert len(set().union(*word)) == degree
    return word


def main():
    for length in (2, 3):
        symbols = basis(39, length, INPUT_DIMENSION // 2)
        assert len(symbols) == (4 if length == 2 else 6)
        words = [marked_word(monomial) for monomial in symbols]
        matrix = [
            tuple(composite_coefficient(word, monomial) for monomial in symbols)
            for word in words
        ]
        identity = [tuple(int(i == j) for i in range(len(symbols)))
                    for j in range(len(symbols))]
        assert matrix == identity
        print(f"Stem 39, weight {PRIME ** length}: "
              f"identity coefficient matrix on {len(symbols)} marked words.")


if __name__ == "__main__":
    main()
