"""Detect the first odd-primary shuffle Bockstein using first and last cuts."""
from collections import Counter
from itertools import chain, combinations, permutations
from math import comb, factorial

from prime_shuffle_bockstein import comb_data, matchings, orientation
from simplicial_tensors.sphere_cuts import cut_word_face, normalized_word_boundary
from sphere_tensor_fibers import field_rank


def openings_first(p):
    """Match all p first cuts to the p subsequent last cuts."""
    for ends in permutations(range(p + 1, 2*p + 1)):
        yield tuple(zip(range(1, p + 1), ends))


def double_cut_type(word):
    """The two letters meeting at the unique double cut use it first or last."""
    occupied = Counter(chain.from_iterable(word))
    j, = [j for j, count in occupied.items() if count == 2]
    ends = sorted(letter.index(j) for letter in word if j in letter)
    return ("FF", "FL", "LL")[sum(ends)]


def boundary_columns(p, sources, allowed):
    """Return incoming integral Lie columns in the target's right-comb bases."""
    _, combs, _ = comb_data(p)
    row_types = []
    rows = {}
    columns = []
    lift_boundary = Counter()
    for pairs in sources:
        faces = []
        for image, value in normalized_word_boundary(pairs, 2*p).items():
            kind = double_cut_type(image)
            if kind in allowed:
                faces.append((image, value, kind, image.index(max(image))))
        sign = orientation(pairs)
        # The lift on this matching is the signed sum of these basis brackets.
        for terms in combs.values():
            column = Counter()
            for image, value, kind, largest in faces:
                for order, coefficient in terms.items():
                    # A right comb ending in the largest target letter has
                    # exactly one tensor term ending in that letter.
                    if order[-1] == largest:
                        word = tuple(image[i] for i in order)
                        if word not in rows:
                            rows[word] = len(row_types)
                            row_types.append(kind)
                        column[rows[word]] += value * coefficient
            columns.append(column)
            for row, coefficient in column.items():
                lift_boundary[row] += sign * coefficient
    assert all(c % p == 0 for c in lift_boundary.values())
    cycle = {row: c//p for row, c in lift_boundary.items() if c}
    return row_types, columns, cycle


def ranks(columns, cycle, p):
    return field_rank(columns, p), field_rank(chain(columns, (cycle,)), p)


def cubic_subsets():
    p = 3
    kinds = ("FF", "FL", "LL")
    rows, columns, cycle = boundary_columns(p, matchings(tuple(range(1, 7))), kinds)
    assert len(rows) == 60 and len(columns) == 30 and len(cycle) == 4
    expected = {(): (0, 0), ("FF",): (18, 18), ("FL",): (18, 18),
                ("LL",): (18, 18), ("FF", "FL"): (28, 28),
                ("FF", "LL"): (23, 24), ("FL", "LL"): (28, 28), kinds: (29, 30)}
    for size in range(4):
        for allowed in combinations(kinds, size):
            projected = [{i: c for i, c in v.items() if rows[i] in allowed}
                         for v in columns]
            z = {i: c for i, c in cycle.items() if rows[i] in allowed}
            result = ranks(projected, z, p)
            assert result == expected[allowed]
            print(f'p=3, {allowed}: rank {result[0]} -> {result[1]}')


def same_ordinal_sector(p):
    """FF and LL preserve the pattern of first and last cuts on splitting."""
    sources = list(openings_first(p))
    hits = Counter()
    for pairs in sources:
        for image in normalized_word_boundary(pairs, 2*p):
            if double_cut_type(image) in ("FF", "LL"):
                hits[tuple(sorted(image))] += 1
    assert len(sources) == factorial(p)
    assert len(hits) == (p - 1) * factorial(p) and set(hits.values()) == {2}
    print(f'p={p}: {len(sources):,} matchings, {len(hits):,} FF/LL target multisets')
    if p == 7:
        return
    rows, columns, cycle = boundary_columns(p, sources, {"FF", "LL"})
    combs_per_multiset = factorial(p - 1)
    assert len(rows) == len(hits) * combs_per_multiset
    assert len(columns) == len(sources) * combs_per_multiset
    result = ranks(columns, cycle, p)
    assert result == (len(columns) - 1, len(columns))
    print(f'  matrix {len(rows):,} x {len(columns):,}; '
          f'rank {result[0]:,} -> {result[1]:,}')


def cyclic_trace_certificate(prime):
    """Verify a mod-p cocycle on 2(p-1)^2 ordered tensor coordinates.

    Consecutive cyclic rotations of the crossing matching (i, i+p) are
    joined by p-1 adjacent opening swaps and then p-1 closing swaps.
    The transpose of the resulting integer cochain is the cyclic trace
    minus p times its starting coordinate. The cyclic trace vanishes on
    Lie brackets; division of the shuffle boundary by p gives the pairing.
    """
    openings = list(range(prime))
    closings = openings.copy()

    def top_word():
        # Tensor factor label is the position in this tuple.
        return tuple((openings.index(label) + 1, prime + closings.index(label) + 1)
                     for label in range(prime))

    def shuffle_coefficient(word):
        slot = word.index(max(word)) + 1
        return orientation(sorted(word)) * (-1)**(prime - slot) * comb(prime - 1, slot - 1)

    start = top_word()
    orbit = [start]
    cochain = {}
    transpose = Counter()
    pairing = 0
    for rotation in range(1, prime):
        for half, order in enumerate((openings, closings)):
            for i in range(prime - 1):
                swap = half * (prime - 1) + i + 1
                face = half * prime + i + 1
                before = top_word()
                order[i], order[i+1] = order[i+1], order[i]
                after = top_word()
                # The shared cut has size two and all others are singletons.
                # Therefore these two parents are the complete incoming row.
                row = cut_word_face(before, 2 * prime, face, normalized=True)
                assert row is not None and row == cut_word_face(after, 2 * prime, face, normalized=True)
                assert row not in cochain
                coefficient = (prime - rotation) * (-1)**(swap + face)
                cochain[row] = coefficient
                signed = coefficient * (-1)**face
                transpose[before] += signed
                transpose[after] += signed
                numerator = (-1)**face * (shuffle_coefficient(before) + shuffle_coefficient(after))
                assert numerator % prime == 0
                pairing += coefficient * (numerator // prime)
        orbit.append(top_word())

    rotations = {start[i:] + start[:i] for i in range(prime)}
    assert len(orbit) == len(rotations) == prime and set(orbit) == rotations
    expected = {word: 1 for word in rotations}
    expected[start] -= prime
    assert {word: n for word, n in transpose.items() if n} == expected
    assert len(cochain) == 2 * (prime - 1)**2
    assert all(value % prime for value in cochain.values())
    assert pairing == -shuffle_coefficient(start) and abs(pairing) == 1
    return len(cochain), pairing


if __name__ == '__main__':
    cubic_subsets()
    for prime in (3, 5, 7):
        same_ordinal_sector(prime)
    for prime in (3, 5, 7, 11, 13, 17, 19):
        size, pairing = cyclic_trace_certificate(prime)
        print(f'p={prime}: cyclic trace cocycle on {size} tensor words; pairing {pairing:+d}')
