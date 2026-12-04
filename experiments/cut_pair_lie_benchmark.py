"""Signed cutoff comparison for the weight-four Lie complex of the 2-sphere.

By default verify both classes against the full signed boundary. Use
--assemble excess or --assemble pairs to construct just those two matrices.
"""
import argparse
from collections import Counter
from functools import cache
from itertools import combinations, combinations_with_replacement, permutations
from math import comb

from simplicial_tensors.sphere_cuts import cut_face, normalized_word_boundary
from sphere_fiber_filtration import profile_pair_count
from sphere_tensor_fibers import expand, fibers, is_lyndon, multinomial


# Indices are zero-based in the full lexicographically sorted Lyndon basis.
LIFT = (
    102, 103, 104, 126, 127, 128, 150, 151, 152, 174, 175, 176, 198, 258,
    318, 654, 659, 711, 717, 769, 774, 1086, 1091, 1164, 1211, 1480, 1526,
)
DUAL = {6: (258, 440, 441, 949, 950, 1427), 5: (234, 292, 357, 679)}


def counts(word, degree):
    multiplicities = [0] * degree
    for left, right in word:
        multiplicities[left - 1] += 1
        multiplicities[right - 1] += 1
    return multiplicities


def charge(occupancy):
    return sum(comb(n, 2) for n in occupancy)


def basis(degree, weight=4, cutoff=None):
    letters = combinations(range(1, degree + 1), 2)
    result = []
    for multiset in combinations_with_replacement(letters, weight):
        occupancy = counts(multiset, degree)
        if 0 in occupancy or (cutoff is not None and charge(occupancy) >= cutoff):
            continue
        result.extend(word for word in set(permutations(multiset)) if is_lyndon(word))
    return sorted(result)


def lyndon_coordinates(polynomial):
    """Eliminate least words using the unit leading term of each standard bracket."""
    residual = {w: c for w, c in polynomial.items() if c}
    result = {}
    while residual:
        word = min(residual)
        assert is_lyndon(word)
        coefficient = result[word] = residual[word]
        for term, value in expand(word).items():
            remainder = residual.get(term, 0) - coefficient * value
            if remainder:
                residual[term] = remainder
            else:
                residual.pop(term, None)
    return result


def full_column(word, degree):
    """Reference calculation: take the library's signed boundary on each ordered word."""
    image = Counter()
    for monomial, scalar in expand(word).items():
        for target, coefficient in normalized_word_boundary(monomial, degree).items():
            image[target] += scalar * coefficient
    return lyndon_coordinates(image)


cached_face = cache(cut_face)


def assembled_column(word, degree, cutoff):
    """Reject a cut profile before substituting into its bracket."""
    image = Counter()
    if cutoff is not None:
        occupancy = counts(word, degree)
        level = charge(occupancy)
    # Endpoint faces kill a letter of each normalized word.
    for i in range(1, degree):
        if cutoff is not None and level + occupancy[i - 1] * occupancy[i] >= cutoff:
            continue
        substitution = {pair: cached_face(pair, degree, i) for pair in set(word)}
        if None in substitution.values():
            continue
        sign = (-1) ** i
        for monomial, scalar in expand(word).items():
            target = tuple(substitution[pair] for pair in monomial)
            image[target] += sign * scalar
    return lyndon_coordinates(image)


def face_matrix(degree, *, weight=4, cutoff=None, reference=False):
    rows = basis(degree - 1, weight, cutoff)
    sources = basis(degree, weight, cutoff)
    index = {word: i for i, word in enumerate(rows)}
    columns = []
    for word in sources:
        values = full_column(word, degree) if reference else assembled_column(word, degree, cutoff)
        columns.append({index[w]: c for w, c in values.items()})
    return rows, columns


def apply(columns, vector):
    result = Counter()
    for j, scalar in vector.items():
        for i, value in columns[j].items():
            result[i] += scalar * value
    return {i: c for i, c in result.items() if c}


def parity_rank(columns):
    pivots = {}
    for column in columns:
        bits = sum(1 << i for i, c in column.items() if c % 2)
        while bits:
            head = bits.bit_length() - 1
            if head not in pivots:
                pivots[head] = bits
                break
            bits ^= pivots[head]
    return len(pivots)


def enumerated_rows(degree, cutoff):
    # Four-letter periodic words have at most two distinct letters and cover
    # at most four cuts. Each cyclic orbit here has four members and one Lyndon word.
    assert degree > 4
    total = sum(multinomial(profile) for profile in fibers(4, 2, degree)
                if cutoff is None or profile_pair_count(profile) < cutoff)
    rows, remainder = divmod(total, 4)
    assert remainder == 0
    return rows


def check_matrix(degree, cutoff, full, cycle):
    old_rows, old_columns = full
    rows, columns = face_matrix(degree, cutoff=cutoff)
    assert len(columns) == len(old_columns)  # both cutoffs retain all source columns
    assert len(rows) == enumerated_rows(degree - 1, cutoff)
    new_index = {word: i for i, word in enumerate(rows)}
    keep = {i: new_index[w] for i, w in enumerate(old_rows) if w in new_index}
    for old, new in zip(old_columns, columns, strict=True):
        assert new == {keep[i]: c for i, c in old.items() if i in keep}
    detector = [keep[i] for i in DUAL[degree - 1]]
    assert all(sum(col.get(i, 0) for i in detector) % 2 == 0 for col in columns)
    assert sum(cycle.get(i, 0) for i in DUAL[degree - 1]) % 2 == 1
    return len(rows), len(columns), sum(map(len, columns)), parity_rank(columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble', choices=('excess', 'pairs'))
    args = parser.parse_args()
    if args.assemble:
        for degree, cutoff in ((7, 3), (6, 4)):
            # At these two degrees the excess cutoff retains every source and target.
            rows, columns = face_matrix(degree, cutoff=cutoff if args.assemble == 'pairs' else None)
            print(degree, len(rows), len(columns), sum(map(len, columns)))
        return

    full = {q: face_matrix(q, reference=True) for q in (5, 6, 7)}
    for q in (6, 7):
        assert all(not apply(full[q - 1][1], col) for col in full[q][1])
    y = dict.fromkeys(LIFT, 1)
    twice_z = apply(full[6][1], y)
    assert len(twice_z) == 42 and all(c % 2 == 0 for c in twice_z.values())
    z = {i: c // 2 for i, c in twice_z.items()}
    assert not apply(full[5][1], z)
    levels = [charge(counts(full[6][0][i], 5)) for i in z]
    assert min(levels) == 3 and levels.count(3) == 32
    assert [z.get(i, 0) for i in DUAL[5]] == [0, -1, 0, 0]

    expected = {7: (1755, 1890, 7194, 1239), 6: (510, 2115, 3088, 486)}
    full_expected = {7: (2115, 1890, 9601, 1260), 6: (1080, 2115, 8117, 854)}
    for degree, cutoff, target in ((7, 3, y), (6, 4, z)):
        rows, columns = full[degree]
        assert len(rows) == enumerated_rows(degree - 1, None)
        stats = len(rows), len(columns), sum(map(len, columns)), parity_rank(columns)
        assert stats == full_expected[degree]
        filtered = check_matrix(degree, cutoff, full[degree], target)
        assert filtered == expected[degree]
        print(f'd{degree} (rows, columns, integer nonzeros, mod-2 rank): {stats} -> {filtered}')
    assert len(full[7][0]) - full_expected[7][-1] - full_expected[6][-1] == 1

    # A possible group filling in degree six must have zero cubic component.
    rows, cubic = face_matrix(6, weight=3, reference=True)
    assert len(rows) == 60 and len(cubic) == parity_rank(cubic) == 30
    assert all(charge(counts(w, 5)) == 1 for w in rows)
    cubic_rows, cubic_out = face_matrix(5, weight=3, reference=True)
    assert len(cubic_rows) == 38 and len(cubic_out) == 60 and parity_rank(cubic_out) == 30
    assert all(not apply(cubic_out, col) for col in cubic)
    print('Verified integral d²=0, dy=2z, both parity certificates, and injectivity of cubic d6.')


if __name__ == '__main__':
    main()
