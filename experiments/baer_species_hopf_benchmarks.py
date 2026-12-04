"""Integral Hopf presentations and mod-two tests on suspended Hopf composites."""
import argparse
from collections import Counter
from functools import cache
from itertools import combinations, combinations_with_replacement, permutations
from math import comb

from baer_ordinal_fibers import mixed_pairs
from cut_pair_lie_benchmark import full_column, lyndon_coordinates
from filtered_sphere_fibers import apply_face, commutator
from simplicial_tensors.sphere_cuts import cut_face
from sphere_fiber_filtration import cut_pair_count
from sphere_tensor_fibers import bracket, expand, is_lyndon
from two_primary_cut_bounds import hopf_composite


def quadratic(r):
    """Verify every integral relation and its two orientations, including zero columns."""
    degree = r + 2
    letters = combinations(range(1, degree + 1), r)
    picture = Counter()
    full_columns = 0
    full_nonzeros = 0
    short_nonzeros = 0
    for word in combinations(letters, 2):
        if len(set().union(*word)) != degree:
            continue
        full_columns += 1
        assert cut_pair_count(word) == r - 2
        column = full_column(word, degree)
        full_nonzeros += len(column)
        projected = []
        for target, value in column.items():
            assert cut_pair_count(target) == r - 1
            if mixed_pairs(target):
                continue
            omissions = sorted(i for letter in target for i in range(1, degree) if i not in letter)
            assert omissions[1] == omissions[0] + 1 and abs(value) == 1
            projected.append((omissions[0], value))
        if mixed_pairs(word):
            assert not projected
            continue
        projected.sort()
        short_nonzeros += len(projected)
        if projected:
            (i, a), (j, b) = projected
            picture[(i, j, a * b)] += 1
        else:
            picture[()] += 1
    expected = Counter({(i, j, sign): 1 for i, j in combinations(range(1, r + 1), 2)
                        for sign in (-1, 1)})
    expected[()] = r - 1
    assert picture == expected
    assert full_columns == 3 * comb(r + 2, 4)
    assert full_nonzeros == 2 * (r + 1) * comb(r, 2)
    assert short_nonzeros == 4 * comb(r, 2)
    left, right = tuple(range(1, r + 1)), tuple(range(1, r)) + (r + 1,)
    representative = commutator(((left, 1),), ((right, 1),))
    assert all(not apply_face(representative, r + 1, i) for i in range(r + 2))
    assert mixed_pairs((left, right)) == 0
    print(f"eta_{r+1}: pair-only {comb(r+1, 2)} x {full_columns} ({full_nonzeros} entries); "
          f"mixed=0 {r} x {sum(picture.values())} ({short_nonzeros} entries); "
          f"integral quotient Z/2, generator detected by sum mod two.")


def covering_multisets(r, degree, weight):
    letters = combinations(range(1, degree + 1), r)
    for multiset in combinations_with_replacement(letters, weight):
        if len(set().union(*multiset)) == degree:
            yield multiset


def lyndon_words(multiset):
    return sorted(word for word in set(permutations(multiset)) if is_lyndon(word))


def add_parity_vector(pivots, indices):
    vector = sum(1 << i for i in indices)
    while vector:
        head = vector.bit_length() - 1
        if head not in pivots:
            pivots[head] = vector
            return 1
        vector ^= pivots[head]
    return 0


def square(r, *, mixed_only=False):
    """Compare full, pair-only and mixed-pair boundary ranks at weight four."""
    degree = r + 2
    cuts = [tuple(range(1, r)) + (j,) for j in range(r, degree + 1)]
    poly = hopf_composite([{(letter,): 1} for letter in cuts], bracket)
    cycle = lyndon_coordinates(poly)
    cutoff = (r - 1) * 6 + 1
    assert {cut_pair_count(w) for w in poly} == {cutoff}
    assert {mixed_pairs(w) for w in poly} == {0}

    rows = {}
    outgoing = {}
    for multiset in covering_multisets(r, degree, 4):
        assert cut_pair_count(multiset) <= cutoff
        if mixed_only and mixed_pairs(multiset):
            continue
        for word in lyndon_words(multiset):
            rows[word] = len(rows)
            image = full_column(word, degree)
            if mixed_only:
                image = {w: c for w, c in image.items() if not mixed_pairs(w)}
            outgoing[word] = image

    def check_cycle(vector):
        image = Counter()
        for word, scale in vector.items():
            for target, value in outgoing[word].items():
                image[target] += scale * value
        assert not any(image.values())

    check_cycle(cycle)
    pivots = {}
    size = nonzeros = 0
    face = cache(cut_face)
    for n, multiset in enumerate(covering_multisets(r, degree + 1, 4)):
        if n % 256 == 0:
            expand.cache_clear()
        assert cut_pair_count(multiset) <= cutoff
        if mixed_only and mixed_pairs(multiset):
            continue
        substitutions = []
        for i in range(1, degree + 1):
            targets = {letter: face(letter, degree + 1, i) for letter in set(multiset)}
            if None not in targets.values():
                substitutions.append(((-1) ** i, targets))
        for word in lyndon_words(multiset):
            image = Counter()
            for sign, targets in substitutions:
                for monomial, coefficient in expand(word).items():
                    image[tuple(targets[a] for a in monomial)] += sign * coefficient
            column = lyndon_coordinates(image)
            if size % 127 == 0:
                assert column == full_column(word, degree + 1)
            if mixed_only:
                column = {w: c for w, c in column.items() if w in rows}
            check_cycle(column)
            size += 1
            nonzeros += len(column)
            add_parity_vector(pivots, (rows[w] for w, v in column.items() if v % 2))
    rank = len(pivots)
    assert add_parity_vector(pivots, (rows[w] for w, v in cycle.items() if v % 2)) == 1
    result = len(rows), size, nonzeros, rank
    mode = "mixed=0" if mixed_only else "pair-only/full"
    print(f"eta_{r+1} eta_{r+2}: {mode} (rows, columns, signed nonzero entries,"
          f" F2 rank) {result}; adjoining the cycle increases rank by one.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble", choices=("pairs", "mixed"), help="assemble just one filtration")
    parser.add_argument("--square", type=int, choices=(3, 4), help="run only this base dimension")
    args = parser.parse_args()
    if args.square is None:
        for sphere_cuts in range(2, 11):
            quadratic(sphere_cuts)
    cases = {
        3: (2175, 25950, 49461, 2114, 195, 2124, 4947, 185),
        4: (11700, 289800, 417784, 11549, 360, 5820, 14283, 347),
    }
    for dimension in [args.square] if args.square else cases:
        expected = cases[dimension]
        if args.assemble != "mixed":
            assert square(dimension) == expected[:4]
        if args.assemble != "pairs":
            assert square(dimension, mixed_only=True) == expected[4:]
