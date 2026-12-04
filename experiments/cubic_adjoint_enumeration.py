"""Evaluate cubic cochains by signed enumeration of inverse cut faces.

Use --full to compare with all directly assembled columns, and --discover
to compare two ways of finding a detector from the same integral cycle.
Use --next to test two transferred representatives on the simplicial 5-sphere.
"""
import argparse
from collections import Counter
from functools import cache
from itertools import permutations, product

from cut_gaussian_boundaries import cubic_bockstein
from cut_pair_lie_benchmark import assembled_column, full_column
from odd_cubic_cutoffs import (
    basis, boundary, cubic_census, discover_detector, dual_preimages, dual_values,
    impose_equation, pairing, prepend_cut, seed_chains,
)
from simplicial_tensors.sphere_cuts import cut_face_preimages
from sphere_tensor_fibers import expand, is_lyndon


@cache
def lyndon_orderings(letters):
    return tuple(sorted(word for word in set(permutations(letters)) if is_lyndon(word)))


def integral_pairing(functional, chain):
    return sum(coefficient * functional.get(word, 0) for word, coefficient in chain.items())


def tensor_extension(dual):
    """Extend a functional on standard brackets by back substitution on Lyndon words."""
    extended = {}
    for letters in {tuple(sorted(word)) for word in dual}:
        for word in reversed(lyndon_orderings(letters)):
            # [word] has leading term word with coefficient 1. Only later
            # words in its expansion can already have values assigned.
            value = dual.get(word, 0) - integral_pairing(extended, expand(word))
            if value:
                extended[word] = value
    return extended


@cache
def inverse_faces(target, degree):
    """Signed coefficients of the inverse images of one normalized ordered word."""
    signed = Counter()
    # A normalized source contains every cut; its two endpoint faces vanish.
    for face in range(1, degree):
        inverses = [cut_face_preimages(cuts, degree, face) for cuts in target]
        for source in product(*inverses):
            if len(set().union(*source)) == degree:
                signed[source] += (-1) ** face
    return {source: value for source, value in signed.items() if value}


def transpose_boundary(dual, degree, modulus=None):
    """Return the nonzero bracket pairings and counts of words and brackets evaluated."""
    extended = tensor_extension(dual)
    signed = Counter()
    for target, value in extended.items():
        if modulus and value % modulus == 0:
            continue
        for source, incidence in inverse_faces(target, degree).items():
            signed[source] += value * incidence
    if modulus:
        signed = {word: value % modulus for word, value in signed.items() if value % modulus}
    else:
        signed = {word: value for word, value in signed.items() if value}

    result = {}
    tested = 0
    for letters in {tuple(sorted(word)) for word in signed}:
        for word in lyndon_orderings(letters):
            tested += 1
            value = integral_pairing(signed, expand(word))
            if modulus:
                value %= modulus
            if value:
                result[word] = value
    return result, (len(signed), tested)


def discover_by_transpose(cycle, degree):
    """Build a full incoming column only after finding a violated equation."""
    pivots = {}
    impose_equation(pivots, cycle, 1)
    queried = set()
    rounds = 0
    while True:
        rounds += 1
        # Match the baseline's choice of pivots and set free coordinates to zero.
        dual = {}
        for pivot, (row, rhs) in sorted(pivots.items()):
            value = (rhs - pairing(dual, row)) % 3
            if value:
                dual[pivot] = value
        assert pairing(dual, cycle) == 1
        violations, _ = transpose_boundary(dual, degree, 3)
        if not violations:
            return dual, rounds, len(queried)
        assert queried.isdisjoint(violations)
        for word in sorted(violations):
            column = full_column(word, degree)
            assert pairing(dual, column) == violations[word]
            impose_equation(pivots, column, 0)
            queried.add(word)


def exhaustive_check(r, degree, dual, control):
    cochains = (dual, control)
    expected = [{}, {}]
    sources = basis(r, degree)
    for word in sources:
        column = assembled_column(word, degree, cutoff=None)
        for cochain, result in zip(cochains, expected, strict=True):
            value = integral_pairing(cochain, column)
            if value:
                result[word] = value
    for cochain, result in zip(cochains, expected, strict=True):
        integral, _ = transpose_boundary(cochain, degree)
        mod_three, _ = transpose_boundary(cochain, degree, 3)
        assert integral == result
        assert mod_three == {word: v % 3 for word, v in result.items() if v % 3}
    print(f'  Both cochains matched all {len(sources):,} direct columns over Z and F_3.')


def check_bockstein(dual, filling, cycle, degree):
    assert boundary(cycle, degree - 1) == {}
    assert boundary(filling, degree) == {w: 3 * v for w, v in cycle.items()}
    integral, _ = transpose_boundary(dual, degree)
    assert integral and all(value % 3 == 0 for value in integral.values())
    bockstein = {word: value // 3 for word, value in integral.items()}
    assert transpose_boundary(bockstein, degree + 1)[0] == {}
    value = integral_pairing(bockstein, filling)
    assert value == integral_pairing(dual, cycle) and value % 3
    print(f'  Integral Bockstein support {len(bockstein)}, zero coboundary, k(y)={value}.')


def verify(r, filling, cycle, full, discover):
    degree = r + 4
    rows = basis(r, degree - 1)
    dual = {rows[i]: value for i, value in dual_values(r).items()}
    coarse_count = len(dual_preimages(dual, degree))
    mod_three, (words, brackets) = transpose_boundary(dual, degree, 3)
    assert not mod_three
    print(f'S^{r} cut model: {coarse_count} coarse candidate brackets, '
          f'{words} signed ordered words, {brackets} brackets evaluated.')

    # Control: keep alternate entries in the published positive-then-negative ordering.
    control = dict(list(dual.items())[::2])
    failures, _ = transpose_boundary(control, degree, 3)
    assert len(failures) == {2: 4, 3: 61, 4: 367}[r]
    print(f'  Dropping alternate detector entries leaves {len(failures)} violations mod 3.')
    if full:
        exhaustive_check(r, degree, dual, control)

    check_bockstein(dual, filling, cycle, degree)

    if discover:
        old_dual, old_rounds, old_columns = discover_detector(cycle, degree)
        new_dual, rounds, columns = discover_by_transpose(cycle, degree)
        assert new_dual == old_dual and rounds == old_rounds and columns <= old_columns
        print(f'  Same detector in {rounds} rounds: {old_columns} vs {columns} full columns.')


def next_sphere(original_filling, original_cycle):
    """Find two detectors in C_8 of S^5, without forming the full boundary matrix."""
    r = 5
    degree = r + 4
    rows = sum(cubic_census(r, degree - 1).values())
    columns = sum(cubic_census(r, degree).values())
    print(f'S^5 cut model: cubic d9 has {rows:,} rows and {columns:,} columns.')
    shuffle_filling, shuffle_cycle = cubic_bockstein(2)
    for _ in range(2, r):
        shuffle_filling = prepend_cut(shuffle_filling, 1)
        shuffle_cycle = prepend_cut(shuffle_cycle, -1)
    seeds = [(original_filling, original_cycle), (shuffle_filling, shuffle_cycle)]
    for filling, cycle in seeds:
        dual, rounds, queried = discover_by_transpose(cycle, degree)
        candidates = dual_preimages(dual, degree)
        # Independent forward evaluation on a superset of every potentially
        # nonzero coordinate. No other multiset can meet this cochain.
        assert all(not pairing(dual, assembled_column(w, degree, cutoff=None)) for w in candidates)
        residual, (words, brackets) = transpose_boundary(dual, degree, 3)
        assert not residual
        print(f'  {len(cycle)}-term cycle: {rounds} rounds, {queried} columns queried, '
              f'{len(dual)} detector terms. Verification: {words} ordered words, '
              f'{brackets} bracket pairings, {len(candidates)} forward control columns.')
        check_bockstein(dual, filling, cycle, degree)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='check both cochains on every column')
    parser.add_argument('--discover', action='store_true', help='compare detector discovery algorithms')
    parser.add_argument('--next', action='store_true', help='compare two cycles in the next sphere')
    args = parser.parse_args()
    filling, cycle = seed_chains()
    for r in (2, 3, 4):
        if r > 2:
            filling = prepend_cut(filling, 1)
            cycle = prepend_cut(cycle, -1)
        verify(r, filling, cycle, args.full, args.discover)
    if args.next:
        next_sphere(prepend_cut(filling, 1), prepend_cut(cycle, -1))


if __name__ == '__main__':
    main()
