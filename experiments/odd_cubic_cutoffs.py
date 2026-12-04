"""Check order-three cubic classes for the cut models of S², S³ and S⁴.

Rows and columns use the full lexicographic basis of normalized cubic Lyndon
words. The stored duals use indices in that basis, grouped by sign. Use
--discover to derive detectors from the integral cycles and --full to
check each incoming column independently.
"""
import argparse
from collections import Counter
from functools import cache
from itertools import combinations, combinations_with_replacement, permutations, product

from cut_pair_lie_benchmark import assembled_column, full_column
from simplicial_tensors.sphere_cuts import cut_face_preimages
from sphere_fiber_filtration import cut_pair_count, profile_pair_count
from sphere_tensor_fibers import axpy_mod, fibers, field_rank, is_lyndon, multinomial


# Nonnegative integral lift of a mod-3 kernel vector in C_6(S²).
BASE_FILLING = (
    2, 1, 2, 1, 2, 1, 1, 2, 1, 2, 1, 2, 2, 1, 2,
    1, 2, 1, 1, 2, 1, 2, 1, 2, 2, 1, 2, 1, 2, 1,
)

DUAL = {
    2: ((35, 52), (48, 57)),
    3: (
        (289, 425, 718, 729, 743, 752, 809, 811, 817, 833, 834, 876, 886,
         892, 894, 897, 943),
        (415, 439, 644, 716, 735, 736, 738, 748, 877, 884, 893, 902, 910,
         955, 957, 976),
    ),
    4: (
        (1234, 1824, 3353, 3386, 3420, 3435, 3852, 3854, 3870, 3907, 3908,
         4279, 4304, 4320, 4322, 4335, 4709, 5411, 5628, 5696, 5697, 5702,
         5721, 6147, 6195, 6207, 6226, 6234, 6247, 6264, 6381, 6458, 6459,
         6462, 6464, 6521, 6649, 6653, 6662, 6707, 6708, 6838, 6854, 6871,
         6881, 6884, 6889, 7027, 7035, 7038, 7077, 7227, 7230, 7273),
        (1804, 1854, 2909, 3351, 3402, 3403, 3405, 3431, 4280, 4302, 4321,
         4346, 4364, 4741, 4743, 4798, 5630, 5686, 5711, 5729, 5950, 5955,
         5965, 5998, 5999, 6144, 6194, 6212, 6221, 6222, 6225, 6227, 6236,
         6257, 6384, 6436, 6471, 6517, 6784, 6840, 6849, 6853, 6882, 6898,
         6899, 6921, 7025, 7060, 7061, 7063, 7106, 7197),
    ),
}


@cache
def basis(r, degree, weight=3):
    letters = combinations(range(1, degree + 1), r)
    words = []
    for multiset in combinations_with_replacement(letters, weight):
        if len(set().union(*multiset)) == degree:
            words.extend(w for w in set(permutations(multiset)) if is_lyndon(w))
    return sorted(words)


def dual_values(r):
    positive, negative = DUAL[r]
    assert set(positive).isdisjoint(negative)
    return {**dict.fromkeys(positive, 1), **dict.fromkeys(negative, -1)}


def boundary(chain, degree):
    """Evaluate on ordered tensor monomials with the public sphere-cut boundary."""
    image = Counter()
    for word, scalar in chain.items():
        for target, value in full_column(word, degree).items():
            image[target] += scalar * value
    return {word: value for word, value in image.items() if value}


def seed_chains():
    """The original 30-term integral lift and its 45-term Bockstein cycle."""
    filling = dict(zip(basis(2, 6), BASE_FILLING, strict=True))
    triple = boundary(filling, 6)
    assert triple and all(value % 3 == 0 for value in triple.values())
    return filling, {word: value // 3 for word, value in triple.items()}


def prepend_cut(chain, sign):
    """Make a candidate in the next sphere; check its two identities afresh."""
    return {
        tuple((1, *(i + 1 for i in letter)) for letter in word): sign * value
        for word, value in chain.items()
    }


def cubic_census(r, degree):
    """Count normalized Lyndon triples by charge before expanding any brackets."""
    assert degree > r  # no three equal letters cover every position
    word_counts = Counter()
    for profile in fibers(3, r, degree):
        word_counts[profile_pair_count(profile)] += multinomial(profile)
    assert all(value % 3 == 0 for value in word_counts.values())
    return {level: count // 3 for level, count in word_counts.items()}


def dual_preimages(dual, degree):
    """Enumerate every source multiset with a face in a detector multidegree.

    The Lyndon expansion and the change back to bracket coordinates preserve
    letter multiplicity. Every nonzero pairing must therefore occur here.
    """
    candidates = set()
    for target in {tuple(sorted(word)) for word in dual}:
        for face in range(degree + 1):
            preimages = [cut_face_preimages(cuts, degree, face) for cuts in target]
            for source in product(*preimages):
                if len(set().union(*source)) == degree:
                    candidates.update(w for w in set(permutations(source)) if is_lyndon(w))
    return candidates


def pairing(functional, chain):
    return sum(value * functional.get(word, 0) for word, value in chain.items()) % 3


def impose_equation(pivots, coefficients, rhs):
    """Insert a linear equation on a cochain over F_3 into row echelon form."""
    row = {word: value % 3 for word, value in coefficients.items() if value % 3}
    while row:
        pivot = max(row)
        coefficient = row[pivot]
        if pivot not in pivots:
            inverse = pow(coefficient, -1, 3)
            pivots[pivot] = ({w: c * inverse % 3 for w, c in row.items()}, rhs * inverse % 3)
            return True
        previous, constant = pivots[pivot]
        axpy_mod(row, previous, -coefficient, 3)
        rhs = (rhs - coefficient * constant) % 3
    if rhs:
        raise ValueError("the queried columns span the cycle modulo three")
    return False


def discover_detector(cycle, source_degree):
    """Solve h(z)=1, adding only boundary equations violated by the current h."""
    pivots = {}
    impose_equation(pivots, cycle, 1)
    columns = {}
    rounds = 0
    while True:
        rounds += 1
        # Solve in ascending order with every free coordinate set to zero.
        detector = {}
        for pivot, (row, rhs) in sorted(pivots.items()):
            value = (rhs - pairing(detector, row)) % 3
            if value:
                detector[pivot] = value
        assert pairing(detector, cycle) == 1

        additions = 0
        for word in sorted(dual_preimages(detector, source_degree)):
            if word not in columns:
                columns[word] = full_column(word, source_degree)
            column = columns[word]
            if pairing(detector, column):
                additions += impose_equation(pivots, column, 0)
        if not additions:
            return detector, rounds, len(columns)


def verify_example(r, filling, cycle, check_full, discover):
    degree = r + 3
    assert boundary(cycle, degree) == {}
    assert boundary(filling, degree + 1) == {w: 3 * c for w, c in cycle.items()}

    rows = basis(r, degree)
    if discover:
        dual, rounds, touched = discover_detector(cycle, degree + 1)
        print(f'  Found detector in {rounds} rounds from {touched} distinct incoming columns.')
        assert pairing(dual, cycle) == 1
    else:
        dual = {rows[i]: value for i, value in dual_values(r).items()}
        assert pairing(dual, cycle) == {2: 2, 3: 1, 4: 2}[r]

    cutoff = 3 * r - 4
    assert {cut_pair_count(word) for word in cycle} == {cutoff - 1}
    row_census = cubic_census(r, degree)
    source_census = cubic_census(r, degree + 1)
    assert max(row_census) < cutoff and max(source_census) < cutoff
    assert row_census == Counter(map(cut_pair_count, rows))
    source_count = sum(source_census.values())

    candidates = dual_preimages(dual, degree + 1)
    hits = 0
    for word in candidates:
        column = full_column(word, degree + 1)
        hits += not column.keys().isdisjoint(dual)
        assert pairing(dual, column) == 0

    print(f'pi_{degree + 1}(S^{r + 1}), cubic d{degree + 1}: {len(rows)} x {source_count}; '
          f'{len(candidates)} candidate columns, {hits} hits on dual support, '
          f'{len(candidates.union(filling))} distinct incoming columns with the filling; '
          f'|y|={len(filling)}, |z|={len(cycle)}, |dual|={len(dual)}, '
          f'dual(z)={pairing(dual, cycle)} (mod 3), first Q_{cutoff}.', flush=True)

    if check_full:
        sources = basis(r, degree + 1)
        assert len(sources) == source_count and candidates.issubset(sources)
        nonzeros = 0
        direct_hits = 0
        for word in sources:
            column = assembled_column(word, degree + 1, cutoff=None)
            nonzeros += len(column)
            if not column.keys().isdisjoint(dual):
                direct_hits += 1
                assert word in candidates
            assert pairing(dual, column) == 0
        assert hits == direct_hits and nonzeros == {2: 124, 3: 6806, 4: 89216}[r]
        print(f'  All {source_count} columns checked independently: {nonzeros} nonzeros.')


def verify_lower_weights():
    # Linear normalized chains only occur in degree r. A quadratic normalized
    # filling is also impossible in degree r+4 for r=2,3. At r=4 it has to
    # lie in the kernel of the *integral* quadratic boundary: all target
    # quadratic words have a single collision and survive in Q_8.
    assert not basis(2, 6, 2) and not basis(3, 7, 2)
    rows = basis(4, 7, 2)
    assert {cut_pair_count(w) for w in rows} == {1}
    sources = basis(4, 8, 2)
    columns = [full_column(word, 8) for word in sources]
    assert len(sources) == field_rank(columns, 3) == 35
    print('Quadratic d8 for S⁴ has 35 independent columns mod 3, hence over Q.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true',
                        help='compare inverse enumeration to every full signed column')
    parser.add_argument('--discover', action='store_true',
                        help='find each detector from the cycle without using the stored functional')
    args = parser.parse_args()
    filling, cycle = seed_chains()
    for r in (2, 3, 4):
        if r > 2:
            filling = prepend_cut(filling, 1)
            cycle = prepend_cut(cycle, -1)
        verify_example(r, filling, cycle, args.full, args.discover)
    verify_lower_weights()


if __name__ == '__main__':
    main()
