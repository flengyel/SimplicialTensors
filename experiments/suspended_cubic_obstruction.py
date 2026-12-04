"""Check the cut suspension and the first two integral corrections before suspension."""
from collections import Counter
from itertools import combinations, permutations, product
from math import comb

from cubic_obstruction_cutoffs import (
    first_unresolved_size, ninth_power_census, strictly_raising_split, verify_integral_pivot,
)
from simplicial_tensors.sphere_cuts import cut_degeneracy, cut_face, normalized_word_boundary
from sphere_fiber_filtration import cut_pair_count


def prepend(letter):
    return None if letter is None else (1, *(i + 1 for i in letter))


def check_suspension():
    for r in (2, 3):
        for degree in range(r, 11):
            for letter in combinations(range(1, degree + 1), r):
                lifted = prepend(letter)
                assert cut_face(lifted, degree + 1, 0) is None
                for i in range(degree + 1):
                    assert cut_face(lifted, degree + 1, i + 1) == prepend(cut_face(letter, degree, i))
                    assert cut_degeneracy(lifted, degree + 1, i + 1) == prepend(cut_degeneracy(letter, degree, i))

    checked = 0
    for degree in (4, 5, 6):
        for word in product(combinations(range(1, degree + 1), 2), repeat=3):
            if len(set().union(*word)) != degree:
                continue
            lifted = tuple(map(prepend, word))
            # Insert a circle cut into the shuffle. The collapse retains
            # it only if every letter meets that cut before its own cuts.
            surviving = []
            for i in range(degree + 1):
                old_letters = [cut_degeneracy(letter, degree, i) for letter in word]
                if all(i + 1 < letter[0] for letter in old_letters):
                    surviving.append(tuple((i + 1, *letter) for letter in old_letters))
            assert surviving == [lifted]
            bdry = normalized_word_boundary(word, degree)
            assert normalized_word_boundary(lifted, degree + 1) == {
                tuple(map(prepend, term)): -coefficient for term, coefficient in bdry.items()
            }
            checked += 1
    print(f"Suspension: simplicial identities through degree 10; signed boundary and shuffle on {checked} words.")


def check_before_suspension():
    # All positive profiles of total 18 and pair count <=13, up to permutation.
    profiles = ((3, 3, 2, 2, 2, 2, 2, 2), (4, 2, 2, 2, 2, 2, 2, 2),
                (1, 2, 2, 2, 2, 3, 3, 3))
    counts = Counter()
    for profile in profiles:
        for sizes in set(permutations(profile)):
            level = sum(comb(m, 2) for m in sizes)
            assert strictly_raising_split(sizes) is not None
            counts[level] += 1
    assert counts == {12: 28, 13: 288}
    level, witness = first_unresolved_size(2, 8, 9)
    assert level == 14
    print(f"Strictly increasing corrections on all {sum(counts.values())} profiles through 13.")
    print(f"First profile with a tie in this test: {witness} at {level}.")

    balanced = [(1, 2), (3, 4), (5, 6), (7, 8)] * 2 + [(1, 2)]
    singleton = balanced.copy()
    singleton[1] = (4, 5)
    for letters, old_level in ((balanced, 12), (singleton, 13)):
        word = tuple(sorted(letters))
        assert cut_pair_count(word) == old_level
        verify_integral_pivot(word, 8)
        twice = tuple(prepend(prepend(letter)) for letter in word)
        assert cut_pair_count(twice) == old_level + 72

    _, ranks = ninth_power_census(2, 8)
    print(f"Normalized weight-nine Lie ranks at the two eliminated counts: {ranks[12]:,}, {ranks[13]:,}.")


if __name__ == "__main__":
    check_suspension()
    check_before_suspension()
