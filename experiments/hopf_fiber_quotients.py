"""Check the first cut-pair detections of the Hopf class and its suspension."""

from collections import Counter
from itertools import combinations, product
from math import comb, factorial

from simplicial_tensors.sphere_cuts import cut_degeneracy, cut_face, normalized_word_boundary
from filtered_sphere_fibers import apply_face, commutator, magnus_coefficient, magnus_coefficients
from sphere_fiber_filtration import cut_pair_count, profile_pair_count
from sphere_tensor_fibers import fibers, multinomial


def normalized_brackets(degree):
    letters = combinations(range(1, degree + 1), 2)
    return [pair for pair in combinations(letters, 2) if len(set().union(*pair)) == degree]


def check_hopf():
    # In degree two no disjoint three singleton cuts are available. In all
    # degrees the degree-two terms of a commutator on distinct cuts survive.
    letters = ((1,), (2,))
    assert all(cut_pair_count(word) >= 1 for word in product(letters, repeat=3))
    for degree in (2, 3):
        singletons = [(j,) for j in range(1, degree + 1)]
        for a, b in combinations(singletons, 2):
            assert cut_pair_count((a, b)) == 0
    a, b = letters
    representative = commutator(((a, 1),), ((b, 1),))
    assert all(not apply_face(representative, 2, index) for index in range(3))
    assert magnus_coefficient(representative, (a, b)) == 1
    assert magnus_coefficient(representative, (b, a)) == -1
    # No normalized quadratic brackets in degree three can bound this one.
    assert all(len(set(first + second)) < 3
               for first, second in combinations(((1,), (2,), (3,)), 2))
    print("Hopf class: [g1,g2] has three trivial faces and coefficient +1 on x1 x2.")


def check_suspended_hopf():
    # All cubic monomials disappear through degree 4 at cutoff two.
    # The only quadratic terms needed on the commutator subgroup have distinct letters.
    for degree in (2, 3, 4):
        letters = list(combinations(range(1, degree + 1), 2))
        assert all(cut_pair_count(word) >= 2 for word in product(letters, repeat=3))
        assert all(cut_pair_count(pair) < 2 for pair in combinations(letters, 2))
    targets = normalized_brackets(3)
    assert targets == [((1, 2), (1, 3)), ((1, 2), (2, 3)), ((1, 3), (2, 3))]
    assert all(cut_pair_count(pair) == 1 for pair in targets)
    assert not normalized_brackets(2)
    relations = []
    for a, b in normalized_brackets(4):
        boundary = Counter(normalized_word_boundary((a, b), 4))
        boundary.subtract(normalized_word_boundary((b, a), 4))
        relations.append(tuple(boundary[pair] for pair in targets))
    assert relations == [(0, 1, 0), (-1, 1, -1), (1, 0, -1)]
    detector = (1, 0, 1)
    for column in relations:
        assert sum(x * y for x, y in zip(detector, column)) % 2 == 0
    a, b = targets[0]
    representative = commutator(((a, 1),), ((b, 1),))
    assert all(not apply_face(representative, 3, index) for index in range(4))
    print("Relations B, −A+B−C, A−C give Z/2, detected by A+C mod 2.")
    print("The representative [g12,g13] has four trivial group faces.")


def hopf_on_generator(pair):
    if pair is None:
        return ()
    a, b = pair
    return commutator((((a,), 1),), (((b,), 1),))


def check_filtered_hopf_map():
    # The target is the free group on the one-cut generators. Test every
    # generator through the top degree of the prime-seven calculation.
    for degree in range(2, 15):
        for pair in combinations(range(1, degree + 1), 2):
            word = hopf_on_generator(pair)
            for index in range(degree + 1):
                assert apply_face(word, degree, index) == hopf_on_generator(cut_face(pair, degree, index))
                repeated = tuple((cut_degeneracy(cuts, degree, index), exponent) for cuts, exponent in word)
                assert repeated == hopf_on_generator(cut_degeneracy(pair, degree, index))

    # In a substituted product the old overlaps remain, even when a
    # higher term of either commutator adds further occurrences.
    pairs = list(combinations(range(1, 5), 2))
    supports = {}
    for pair in pairs:
        terms = magnus_coefficients(hopf_on_generator(pair), 5)
        supports[pair] = [term for term in terms if term]
        assert all({cut[0] for cut in term} == set(pair) for term in supports[pair])
    for left, right in product(pairs, repeat=2):
        old_count = cut_pair_count((left, right))
        counts = {cut_pair_count(a + b) for a in supports[left] for b in supports[right]}
        assert min(counts) == old_count
    print("Hopf substitution commutes with faces and degeneracies through degree 14.")


def check_serre_profiles():
    """Count first Serre class input words by profile, without expanding the class."""
    for prime in (2, 3, 5):
        length = 2 * prime
        degree = length - 1
        profiles = list(fibers(length, 1, degree))
        assert len(profiles) == comb(length, 2)
        assert all(profile_pair_count(profile) == 1 for profile in profiles)
        words = sum(multinomial(profile) for profile in profiles)
        assert words == comb(length, 2) * factorial(degree)
        print(f"p={prime}: {len(profiles)} one-pair profiles, {words:,} ordered words.")


if __name__ == "__main__":
    check_hopf()
    check_filtered_hopf_map()
    check_suspended_hopf()
    check_serre_profiles()
