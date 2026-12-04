"""Check a second differential in the cut-fiber filtration of the ordinary Lie cube."""

from collections import Counter, defaultdict
from itertools import combinations, product
from math import comb

from simplicial_tensors.sphere_cuts import cut_word_face, normalized_word_boundary

from sphere_tensor_fibers import add, bracket, fibers, multinomial


def cut_pair_count(word):
    """Count pairs of factors cutting at the same position, once per position."""
    multiplicities = Counter(cut for letter in word for cut in letter)
    return sum(comb(size, 2) for size in multiplicities.values())


def profile_pair_count(profile):
    """Compute the same statistic from a mask-to-frequency table."""
    return sum(count * comb(mask.bit_count(), 2) for mask, count in profile.items())


def check_lie_cube():
    def letter(a, b):
        return {((a, b),): 1}

    source = bracket(letter(1, 2), bracket(letter(3, 4), letter(3, 5)))
    target = bracket(letter(1, 2), bracket(letter(2, 3), letter(2, 4)))
    assert {cut_pair_count(word) for word in source} == {1}
    assert {cut_pair_count(word) for word in target} == {3}
    assert target[((1, 2), (2, 3), (2, 4))] == 1

    for index in range(6):
        face = Counter()
        for word, coefficient in source.items():
            image = cut_word_face(word, 5, index, normalized=True)
            if image is not None:
                face[image] += coefficient
        face = {word: value for word, value in face.items() if value}
        assert face == (target if index == 2 else {})
    for degree, chain, expected in ((5, source, target), (4, target, {})):
        boundary = {}
        for word, coefficient in chain.items():
            boundary = add(boundary, normalized_word_boundary(word, degree), coefficient)
        assert boundary == expected

    # Every normalized degree-five word has a single pair of coincident cuts.
    # Thus d₁ has no possible source for the degree-four target of pair count 3.
    # Also d₁ from degree six is the whole boundary: if u were a d₁-boundary,
    # its full boundary would vanish, contrary to the coefficient 1 above.
    for degree, expected in ((5, {1}), (6, {0})):
        assert {profile_pair_count(profile) for profile in fibers(3, 2, degree)} == expected
    print("Lie cube on S²: second spectral-sequence differential from degree 5 to 4 has target coefficient +1.")


def check_profile_order():
    """Compare every actual face with every proposed merge for three two-cut factors."""
    def profile_of(word, degree):
        return tuple(sorted(sum(1 << a for a, cuts in enumerate(word) if j in cuts)
                            for j in range(1, degree + 1)))

    def merged_profiles(profile):
        for i, left in enumerate(profile):
            for j, right in enumerate(profile[:i]):
                if left & right == 0:
                    rest = list(profile)
                    rest.pop(i)
                    rest.pop(j)
                    yield tuple(sorted([*rest, left | right]))

    total_profiles = 0
    for degree in range(2, 7):
        counts = Counter()
        face_targets = defaultdict(set)
        for word in product(combinations(range(1, degree + 1), 2), repeat=3):
            profile = profile_of(word, degree)
            if 0 in profile:
                continue
            counts[profile] += 1
            for index in range(degree + 1):
                image = cut_word_face(word, degree, index, normalized=True)
                if image is not None:
                    face_targets[profile].add(profile_of(image, degree - 1))

        predicted = {}
        for frequencies in fibers(3, 2, degree):
            profile = tuple(sorted(frequencies.elements()))
            predicted[profile] = multinomial(frequencies)
        assert counts == predicted
        for profile in counts:
            assert face_targets[profile] == set(merged_profiles(profile))
        total_profiles += len(counts)
    print(f"Verified all face targets and normalized word counts for {total_profiles} profiles.")


def check_degree_42_profiles():
    distribution = Counter(profile_pair_count(profile) for profile in fibers(5, 9, 42))
    assert distribution == {3: 220, 4: 100, 6: 5}
    print("Degree 42, weight 5 on S⁹, profiles by pair count:", sorted(distribution.items()))


if __name__ == "__main__":
    check_profile_order()
    check_lie_cube()
    check_degree_42_profiles()
