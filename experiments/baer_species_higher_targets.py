"""Exact coefficients of three large 2-primary shuffles and equal-moment counterexamples.

Run PYTHONPATH=src python3 experiments/baer_species_higher_targets.py from the project root.
"""
from collections import Counter
from functools import cache
from itertools import combinations, product
from math import comb, prod

from baer_double_cut_probe import balanced_bracket, face_preimages, lift_coefficient
from baer_higher_coefficients import allowable_lifts, shuffle_stages
from baer_species_coordinates import merged_shuffle_coordinate
from cut_gaussian_boundaries import gaussian_binomial
from simplicial_tensors.sphere_cuts import cut_face_preimages, cut_word_face


def fiber_sizes(word):
    return Counter(cut for letter in word for cut in letter)


def moments(sizes):
    return tuple(sum(comb(m, k) for m in sizes) for k in (2, 3))


@cache
def plane_count(size, field):
    """Two-dimensional subspaces on a fiber, by the Gaussian binomial polynomial."""
    if size < 2:
        return 0
    return sum(c * field**i for i, c in enumerate(gaussian_binomial(size, 2)))


def gaussian_total(sizes, field):
    return sum(plane_count(m, field) for m in sizes)


def decode_occupancies(total, degree, field):
    """Recover a normalized word's fiber-size histogram when field**2 >= degree."""
    assert field**2 >= degree
    size = 2
    while plane_count(size, field) <= total:
        size += 1
    counts = Counter()
    for m in range(size - 1, 1, -1):
        counts[m], total = divmod(total, plane_count(m, field))
    counts[1] = degree - sum(counts.values())
    assert counts[1] >= 0
    return counts


def check_gaussian_counts(sizes, other, parents, expected_four, expected_planes):
    other_sizes = list(fiber_sizes(other).values())
    four = sum(comb(m, 4) for m in other_sizes) - sum(comb(m, 4) for m in sizes)
    assert four == expected_four
    for field in (2, 3, 5, 7):
        total = gaussian_total(sizes, field)
        other_total = gaussian_total(other_sizes, field)
        delta = other_total - total
        assert delta > 0 and delta % field == 2 % field
        if field == 2:
            assert delta == expected_planes
        if field**2 >= len(sizes):
            assert decode_occupancies(total, len(sizes), field) == Counter(sizes)
            assert decode_occupancies(other_total, len(sizes), field) == Counter(other_sizes)
        for _, parent in parents:
            assert gaussian_total(fiber_sizes(parent).values(), field) == total - 1
    print(f"Four-subset difference {four:,}; two-plane difference over F2 {expected_planes:,}.")


def singleton_splits(word, degree, lift_pairs):
    """All possible normalized inverse faces of a tensor with one more pair than the lift."""
    sizes = fiber_sizes(word)
    assert len(sizes) == degree and moments(sizes.values())[0] == lift_pairs + 1
    # Splitting a size a+b fiber loses a*b pairs. In normalized words a,b >= 1.
    # Hence only fibers of size two, split into singletons, can occur in the lift.
    for cut, size in sorted(sizes.items()):
        if size != 2:
            continue
        for parent in product(*(cut_face_preimages(letter, degree + 1, cut) for letter in word)):
            occupied = fiber_sizes(parent)
            if len(occupied) == degree + 1:
                assert moments(occupied.values())[0] == lift_pairs
                assert cut_word_face(parent, degree + 1, cut, normalized=True) == word
                yield cut, parent


def bracket_coefficient(source, target):
    """Coefficient of target in the balanced commutator on source, without expanding it."""
    assert len(source) == len(target) and len(source).bit_count() == 1

    @cache
    def coefficient(start, offset, length):
        if length == 1:
            return int(source[start] == target[offset])
        half = length // 2
        forward = coefficient(start, offset, half) * coefficient(start + half, offset + half, half)
        reverse = coefficient(start + half, offset, half) * coefficient(start, offset + half, half)
        return forward - reverse

    value = coefficient(0, 0, len(source))
    coefficient.cache_clear()
    return value


def check_small(r, degree, indices):
    word, stages = merged_shuffle_coordinate(r, degree, indices)
    pairs, _ = moments(fiber_sizes(word).values())
    parents = dict(((i, p), lift_coefficient(p, stages, degree + 1))
                   for i, p in singleton_splits(word, degree, pairs - 1))
    brute = {(i, p): value for i, p in face_preimages(word, degree + 1)
             if (value := lift_coefficient(p, stages, degree + 1))}
    assert {key: value for key, value in parents.items() if value} == brute
    source = next(iter(brute))[1]
    polynomial = balanced_bracket(source)
    for target, value in polynomial.items():
        assert bracket_coefficient(source, target) == value
    exhaustive_boundary = sum((-1)**i * polynomial.get(p, 0)
                              for i, p in face_preimages(word, degree + 1))
    assert sum((-1)**i * bracket_coefficient(source, p) for i, p in parents) == exhaustive_boundary


def support_size(stages):
    """Count minimum-pair Bockstein words for the four-singleton case proved in the note."""
    assert len(stages) >= 2 and stages[-1][0] == 2 and stages[-2][1] == stages[-1][1]
    lift_size = prod(comb(2*size, size)**(2**depth)
                     for depth, (size, _) in enumerate(reversed(stages)))
    return lift_size // 3


def shuffle_words(stages, degree):
    """Direct expansion for small controls; the large examples use the product formula."""
    def split(node, size, prefix):
        fixed, tail = node[:prefix], node[prefix:]
        assert len(tail) == 2*size
        for left in combinations(tail, size):
            yield fixed + left, fixed + tuple(x for x in tail if x not in left)

    def expand(nodes, remaining):
        if not remaining:
            yield nodes
            return
        size, prefix = remaining[-1]
        for pairs in product(*(split(node, size, prefix) for node in nodes)):
            yield from expand(tuple(child for pair in pairs for child in pair), remaining[:-1])

    return expand((tuple(range(1, degree + 1)),), stages)


def check_support(r, indices, expected):
    stages = shuffle_stages(r, indices)
    last, prefix = stages[-1]
    degree = prefix + 2*last
    coefficients = Counter()
    lift_size = 0
    for word in shuffle_words(stages, degree):
        lift_size += 1
        sign = lift_coefficient(word, stages, degree)
        assert abs(sign) == 1
        sizes = fiber_sizes(word)
        assert {cut for cut, size in sizes.items() if size == 1} == set(range(prefix + 1, degree + 1))
        assert 2 not in sizes.values()
        for i in range(prefix + 1, degree):
            image = cut_word_face(word, degree, i, normalized=True)
            if image is not None:
                coefficients[i, image] += (-1)**i * sign
    support = Counter((i, c) for (i, _), c in coefficients.items() if c)
    assert lift_size == 3 * support_size(stages) == 3 * expected
    assert support == {(prefix + 1, 2): expected//2, (prefix + 1, -2): expected//2}
    print(f"Small control {indices}: {expected} nonzero lowest-pair coefficients by expansion.")


def equal_moment_word(r, degree, weight, sizes, removed, replacement):
    """Build a normalized word one weight higher with the same pair and triple counts."""
    counts = Counter(sizes)
    assert Counter(removed) <= counts and len(removed) == len(replacement)
    assert sum(replacement) == sum(removed) + r and moments(removed) == moments(replacement)
    counts.subtract(removed)
    counts.update(replacement)
    sizes = list(counts.elements())
    assert len(sizes) == degree and max(sizes) <= weight + 1
    # Fill fibers successively around a cycle of weight+1 labels. No fiber meets
    # a label twice, and exactly r circuits give the required cuts per label.
    letters = [[] for _ in range(weight + 1)]
    label = 0
    for cut, size in enumerate(sizes, 1):
        for _ in range(size):
            letters[label].append(cut)
            label = (label + 1) % len(letters)
    assert all(len(letter) == len(set(letter)) == r for letter in letters)
    realized = fiber_sizes(letters)
    assert [realized[i] for i in range(1, degree + 1)] == sizes
    return letters


def main():
    check_small(14, 47, (14, 18, 2))
    check_small(15, 48, (11, 8))
    for indices, expected_support in [((1, 2), 8), ((1, 1, 2), 128), ((2, 1, 2), 10368)]:
        check_support(2, indices, expected_support)
    for r, degree, weight, removed, replacement, expected, digits, four, planes in [
        (9, 42, 128, (1, 1, 2, 4, 16, 16, 16), (3, 6, 8, 8, 8, 11, 21),
         (17259, 170380, 146029084868, -1, 1), 636, 1079, 730860048964),
        (9, 43, 256, (1, 1, 2, 8, 16, 32, 32), (3, 5, 6, 12, 12, 27, 36),
         (70187, 1432076, 627189298519009722562, 1, -1), 1272, 3655, 780915168155947168684),
        (10, 43, 128, (1, 1, 16, 32, 32, 32), (3, 15, 18, 19, 30, 39),
         (21547, 257548, 36893488297743024322, 1, -1), 666, 8257, 50362877931944551967410),
    ]:
        dimension, slots = (2*r, weight//2) if r % 2 else (r, weight)
        lift_pairs, indices = allowable_lifts(dimension, slots, degree)[0]
        word, stages = merged_shuffle_coordinate(r, degree, indices)
        sizes = list(fiber_sizes(word).values())
        parents = list(singleton_splits(word, degree, lift_pairs))
        assert sizes.count(2) == 1 and len(parents) == 2
        for _, parent in parents:
            parent_sizes = fiber_sizes(parent)
            assert {j for j, m in parent_sizes.items() if m == 1} == set(range(degree - 2, degree + 2))
            assert 2 not in parent_sizes.values()
        signed = [(-1)**i * lift_coefficient(p, stages, degree + 1) for i, p in parents]
        assert len(signed) == 2 and signed[0] == signed[1] and abs(signed[0]) == 1
        bracket = sum((-1)**i * bracket_coefficient(parents[0][1], p) for i, p in parents)
        total_splits = sum(2**m - 2 for m in sizes)
        result = (*moments(sizes), total_splits, sum(signed)//2, bracket)
        assert result == expected
        other = equal_moment_word(r, degree, weight, sizes, removed, replacement)
        assert moments(fiber_sizes(other).values()) == moments(sizes)
        print(f"pi_{degree+1}(S^{r+1}), weight {weight}, sequence {indices}: "
              f"{total_splits:,} normalized inverse faces, two at lift pair count; "
              f"Bockstein {result[-2]:+d}, comparison boundary {bracket:+d}.")
        print(f"Weights {weight} and {weight+1} both realize the pair/triple counts {moments(sizes)}.")
        check_gaussian_counts(sizes, other, parents, four, planes)
        counts = Counter()
        for depth, (size, _) in enumerate(reversed(stages)):
            counts[size] += 2**depth
        assert len(str(support_size(stages))) == digits
        print(f"Minimum-pair support has {digits} digits; shuffle nodes by half-size: {dict(counts)}.")


if __name__ == "__main__":
    main()
