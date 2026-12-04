"""Integral and mod-two partial fillings of the count-195 Baer Bockstein on S^10.

The 16-letter polynomials are commutators of two 8-letter polynomials.
Keep their factors so that no 2,654,208-entry array has to be constructed.
"""
from collections import Counter
from itertools import combinations, permutations, product
from math import comb

from baer_double_cut_probe import lift_coefficient, shuffle_coefficient
from baer_ordinal_fibers import mixed_pairs
from simplicial_tensors.sphere_cuts import cut_word_face
from sphere_fiber_filtration import cut_pair_count

INNER = ((9, 0), (18, 0), (5, 31))
HALF = (0, 1, 2, 3, 0, 1, 2, 4)
HALF_ORDERS = tuple(sorted(set(permutations(HALF))))
MIDDLE = tuple(range(32, 40))


def alphabet(heads, middle, end):
    """The five distinct letters; the last letter carries the two variable cuts."""
    cores, short = heads[:3], heads[3]
    rest = tuple(j for j in MIDDLE if j not in middle)
    return (*cores, short + middle, short + rest + end)


def substitute(order, letters):
    return tuple(letters[i] for i in order)


def inner_polynomial(letters):
    """Enumerate all 5,040 orders against the actual three-stage shuffle lift."""
    return {order: v for order in HALF_ORDERS
            if (v := lift_coefficient(substitute(order, letters), INNER, degree=41))}


def outer_bockstein():
    """Integral half-boundary on the four variable final cuts, including the offset 39."""
    inputs = range(1, 5)
    total = Counter()
    for left in combinations(inputs, 2):
        right = tuple(j for j in inputs if j not in left)
        coefficient = shuffle_coefficient(left, right)
        for i in range(1, 4):
            word = cut_word_face((left, right), 4, i, normalized=True)
            if word is not None:
                total[word] += (-1)**(39 + i) * coefficient
    assert {w: v for w, v in total.items() if v} == {
        ((1, 2), (1, 3)): -2, ((1, 3), (1, 2)): 2,
    }


def split_head(letters, pivot):
    """At pivot, put type A (index 3) first and the two B occurrences second."""
    return tuple(tuple(j + (j > pivot or j == pivot and i == 4) for j in row)
                 for i, row in enumerate(letters))


def residuals(heads, middle):
    left = alphabet(heads, middle, (40, 41))
    right = alphabet(heads, middle, (40, 42))
    target = substitute(HALF, left) + substitute(HALF, right)
    assert cut_pair_count(target) == 195 and mixed_pairs(target) == 0
    pivot = min(heads[3])
    parent = substitute(HALF, split_head(left, pivot)) + substitute(HALF, split_head(right, pivot))
    assert cut_pair_count(parent) == 191 and mixed_pairs(parent) == 0
    assert cut_word_face(parent, 43, pivot, normalized=True) == target
    yield_target = False
    for i in range(44):
        image = cut_word_face(parent, 43, i, normalized=True)
        if image is None or cut_pair_count(image) >= 196:
            continue
        if i == pivot:
            yield_target = True
            continue
        # Each monomial has exactly the same labeled multiplicities. A face
        # acts simultaneously on the two copies of the inner polynomial.
        if image[:8] == image[8:]:
            continue
        assert len(set(image[:8])) == len(set(image[8:])) == 5
        assert image[:7] == image[8:15] and image[7] < image[15]
        # The ordered encoding uniquely specifies both substitutions, including
        # which letter has multiplicity two and which two vary at the end.
        yield i, image, (-1)**(pivot + i + 1), mixed_pairs(image)
    assert yield_target


def four_cut_boundary(target):
    """Fill minus twice this residual bracket by the outer quadratic shuffle."""
    assert target[7][-2:] == (40, 41) and target[15][-2:] == (40, 42)
    fixed = target[:7]
    stem = target[7][:-2]
    assert target[8:15] == fixed and target[15][:-2] == stem
    total = Counter()
    final = range(40, 44)
    for left in combinations(final, 2):
        right = tuple(j for j in final if j not in left)
        # Taken in both orders, these signed products are three Lie brackets.
        parent = fixed + (stem + left,) + fixed + (stem + right,)
        assert cut_pair_count(parent) == 194 and mixed_pairs(parent) == 0
        coefficient = shuffle_coefficient(left, right)
        for i in range(44):
            term = cut_word_face(parent, 43, i, normalized=True)
            if term is not None and cut_pair_count(term) < 196 and not mixed_pairs(term):
                assert 40 <= i <= 42
                total[term] += coefficient * (-1)**i
    reverse = target[8:] + target[:8]
    return {k: v for k, v in total.items() if v} == {target: -2, reverse: 2}


def check_family(heads):
    base = inner_polynomial(alphabet(heads, MIDDLE[:5], (40, 41)))
    assert Counter(base.values()) == {-1: 576, 1: 576}
    all_residuals, pure_residuals = Counter(), Counter()
    pair_only = pure = total = 0
    incidences = Counter()
    for middle in combinations(MIDDLE, 5):
        coefficients = inner_polynomial(alphabet(heads, middle, (40, 41)))
        assert coefficients.keys() == base.keys()
        first = next(iter(base))
        sign = coefficients[first] * base[first]
        assert all(coefficients[k] == sign * base[k] for k in base)
        # Sign occurs once in each half and cancels in their commutator.
        extra = list(residuals(heads, middle))
        pure_faces = [i for i, _, _, m in extra if m == 0]
        pair_only += not extra
        pure += not pure_faces
        total += 1
        for i, image, v, m in extra:
            all_residuals[image] += v
            if m == 0:
                pure_residuals[image] += v
                incidences[i] += 1
    assert (total, pair_only, pure) == (56, 0, 22)
    assert Counter(map(abs, all_residuals.values())) == {2: 105, 1: 35}
    assert Counter(map(abs, pure_residuals.values())) == {2: 29}
    assert incidences == {33: 30, 35: 16, 37: 12}
    assert all(four_cut_boundary(image) for image in pure_residuals)
    assert 2 * len(base)**2 == 2_654_208
    return total, pure, len(pure_residuals)


def pure_support(leaves_per_group, cuts_per_leaf, head_length):
    """Count labeled lift assignments whose merged tensor word has no mixed pairs."""
    initial = (leaves_per_group,) + (0,) * cuts_per_leaf
    profiles = Counter({initial: 1})

    def advance(profiles, steps, copies):
        for _ in range(steps):
            following = Counter()
            for profile, ways in profiles.items():
                for used, multiplicity in enumerate(profile[:-1]):
                    if multiplicity:
                        updated = list(profile)
                        updated[used] -= 1
                        updated[used + 1] += 1
                        following[tuple(updated)] += ways * multiplicity**copies
            profiles = following
        return profiles

    profiles = advance(profiles, head_length, 4)
    profiles = {tuple(2 * n for n in h): count for h, count in profiles.items()}
    steps = 2 * (leaves_per_group * cuts_per_leaf - head_length) - 1
    profiles = advance(profiles, steps, 2)
    final = (0,) * (cuts_per_leaf - 1) + (1, 2 * leaves_per_group - 1)
    assert profiles.keys() == {final}
    return 2 * profiles[final]


def check_small_support():
    # A direct labeled count for four groups of two leaves with two cuts each.
    # One side has two such groups, receives two synchronous prefix events,
    # then three shared events and one final event. Pair compatible sides.
    signatures = Counter()
    for choices in product(range(2), repeat=4):
        for tail in product(range(4), repeat=4):
            heights = [0] * 4
            signature = []
            for first, second in zip(choices[::2], choices[1::2], strict=True):
                second += 2
                if heights[first] != heights[second]:
                    break
                signature.append(heights[first])
                heights[first] += 1
                heights[second] += 1
            else:
                for position in tail:
                    signature.append(heights[position])
                    heights[position] += 1
                if heights == [2] * 4:
                    signatures[tuple(signature[:-1])] += 1
    assert pure_support(2, 2, 2) == 2 * sum(n*n for n in signatures.values())


def main():
    outer_bockstein()
    check_small_support()
    support = pure_support(4, 9, 31)
    assert support == 175165766708418573585612169337786477181217514298198589440
    print("Full count-195 Bockstein support with zero mixed pairs:", support)
    # Different orders of the same head block sizes change the signed shuffle
    # coefficients. Recalculate them in each example, including a split at 1.
    cuts = tuple(range(1, 32))
    orders = (cuts, cuts[::-1], cuts[::2] + cuts[1::2])
    for order in orders:
        heads = tuple(tuple(sorted(part)) for part in
                      (order[:9], order[9:18], order[18:27], order[27:]))
        print('head pivot', min(heads[3]), 'allocations, integral fillings, residuals:',
              check_family(heads))
    count = comb(31, 4) * comb(27, 9) * comb(18, 9) // 6
    assert count == 1_195_006_253_691_250
    print('per head partition: 56 components of 2,654,208 terms;',
          '22 bound separately over Z; the sum of all 56 bounds over Z.')
    print('29 four-cut shuffle boundaries cancel the complete integral residual.')
    print('number of unordered (9,9,9,4) partitions:', count)


if __name__ == '__main__':
    main()
