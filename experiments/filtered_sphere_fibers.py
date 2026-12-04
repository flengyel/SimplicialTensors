"""Enumerate ordered coefficient fibers of integral truncated Magnus series."""

import argparse
import json
from collections import defaultdict
from itertools import combinations, product as choices
from math import comb

from simplicial_tensors.sphere_cuts import cut_degeneracy, cut_face as delete_vertex


def product(*words):
    """Multiply free-group words whose letters are (cut set, exponent) pairs."""
    result = []
    for word in words:
        for cuts, exponent in word:
            if result and result[-1][0] == cuts:
                exponent += result.pop()[1]
            if exponent:
                result.append((cuts, exponent))
    return tuple(result)


def inverse(word):
    return tuple((cuts, -exponent) for cuts, exponent in reversed(word))


def commutator(a, b):
    return product(inverse(a), inverse(b), a, b)


def apply_face(word, degree, index):
    """Apply the face to the free-group word before expanding its series."""
    substituted = (
        (delete_vertex(cuts, degree, index), exponent) for cuts, exponent in word
    )
    return product((cuts, exponent) for cuts, exponent in substituted if cuts is not None)


def moore_representative(word, degree):
    """Kill faces d_0 through d_(degree-1), leaving d_degree as boundary."""
    for index in range(degree):
        face = apply_face(word, degree, index)
        section = tuple(
            (cut_degeneracy(cuts, degree - 1, index), exponent)
            for cuts, exponent in face
        )
        word = product(word, inverse(section))
    return word


def power_coefficients(exponent, limit):
    """Coefficients of (1+X)^exponent through the given degree."""
    if exponent >= 0:
        return [comb(exponent, degree) for degree in range(min(exponent, limit) + 1)]
    return [
        (-1)**degree * comb(degree - exponent - 1, degree)
        for degree in range(limit + 1)
    ]


def magnus_coefficients(word, limit):
    """Collect the signed contribution of each ordered fiber through limit."""
    coefficients = {(): 1}
    for cuts, exponent in word:
        powers = power_coefficients(exponent, limit)
        updated = defaultdict(int)
        for monomial, value in coefficients.items():
            for degree, weight in enumerate(powers[:limit - len(monomial) + 1]):
                updated[monomial + (cuts,) * degree] += value * weight
        coefficients = {key: value for key, value in updated.items() if value}
    return coefficients


def magnus_coefficient(word, target):
    """Sum one ordered fiber using only prefixes of the target monomial."""
    prefixes = {0: 1}
    for cuts, exponent in word:
        powers = power_coefficients(exponent, len(target))
        updated = defaultdict(int)
        for prefix, value in prefixes.items():
            updated[prefix] += value
            for count, weight in enumerate(powers[1:len(target) - prefix + 1], start=1):
                if target[prefix + count - 1] != cuts:
                    break
                updated[prefix + count] += value * weight
        prefixes = {key: value for key, value in updated.items() if value}
        if not prefixes:
            return 0
    return prefixes.get(len(target), 0)


def order_through(coefficients, limit):
    return min((len(word) for word in coefficients if word), default=limit + 1)


def verify_cut_faces():
    for degree in range(1, 6):
        for dimension in range(1, degree + 1):
            for cuts in combinations(range(1, degree + 1), dimension):
                heights = [sum(cut <= j for cut in cuts) for j in range(degree + 1)]
                for face in range(degree + 1):
                    deleted = heights[:face] + heights[face + 1:]
                    expected = None
                    if len(set(deleted)) == dimension + 1:
                        expected = tuple(j for j in range(1, degree)
                                         if deleted[j] != deleted[j - 1])
                    assert delete_vertex(cuts, degree, face) == expected


def verify_ordered_fibers():
    a, b = ((1,), 1), ((2,), 1)
    word = product((a, b, a), inverse((b, a)), (b,))
    limit = 5
    full = magnus_coefficients(word, limit)
    # Query every possible ordered fiber, including fibers that cancel.
    for length in range(limit + 1):
        for target in choices(((1,), (2,)), repeat=length):
            assert magnus_coefficient(word, target) == full.get(target, 0)
    assert order_through(magnus_coefficients(commutator((a,), (b,)), 3), 3) == 2

    a, b, c = (((1, 2), 1),), (((2, 4), 1),), (((3, 4), 1),)
    word = product(a, inverse(b), c, b, a)
    projected = moore_representative(word, 4)
    assert all(not apply_face(projected, 4, i) for i in range(4))
    boundary = apply_face(projected, 4, 4)
    assert all(not apply_face(boundary, 3, i) for i in range(4))


def check_weight_four_lift():
    from sphere_tensor_fibers import add, bracket

    g1, g2, g3 = ((((i,), 1),) for i in range(1, 4))
    x0, x1, x2 = g1, product(inverse(g1), g2), product(inverse(g2), g3)
    first = commutator(x0, x2)
    raw = commutator(first, commutator(x1, x2))
    corrected = commutator(first, commutator(product(x0, x1), x2))
    limit = 5

    a, b, c = ({((i,),): 1} for i in range(1, 4))
    expected = bracket(bracket(a, add(c, b, -1)),
                       bracket(add(b, a, -1), add(c, b, -1)))
    for word in (raw, corrected):
        source = magnus_coefficients(word, limit)
        assert order_through(source, limit) == 4
        assert {word: coef for word, coef in source.items() if len(word) == 4} == expected

    assert all(not apply_face(raw, 3, i) for i in range(3))
    boundary = apply_face(raw, 3, 3)
    expansion = magnus_coefficients(boundary, limit)
    assert order_through(expansion, limit) == 5
    k = bracket(a, b)
    leading = {word: coef for word, coef in expansion.items() if word}
    assert leading == add({}, bracket(k, bracket(k, add(b, a, -1))), -1)
    assert len(leading) == 16
    assert magnus_coefficient(boundary, ((1,), (1,), (2,), (1,), (2,))) == 1

    assert all(not apply_face(corrected, 3, i) for i in range(4))
    print("Weight-four lift: first boundary term at weight five, with 16 ordered monomials.")
    print("Corrected lift: same weight-four term, every group face trivial.")



def commutator_face(factors, degree, index):
    """Substitute cuts in an ordered sequence of signed commutators."""
    for left, right, sign in factors:
        a = delete_vertex(left, degree, index)
        b = delete_vertex(right, degree, index)
        if a is not None and b is not None and a != b:
            yield (a, b, sign) if a < b else (b, a, -sign)


def balanced_commutator_layer(factors):
    """Collect weight four when each commutator occurs with net exponent zero."""
    degree_two = defaultdict(int)
    degree_four = defaultdict(int)
    for a, b, sign in factors:
        atom = (((a, b), sign), ((b, a), -sign))
        for prefix, scalar in degree_two.items():
            for suffix, coefficient in atom:
                degree_four[prefix + suffix] += scalar * coefficient
        if sign == -1:
            for prefix, scalar in atom:
                for suffix, coefficient in atom:
                    degree_four[prefix + suffix] += scalar * coefficient
        for word, coefficient in atom:
            degree_two[word] += coefficient
    # For these canonical cuts, each tensor (a,b) identifies one commutator.
    # Balance makes the degree-three and individual degree-four terms cancel.
    assert not any(degree_two.values())
    return {word: coefficient for word, coefficient in degree_four.items() if coefficient}


def complementary_cuts(positions, first):
    return tuple(position for position in positions if position not in first)


def check_weight_two_class(factors):
    # In degree twelve, a normalized weight-two basis vector is a pair of
    # complementary cut sets. Each face contributing to the boundary is an
    # edge to the pair obtained by swapping two adjacent cuts.
    positions = range(1, 13)
    colors = [False] * 6 + [True] * 6
    witness = set()
    for destination in range(6):
        for j in range(5 + destination, destination - 1, -1):
            first = tuple(i for i, color in enumerate(colors, start=1) if not color)
            second = complementary_cuts(positions, first)
            a, b, _ = next(commutator_face([(first, second, 1)], 12, j + 1))
            witness.symmetric_difference_update({(a, b)})
            colors[j], colors[j + 1] = colors[j + 1], colors[j]
    assert len(witness) == 34
    for tail in combinations(range(2, 13), 5):
        first = (1, *tail)
        second = complementary_cuts(positions, first)
        pairing = sum(
            (a, b) in witness for i in range(13)
            for a, b, _ in commutator_face([(first, second, 1)], 12, i)
        )
        assert pairing % 2 == 0
    assert sum((a, b) in witness for a, b, _ in factors) == 1


def shuffle_face_brackets(half, index):
    """Count weight-four commutator brackets for one interior face."""
    return sum(
        comb(index - 3, prefix_size)
        * comb(comb(2 * half - index, half - 2 - prefix_size), 2)
        for prefix_size in range(min(index - 3, half - 2) + 1)
    )


def check_sphere_seven_differential():
    from sphere_fiber_filtration import cut_pair_count

    half = 5
    degree = 2 * half + 1
    factors = []
    for tail in combinations(range(3, degree + 1), half - 1):
        first = (2, *tail)
        second = complementary_cuts(range(2, degree + 1), first)
        sign = (-1)**sum(b < a for a in first for b in second)
        factors.append(((1, *first), (1, *second), sign))
    assert len(factors) == 126
    check_weight_two_class(factors)
    assert all(cut_pair_count((a, b)) == 1 for a, b, _ in factors)

    normalized = defaultdict(int)
    for i in range(degree + 1):
        layer = balanced_commutator_layer(commutator_face(factors, degree, i))
        expected_count = 8 * shuffle_face_brackets(half, i) if 3 <= i < degree else 0
        assert len(layer) == expected_count
        for monomial, coefficient in layer.items():
            if len(set().union(*monomial)) == degree - 1:
                normalized[monomial] += (-1)**i * coefficient
    normalized = {word: coefficient for word, coefficient in normalized.items() if coefficient}
    assert len(normalized) == 9152
    assert all(cut_pair_count(word) == 20 for word in normalized)
    assert sum(value == 1 for value in normalized.values()) == 4576
    assert sum(value == -1 for value in normalized.values()) == 4576

    # Independently take exact group faces and query a few fibers of the last face.
    lifted = []
    for cuts_a, cuts_b, sign in factors:
        comm = commutator(((cuts_a, 1),), ((cuts_b, 1),))
        lifted.append(comm if sign == 1 else inverse(comm))
    moore = moore_representative(product(*lifted), degree)
    assert all(not apply_face(moore, degree, i) for i in range(degree))
    boundary = apply_face(moore, degree, degree)
    assert all(not apply_face(boundary, degree - 1, i) for i in range(degree))
    for target in sorted(normalized)[:4]:
        assert magnus_coefficient(boundary, target) == (-1)**degree * normalized[target]

    print("S^7, weight 2 to weight 4: the source cochain pairs to 1 modulo two.")
    print("Normalized boundary: 9,152 ordered terms, split evenly between +1 and -1.")
    print("Cut-pair levels: all 126 source brackets at 1, all 9,152 boundary terms at 20.")
    print("The exact Moore last face agrees on all four queried coefficients.")


def parse_cuts(token, dimension, degree):
    cuts = tuple(int(item) for item in token.split(","))
    if len(cuts) != dimension or tuple(sorted(set(cuts))) != cuts:
        raise ValueError(f"a generator needs {dimension} increasing cut positions")
    if not 1 <= cuts[0] <= cuts[-1] <= degree:
        raise ValueError(f"cut positions must belong to 1 through {degree}")
    return cuts


def parse_word(text, dimension, degree):
    return product(
        (parse_cuts(token.removeprefix("-"), dimension, degree),
         -1 if token.startswith("-") else 1)
        for token in text.split()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, default=1, help="dimension of the input sphere")
    parser.add_argument("--degree", type=int, help="simplicial degree of the input word")
    parser.add_argument("--through", type=int, default=5, help="highest Magnus weight retained")
    parser.add_argument("--word", help="space-separated signed generators, e.g. '1,3 -2,4'")
    parser.add_argument("--moore", action="store_true",
                        help="kill the initial faces and take the last face")
    parser.add_argument("--face", action="append", default=[], type=int,
                        help="apply this face after the previous one")
    parser.add_argument("--target", action="append", default=[],
                        help="report only this ordered monomial in the resulting degree")
    args = parser.parse_args()

    if args.word is None:
        if args.degree is not None or args.moore or args.face or args.target:
            parser.error("supply --word to enumerate a given input")
        verify_cut_faces()
        verify_ordered_fibers()
        check_weight_four_lift()
        check_sphere_seven_differential()
        return

    degree = args.degree
    if args.dimension < 1 or degree is None or degree < 0 or args.through < 0:
        parser.error("supply a nonnegative --degree and --through and a positive --dimension")
    try:
        word = parse_word(args.word, args.dimension, degree)
        if args.moore:
            if degree == 0:
                raise ValueError("the Moore boundary needs positive simplicial degree")
            word = apply_face(moore_representative(word, degree), degree, degree)
            degree -= 1
        for face in args.face:
            if degree == 0 or not 0 <= face <= degree:
                raise ValueError(f"face {face} is unavailable in degree {degree}")
            word = apply_face(word, degree, face)
            degree -= 1
        targets = [
            tuple(parse_cuts(token, args.dimension, degree) for token in text.split())
            for text in args.target
        ]
        if any(len(target) > args.through for target in targets):
            raise ValueError("a target lies above the selected weight cutoff")
    except ValueError as error:
        parser.error(str(error))

    result = {"dimension": args.dimension, "degree": degree, "through_weight": args.through}
    if targets:
        terms = [(target, magnus_coefficient(word, target)) for target in targets]
    else:
        expansion = magnus_coefficients(word, args.through)
        lowest = order_through(expansion, args.through)
        result["lowest_nonzero_weight"] = lowest if lowest <= args.through else None
        terms = sorted(expansion.items(), key=lambda item: (len(item[0]), item[0]))
    result["terms"] = [
        {"weight": len(monomial), "word": monomial, "coefficient": value}
        for monomial, value in terms
    ]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
