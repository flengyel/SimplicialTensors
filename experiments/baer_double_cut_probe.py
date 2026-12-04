"""Test integral Bockstein coefficients at cut count 195 in the 33-stem."""
from itertools import permutations, product

from simplicial_tensors.sphere_cuts import cut_face_preimages, cut_word_face
from sphere_fiber_filtration import cut_pair_count
from sphere_tensor_fibers import bracket


def split_in_halves(words):
    halves = []
    for word in words:
        midpoint = len(word) // 2
        halves.extend((word[:midpoint], word[midpoint:]))
    return halves


def degree_42_probe():
    # The outer bracket after d_40 has local cut sets (1,2) and (1,3).
    outer = [tuple(range(32, 40)) + tail for tail in ((40, 41), (40, 42))]
    four = [tuple(range(1, 32)) + cuts for cuts in split_in_halves(outer)]
    return tuple(split_in_halves(split_in_halves(four)))


def shuffle_coefficient(left, right):
    # The half containing the least cut is written first in the integral bracket.
    bracket_sign = 1
    if left[0] > right[0]:
        left, right = right, left
        bracket_sign = -1
    inversions = sum(a > b for a in left for b in right)
    return bracket_sign * (-1)**inversions


def lift_coefficient(word, shuffles=((9, 0), (18, 0), (5, 31), (2, 39)), degree=43):
    """Reverse each complementary shuffle following its common prefix."""
    sign = 1
    for size, prefix_length in shuffles:
        prefix = tuple(range(1, prefix_length + 1))
        parents = []
        for left, right in zip(word[::2], word[1::2]):
            if left[:prefix_length] != prefix or right[:prefix_length] != prefix:
                return 0
            left, right = left[prefix_length:], right[prefix_length:]
            if len(left) != size or len(right) != size or set(left).intersection(right):
                return 0
            sign *= shuffle_coefficient(left, right)
            parents.append(prefix + tuple(sorted(left + right)))
        word = parents
    return sign if word == [tuple(range(1, degree + 1))] else 0


def face_preimages(probe, degree=43):
    """Enumerate incoming faces from the specified simplicial degree."""
    for index in range(degree + 1):
        choices = [cut_face_preimages(letter, degree, index) for letter in probe]
        for word in product(*choices):
            yield index, word


def balanced_bracket(word):
    terms = [{(letter,): 1} for letter in word]
    while len(terms) > 1:
        terms = [bracket(left, right) for left, right in zip(terms[::2], terms[1::2])]
    return terms[0]


def split_mixed_cut(word):
    """Split the first mixed prefix cut by letter type, so its face recovers the word."""
    for index in range(1, 32):
        types = sorted({letter for letter in word if index in letter})
        if len(types) > 1:
            first = types[0]
            return index, tuple(
                tuple(cut + (cut > index or (cut == index and letter != first))
                      for cut in letter)
                for letter in word
            )
    raise ValueError("Expected a prefix cut with two distinct letter types.")


def tail_probes(probe):
    for order in permutations((40, 41, 42)):
        rename = dict(zip((40, 41, 42), order))
        yield tuple(tuple(sorted(rename.get(cut, cut) for cut in letter))
                    for letter in probe)


def compare_tail_coefficients(probe):
    # The same incoming Lie chain is evaluated at all six coordinates.
    pivot, split = split_mixed_cut(probe)
    assert (pivot, cut_pair_count(split)) == (28, 191)
    assert cut_word_face(split, 43, pivot, normalized=True) == probe
    incoming = balanced_bracket(split)
    candidate, boundary = [], []
    for target in tail_probes(probe):
        numerator = coordinate = 0
        for index, word in face_preimages(target):
            sign = (-1)**index
            numerator += sign * lift_coefficient(word)
            coordinate += sign * incoming.get(word, 0)
        assert numerator % 2 == 0
        candidate.append(numerator // 2)
        boundary.append(coordinate)
    assert candidate == [-1, 1, 0, 0, 0, 0]
    assert boundary == [-v for v in candidate]
    print("Six tail coordinates, integral Bockstein:", candidate)
    print("One Lie boundary on the same coordinates:", boundary)

    # Enumerate its complete boundary below cutoff 196. A face is a Lie
    # homomorphism; apply it to the letters before expanding their bracket.
    retained = {}
    for index in range(44):
        image = cut_word_face(split, 43, index, normalized=True)
        if image is None or cut_pair_count(image) >= 196:
            continue
        terms = balanced_bracket(image)
        if terms:
            retained[index] = terms
    assert sorted(retained) == [28, 37]
    assert all(len(terms) == 32768 for terms in retained.values())
    assert retained[28].keys().isdisjoint(retained[37])
    residual_word = next(iter(retained[37]))
    assert cut_pair_count(residual_word) == 195
    assert sum(28 in letter for letter in residual_word) == 2
    print("The same incoming chain also has a nonzero face at 37 of count 195.")


def main():
    probe = degree_42_probe()
    assert len(probe) == 16 and all(len(letter) == 9 for letter in probe)
    assert cut_pair_count(probe) == 195
    contributions = []
    for index, word in face_preimages(probe):
        coefficient = lift_coefficient(word)
        if coefficient:
            assert cut_pair_count(word) == 194
            contributions.append((index, (-1)**index * coefficient, word))
    assert [(index, sign) for index, sign, _ in contributions] == [(40, -1), (40, -1)]
    total = sum(sign for _, sign, _ in contributions)
    print(f"Two preimages under face 40: boundary {total}, integral Bockstein {total//2}.")

    # Can this coordinate alone detect homology modulo two? Test it on the
    # boundary of the balanced Lie bracket on the first contributing word.
    polynomial = balanced_bracket(contributions[0][2])
    coordinate = sum((-1)**index * polynomial.get(word, 0)
                     for index, word in face_preimages(probe))
    assert coordinate == 1
    print(f"A single Lie boundary also has coefficient {coordinate} at this word.")
    compare_tail_coefficients(probe)


if __name__ == "__main__":
    main()
