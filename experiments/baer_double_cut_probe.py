"""Check one integral Bockstein coefficient for the 33-stem of S^10."""
from itertools import product

from simplicial_tensors.sphere_cuts import cut_face_preimages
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


def lift_coefficient(word):
    """Reverse the complementary shuffles of the (18,5,2) lift and alpha_9."""
    sign = 1
    for size, prefix_length in ((9, 0), (18, 0), (5, 31), (2, 39)):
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
    return sign if word == [tuple(range(1, 44))] else 0


def face_preimages(probe):
    for index in range(44):
        choices = [cut_face_preimages(letter, 43, index) for letter in probe]
        for word in product(*choices):
            yield index, word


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
    terms = [{(letter,): 1} for letter in contributions[0][2]]
    while len(terms) > 1:
        terms = [bracket(left, right) for left, right in zip(terms[::2], terms[1::2])]
    polynomial = terms[0]
    coordinate = sum((-1)**index * polynomial.get(word, 0)
                     for index, word in face_preimages(probe))
    assert coordinate == 1
    print(f"A single Lie boundary also has coefficient {coordinate} at this word.")


if __name__ == "__main__":
    main()
