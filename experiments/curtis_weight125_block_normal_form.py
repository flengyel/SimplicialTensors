"""Test fixed-suffix Lie normal forms against 120 actual Curtis coefficients.

Run with the src and experiments directories in PYTHONPATH.  The 25 blocks
are those of the recorded 35-generator word; all computations take place
over F_5. This checks a projection of the chain-filling problem.
"""
from collections import Counter
from functools import cache
from itertools import permutations

from curtis_weight125_outer_masks import target_coefficients
from curtis_weight125_reduced_unit import (
    is_matched_upper, marked_reduced_word, possible_upper_alphabets,
)
from simplicial_tensors.sphere_cuts import cut_face_preimages, cut_word_face


def admissible_order(blocks):
    """Pick a representative with six distinct letters in every six-letter window."""
    @cache
    def suffix(start, previous):
        if start == len(blocks):
            return ()
        for current in permutations(blocks[start]):
            if any(letter in previous[j:] for j, letter in enumerate(current)):
                continue
            following = suffix(start + 1, current)
            if following is not None:
                return current + following
        return None

    word = suffix(0, ())
    assert word is not None
    assert all(len(set(word[j:j+6])) == 6 for j in range(len(word)-5))
    return word


def left_comb(inputs):
    inputs = iter(inputs)
    value = next(inputs)
    for other in inputs:
        value = (value, other)
    return value


def coefficient(tree, word):
    """The associative coefficient of a block order in an ordinary Lie tree."""
    @cache
    def width(node):
        if isinstance(node, int):
            return 1
        left, right = node
        return width(left) + width(right)

    @cache
    def read(node, start):
        if isinstance(node, int):
            return int(word[start] == node)
        left, right = node
        direct = read(left, start) * read(right, start + width(left))
        reverse = read(right, start) * read(left, start + width(right))
        return (direct - reverse) % 5

    return read(tree, 0)


def verify_multidegree(word):
    # The same support census applies to every order below. It certifies
    # that on this entire multidegree the prism-reduced coefficient equals b.
    counts = Counter(word)
    candidates = 0
    for i in range(1, 47):
        for alphabet in possible_upper_alphabets(counts, i, 39):
            candidates += 1
            assert not is_matched_upper(alphabet, 47, 39)
    assert candidates == 3663
    # For every tested bracketing, use the negative face-1 lift of the 25
    # symmetrized input blocks. Only d_1 can reach the measured multidegree.
    upper = []
    for letter in word:
        lifts = tuple(cut_face_preimages(letter, 47, 1))
        use_last = 1 in letter and (2 in letter or 3 in letter)
        upper.append(lifts[-1] if use_last else lifts[0])
    upper = tuple(upper)
    faces = {i: image for i in range(48)
             if (image := cut_word_face(upper, 47, i, normalized=True)) is not None}
    assert faces[1] == word and len(faces) == 11
    assert [i for i, image in faces.items() if Counter(image) == counts] == [1]


def error_count(polynomial, values):
    return sum(coefficient(polynomial, p) != n for p, n in values.items())


def verify():
    original = marked_reduced_word()
    verify_multidegree(original)
    blocks = tuple(original[j:j+5] for j in range(0, len(original), 5))
    profiles = [tuple(sorted(block)) for block in blocks]
    # For this projection no block in the fixed suffix can be prepended and
    # then mistaken for one of the first five. Their profiles are unique.
    assert all(profiles.count(p) == 1 for p in profiles[:5])
    measured = {}
    for p in permutations(range(5)):
        arranged = tuple(blocks[i] for i in p) + blocks[5:]
        word = admissible_order(arranged)
        assert Counter(word) == Counter(original)
        measured[p] = target_coefficients(word)[1]

    old = left_comb(range(4))
    revised = ((0, 1), (2, 3))
    fixed_four = {p[:4]: v for p, v in measured.items() if p[-1] == 4}
    assert (error_count(old, fixed_four), error_count(revised, fixed_four)) == (8, 0)
    # Fixed-first left combs give a multilinear Lie basis. Their coefficients
    # on words starting with 0 form the identity, so these entries are pivots.
    for size, values in [(4, fixed_four), (5, measured)]:
        pivots = [p for p in values if p[0] == 0]
        basis = [left_comb(p) for p in pivots]
        assert all(coefficient(tree, p) == int(p == q)
                   for tree, q in zip(basis, pivots) for p in pivots)
        weights = [values[p] for p in pivots]
        residual = {p: (v - sum(t * coefficient(tree, p)
                                for t, tree in zip(weights, basis))) % 5
                    for p, v in values.items()}
        assert sum(bool(v) for v in residual.values()) == (0 if size == 4 else 22)
    assert error_count((revised, 4), measured) == 22
    base = (0, 1, 3, 4)
    shuffle = [measured[base[:j] + (2,) + base[j:]] for j in range(5)]
    assert shuffle == [0, 0, 1, 4, 4] and sum(shuffle) % 5 == 4
    # Move C through all 24 remaining blocks. This tests whether the failure
    # of the truncated shuffle identity persists after the fixed suffix.
    rest = tuple(i for i in range(25) if i != 2)
    complete_shuffle = []
    for j in range(25):
        order = rest[:j] + (2,) + rest[j:]
        if j < 5:
            value = measured[order[:5]]
        else:
            arranged = tuple(blocks[i] for i in order)
            value = target_coefficients(admissible_order(arranged))[1]
        complete_shuffle.append(value)
    assert complete_shuffle == shuffle + [1] + [0]*19
    assert sum(complete_shuffle) % 5 == 0
    print("Move C through the whole suffix:", complete_shuffle, "has sum zero in F_5.")
    print("Four-block errors: 8/24 left comb, 0/24 paired commutator.")
    print("Five-block errors: 22/120 for the extrapolated paired commutator.")
    print("Shuffle C into ABDE:", shuffle, "has sum 4 in F_5. Every pure Lie prefix gives zero.")


if __name__ == "__main__":
    verify()
