"""Evaluate the normalized inner shuffle of the Curtis word on five-letter intervals.

A monotone map pulling back a top-shuffle partition is determined by the
multiset of the cuts in its image. Each nonconstant factor is one block
of five letters when every six-letter window has six distinct generators.
"""
from collections import Counter, defaultdict
from functools import cache
from itertools import accumulate, combinations, permutations, product
from math import factorial, prod

import numpy as np

from curtis_weight125_repeated_probe import ALPHABET, RUNS
from curtis_weight125_unit_probe import PAIRS, WIDTHS, inverse_matrix, projected_shuffle
from curtis_stem38_source_fibers import shuffle_coefficient
from simplicial_tensors.sphere_cuts import cut_face_preimages, cut_word_face

P = 5
D = 46
INNER = 40


def monotone_image(cuts):
    """Vertex labels of the pullback, with increments given by the cut multiplicities."""
    counts = Counter(cuts)
    return tuple(accumulate((counts[i] for i in range(1, D + 1)), initial=0))


def inverse_gray(mask):
    """Index of a mask in the binary reflected Gray order."""
    rank = 0
    while mask:
        rank ^= mask
        mask >>= 1
    return rank


def moore_mask(beta, gamma):
    """Solve gamma(t) = beta(t) + 1_S(beta(t)) for S in {0,...,39}."""
    seen = {}
    for source, image in zip(beta, gamma, strict=True):
        increment = image - source
        if increment not in (0, 1) or increment != seen.setdefault(source, increment):
            return None
    if seen.get(INNER, 0):
        return None
    # beta hits every input value from zero through 39 in both cases.
    return sum(1 << j for j in range(INNER) if seen[j])


def lifted_partitions(block):
    """Lift a five-letter block to partitions of 1,...,40 in all possible ways."""
    indices = defaultdict(list)
    for i, letter in enumerate(block):
        assert len(letter) == 8
        for cut in letter:
            indices[cut].append(i)
    targets = tuple(tuple(v) for _, v in sorted(indices.items()))
    for orders in product(*(permutations(slots) for slots in targets)):
        pieces = [[] for _ in block]
        rank = 0
        for order in orders:
            for slot in order:
                rank += 1
                pieces[slot].append(rank)
        yield tuple(sorted(tuple(c) for c in pieces))


class InnerShuffle:
    """Matrices of all raw top-shuffle pullbacks relevant to one ordered word."""

    def __init__(self, word):
        self.size = len(word) // 5 + 1
        self.identity = np.eye(self.size, dtype=np.int64)
        assert len(word) % 5 == 0
        assert all(len(set(word[i:i + 6])) == 6 for i in range(len(word) - 5))
        groups = defaultdict(lambda: defaultdict(list))
        for b, i in enumerate(range(0, len(word), 5)):
            block = word[i:i + 5]
            gamma = monotone_image(k for c in block for k in c)
            partitions = tuple(lifted_partitions(block))
            assert len(set(partitions)) == len(partitions)
            for partition in partitions:
                groups[gamma][partition].append(b)

        self.raw = {}
        for gamma, partitions in groups.items():
            value = self.identity.copy()
            for partition, starts in sorted(partitions.items()):
                # A fixed partition supplies the 24 left combs based at its
                # least input. Their common five-letter coefficient modulo
                # five is the sign of the partition, for every output order.
                # No two consecutive blocks can use the same five letters.
                assert all(b + 1 not in starts for b in starts)
                sign = shuffle_coefficient(partition, 8)
                for b in starts:
                    value[:, b + 1] = (value[:, b + 1] + sign * value[:, b]) % P
            self.raw[gamma] = (value, inverse_matrix(value))

    def moore(self, cuts):
        """Pull back the full normalized shuffle, including its last face at rank 39."""
        assert len(cuts) in (39, 40)
        beta = monotone_image(cuts)
        factors = []
        for gamma, (forward, backward) in self.raw.items():
            mask = moore_mask(beta, gamma)
            if mask is not None:
                matrix = backward if mask.bit_count() % 2 else forward
                factors.append((inverse_gray(mask), matrix))
        result = self.identity.copy()
        # Each successive Moore correction appends the inverse of a second
        # copy evaluated at one extra index. This reverses the second half
        # of the traversal, giving the binary reflected Gray order.
        for _, matrix in sorted(factors, key=lambda item: item[0]):
            result = (result @ matrix) % P
        return result


def check_positive(word):
    evaluator = InnerShuffle(word)
    start = 0
    for pair, width in zip(PAIRS, WIDTHS, strict=True):
        cuts = (*pair, *range(10, 47))
        orders = [tuple(tuple(cuts.index(j) + 1 for j in letter) for letter in word[5*b:5*b + 5])
                  for b in range(start, start + width)]
        expected = projected_shuffle(orders)
        actual = evaluator.moore(cuts)[start:start + width + 1, start:start + width + 1]
        assert actual[0, -1] == 1 and np.array_equal(actual, expected)
        start += width


def barriers(evaluator):
    """Block positions that no positive raw operator can cross."""
    return [i for i in range(evaluator.size - 1)
            if all(not value[:i + 1, i + 1:].any() for value, _ in evaluator.raw.values())]


def check_terminal(word):
    evaluator = InnerShuffle(word)
    positions = [i for i, c in enumerate(word) if D in c]
    assert len(positions) == 1
    block = positions[0] // 5
    required = set().union(*word[5*block:5*block+5])
    assert block in barriers(evaluator)
    # The cap on the number of occurrences of each named generator lets us
    # use the prescribed homogeneous lower corrections on this whole path.
    assert max(Counter(word).values()) <= 4
    widths = [len(set().union(*word[k:k + 5])) for k in range(0, len(word), 5)]
    assert min(widths) > 32 and max(widths) < 40
    available = set(range(1, D + 1)) - required
    counts = Counter()
    for rank in (39, 40):
        for extension in combinations(sorted(available), rank - len(required)):
            support = tuple(sorted(required.union(extension)))
            value = evaluator.moore(support)
            crossing = value[:block + 1, block + 1:]
            assert not crossing.any(), (block, support, crossing)
            counts[rank] += 1
    return counts


def surviving_faces(upper):
    """Face images of a Lie expression specified by its ordered leaf labels."""
    for index in range(D + 2):
        image = cut_word_face(upper, D + 1, index, normalized=True)
        if image is not None:
            yield index, image


def terminal_polarization(word):
    counts = Counter(word)
    cut = next(c for c in ALPHABET if c[-1] == D and counts[c] == 3)
    raised = next(c for c in cut_face_preimages(cut, D + 1, D) if c[-1] == D + 1)
    faces = []
    for slot, letter in enumerate(word):
        if letter == cut:
            upper = (*word[:slot], raised, *word[slot + 1:])
            faces.extend((slot, index, image) for index, image in surviving_faces(upper))
    return faces


def comb_coefficient(image, target):
    """Coefficient in the full left comb on 25 symmetrized five-letter inputs."""
    if Counter(image) != Counter(target):
        return 0
    inputs = [tuple(sorted(image[k:k + 5])) for k in range(0, len(image), 5)]
    outputs = [tuple(sorted(target[k:k + 5])) for k in range(0, len(target), 5)]
    # A noninjective face can identify letters within a block. Count all
    # permutations of its original distinguished slots with the same output.
    internal = prod(factorial(n) for b in inputs for n in Counter(b).values())

    @cache
    def expand(lo, hi):
        if lo == hi:
            return int(outputs[lo] == inputs[0])
        outer = inputs[hi - lo]
        return ((outputs[hi] == outer) * expand(lo, hi - 1)
                - (outputs[lo] == outer) * expand(lo + 1, hi))

    return internal * expand(0, len(inputs) - 1) % P


def check_original_filling(word):
    faces = terminal_polarization(word)
    probes = [(slot, index, image) for slot, index, image in faces if index != D]
    assert len(probes) == len({image for _, _, image in probes}) == 27
    totals = Counter()
    results = {}
    for slot, index, image in probes:
        totals.update(check_terminal(image))
        # All three polarized inputs and all 48 faces enter this sum.
        value = 2 * sum((-1)**j * comb_coefficient(other, image)
                        for _, j, other in faces) % P
        assert value == 2 * (-1)**index % P
        results[slot, index] = value
    assert set(slot for slot, _ in results) == {14, 29, 89}
    assert Counter(results.values()) == {2: 9, 3: 18}
    assert totals == {39: 111, 40: 441}
    print("27 corrected target coefficients = 0. Old boundary: 9 twos and 18 threes.")
    print("Verified 111 rank-39 and 441 rank-40 pullbacks against every crossing interval.")


def check_first_cut_filling(word):
    # Use the upper of the two preimages at cut 1 exactly for generators
    # containing both early cuts of an original run. Substitute by name
    # before taking brackets so the lift applies to every block permutation.
    assignment = {}
    for c in set(word):
        options = tuple(cut_face_preimages(c, D + 1, 1))
        assignment[c] = options[-1] if 1 in c and (2 in c or 3 in c) else options[0]
    upper = tuple(assignment[c] for c in word)
    assert len(set(upper)) == 36 and set().union(*upper) == set(range(1, D + 2))
    faces = dict(surviving_faces(upper))
    assert set(faces) == {1, 3, 4, 6, 8, 10, 23, 31, 34, 38}
    assert faces[1] == word
    for index, image in faces.items():
        assert sum(D in c for c in image) == 25
        assert sum(1 in c for c in image) == (22 if index == 1 else 11)
    # With the overall minus sign, d_1 supplies the original coefficient +1.
    # All other faces have different cut-1 incidence on every permutation.
    assert comb_coefficient(word, word) == 1
    detected = {}
    for index, image in faces.items():
        if index == 1:
            continue
        evaluator = InnerShuffle(image)
        widths = [len(set().union(*image[k:k + 5])) for k in range(0, len(image), 5)]
        assert min(widths) > 32 and max(Counter(image).values()) <= 4
        if barriers(evaluator):
            value = -sum((-1)**j * comb_coefficient(other, image)
                         for j, other in faces.items()) % P
            detected[index] = value
    assert detected == {23: 1, 31: 1, 34: 4, 38: 4}
    print("First-cut replacement agrees on the original unit family and all 27 zeros.")
    print(f"Four further zero target coefficients, with new boundary values by face: {detected}")


if __name__ == '__main__':
    marked_word = tuple(ALPHABET[i] for run in RUNS for block in run for i in block)
    check_positive(marked_word)
    check_original_filling(marked_word)
    check_first_cut_filling(marked_word)
