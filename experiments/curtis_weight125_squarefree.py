"""A squarefree coefficient of the calibrated Curtis last face at weight 125.

Run with PYTHONPATH=src:experiments. The comb products use lexicographic
partition order, then lexicographic order of the four remaining letters.
All coordinates refer to the compact four-summand source, with commutator
[a,b]=a^-1 b^-1 a b. We compute every block interval modulo 5^8.
"""

from itertools import combinations, permutations, product
from random import Random

import numpy as np

from curtis_lambda_at_five import LAMBDA
from curtis_stem38_group_probes import commutator_comb, inner_bockstein, inner_last_face
from curtis_stem38_source_fibers import bockstein_coefficient, marked_word, shuffle_coefficient
from filtered_sphere_fibers import inverse, magnus_coefficient, product as word_product
from simplicial_tensors.sphere_cuts import cut_face, cut_face_preimages


PERIOD = ((1, 2), (4, 5), (1, 3), (8, 9), (6, 7))
PAIRS = PERIOD * 5
ALPHABET = tuple(sorted(PERIOD))
MODULUS = 5**8
SIZE = len(PAIRS) + 1
IDENTITY = np.eye(SIZE, dtype=np.int64)


def build_probe():
    """Select five fresh eight-cut letters in each of the 25 prescribed blocks."""
    random = Random(1251203)
    template = tuple(tuple(j for j in letter if j <= 39)
                     for letter in marked_word(((LAMBDA, 4),)))
    result = []
    seen = set()
    for pair in PAIRS:
        outer = pair + tuple(range(10, 47))
        while True:
            permutation = list(range(2, 40))
            random.shuffle(permutation)
            indexing = (0, 1, *permutation)
            rows = tuple(tuple(sorted(indexing[j] for j in letter)) for letter in template)
            block = tuple(tuple(outer[j - 1] for j in row) for row in rows)
            if seen.intersection(block) or inner_bockstein(rows, 8) != 1:
                continue
            assert inner_last_face(rows, 8) == 5
            assert set().union(*block) == set(outer)
            seen.update(block)
            result.append(block)
            break
    assert len(seen) == 125
    spans = [set().union(*block) for block in result]
    # A supported inner interval is a multiple of five letters: each underlying
    # five-generator group comb can use at most five distinct letters and begins
    # in weight five. Adjacent blocks cannot fit in one inner simplex.
    assert all(len(s | t) == 41 for s, t in zip(spans, spans[1:]))
    # Every nonconstant compact outer term consumes at least five aligned blocks.
    # Such an interval misses no cut, so any degenerate outer factor acts as 1.
    assert all(set.union(*spans[i:i+5]) == set(range(1, 47))
               for i in range(len(spans) - 4))
    assert all((8, 9) in PAIRS[i:i+5] for i in range(len(PAIRS) - 4))
    return tuple(result)


def check_early_inner_faces():
    # Each positive interval contains the 89 block. A surviving early face of
    # a generator in the first compact factor containing this block must omit
    # exactly its first local cut. The original Q covers every cut, d_0 Q=0,
    # and each subsequent Moore correction omits another cut. An early face
    # dropping an inner vertex is zero by Moore normalization.
    sentinel = tuple(range(8, 47))
    for face in range(47):
        for pair in combinations(range(1, 10), 2):
            image = cut_face(pair + tuple(range(10, 48)), 47, face)
            if image is not None and set(sentinel) <= set(image):
                assert image[1:] == sentinel


def bockstein_combs():
    for rest in permutations(ALPHABET[1:]):
        order = (ALPHABET[0], *rest)
        coefficient = bockstein_coefficient(order, 2)
        if coefficient:
            yield order, coefficient


def shuffle_face_combs(face):
    """Fold all contributing outer shuffle partitions through one actual face."""
    terminal = tuple(range(11, 48))
    outer = {pair: pair + tuple(range(10, 47)) for pair in ALPHABET}
    preimages = {
        pre[:2]: pair for pair, cut_set in outer.items()
        for pre in cut_face_preimages(cut_set, 47, face)
        if pre[2:] == terminal
    }
    choices = [tuple(c for c, image in preimages.items() if image == pair)
               for pair in ALPHABET]
    partitions = {tuple(sorted(selected)) for selected in product(*choices)
                  if set().union(*selected) == set(range(1, 11))}
    for partition in sorted(partitions):
        sign = shuffle_coefficient(partition, 2)
        for rest in permutations(partition[1:]):
            order = (partition[0], *rest)
            yield tuple(preimages[c] for c in order), sign


def multiply(left, right):
    # SIZE*(MODULUS-1)**2 fits in int64.
    return (left @ right) % MODULUS


def matrix_power(matrix, exponent):
    if exponent < 0:
        delta = matrix - IDENTITY
        inv = IDENTITY.copy()
        power = IDENTITY
        for _ in range(1, SIZE):
            power = multiply(power, -delta)
            inv = (inv + power) % MODULUS
            if not power.any():
                break
        matrix, exponent = inv, -exponent
    result = IDENTITY
    while exponent:
        if exponent % 2:
            result = multiply(result, matrix)
        matrix = multiply(matrix, matrix)
        exponent //= 2
    return result


def comb_product(combs, scale):
    """Interval matrix: a letter consumes a block with its measured coefficient."""
    result = IDENTITY
    for order, exponent in combs:
        group_word = commutator_comb(tuple(((letter, 1),) for letter in order))
        matrix = IDENTITY.copy()
        for letter, sign in group_word:
            before = matrix.copy()
            for j, pair in enumerate(PAIRS):
                if letter == pair:
                    matrix[:, j+1] = (before[:, j+1] + before[:, j]*scale*sign) % MODULUS
        result = multiply(result, matrix_power(matrix, exponent))
    return result


def literal_word(combs):
    factors = []
    for order, exponent in combs:
        factor = commutator_comb(tuple(((letter, 1),) for letter in order))
        factors.extend([factor if exponent > 0 else inverse(factor)] * abs(exponent))
    return word_product(*factors)


def check_top_independently(combs, matrix):
    # Compute [w] S^-625 a second way. For each segment evaluate its ordinary
    # free-word Magnus coefficient; only the five cyclic phases need evaluation.
    word = literal_word(combs)
    values = {}
    for phase in range(5):
        periodic = (PERIOD * 6)[phase:]
        for length in range(5, SIZE - phase):
            coeff = magnus_coefficient(word, periodic[:length])
            values[phase, length] = coeff
            assert coeff % MODULUS == matrix[phase, phase+length]
    new = {0: 1}
    choose = 1
    contributions = []
    for factors in range(1, 6):
        choose = choose * (-625 - factors + 1) // factors
        old, new = new, {}
        for start, coeff in old.items():
            for end in range(start + 5, SIZE):
                key = start % 5, end - start
                new[end] = new.get(end, 0) + coeff * values[key]
        contributions.append(choose * new.get(25, 0) % 3125)
    # The first compact factor uses scale five on at least five inputs.
    assert sum(contributions) % 3125 == 1250
    return contributions


def main():
    build_probe()
    check_early_inner_faces()
    partitions = {face: tuple(shuffle_face_combs(face)) for face in range(48)}
    assert [(f, len(c)) for f, c in partitions.items() if c] == [(1, 48)]
    S = comb_product(partitions[1], 1)
    A = comb_product(bockstein_combs(), 5)
    # d47 of the first compact factor and d1 of the second have positive signs
    # in the Moore last face. The fourth source summand has exponent minus one.
    Y = matrix_power(multiply(A, matrix_power(S, 625)), -1)
    assert not ((A - IDENTITY) % 3125).any()
    assert all(not np.diag(S - IDENTITY, i).any() for i in range(1, 5))
    assert not (np.diag(S - IDENTITY, 5) % 5).any()
    assert not ((Y - IDENTITY) % 625).any()
    assert not np.diag(Y - IDENTITY, 5).any()
    assert int(Y[0, 25]) == 1250
    # All nonlinear products vanish at this precision. Verify the coefficient
    # after eliminating each homogeneous interval length by a pure correction.
    current = Y.copy()
    for weight in range(26, 125):
        if weight % 5 == 0:
            width = weight // 5
            pos = np.arange(SIZE - width)
            correction = IDENTITY.copy()
            correction[pos, pos + width] = -current[pos, pos + width] % MODULUS
            current = multiply(current, correction)
    assert np.count_nonzero(current - IDENTITY) == 1 and current[0, 25] == 1250
    assert A[0, 25] == 0
    assert [int(matrix_power(S - IDENTITY, j)[0, 25]) for j in range(1, 6)] == [
        24, 703, 3714, 6150, 3125
    ]
    contributions = check_top_independently(partitions[1], S)
    print("All 125 cut letters distinct; first and second compact faces isolated.")
    print(f"Five contributions from S^-625 modulo 3125: {contributions}.")
    print(f"Top coefficient modulo {MODULUS}: {Y[0, 25]}; 5-adic valuation 4.")


if __name__ == '__main__':
    main()
