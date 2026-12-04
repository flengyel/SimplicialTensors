"""Curtis coefficients for weight-125 words whose blocks share a long suffix of cuts.

Evaluate outer Moore factors without assuming the same five early pairs in both
periods of the word. Matrices act on the 26 endpoints of its five-letter blocks.
"""
from collections import Counter
from functools import cache
from itertools import combinations, permutations

import numpy as np

from curtis_stem38_source_fibers import bockstein_coefficient
from curtis_weight125_alternating_cuts import outer_mask_pullbacks
from curtis_weight125_terminal_faces import InnerShuffle, inverse_gray
from curtis_weight125_unit_probe import clear_lower_weights, inverse_matrix


@cache
def outer_combs(pairs):
    """Nonidentity candidates in the chosen integral Bockstein representative's order."""
    factors = []
    for basis in combinations(pairs, 5):
        if len(set().union(*basis)) != 9:
            continue
        for suffix in permutations(basis[1:]):
            order = (basis[0], *suffix)
            exponent = bockstein_coefficient(order, 2)
            if exponent:
                factors.append((order, exponent))
    return factors


def target_coefficients(word, constant_from=10):
    """Return (raw, lower-weight-corrected) residues for the specified lower lifts."""
    assert len(word) == 125 and max(Counter(word).values()) <= 4
    blocks = {frozenset().union(*word[i:i+5]) for i in range(0, len(word), 5)}
    assert all(set(range(constant_from + 1, 47)) <= block for block in blocks)
    # The earlier compact summands have inner degree at most 32. The
    # 625th power acts as the identity on these unitriangular matrices.
    assert min(map(len, blocks)) > 32
    inner = InnerShuffle(word)
    identity = inner.identity
    matrices = [identity]
    matrix_ids = {identity.tobytes(): 0}

    @cache
    def support_id(cuts):
        if not any(block.issubset(cuts) for block in blocks):
            return 0
        matrix = inner.moore(cuts)
        key = matrix.tobytes()
        if key not in matrix_ids:
            matrix_ids[key] = len(matrices)
            matrices.append(matrix)
        return matrix_ids[key]

    active = [{} for _ in range(1 << (constant_from + 1))]
    for mask, pair, cuts in outer_mask_pullbacks(constant_from):
        index = support_id(cuts)
        if index:
            active[mask][pair] = index

    @cache
    def comb(indices):
        if len(indices) == 1:
            return matrices[indices[0]]
        left = comb(indices[:-1])
        right = matrices[indices[-1]]
        forward = left @ right % 5
        if np.array_equal(forward, right @ left % 5):
            return identity
        return (inverse_matrix(left) @ inverse_matrix(right) % 5) @ forward % 5

    @cache
    def outer_factor(active_pairs):
        operators = dict(active_pairs)
        value = identity
        for order, power in outer_combs(tuple(operators)):
            element = comb(tuple(operators[pair] for pair in order))
            if element is identity:
                continue
            if power < 0:
                element = inverse_matrix(element)
            for _ in range(abs(power)):
                value = value @ element % 5
        return value

    factors = []
    for mask, pairs in enumerate(active):
        if len(pairs) < 5:
            continue
        factor = outer_factor(tuple(sorted(pairs.items())))
        if np.array_equal(factor, identity):
            continue
        # A change of mask across any common tail cut either kills that
        # required cut or skips an index of the normalized inner word.
        expanded = mask & ((1 << constant_from) - 1)
        if mask >> constant_from:
            expanded |= (1 << 47) - (1 << constant_from)
        if expanded.bit_count() % 2:
            factor = inverse_matrix(factor)
        factors.append((inverse_gray(expanded), factor))
    product = identity
    for _, factor in sorted(factors, key=lambda item: item[0]):
        product = product @ factor % 5
    raw = inverse_matrix(product)  # exponent of the fourth compact summand
    corrected, _ = clear_lower_weights(raw)
    return int(raw[0, -1]), int(corrected[0, -1])
