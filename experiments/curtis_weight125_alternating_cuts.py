"""A degree-47 ordinary Lie chain, represented by a signed sum over cut orders.

Run with PYTHONPATH=src from the SimplicialTensors root. No large chain is expanded.
The original 25 five-letter blocks and all lower lifts are as in the repeated probe.
"""
from collections import Counter
from functools import cache
from itertools import combinations
from math import comb

import numpy as np

from curtis_weight125_repeated_probe import ALPHABET, RUNS
from curtis_weight125_terminal_faces import InnerShuffle, comb_coefficient, surviving_faces
from curtis_weight125_unit_probe import (
    PAIRS, Run, clear_lower_weights, projected_shuffle, raw_interval_matrix, shuffle_factors,
)
from simplicial_tensors.sphere_cuts import cut_face_preimages, cut_word_face

DEGREE = 47
LOW = tuple(range(10, 23))  # degrees here are downstairs, after face 1
HIGH = tuple(range(23, 47))


def cut_orders(cuts, alphabet=ALPHABET):
    """Linear extensions of the increasing order within each named generator."""
    predecessors = {j: {i for c in alphabet if j in c for i in cuts if i < j and i in c}
                    for j in cuts}

    def extend(prefix, remaining):
        if not remaining:
            yield prefix
        for j in sorted(remaining):
            if remaining.isdisjoint(predecessors[j]):
                yield from extend((*prefix, j), remaining - {j})

    return extend((), set(cuts))


def relabel(word, order, start):
    positions = {label: i for i, label in enumerate(order, start)}
    image = {c: tuple(positions.get(j, j) for j in c) for c in set(word)}
    assert all(tuple(sorted(c)) == c for c in image.values())
    return tuple(image[c] for c in word)


def marked_input():
    word = tuple(ALPHABET[i] for run in RUNS for block in run for i in block)
    upper = {}
    for c in set(word):
        lifts = tuple(cut_face_preimages(c, DEGREE, 1))
        upper[c] = lifts[-1] if 1 in c and (2 in c or 3 in c) else lifts[0]
    return word, tuple(upper[c] for c in word)


def multiset(word):
    return tuple(sorted(Counter(word).items()))


def cut_counts(word):
    return tuple(sum(j in c for c in word) for j in range(1, DEGREE))


def run_data(word):
    runs, sequences = [], []
    start = 0
    for pair, indices in zip(PAIRS, RUNS, strict=True):
        support = (*pair, *range(10, 47))
        blocks = tuple(word[i:i+5] for i in range(start, start+5*len(indices), 5))
        assert all(set().union(*block) == set(support) for block in blocks)
        local = tuple(tuple(tuple(support.index(j)+1 for j in c) for c in block)
                      for block in blocks)
        factors = shuffle_factors(local)
        for partition, _, _ in factors:
            # Both low rows precede the three high rows even after interleaving.
            assert partition[0][0] == 1 and partition[1][0] == 2 and partition[2][0] > 2
        sequences.append(tuple((block, sign) for _, block, sign in factors))
        runs.append(Run(pair, blocks, projected_shuffle(local)))
        start += 5 * len(indices)
    assert start == len(word)
    return runs, sequences


@cache
def outer_mask_pullbacks(constant_from=10):
    """Pull back outer pairs for Moore masks constant from vertex constant_from."""
    if constant_from not in (10, 11):
        raise ValueError("The bounded evaluator supports suffixes starting at 10 or 11.")
    t = np.arange(DEGREE)
    bits = (np.arange(1 << (constant_from + 1))[:, None] >> np.minimum(t, constant_from)) & 1
    index = t + bits
    pullbacks = []
    for a, b in combinations(range(1, 10), 2):
        pulled = np.maximum(index - 9, 0) + (index >= a) + (index >= b)
        steps = np.diff(pulled, axis=1)
        valid = (pulled[:, 0] == 0) & (pulled[:, -1] >= 39) & (steps.max(axis=1) <= 1)
        for mask in np.flatnonzero(valid):
            support = tuple(np.flatnonzero(steps[mask]) + 1)
            pullbacks.append((int(mask), (a, b), support))
    return tuple(pullbacks)


def inner_activity(word):
    """Largest number of active outer pairs on a Moore mask for this early-face word.

    Every five-letter block covers 11,...,46. A change of the mask bit there
    either loses a required cut or skips an interior index of the inner Moore
    word. Only a constant suffix can act. Each outer Bockstein commutator uses
    five distinct pairs. With fewer than five, its interval matrix is identity.
    """
    blocks = [frozenset().union(*word[i:i+5]) for i in range(0, len(word), 5)]
    assert all(set(range(11, 47)) <= block for block in blocks)
    assert max(Counter(word).values()) <= 4
    inner = InnerShuffle(word)

    @cache
    def active(support):
        return (any(block.issubset(support) for block in blocks)
                and not np.array_equal(inner.moore(support), inner.identity))

    counts = np.zeros(1 << 11, dtype=int)
    for mask, _, support in outer_mask_pullbacks():
        counts[mask] += int(active(support))
    return int(counts.max())


def verify():
    word, upper = marked_input()
    original = dict(surviving_faces(upper))
    assert original[1] == word
    assert list(cut_orders(LOW)) == [LOW]
    orders = list(cut_orders(HIGH))
    assert len(orders) == 12
    assert all(not (set(c).intersection(LOW) and set(c).intersection(HIGH)) for c in ALPHABET)
    for c in ALPHABET:
        assert bool(set(c).intersection(LOW)) == (min(c) <= 9)
    assert all(len(set(word[i:i+6])) == 6 for i in range(len(word)-5))
    assert sum(set(word[i:i+5]) == set(word[:5]) for i in range(0, len(word), 5)) == 1

    _, baseline = run_data(word)
    early = (3, 4, 6, 8, 10)
    signatures = {i: cut_counts(original[i])[:9] for i in (1, *early)}
    assert len(set(signatures.values())) == 6
    for j in (23, 31, 34, 38):
        assert cut_counts(original[j])[j-1] == 50
    seen = {i: set() for i in (1, *early[:-1])}
    for high in orders:
        order = LOW + high
        sign = (-1)**sum(i > j for i, j in combinations(order, 2))
        trial = relabel(word, order, 10)
        runs, sequences = run_data(trial)
        for old, new in zip(baseline, sequences, strict=True):
            assert new == tuple((block, (sign*v) % 5) for block, v in old)
        raw = raw_interval_matrix(runs)
        corrected, _ = clear_lower_weights(raw)
        assert int(corrected[0, -1]) == sign % 5
        projected = dict(surviving_faces(relabel(upper, tuple(j+1 for j in order), 11)))
        for i in seen:
            image = projected[i]
            # The multiset recovers the low part of the interleaving.
            marked_low = {j for c in image if min(c) <= 9 for j in c if j >= 10}
            assert marked_low == set(LOW)
            seen[i].add(multiset(image))
        assert all(cut_counts(projected[i])[:9] == signatures[i] for i in (1, *early))
    assert all(len(values) == len(orders) for values in seen.values())

    # Every term covers all 47 cuts. For 11 <= i <= 46 its face vanishes
    # if some generator contains both adjacent cuts. Otherwise their swap
    # is another linear extension with the same face and the opposite sign.
    # No interleaving changes the first nine cut counts after an early face.
    # Face 10 depends on the first tail column; either possible minimum is
    # disjoint from upper cut 10.
    for first in (11, 24):
        assert not any(10 in c and first in c for c in upper)
    assert all(sum(j in c for c in upper) == 25 for j in range(11, 48))
    assert all(cut_counts(original[i])[0] == 11 for i in early)
    for i in early:
        assert all(sum(j in c for c in original[i]) == 25 for j in range(11,47))

    # After the four merged late columns are eliminated, the original d3
    # word still distinguishes the boundary from the full Curtis target.
    assert inner_activity(original[1]) == 6  # positive control
    limits = [inner_activity(original[i]) for i in early]
    assert limits == [3, 3, 4, 3, 3]
    assert comb_coefficient(original[3], original[3]) == 1
    # An independent positive target outside the orbit. Swapping 10 and 11
    # here is unrestricted, so some individual leaf rows must be sorted again.
    swap = {10: 11, 11: 10}
    outside = tuple(tuple(sorted(swap.get(j, j) for j in c)) for c in word)
    extra_runs, _ = run_data(outside)
    matrix, _ = clear_lower_weights(raw_interval_matrix(extra_runs))
    assert int(matrix[0, -1]) == 1
    assert sum({1, 2, 10}.issubset(c) for c in outside) == 4
    assert cut_counts(outside)[0] == 22
    minima = {order[0] for order in orders} | {LOW[0]}
    assert minima == {10, 23}
    assert not any({1, 2}.issubset(c) and minima.intersection(c) for c in word)

    # Expand a subfamily explicitly and cancel the actual library faces on
    # ordered leaf sequences before applying their common Lie bracketing.
    face_sums = {j: Counter() for j in range(24, 47)}
    for high in orders:
        v = relabel(upper, tuple(j+1 for j in high), 24)
        sign = (-1)**sum(i > j for i, j in combinations(high, 2))
        for j, counts in face_sums.items():
            image = cut_word_face(v, DEGREE, j, normalized=True)
            if image is not None:
                counts[image] += sign
    assert all(all(v == 0 for v in c.values()) for c in face_sums.values())
    count = len(orders)*comb(len(LOW)+len(HIGH),len(LOW))
    print(f"{count:,} cut orders; the signed face-1 coefficients agree modulo 5.")
    print("Faces 11 through 46 cancel. Previous discrepancies and 27 terminal zeros agree.")
    print(f"Remaining face indices {early}, inner pair maxima {limits}.")
    print("Original face-3 word: boundary 1, target 0. Swap of 10 and 11: boundary 0, target 1.")


if __name__ == "__main__":
    verify()
