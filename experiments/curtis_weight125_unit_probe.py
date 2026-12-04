"""A unit coefficient of the calibrated weight-125 Curtis boundary, modulo five.

Run with PYTHONPATH=src:experiments.  The ordered word uses 125 distinct
eight-cut sphere generators.  A shard is five successive generators with
39-cut union.  Ten runs of shards have outer pairs PERIOD repeated twice.
Lower corrections are the pure homogeneous corrections of the squarefree
calculation, with multiplier 1 modulo 5^8.  This computes one coordinate.
"""

from dataclasses import dataclass
from itertools import product
from math import factorial
from random import Random

import numpy as np

from curtis_lambda_at_five import LAMBDA
from curtis_stem38_source_fibers import marked_word, shuffle_coefficient
from curtis_stem38_group_probes import commutator_comb
from curtis_weight125_squarefree import (
    PERIOD, bockstein_combs, check_early_inner_faces, literal_word,
)
from filtered_sphere_fibers import inverse as inverse_word, magnus_coefficient
from simplicial_tensors.sphere_cuts import cut_face, cut_face_preimages

WIDTHS = (3, 3, 2, 2, 2, 3, 3, 3, 2, 2)
PAIRS = PERIOD * 2


@dataclass
class Run:
    pair: tuple
    shards: tuple
    last_face: np.ndarray


def inverse_matrix(matrix):
    """Inverse of an upper unitriangular matrix over F_5."""
    identity = np.eye(len(matrix), dtype=np.int64)
    nilpotent = identity - matrix
    result = identity
    for _ in range(len(matrix) - 1):
        result = (identity + nilpotent @ result) % 5
    return result


def shuffle_factors(shards):
    """Inverse of d_1 Q on consecutive squarefree five-letter intervals.

    Each individual elementary commutator uses all its five letters. In the
    distinct-letter quotient it equals one plus its weight-five bracket. The
    only face supporting each shard is d_1, since the sole repeated cut is 1.
    Gather the two lifts per shard in the original lexicographic partition
    order. Interleaving these lifts produces the higher coefficients. The
    group Moore last face of the inner degree-40 shuffle has the d_1 factor
    with negative sign. Every proper degeneracy of a raw face misses a cut
    in degree 39, while each shard covers that entire degree.
    """
    factors = []
    for index, shard in enumerate(shards):
        assert all(len(cuts) == 8 for cuts in shard)
        repeated_cuts = sorted(cut for cut in range(1, 40)
                               if sum(cut in cuts for cuts in shard) != 1)
        assert repeated_cuts == [1] and sum(1 in cuts for cuts in shard) == 2
        lifts = []
        for preimages in product(*(cut_face_preimages(cuts, 40, 1) for cuts in shard)):
            coefficient = shuffle_coefficient(preimages, 8)
            if coefficient:
                lifts.append((tuple(sorted(preimages)), index, coefficient))
        assert len(lifts) == 2 and sum(v for _, _, v in lifts) % 5 == 0
        factors.extend(lifts)
    assert len({part for part, _, _ in factors}) == len(factors)
    return sorted(((part, index, c % 5) for part, index, c in factors), reverse=True)


def projected_shuffle(shards):
    matrix = np.eye(len(shards) + 1, dtype=np.int64)
    for _, index, coefficient in shuffle_factors(shards):
        matrix[:, index+1] = (matrix[:, index+1] - coefficient * matrix[:, index]) % 5
    assert not np.diag(matrix, 1).any()
    return matrix


def build_runs(seed=0):
    random = Random(seed)
    template = tuple(tuple(k for k in cuts if k <= 39)
                     for cuts in marked_word(((LAMBDA, 4),)))
    seen = set()
    runs = []
    for pair, width in zip(PAIRS, WIDTHS):
        outer = (*pair, *range(10, 47))
        while True:
            shards = []
            for _ in range(width):
                coordinates = list(range(2, 40))
                random.shuffle(coordinates)
                rename = (0, 1, *coordinates)
                shards.append(tuple(tuple(sorted(rename[k] for k in cuts)) for cuts in template))
            actual = tuple(tuple(tuple(outer[k-1] for k in cuts) for cuts in shard)
                           for shard in shards)
            letters = {cuts for shard in actual for cuts in shard}
            if len(letters) != 5 * width or seen.intersection(letters):
                continue
            last_face = projected_shuffle(shards)
            if last_face[0, -1] == 1:
                seen.update(letters)
                runs.append(Run(pair, actual, last_face))
                break
    assert len(seen) == 125
    unions = [set().union(*run.shards[0]) for run in runs]
    assert all(all(set().union(*s) == u for s in run.shards) for u, run in zip(unions, runs))
    assert all(len(u | v) == 41 for u, v in zip(unions, unions[1:]))
    assert all(set.union(*unions[i:i+5]) == set(range(1, 47)) for i in range(6))
    assert all((8, 9) in PAIRS[i:i+5] for i in range(6))
    return tuple(runs)


def build_candidate():
    """The 125 degree-46 generators of the ordered word, in reading order."""
    return tuple(cuts for run in build_runs() for shard in run.shards for cuts in shard)


def raw_interval_matrix(runs):
    """Unsigned d_47 of the calibrated source on all 26 shard boundaries.

    Any positive term in the first compact outer word consumes at least five
    inner factors. Every projected inner factor capable of seeing a 39-cut
    shard is from the fourth summand: the other degrees are at most 32.
    Its leading weight-five term modulo five is the signed integral top
    tensor shuffle, whose individual faces vanish by adjacent-swap
    cancellation. At preserved inner degree 40 that leading term uses all
    40 cuts. Thus a 39-cut shard has zero coefficient in either case.
    Each nonconstant inner factor needs at least two shards and cannot
    cross an outer-run boundary (the two unions cover 41 cuts). A run of
    at most three shards cannot accommodate two factors.

    Therefore every positive term of the outer word meets five consecutive
    runs, spans all 46 target cuts and meets the sentinel pair 89. A proper
    degeneracy of an outer face cannot contribute. At any early face, an
    inner image of the sentinel either has an interior face of a Moore
    word (identity), or preserves 40 cuts with only the FIRST missing.
    Raw Q uses all 40, and the proper degeneracy corrections to its Moore
    projection miss a later cut, except s_0 d_0 Q = 1. This excludes
    higher weights as well for that particular sentinel; no such
    blanket vanishing is assumed when a later cut is missing in a
    general run. The second compact word is raised to 625; all its
    images are identity on the truncated mod-five interval matrices.
    """
    check_early_inner_faces()
    size = 1 + sum(WIDTHS)
    identity = np.eye(size, dtype=np.int64)
    operators = {pair: identity.copy() for pair in PERIOD}
    left = 0
    for run in runs:
        right = left + len(run.shards)
        operators[run.pair][left:right+1, left:right+1] = run.last_face
        left = right
    inverses = {pair: inverse_matrix(operator) for pair, operator in operators.items()}
    raw = identity
    for order, exponent in bockstein_combs():
        matrix = identity
        for pair, sign in commutator_comb(tuple(((p, 1),) for p in order)):
            matrix = matrix @ (operators if sign > 0 else inverses)[pair] % 5
        if exponent < 0:
            matrix = inverse_matrix(matrix)
        for _ in range(abs(exponent)):
            raw = raw @ matrix % 5
    return inverse_matrix(raw)  # fourth summand has exponent -1


def clear_lower_weights(raw):
    size = len(raw)
    identity = np.eye(size, dtype=np.int64)
    current = raw.copy()
    counts = []
    for width in range(6, size-1):
        diagonal = np.diag(current, width)
        if diagonal.any():
            counts.append((width, int(np.count_nonzero(diagonal))))
        correction = -np.diag(diagonal, width)
        exponential = identity.copy()
        power = identity
        for k in range(1, (size-1)//width + 1):
            power = power @ correction % 5
            exponential = (exponential + pow(factorial(k), -1, 5)*power) % 5
        current = current @ exponential % 5
    return current, counts


def check_projected_filling(word):
    """The negative left comb of these lifts fills the measured coordinate."""
    assert 1 in word[0] and len(set(word)) == len(word)
    upper = tuple(tuple(cut_face_preimages(cuts, 47, 1))[int(i == 0)]
                  for i, cuts in enumerate(word))
    surviving = {}
    for face in range(48):
        images = tuple(cut_face(cuts, 47, face) for cuts in upper)
        if None not in images:
            surviving[face] = images
    assert list(surviving) == [1, 3, 4, 6, 8, 9, 10]
    assert surviving[1] == word
    assert all(sorted(images) != sorted(word) for i, images in surviving.items() if i != 1)
    # The factor (-1)^1 cancels the negative bracket. The left comb
    # has coefficient one on its ordered word when its first letter is
    # unique. This test uses the normalized quotient differential.
    return upper


def check_candidate(runs=None):
    if runs is None:
        runs = build_runs()
    check_projected_filling(tuple(cuts for run in runs for shard in run.shards for cuts in shard))
    raw = raw_interval_matrix(runs)
    assert raw[0, -1] == 1
    assert all(not np.diag(raw, w).any() for w in range(1, 10))
    result, counts = clear_lower_weights(raw)
    assert counts == [(10,1), (11,4), (12,4), (13,3), (14,2),
                      (15,3), (22,1), (23,1), (24,1)]
    identity = np.eye(len(result), dtype=np.int64)
    assert np.count_nonzero(result - identity) == 1 and result[0, -1] == 1

    # Separate endpoint computation: a product contributing to the complete
    # word can split only between runs, since each factor needs two shards.
    # The only two-factor split is after run 5. The uncorrected coefficient
    # at both halves is 1, at the whole word 1. Width 12 is cleared first,
    # acting on the right and therefore leaving the full entry unchanged
    # (the right half has width 13); when width 13 is cleared the left
    # coefficient of width 12 has already been eliminated.
    outer_word = inverse_word(literal_word(tuple(bockstein_combs())))
    assert [magnus_coefficient(outer_word, x) % 5 for x in (PERIOD, PAIRS)] == [1, 1]
    assert [sum(WIDTHS[:5]),sum(WIDTHS[5:])] == [12,13]
    print("Raw and corrected unit coefficient: 1 mod 5. All 125 letters are distinct.")
    return result


if __name__ == '__main__':
    check_candidate()
