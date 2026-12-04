"""A repeated Curtis word of weight 125 on 36 cut sets in degree 46.

Use the integral lower lifts purified separately in each bracket leaf.
Run from SimplicialTensors with PYTHONPATH=src.
"""

from collections import Counter
from hashlib import sha256
from itertools import permutations

import numpy as np

from curtis_weight125_horn import check_five_letter_bracket, combine, face, horn_filler
from simplicial_tensors.sphere_cuts import cut_face, cut_face_preimages, normalized_word_boundary
from curtis_weight125_unit_probe import (
    PAIRS, PERIOD, WIDTHS, Run, bockstein_combs, build_runs,
    clear_lower_weights, inverse_word, literal_word, magnus_coefficient,
    projected_shuffle, raw_interval_matrix, shuffle_factors,
)


# Indices in RUNS refer to this fixed lexicographic alphabet of eight-cut sets.
ALPHABET = (
    (1, 2, 11, 12, 14, 15, 16, 21),
    (1, 2, 13, 15, 16, 17, 18, 19),
    (1, 3, 10, 14, 18, 19, 20, 21),
    (1, 3, 13, 15, 16, 17, 18, 19),
    (1, 10, 11, 12, 14, 20, 21, 22),
    (1, 10, 13, 17, 18, 19, 20, 22),
    (1, 11, 12, 13, 15, 16, 17, 22),
    (4, 5, 10, 11, 12, 17, 18, 20),
    (4, 5, 10, 13, 16, 18, 20, 21),
    (4, 11, 12, 14, 15, 17, 19, 22),
    (4, 13, 14, 15, 16, 19, 21, 22),
    (6, 7, 10, 12, 14, 16, 18, 19),
    (6, 11, 13, 15, 17, 20, 21, 22),
    (8, 9, 11, 13, 16, 19, 20, 22),
    (8, 10, 12, 14, 15, 17, 18, 21),
    (23, 24, 25, 31, 32, 33, 37, 41),
    (23, 24, 25, 32, 35, 36, 40, 43),
    (23, 24, 31, 32, 33, 38, 42, 44),
    (23, 24, 34, 35, 36, 43, 44, 45),
    (23, 25, 28, 31, 39, 40, 41, 43),
    (23, 28, 32, 34, 35, 38, 39, 43),
    (23, 30, 33, 38, 41, 43, 44, 45),
    (24, 26, 28, 32, 35, 36, 40, 46),
    (24, 26, 29, 30, 33, 36, 40, 46),
    (24, 30, 34, 35, 37, 44, 45, 46),
    (25, 26, 30, 32, 37, 39, 41, 46),
    (25, 27, 29, 31, 34, 37, 39, 42),
    (25, 27, 31, 37, 41, 42, 44, 45),
    (25, 35, 36, 37, 39, 43, 45, 46),
    (26, 27, 28, 29, 30, 34, 40, 41),
    (26, 27, 29, 30, 33, 38, 42, 45),
    (26, 27, 29, 32, 33, 36, 38, 42),
    (26, 28, 29, 30, 39, 42, 43, 46),
    (27, 28, 29, 31, 33, 38, 40, 42),
    (27, 34, 35, 36, 38, 40, 44, 45),
    (28, 31, 34, 37, 39, 41, 44, 46),
)

RUNS = (
    ((0, 5, 17, 29, 28), (21, 0, 5, 22, 26), (31, 19, 0, 5, 24)),
    ((8, 9, 32, 34, 15), (20, 8, 9, 27, 23), (31, 19, 8, 9, 24)),
    ((3, 4, 18, 25, 33), (30, 3, 4, 35, 16)),
    ((13, 14, 21, 22, 26), (30, 13, 14, 35, 16)),
    ((11, 12, 21, 22, 26), (18, 11, 12, 25, 33)),
    ((0, 5, 32, 34, 15), (1, 4, 17, 29, 28), (20, 1, 27, 23, 4)),
    ((7, 10, 20, 27, 23), (18, 7, 10, 25, 33), (31, 19, 7, 10, 24)),
    ((2, 6, 17, 29, 28), (30, 2, 6, 35, 16), (20, 27, 2, 6, 23)),
    ((13, 14, 32, 34, 15), (18, 13, 14, 25, 33)),
    ((11, 12, 32, 34, 15), (21, 11, 12, 22, 26)),
)


def count_orders(shards):
    """Count paths through the 120 orders of each successive shard.

    A letter shared across a boundary must occupy a strictly later position
    in the next shard to keep its two occurrences at distance at least six.
    """
    counts = {order: 1 for order in permutations(shards[0])}
    for shard in shards[1:]:
        following = {}
        for order in permutations(shard):
            position = {c: i for i, c in enumerate(order)}
            following[order] = sum(
                n for previous, n in counts.items()
                if all(position.get(c, 5) > j for j, c in enumerate(previous))
            )
        counts = following
    return sum(counts.values())


def check_repeated_target():
    runs = []
    for pair, indices, width in zip(PAIRS, RUNS, WIDTHS, strict=True):
        assert len(indices) == width
        shards = tuple(tuple(ALPHABET[i] for i in shard) for shard in indices)
        coordinates = (*pair, *range(10, 47))
        assert all(set().union(*block) == set(coordinates) for block in shards)
        local = tuple(tuple(tuple(coordinates.index(k) + 1 for k in c) for c in block)
                      for block in shards)
        for block in local:
            factors = shuffle_factors((block,))
            assert all(shuffle_factors((order,)) == factors for order in permutations(block))
        matrix = projected_shuffle(local)
        assert matrix[0, -1] == 1
        runs.append(Run(pair, shards, matrix))

    covered = [set().union(*run.shards[0]) for run in runs]
    assert all(len(left | right) == 41 for left, right in zip(covered, covered[1:]))
    assert all(set.union(*covered[i:i+5]) == set(range(1, 47)) for i in range(6))
    assert all((8, 9) in PAIRS[i:i+5] for i in range(6))

    blocks = tuple(b for r in runs for b in r.shards)
    word = tuple(c for b in blocks for c in b)
    profile = Counter(Counter(word).values())
    assert len(word) == 125 and profile == {2: 2, 3: 15, 4: 19}
    assert all(len(set(word[j:j + 6])) == 6 for j in range(120))
    assert sha256(repr(word).encode()).hexdigest() == (
        '5b9284684c59479b1936c98b3893739fbec47b58555e36b8f9e1295f04ba1cfb'
    )
    # Every elementary inner commutator uses only five individual letters.
    # A longer occurrence in this path would contain six distinct letters.
    # Thus each elementary factor contributes only its weight-five bracket.
    raw = raw_interval_matrix(runs)
    corrected, _ = clear_lower_weights(raw)
    assert int(raw[0, -1]) == int(corrected[0, -1]) == 1
    assert np.count_nonzero(corrected - np.eye(26, dtype=np.int64)) == 1
    outer_word = inverse_word(literal_word(tuple(bockstein_combs())))
    assert [magnus_coefficient(outer_word, k) % 5 for k in (PERIOD, PAIRS)] == [1, 1]
    orders = count_orders(blocks)
    assert orders == 800778864766211940836966400000000000
    print(f"Support 36, multiplicities {dict(sorted(profile.items()))}; "
          f"raw and purified target coefficients 1 mod 5 for {orders} orders.")
    return word


def check_multidegree_section(word):
    """Split a terminal cut by a linear operation on every Lie expression of this multidegree."""
    multiplicities = Counter(word)
    total = sum(count for cut, count in multiplicities.items() if 46 in cut)
    cut = next(c for c in ALPHABET if c[-1] == 46 and multiplicities[c] == 3)
    lifted = next(c for c in cut_face_preimages(cut, 47, 46) if c[-1] == 47)
    assert total == 25 and cut_face(lifted, 47, 46) == cut
    assert cut_face(lifted, 47, 47) is None

    # Substituting one preimage for every occurrence of each named generator
    # is a Lie homomorphism. Its boundary is the identity in this multidegree.
    common_lift = tuple(lifted if c == cut else c for c in word)
    assert set().union(*common_lift) == set(range(1, 48))
    common_face = normalized_word_boundary(common_lift, 47)
    assert common_face.pop(word) == 1
    assert common_face and all(sum(46 in c for c in w) == 3 for w in common_face)

    # A smaller remainder comes from the coefficient of t in c -> c + t*lifted.
    # On brackets this coefficient satisfies the derivation rule. Thus the
    # complete sum, including all occurrences of c, preserves ordinary Lie.
    # Face 46 sends every summand to word. Divide by the multiplicity in F_5.
    scalar = pow(multiplicities[cut], -1, 5)
    assert scalar == 2
    boundary = Counter()
    for i, c in enumerate(word):
        if c != cut:
            continue
        upper = (*word[:i], lifted, *word[i + 1:])
        assert set().union(*upper) == set(range(1, 48))
        for image, coefficient in normalized_word_boundary(upper, 47).items():
            boundary[image] += scalar * coefficient
    boundary = {w: c % 5 for w, c in boundary.items() if c % 5}
    assert boundary.pop(word) == 1
    assert len(boundary) == 27 and all(sum(46 in c for c in w) == 1 for w in boundary)
    print(f"Projected boundary of the polarized lift is the identity. On the marked "
          f"word, the other {len(boundary)} terms each use cut 46 once.")


def check_new_trial(word):
    """Match all measured words using the polarized section and one explicit bracket."""
    # Each shard denotes the sum of 24 left combs obtained by holding its first
    # letter fixed and permuting the other four. In the tensor algebra mod 5
    # this has coefficient one on all 120 orders. Each outer comb multiplies
    # five-letter blocks, so block boundaries never shift. If a word begins
    # with the unique first block, all 24 other blocks had to be appended.
    check_five_letter_bracket()
    blocks = tuple(word[k:k + 5] for k in range(0, len(word), 5))
    first = frozenset(blocks[0])
    assert len(first) == 5 and sum(frozenset(block) == first for block in blocks) == 1
    print("The first five-letter multiset occurs once among the 25 shards. "
          "The polarized section of their outer comb matches all measured orders.")


def check_old_trial(target):
    """Evaluate all multidegrees present in the signed boundary of the old trial."""
    initial = tuple(c for r in build_runs() for b in r.shards for c in b)
    seed = {(initial[0][:-1] + (47,), *initial[1:]): 1}
    faces = [face(seed, 47, i) for i in range(48)]
    trial = combine(seed, horn_filler(faces, 47), -1)
    last = face(trial, 47, 47)
    assert len(trial) == 5472 and len(last) == 2736
    assert {len(set(term)) for term in last} == {125}
    assert len(set(target)) == 36
    print("All 2736 trial last-face summands have support 125; "
          "the trial has coefficient zero on the entire tested multidegree.")


if __name__ == "__main__":
    target = check_repeated_target()
    check_old_trial(target)
    check_multidegree_section(target)
    check_new_trial(target)
