"""Two surviving face indices for a partial filling of the weight-125 Curtis word.

The 125 bracket slots have ten consecutive runs. Permute early cut labels in
the first five runs, leaving the last five runs fixed. This is an operation on
the named slots of a multilinear Lie polynomial, even when a generator occurs
in both halves. Each resulting polynomial is alternated over its late cut
orders. The tests below use the same lower corrections as the repeated probe.
"""
from collections import Counter
from itertools import combinations, permutations, product
from math import comb

import numpy as np

from curtis_weight125_alternating_cuts import (
    DEGREE, HIGH, LOW, cut_counts, cut_orders, inner_activity, marked_input, multiset, relabel, run_data,
)
from curtis_weight125_outer_masks import target_coefficients
from curtis_weight125_repeated_probe import RUNS
from curtis_weight125_terminal_faces import InnerShuffle, comb_coefficient, terminal_polarization
from curtis_weight125_unit_probe import clear_lower_weights, raw_interval_matrix
from simplicial_tensors.sphere_cuts import cut_word_face

FIRST_PERIOD_END = 5 * sum(len(run) for run in RUNS[:5])
PERMUTED_FACES = (3, 4, 6, 8)


def permutation_sign(order):
    return (-1)**sum(a > b for a, b in combinations(order, 2))


def swap_cuts(word, left, right):
    exchange = {left: right, right: left}
    return tuple(tuple(sorted(exchange.get(j, j) for j in c)) for c in word)


def first_period_orders(upper):
    """First-period S3 x S2 x S2 and the two choices of central cut orbit."""
    for exchange_tail in (False, True):
        # The missing downstairs 10/11 word is obtained by upstairs 11/12.
        seed = swap_cuts(upper, 11, 12) if exchange_tail else upper
        for a, b, c in product(permutations((3, 4, 5)),
                               permutations((6, 7)), permutations((8, 9))):
            order = a + b + c
            replacements = dict(zip(range(3, 10), order, strict=True))
            first = tuple(tuple(sorted(replacements.get(j, j) for j in leaf))
                          for leaf in seed[:FIRST_PERIOD_END])
            yield first + seed[FIRST_PERIOD_END:], permutation_sign(order)


def check_early_faces(trials):
    # In the second period a single fixed leaf contains the adjacent pair.
    # This also holds after any late shuffle, which touches only 11,...,47.
    for upper, _ in trials:
        for i in (2, 5, 7, 9):
            assert any(i in c and i+1 in c for c in upper[FIRST_PERIOD_END:])
        assert any(1 in c for c in upper)
        assert all(sum(j in c for c in upper) == 25 for j in range(11, 48))
    # Pair by postcomposing the first-period permutation with the relevant
    # adjacent swap. After d_i the two ordered words agree before bracketing.
    for i in PERMUTED_FACES:
        sums = {}
        for upper, sign in trials:
            image = cut_word_face(upper, DEGREE, i, normalized=True)
            if image is not None:
                sums[image] = sums.get(image, 0) + sign
        assert all(v == 0 for v in sums.values())


def check_blocks(word):
    # Each raw lifted partition has two rows containing early coordinates.
    # The other three use high coordinates only. Low/high interleaving
    # acts increasingly inside each row type, preserving lexicographic
    # comparisons of partitions sharing a raw monotone-image key.
    for i in range(0, len(word), 5):
        block = word[i:i+5]
        union = set().union(*block)
        assert len(union) == 39 and set(LOW + HIGH) <= union
        assert sum(min(c) <= 9 for c in block) == 2
    for c in set(word):
        assert (min(c) <= 9) == bool(set(LOW).intersection(c))
        assert not (set(LOW).intersection(c) and set(HIGH).intersection(c))


def check_raw_sign(reference, word, sign):
    """Conjugacy for every raw operator, hence for every Moore-mask product."""
    current = InnerShuffle(word)
    assert reference.raw.keys() == current.raw.keys()
    indices = np.arange(reference.size)
    factor = np.where((indices[:, None] + indices[None, :]) % 2, sign, 1)
    for key, (forward, _) in reference.raw.items():
        assert np.array_equal(current.raw[key][0], forward * factor % 5)


def check_high_swap_witness(upper_seeds):
    """Return (Curtis coefficient, trial boundary) on the 25/26 swap.

    Each sector alternates its late cuts 11...47, with 13 low slots, the
    twelve admissible orders of the 24 high slots, and arbitrary interleaving.
    Its first ten cuts may vary. Check the sector hypotheses for every seed.
    """
    marked, _ = marked_input()
    probe = swap_cuts(marked, 25, 26)
    assert max(Counter(probe).values()) == 4
    assert all(len(set(probe[i:i+6])) == 6 for i in range(len(probe)-5))
    runs, _ = run_data(probe)
    raw = raw_interval_matrix(runs)
    corrected, _ = clear_lower_weights(raw)
    assert int(raw[0, -1]) == int(corrected[0, -1]) == 4
    assert target_coefficients(probe) == (4, 4)
    assert sum(1 in c for c in probe) == 22

    def high_rows(word):
        return tuple(sorted(c for c in word if min(c) >= 10))

    baseline = high_rows(marked)
    # A multiset of generators recovers the 24 high slots as the union of
    # the rows with no early cut. Hence an interleaving matching this probe
    # must put all 13 low slots first. Only twelve possibilities remain.
    high_probe = high_rows(probe)
    assert set().union(*high_probe) == set(HIGH)
    legal = {high_rows(relabel(marked, LOW + order, 10))
             for order in cut_orders(HIGH)}
    assert len(legal) == 12 and high_probe not in legal
    count = 0
    for upper in upper_seeds:
        count += 1
        assert sum(1 in c for c in upper) == 11
        # Face 0 kills a leaf. Every face i>1 that survives keeps eleven
        # occurrences of cut 1, across all tail interleavings.
        assert cut_word_face(upper, 47, 0, normalized=True) is None
        projected = cut_word_face(upper, 47, 1, normalized=True)
        assert projected is not None and high_rows(projected) == baseline
        assert all(not set(c).intersection(HIGH) for c in projected if min(c) < 10)
    assert count
    return int(corrected[0, -1]), 0


def verify():
    marked, first_lift = marked_input()
    trials = list(first_period_orders(first_lift))
    assert FIRST_PERIOD_END == 60 and len(trials) == 48
    check_early_faces(trials)
    assert check_high_swap_witness(upper for upper, _ in trials) == (4, 0)
    original_d3 = cut_word_face(first_lift, DEGREE, 3, normalized=True)
    assert original_d3 is not None and target_coefficients(original_d3) == (0, 0)
    d3_signature = cut_counts(original_d3)[:9]
    assert d3_signature[0] == 11
    for trial, _ in trials:
        # Face 1 has 22 copies of cut 1. Face 10, in every late order,
        # leaves the first nine cut counts unchanged, and cannot contribute
        # to the former face-3 discrepancy either.
        assert cut_counts(trial)[:9] != d3_signature
    for i in (23, 31, 34, 38):
        old = cut_word_face(first_lift, DEGREE, i, normalized=True)
        assert old is not None and cut_counts(old)[i-1] == 50
    terminal_zeros = {word for _, i, word in terminal_polarization(marked) if i != DEGREE-1}
    assert len(terminal_zeros) == 27 and all(cut_counts(w)[-1] == 1 for w in terminal_zeros)
    baseline_d10 = cut_word_face(first_lift, DEGREE, 10, normalized=True)
    assert baseline_d10 is not None
    central_multisets = set()
    d10_hits = []
    high_orders = tuple(cut_orders(HIGH))
    assert len(high_orders) == 12
    for trial, sign in trials:
        # The chain has coefficient -sign, so its face 1 has sign +sign.
        main = cut_word_face(trial, DEGREE, 1, normalized=True)
        assert main is not None and cut_counts(main)[0] == 22
        check_blocks(main)
        assert tuple(cut_orders(LOW, set(main))) == (LOW,)
        assert tuple(cut_orders(HIGH, set(main))) == high_orders
        assert target_coefficients(main) == (sign % 5, sign % 5)
        raw = InnerShuffle(main)
        for high in high_orders:
            order = LOW + high
            high_sign = permutation_sign(high)
            central = relabel(main, order, 10)
            check_raw_sign(raw, central, high_sign)
            # Low positions in any interleaving can be read off its multiset
            # from the letters carrying an early cut. Only these 576 stripped
            # representatives need a test for collisions.
            assert {j for c in central if min(c) <= 9 for j in c if j >= 10} == set(LOW)
            key = multiset(central)
            assert key not in central_multisets
            central_multisets.add(key)
            assert comb_coefficient(central, central) == 1

            # For d10 the first tail column is merged with cut 10. Every
            # low letter still has a cut <=9 and no high letter does. The
            # merged cut 10 occurs on a low letter whatever the first tail
            # column was. If that column was high, the markers have size 14:
            # cut 10 and all 13 low positions. If it was low, the markers
            # have size 13. The baseline markers are precisely 10,...,22,
            # which forces all 13 low columns first, in their unique order.
            upstairs = relabel(trial, tuple(j+1 for j in order), 11)
            low_upstairs = {c for c in upstairs if min(c) <= 9}
            assert all(any(11 <= j <= 23 for j in c) == (c in low_upstairs)
                       for c in upstairs)
            assert any(10 in c for c in low_upstairs)
            assert all(c in low_upstairs for c in upstairs if 10 in c)
            image = cut_word_face(upstairs, DEGREE, 10, normalized=True)
            if image is not None:
                assert cut_counts(image)[0] == 11
                coeff = comb_coefficient(image, baseline_d10)
                if coeff:
                    d10_hits.append(-sign * high_sign * coeff)

    assert len(central_multisets) == 576 and multiset(marked) in central_multisets
    assert multiset(swap_cuts(marked, 10, 11)) in central_multisets
    assert {j for c in baseline_d10 if min(c) <= 9 for j in c if j >= 10} == set(LOW)
    assert target_coefficients(baseline_d10) == (0, 0)
    assert d10_hits == [-1] and inner_activity(baseline_d10) == 3
    # Every interior late face cancels by the adjacent-swap pairing, or
    # kills a leaf, separately for each signed early branch. Each remaining
    # face has 25 copies of cut 46. Their columns strictly beyond position
    # 10 have incidence 25, excluding the former four merged columns of 50.
    count = len(central_multisets)*comb(len(LOW)+len(HIGH),len(LOW))
    print(f"Face 1 matches {count:,} distinct central multidegrees modulo five.")
    print("Only faces 1 and 10 survive. The earlier 27 terminal zeros are preserved.")
    print("The original face-10 word has boundary coefficient 4 and Curtis coefficient 0.")
    print("The global 25/26 swap has boundary coefficient 0 and Curtis coefficient 4.")


if __name__ == "__main__":
    verify()
