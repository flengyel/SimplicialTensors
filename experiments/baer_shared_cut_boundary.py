"""Test the incoming Lie boundary at the lowest pair count of the weight-256 Bockstein."""
from collections import Counter
from itertools import combinations
from math import comb

from baer_double_cut_probe import lift_coefficient
from baer_species_coordinates import merged_shuffle_coordinate
from baer_species_higher_targets import fiber_sizes, singleton_splits
from prime_shuffle_bockstein import right_comb
from simplicial_tensors.sphere_cuts import cut_face_preimages, cut_word_face, normalized_word_boundary


def pairs(sizes):
    return sum(comb(m, 2) for m in sizes)


def lift_word(word, cut, marked_letter):
    """Split a cut, sending one letter type to its left copy, all others to the right."""
    left = {k for k, letter in enumerate(word) if letter == marked_letter}
    return split_occurrences(word, cut, left)


def split_occurrences(word, cut, left):
    """Lift individual leaves of a bracket before applying its commutators."""
    return tuple(tuple(i + (i > cut or (i == cut and k not in left)) for i in letter)
                 for k, letter in enumerate(word))


def check_signed_bracket():
    # Splitting cut 1 separates the unique letter at 4 from the other three
    # occupants. The negative face sign tests the integral identity as well.
    word = ((1, 4), (1, 2), (1, 3), (1, 3), (2, 3), (2, 3), (2, 5))
    target_score = pairs(fiber_sizes(word).values())
    assert target_score == 18
    target = {w: c for w, c in right_comb(word).items() if c}
    assert len(target) > 1
    lifted = right_comb(lift_word(word, 1, (1, 4)))
    projected = Counter()
    for term, coefficient in lifted.items():
        for image, sign in normalized_word_boundary(term, 6).items():
            if pairs(fiber_sizes(image).values()) == target_score:
                projected[image] += coefficient * sign
    assert projected == {w: -c for w, c in target.items()}
    # Equal letters can occupy different leaves. Recover every coefficient
    # after deliberately giving two such leaves different lifts.
    source = split_occurrences(word, 1, {0, 2})
    assert word[2] == word[3] and source[2] != source[3]
    restored = Counter()
    for term, coefficient in right_comb(source).items():
        restored[cut_word_face(term, 6, 1, normalized=True)] += coefficient
    assert restored == target
    print(f'Signed bracket control: projected boundary equals minus the {len(target)}-term bracket.')


def check_marked_pair(target, stages):
    # The two marked slots have one more common cut after the singleton merge.
    shared = frozenset(target[63]) & frozenset(target[191])
    assert shared == {28, 29, 30, 31, 32, 33, 34, 37, 41}
    swapped = (target[1], target[0], *target[2:])
    for word, expected in ((target, 1), (swapped, -1)):
        signed = []
        for i, parent in singleton_splits(word, 43, 70186):
            assert i == 41 and set(parent[63]).intersection(parent[191]) == shared - {41}
            signed.append((-1)**i * lift_coefficient(parent, stages, 44))
        assert signed == [expected, expected]
    print('Bockstein coefficients before and after swapping slots 1 and 2: +1, -1.')

    # For two augmentation-zero inputs, count their placements in a product
    # (ad a)^i(u) (ad a)^(254-i)(v). Reversing that product replaces i by 254-i.
    def odd_splits(first, second):
        return {i for i in range(255)
                if comb(i, first - 1) * comb(254 - i, 256 - second) % 2}

    assert comb(255, 63) % 2 == comb(255, 191) % 2 == 1
    assert odd_splits(64, 192) == {127}
    # Control: moving just the first mark can leave uncancelled placements.
    moved = odd_splits(63, 192)
    assert moved.symmetric_difference({254 - i for i in moved}) == {62, 64, 190, 192}


def inverse_splits(word, face, left_size):
    """All ordered normalized lifts through one face with the specified left occupancy."""
    slots = [i for i, letter in enumerate(word) if face in letter]
    assert 0 < left_size < len(slots)
    choices = [tuple(cut_face_preimages(letter, 44, face)) for letter in word]
    for left in combinations(slots, left_size):
        selected = set(left)
        yield tuple(options[0] if len(options) == 1 or i in selected else options[1]
                    for i, options in enumerate(choices))


def check_four_residuals(lifted, cut, stages):
    """Evaluate z - ∂s(z) at the four faces of the selected ordered lift below the cutoff."""
    sizes = fiber_sizes(lifted)
    # All section images split an early 64 as 1,63. That pattern survives the
    # four tail merges and identifies the unique section cut in each resulting
    # profile. The unequal tail increments identify which face to invert.
    expected = {
        # face: pair count, raw inverse splits, z histogram of section parents, residual
        40: (70156, 495, {-1: 8, 0: 479, 1: 8}, 0),
        41: (70132, 15, {-1: 2, 0: 11, 1: 2}, 0),
        42: (70126, 3, {1: 1}, -1),
        43: (70125, 2, {1: 1}, 1),
    }
    for face, (score, split_count, tally, residual) in expected.items():
        row = cut_word_face(lifted, 44, face, normalized=True)
        row_sizes = fiber_sizes(row)
        assert pairs(row_sizes.values()) == score
        assert [j for j in range(2, 34) if (row_sizes[j], row_sizes[j+1]) == (1, 63)] == [cut]
        assert comb(row_sizes[face], sizes[face]) == split_count

        histogram = Counter()
        for parent in inverse_splits(row, face, sizes[face]):
            top = cut_word_face(parent, 44, cut, normalized=True)
            if top is None:
                continue
            marked, = (letter for letter in top if 42 in letter)
            canonical_cut = next(i for i in marked if 2 <= i <= 33)
            if canonical_cut != cut or lift_word(top, cut, marked) != parent:
                continue
            terms = [(-1)**j * lift_coefficient(word, stages, 44)
                     for j, word in singleton_splits(top, 43, 70186)]
            assert len(terms) == 2 and sum(terms) % 2 == 0
            histogram[sum(terms) // 2] += 1
        assert histogram == tally
        # The signed section uses (-1)^cut. Subtract its boundary; the
        # original Bockstein has zero coefficient at all four lower counts.
        value = (-1)**(1 + face + cut) * sum(z * n for z, n in histogram.items())
        assert value == residual
        print(f'Face {face}, pair count {score}: {split_count} inverse splits, '
              f'{sum(histogram.values())} section parents, residual {value:+d}.')


def check_weight_256():
    target, stages = merged_shuffle_coordinate(9, 43, (18, 2, 1, 1, 1, 1, 2))
    check_marked_pair(target, stages)
    occupancies = fiber_sizes(target)
    sizes = tuple(occupancies[j] for j in range(1, 44))
    assert sizes == (64,) * 34 + (32,) * 3 + (16, 8, 4, 2, 1, 1)
    target_score = pairs(sizes)
    assert target_score == 70187
    assert stages[:3] == [(9, 0), (18, 0), (2, 34)]
    assert all(prefix >= 34 for _, prefix in stages[2:])
    # Every final 9-cut letter descends from a 36-cut list carrying the first
    # 34 positions. At least seven of its cuts therefore lie in that prefix.
    assert all(sum(i <= 34 for i in letter) >= 7 for letter in target)
    marked, = (letter for letter in target if 42 in letter)
    cut = next(i for i in marked if 2 <= i <= 33)
    lifted = lift_word(target, cut, marked)
    source_score = pairs(fiber_sizes(lifted).values())
    assert cut == 28 and source_score == 70124
    assert cut_word_face(lifted, 44, cut, normalized=True) == target
    face_scores = {}
    for i in range(45):
        image = cut_word_face(lifted, 44, i, normalized=True)
        if image is not None:
            face_scores[i] = pairs(fiber_sizes(image).values())
    assert face_scores == {9: 74220, 18: 74220, 27: 70188, 28: 70187,
                           37: 71148, 39: 70252, 40: 70156, 41: 70132,
                           42: 70126, 43: 70125}

    # Compare the old section with two other ways of lifting a bracket.
    # Permuting leaves in an associative expansion preserves the occupancies.
    two = {i for i, letter in enumerate(target) if 41 in letter}
    eligible = [i for i, letter in enumerate(target) if cut in letter]
    assert len(two) == 2 and two.issubset(eligible)
    previous = {70125, 70126, 70132, 70156}
    for left, levels, observed in (
        ({i for i, letter in enumerate(target) if letter == marked}, previous, previous),
        (two, {70064, 70065, 70071, 70095}, {70064, 70065, 70071, 70095}),
        (set(eligible[:31]), {69165, 69166, 69172, 69196, 69292, 69676},
         {69165, 69166, 69172, 69196, 69292}),
    ):
        size = len(left)
        parent = split_occurrences(target, cut, left)
        images = {i: image for i in range(45)
                  if (image := cut_word_face(parent, 44, i, normalized=True)) is not None}
        assert images[cut] == target
        actual = {i: pairs(fiber_sizes(w).values()) for i, w in images.items()}
        assert [i for i, count in actual.items() if count == target_score] == [cut]
        assert {v for v in actual.values() if v < target_score} == observed
        for j in range(2, 34):
            profile = sizes[:j-1] + (size, 64-size) + sizes[j:]
            base = pairs(profile)
            possible = [base + a*b for a, b in zip(profile, profile[1:])]
            assert [i for i, v in enumerate(possible, 1) if v == target_score] == [j]
            assert {v for v in possible if v < target_score} == levels
        print(f'Split {size}+{64-size}, possible lower counts: {sorted(levels)}.')
    # For every permissible cut in the leading profile, find *all possible*
    # competing face scores. Some of those faces may vanish on a given word.
    for j in range(2, 34):
        parent_sizes = sizes[:j-1] + (1, 63) + sizes[j:]
        assert pairs(parent_sizes) == source_score
        possible = [source_score + a*b for a, b in zip(parent_sizes, parent_sizes[1:])]
        assert [i for i, score in enumerate(possible, 1) if score == target_score] == [j]
        assert {k for k in possible if k < target_score} == {70125, 70126, 70132, 70156}
    print(f'Weight 256: singleton letter {marked}, split cut {cut}, source score {source_score}.')
    print('Nonzero normalized faces (index, pair count):', sorted(face_scores.items()))
    check_four_residuals(lifted, cut, stages)


if __name__ == '__main__':
    check_signed_bracket()
    check_weight_256()
