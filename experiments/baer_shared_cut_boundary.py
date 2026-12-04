"""Test the incoming Lie boundary at the lowest pair count of the weight-256 Bockstein."""
from collections import Counter
from math import comb

from baer_double_cut_probe import lift_coefficient
from baer_species_coordinates import merged_shuffle_coordinate
from baer_species_higher_targets import fiber_sizes, singleton_splits
from prime_shuffle_bockstein import right_comb
from simplicial_tensors.sphere_cuts import cut_word_face, normalized_word_boundary


def pairs(sizes):
    return sum(comb(m, 2) for m in sizes)


def lift_word(word, cut, marked_letter):
    """Split a cut, sending one letter type to its left copy, all others to the right."""
    return tuple(tuple(i + (i > cut or (i == cut and letter != marked_letter))
                       for i in letter) for letter in word)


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


if __name__ == '__main__':
    check_signed_bracket()
    check_weight_256()
