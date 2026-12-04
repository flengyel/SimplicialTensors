"""Test a weight-256 Lie boundary on 36 ordered tensor coordinates and one rotation.

Run PYTHONPATH=src python3 experiments/baer_shared_cut_orientations.py.
"""
from collections import Counter, defaultdict
from itertools import permutations

from baer_double_cut_probe import lift_coefficient
from baer_species_coordinates import merged_shuffle_coordinate
from baer_species_higher_targets import singleton_splits
from cut_pair_lie_benchmark import parity_rank
from simplicial_tensors.sphere_cuts import cut_word_face


def right_comb_coefficient(letters, target):
    """Coefficient of target in [a1,[a2,...,[a(n-1),an]]]."""
    # Each expansion places the current letter on the left (+) or right (-).
    # After k placements, the number taken from the left determines both ends.
    starts = {0: 1}
    for k, letter in enumerate(letters[:-1]):
        following = defaultdict(int)
        for left, coefficient in starts.items():
            right = len(target) - 1 - (k - left)
            if target[left] == letter:
                following[left + 1] += coefficient
            if target[right] == letter:
                following[left] -= coefficient
        starts = {left: value for left, value in following.items() if value}
        if not starts:
            return 0
    return sum(c for left, c in starts.items() if target[left] == letters[-1])


def projected_boundary(letters, degree, targets_by_multiset):
    """Compute the signed normalized boundary of the bracket, one face at a time."""
    column = Counter()
    for j in range(degree + 1):
        image = cut_word_face(letters, degree, j, normalized=True)
        if image is None:
            continue
        # A face acts on each letter of the bracket. If it kills a letter or
        # gives a degenerate word, it does so in every associative summand.
        for i, target in targets_by_multiset.get(tuple(sorted(image)), ()):
            column[i] += (-1)**j * right_comb_coefficient(image, target)
    return column


def main():
    degree = 44
    original, stages = merged_shuffle_coordinate(9, degree - 1, (18, 2, 1, 1, 1, 1, 2))
    lift_pairs = 70186
    _, first = next(singleton_splits(original, degree - 1, lift_pairs))
    singletons = range(41, 45)
    parents = []
    rows = {}
    weights = []
    for permutation in permutations(singletons):
        rename = dict(zip(singletons, permutation))
        parent = tuple(tuple(rename.get(cut, cut) for cut in letter) for letter in first)
        parents.append(parent)
        order = [cut for letter in parent for cut in letter if cut in singletons]
        assert sorted(order) == list(singletons)
        inversions = sum(a > b for i, a in enumerate(order) for b in order[i+1:])
        signed_lift = lift_coefficient(parent, stages, degree)
        assert abs(signed_lift) == 1
        # Adjacent cut swaps have opposite parity. Their signs therefore cancel
        # on each merged row, so (signed_lift - parity)/2 suggests integral weights.
        weights.append((signed_lift - (-1)**inversions) // 2)
        for j in range(41, 44):
            row = cut_word_face(parent, degree, j, normalized=True)
            assert row is not None
            rows[row] = rows.get(row, 0) + 1
    assert len(rows) == 36 and set(rows.values()) == {2} and original in rows
    assert Counter(weights) == {1: 6, -1: 6, 0: 12}
    # Restricting the bracket on parent p to the 24 parents gives the unit
    # vector at p. Thus the weights above are also the chain coefficients there.
    assert all(right_comb_coefficient(p, q) == int(i == j)
               for i, p in enumerate(parents) for j, q in enumerate(parents))
    rotated = original[2:] + original[:2]
    assert rotated not in rows
    targets = [*rows, rotated]
    targets_by_multiset = defaultdict(list)
    cycle = []
    for i, target in enumerate(targets):
        targets_by_multiset[tuple(sorted(target))].append((i, target))
        # The shuffle has a fixed fiber-size histogram. Splitting a fiber
        # into a,b >= 1 loses ab pairs; at pair difference one only 1+1
        # can contribute. Independently enumerate those signed inverse faces.
        splits = list(singleton_splits(target, degree - 1, lift_pairs))
        assert len(splits) == 2
        numerator = sum((-1)**j * lift_coefficient(p, stages, degree) for j, p in splits)
        assert numerator % 2 == 0
        cycle.append(numerator // 2)
    assert Counter(cycle[:-1]) == {0: 28, 1: 4, -1: 4}

    # Verify the proposed chain directly, including every normalized face.
    columns = [projected_boundary(parent, degree, targets_by_multiset) for parent in parents]
    residual = [z - sum(w * column[i] for w, column in zip(weights, columns))
                for i, z in enumerate(cycle)]
    assert residual == [0] * 36 + [1]
    rank = parity_rank([{i: c for i, c in column.items() if i < 36} for column in columns])
    assert rank == 23
    print(f"36 coordinates, 24 right-nested brackets: boundary rank {rank} modulo two.")
    print("Eight nonzero cycle coordinates. Six positive and six negative brackets match all 36 over Z.")
    print(f"After rotating the original word two places left: cycle {cycle[-1]:+d}, "
          f"boundary {cycle[-1] - residual[-1]:+d}, residual {residual[-1]:+d}.")


if __name__ == "__main__":
    main()
