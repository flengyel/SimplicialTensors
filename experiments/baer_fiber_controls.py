"""Local stuff types and normalized Lie boundary tests for the cut filtration."""
from itertools import permutations, product

from baer_double_cut_probe import degree_42_probe, split_mixed_cut
from baer_ordinal_fibers import ordinal_pair_counts
from cut_pair_lie_benchmark import (
    apply, basis, face_matrix, lyndon_coordinates, parity_rank,
)
from simplicial_tensors.sphere_cuts import cut_word_face
from sphere_fiber_filtration import cut_pair_count
from sphere_tensor_fibers import bracket
from two_primary_cut_bounds import hopf_composite


def count_pair_colorings(coinciding_ranks):
    """Return twice the groupoid cardinality and the cardinality for the C2 probe."""
    # The two marked tensor labels are fixed. S3 acts on their color assignments.
    palette = range(3)
    assignments = [a for a in product(palette, repeat=2) if coinciding_ranks or a[0] != a[1]]
    involutions = [p for p in permutations(palette) if all(p[p[i]] == i for i in palette)]
    fixed_pairs = sum(all(p[c] == c for c in a) for p in involutions for a in assignments)
    assert len(assignments) % 3 == 0 and fixed_pairs % 6 == 0
    return len(assignments) // 3, fixed_pairs // 6


def levels(word):
    histogram = ordinal_pair_counts(word)
    pairs = sum(histogram.values())
    same = sum(n for (a, b), n in histogram.items() if a == b)
    mixed = pairs - same
    return pairs, mixed, 3 * same + 2 * mixed, 2 * same + mixed


def check_local_counts():
    assert count_pair_colorings(True) == (3, 2)
    assert count_pair_colorings(False) == (2, 1)
    for word, expected in [
        (((1, 2), (1, 3), (2, 3), (3, 4)), (5, 3, 12, 7)),
        (((1, 3), (1, 4), (2, 3), (2, 4)), (4, 0, 12, 8)),
    ]:
        assert levels(word) == expected
    print("Two normalized words have ordinary cardinality 6 and C2 scores 7 and 8.")
    word = degree_42_probe()
    _, split = split_mixed_cut(word)
    for i, expected in [(28, (195, 0, 585, 390)), (37, (195, 4, 581, 386))]:
        face = cut_word_face(split, 43, i, normalized=True)
        assert levels(face) == expected
        print(f"Baer weight 16 d{i}: (pairs, unequal ranks, twice cardinality, C2 probe) = {expected}")


def projected_ranks(rows, sources, columns, cycle, keep, *, retains_cycle):
    kept = {i for i, word in enumerate(rows) if keep(levels(word))}
    restricted = []
    for word, column in zip(sources, columns, strict=True):
        image = {i: value for i, value in column.items() if i in kept}
        if keep(levels(word)):
            restricted.append(image)
        else:
            assert not image
    target = {i: value for i, value in cycle.items() if i in kept}
    assert target == (cycle if retains_cycle else {})
    return len(kept), len(restricted), parity_rank(restricted), parity_rank(restricted + [target])


def check_hopf_controls():
    for power, degree, weight in [(1, 3, 2), (2, 4, 4)]:
        sources = basis(degree + 1, weight)
        rows, columns = face_matrix(degree + 1, weight=weight, reference=True)
        letters = [(1, j) for j in range(2, degree + 1)]
        polynomial = hopf_composite([{(letter,): 1} for letter in letters], bracket)
        indexed = {word: i for i, word in enumerate(rows)}
        cycle = {indexed[word]: value for word, value in lyndon_coordinates(polynomial).items()}
        _, outgoing = face_matrix(degree, weight=weight, reference=True)
        assert not apply(outgoing, cycle)
        assert all(not apply(outgoing, column) for column in columns)
        pair = 1 if power == 1 else 7
        assert {cut_pair_count(w) for w in polynomial} == {pair}
        for name, cutoff, retains_cycle, quadratic, quartic in [
            ("full", lambda x: True, True, (3, 3, 2, 3), (243, 1080, 224, 225)),
            ("mixed = 0", lambda x: x[1] == 0, True, (2, 3, 1, 2), (78, 396, 71, 72)),
            ("pairs below representative", lambda x: x[0] < pair, False, (0, 3, 0, 0), (207, 1080, 198, 198)),
            ("twice cardinality below representative", lambda x: x[2] < 3 * pair, False, (1, 3, 1, 1), (225, 1080, 213, 213)),
            ("C2 score below representative", lambda x: x[3] < 2 * pair, False, (1, 3, 1, 1), (225, 1080, 213, 213)),
        ]:
            result = projected_ranks(rows, sources, columns, cycle, cutoff, retains_cycle=retains_cycle)
            assert result == (quadratic if power == 1 else quartic)
            print(f"eta^{power}, {name}: (rows, columns, rank, rank with cycle) = {result}")


if __name__ == "__main__":
    check_local_counts()
    check_hopf_controls()
