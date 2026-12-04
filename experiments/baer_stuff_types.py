"""Probe groupoids of partially colored tensor labels on Baer cut coordinates.

Choose three tensor labels and color them with three colors, with colors
permuted by S3. At threshold h, two of the chosen labels must receive
separate colors if they meet at least h times. A surviving face only adds
such constraints. Both groupoid cardinalities decrease weakly on faces.
The chain coefficients remain integral or mod two throughout.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb

from baer_double_cut_probe import (
    degree_42_probe, face_preimages, lift_coefficient, split_mixed_cut,
)
from baer_species_coordinates import merged_shuffle_coordinate
from simplicial_tensors.sphere_cuts import cut_degeneracy, cut_word_face


def color_counts(word):
    """Return (groupoid cardinality, BC2 probe) for each threshold 1,...,r."""
    size = len(word)
    rank = len(word[0])
    cut_masks = [sum(1 << j for j in row) for row in word]
    meets = {(i, j): (cut_masks[i] & cut_masks[j]).bit_count()
             for i, j in combinations(range(size), 2)}
    pair_counts = Counter(meets.values())
    triple_counts = Counter(max(meets[i, j], meets[i, k], meets[j, k])
                            for i, j, k in combinations(range(size), 3))
    result = []
    independent_pairs = independent_triples = 0
    for h in range(1, rank + 1):
        independent_pairs += pair_counts[h - 1]
        independent_triples += triple_counts[h - 1]
        # Partitions into two or three nonempty color classes have trivial
        # stabilizer. One-class partitions permit a swap of the unused colors.
        rigid = independent_pairs * (size - 2) + comb(size, 3)
        result.append((rigid + Fraction(independent_triples, 2),
                       rigid + independent_triples))
    return tuple(result)


def direct_count(word, threshold):
    """Enumerate colors and compatible involutions without the partition formula."""
    occupied = list(map(set, word))
    ordinary = probed = 0
    involutions = [p for p in permutations(range(3)) if all(p[p[a]] == a for a in p)]
    for triple in combinations(range(len(word)), 3):
        for colors in product(range(3), repeat=3):
            if any(colors[a] == colors[b] and
                   len(occupied[triple[a]] & occupied[triple[b]]) >= threshold
                   for a, b in combinations(range(3), 2)):
                continue
            ordinary += 1
            probed += sum(all(p[color] == color for color in colors) for p in involutions)
    return Fraction(ordinary, 6), Fraction(probed, 6)


def nonincreasing(parent, child):
    return all(a >= b and p >= q for (a, p), (b, q) in zip(parent, child, strict=True))


def small_cases():
    totals = Counter()
    for degree in range(2, 7):
        for word in product(combinations(range(1, degree + 1), 2), repeat=3):
            if len(set().union(*word)) != degree:
                continue
            totals['words'] += 1
            original = color_counts(word)
            assert original == tuple(direct_count(word, h) for h in (1, 2))
            for index in range(degree + 1):
                face = cut_word_face(word, degree, index, normalized=True)
                if face is not None:
                    assert nonincreasing(original, color_counts(face))
                    totals['faces'] += 1
                repeated = tuple(cut_degeneracy(row, degree, index) for row in word)
                assert original == color_counts(repeated)
                totals['degeneracies'] += 1
    assert totals == {'words': 409, 'faces': 1056, 'degeneracies': 2379}
    print('Small controls:', dict(totals))
    # Six 2-element fibers in each word. The incidence graphs are a 6-cycle
    # and two triangles. Both have six pairs; only the cycle has independent triples.
    for edges, expected in [
        ([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)], (57, 58)),
        ([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)], (56, 56)),
    ]:
        word = tuple(tuple(j for j, edge in enumerate(edges, 1) if a in edge)
                     for a in range(6))
        assert color_counts(word)[0] == direct_count(word, 1) == expected


def regular_cliques(block_sizes):
    """Realize disjoint cliques as cut fibers of size two, eight cuts per label."""
    edges = []
    start = 0
    for size in block_sizes:
        vertices = list(range(start, start + size))
        edges.extend(combinations(vertices, 2))
        needed = 8 - (size - 1)
        if size % 2 == 0:
            # A matching increases the degree of every vertex by one.
            edges.extend(list(zip(vertices[::2], vertices[1::2])) * needed)
        else:
            # A cycle increases it by two.
            edges.extend(list(zip(vertices, vertices[1:] + vertices[:1])) * (needed // 2))
        start += size
    assert len(edges) == 64
    word = tuple(tuple(j for j, edge in enumerate(edges, 1) if a in edge) for a in range(start))
    assert all(len(letter) == 8 for letter in word)
    return word


def probe_separation():
    # Same occupancy histogram and same threshold-one ordinary cardinality.
    # There are respectively 156 and 128 independent triples; the swap of
    # the two unused colors supplies the additional BC2 action in each case.
    for sizes, expected in [((2, 2, 3, 9), (1744, 1822)), ((4, 4, 8), (1744, 1808))]:
        word = regular_cliques(sizes)
        assert color_counts(word)[0] == direct_count(word, 1) == expected
    print('Equal unprobed cardinality 1744, but BC2 probes 1822 and 1808.')


def inverse_face_census(word, degree, stages):
    output = color_counts(word)
    by_histogram = defaultdict(set)
    contributing = []
    faces = 0
    for index, parent in face_preimages(word, degree + 1):
        occupancy = Counter(cut for letter in parent for cut in letter)
        if len(occupancy) != degree + 1:
            continue
        assert cut_word_face(parent, degree + 1, index, normalized=True) == word
        values = color_counts(parent)
        assert nonincreasing(values, output)
        by_histogram[tuple(sorted(occupancy.values()))].add(values)
        faces += 1
        if lift_coefficient(parent, stages, degree + 1):
            contributing.append(values)
    assert len(contributing) == 2 and contributing[0] == contributing[1]
    # Does the probe distinguish any inverse faces agreeing on the full unprobed vector?
    distinct = set.union(*by_histogram.values())
    assert len({tuple(x for x, _ in row) for row in distinct}) == len(distinct)
    # The threshold-one evaluation does not distinguish any of these preimages.
    assert {values[0] for values in distinct} == {output[0]}
    difference = [(h, a, b) for h, (a, b) in enumerate(zip(contributing[0], output), 1)
                  if a != b]
    print(f'{len(word)} letters, degree {degree}: {faces} normalized inverse faces; '
          f'{len(distinct)} threshold profiles. Lift-parent to target: {difference}.')
    return faces, sorted(map(len, by_histogram.values())), len(distinct), difference


def check_cut_permutation():
    # Fix all sixteen tensor labels. Relabel four cut positions only.
    word = degree_42_probe()
    pivot, parent = split_mixed_cut(word)
    assert pivot == 28 and cut_word_face(parent, 43, 28, normalized=True) == word
    residual = cut_word_face(parent, 43, 37, normalized=True)
    relabel = {28: 32, 32: 28, 29: 37, 37: 29}
    transported = tuple(tuple(sorted(relabel.get(j, j) for j in row)) for row in word)
    assert word != residual and transported == residual
    assert color_counts(word) == color_counts(residual)


def main():
    small_cases()
    probe_separation()
    check_cut_permutation()
    # The two excluded low-weight examples serve as controls for the surviving
    # 16-sphere coset (11,8). These are leading-term coordinate tests only.
    hard = degree_42_probe()
    stages = ((9, 0), (18, 0), (5, 31), (2, 39))
    assert inverse_face_census(hard, 42, stages) == (
        452, [2, 3, 3], 8, [(8, (2133, 2292), (2112, 2264))])
    for r, degree, indices, expected in [
        (14, 47, (14, 18, 2), (210, [1, 2, 2], 5, [(13, (225, 244), (216, 232))])),
        (15, 48, (17, 2), (248, [1, 2, 2], 5, [(14, (225, 244), (216, 232))])),
        (15, 48, (11, 8), (296, [2, 3, 3], 8, [(8, (193, 204), (184, 192))])),
    ]:
        word, stages = merged_shuffle_coordinate(r, degree, indices)
        assert inverse_face_census(word, degree, stages) == expected


if __name__ == '__main__':
    main()
