"""A cut-ordinal coloring of the weight-16 comparison boundary on the 10-sphere.

Run from the repository root with PYTHONPATH=src python3 experiments/baer_ordinal_fibers.py.
"""
from collections import Counter, defaultdict
from itertools import combinations, product

from simplicial_tensors.sphere_cuts import cut_degeneracy, cut_word_face
from baer_double_cut_probe import balanced_bracket, degree_42_probe, split_mixed_cut
from sphere_fiber_filtration import cut_pair_count


def ordinal_pair_counts(word):
    """Count same-cut label pairs by their two (one-based) ordinals within the letters."""
    fibers = defaultdict(list)
    for letter in word:
        for ordinal, cut in enumerate(letter, start=1):
            fibers[cut].append(ordinal)
    return Counter(tuple(sorted(pair)) for fiber in fibers.values()
                   for pair in combinations(fiber, 2))


def mixed_pairs(word):
    """Count same-cut label pairs with different cut ordinals."""
    return sum(n for (a, b), n in ordinal_pair_counts(word).items() if a != b)


def check_small_words():
    words = faces = strict = degeneracies = 0
    for cuts_per_letter, weight in ((1, 3), (2, 2), (2, 3)):
        for degree in range(cuts_per_letter, cuts_per_letter * weight + 1):
            letters = combinations(range(1, degree + 1), cuts_per_letter)
            for word in product(letters, repeat=weight):
                if len(set().union(*word)) != degree:
                    continue
                words += 1
                before = ordinal_pair_counts(word)
                assert sum(before.values()) == cut_pair_count(word)
                for i in range(degree + 1):
                    image = cut_word_face(word, degree, i, normalized=True)
                    if image is not None:
                        assert before <= ordinal_pair_counts(image)
                        strict += mixed_pairs(word) < mixed_pairs(image)
                        faces += 1
                    repeated = tuple(cut_degeneracy(letter, degree, i) for letter in word)
                    assert ordinal_pair_counts(repeated) == before
                    degeneracies += 1
    assert (words, faces, strict, degeneracies) == (435, 1090, 340, 2480)
    print(f'{words} normalized words, {faces} nonzero faces ({strict} strict mixed-pair '
          f'increases), {degeneracies} degeneracies.')


def check_weight_sixteen():
    target = degree_42_probe()
    pivot, incoming = split_mixed_cut(target)
    assert pivot == 28
    signed_faces = {}
    for i in range(44):
        image = cut_word_face(incoming, 43, i, normalized=True)
        if image is None or cut_pair_count(image) >= 196:
            continue
        terms = balanced_bracket(image)
        if terms:
            signed_faces[i] = {word: (-1)**i * value for word, value in terms.items()}
    assert signed_faces.keys() == {28, 37}
    first, residual = signed_faces[28], signed_faces[37]
    assert len(first) == len(residual) == 32768 and first.keys().isdisjoint(residual)
    assert first[target] == 1

    # All terms of each face are permutations of its letters. Verify the signed
    # polynomials agree up to the cut transpositions and the alternating face sign.
    move = {28: 32, 32: 28, 29: 37, 37: 29}
    rename = {letter: tuple(sorted(move.get(c, c) for c in letter)) for letter in target}
    target_multiset = sorted(target)
    for word, coefficient in first.items():
        assert sorted(word) == target_multiset
        assert residual[tuple(rename[letter] for letter in word)] == -coefficient
    residual_word = tuple(rename[letter] for letter in target)
    assert cut_pair_count(target) == cut_pair_count(residual_word) == 195
    a, b = ordinal_pair_counts(target), ordinal_pair_counts(residual_word)
    assert a - b == {(1, 1): 4} and b - a == {(5, 9): 4}
    assert (mixed_pairs(target), mixed_pairs(residual_word)) == (0, 4)
    print('Weight 16: d28 and d37 each have 32768 words of pair count 195. '
          'The cut permutation (28 32)(29 37) takes signed d28 to minus signed d37. '
          'The mixed-pair counts are 0 and 4 respectively. '
          'At pair count <196 and mixed-pair count <1, the boundary retains exactly d28.')


if __name__ == '__main__':
    check_small_words()
    check_weight_sixteen()
