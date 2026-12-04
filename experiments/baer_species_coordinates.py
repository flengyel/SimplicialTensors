"""Finite tensor coordinates and bounds for Baer cases in the 33-stem.

Run PYTHONPATH=src python3 experiments/baer_species_coordinates.py from the repository root.
"""

from collections import Counter
from functools import lru_cache
from math import comb

from baer_double_cut_probe import balanced_bracket, face_preimages, lift_coefficient
from baer_higher_coefficients import shuffle_stages
from cut_gaussian_boundaries import ordered_fibers
from simplicial_tensors.sphere_cuts import cut_word_face
from two_primary_cut_bounds import normalized_extrema


def merged_shuffle_coordinate(r, degree, indices):
    """Expand the consecutive-half shuffle with its first two singleton cuts merged."""
    stages = shuffle_stages(r, indices)
    size, prefix = stages[-1]
    assert degree == prefix + 2 * size - 1
    common = tuple(range(1, prefix + 2))
    words = [
        common + tuple(range(prefix + 2, prefix + size + 1)),
        common + tuple(range(prefix + size + 1, prefix + 2 * size)),
    ]
    for size, prefix in reversed(stages[:-1]):
        children = []
        for word in words:
            tail = word[prefix:]
            assert len(tail) == 2 * size
            children.extend((word[:prefix] + tail[:size], word[:prefix] + tail[size:]))
        words = children
    return tuple(words), stages


def evaluate(word, degree, stages):
    """Enumerate the signed Bockstein at word and an explicit incoming Lie bracket."""
    incoming = []
    contributing = []
    for face, preimage in face_preimages(word, degree + 1):
        if len(set().union(*preimage)) != degree + 1:
            continue
        assert cut_word_face(preimage, degree + 1, face, normalized=True) == word
        incoming.append((face, preimage))
        signed = (-1) ** face * lift_coefficient(preimage, stages, degree + 1)
        if signed:
            contributing.append((signed, preimage))
    assert len(contributing) == 2
    assert contributing[0][0] == contributing[1][0]
    fibers = ordered_fibers(word, degree)
    sizes = [len(fiber) for fiber in fibers]
    assert len(incoming) == sum(2**size - 2 for size in sizes)
    bracket = balanced_bracket(contributing[0][1])
    return sizes, incoming, sum(value for value, _ in contributing) // 2, bracket


def boundary_at(preimages, bracket):
    return sum((-1) ** face * bracket.get(word, 0) for face, word in preimages)


def max_triples_under_pair_bound(r, degree, weight, pair_bound):
    """Maximize the triple count over covering tensors with at most pair_bound pairs."""
    @lru_cache(maxsize=None)
    def largest(cuts, incidences, budget, cap):
        if cuts == 0:
            return (0, ()) if incidences == 0 else None
        if not cuts <= incidences <= cap * cuts:
            return None
        # Convexity gives the least pair cost by distributing incidences evenly.
        size, extra = divmod(incidences, cuts)
        if budget < cuts * comb(size, 2) + extra * size:
            return None
        # Enumerate the largest occupied fiber first, hence each histogram once.
        best = None
        for m in range(size + int(extra > 0), min(cap, incidences - cuts + 1) + 1):
            cost = comb(m, 2)
            if cost > budget:
                break
            tail = largest(cuts - 1, incidences - m, budget - cost, m)
            if tail is not None:
                triples = comb(m, 3) + tail[0]
                if best is None or triples > best[0]:
                    best = triples, (m,) + tail[1]
        return best

    optimum = largest(degree, r * weight, pair_bound, weight)
    if optimum is None:
        raise ValueError("No covering word satisfies the pair bound")
    maximum, sizes = optimum
    # Consecutive cyclic distribution realizes the optimum with r cuts per letter.
    letters = [[] for _ in range(weight)]
    next_letter = 0
    for cut, size in enumerate(sizes, start=1):
        for _ in range(size):
            letters[next_letter].append(cut)
            next_letter = (next_letter + 1) % weight
    assert all(len(set(letter)) == len(letter) == r for letter in letters)
    assert [len(fiber) for fiber in ordered_fibers(letters, degree)] == list(sizes)
    assert sum(comb(m, 3) for m in sizes) == maximum
    assert sum(comb(m, 2) for m in sizes) <= pair_bound
    return maximum, Counter(sizes)


def main():
    print("r, degree, shuffle indices, cut sizes with multiplicities,"
          " (pairs, triples, ordered splits, Bockstein, comparison boundary)")
    for r, degree, indices, expected in [
        (14, 47, (14, 18, 2), (95, 40, 210, 1, -1)),
        (15, 48, (17, 2), (111, 52, 248, -1, 1)),
        (14, 47, (14, 17, 1, 2), (507, 748, 3258, 1, -1)),
        (15, 48, (11, 8), (129, 76, 296, -1, 1)),
    ]:
        word, stages = merged_shuffle_coordinate(r, degree, indices)
        sizes, preimages, coeff, bracket = evaluate(word, degree, stages)
        pair_triple = tuple(sum(comb(size, k) for size in sizes) for k in (2, 3))
        result = (*pair_triple, len(preimages), coeff, boundary_at(preimages, bracket))
        assert result == expected
        print(r, degree, indices, sorted(Counter(sizes).items()), result)
    # The final row uses the Bockstein of (11,8) with lambda representative (15,11,7).
    transposition = {35: 42, 42: 35}
    other = tuple(tuple(sorted(transposition.get(cut, cut) for cut in letter)) for letter in word)
    _, other_preimages, other_coeff, other_bracket = evaluate(other, degree, stages)
    matrix = [[boundary_at(rows, col) for col in (bracket, other_bracket)]
              for rows in (preimages, other_preimages)]
    assert matrix == [[1, 0], [0, 1]] and (coeff, other_coeff) == (-1, 1)
    print("First-differential coset, original coordinate and transposed cuts 35/42:",
          (coeff, other_coeff), matrix)
    for r, degree, weight, cap, triples, later_pairs in (
        (15, 48, 9, 129, 46, 162), (14, 47, 17, 507, 624, 555)
    ):
        optimum, profile = max_triples_under_pair_bound(r, degree, weight, cap)
        assert optimum == triples
        assert normalized_extrema(r, degree, weight + 1)[0] == later_pairs > cap
        print(f"Weight {weight} at most {cap} pairs: maximum {optimum} triples,"
              f" attained by {sorted(profile.items())}; weight {weight+1} starts at {later_pairs} pairs.")


if __name__ == "__main__":
    main()
