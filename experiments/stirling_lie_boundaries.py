"""Check a Stirling filtration and a short Bockstein representative in N L^4 A."""
from functools import cache
from itertools import combinations, product
from math import factorial

from cut_pair_lie_benchmark import DUAL, LIFT, apply, basis, face_matrix, parity_rank
from sphere_fiber_filtration import cut_pair_count


# Indices refer to the full ordered Lyndon bases in cut_pair_lie_benchmark.
CORRECTION = (60, 61, 62, 90, 91, 92, 120, 121, 122, 150, 151, 152, 180, 210, 240)
NEGATIVE = {203, 268, 322, 381, 659, 711, 774, 1091, 1164}


def edges(word):
    return tuple((i, j) for i, j in combinations(range(4), 2)
                 if set(word[i]).intersection(word[j]))


@cache
def stirling_scores(word):
    """Count stable bipartitions, then decorate each block with a cyclic order."""
    conflicts = edges(word)
    partitions = cycles = 0
    for colors in product((0, 1), repeat=3):
        coloring = (0, *colors)  # quotient by interchanging the two blocks
        if 1 in coloring and all(coloring[i] != coloring[j] for i, j in conflicts):
            partitions += 1
            cycles += factorial(coloring.count(0) - 1) * factorial(coloring.count(1) - 1)
    return partitions, cycles


def retained(words, pair_cap, kind, threshold):
    return {i for i, w in enumerate(words)
            if cut_pair_count(w) <= pair_cap and stirling_scores(tuple(sorted(w)))[kind] >= threshold}


def quotient(rows, sources, columns, target, pair_cap, kind, threshold):
    keep = retained(rows, pair_cap, kind, threshold)
    keep_columns = retained(sources, pair_cap, kind, threshold)
    projected = []
    for j, column in enumerate(columns):
        image = {i: v for i, v in column.items() if i in keep}
        if j in keep_columns:
            projected.append(image)
        else:
            assert not image
    cycle = {i: v for i, v in target.items() if i in keep}
    return (len(keep), len(projected), sum(map(len, projected)), parity_rank(projected),
            parity_rank(projected + [cycle]))


def half(vector):
    assert all(v % 2 == 0 for v in vector.values())
    return {i: v // 2 for i, v in vector.items() if v}


def check_lift(boundaries):
    d5, d6, d7 = (boundaries[q][1] for q in (5, 6, 7))
    y = dict.fromkeys(LIFT, 1)
    z = half(apply(d6, y))
    da = apply(d7, dict.fromkeys(CORRECTION, 1))
    support = {i for i in y.keys() | da.keys() if (y.get(i, 0) + da.get(i, 0)) % 2}
    assert len(support) == 20 and NEGATIVE <= support
    for i in support:
        conflicts = edges(boundaries[7][0][i])
        assert len(conflicts) == 2 and len(set(conflicts[0] + conflicts[1])) == 4
    new_y = {i: -1 if i in NEGATIVE else 1 for i in support}
    new_z = half(apply(d6, new_y))
    b = half({i: new_y.get(i, 0) - y.get(i, 0) - da.get(i, 0)
              for i in support | y.keys() | da.keys()})
    assert apply(d6, b) == {i: new_z.get(i, 0) - z.get(i, 0) for i in new_z.keys() | z.keys()
                            if new_z.get(i, 0) != z.get(i, 0)}
    assert not apply(d5, new_z) and len(z) == 42 and len(new_z) == 5
    for test, chain, boundary in ((DUAL[6], new_y, d7), (DUAL[5], new_z, d6)):
        assert all(sum(col.get(i, 0) for i in test) % 2 == 0 for col in boundary)
        assert sum(chain.get(i, 0) for i in test) % 2 == 1
    print("Old and new lift supports:", len(y), len(new_y))
    print("Old cycle support:", len(z), "new signed coordinates:", sorted(new_z.items()))
    return y, z


def main():
    boundaries = {q: face_matrix(q, reference=True) for q in (5, 6, 7)}
    y, z = check_lift(boundaries)
    sources = {7: basis(7), 6: boundaries[7][0]}
    cases = (
        (7, 0, 2, (1755, 1890, 7194, 1239, 1240)),
        (7, 0, 4, (135, 1890, 480, 135, 135)),
        (7, 1, 3, (1215, 1890, 4962, 1121, 1121)),
        (7, 1, 6, (135, 1890, 480, 135, 135)),
        (6, 0, 0, (510, 2115, 3088, 486, 487)),
        (6, 0, 2, (90, 1755, 496, 84, 85)),
        (6, 1, 2, (90, 1755, 496, 84, 85)),
    )
    for q, kind, threshold, expected in cases:
        rows, cols = boundaries[q]
        stats = quotient(rows, sources[q], cols, y if q == 7 else z,
                         2 if q == 7 else 3, kind, threshold)
        print(f"d{q}, {'P' if kind == 0 else 'C'} >= {threshold}:", stats)
        assert stats == expected


if __name__ == "__main__":
    main()
