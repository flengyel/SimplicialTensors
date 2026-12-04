"""Find the integral parity block in the refined quotient for pi_6(S^3)."""
from collections import defaultdict
from functools import cache
from itertools import combinations

from baer_fiber_controls import levels
from baer_stuff_types import color_counts
from cut_pair_lie_benchmark import DUAL, LIFT, apply, basis, face_matrix, parity_rank


@cache
def counts(multiset):
    return levels(multiset)[:2]


def keep(word, cap, mode):
    pairs, mixed = counts(tuple(sorted(word)))
    if pairs > cap:
        return False
    if mode == "length+mixed":
        return len(word) + mixed <= 4
    if mode == "mixed":
        return mixed == 0
    assert mode == "pairs"
    return True


def project(rows, sources, columns, cap, mode):
    """Use the full signed library boundary; check each discarded column."""
    retained = {i for i, word in enumerate(rows) if keep(word, cap, mode)}
    projected = {}
    for j, (word, column) in enumerate(zip(sources, columns, strict=True)):
        image = {i: value for i, value in column.items() if i in retained}
        if keep(word, cap, mode):
            projected[j] = image
        else:
            assert not image
    return retained, projected


def support_blocks(rows, columns):
    """Connected components of the bipartite graph of nonzero integer entries."""
    touching = defaultdict(list)
    for j, column in columns.items():
        for i in column:
            touching[i].append(j)
    unvisited = set(rows)
    while unvisited:
        first = unvisited.pop()
        stack = [first]
        targets, sources = {first}, set()
        while stack:
            for j in touching[stack.pop()]:
                if j in sources:
                    continue
                sources.add(j)
                for i in columns[j]:
                    if i in unvisited:
                        unvisited.remove(i)
                        targets.add(i)
                        stack.append(i)
        yield targets, sources


def detecting_blocks(rows, columns, cycle):
    results = []
    for targets, sources in support_blocks(rows, columns):
        projection = {i: cycle[i] for i in targets & cycle.keys()}
        if projection:
            block = [columns[j] for j in sources]
            rank = parity_rank(block)
            if parity_rank(block + [projection]) > rank:
                results.append((targets, sources, rank))
    return sorted(results, key=lambda item: len(item[0]))


def check_parity_block(rows, columns, cycle):
    targets, sources, rank = detecting_blocks(rows, columns, cycle)[0]
    indices = sorted(targets)
    assert tuple(indices) == DUAL[5] and len(sources) == 12 and rank == 3
    assert [cycle.get(i, 0) for i in indices] == [0, -1, 0, 0]
    # Two independent sign patterns, up to overall sign, on each pair.
    seen = set()
    for j in sources:
        (i, a), (k, b) = sorted(columns[j].items())
        assert abs(a) == abs(b) == 1
        seen.add((i, k, a * b))
    assert seen == {(i, k, sign) for i, k in combinations(indices, 2) for sign in (-1, 1)}
    print("Integral block: 4 rows, 12 columns, all e_i +/- e_j up to sign; z = (0,-1,0,0).")


def check_coloring_thresholds(rows, sources, columns, cycle):
    """Test superlevel sets of the three-label coloring counts in the quartic Lie complex."""
    @cache
    def scores(multiset):
        return color_counts(multiset)[0]  # threshold one common cut

    row_scores = {i: scores(tuple(sorted(word))) for i, word in enumerate(rows)
                  if keep(word, 3, "pairs")}
    source_scores = {j: scores(tuple(sorted(word))) for j, word in enumerate(sources)
                     if keep(word, 3, "pairs")}
    retained_sets = []
    for index, name in enumerate(("ordinary", "C2 probe")):
        thresholds = sorted({pair[index] for pair in row_scores.values()}, reverse=True)
        for threshold in thresholds:
            retained = {i for i, pair in row_scores.items() if pair[index] >= threshold}
            projected = {}
            for j, column in enumerate(columns):
                image = {i: value for i, value in column.items() if i in retained}
                if j in source_scores and source_scores[j][index] >= threshold:
                    projected[j] = image
                else:
                    assert not image
            vector = {i: cycle[i] for i in retained & cycle.keys()}
            rank = parity_rank(projected.values())
            if parity_rank([*projected.values(), vector]) > rank:
                result = (threshold, len(retained), len(projected), sum(map(len, projected.values())), rank)
                assert result == (12, 90, 1755, 496, 84)
                print("Three-label coloring", name, "(threshold, rows, columns, entries, rank):", result)
                retained_sets.append((retained, set(projected)))
                break
        else:
            raise AssertionError("No coloring threshold retained the nonzero class")
    assert retained_sets[0] == retained_sets[1]


def main():
    rows, columns = face_matrix(6, reference=True)
    sources = basis(6)
    y = dict.fromkeys(LIFT, 1)
    twice_z = apply(columns, y)
    assert len(twice_z) == 42 and all(value % 2 == 0 for value in twice_z.values())
    z = {i: value // 2 for i, value in twice_z.items()}
    _, outgoing = face_matrix(5, reference=True)
    assert not apply(outgoing, z)
    check_coloring_thresholds(rows, sources, columns, z)

    for mode, expected in [
        ("pairs", (510, 2115, 3088, 486, [(510, 1695)])),
        ("length+mixed", (156, 1005, 933, 144, [(4, 12), (108, 356)])),
    ]:
        retained, projected = project(rows, sources, columns, 3, mode)
        blocks = detecting_blocks(retained, projected, z)
        result = (len(retained), len(projected), sum(map(len, projected.values())),
                  parity_rank(projected.values()), [(len(a), len(b)) for a, b, _ in blocks])
        assert result == expected
        print(mode, "(rows, columns, signed entries, parity rank, detecting blocks):", result)
        if mode == "length+mixed":
            check_parity_block(retained, projected, z)
            twice_projected = defaultdict(int)
            for j in y.keys() & projected.keys():
                for i, value in projected[j].items():
                    twice_projected[i] += value
            assert {i: x for i, x in twice_projected.items() if x} == {
                i: 2 * z[i] for i in retained & z.keys()
            }

    rows, cubic = face_matrix(6, weight=3, reference=True)
    sources = basis(6, weight=3)
    for mode, expected in [("pairs", (60, 30, 30)), ("mixed", (40, 30, 24)),
                           ("length+mixed", (60, 30, 30))]:
        retained, projected = project(rows, sources, cubic, 3, mode)
        stats = len(retained), len(projected), parity_rank(projected.values())
        assert stats == expected
        print("Cubic", mode, "(rows, columns, parity rank):", stats)


if __name__ == "__main__":
    main()
