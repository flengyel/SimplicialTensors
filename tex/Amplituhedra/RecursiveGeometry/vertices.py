"""Membership at external two-planes for every recursive boundary pair."""
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations

from descent import (A, check_group, children, key, normalized, orientations,
                     pairs, rays, tiles)


def vertices(state):
    """Bases of the source matroids, as unordered pairs of labels."""
    return frozenset(tuple(sorted((i, j)))
                     for c, _ in state for b, e in combinations(c, 2)
                     for i in b for j in e)


def geometry(state):
    """For a repeated vertex set, compare the actual hulls in Section 4."""
    k, = {key(c) for c, _ in state}
    assert not k[0] and len(k[1]) == 1
    f, = k[1]
    assert 1 <= len(f) <= 3
    check_group(k, dict(state))
    gap = set()
    used = set()
    for c, _ in state:
        start, simplex = rays(c, f)
        assert len(set(simplex)) == len(simplex) == 5
        gap.add(start)
        used.update(simplex)
    cut, = gap
    return f, cut, frozenset(used)


def example(root, path):
    """Follow a flag of single incidence conditions, with one-based labels."""
    state = root
    for dim, labels in enumerate(path):
        f = tuple(i-1 for i in labels)
        state = normalized(children(dict(state), 8-dim)[(), (f,)])
    return vertices(state)


def main():
    signs = dict(zip(A, orientations()))
    root = normalized({c: signs[c] for c in tiles()})
    states = {root}
    groups = defaultdict(set)
    dimension = {}
    facets = {}
    print('Dimension, signed sums up to reversal, real regions, varieties')
    for dim in range(8, -1, -1):
        nxt = set()
        varieties = defaultdict(set)
        reports = set()
        for state in states:
            k, = {key(c) for c, _ in state}
            v = vertices(state)
            varieties[k].add(v)
            assert v and dimension.setdefault(v, dim) == dim
            groups[v].add(state)
            reports.add(v)
            if dim:
                terms = children(dict(state), dim)
                lower = {normalized(g) for g in terms.values()}
                nxt.update(lower)
                faces = frozenset(map(vertices, lower))
                assert len(faces) == len(terms)
                assert all(w < v for w in faces)
                assert frozenset.union(*faces) == v
            else:
                assert len(v) == 1
                faces = frozenset()
            assert facets.setdefault(v, faces) == faces
        print(dim, len(states), len(reports), len(varieties))
        repeated = {k: len(r) for k, r in varieties.items() if len(r) > 1}
        if dim in (4, 5):
            size = dim - 3
            expected = {((), (tuple(sorted((i+j) % 8 for j in range(size))),)):
                        20 if dim == 4 else 9 for i in range(8)}
            assert repeated == expected
        else:
            assert not repeated
        states = nxt

    for group in groups.values():
        if len(group) > 1:
            assert len({geometry(st) for st in group}) == 1
    print('Proper regions:', len(groups)-1)
    print('Representations per region including the root:',
          sorted(Counter(map(len, groups.values())).items()))
    assert {v for v in groups if len(v) == 1} == {frozenset([p]) for p in pairs}
    for p in pairs:
        # Omitting p identifies an edge with its opposite endpoint.
        assert any(dimension[v] == 1 and p in v and len(v) == 2
                   and v - {p} in groups for v in groups)
    print('All 28 individual tests are necessary.')

    @cache
    def below(v):
        return frozenset.union(frozenset([v]), *(below(w) for w in facets[v]))

    assert below(vertices(root)) == groups.keys()
    misses = sum(w < v and w not in below(v) for v in groups for w in groups)
    print('Strict inclusions without recursive descent:', misses)
    large = example(root, [(1, 2, 3, 8), (1, 2, 8), (1, 8), (1,)])
    small = example(root, [(1, 6, 7, 8), (1, 7, 8), (1, 7), (1,)])
    for v, n in [(large, 7), (small, 6)]:
        assert v == frozenset((0, i) for i in range(1, n+1))
        assert dimension[v] == 4
    assert small < large and small not in below(large)
    print('The two flags at label 1 give seven and six vertices.')


if __name__ == '__main__':
    main()
