"""Check the extra edge tests against actual one-dimensional descendants."""
from functools import cache
from itertools import combinations

from boundaries import dimension, facets, profile


def run(n):
    def vertices(state):
        return frozenset.union(*profile(state, n))

    @cache
    def edges(state):
        if dimension(state) == 1:
            return frozenset([vertices(state)])
        return frozenset.union(*(edges(c) for c in facets(state, n)))

    def check(state, f, lists):
        for i in f:
            complement = sorted(set(range(1, n+1))-set(f))
            adjacency = {v: {v} for v in complement}
            for j, k in combinations(complement, 2):
                endpoints = frozenset(tuple(sorted((i, a))) for a in (j, k))
                incident = endpoints in edges(state)
                assert incident == any(j in block and k in block for block in lists)
                if incident:
                    adjacency[j].add(k)
                    adjacency[k].add(j)
            # In the two-clique case exclusive vertices see exactly their clique.
            sets = {frozenset(value) for value in adjacency.values()}
            minimal = {a for a in sets if not any(b < a for b in sets)}
            assert minimal == set(map(frozenset, lists))

    states = {('root',)}
    tests = set()
    for dim in range(8, 3, -1):
        nxt = set()
        for state in states:
            if dim in (4, 5) and state[0] == 'bundle':
                _, f, lists = state
                adjacent = len(f) == 1 or (f[-1]-f[0]) in (1, n-1)
                if adjacent and set(f).union(*lists) == set(range(1, n+1)):
                    check(state, f, lists)
                    tests.add(profile(state, n))
            nxt.update(facets(state, n))
        states = nxt
    assert len(tests) == n*((n-7) + 3*(n-8))
    print(n, 'labels,', len(tests), 'regions with ambiguous vertex sets verified.')


if __name__ == '__main__':
    for labels in (9, 10, 11):
        run(labels)
