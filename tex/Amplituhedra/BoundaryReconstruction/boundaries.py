"""Enumerate real boundary pairs by the geometric rules of the paper."""
from collections import Counter, defaultdict
from itertools import combinations

if not __debug__:
    raise RuntimeError("Enable assertions.")


def pattern(blocks):
    return tuple(sorted(tuple(sorted(b)) for b in blocks))


def cell(blocks):
    return 'cell', pattern(blocks)


def bundle(f, lists):
    return 'bundle', tuple(sorted(f)), pattern(lists)


def size(c):
    return sum(map(len, c))


def dimension(state):
    if state[0] == 'root':
        return 8
    if state[0] == 'bundle':
        return 3 + len(state[1])
    return size(state[1]) + len(state[1]) - 4


def parts(state, n):
    if state[0] == 'root':
        yield pattern([[i] for i in range(1, n+1)])
    elif state[0] == 'cell':
        yield state[1]
    else:
        _, f, lists = state
        for outside in lists:
            yield pattern([[i] for i in f] + [outside])


def graph(c):
    return frozenset(tuple(sorted((i, j))) for a, b in combinations(c, 2)
                     for i in a for j in b)


def profile(state, n):
    return frozenset(graph(c) for c in parts(state, n))


def variety(state, n):
    if state[0] == 'cell':
        c = state[1]
        if size(c) < 6:
            return graph(c)
        support = set().union(*c)
        conditions = [support.difference(b) for b in c if size(c)-len(b) <= 4]
    else:
        conditions = [state[1]] if state[0] == 'bundle' else []
    return frozenset(p for p in combinations(range(1, n+1), 2)
                     if all(set(p).intersection(f) for f in conditions))


def first(n):
    edges = [{i, i % n + 1} for i in range(1, n+1)]
    for a, b in combinations(edges, 2):
        if a & b:
            continue
        f = sorted(a | b)
        gaps = []
        for i, j in zip(f, f[1:] + [f[0]+n]):
            if j-i >= 3:
                gaps.append([k % n + 1 for k in range(i, j-1)])
        if gaps:
            yield bundle(f, gaps)


def cut(f, outside, n):
    a = min(f, key=lambda i: (i-outside[0]) % n)
    order = sorted(f, key=lambda i: (i-a) % n)
    tail = sorted(outside, key=lambda i: (i-a) % n)
    assert (order[-1]-a) % n < (tail[0]-a) % n
    return order, tail


def horizontal(order, tail):
    t = len(order)
    rays = range(t-1+len(tail))
    for face in combinations(rays, 4):
        sides = {sum(j > i for j in face) % 2 for i in rays if i not in face}
        if len(sides) != 1:
            continue
        cuts = [0] + [j+1 for j in face if j < t-1] + [t]
        blocks = [order[i:j] for i, j in zip(cuts, cuts[1:])]
        blocks.append([tail[j-t+1] for j in face if j >= t-1])
        assert size(blocks) <= 6 or sorted(map(len, blocks)) in (
            [4, 4], [3, 4], [1, 3, 3])
        yield cell(blocks)


def facets(state, n):
    if state[0] == 'root':
        yield from first(n)
    elif state[0] == 'bundle':
        _, f, lists = state
        walls = defaultdict(list)
        for outside in lists:
            order, tail = cut(f, outside, n)
            yield from horizontal(order, tail)
            if len(f) > 1:
                for i in order:
                    new = tail + [i] if i in (order[0], order[-1]) else tail
                    if len(new) >= 7-len(f):
                        walls[i].append(new)
        for i, new in walls.items():
            yield bundle(set(f)-{i}, new)
    else:
        c = state[1]
        for b in c:
            if len(b) > 1:
                for i in b:
                    yield cell([set(a)-{i} for a in c])
        if len(c) > 2:
            for a, b in zip(c, c[1:]+c[:1]):
                merged = [e for e in c if e not in (a, b)] + [a+b]
                if sorted(map(len, merged)) != [1, 6]:
                    yield cell(merged)


def run(n):
    levels = {('root',)}
    seen = {}
    lower = {}
    totals = Counter()
    collisions = {}
    print('n =', n)
    print('dim  varieties  regions  vertex sets  largest multiplicity')
    for dim in range(8, -1, -1):
        nxt = set()
        multiplicity = defaultdict(set)
        varieties = set()
        for state in levels:
            assert dimension(state) == dim
            p = profile(state, n)
            assert len(p) in (1, 2)
            for blocks in parts(state, n):
                # Reconstruct each supported pattern from its own vertex graph.
                edges = graph(blocks)
                support = set().union(*edges)
                classes = {tuple(sorted(j for j in support
                                        if (min(i, j), max(i, j)) not in edges))
                           for i in support}
                assert tuple(sorted(classes)) == blocks
            v = frozenset.union(*p)
            k = variety(state, n)
            assert seen.setdefault(p, (dim, k)) == (dim, k)
            varieties.add(k)
            multiplicity[v].add(p)
            assert collisions.setdefault(v, dim) == dim
            children = list(facets(state, n))
            assert len({variety(c, n) for c in children}) == len(children)
            q = frozenset(profile(c, n) for c in children)
            assert lower.setdefault(p, q) == q
            assert bool(q) == bool(dim)
            if q:
                assert frozenset.union(*(frozenset.union(*r) for r in q)) == v
            nxt.update(children)
        ambiguous = {v: len(r) for v, r in multiplicity.items() if len(r) > 1}
        expected = {}
        if n >= 9 and dim in (4, 5):
            for i in range(1, n+1):
                center = {i} if dim == 4 else {i, i % n + 1}
                mask = frozenset(p for p in combinations(range(1, n+1), 2)
                                 if center.intersection(p))
                expected[mask] = 3*(n-8) if dim == 4 else n-7
        assert ambiguous == expected
        count = sum(map(len, multiplicity.values()))
        print(f'{dim:3} {len(varieties):10} {count:8} {len(multiplicity):12}',
              f'{max(map(len, multiplicity.values())):21}')
        if dim:
            levels = nxt
        if dim < 8:
            totals.update(varieties=len(varieties), regions=count,
                          sets=len(multiplicity))
    print('Proper totals:', dict(totals))
    assert len(levels) == n*(n-1)//2
    if n <= 8:
        assert totals['sets'] == totals['regions']
    if n == 8:
        assert totals == dict(varieties=2636, regions=2852, sets=2852)
    if n >= 9:
        def follow(path):
            state = ('root',)
            for f in path:
                state, = [c for c in facets(state, n)
                          if c[0] == 'bundle' and c[1] == f]
            return state
        a = follow([(1, 2, 3, 4), (1, 2, 3), (1, 2)])
        b = follow([(1, 2, 5, 6), (1, 2, 6), (1, 2)])
        assert a == bundle((1, 2), [range(3, n+1)])
        assert b == bundle((1, 2), [range(3, 7), range(6, n+1)])
        assert profile(a, n) != profile(b, n)
        assert frozenset.union(*profile(a, n)) == frozenset.union(*profile(b, n))
        print('The two flags have', 2*n-3, 'common vertices.')


if __name__ == '__main__':
    for labels in range(6, 11):
        run(labels)
