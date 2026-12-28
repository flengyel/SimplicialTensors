"""Signed boundary descent for the eight-label amplituhedron."""
import sys
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

if not __debug__:
    raise RuntimeError("Run without -O. Assertions are required.")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'TwoRelations'))
from forms import orientations, tiles
from verify import A, N, pairs, boundary, kind


def support(c):
    return frozenset(i for b in c for i in b)


def key(c):
    s = support(c)
    h = min(len(s), 6)
    names = tuple(sorted(tuple(sorted(s.difference(b))) for b in c
                         if len(s) - len(b) <= h - 2))
    return (tuple(sorted(s)) if h < 6 else (), names)


def mask(k):
    s, names = k
    return tuple((not s or set(pair).issubset(s))
                 and all(set(pair).intersection(f) for f in names)
                 for pair in pairs)


def children(chain, dim):
    """Add signed facets before grouping by projected variety."""
    result = Counter()
    for c, a in chain.items():
        assert len(support(c)) + len(c) == dim + 4 and abs(a) == 1
        seen = set()
        for p, sign in boundary(c):
            if len(p) < 2:
                continue
            assert p not in seen and len(support(p)) + len(p) == dim + 3
            seen.add(p)
            if len(support(p)) > 6 and len(p) + max(map(len, p)) > 7:
                continue
            result[p] += (-1)**(dim - 1) * a * sign
    groups = defaultdict(dict)
    for p, a in result.items():
        if a:
            assert abs(a) == 1
            groups[key(p)][p] = a
    assert groups
    return groups


def rays(c, f):
    # Cut immediately after the gap carrying the outside block.
    outside, = [b for b in c if not set(b).intersection(f)]
    assert support(c) == set(f).union(outside)
    start = outside[0]
    while start not in f:
        start = (start + 1) % 8
    order = [(start+j) % 8 for j in N]
    base = [j for j in order if j in f]
    gap = order[order.index(base[-1])+1:]
    assert set(outside).issubset(gap)
    ids = {i: b for b in c for i in b}
    cuts = [j for j in range(len(f)-1) if ids[base[j]] != ids[base[j+1]]]
    assert len(cuts) == len(c)-2
    return start, tuple(cuts + [len(f)-1+j for j, v in enumerate(gap) if v in outside])


def chamber(f, chain, simplices):
    """Check the simplices in a single projective orthant."""
    vertices = sorted(set().union(*simplices))
    assert 5 <= len(vertices) <= 7
    graph = defaultdict(set)
    for face in combinations(vertices, 4):
        side = {i: sum(j > i for j in face) % 2 for i in vertices if i not in face}
        above = [s for s in simplices if set(face).issubset(s)]
        if len(set(side.values())) == 1:
            assert len(above) == 1
        elif above:
            assert len(above) == 2
            a, b = above
            assert {side[i] for s in above for i in set(s)-set(face)} == {0, 1}
            graph[a].add(b)
            graph[b].add(a)
            # The two incident source facets cancel with their signs.
            c, d = simplices[a], simplices[b]
            left, right = dict(boundary(c)), dict(boundary(d))
            p, = left.keys() & right.keys()
            assert chain[c]*left[p] == -chain[d]*right[p]
            assert rays(p, f) == (rays(c, f)[0], face)
    seen = {next(iter(simplices))}
    for _ in simplices:
        seen.update(set().union(*(graph[s] for s in seen)))
    assert len(seen) == len(simplices)


def check_group(k, chain):
    s, names = k
    if len(chain) == 1:
        c, = chain
        if len(support(c)) <= 6:
            return 'embedded'
        assert kind(c) in ('331', '44', '43') and len(names) == 2
        return kind(c)
    assert not s and len(names) == 1
    f, = names
    assert 1 <= len(f) <= 4
    gaps = defaultdict(dict)
    for c in chain:
        start, simplex = rays(c, f)
        assert len(simplex) == 5 and simplex not in gaps[start]
        gaps[start][simplex] = c
    if len(gaps) > 1:
        assert len(gaps) == 2 and len(f) == 4 and len(chain) == 2
        a, b = gaps
        assert sum((i-a)%8 < (b-a)%8 for i in f) == 2
    for simplices in gaps.values():
        chamber(f, chain, simplices)
    return f'{len(chain)} cells/{len(gaps)} gap(s)'


def normalized(chain):
    first = chain[min(chain)]
    return tuple(sorted((p, a*first) for p, a in chain.items()))


def main():
    signs = dict(zip(A, orientations()))
    root = {c: signs[c] for c in tiles()}
    states = {normalized(root)}
    masks = {}
    print("Dimension, signed chains up to reversal, varieties, breakdown")
    for d in range(8, 0, -1):
        nxt = set()
        for state in sorted(states):
            groups = children(dict(state), d)
            if d == 8:
                edges = [{j, (j+1)%8} for j in N]
                physical = {tuple(sorted(i|j)) for i,j in combinations(edges, 2) if i.isdisjoint(j)}
                assert len(physical) == 20 and set(groups) == {((), (i,)) for i in physical}
            for k, chain in groups.items():
                assert masks.setdefault(mask(k), k) == k
                nxt.add(normalized(chain))
        counts = Counter()
        for state in sorted(nxt):
            chain = dict(state)
            k, = set(map(key, chain))
            counts[check_group(k, chain)] += 1
        varieties = {key(state[0][0]) for state in nxt}
        print(d-1, len(nxt), len(varieties), sorted(counts.items()))
        states = nxt
    assert len(states) == 28
    print('Distinct proper varieties:', len(masks))


if __name__ == '__main__':
    main()
