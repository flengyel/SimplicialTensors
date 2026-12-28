"""Compare the entire eight-label boundary relation to signed descent."""
import sys
from pathlib import Path

from boundaries import dimension, facets, graph, profile, variety

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'RecursiveGeometry'))
import descent


def geometric():
    todo = [('root',)]
    seen = set()
    data = {}
    while todo:
        state = todo.pop()
        if state in seen:
            continue
        seen.add(state)
        p = frozenset.union(*profile(state, 8))
        children = list(facets(state, 8))
        q = frozenset(frozenset.union(*profile(c, 8)) for c in children)
        item = dimension(state), variety(state, 8), q
        assert data.setdefault(p, item) == item
        todo.extend(children)
    return data


def pairs_in_state(state):
    return frozenset((i+1, j+1) for c, _ in state for i, j in graph(c))


def signed():
    signs = dict(zip(descent.A, descent.orientations()))
    root = descent.normalized({c: signs[c] for c in descent.tiles()})
    states = {root}
    data = {}
    for d in range(8, -1, -1):
        nxt = set()
        for state in states:
            p = pairs_in_state(state)
            k, = {descent.key(c) for c, _ in state}
            v = frozenset((i+1, j+1) for (i, j), bit in
                          zip(descent.pairs, descent.mask(k)) if bit)
            children = descent.children(dict(state), d) if d else {}
            lower = [descent.normalized(g) for g in children.values()]
            q = frozenset(map(pairs_in_state, lower))
            item = d, v, q
            assert data.setdefault(p, item) == item
            nxt.update(lower)
        states = nxt
    return data


if __name__ == '__main__':
    result = geometric()
    assert result == signed()
    print('Pairs including the root:', len(result))
    print('Immediate incidences:', sum(len(q) for d, v, q in result.values()))
    print('Every vertex set, dimension, complex membership test and child set agrees.')
