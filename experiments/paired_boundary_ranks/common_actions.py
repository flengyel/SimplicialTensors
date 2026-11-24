"""Verify the two common automorphism groups for the order-five Latin square graphs.

Python 3, no dependencies. Cell (r,c) has label 5*r+c. A transport maps a
Paley vertex number to a vertex number in the noncyclic square. Every maximum
clique is a coordinate line, and the disjointness classes of these fifteen
lines recover the three coordinate families. Thus exhaustive permutation of
coordinates and labels gives the entire graph automorphism group.
"""
from itertools import permutations
from math import gcd, lcm


CYCLIC = tuple(tuple((r+c)%5 for c in range(5)) for r in range(5))
OTHER = tuple(tuple(map(int,row)) for row in ("01234","14320","23401","30142","42013"))
TRANSPORT = (7,10,3,24,16,14,13,11,21,1,22,12,6,8,23,2,4,9,5,17,18,20,0,15,19)
IDENTITY = tuple(range(25))


def compose(g,h):
    return tuple(g[v] for v in h)


def inverse(g):
    return tuple(g.index(v) for v in range(len(g)))


def element_order(g):
    remaining = set(range(len(g)))
    order = 1
    while remaining:
        start = next(iter(remaining))
        v = start
        length = 0
        while v in remaining:
            remaining.remove(v)
            length += 1
            v = g[v]
        order = lcm(order, length)
    return order


def affine(matrix, translation=(0,0)):
    (a,b),(c,d) = matrix
    u,v = translation
    return tuple(5*((a*r+b*s+u)%5)+(c*r+d*s+v)%5
                 for r in range(5) for s in range(5))


def generate(*generators):
    subgroup = {IDENTITY}
    pending = [IDENTITY]
    while pending:
        h = pending.pop()
        for generator in generators:
            g = compose(generator,h)
            if g not in subgroup:
                subgroup.add(g)
                pending.append(g)
    return subgroup


def automorphisms(square):
    letters = tuple(permutations(range(5)))
    triples = [(r,c,square[r][c]) for r in range(5) for c in range(5)]
    group = set()
    for i,j,k in permutations(range(3)):
        source = [[None]*5 for _ in range(5)]
        for triple in triples:
            source[triple[i]][triple[j]] = triple[k]
        for rows in letters:
            for columns in letters:
                symbols = [None]*5
                for c in range(5):
                    symbols[source[0][c]] = square[rows[0]][columns[c]]
                if all(symbols[source[r][c]] == square[rows[r]][columns[c]]
                       for r in range(1,5) for c in range(5)):
                    group.add(tuple(5*rows[x[i]]+columns[x[j]] for x in triples))
    return group


def verify():
    paley, other = map(automorphisms, (CYCLIC,OTHER))
    h = generate(affine(((0,3),(3,0)),(0,4)))
    assert len(paley) == 600 and len(other) == 72
    assert h == paley & other and len(h) == 4

    s = affine(((-1,-1),(0,1)))
    t = affine(((-1,0),(1,1)))
    dihedral = generate(s,t)
    inverse_transport = inverse(TRANSPORT)
    transported = {compose(inverse_transport,compose(g,TRANSPORT)) for g in other}
    assert len(dihedral) == 12 and dihedral == paley & transported
    assert element_order(s) == element_order(t) == 2 and element_order(compose(s,t)) == 6
    # A common subgroup must divide 24 and fix a vertex. A common group larger
    # than twelve would be the full 24-element stabilizer in the Paley graph.
    stabilizer = {g for g in paley if g[0] == 0}
    assert gcd(len(paley),len(other)) == len(stabilizer) == 24
    assert all(g[7] == 7 for g in other)
    assert 12 in {element_order(g) for g in stabilizer}
    assert {element_order(g) for g in other} == {1,2,3,4,6}
    print("Shared cell labels: common group C4.")
    print("Transported labels: common group D12. No identification permits a larger group.")


if __name__ == "__main__":
    verify()
