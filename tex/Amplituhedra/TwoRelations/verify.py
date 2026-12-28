"""Rank two, eight labels. Use Python 3.10+ with SymPy, without -O."""
from itertools import combinations
from functools import lru_cache

N = tuple(range(8))
pairs = tuple(combinations(N, 2))


def cycle(S):
    return tuple(zip(S, S[1:]+S[:1]))


def cell(L, E):
    """Sorted cyclic parallel classes. E contains sources of merged edges."""
    S = tuple(i for i in N if i not in L)
    P = [{i} for i in S]
    for i, j in cycle(S):
        if i in E:
            T = next(t for t in P if i in t)
            U = next(t for t in P if j in t)
            T.update(U)
            P.remove(U)
    return tuple(sorted(tuple(sorted(t)) for t in P))


def cells(dim):
    for z in range((12-dim)//2+1):
        for L in combinations(N, z):
            for E in combinations([i for i in N if i not in L], 12-dim-2*z):
                yield cell(L, E)


def kind(C):
    return ''.join(map(str, sorted(map(len, C), reverse=True)))


def sign(s):
    return (-1)**sum(x > y for x, y in combinations(s, 2))


def boundary(C):
    S = sorted(i for t in C for i in t)
    for k, i in enumerate(S):
        if (i,) not in C:
            P = [tuple(j for j in t if i != j) for t in C]
            yield tuple(sorted(P)), (-1)**k*sign(P)
    for i, j in cycle(list(range(len(C)))):
        # if first and last form the two sides of a wraparound block,
        # the order starting with the block of label min(S) stays cyclic.
        a, b = sorted([i, j])
        P = list(C)
        P[a] = tuple(sorted(P[a]+P.pop(b)))
        yield tuple(P), (-1)**(len(S)+b)*(1 if i < j else -1)


def det3(a, b, c):
    x, y, z = a
    u, v, w = b
    r, s, t = c
    return x*(v*t-w*s)+y*(w*r-u*t)+z*(u*s-v*r)


def cov(a, b, c):
    return (det3(a[1:], b[1:], c[1:]), -det3(a[:1]+a[2:], b[:1]+b[2:], c[:1]+c[2:]),
            det3(a[:2]+a[3:], b[:2]+b[3:], c[:2]+c[3:]), -det3(a[:3], b[:3], c[:3]))


def dot(a, b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3]


@lru_cache(None)
def plan(C):
    """Loops, largest block, remaining path edges, gauge label, test pairs."""
    S = sorted(i for t in C for i in t)
    L = tuple(i for i in N if i not in S)
    T = max(C, key=len)
    assert len(T)+len(L) == 3
    E = [(i, j) for t in C if t != T for i, j in zip(t, t[1:])]
    out = next(i for i in S if i not in T)
    good = [(i, j) for i, j in combinations(S, 2) if not any(i in t and j in t for t in C)]
    return L, T, E, out, good


def inverse(C, V):
    """Two rows of the lift in the preimage four-plane, before normalization."""
    L, T, E, out, good = plan(C)
    a = cov(*(V[i] for i in L+T))
    x = [dot(a, v) for v in V]
    normals = [V[i] for i in L]+[tuple(x[i]*r-x[j]*s for r, s in zip(V[j], V[i])) for i, j in E]
    b = cov(V[out], *normals)
    y = [dot(b, v) for v in V]
    return x, y


def inside(C, V):
    x, y = inverse(C, V)
    signs = {x[i]*y[j] > x[j]*y[i] for i, j in plan(C)[-1] if x[i]*y[j] != x[j]*y[i]}
    if len(signs) == 2:
        return 0
    assert len(signs) == 1 and all(x[i]*y[j] != x[j]*y[i] for i, j in plan(C)[-1])
    return 1


A = [C for C in cells(8) if kind(C) in ('111111', '22111', '3311', '3221')]
D = [C for C in cells(8) if kind(C) == '2222']
F = list(cells(9))


def relations():
    rows = [dict(boundary(c)) for c in F]
    return [[r.get(T, 0) for T in A+D] for r in rows]


def add(piv, row, p=1009):
    """Incremental elimination over the prime field. Return whether rank grew."""
    for j in range(len(row)):
        x = row[j]
        if x:
            if j not in piv:
                h = pow(x, -1, p)
                piv[j] = [h*y%p for y in row]
                return True
            row = [(y-x*z)%p for y, z in zip(row, piv[j])]
    return False
