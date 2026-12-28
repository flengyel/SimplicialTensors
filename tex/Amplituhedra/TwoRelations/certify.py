"""Integer sign certificates for every positive external matrix."""
from pathlib import Path
from itertools import combinations, product
from functools import lru_cache
from forms import orientations, witness, tiles, label
from verify import A, pairs, sign, plan, relations, add
from collections import defaultdict


@lru_cache(None)
def bracket(I):
    if len(set(I)) != 4:
        return []
    ans = []
    # choose two bottom-row columns i,j
    for i, j in combinations(sorted(I), 2):
        k, l = sorted(set(I)-{i, j})
        s = sign(I)*sign([k, l, i, j])*(-1)**(k+l)
        ans.extend([((i, j), (h,), s) for h in range(k, l)])
    return ans


@lru_cache(None)
def polynomial(C, pair):
    """Expand D_ij as products of bottom minors and gap monomials."""
    L, T, E, out, good = plan(C)
    terms = [(L, (), 1)]
    for i, j in E:
        terms = [(K+(m,), Q+(L+T+(n,),), s*h)
               for K, Q, s in terms for m, n, h in [(j, i, 1), (i, j, -1)]]
    P = defaultdict(int)
    for K, Q, s in terms:
        for parts in product(*(bracket(B) for B in Q+(K+pair,))):
            a = ()
            b = ()
            h = s
            for u, v, z in parts:
                a += (u,)
                b += v
                h *= z
            P[tuple(sorted(a)), tuple(sorted(b))] += h
    R = defaultdict(list)
    for (a, b), h in P.items():
        if h:
            R[a].append((b, h))
    return R


def direction(P, e, p):
    """Return a sign only if the leading coefficient has unmixed signs."""
    vals = defaultdict(list)
    for mon, terms in P.items():
        d = 0
        w = 1
        for ij in mon:
            d += e[ij[0]]+e[ij[1]]
            w *= p[ij]
        if w:
            vals[d].append((w, terms))
    for d in sorted(vals, reverse=True):
        a = defaultdict(int)
        for w, terms in vals[d]:
            for b, h in terms:
                a[b] += w*h
        s = {1 if v > 0 else -1 for v in a.values() if v}
        if len(s) == 1:
            return s.pop()
        if s:
            return 0
    return 0


def verdict(C, e, p):
    S = set()
    for ij in plan(C)[-1]:
        S.add(direction(polynomial(C, ij), e, p))
        if 1 in S and -1 in S:
            return 0
    assert 0 not in S and len(S) == 1
    return 1


def reduce_relations():
    piv = {}
    keep = []
    for r in relations():
        q = r[-2:]+r[:-2]
        for j in (0, 1):
            if q[j]:
                if j not in piv:
                    assert abs(q[j]) == 1
                    piv[j] = [x*q[j] for x in q]
                    break
                q = [x-q[j]*y for x, y in zip(q, piv[j])]
        else:
            keep.append(q[2:])
    assert len(piv) == 2 and len(keep) == 110
    return keep


def main():
    if not __debug__:
        raise RuntimeError("Run without -O. Assertions are part of the proof.")
    eps = orientations()
    cert = Path(__file__).parent
    known = (cert/"matrix.txt").read_text().splitlines()
    data = [" ".join(map(label, A))]
    R = [[x*y for x, y in zip(r, eps)] for r in reduce_relations()]
    data.extend(" ".join(map(str, r)) for r in R)
    bases = {}
    for r in R:
        add(bases, r)
    assert len(bases) == 73
    print('Boundary rows after elimination, rank mod 1009:', len(bases), flush=True)
    T = tiles()
    bases = {}
    probes = Path(__file__).with_name('probes.txt').read_text().splitlines()
    assert len(probes) == len(set(probes)) == 103
    assert len({int(line.split()[0]) for line in probes}) == 79
    for line in probes:
        j, *e = map(int, line.split())
        assert 0 <= j < len(A) and len(e) == 8 and min(e) >= 0
        M = witness(A[j])
        p = {ij:int(M[:, list(ij)].det()) for ij in pairs}
        row = [verdict(C, e, p) for C in A]
        data.append("".join(map(str, row)))
        assert row[j] == 1 and sum(row[A.index(c)] for c in T) == 1
        assert all(sum(a*b for a, b in zip(row, r)) == 0 for r in R)
        assert add(bases, row)
    assert len(bases) == 103
    assert data == known
    print('Membership rank mod 1009:', len(bases))
    print('Integer orthogonality and BCFW coverage on 103 probes verified.')


if __name__ == '__main__':
    main()
