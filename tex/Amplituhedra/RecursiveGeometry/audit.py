"""Reconstruct the source facets independently and check source boundary squared."""
from collections import Counter
from functools import cache
import descent


def parity(sequence):
    return (-1)**sum(x > y for i, x in enumerate(sequence) for y in sequence[i+1:])


@cache
def direct(c):
    # Parent coordinates are all scales then all directions. Compare their
    # wedge with child coordinates followed by the normal. Orbit dimension 4.
    s = sorted(descent.support(c))
    n = len(s)
    indexes = list(range(n+len(c)))
    out = {}
    for i in s:
        block = next(t for t in c if i in t)
        if len(block) < 2:
            continue
        image = [tuple(j for j in t if j != i) for t in c]
        child = tuple(sorted(image))
        order = [s.index(j) for j in s if j != i]
        order += [n+image.index(t) for t in child] + [s.index(i)]
        out[child] = parity(order)
    if len(c) > 2:
        for j, a in enumerate(c):
            k = (j+1) % len(c)
            b = c[k]
            # Use u_k-u_j as the normal, retaining u_j even at the cut.
            merged = tuple(sorted(a+b))
            image = {t:n+h for h,t in enumerate(c) if t != a and t != b}
            image[merged] = n+j
            child = tuple(sorted(image))
            order = indexes[:n] + [image[t] for t in child] + [n+k]
            out[child] = parity(order)
    return out


def run():
    seen = set(descent.tiles())
    todo = list(seen)
    while todo:
        c = todo.pop()
        dim = len(descent.support(c)) + len(c) - 4
        if not dim:
            assert not direct(c)
            continue
        expected = {p:(-1)**(dim-1)*a for p,a in descent.boundary(c) if len(p) >= 2}
        assert direct(c) == expected
        twice = Counter()
        for p,a in direct(c).items():
            if p not in seen:
                seen.add(p)
                todo.append(p)
            for q,b in direct(p).items():
                twice[q] += a*b
        assert not any(twice.values())
    print('Source cells:',len(seen))
    print('Oriented incidences:',sum(len(direct(c)) for c in seen))
    print('All signs agree. The second boundary vanishes before projection.')


if __name__ == '__main__':
    run()
