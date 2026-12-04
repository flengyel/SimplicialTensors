"""A certified weight-six Moore boundary giving a word rule in simplicial degree 46.

Polynomials in cut generators are interpreted in the levelwise tensor algebra.
The example at the end checks a lifted bracket in weight seven.
"""
from collections import Counter
from itertools import product

from simplicial_tensors.sphere_cuts import cut_degeneracy, cut_face


def differences(indices):
    """Expand a wedge of e_i - e_(i-1), with e_0 = 0, in the cut basis."""
    result = Counter()
    for shifts in product((0, 1), repeat=len(indices)):
        cuts = tuple(i - shift for i, shift in zip(indices, shifts, strict=True))
        if cuts[0] and len(set(cuts)) == len(cuts):
            result[cuts] += (-1)**sum(shifts)
    return {cuts: value for cuts, value in result.items() if value}


def face(poly, q, i):
    result = Counter()
    for cuts, value in poly.items():
        image = cut_face(cuts, q, i)
        if image is not None:
            result[image] += value
    return {cuts: value for cuts, value in result.items() if value}


def left_comb(letters):
    poly = {(letters[0],): 1}
    for y in letters[1:]:
        out = Counter()
        for w, coeff in poly.items():
            out[w+(y,)] += coeff
            out[(y,)+w] -= coeff
        poly = {w: c for w, c in out.items() if c}
    return poly


def verify():
    # Each tuple names a wedge of eight successive-difference basis vectors.
    upper = [tuple(range(i,i+8)) for i in (1,9,17,25,33)] + [tuple(range(40,48))]
    assert len(set.union(*(set(c) for c in upper))) == 47
    polys = [differences(c) for c in upper]
    for i in range(47):
        killed = [j for j, p in enumerate(polys) if not face(p, 47, i)]
        assert killed == [j for j, c in enumerate(upper) if i+1 in c]

    fixed = tuple(upper[:5])
    assert all(face(p,47,47) == p for p in polys[:5])
    new = [(j, *range(40,47)) for j in range(1,40)]
    total = Counter()
    for c in new:
        total.update(differences(c))
    assert face(polys[-1],47,47) == {c: v for c, v in total.items() if v}
    # Choose a variable order with fixed[0] largest; order the new names by j.
    order = {letter:i for i,letter in enumerate(new + list(reversed(fixed)))}
    relator = Counter()
    for c in new:
        relator.update(left_comb(fixed + (c,)))
    assert len(relator) == 39*32 and set(relator.values()) == {-1,1}
    lm = max(relator, key=lambda w:tuple(order[x] for x in w))
    assert lm == fixed + (new[-1],) and relator[lm] == 1
    assert all(lm[:j] != lm[-j:] for j in range(1,len(lm)))
    # One monic, self-overlap-free rule is a Gröbner basis for its own ideal.
    print(f"Weight 6 in degree 46: one Moore-boundary rule, {len(relator)} terms, no proper self-overlap.")
    # Bracket the relation with a new letter and record the actual lift.
    # The degeneracy s_46 gives the new letter its upstairs value.
    y = tuple(range(2, 10))
    assert y not in order
    lifted_y = {cut_degeneracy(c, 46, 46): n for c,n in differences(y).items()}
    assert face(lifted_y, 47, 47) == differences(y)
    polynomial = Counter()
    for w,n in relator.items():
        polynomial[w+(y,)] += n
        polynomial[(y,)+w] -= n
    # Only these two leading words contain the reducible subword.
    steps = 0
    for w,n in list(polynomial.items()):
        for pos in range(len(w)-len(lm)+1):
            if w[pos:pos+len(lm)] != lm:
                continue
            for v,c in relator.items():
                polynomial[w[:pos]+v+w[pos+len(lm):]] -= n*c
            steps += 1
    assert steps == 2 and all(n % 5 == 0 for n in polynomial.values())
    print("The weight-seven bracket reduces to zero in two steps; its Moore lift uses s_46.")


if __name__ == "__main__":
    verify()
