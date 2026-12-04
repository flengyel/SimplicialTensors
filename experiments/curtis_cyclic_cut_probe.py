"""Check Connes' B on linearized sphere cuts and test a one-cut Lie quotient.

Run with PYTHONPATH=src. Calculations use the field of five elements.
"""
from collections import Counter
from functools import cache
from itertools import combinations, product
from math import prod

import numpy as np

from simplicial_tensors.cyclic_tensor_ops import cyclic
from simplicial_tensors.sphere_cuts import cut_degeneracy, cut_word_face


def combine(terms):
    out = Counter()
    for scalar, chain in terms:
        for word, coeff in chain.items():
            out[word] += scalar * coeff
    return {word: coeff % 5 for word, coeff in out.items() if coeff % 5}


def linear(chain, on_word):
    return combine((coeff, on_word(word)) for word, coeff in chain.items())


@cache
def rotate_letter(cuts, degree, turns):
    # One cut c represents the step function 1_{v >= c} modulo constants.
    # Its successive differences are its coordinates in this basis. Take an
    # exterior power for several cuts: repeated indices vanish, swaps negate.
    vertices = np.arange(degree + 1)
    columns = []
    for cut in cuts:
        values = (vertices >= cut).astype(int)
        for _ in range(turns):
            values = cyclic(values)
        columns.append([(i + 1, int(x)) for i, x in enumerate(np.diff(values)) if x])
    out = Counter()
    for term in product(*columns):
        indices = [i for i, _ in term]
        if len(set(indices)) < len(indices):
            continue
        inversions = sum(i > j for pos, i in enumerate(indices) for j in indices[pos + 1:])
        out[tuple(sorted(indices))] += (-1) ** inversions * prod(c for _, c in term)
    return {name: c for name, c in out.items() if c}


@cache
def rotate_word(word, degree, turns):
    result = {}
    factors = [rotate_letter(cuts, degree, turns).items() for cuts in word]
    for term in product(*factors):
        image = tuple(cuts for cuts, _ in term)
        result[image] = prod(c for _, c in term)
    return result


def rotate(chain, degree, turns=1):
    return linear(chain, lambda w: rotate_word(w, degree, turns % (degree + 1)))


def normalize(chain, degree):
    return {w: c for w, c in chain.items() if len(set().union(*w)) == degree}


def boundary(chain, degree):
    if degree == 0:
        return {}

    def faces(word):
        terms = []
        for i in range(degree + 1):
            image = cut_word_face(word, degree, i)
            if image is not None:
                terms.append(((-1) ** i, {image: 1}))
        return combine(terms)

    return linear(chain, faces)


def connes_b(chain, degree):
    """Apply (1 - lambda) tau s_n N. Normalize only after applying the operator."""
    norm_sum = combine(((-1) ** (degree * j), rotate(chain, degree, j))
                       for j in range(degree + 1))
    lifted = {tuple(cut_degeneracy(cuts, degree, degree) for cuts in w): c
              for w, c in norm_sum.items()}
    extra = rotate(lifted, degree + 1)
    return combine(((1, extra), ((-1) ** degree, rotate(extra, degree + 1))))


def left_comb(word):
    chain = {word[:1]: 1}
    for c in word[1:]:
        chain = combine(((1, {w + (c,): k for w, k in chain.items()}),
                         (-1, {(c,) + w: k for w, k in chain.items()})))
    return chain


def insert_vector(basis, vec):
    """Insert a sparse column into an echelon basis over F_5; return rank gain."""
    while vec:
        leading = max(vec)
        if leading not in basis:
            basis[leading] = combine(((pow(vec[leading], -1, 5), vec),))
            return True
        vec = combine(((1, vec), (-vec[leading], basis[leading])))
    return False


def multiple_cut_lifts(weight, degree):
    """Select independent multiple-cut combs; move their first final-cut leaf."""
    alphabet = tuple((c,) for c in range(1, degree + 1))
    basis = {}
    lifts = []
    for w in product(alphabet, repeat=weight):
        if len(set(w)) != degree or w.count((degree,)) < 2:
            continue
        if insert_vector(basis, left_comb(w)):
            i = w.index((degree,))
            lifts.append(left_comb(w[:i] + ((degree + 1,),) + w[i + 1:]))
    return lifts


def verify_mixed_identities():
    tested = 0
    for n, r, weight in ((1, 1, 3), (2, 1, 3), (3, 1, 3), (3, 2, 2), (4, 2, 2)):
        alphabet = tuple(combinations(range(1, n + 1), r))
        for w in product(alphabet, repeat=weight):
            x = {w: 1}
            upper = connes_b(x, n)
            assert rotate(rotate(x, n), n, n) == x
            assert not combine(((1, boundary(upper, n + 1)),
                                (1, connes_b(boundary(x, n), n - 1))))
            assert not connes_b(upper, n + 1)
            if not normalize(x, n):
                assert not normalize(upper, n + 1)
            tested += 1
    assert tested == 81


def verify_quotient_obstruction():
    # K_3 is spanned by shifts of multiple-cut combs in degree 2 and
    # boundaries of shifts of multiple-cut combs in degree 3.
    upper = left_comb(((1,), (3,), (1,), (2,)))
    shifts = multiple_cut_lifts(4, 2)
    assert upper in shifts
    killed = normalize(boundary(upper, 3), 2)
    output = normalize(connes_b(killed, 2), 3)
    relations = shifts + [normalize(boundary(w, 4), 3) for w in multiple_cut_lifts(4, 3)]
    basis = {}
    probe = ((1,), (1,), (2,), (3,))
    for relation in relations:
        assert probe not in relation
        insert_vector(basis, relation)
    assert len(basis) == 5 and output[probe] == 3
    assert insert_vector(basis, output)


def cyclic_dimensions(weight, max_degree):
    # Ordinary cyclic total chains are the direct sums of the degree n-2j
    # normalized chains. The mixed differential sends a column to itself
    # via b and, for j > 0, to the preceding column via B.
    chains = {}
    for q in range(1, weight + 1):
        alphabet = tuple((c,) for c in range(1, q + 1))
        basis = {}
        for w in product(alphabet, repeat=weight):
            if len(set(w)) == q:
                insert_vector(basis, left_comb(w))
        chains[q] = basis.values()
    dimensions, ranks = [], []
    for n in range(max_degree + 2):
        basis = {}
        size = 0
        for j in range(1 + n // 2):
            q = n - 2 * j
            for x in chains.get(q, ()):
                size += 1
                dx = {(j, w): c for w, c in normalize(boundary(x, q), q - 1).items()}
                if j:
                    dx.update({(j - 1, w): c for w, c in normalize(connes_b(x, q), q + 1).items()})
                insert_vector(basis, dx)
        ranks.append(len(basis))
        dimensions.append(size)
    return [dimensions[n] - ranks[n] - ranks[n + 1] for n in range(max_degree + 1)]


if __name__ == "__main__":
    verify_mixed_identities()
    print("81 tensors pass the mixed-complex and degeneracy checks.")
    verify_quotient_obstruction()
    print("The 1123 coefficient of B(x) is 3; it vanishes on the discarded subspace.")
    for weight in range(1, 6):
        actual = cyclic_dimensions(weight, 8)
        if weight in (1, 2):
            assert actual == [int(n >= weight and (n - weight) % 2 == 0) for n in range(9)]
        else:
            assert actual == [0] * 9
        print(f"Weight {weight} on the circle: cyclic homology dimensions in degrees 0-8: {actual}")
