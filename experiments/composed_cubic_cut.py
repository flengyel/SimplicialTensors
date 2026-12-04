"""Compose two cubic Moore cycles at three and compute the cut count of the result."""
from collections import Counter
from functools import cache
from itertools import product
from math import comb

from cut_gaussian_boundaries import cubic_bockstein
from cut_pair_lie_benchmark import counts, full_column
from odd_cubic_cutoffs import basis, dual_values, pairing
from simplicial_tensors.sphere_cuts import cut_face
from sphere_tensor_fibers import expand

# Standard Lyndon brackets on two-cut generators. Only cut 2 is repeated.
INNER = {
    ((1, 5), (2, 3), (2, 4)): 2,
    ((1, 4), (2, 3), (2, 5)): -2,
    ((1, 3), (2, 4), (2, 5)): 2,
    ((1, 2), (2, 5), (3, 4)): 1,
    ((1, 2), (2, 4), (3, 5)): -1,
    ((1, 2), (2, 3), (4, 5)): 1,
}


def tensor_terms(brackets):
    chain = Counter()
    for word, scalar in brackets.items():
        for term, value in expand(word).items():
            chain[term] += scalar * value
    return {word: value for word, value in chain.items() if value}


def verify_faces(chain, degree):
    """Check each integral face separately, with common degeneracies retained."""
    letters = {letter for word in chain for letter in word}
    for face in range(degree + 1):
        face_of = {letter: cut_face(letter, degree, face) for letter in letters}
        image = Counter()
        for word, value in chain.items():
            target = tuple(face_of[letter] for letter in word)
            if None not in target:
                image[target] += value
        assert not any(image.values()), (degree, face)


def substitute(outer, inner):
    """Substitute the inner cycle along the three cuts prepended to the outer cycle."""
    @cache
    def image(letter):
        five_cuts = (1, 2, 3, *(i + 3 for i in letter))
        return {tuple(tuple(five_cuts[j - 1] for j in factor) for factor in word): value
                for word, value in inner.items()}

    result = Counter()
    for word, value in outer.items():
        for (a, x), (b, y), (c, z) in product(*(image(letter).items() for letter in word)):
            result[a + b + c] += value*x*y*z
    return {word: value for word, value in result.items() if value}


def main():
    _, outer = cubic_bockstein(2)
    rows = basis(2, 5)
    dual = {rows[i]: value for i, value in dual_values(2).items()}
    for col in basis(2, 6):
        assert pairing(dual, full_column(col, 6)) == 0
    assert pairing(dual, INNER) and pairing(dual, outer)
    inner = tensor_terms(INNER)
    outer = tensor_terms(outer)
    assert all(counts(word, 5) == [1, 2, 1, 1, 1] for word in inner)
    verify_faces(inner, 5)
    verify_faces(outer, 5)

    composite = substitute(outer, inner)
    verify_faces(composite, 8)
    support = Counter()
    for word in composite:
        sizes = counts(word, 8)
        assert sizes[:3] == [3, 6, 3] and sorted(sizes[3:]) == [1, 1, 1, 1, 2]
        support[sum(comb(n, 2) for n in sizes)] += 1
    assert support == {22: 16 * 24**3}
    print(f"Inner: {len(INNER)} Lyndon brackets, {len(inner)} tensor terms; "
          f"outer: {len(outer)} tensor terms. Both pair nontrivially modulo three.")
    print(f"Weight-nine composite: {len(composite):,} nonzero ordered coefficients, "
          f"all nine faces zero; cut-count distribution {dict(support)}.")
    print(f"Two common cuts add {2*comb(9, 2)} pairs: cut count 94.")


if __name__ == "__main__":
    main()
