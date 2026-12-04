"""Project known Curtis multidegrees into the one-cut quotient at five.

Run with PYTHONPATH=src from the repository root. The full projection is
1 - boundary h - h boundary. On the sectors checked here it can be evaluated
on ordered tensor words by substitution, without expanding any Lie basis.
"""
from collections import Counter
from itertools import combinations, product
from math import comb

from curtis_weight125_alternating_cuts import DEGREE, HIGH, LOW, cut_orders, marked_input
from curtis_weight125_early_orbits import first_period_orders
from curtis_weight125_outer_masks import target_coefficients
from curtis_weight125_reduced_unit import marked_reduced_word
from curtis_weight125_unit_probe import build_candidate
from simplicial_tensors.sphere_cuts import cut_degeneracy, cut_word_face, normalized_word_boundary


def occupancies(word):
    n = sum(c[0] == 1 for c in word)
    overlap = sum(c[:2] == (1, 2) for c in word)
    return n, overlap


def section(word, degree):
    """Split -d_1 by averaging a marked lift over all first-cut occurrences."""
    n, _ = occupancies(word)
    if n == 1:
        return {}
    if not n or n % 5 == 0:
        raise ValueError("The averaged section requires invertible first-cut multiplicity.")
    upper = [cut_degeneracy(c, degree, 0) for c in word]
    scalar = -pow(n, -1, 5) % 5
    result = {}
    for j, c in enumerate(word):
        if c[0] == 1:
            lifted = upper.copy()
            lifted[j] = cut_degeneracy(c, degree, 1)
            result[tuple(lifted)] = scalar
    assert len(result) == n
    return result


def reduced(chain):
    return {w: v % 5 for w, v in chain.items() if v % 5}


def check_projection(word, degree):
    n, overlap = occupancies(word)
    assert n > 1 and n % 5
    # Interior faces other than 1 preserve the population n, or kill the input.
    upper = section(word, degree)
    result = Counter({word: 1})
    short = Counter()
    for lifted, coeff in upper.items():
        for image, sign in normalized_word_boundary(lifted, degree + 1).items():
            result[image] -= coeff * sign
        second = cut_word_face(lifted, degree + 1, 2, normalized=True)
        if second is not None:
            short[second] -= coeff
    for image, sign in normalized_word_boundary(word, degree).items():
        for lifted, coeff in section(image, degree - 1).items():
            result[lifted] -= sign * coeff
    first = cut_word_face(word, degree, 1, normalized=True)
    if first is not None:
        short.update(section(first, degree - 1))
    result = reduced(result)
    assert result == reduced(short)
    assert all(occupancies(w)[0] == 1 for w in result)
    folded = Counter()
    for image, coeff in result.items():
        fold = cut_word_face(image, degree, 1, normalized=True)
        if fold is not None:
            folded[fold] += coeff
    assert not reduced(folded)
    if overlap >= 2:
        assert not result
    return bool(result)


def check_small_complex():
    counts = Counter()
    for q, weight in ((3, 5), (4, 4)):
        letters = tuple(combinations(range(1, q+1), 2))
        for word in product(letters, repeat=weight):
            if len(set().union(*word)) != q:
                continue
            n, overlap = occupancies(word)
            if n < 2 or not n % 5:
                continue
            folded = cut_word_face(word, q, 1, normalized=True)
            if folded is not None and not occupancies(folded)[0] % 5:
                continue
            nonzero = check_projection(word, q)
            counts[overlap, nonzero] += 1
    assert sum(count for (overlap, nonzero), count in counts.items()
               if overlap >= 2 and not nonzero)
    assert sum(count for (_, nonzero), count in counts.items() if nonzero)
    print("Direct small-complex projections verified:", sum(counts.values()))


def check_actual_cycle():
    # All three marks read coefficient one in the corrected Curtis cycle.
    # P commutes with slot permutations on these multidegrees, so P(word)=0
    # also kills the entire homogeneous Lie component at the same multidegree.
    words = (marked_reduced_word(), marked_input()[0], build_candidate())
    for w, expected in zip(words, ((35, 16, 4), (36, 22, 6), (125, 22, 4)), strict=True):
        assert (len(set(w)), *occupancies(w)) == expected
        assert target_coefficients(w)[1] == 1
        assert not check_projection(w, 46)
        print(f"Curtis support {expected[0]}: first-cut count {expected[1]}, "
              f"double slots {expected[2]}, marked coefficient 1, projection zero.")
    seeds = Counter()
    for upper, _ in first_period_orders(marked_input()[1]):
        image = cut_word_face(upper, DEGREE, 1, normalized=True)
        seeds[occupancies(image)] += 1
    assert seeds == {(22, 3): 16, (22, 5): 16, (22, 6): 16}
    assert min(LOW + HIGH) > 2
    # The previous signed-family calculation distinguished these multidegrees.
    # All of its remaining permutations act on cuts above the first two.
    count = sum(seeds.values()) * len(list(cut_orders(HIGH))) * comb(len(LOW) + len(HIGH), len(LOW))
    assert count == 2_051_981_164_800
    print(f"{count:,} known signed-family multidegrees are killed by P.")


if __name__ == "__main__":
    check_small_complex()
    check_actual_cycle()
