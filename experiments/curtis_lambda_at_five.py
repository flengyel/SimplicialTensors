#!/usr/bin/env python3
"""Compute the lambda homology and compare the stem-38 Curtis differentials.

For S^(2n+1), index the accelerated E^1 by stem s and word length k.
Word length k represents ordinary lower-central-series weight 5**k.
The differential sends (s, k) to (s-1, k+1).
Use the lambda algebra left ideal ending in lambda, with first index <= n.

Formulas: Ivanov–Mikhailov–Wu, Leibniz rule on higher pages of unstable
spectral sequences, arXiv:1503.08314v3, section 3.3, equations (14)–(17)
and the displayed differential after (17).
Integral comparison: the same paper, Example 3.4 and (21)–(22), and
On nontriviality of certain homotopy groups of spheres, HHA 18(2),
Section 2, the displayed E^1(n) immediately before Lemma 3.
The comparison checks the four classes used to transport stable Adams d_2
from Wang–Wang–Zhang, Theorems 5.2(2) and 5.4(3).
"""

from collections import defaultdict
from functools import cache
from math import comb


PRIME = 5
LAMBDA = "λ"
MU = "μ"


def lambda_bound(index, prime=PRIME):
    return ((prime - 1) * index - 1) // prime


def mu_bound(index):
    return (PRIME - 1) * index // PRIME


def coefficient_a(index, j, prime=PRIME):
    return (-1) ** (j + 1) * comb((prime - 1) * (index - j) - 1, j)


def coefficient_b(index, j):
    return (-1) ** j * comb((PRIME - 1) * (index - j), j)


def add_term(terms, word, coefficient):
    terms[word] = (terms.get(word, 0) + coefficient) % PRIME
    if terms[word] == 0:
        del terms[word]


@cache
def reduce_word(word):
    """Apply the Adem relations at the first inadmissible neighboring pair."""
    # Each replacement increases the first letter in the order by index, then
    # by kind with lambda before mu. Fixed total index bounds the recursion.
    for position, (left, right) in enumerate(zip(word, word[1:])):
        kind, index = left
        next_kind, next_index = right
        if kind == LAMBDA:
            k = next_index - PRIME * index
        else:
            k = next_index - PRIME * index - 1
        if k < 0:
            continue

        terms = {}
        shift = int(kind == MU)
        for j in range(lambda_bound(k) + 1):
            pair = ((kind, index + k - j), (next_kind, PRIME * index + j + shift))
            rewritten = word[:position] + pair + word[position + 2:]
            for admissible_word, scalar in reduce_word(rewritten).items():
                add_term(terms, admissible_word, scalar * coefficient_a(k, j))
        if kind == LAMBDA and next_kind == MU:
            for j in range(mu_bound(k) + 1):
                pair = ((MU, index + k - j), (LAMBDA, PRIME * index + j))
                rewritten = word[:position] + pair + word[position + 2:]
                for admissible_word, scalar in reduce_word(rewritten).items():
                    add_term(terms, admissible_word, scalar * coefficient_b(k, j))
        return terms

    return {word: 1}


@cache
def differential(word):
    """Differentiate with the Koszul sign and reduce each term."""
    terms = {}
    sign = 1
    for position, (kind, index) in enumerate(word):
        for j in range(int(kind == LAMBDA), lambda_bound(index) + 1):
            pair = ((LAMBDA, index - j), (kind, j))
            replaced = word[:position] + pair + word[position + 1:]
            for admissible_word, scalar in reduce_word(replaced).items():
                add_term(terms, admissible_word, sign * scalar * coefficient_a(index, j))
        if kind == MU:
            for j in range(1, mu_bound(index) + 1):
                pair = ((MU, index - j), (LAMBDA, j))
                replaced = word[:position] + pair + word[position + 1:]
                for admissible_word, scalar in reduce_word(replaced).items():
                    add_term(terms, admissible_word, sign * scalar * coefficient_b(index, j))
        if kind == LAMBDA:
            sign = -sign
    return terms


@cache
def basis(stem, length, n, *, ending_lambda=True):
    """Admissible words, with the final letter restricted in the integral ideal."""
    if length < 1 or stem < 0 or (ending_lambda and stem < (2 * PRIME - 3) * length):
        return ()

    def enumerate_words(prefix, remaining, bound):
        last = len(prefix) == length - 1
        must_be_lambda = last and ending_lambda
        # In an admissible word, mu_0 is followed only by further mu_0's.
        # Such a word cannot lie in the integral ideal.
        kinds = (LAMBDA,) if must_be_lambda else (LAMBDA, MU)
        for index in range(int(ending_lambda), bound + 1):
            for kind in kinds:
                if index == 0 and kind == LAMBDA:
                    continue
                degree = (2 * PRIME - 2) * index - int(kind == LAMBDA)
                word = prefix + ((kind, index),)
                if last and degree == remaining:
                    yield word
                elif not last and degree <= remaining:
                    yield from enumerate_words(
                        word, remaining - degree, PRIME * index - int(kind == LAMBDA)
                    )

    return tuple(enumerate_words((), stem, n))


def rank(columns):
    """Column rank over F_5. A dictionary of pivot rows holds echelon columns."""
    pivots = {}
    for candidate in columns:
        column = list(candidate)
        for row in range(len(column)):
            if column[row] == 0:
                continue
            pivot = pivots.get(row)
            if pivot is None:
                inverse = pow(column[row], -1, PRIME)
                pivots[row] = [(entry * inverse) % PRIME for entry in column]
                break
            multiple = column[row]
            column = [(x - multiple * y) % PRIME for x, y in zip(column, pivot)]
    return len(pivots)


def columns(stem, length, n, *, ending_lambda=True):
    targets = basis(stem - 1, length + 1, n, ending_lambda=ending_lambda)
    target_set = set(targets)
    for word in basis(stem, length, n, ending_lambda=ending_lambda):
        image = differential(word)
        assert image.keys() <= target_set, (stem, length, n, word, image)
        square = {}
        for intermediate, scalar in image.items():
            for target, coefficient in differential(intermediate).items():
                add_term(square, target, scalar * coefficient)
        assert not square, (stem, length, n, word, square)
        yield tuple(image.get(target, 0) for target in targets)


def row(stem, length, n):
    dimension = len(basis(stem, length, n))
    incoming = rank(columns(stem + 1, length - 1, n))
    outgoing = rank(columns(stem, length, n))
    return dimension, incoming, outgoing, dimension - incoming - outgoing


def check_weight_prime():
    expected = (
        {},
        {(1, 1): 3},
        {(2, 1): 2, (1, 2): 2},
        {(3, 1): 1, (2, 2): 4, (1, 3): 1},
    )
    for index, target in enumerate(expected, start=1):
        image = differential(((LAMBDA, index),))
        assert all(left[0] == right[0] == LAMBDA for left, right in image)
        terms = {(left[1], right[1]): scalar for (left, right), scalar in image.items()}
        assert terms == target
        print(f"prime five, lambda_{index}: {terms or 'zero differential'}")

    limit = 256
    for prime in (3, 5, 7, 11):
        powers = set()
        power = 1
        while power <= limit:
            powers.add(power)
            power *= prime
        kernel = {
            index for index in range(1, limit + 1)
            if all(coefficient_a(index, j, prime) % prime == 0
                   for j in range(1, lambda_bound(index, prime) + 1))
        }
        assert kernel == powers
        print(f"prime {prime}, indices through {limit}: kernel at {sorted(kernel)}")


def binomial_cycle():
    return {
        ((LAMBDA, i), (LAMBDA, PRIME - i)): comb(PRIME, i) // PRIME
        for i in range(1, PRIME)
    }


def left_multiply_mu_zero(cycle):
    product = {}
    for word, value in cycle.items():
        for term, scalar in reduce_word(((MU, 0),) + word).items():
            add_term(product, term, value * scalar)
    return product


def check_class(cycle, stem, length, n, *, ending_lambda):
    """Check the cycle and its independence from all incoming boundaries."""
    words = basis(stem, length, n, ending_lambda=ending_lambda)
    assert cycle.keys() <= set(words)
    image = {}
    for word, value in cycle.items():
        for term, scalar in differential(word).items():
            add_term(image, term, value * scalar)
    assert not image

    incoming = list(columns(stem + 1, length - 1, n, ending_lambda=ending_lambda))
    vector = tuple(cycle.get(word, 0) for word in words)
    incoming_rank = rank(incoming)
    outgoing_rank = rank(columns(stem, length, n, ending_lambda=ending_lambda))
    assert len(words) - incoming_rank - outgoing_rank == 1, (stem, length, ending_lambda)
    assert rank([*incoming, vector]) == incoming_rank + 1, (stem, length, ending_lambda)
    return len(words), incoming_rank, outgoing_rank


def check_stem_thirty_eight_comparison():
    # The ingredients of the comparison with stable Adams d_2 are the class h_1
    # and the binomial cycle B in bidegrees (39,1) and (38,2). A first index
    # above five already has stem at least 47, even before the other letters.
    source = {((LAMBDA, 5),): 1}
    # Fu--Nuiten, Definition 3.13, orders operations outermost first.
    # Use the Bockstein variant of the relation for rho_5 rho_0.
    normalized_shuffles = {
        ((MU, i), (LAMBDA, PRIME - i)):
            (-1) ** (PRIME + i) * comb((PRIME - 1) * i - 1, PRIME * (i - 1)) % PRIME
        for i in range(1, PRIME)
    }
    assert left_multiply_mu_zero(source) == normalized_shuffles
    beta = binomial_cycle()
    check_class({((MU, 0),): 1}, 0, 1, 5, ending_lambda=False)
    check_class(source, 39, 1, 5, ending_lambda=False)
    check_class(beta, 38, 2, 4, ending_lambda=True)
    check_class(beta, 38, 2, 5, ending_lambda=False)
    target = left_multiply_mu_zero(beta)
    check_class(target, 38, 3, 4, ending_lambda=True)
    check_class(target, 38, 3, 5, ending_lambda=False)

    stable_ranks = {
        (39, 2): (9, 1, 7),
        (39, 3): (27, 5, 21),
        (38, 4): (46, 21, 24),
        (38, 5): (56, 31, 24),
    }
    for exponent in (1, 2):
        source = left_multiply_mu_zero(source)
        target = left_multiply_mu_zero(target)
        source_length = exponent + 1
        target_length = exponent + 3
        for cycle, stem, length in ((source, 39, source_length), (target, 38, target_length)):
            check_class(cycle, stem, length, 4, ending_lambda=True)
            assert check_class(cycle, stem, length, 5, ending_lambda=False) == stable_ranks[stem, length]
        print(f"Stem 39, length {source_length} and stem 38, length {target_length}: "
              "both generators survive inclusion into the stable mod-five second page.")


def main():
    check_weight_prime()
    check_stem_thirty_eight_comparison()
    expected = {
        4: {7: [1], 15: [2], 23: [3], 31: [4], 38: [2, 3, 4, 5], 39: [2, 3, 4, 5]},
        5: {7: [1], 15: [2], 23: [3], 31: [4], 38: [2, 3, 4, 5], 39: [1, 2, 3, 4, 5]},
    }
    for n, control in expected.items():
        support = defaultdict(list)
        print(f"p={PRIME}, sphere S^{2*n+1}")
        print("stem length weight dim(E1) rank(in) rank(out) dim(E2)")
        for stem in range(1, 41):
            for length in range(1, stem // (2 * PRIME - 3) + 1):
                dimension, incoming, outgoing, homology = row(stem, length, n)
                if homology:
                    assert homology == 1, (n, stem, length, homology)
                    support[stem].append(length)
                if homology or (n == 4 and stem in (37, 38, 39) and dimension):
                    print(stem, length, PRIME**length, dimension, incoming, outgoing, homology)
        assert dict(support) == control, (n, dict(support))
        print()
    print("All support assertions and all differential-square checks passed.")


if __name__ == "__main__":
    main()
