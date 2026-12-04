"""Compare the interval evaluator with exact expanded Lie boundaries."""

from collections import Counter
from itertools import product

from simplicial_tensors.lie_boundary_probes import LieBoundaryProbes
from simplicial_tensors.sphere_cuts import normalized_word_boundary


def boundary_of_comb(source, degree):
    bracket = {source[:1]: 1}
    for letter in source[1:]:
        expanded = Counter()
        for word, coefficient in bracket.items():
            expanded[word + (letter,)] += coefficient
            expanded[(letter,) + word] -= coefficient
        bracket = expanded

    boundary = Counter()
    for word, coefficient in bracket.items():
        for target, sign in normalized_word_boundary(word, degree).items():
            boundary[target] += sign * coefficient
    return boundary


def test_factored_lie_boundary_polynomial_has_exact_coefficients():
    a, b = (1,), (2,)
    # All words in these products cover the two target cuts.
    products = (((a, b), (a,), (b,)), ((a,), (b,), (a, b)))
    evaluator = LieBoundaryProbes(products, 2)
    for source in product(evaluator.alphabet, repeat=3):
        expanded = boundary_of_comb(source, 3)
        for p in (2, 5):
            assignments = ([int(v == selected) for v in evaluator.alphabet] for selected in source)
            expected = tuple(sum(expanded[word] for word in product(*factors)) % p
                             for factors in products)
            assert evaluator.evaluate(assignments, p) == expected


def test_subtraction_removes_degenerate_word_in_terminal_product():
    a, b = (1,), (2,)
    factored = (((a,), (a, b)), ((a,), (a,)))
    evaluator = LieBoundaryProbes(factored, 2)
    single_word = LieBoundaryProbes.from_words(((a, b),), 2)
    alphabet = sorted(set(evaluator.alphabet) | set(single_word.alphabet))
    for source in product(alphabet, repeat=2):
        def assignments(probe):
            return ([int(v == selected) for v in probe.alphabet] for selected in source)
        left, right = evaluator.evaluate(assignments(evaluator), 5)
        want, = single_word.evaluate(assignments(single_word), 5)
        assert (left - right) % 5 == want
