"""Integral group words for pure commutators with letter multiplicities at most four.

The result has integral leading coefficient one. Purity of the higher coefficients
is asserted modulo 5**8. Run this file to check all terms on two generators.
"""

from functools import cache
from itertools import product
from math import factorial, prod

import numpy as np


MODULUS = 5**8
MOMENT_WEIGHTS = (48, -36, 16, -3)


def commutator(left, right, multiply, power):
    """Group commutator left^-1 right^-1 left right."""
    return multiply(multiply(power(left, -1), power(right, -1)), multiply(left, right))


def purified_product(factors, identity, multiply, power, max_factors=4):
    """Give the integral word and its common linear multiplier.

    Each input pair is (group element, integer exponent). If terms involving
    more than max_factors logarithms vanish and max_factors <= 4, the output
    logarithm is the indicated integer times the sum of the weighted input
    logarithms. The group operations also specify a word before truncation.
    """
    if not 1 <= max_factors <= 4:
        raise ValueError("The interpolation uses at most four factors in characteristic five.")
    factors = tuple(factors)

    @cache
    def word(stage, dilation):
        if stage == 1:
            result = identity
            for element, exponent in factors:
                result = multiply(result, power(element, dilation * exponent))
            return result
        doubled = word(stage - 1, 2 * dilation)
        previous = word(stage - 1, dilation)
        return multiply(doubled, power(previous, -(2**stage)))

    multiplier = prod(2 - 2**stage for stage in range(2, max_factors + 1))
    return word(max_factors, 1), multiplier


def normalize_leading(pure, multiplier, original, multiply, power, modulus=MODULUS):
    """Return pure^a original^(b*modulus) with a*multiplier + b*modulus = 1.

    'Original' has the intended integral leading term. When its augmentation
    has fifth power zero and the modulus is a power of five, original^modulus
    is the identity modulo that modulus by the binomial formula.
    """
    a = pow(multiplier, -1, modulus)
    b, remainder = divmod(1 - a * multiplier, modulus)
    assert remainder == 0
    return multiply(power(pure, a), power(original, b * modulus))


def capped_bracket(left, right, identity, multiply, power, modulus=MODULUS):
    """Lift [X,Y] from input words representing exp(X) and exp(Y).

    Work modulo words with five occurrences of a formal input slot. X and Y
    each use their own nonempty, disjoint sets of slots once per monomial.
    The output represents exp([X,Y]) modulo the specified power of five.
    """
    dilates_left = [power(left, index) for index in range(1, 5)]
    dilates_right = [power(right, index) for index in range(1, 5)]
    factors = [
        (commutator(a, b, multiply, power), u * v)
        for a, u in zip(dilates_left, MOMENT_WEIGHTS)
        for b, v in zip(dilates_right, MOMENT_WEIGHTS)
    ]
    pure, scale = purified_product(factors, identity, multiply, power)
    first_moment = sum(i * weight for i, weight in enumerate(MOMENT_WEIGHTS, 1))
    # The (1,1) part of log([left^s,right^t]) is s*t*[X,Y].
    return normalize_leading(pure, scale * first_moment**2, factors[0][0],
                             multiply, power, modulus)


class CappedTensorSquare:
    """Two-letter tensor algebra over Z/(5**8), truncated separately in each letter."""

    def __init__(self):
        words = [w for size in range(9) for w in product((0, 1), repeat=size)
                 if w.count(0) <= 4 and w.count(1) <= 4]
        self.index = {word: i for i, word in enumerate(words)}
        self.one = np.zeros(len(words), dtype=np.int64)
        self.one[0] = 1
        # Precompute all concatenations surviving in the quotient.
        splits = [(i, self.index[word[:j]], self.index[word[j:]])
                  for i, word in enumerate(words) for j in range(len(word) + 1)]
        self.output, self.prefix, self.suffix = np.array(splits).T

    def multiply(self, left, right):
        coefficients = np.zeros_like(self.one)
        np.add.at(coefficients, self.output, left[self.prefix] * right[self.suffix])
        return coefficients % MODULUS

    def power(self, group_element, exponent):
        delta = (group_element - self.one) % MODULUS
        term = self.one
        value = self.one.copy()
        binomial = 1
        for j in range(1, 9):
            term = self.multiply(term, delta)
            if not term.any():
                break
            binomial = binomial * (exponent - j + 1) // j
            value = (value + (binomial % MODULUS) * term) % MODULUS
        return value

    def logarithm(self, group_element):
        delta = (group_element - self.one) % MODULUS
        return self.series(delta, [0] + [(-1)**(j + 1) * pow(j, -1, MODULUS)
                                         for j in range(1, 5)])

    def exponential(self, delta):
        return self.series(delta, [pow(factorial(j), -1, MODULUS) for j in range(5)])

    def series(self, delta, coefficients):
        term = self.one
        value = coefficients[0] * term
        for coefficient in coefficients[1:]:
            term = self.multiply(term, delta)
            value = (value + coefficient * term) % MODULUS
        assert not self.multiply(term, delta).any()
        return value

    def group_letter(self, letter):
        result = self.one.copy()
        result[self.index[letter,]] = 1
        return result


def check_gate():
    moments = [sum(c * t**d for t, c in enumerate(MOMENT_WEIGHTS, 1))
               for d in range(1, 5)]
    assert moments == [12, 0, 0, 0]
    algebra = CappedTensorSquare()
    a, b = (algebra.group_letter(i) for i in (0, 1))
    image = capped_bracket(a, b, algebra.one, algebra.multiply, algebra.power)
    x, y = algebra.logarithm(a), algebra.logarithm(b)
    bracket = (algebra.multiply(x, y) - algebra.multiply(y, x)) % MODULUS
    expected = algebra.exponential(bracket)
    assert len(image) == 251 and np.array_equal(image, expected)
    assert image[algebra.index[0, 1]] == 1
    assert image[algebra.index[1, 0]] == MODULUS - 1
    # The integer leading coefficient, before any tensor reduction.
    multiplier = moments[0]**2 * prod(2 - 2**j for j in (2, 3, 4))
    inverse = pow(multiplier, -1, MODULUS)
    complementary = (1 - inverse * multiplier) // MODULUS
    assert inverse * multiplier + complementary * MODULUS == 1
    print(f"All {len(image)} coefficients agree modulo {MODULUS}.")
    print(f"Integral leading coefficient: {inverse}*({multiplier}) "
          f"+ {complementary}*{MODULUS} = 1.")


if __name__ == "__main__":
    check_gate()
