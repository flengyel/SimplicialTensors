"""Check first cohomology of symmetric groups with Lie coefficients."""

from itertools import permutations
from math import factorial

from prime_weight_tensor_lie import comb_expansion


def invariant_equations(weight, sign_twist):
    """Stack g-1 for a transposition and a cycle generating S_weight."""
    labels = tuple(range(weight))
    suffixes = tuple(permutations(labels[1:]))
    generators = (
        ((1, 0) + labels[2:], -1),
        (labels[1:] + (0,), (-1)**(weight - 1)),
    )
    for permutation, sign in generators:
        columns = [
            comb_expansion(tuple(permutation[i] for i in (0,) + suffix))
            for suffix in suffixes
        ]
        twist = sign if sign_twist else 1
        for i, suffix in enumerate(suffixes):
            word = (0,) + suffix
            yield [twist * column.get(word, 0) - (i == j)
                   for j, column in enumerate(columns)]


def smith_valuations(rows, prime, precision):
    """Return p-adic valuations of the nonzero Smith factors."""
    columns = len(rows[0])
    modulus = prime**precision
    rows = [[value % modulus for value in row] for row in rows]
    valuations = []
    valuation = 0
    while columns:
        assert valuation < precision, "a Smith valuation reached the precision limit"
        unit = next(
            ((i, j) for i, row in enumerate(rows)
             for j, value in enumerate(row) if value % prime),
            None,
        )
        if unit is None:
            rows = [[entry // prime for entry in row] for row in rows]
            modulus //= prime
            valuation += 1
            continue

        i, j = unit
        pivot = rows.pop(i)
        inverse = pow(pivot.pop(j), -1, modulus)
        for row in rows:
            scale = row.pop(j) * inverse % modulus
            if scale:
                row[:] = [(value - scale * other) % modulus
                          for value, other in zip(row, pivot)]
        columns -= 1
        valuations.append(valuation)
    return valuations


def check_first_cohomology():
    for weight, prime, untwisted, twisted in (
        (4, 2, [2], [2]),
        (5, 5, [5], []),
        (6, 2, [], []),
        (6, 3, [], [3]),
    ):
        precision = 1
        group_order = factorial(weight)
        while group_order % prime == 0:
            group_order //= prime
            precision += 1
        for sign, expected in ((False, untwisted), (True, twisted)):
            rows = list(invariant_equations(weight, sign))
            factors = smith_valuations(rows, prime, precision)
            orders = [prime**value for value in factors if value]
            assert orders == expected
            twist = "sign" if sign else "none"
            result = " + ".join(f"Z/{order}" for order in orders) or "0"
            print(f"S_{weight}, prime {prime}, twist {twist}: H^1 = {result}")


if __name__ == "__main__":
    check_first_cohomology()
