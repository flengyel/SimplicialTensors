"""Exact finite calculations for Chapters 8–10 of Arithmetic Tensor Geometry Done Right.

The two cost estimates evaluate the inequalities in the book under their
stated hypotheses. They do not construct approximations attaining the bounds.
Rational entries in the results are serialized as strings.
"""

from fractions import Fraction
from itertools import combinations, permutations, product
from math import ceil

from simplicial_tensors.tensor_geometry import exact_matrix_rank


def _impostor(steps: tuple[int, ...], q: int) -> dict:
    """Complete a unit-diagonal matrix with subdiagonal entries 2**(q*step)."""
    modulus = 2**q
    scale = [1]
    for step in steps:
        scale.append(scale[-1] * modulus**step)
    n = len(scale)
    z = [[Fraction(a, b) for b in scale] for a in scale]
    g = [[-x if i > j else 0 for j, x in enumerate(row)] for i, row in enumerate(z)]
    ell = [[-x if i < j else 0 for j, x in enumerate(row)] for i, row in enumerate(z)]
    b = max(x.denominator for row in z for x in row).bit_length() - 1
    error_squared = sum(x**2 for row in ell for x in row) / n
    return {
        "q": q,
        "steps": list(steps),
        "Z": [[str(x) for x in row] for row in z],
        "rank_over_Q": exact_matrix_rank(z),
        "denominator_bits": b,
        "on_dyadic_grid": all((x * 2**b).denominator == 1 for row in z for x in row),
        "divisible": all(x % modulus == 0 for row in g for x in row),
        "identity_recovered": all(
            z[i][j] + g[i][j] + ell[i][j] == int(i == j)
            for i, j in product(range(n), repeat=2)
        ),
        "relative_squared_error": str(error_squared),
        "below_geometric_bound": error_squared < Fraction(1, modulus**2 - 1),
    }


def _rank_bound() -> dict:
    """Certify the ceiling in Problem 8.2 using only integer comparisons."""
    # With epsilon=1/10, the log argument is 1 + 1/sqrt(99).
    # Bound its 99th power between (11/10)^99 and (10/9)^99.
    r, q, b, epsilon = 100, 9, 1, Fraction(1, 10)
    corrected_bound = r * (1 - epsilon**2)
    power = int(corrected_bound)  # exactly 99 for these inputs
    low = (11**power // 10**power).bit_length() - 1
    high = (10**power // 9**power).bit_length()
    bounds = [(corrected_bound * q - k) / (q + b) for k in (high, low)]
    if ceil(bounds[0]) != ceil(bounds[1]):
        raise ArithmeticError("The enclosure does not determine an integer bound.")
    return {
        "r": r, "q": q, "b": b, "epsilon": str(epsilon),
        "rank_Z_plus_G_at_least": ceil(corrected_bound),
        "rank_bound_interval": [str(x) for x in bounds],
        "rank_Z_at_least": ceil(bounds[0]),
    }


def _triangle_bounds() -> dict:
    """Certify both integer roundings in the unit-triangle comparison."""
    # The real bound is 1500 - 4500 b/(b+99) - log2(H)/2.
    # Use 2^k <= H^4 < 2^(k+1) to enclose the last term to 1/8 bit.
    h = Fraction(1003, 1000)**9000 * (3 * 1024)**3
    power = h**4
    k = (power.numerator // power.denominator).bit_length() - 1
    cases = []
    for b in (1, 10):
        # 1 + 3 epsilon < sqrt(2) and b/(b+99) < 1/2 give theta > 0.
        base = 1500 - Fraction(4500 * b, b + 99)
        lo, hi = base - Fraction(k + 1, 8), base - Fraction(k, 8)
        if ceil(lo) != ceil(hi):
            raise ArithmeticError("The enclosure does not determine an integer bound.")
        cases.append({
            "b": b,
            "wire_bound_interval": [str(lo), str(hi)],
            "largest_summand_bits_at_least": ceil(lo),
            "rules_out_1400_binary_wires": ceil(lo) > 1400,
        })
    return {"copies": 1000, "summands": 1024, "q": 99, "epsilon": "1/1000", "cases": cases}


def _nearest_multiple() -> dict:
    """Minimize the scalar norm error by rounding the divisible correction."""
    z = Fraction(65) + Fraction(1, 8)
    g = 32 * round((1 - z) / 32)
    return {"q": 5, "Y": 1, "Z": str(z), "G": g, "L": str(1 - z - g)}


def _signed_gram() -> dict:
    """Enumerate all eight signed column permutations in Problem 10.3."""
    columns = ((2, 0), (1, 1))
    gram = [[sum(x * y for x, y in zip(u, v)) for v in columns] for u in columns]
    total = [[0, 0], [0, 0]]
    count = 0
    for order in permutations(range(2)):
        for signs in product((-1, 1), repeat=2):
            count += 1
            for i, j in product(range(2), repeat=2):
                total[i][j] += signs[i] * signs[j] * gram[order[i]][order[j]]
    mean = [[str(Fraction(x, count)) for x in row] for row in total]
    return {"gram": gram, "signed_permutations": count, "mean_gram": mean}


def _check_network() -> dict:
    """List every triple of coordinates that determines the whole assignment."""
    rows = []
    for u, v, w in product(range(5), repeat=3):
        z = (-u - v) % 5
        s = (-z - w) % 5
        rows.append((u, v, w, z, s))
    names = "uvwzs"
    determining = []
    for triple in combinations(range(5), 3):
        image = {tuple(row[i] for i in triple) for row in rows}
        if len(image) == len(rows):
            determining.append("".join(names[i] for i in triple))
    return {
        "modulus": 5, "order": names, "count": len(rows),
        "sample": list(next(row for row in rows if row[:3] == (1, 3, 4))),
        "determining_triples": determining,
    }


def examples() -> dict[str, dict]:
    """Return the book's fixed examples and their inputs as JSON-compatible data."""
    return {
        "rank_one_impostor": {
            "chapter": 8, "pages": "51–52, 55, 114",
            "description": "Approximate the 4 by 4 identity at q = 3, then change the steps as in Problem 8.5.",
            "result": {"uniform": _impostor((1, 1, 1), 3), "unequal": _impostor((1, 3, 2), 3)},
        },
        "cut_rank_bound": {
            "chapter": 8, "pages": "54–55, 114",
            "description": "Problem 8.2. Compare the rank estimates before and after the divisible correction.",
            "result": _rank_bound(),
        },
        "triangle_wire_bound": {
            "chapter": 9, "pages": "57–59",
            "description": "Evaluate the finite two-error bound for binary wires on the unit equilateral triangle.",
            "result": _triangle_bounds(),
        },
        "nearest_multiple": {
            "chapter": 9, "pages": "60, 115",
            "description": "Problem 9.4. Find the multiple of 32 minimizing the absolute residual.",
            "result": _nearest_multiple(),
        },
        "signed_gram": {
            "chapter": 10, "pages": "66, 116",
            "description": "Problem 10.3. Compute the expected Gram matrix by exhaustive averaging.",
            "result": _signed_gram(),
        },
        "modular_checks": {
            "chapter": 10, "pages": "66, 116",
            "description": "Problem 10.4. Enumerate solutions to u + v + z = z + w + s = 0 modulo 5.",
            "result": _check_network(),
        },
    }
