"""Finite calculations for Arithmetic Tensor Geometry Done Right, chapters 11–13.

The examples fix all inputs below. Fractions and integer matrices give exact
identities. Heights and local prices use base-two logarithms and are numerical.
"""

from fractions import Fraction
from math import ceil, gcd, lcm, log, log2, prod

import numpy as np

from simplicial_tensors.tensor_geometry import (
    diagonal_local_price,
    flattening_ranks,
    p_adic_valuation,
)


def _quadratic_transfer() -> dict:
    # Multiply by (1 + sqrt(2))^2 in the basis (1, sqrt(2)).
    k = 5
    a, b = 1, 0
    for _ in range(k):
        a, b = 3 * a + 4 * b, 2 * a + 3 * b
    # Multiply a fixed diagonal tensor Y by 1 + a - b sqrt(2).
    # The other embedding has coefficient 1 + a + b sqrt(2).
    # Use the reciprocal to evaluate the small error without cancellation.
    norm = a * a - 2 * b * b
    error = norm / (a + b * 2**0.5)
    v = 1 + 2 * a
    trace = 2 * (1 + a)
    return {
        "k": k,
        "unit_coefficients": [a, b],
        "unit_norm": norm,
        "unit_trace": 2 * a,
        "relative_error_at_each_embedding": error,
        "V_coefficient": v,
        "trace_coefficient": trace,
        "combined_error_coefficient": 1 - (-v + trace),
    }


def _cubic_trace() -> dict:
    # Trace of multiplication by A + uB + u^2 C, u^3 = 2, on the basis 1,u,u^2.
    rows = []
    for a, b, c in [(1, 2, 3), (4, -3, 1)]:
        multiplication = np.array([[a, 2 * c, 2 * b], [b, a, 2 * c], [c, b, a]])
        trace = int(np.trace(multiplication))
        rows.append({"coefficients": [a, b, c], "trace": trace, "mod_4": trace % 4})
    return {"samples": rows}


def _slice_bounds() -> dict:
    # Only the exponent is needed. A dense tensor of side 2^40 is infeasible.
    rows = []
    for t in [Fraction(1, 18), Fraction(1, 8)]:
        exponent = (1 - 9 * t) / 2
        power = 40 * exponent
        # When the exponent is negative, 0 < the bound < 1.
        if power < 0:
            minimum = 1
        elif power.denominator == 1:
            minimum = ceil(Fraction(2 ** power.numerator, 27))
        else:
            raise ValueError("This example needs an integral positive power of two.")
        rows.append({"t": str(t), "exponent": str(exponent), "minimum": minimum})
    return {"d": 2**40, "bounds": rows}


def _single_slice() -> dict:
    # Z[i,j,k] = M^i M^(dj) M^(-(d + 1)k). Positive exponents are
    # cancelled by a multiple of M, negative ones by the small error.
    d = 3
    q = (d * d - 1).bit_length()
    m = Fraction(2**q)
    z = np.empty((d, d, d), dtype=object)
    for i, j, k in np.ndindex(z.shape):
        z[i, j, k] = m**i * m ** (d * j) * m ** (-(d + 1) * k)
    g = np.where(z > 1, -z, 0)
    small = np.where(z < 1, -z, 0)
    y = np.zeros_like(z)
    np.fill_diagonal(y, 1)
    b = max(-p_adic_valuation(v, 2) for v in z.flat)
    return {
        "d": d, "q": q, "denominator_bits": b,
        "flattening_ranks": list(flattening_ranks(z)),
        "recovered_diagonal": bool(np.array_equal(z + g + small, y)),
        "divisible": all(v % m == 0 for v in g.flat),
        "relative_error_squared": str(sum(v * v for v in small.flat) / Fraction(d)),
        "denominator_penalty": str(Fraction(b, b + q)),
    }


def _product_formula() -> dict:
    x = Fraction(-45, 28)
    norms = {"infinity": abs(x)}
    for p in (2, 3, 5, 7):
        norms[str(p)] = Fraction(p) ** -p_adic_valuation(x, p)
    return {
        "x": str(x),
        "absolute_values": {place: str(size) for place, size in norms.items()},
        "product": str(prod(norms.values())),
    }


def _height() -> dict:
    x = [Fraction(n, 7) for n in (6, 9, 12)]
    scale = lcm(*(v.denominator for v in x))
    integral = [int(v * scale) for v in x]
    content = gcd(*integral)
    primitive = [v // content for v in integral]
    # The only finite contributions are at 3 (content) and 7 (denominator).
    logs = {"infinity": log2(sum(v * v for v in x)) / 2}
    for p in (3, 7):
        logs[str(p)] = -min(p_adic_valuation(v, p) for v in x) * log2(p)
    return {
        "coordinates": [str(v) for v in x],
        "primitive": primitive,
        "height_bits": log2(sum(v * v for v in primitive)) / 2,
        "local_bits": logs,
        "sum_bits": sum(logs.values()),
    }


def _diagonal_prices() -> dict:
    # The entries are rational. The normalized weights in Q(i) over each
    # rational place sum to one. All odd primes give the same value as 3.
    diagonal = (1, 4)
    height = log2(sum(v * v for v in diagonal)) / 2
    global_price = log2(len(diagonal))
    prices = {
        place: diagonal_local_price(diagonal, prime=p, distance=1, lam=1) / log(2)
        for place, p in [("infinity", None), ("2", 2), ("odd", 3)]
    }
    return {
        "diagonal": list(diagonal), "distance": 1, "lambda": 1,
        "global_bits": global_price, "local_bits": prices,
        "height_bits": height,
        "sum_of_differences_bits": (prices["infinity"] - global_price)
        + (prices["2"] - global_price),
        "sum_of_gaps_bits": (global_price + height - prices["infinity"])
        + (global_price - prices["2"]),
    }


def examples() -> dict[str, dict]:
    """Return the calculated values and their references in the book."""
    return {
        "quadratic_transfer": {
            "chapter": 11, "pages": "67–68, 71, 117",
            "description": "Use conjugate powers of 1 + sqrt(2) to approximate Y "
            "and V. The trace minus V is exactly Y.",
            "result": _quadratic_transfer(),
        },
        "cubic_trace": {
            "chapter": 11, "pages": "71, 117",
            "description": "Test divisibility of traces in the pure cubic field.",
            "result": _cubic_trace(),
        },
        "slice_bounds": {
            "chapter": 12, "pages": "73–74, 76, 118",
            "description": "Evaluate the integer lower bound from Theorem 12.2.",
            "result": _slice_bounds(),
        },
        "single_slice": {
            "chapter": 12, "pages": "76, 118",
            "description": "Recover a diagonal from a simple tensor using a large "
            "dyadic denominator, a divisible correction and a small error.",
            "result": _single_slice(),
        },
        "product_formula": {
            "chapter": 13, "pages": "77, 84, 119",
            "description": "Multiply the nontrivial absolute values of -45/28.",
            "result": _product_formula(),
        },
        "rational_height": {
            "chapter": 13, "pages": "78, 84, 119",
            "description": "Compare the primitive integer and local norm formulas.",
            "result": _height(),
        },
        "diagonal_prices": {
            "chapter": 13, "pages": "79–81, 84, 119",
            "description": "Compare the price of diag(1,4) over Q(i) at all places.",
            "result": _diagonal_prices(),
        },
    }
