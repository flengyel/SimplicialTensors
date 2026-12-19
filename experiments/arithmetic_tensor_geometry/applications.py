"""Finite calculations from Chapters 14–17 of Arithmetic Tensor Geometry Done Right.

These examples test the elementary constructions used to introduce applications.
No zeta zeros, regulator conjectures or transcendence statements are assumed.
"""

from fractions import Fraction
from itertools import combinations, product
from math import hypot, log2, prod

import numpy as np
import sympy as sp

from simplicial_tensors.tensor_geometry import (
    exact_matrix_rank,
    fiber_euclidean_price,
    fiber_relation_tensor,
    fiber_sizes,
    flattening_ranks,
)


def _midpoint():
    # Half the perimeter of the triangle with base 2, less the base length.
    rows = []
    for h in [1, 0.5, 0.125, 2**-30]:
        # Rationalizing avoids cancellation for the last height.
        excess = h**2 / (hypot(1, h) + 1)
        rows.append({"h": h, "saving": excess, "saving_over_h_squared": excess / h**2})
    return {"base_length": 2, "rows": rows}


def _parity_station():
    # The station reads p. Each endpoint relabels (p,b) by (b,p XOR b).
    labels = [x ^ y for x, y in product(range(2), repeat=2)]
    target = fiber_relation_tensor(labels)
    source = np.zeros_like(target)
    for p, b in product(range(2), repeat=2):
        source[p, 2*p + b, 2*p + b] = 1
    perm = [2*b + (p ^ b) for p, b in product(range(2), repeat=2)]
    if not np.array_equal(source, target[:, perm, :][:, :, perm]):
        raise ArithmeticError("Endpoint relabelling failed")
    return {
        "endpoint_permutation": perm,
        "parities": labels,
        "flattening_ranks": list(flattening_ranks(target)),
        "unit_triangle_bits": fiber_euclidean_price(
            fiber_sizes(labels), mean_width=1.5, wire_distance=1
        ),
    }


def _radical():
    a, b = 3, 125
    c = a + b
    primes = sorted(int(p) for p in sp.factorint(a * b * c))
    radical = prod(primes)
    ratio = log2(radical) / log2(c)
    return {"triple": [a, b, c], "primes": primes, "radical": radical,
            "log_ratio": ratio, "max_eta": 1 - ratio}


def _positions():
    # Use u=(1,0), c=(0,1). The row for guess J reads c at all sites in J
    # and contracts with (1,1) elsewhere. Rows and columns have equal weight.
    rows = []
    for m, weight in [(3, 1), (4, 2)]:
        subsets = list(combinations(range(m), weight))
        factors = np.array([[int(i in s) for i in range(m)] for s in subsets])
        match = np.array([factors[:, guess].prod(axis=1) for guess in subsets])
        # Register order is true subset, guess, second copy of the guess.
        output = np.einsum("jk,jl->kjl", match, np.eye(len(subsets), dtype=int))
        erased = output.sum(axis=0)
        rows.append({
            "slots": m, "weight": weight, "subsets": [list(s) for s in subsets],
            "test_matrix": match.tolist(),
            "retained_ranks": list(flattening_ranks(output)),
            "erased_matrix": erased.tolist(),
            "erased_rank": exact_matrix_rank(erased),
            "extra_bits_with_register": log2(len(subsets)) / 2,
            "extra_bits_after_erasure": log2(exact_matrix_rank(erased) / len(subsets)),
        })
    return {"cases": rows}


def _reduction():
    q = 5
    values = np.array([[1, 0], [1, q]])
    labels = np.eye(q + 1, dtype=int)[[0, q]]
    return {
        "prime": q, "interpolation_denominator": int(sp.Matrix(values).det()),
        "rows_Q_and_Fq": [exact_matrix_rank(values, p) for p in (None, q)],
        "labels_Q_and_Fq": [exact_matrix_rank(labels, p) for p in (None, q)],
    }


def _digits():
    q = 5
    rows = [(v, b, (v - b) % q) for v, b in product(range(q), repeat=2)]
    results = {}
    for label, indices in [("first", (1,)), ("second", (2,)), ("both", (1, 2))]:
        fibers = {}
        for row in rows:
            report = tuple(row[i] for i in indices)
            fibers.setdefault(report, set()).add(row[0])
        # Each different report is a separate basis label. Appending v
        # splits this label once for each distinct v above the report.
        before = len(fibers)
        after = sum(map(len, fibers.values()))
        results[label] = {
            "reports": before, "augmented_reports": after,
            "fiber_sizes": sorted(set(map(len, fibers.values()))),
            "gain_bits": log2(after / before),
        }
    return {"modulus": q, "rows": len(rows), "observations": results}


def _filtration():
    orders = [0, 0, 1, 3, 6]
    rows = []
    for cap in (6, 3):
        dims = [sum(order >= j for order in orders) for j in range(1, cap + 1)]
        rows.append({"cap": cap, "dimensions": dims,
                     "mean_from_dimensions": str(Fraction(sum(dims), len(orders))),
                     "mean_from_orders": str(Fraction(sum(min(cap, i) for i in orders), len(orders)))})
    return {"orders": orders, "rows": rows}


def _grid():
    # Columns are x^i y^j, sorted by (i,j). Rows are sorted by (x,y).
    grid = list(product(range(3), repeat=2))
    v = sp.Matrix([[1, x, x**2] for x in range(3)])
    evaluation = sp.kronecker_product(v, v)
    direct = sp.Matrix([[x**i * y**j for i, j in grid] for x, y in grid])
    if evaluation != direct:
        raise ArithmeticError("Unexpected order of evaluation rows")
    # The last Lagrange polynomial is invisible to the first eight tests.
    witness = evaluation.inv()[:, -1]
    return {
        "nodes": [list(node) for node in grid],
        "rank_Q": exact_matrix_rank(evaluation),
        "determinant": int(evaluation.det()),
        "rank_F2": exact_matrix_rank(evaluation, 2),
        "last_column_of_inverse": [str(c) for c in witness],
    }


def examples() -> dict[str, dict]:
    """Compute the fixed instances in the applications chapters."""
    cases = [
        ("midpoint", 14, "89, 120", "14.1. Move an inspection site off the base.", _midpoint),
        ("parity_station", 14, "89, 120", "14.5. Relabel two bits at each endpoint.", _parity_station),
        ("radical", 15, "94, 121", "15.1. Compare the radical with the largest term.", _radical),
        ("positions", 15, "91–92, 94, 121", "15.3 and 15.5. Test positions, then erase the register.", _positions),
        ("reduction", 16, "99, 122", "16.2. Compare polynomial and basis labels modulo five.", _reduction),
        ("digits", 16, "99, 122", "16.5. Read two auxiliary digits separately and jointly.", _digits),
        ("filtration", 17, "104, 123", "17.3. Compute two means using the order filtration.", _filtration),
        ("grid", 17, "104, 123", "17.5. Evaluate bidegree (2,2) polynomials on a grid.", _grid),
    ]
    return {name: {"chapter": ch, "pages": pages, "description": desc, "result": compute()}
            for name, ch, pages, desc, compute in cases}
