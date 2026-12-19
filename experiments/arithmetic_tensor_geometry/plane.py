"""Finite planar examples from Arithmetic Tensor Geometry Done Right.

The study runner calls examples(). All coordinates, dimensions and exponents
are fixed below. Lengths multiply base-two logarithms. Shadow integration
uses numerical quadrature. The cut ranks and triangle optima are exact.
"""

from fractions import Fraction
from math import atan2, cos, dist, log2, pi, sin

import numpy as np
from scipy.integrate import quad

from simplicial_tensors.tensor_geometry import (
    fiber_euclidean_price,
    fiber_relation_tensor,
    fiber_sizes,
    flattening_ranks,
)

# AB is the hypotenuse, CA the horizontal leg.
_TRIANGLE = [[3, 0], [0, 4], [0, 0]]


def _corner_cuts() -> dict:
    a, b, c = _TRIANGLE
    ab, bc, ca = dist(a, b), dist(b, c), dist(c, a)
    half = (ab + bc + ca) / 2
    mid = [(u + v) / 2 for u, v in zip(a, b)]
    return {
        "sites_ABC": [p.copy() for p in _TRIANGLE],
        "lengths_AB_BC_CA": [ab, bc, ca],
        "weights_ABC": [half - bc, half - ca, half - ab],
        "lower_bound_per_bit": half,
        "detour_gain_at_C": half - ab,
        "nearer_wire_cost": min(bc, ca),
        "detour_gain_at_midpoint": (dist(a, mid) + dist(mid, b) - ab) / 2,
    }


def _shadow_width() -> dict:
    def integrate(points):
        def width(theta):
            values = [x * cos(theta) + y * sin(theta) for x, y in points]
            return max(values) - min(values)

        # The extreme vertices may change when an edge projects to a point.
        breaks = [
            atan2(x1 - x2, y2 - y1) % pi
            for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
        ]
        integral, _ = quad(width, 0, pi, points=breaks)
        return integral / 2

    vertices = [p.copy() for p in _TRIANGLE]
    midpoints = [
        [(x + y) / 2 for x, y in zip(a, b)]
        for a, b in zip(vertices, vertices[1:] + vertices[:1])
    ]
    label, wire = 8, 4
    doubled = [[2 * x, 2 * y] for x, y in vertices]
    width = integrate(vertices)
    cost = width * log2(label) + integrate([vertices[2], vertices[0]]) * log2(wire)
    doubled_cost = (
        integrate(doubled) * log2(label)
        + integrate([doubled[2], doubled[0]]) * log2(wire)
    )
    return {
        "sites_ABC": vertices,
        "midpoints": midpoints,
        "width": width,
        "midpoint_width": integrate(midpoints),
        "label_ABC": label,
        "wire_CA": wire,
        "total_cost": cost,
        "doubled_cost": doubled_cost,
    }


def _wire_sum() -> dict:
    # Unit spacing. The two interval cuts isolate the first and last sites.
    d = 3
    u = np.eye(d, dtype=int)[:, :, None]
    v = np.eye(d, dtype=int)[None, :, :]
    total = np.zeros((d + 1, 2 * d, d + 1), dtype=int)
    total[:d, :d, :1] = u
    total[d:, d:, 1:] = v
    rows = {}
    for name, tensor in (("left", u), ("right", v), ("direct_sum", total)):
        first, _, last = flattening_ranks(tensor)
        rows[name] = {"interval_ranks": [first, last], "J": log2(first) + log2(last)}
    return {"wire_dimension": d, "sites": [0, 1, 2], **rows}


def _parity() -> dict:
    # Axis order C,A,B. The first axis records parity of the one-based label.
    labels = [j % 2 for j in range(1, 9)]
    sizes = fiber_sizes(labels)
    price = fiber_euclidean_price(sizes, mean_width=1.5, wire_distance=1)
    return {
        "parities": labels,
        "fiber_sizes": list(sizes),
        "cut_ranks_CAB": list(flattening_ranks(fiber_relation_tensor(labels))),
        "cost": price,
        "additional_cost": price - log2(len(labels)),
    }


def _placements() -> dict:
    """Minimize max(a_i x_i) over triangle sides summing to two."""
    rows = []
    for exponents in ([2, 1, 1], [1, 1, 1], [4, 4, 1]):
        # At objective t each side is bounded by both 1 and t/a_i.
        # All three sum to 2, and every pair sums to at least 1.
        # At the larger lower bound the three capped lengths sum to 2:
        # either no cap binds, or the largest t/a_i reaches 1 first.
        q = [Fraction(1, a) for a in exponents]
        t = max(2 / sum(q), 1 / (sum(q) - max(q)))
        sides = [min(Fraction(1), t * r) for r in q]
        if sum(sides) != 2 or max(a*x for a, x in zip(exponents, sides)) != t:
            raise ArithmeticError("The proposed sides fail to attain the lower bound")
        # The three summands give (1-t) log2(d) <= log2(3).
        bound = 3 ** (1 / (1 - t)) if t < 1 else None
        rows.append({
            "exponents_AB_BC_CA": exponents,
            "sides_AB_BC_CA": [str(x) for x in sides],
            "optimum": str(t),
            "upper_bound_on_d": bound,
        })
    return {"half_perimeter": 1, "cases": rows}


def examples() -> dict[str, dict]:
    """Return fixed worked calculations for chapters 0, 4, 6 and 7."""
    cases = [
        ("triangle_cuts", 0, "13, 46", "Weight the three corner cuts and compare two ways to give C a copy.", _corner_cuts),
        ("shadow_width", 4, "28–29, 32", "Integrate the widths of the triangle and its midpoint triangle.", _shadow_width),
        ("wire_direct_sum", 4, "30–31", "Compare adjacent wires with their direct sum using interval cuts.", _wire_sum),
        ("parity_reader", 6, "46, 112", "Reveal parity at the apex of a unit equilateral triangle.", _parity),
        ("triangle_placement", 7, "47–48, 50, 113", "Optimize the bound on d, allowing collinear sites.", _placements),
    ]
    return {
        name: {"chapter": ch, "pages": pages, "description": desc, "result": run()}
        for name, ch, pages, desc, run in cases
    }
