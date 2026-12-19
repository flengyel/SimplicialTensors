"""Worked examples on local linear maps, cut ranks and interpolation.

Run with the arithmetic tensor geometry experiment. All coordinates below
are exact over Q unless a reduction modulo two is explicitly requested.
We number the basis vectors from zero and group independent indices by site.
The output records the local maps or the numerical invariants they certify.
"""

from collections import Counter
from itertools import permutations, product

import numpy as np
import sympy as sp

from simplicial_tensors.tensor_geometry import exact_matrix_rank, flattening_ranks
from simplicial_tensors.tensor_ops import bdry


def _diagonal(d):
    tensor = np.zeros((d, d, d), dtype=int)
    i = np.arange(d)
    tensor[i, i, i] = 1
    return tensor


def _middle_site():
    # Axes are A, B, C. The two bits at B form the index 2*i + j.
    wires = np.einsum("ia,bj->iabj", np.eye(2, dtype=int), np.eye(2, dtype=int))
    wires = wires.reshape(2, 4, 2)
    agreement = np.array([[1, 0, 0, 0], [0, 0, 0, 1]])
    shared = np.einsum("ab,ibj->iaj", agreement, wires)
    np.testing.assert_array_equal(shared, _diagonal(2))
    return {
        "middle_map": agreement.tolist(),
        "wire_ranks": list(flattening_ranks(wires)),
        "shared_ranks": list(flattening_ranks(shared)),
    }


def _contraction():
    row = np.array([1, 0, -1, 2])
    contracted = _diagonal(4) @ row
    # Retain three coordinates, then rescale the rows over Q.
    keep = sp.eye(4)[[0, 2, 3], :]
    left = sp.diag(1, -1, sp.Rational(1, 2)) * keep
    recovered = left * sp.Matrix(contracted) * keep.T
    if recovered != sp.eye(3):
        raise ArithmeticError("The two local maps failed to recover the identity")
    return {
        "contracted": contracted.tolist(),
        "rank_Q": exact_matrix_rank(contracted),
        "rank_F2": exact_matrix_rank(contracted, modulus=2),
        "recovered_Q": np.array(recovered, dtype=int).tolist(),
    }


def _triangle():
    # Independent binary labels x on AB, y on BC and z on CA.
    triangle = np.zeros((4, 4, 4), dtype=int)
    for x, y, z in product(range(2), repeat=3):
        triangle[2 * x + z, 2 * x + y, 2 * y + z] = 1
    return triangle


def _matching_cuts():
    triangle = _triangle()
    shared = _diagonal(4)
    return {
        "triangle_ranks": list(flattening_ranks(triangle)),
        "shared_ranks": list(flattening_ranks(shared)),
        "triangle_support": int(np.count_nonzero(triangle)),
        "shared_support": int(np.count_nonzero(shared)),
    }


def _boundary_orbit():
    """Additional experiment using the two inputs from Problem 2.5.

    The diagonal boundary depends on the order at each site. Summing over
    all independent orders makes the histogram invariant under permutations
    of the three bases separately. Each permutation triple counts once,
    even when different triples produce the same array.
    """
    results = {}
    for name, tensor in (("triangle", _triangle()), ("shared", _diagonal(4))):
        counts = Counter()
        for orders in product(permutations(range(4)), repeat=3):
            permuted = tensor[np.ix_(*orders)]
            boundary = bdry(permuted, exact=True)
            counts[int(np.sum(boundary * boundary))] += 1
        results[name] = {
            "initial_boundary_ranks": list(flattening_ranks(bdry(tensor, exact=True))),
            "permutation_triples": sum(counts.values()),
            "zero_boundaries": counts[0],
            "min_norm_squared": min(counts),
            "squared_norm_counts": [[k, counts[k]] for k in sorted(counts)],
        }
    return results


def _bit_sum():
    # Each column is the image of one basis vector of the three-way diagonal.
    inputs = np.array([[1, 1, 0], [1, 0, 1]])
    outputs = np.array([[0, 1, 0], [1, -1, -1], [0, 0, 1]])
    tensor = np.einsum("il,jl,kl->ijk", inputs, inputs, outputs)
    target = np.eye(3, dtype=int)[np.indices((2, 2)).sum(axis=0)]
    np.testing.assert_array_equal(tensor, target)
    # Every two coordinates of a valid triple determine the third. Hence a
    # box contained in the support has just one element. Nonnegative terms
    # cannot cancel, so each such term supplies at most one occupied entry.
    support = np.argwhere(tensor)
    for axis in range(3):
        projection = np.delete(support, axis, axis=1)
        if len(np.unique(projection, axis=0)) != len(support):
            raise ArithmeticError("Two coordinates did not determine the third")
    return {
        "input_map": inputs.tolist(),
        "output_map": outputs.tolist(),
        "signed_terms": outputs.shape[1],
        "output_cut_rank": flattening_ranks(tensor)[2],
        "nonnegative_terms": len(support),
    }


def _three_digit_sum():
    # Problem 3.4 with d=3. At each input, column l is (1,t_l,t_l^2).
    # At the output the same column index gives the coefficients of L_l.
    nodes = list(range(-3, 4))
    vandermonde = sp.Matrix([[t**k for k in range(7)] for t in nodes])
    inputs = vandermonde[:, :3].T
    outputs = vandermonde.inv()
    table = np.zeros((3, 3, 3, 7), dtype=int)
    for i, j, k in product(range(3), repeat=3):
        rows = zip(inputs.row(i), inputs.row(j), inputs.row(k))
        values = sp.Matrix([a * b * c for a, b, c in rows])
        column = outputs * values
        if column != sp.eye(7)[:, i + j + k]:
            raise ArithmeticError("Interpolation failed at a basis triple")
        table[i, j, k] = list(column)
    return {
        "nodes": nodes,
        "flattening_ranks": list(flattening_ranks(table)),
        "output_multiplicities": table.sum(axis=(0, 1, 2)).tolist(),
    }


def _w_tensor():
    # Swapping the output slices of truncated addition produces W.
    truncated = np.array([[[1, 0], [0, 1]], [[0, 1], [0, 0]]])
    w = truncated[:, :, ::-1]
    a, b = sp.symbols("a b")
    pencil = a * sp.Matrix(truncated[:, :, 0]) + b * sp.Matrix(truncated[:, :, 1])
    # The pencil contains one rank-one line. A two-term decomposition
    # would span it with two rank-one matrices, since the output rank is 2.
    if pencil.det() != -b**2 or flattening_ranks(w)[2] != 2:
        raise ArithmeticError("The rank obstruction for W failed")
    return w


def _two_copies():
    w = _w_tensor()
    points = list(range(1, 8))
    # F(t) = (e_0 + t e_1)^tensor3 - e_0^tensor3. The desired square
    # occurs at degree two of F(t) tensor F(t), a polynomial of degree six.
    samples = []
    for t in points:
        v = np.array([1, t])
        ft = np.einsum("i,j,k->ijk", v, v, v)
        ft[0, 0, 0] -= 1
        samples.append(np.kron(ft, ft).ravel().tolist())
    vandermonde = sp.Matrix([[t**k for k in range(7)] for t in points])
    weights = vandermonde.inv().row(2)
    degree_two = weights * sp.Matrix(samples)
    expected = np.kron(w, w)
    if degree_two != sp.Matrix([expected.ravel().tolist()]):
        raise ArithmeticError("Two-copy coefficient extraction failed")
    return {
        "sample_points": points,
        "degree_two_weights": [str(c) for c in weights],
        "W_flattening_ranks": list(flattening_ranks(w)),
        "W_tensor_rank": int(np.count_nonzero(w)),
        "two_copy_shape": list(expected.shape),
        "two_copy_support": int(np.count_nonzero(expected)),
    }


def examples() -> dict[str, dict]:
    """Return experiments keyed by topic, with printed book page numbers."""
    cases = [
        ("middle_site", 1, "17, 19",
         "Test equality of two binary wires at B over Q.", _middle_site),
        ("contraction", 1, "18",
         "Contract a diagonal tensor over Q and reduce modulo 2.", _contraction),
        ("matching_cuts", 2, "22",
         "Compare the three singleton cuts of two tensors over Q.", _matching_cuts),
        ("boundary_orbit", 2, "22, 108",
         ("Additional experiment on Problem 2.5. Enumerate independent basis "
         "permutations and compute the integer boundaries."), _boundary_orbit),
        ("bit_sum", 3, "23–24",
         "Compute bit addition with signed or nonnegative real maps.", _bit_sum),
        ("three_digit_sum", 3, "27",
         "Add three ternary digits by interpolation over Q.", _three_digit_sum),
        ("two_copies", 5, "35–37",
         "Recover two copies of W from seven rational samples.", _two_copies),
    ]
    return {
        name: {
            "chapter": chapter,
            "pages": pages,
            "description": description,
            "result": compute(),
        }
        for name, chapter, pages, description, compute in cases
    }
