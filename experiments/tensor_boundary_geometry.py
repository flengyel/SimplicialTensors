#!/usr/bin/env python3
"""Bounded certificates for the geometry of the existing tensor boundary.

The study separates exact local-restriction prices, integer/finite-field
calculations, and floating-point Hermitian diagnostics.  It does not evaluate
an arbitrary asymptotic spectral point.  All faces, degeneracies, boundaries,
and adjoints are supplied by the library.

Run with ``PYTHONPATH=src python experiments/tensor_boundary_geometry.py``.
The default output is results/tensor_boundary_geometry/runs/latest/summary.json
relative to this experiment's directory.  NumPy and SymPy are required.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from simplicial_tensors.adjoint_ops import bdry_adjoint, face_adjoint
from simplicial_tensors.tensor_geometry import (
    boundary_matrix,
    boundary_operator_tensor,
    diagonal_lift,
    exact_matrix_rank,
    fiber_euclidean_price,
    fiber_relation_tensor,
    fiber_sizes,
    flattening_ranks,
    hermitian_adjoint,
    hermitian_singular_values,
    incidence_matrix,
    integer_smith_invariants,
    matrix_archimedean_price,
)
from simplicial_tensors.tensor_ops import (
    bdry, cobdry, degen, face, hbdry, split_normalized, vbdry,
)


DEFAULT_SEED = 20261217
DEFAULT_SHAPES = ((1, 2), (3,), (2, 2), (3, 3), (3, 4), (2, 2, 2), (3, 3, 3))
PRIMES = (2, 3, 5)
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent
    / "results" / "tensor_boundary_geometry" / "runs" / "latest" / "summary.json"
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _outer_product(vectors: list[np.ndarray]) -> np.ndarray:
    result = vectors[0]
    for vector in vectors[1:]:
        result = np.multiply.outer(result, vector)
    return result


def _local_recovery(size: int, face_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Build deletion columns using face, and an integral split certificate."""
    identity = np.eye(size, dtype=np.int64)
    columns = []
    for index in range(face_count):
        deletion = np.column_stack([face(identity[:, j], index) for j in range(size)])
        columns.append(deletion.ravel())
    embedding = np.column_stack(columns)
    degree = face_count - 1
    recovery = np.zeros((face_count, size * (size - 1)), dtype=np.int64)
    recovery[0, 1] = 1
    for index in range(1, degree):
        recovery[index, index * size + index + 1] = 1
        recovery[index, (index - 1) * size + index] = -1
    recovery[degree, (degree - 1) * size + degree - 1] = 1
    return embedding, recovery


def _recover_choi(tensor: np.ndarray, recoveries: list[np.ndarray]) -> np.ndarray:
    result = tensor
    for axis, recovery in enumerate(recoveries):
        result = np.moveaxis(np.tensordot(recovery, result, axes=(1, axis)), 0, axis)
    return result


def _ancilla_witness(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Apply existing bdry to input slices, leaving local ancillas untouched."""
    order = len(shape)
    local_identities = [np.eye(size, dtype=np.int64).ravel() for size in shape]
    product_input = _outer_product(local_identities)
    interleaved_shape = tuple(size for dimension in shape for size in (dimension, dimension))
    inputs_then_ancillas = tuple(range(0, 2 * order, 2)) + tuple(range(1, 2 * order, 2))
    input_matrix = product_input.reshape(interleaved_shape).transpose(inputs_then_ancillas)
    input_matrix = input_matrix.reshape(math.prod(shape), math.prod(shape))
    output_shape = tuple(size - 1 for size in shape)
    output_matrix = np.zeros((math.prod(output_shape), math.prod(shape)), dtype=np.int64)
    for column in range(input_matrix.shape[1]):
        output_matrix[:, column] = bdry(input_matrix[:, column].reshape(shape), exact=True).ravel()
    site_pairs = tuple(index for axis in range(order) for index in (axis, order + axis))
    output = output_matrix.reshape(output_shape + shape).transpose(site_pairs)
    output = output.reshape(tuple((size - 1) * size for size in shape))
    return product_input, output


def _front_inclusion(shape: tuple[int, ...]) -> np.ndarray:
    """Matrix of the integral inclusion d_0^T into the specified shape."""
    coordinates = np.arange(math.prod(shape)).reshape(shape)
    kept = face(coordinates, 0).ravel()
    inclusion = np.zeros((coordinates.size, kept.size), dtype=np.int64)
    inclusion[kept, np.arange(kept.size)] = 1
    return inclusion


def operator_case(shape: tuple[int, ...]) -> dict[str, Any]:
    """Certify one small boundary operator over Z, Q, selected F_p, and C."""
    shape = tuple(shape)
    degree, order = min(shape) - 1, len(shape)
    matrix = boundary_matrix(shape)
    choi = boundary_operator_tensor(shape)
    gram = matrix @ matrix.T
    lower_hodge = (matrix.T @ matrix).astype(object)
    dimension = lower_hodge.shape[0]
    identity = np.eye(dimension, dtype=object)
    next_shape = tuple(size + 1 for size in shape)
    incoming = boundary_matrix(next_shape)
    _require(not np.any(matrix @ incoming), f"consecutive boundaries failed for {shape}")
    contraction = incoming @ _front_inclusion(next_shape) + _front_inclusion(shape) @ matrix
    _require(np.array_equal(contraction, identity), f"integral contraction failed for {shape}")
    full_hodge = lower_hodge + incoming @ incoming.T
    diagonal = [1 + len({i for i in index if i <= degree}) for index in np.ndindex(shape)]
    _require(np.array_equal(full_hodge, np.diag(diagonal)), f"full Hodge identity failed for {shape}")
    max_entry = int(np.max(np.abs(matrix), initial=0))
    _require(max_entry == int(degree > 0), f"coefficient norm failed for {shape}")
    eigenvalues = list(range(2, min(order, degree) + 2)) if degree else []
    polynomial = lower_hodge.copy()
    for eigenvalue in eigenvalues:
        polynomial = polynomial @ (lower_hodge - eigenvalue * identity)
    _require(not np.any(polynomial), f"Hodge polynomial failed for {shape}")
    multiplicities = {
        value: dimension - exact_matrix_rank(lower_hodge - value * identity)
        for value in (0, *eigenvalues)
    }
    _require(sum(multiplicities.values()) == dimension, f"incomplete Hodge spectrum for {shape}")
    _require(all(multiplicities[v] > 0 for v in eigenvalues), f"missing positive eigenvalue for {shape}")
    singular = hermitian_singular_values(matrix)
    numerical_norm = float(singular[0]) if singular.size else 0.0
    predicted_norm_squared = max(eigenvalues, default=0)
    norm_error = abs(numerical_norm**2 - predicted_norm_squared)
    _require(norm_error < 1e-10, f"boundary norm mismatch for {shape}")

    field_ranks = {
        "Q": exact_matrix_rank(matrix),
        **{f"F_{prime}": exact_matrix_rank(matrix, prime) for prime in PRIMES},
    }
    gram_ranks = {
        "Q": exact_matrix_rank(gram),
        **{f"F_{prime}": exact_matrix_rank(gram, prime) for prime in PRIMES},
    }
    result: dict[str, Any] = {
        "shape": list(shape),
        "simplicial_degree": degree,
        "boundary_matrix_shape": list(matrix.shape),
        "consecutive_boundaries_zero": True,
        "integral_contraction_identity": True,
        "maximum_absolute_entry": max_entry,
        "boundary_field_ranks": field_ranks,
        "boundary_smith_nonzero": list(integer_smith_invariants(matrix)),
        "gram_field_ranks": gram_ranks,
        "gram_smith_nonzero": list(integer_smith_invariants(gram)),
        "hodge": {
            "full_hodge_diagonal": diagonal,
            "exact_eigenvalue_multiplicities": [[value, multiplicities[value]] for value in multiplicities],
            "exact_annihilating_polynomial_zero": True,
            "operator_norm_squared_exact": predicted_norm_squared,
            "operator_norm_numerical": numerical_norm,
            "norm_squared_error": norm_error,
        },
    }
    if degree == 0:
        _require(not np.any(matrix) and choi.size == 0, "degree-zero boundary must be zero")
        result["choi"] = {
            "zero_operator": True,
            "exact_price": "-infinity",
            "normal_form_applies": False,
            "reason": "The repository uses the unaugmented boundary B_0 = 0.",
        }
        return result

    face_count = degree + 1
    local_pairs = [_local_recovery(size, face_count) for size in shape]
    recoveries = []
    for embedding, recovery in local_pairs:
        _require(np.array_equal(recovery @ embedding, np.eye(face_count, dtype=np.int64)),
                 "integral split recovery failed")
        recoveries.append(recovery)
    recovered = _recover_choi(choi, recoveries)
    reconstructed = np.zeros_like(choi)
    signed_diagonal = np.zeros((face_count,) * order, dtype=np.int64)
    for index in range(face_count):
        signed_diagonal[(index,) * order] = (-1) ** index
        reconstructed += (-1) ** index * _outer_product(
            [embedding[:, index] for embedding, _ in local_pairs]
        )
    _require(np.array_equal(recovered, signed_diagonal), "Choi face-label recovery failed")
    _require(np.array_equal(reconstructed, choi), "Choi face-label reconstruction failed")
    product_input, witness_output = _ancilla_witness(shape)
    _require(np.array_equal(witness_output, choi), "ancilla output differs from Choi tensor")
    _require(flattening_ranks(product_input) == (1,) * order, "ancilla input is not a product across sites")
    for prime in PRIMES:
        _require(np.array_equal(recovered % prime, signed_diagonal % prime),
                 "integral recovery failed after reduction")
    result["choi"] = {
        "zero_operator": False,
        "shape": list(choi.shape),
        "integral_split_recovery": True,
        "integral_reconstruction_from_face_label": True,
        "normal_form": f"shared face label of dimension {face_count}; signs absorbed locally",
        "local_deletion_family_ranks": [exact_matrix_rank(embedding) for embedding, _ in local_pairs],
        "single_axis_flattening_ranks": list(flattening_ranks(choi)),
        "single_axis_flattening_ranks_mod_prime": {
            str(prime): list(flattening_ranks(choi, prime)) for prime in PRIMES
        },
        "signed_diagonal_entries": [(-1) ** index for index in range(face_count)],
        "ancilla_input_product": True,
        "ancilla_output_equals_choi": True,
        "exact_price_formula": f"W(S) * log2({face_count})",
        "price_at_mean_width_one": math.log2(face_count) if order > 1 else None,
        "one_site_price": 0.0 if order == 1 else None,
        "sharpness_scope": "arbitrary local ancillas; boundary acts on original input subfactors only",
    }
    return result


def matrix_examples() -> dict[str, Any]:
    """Exact witnesses separating local faces from the alternating boundary."""
    source = np.diag([0, 1, 0])
    boundary = bdry(source, exact=True)
    horizontal, vertical = hbdry(source, exact=True), vbdry(source, exact=True)
    _require(np.array_equal(boundary, np.eye(2, dtype=int)), "rank-creation witness failed")
    _require(exact_matrix_rank(horizontal) == exact_matrix_rank(vertical) == 1,
             "one-axis boundary witness failed")
    doubled = degen(source, 1)
    _require(exact_matrix_rank(doubled) == 1, "degeneracy changed the matrix rank")
    scalar = np.ones((1, 1), dtype=int)
    alternating_degeneracy = cobdry(scalar, exact=True)
    boundary_adjoint = bdry_adjoint(scalar, (2, 2))
    _require(np.array_equal(alternating_degeneracy, np.ones((2, 2), dtype=int)), "cobdry witness failed")
    _require(np.array_equal(boundary_adjoint, np.diag([-1, 1])), "adjoint witness failed")
    _require(not np.any(bdry(boundary, exact=True)), "second boundary is nonzero")
    inserted = face_adjoint(np.eye(2), (3, 3), 1)
    expected_insertion = np.diag([1, 0, 1])
    _require(np.array_equal(inserted, expected_insertion), "zero-insertion witness failed")
    _require(exact_matrix_rank(expected_insertion) == 2, "zero insertion changed matrix rank")
    incidence = incidence_matrix((0, 0, 1))
    image = bdry(incidence, exact=True)
    boundary_of_gram = bdry(incidence @ incidence.T, exact=True)
    gram_of_boundary = image @ image.T
    _require(np.array_equal(image, [[-1, 1]]), "two-row incidence boundary changed")
    _require(np.array_equal(boundary_of_gram, [[-1]]), "negative Gram boundary witness failed")
    _require(np.array_equal(gram_of_boundary, [[2]]), "Gram of incidence boundary changed")
    return {
        "gram_noncommutation": {
            "incidence": incidence.tolist(),
            "boundary": image.tolist(),
            "boundary_of_gram": boundary_of_gram.tolist(),
            "gram_of_boundary": gram_of_boundary.tolist(),
        },
        "nonmonotonicity": {
            "input": source.tolist(), "boundary": boundary.tolist(),
            "input_rank_exact": 1, "boundary_rank_exact": 2,
            "input_two_site_price_bits": 0.0, "boundary_two_site_price_bits": 1.0,
            "face_ranks_exact": [exact_matrix_rank(face(source, index)) for index in range(3)],
            "refined_sum_bound_is_attained": True, "second_boundary_zero": True,
        },
        "one_axis_boundaries": {
            "horizontal": horizontal.tolist(), "vertical": vertical.tolist(),
            "ranks_exact": [1, 1], "prices_bits": [0.0, 0.0],
            "reason": "hbdry and vbdry each act on one tensor factor only",
        },
        "degeneracy": {
            "rank_exact": 1, "price_bits": 0.0,
            "frobenius_norm_squared_before": 1, "frobenius_norm_squared_after": int(np.sum(doubled**2)),
            "zero_insertion_rank_exact": 2,
        },
        "cobdry_is_not_boundary_adjoint": {
            "input": scalar.tolist(), "cobdry": alternating_degeneracy.tolist(),
            "boundary_adjoint": boundary_adjoint.astype(int).tolist(),
            "ranks_exact": [1, 2], "two_site_prices_bits": [0.0, 1.0],
        },
    }


def ordered_fiber_examples() -> dict[str, Any]:
    """Check faces, the diagonal lift, and dependence on label order."""
    labels = (0, 1, 2, 1)
    incidence = incidence_matrix(labels)
    tensor = fiber_relation_tensor(labels)
    sizes = fiber_sizes(labels)
    records = []
    for index in range(min(tensor.shape)):
        tensor_face = face(tensor, index)
        incidence_face = face(incidence, index)
        _require(np.array_equal(tensor_face, diagonal_lift(incidence_face)), "face/lift identity failed")
        actual = tuple(int(value) for value in tensor_face.sum(axis=(1, 2)))
        expected = tuple(sizes[y] - int(labels[index] == y) for y in range(len(sizes)) if y != index)
        _require(actual == expected, "fiber face cardinalities differ")
        records.append({
            "face_index": index, "surviving_fiber_sizes_including_zero": list(actual),
            "exact_price_bits": fiber_euclidean_price(tuple(value for value in actual if value)),
            "face_commutes_with_diagonal_lift": True,
        })
    tensor_boundary = bdry(tensor, exact=True)
    incidence_boundary = bdry(incidence, exact=True)
    _require(np.array_equal(tensor_boundary, diagonal_lift(incidence_boundary)), "boundary/lift identity failed")
    _require(np.array_equal(incidence_boundary, [[1, 0, 1], [0, 1, 1]]), "fiber boundary witness changed")
    original_gram = incidence @ incidence.T
    gram_after = incidence_boundary @ incidence_boundary.T
    boundary_of_gram = bdry(original_gram, exact=True)
    _require(not np.array_equal(gram_after, boundary_of_gram), "Gram/boundary mismatch disappeared")
    _require(not np.array_equal(degen(tensor, 1), diagonal_lift(degen(incidence, 1))),
             "degeneracy unexpectedly commuted with the diagonal lift")
    original_smith = integer_smith_invariants(original_gram)
    after_smith = integer_smith_invariants(gram_after)
    boundary_gram_smith = integer_smith_invariants(boundary_of_gram)

    # Commuting with all faces preserves Moore kernels.  It need not commute
    # with the Moore projection, which also uses degeneracies.
    normalized_source = np.zeros((3, 4), dtype=int)
    normalized_source[1, 2] = normalized_source[2, 1] = 1
    normalized_lift = diagonal_lift(normalized_source)
    _require(np.array_equal(split_normalized(normalized_source)[0], normalized_source),
             "source Moore-kernel witness failed")
    _require(np.array_equal(split_normalized(normalized_lift)[0], normalized_lift),
             "lift did not preserve the Moore kernel")
    _require(np.array_equal(face(normalized_lift, 0), diagonal_lift(face(normalized_source, 0))),
             "normalized differential did not commute with the diagonal lift")
    degenerate_source = degen(np.ones((1, 1), dtype=int), 0)
    lifted_degenerate = diagonal_lift(degenerate_source)
    normalized_degenerate = split_normalized(degenerate_source)[0]
    normalized_lifted_degenerate = split_normalized(lifted_degenerate)[0]
    _require(not np.any(normalized_degenerate) and np.any(normalized_lifted_degenerate),
             "normalization-projection mismatch disappeared")

    # This covector is over Q/C; its last nonzero coefficient is 2.
    contracted = np.tensordot(np.array([1, 1]), tensor_boundary, axes=(0, 0))
    _require(exact_matrix_rank(contracted) == 3, "three-dimensional wire restriction failed")
    relabelled = (0, 2, 1, 2)
    relabelled_tensor = fiber_relation_tensor(relabelled)
    relabelled_boundary = bdry(relabelled_tensor, exact=True)
    expected = np.zeros((2, 3, 3), dtype=int)
    expected[1, 0, 0] = expected[0, 1, 1] = 1
    _require(np.array_equal(relabelled_boundary, expected), "relabelled diagonal witness changed")
    price = fiber_euclidean_price(sizes)
    _require(abs(price - fiber_euclidean_price(fiber_sizes(relabelled))) < 1e-12,
             "input price changed under relabeling")
    lower_bound = (2 / 3) * math.log2(3)
    _require(lower_bound > 1, "strict boundary-price separation failed")
    return {
        "labels": list(labels), "factor_order": ["core", "object", "object"],
        "fiber_sizes": list(sizes), "input_exact_price_bits": price,
        "placement": {"mean_width": 1.0, "all_three_distances": 2 / 3},
        "faces": records,
        "incidence_boundary": incidence_boundary.tolist(),
        "boundary_commutes_with_diagonal_lift": True,
        "degeneracy_commutes_with_diagonal_lift": False,
        "diagonal_lift_scope": "semisimplicial / unnormalized chain map; not a simplicial map",
        "normalization": {
            "moore_kernel_preserved": True,
            "moore_differential_d0_commutes": True,
            "moore_projection_commutes": False,
            "degenerate_source": degenerate_source.tolist(),
            "source_moore_projection": normalized_degenerate.tolist(),
            "lift_moore_projection": normalized_lifted_degenerate.tolist(),
            "descends_to_degenerate_quotient": False,
        },
        "boundary_single_axis_flattening_ranks": list(flattening_ranks(tensor_boundary)),
        "boundary_price": {
            "exact_value_claimed": False,
            "lower_bound_bits": lower_bound, "upper_bound_bits": math.log2(3),
            "lower_bound_witness": "contract core with (1,1), obtaining diag(1,1,2) over Q/C",
            "upper_bound_witness": "three nonzero pure summands",
        },
        "original_gram": original_gram.tolist(),
        "original_gram_smith": list(original_smith),
        "original_gram_cokernel_torsion": [value for value in original_smith if value > 1],
        "gram_after_boundary": gram_after.tolist(),
        "boundary_after_gram": boundary_of_gram.tolist(),
        "gram_after_boundary_smith": list(after_smith),
        "boundary_after_gram_smith": list(boundary_gram_smith),
        "gram_after_boundary_cokernel_torsion": [value for value in after_smith if value > 1],
        "boundary_after_gram_cokernel_torsion": [value for value in boundary_gram_smith if value > 1],
        "relabeling": {
            "labels": list(relabelled), "same_input_fiber_histogram": True,
            "boundary_single_axis_flattening_ranks": list(flattening_ranks(relabelled_boundary)),
            "boundary_exact_price_bits": 1.0,
            "strict_boundary_price_separation_proved": True,
        },
    }


def hermitian_checks(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Seeded complex adjoint identities and one weighted-metric comparison."""
    rng = np.random.default_rng(seed)
    shape = (3, 4)
    output_shape = tuple(size - 1 for size in shape)
    source = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    target = rng.normal(size=output_shape) + 1j * rng.normal(size=output_shape)
    face_errors = []
    for index in range(min(shape)):
        left = np.vdot(face(source, index), target)
        right = np.vdot(source, face_adjoint(target, shape, index))
        face_errors.append(float(abs(left - right) / (1 + abs(left) + abs(right))))
    left, right = np.vdot(bdry(source), target), np.vdot(source, bdry_adjoint(target, shape))
    boundary_error = float(abs(left - right) / (1 + abs(left) + abs(right)))
    matrix = boundary_matrix(shape)
    dense_error = float(np.max(np.abs(bdry_adjoint(target, shape).ravel() - matrix.T @ target.ravel())))

    domain_dimension, codomain_dimension = matrix.shape[1], matrix.shape[0]
    a = rng.normal(size=(domain_dimension, domain_dimension)) + 1j * rng.normal(size=(domain_dimension, domain_dimension))
    b = rng.normal(size=(codomain_dimension, codomain_dimension)) + 1j * rng.normal(size=(codomain_dimension, codomain_dimension))
    domain_metric = np.eye(domain_dimension) + a.conj().T @ a / domain_dimension
    codomain_metric = np.eye(codomain_dimension) + b.conj().T @ b / codomain_dimension
    adjoint = hermitian_adjoint(matrix, domain_metric, codomain_metric)
    u, v = source.ravel(), target.ravel()
    weighted_left = np.vdot(matrix @ u, codomain_metric @ v)
    weighted_right = np.vdot(u, domain_metric @ (adjoint @ v))
    weighted_error = float(abs(weighted_left - weighted_right) / (1 + abs(weighted_left) + abs(weighted_right)))
    _require(max(*face_errors, boundary_error, dense_error, weighted_error) < 1e-10,
             "complex adjoint identity exceeded tolerance")

    residual = bdry(source)
    before = float(np.vdot(residual, residual).real / 2)
    norm_squared = min(len(shape), min(shape) - 1) + 1
    step = 0.5 / norm_squared
    updated = source - step * bdry_adjoint(residual, shape)
    new_residual = bdry(updated)
    after = float(np.vdot(new_residual, new_residual).real / 2)
    _require(after < before, "adjoint descent did not reduce boundary energy")
    return {
        "seed": seed, "shape": list(shape), "tolerance": 1e-10,
        "face_adjoint_relative_errors": face_errors,
        "boundary_adjoint_relative_error": boundary_error,
        "library_vs_dense_adjoint_max_error": dense_error,
        "weighted_metric_adjoint_relative_error": weighted_error,
        "weighted_metric_operator_norm_numerical": float(hermitian_singular_values(matrix, domain_metric, codomain_metric)[0]),
        "matrix_local_archimedean_price_nats": matrix_archimedean_price(matrix),
        "weighted_matrix_local_archimedean_price_nats": matrix_archimedean_price(
            matrix, domain_metric=domain_metric, codomain_metric=codomain_metric,
        ),
        "matrix_price_scope": "linearized B as a two-site matrix; not the multipartite Choi spectral price",
        "descent_step": step, "boundary_energy_before": before, "boundary_energy_after": after,
    }


def run_study(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run the fixed small certificate set without writing files."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return {
        "experiment": "tensor_boundary_geometry", "schema_version": 1,
        "config": {"seed": int(seed), "shapes": [list(shape) for shape in DEFAULT_SHAPES], "primes": list(PRIMES)},
        "interpretation": {
            "exact": "integral contraction, rational/finite-field ranks, Smith factors, Choi split maps, full Hodge identity and lower Hodge polynomial",
            "floating": "Hermitian diagnostics and numerical evaluation of stated closed logarithmic formulas",
            "spectral_price_units": "base-two units; W=1 unless a one-site placement is stated",
            "matrix_local_price_units": "natural logarithms; separate Hermitian local invariant",
            "general_boundary_price_evaluator": False,
        },
        "operator_cases": [operator_case(shape) for shape in DEFAULT_SHAPES],
        "matrix_examples": matrix_examples(),
        "ordered_fibers": ordered_fiber_examples(),
        "hermitian": hermitian_checks(int(seed)),
        "all_checks_passed": True,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    result = run_study(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {len(result['operator_cases'])} boundary shapes; wrote {args.output}")
    return result


if __name__ == "__main__":
    main()
