"""Computable tensor geometries for finite fibers and diagonal boundaries.

Closed price formulas apply to relation tensors, matrix multiplication
blocks, matrices, and diagonal operators. This module does not evaluate an
arbitrary asymptotic spectral point. Exact integer/rational invariants are
separate from floating-point Hermitian singular values and logarithms.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
import math
import operator
import sys

import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

from .chain_complex import ExactField
from .tensor_ops import bdry


def _integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not a Boolean")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc


def _labels(labels: Sequence[int]) -> tuple[int, ...]:
    values = tuple(_integer(value, "fiber label") for value in labels)
    if not values or min(values) < 0:
        raise ValueError("supply a nonempty list of nonnegative fiber labels")
    if len(set(values)) != max(values) + 1:
        raise ValueError("fiber labels must occupy every label from zero to their maximum")
    return values


def _sizes(sizes: Sequence[int]) -> tuple[int, ...]:
    values = tuple(_integer(value, "fiber size") for value in sizes)
    if any(value <= 0 for value in values):
        raise ValueError("fiber sizes must be positive")
    return values


def _shape(shape: Sequence[int]) -> tuple[int, ...]:
    values = tuple(_integer(value, "axis length") for value in shape)
    if not values or min(values) < 1:
        raise ValueError("shape must have nonempty positive axes")
    return values


def _logsumexp(values: Sequence[float]) -> float:
    if not values:
        return -math.inf
    largest = max(values)
    return largest + math.log(math.fsum(math.exp(value - largest) for value in values))


def fiber_sizes(labels: Sequence[int]) -> tuple[int, ...]:
    """Return cardinalities in target-label order for a finite surjection."""
    values = _labels(labels)
    counts = Counter(values)
    return tuple(counts[label] for label in range(max(values) + 1))


def fiber_histogram(labels: Sequence[int]) -> dict[int, int]:
    """Return {fiber cardinality: number of fibers}."""
    return dict(sorted(Counter(fiber_sizes(labels)).items()))


def incidence_matrix(labels: Sequence[int]) -> np.ndarray:
    """Return the integer matrix P[y,x] = [labels[x] == y]."""
    values = _labels(labels)
    result: np.ndarray = np.zeros((max(values) + 1, len(values)), dtype=np.int64)
    result[np.array(values), np.arange(len(values))] = 1
    return result


def fiber_relation_tensor(labels: Sequence[int]) -> np.ndarray:
    """Return T[y,x,x] = [labels[x] == y], with the core factor first.

    This is a dense reference construction of size q*N*N. Use fiber sizes
    directly for large enumerations.
    """
    return diagonal_lift(incidence_matrix(labels))


def diagonal_lift(matrix) -> np.ndarray:
    """Embed M as D(M)[y,x,x'] = M[y,x] delta[x,x'].

    The lift commutes with diagonal faces and unnormalized boundaries.
    It does not commute with coordinate-duplication degeneracies.
    Array dtypes are preserved. Integer sequences that would be promoted
    to floating point are lifted with exact object coefficients.
    """
    source = np.asarray(matrix)
    if source.ndim != 2:
        raise ValueError("diagonal_lift needs a matrix")
    if source.dtype.kind == "f" and not isinstance(matrix, np.ndarray):
        # NumPy can infer float64 from a mixture of signed and unsigned integers.
        original = np.asarray(matrix, dtype=object)
        if all(isinstance(value, (int, np.integer)) for value in original.flat):
            source = original
    rows, columns = source.shape
    result = np.zeros((rows, columns, columns), dtype=source.dtype)
    indices = np.arange(columns)
    result[:, indices, indices] = source
    return result


def fiber_gram(labels: Sequence[int], weights=None) -> np.ndarray:
    """Return the counting Gram, or a Gram with positive atom masses.

    A weight is a mass w_x, not an amplitude: the weighted incidence has
    amplitude sqrt(w_x). With weights=None the returned diagonal is integer.
    """
    values = _labels(labels)
    if weights is None:
        return np.diag(fiber_sizes(values))
    raw = np.asarray(weights)
    if np.iscomplexobj(raw) or (raw.dtype.kind == "O" and any(np.iscomplexobj(w) for w in raw.flat)):
        raise ValueError("atom masses must be positive real numbers")
    masses = raw.astype(float, copy=False)
    if masses.shape != (len(values),) or not np.all(np.isfinite(masses)):
        raise ValueError("weights must be one finite real mass per object")
    if np.any(masses <= 0):
        raise ValueError("atom masses must be positive")
    totals = np.bincount(values, weights=masses, minlength=max(values) + 1)
    if not np.all(np.isfinite(totals)):
        raise OverflowError("fiber mass exceeds the floating-point range")
    return np.diag(totals)


def fiber_averaging_projection(labels: Sequence[int]) -> np.ndarray:
    """Return the numerical orthogonal projector onto fiber-constant vectors."""
    incidence = incidence_matrix(labels)
    sizes = np.array(fiber_sizes(labels), dtype=float)
    return incidence.T @ (incidence / sizes[:, None])


def fiber_moment(sizes: Sequence[int], alpha: float) -> float:
    """Evaluate sum r**alpha; the empty family has moment zero."""
    values = _sizes(sizes)
    exponent = float(alpha)
    if not math.isfinite(exponent):
        raise ValueError("alpha must be finite")
    if exponent == 0:
        return float(len(values))
    # A base can exceed binary64 even when its fractional power fits.
    return math.fsum(
        value ** exponent if value <= sys.float_info.max else math.exp(exponent * math.log(value))
        for value in values
    )


def fiber_euclidean_price(
    sizes: Sequence[int], *, mean_width: float = 1.0, wire_distance: float = 2 / 3,
) -> float:
    """Return W*log2(sum r**(d/W)) for a three-site relation tensor.

    W is normalized mean width, d is the distance between the object
    factors, and 0 <= d <= W. All coincident sites have price zero on a
    nonzero tensor; an empty fiber family represents the zero tensor.
    """
    values = _sizes(sizes)
    width, distance = float(mean_width), float(wire_distance)
    if not all(math.isfinite(value) for value in (width, distance)):
        raise ValueError("site parameters must be finite")
    if width < 0 or not 0 <= distance <= width:
        raise ValueError("site parameters require 0 <= wire_distance <= mean_width")
    if not values:
        return -math.inf
    if width == 0:
        return 0.0
    return width * _logsumexp([distance / width * math.log(r) for r in values]) / math.log(2)


def fiber_multiplication_price(sizes: Sequence[int], *, mean_width: float = 1.0) -> float:
    """Price of multiplication in the product of Mat_r, in base-two units."""
    values = _sizes(sizes)
    width = float(mean_width)
    if not math.isfinite(width) or width < 0:
        raise ValueError("mean_width must be finite and nonnegative")
    if not values:
        return -math.inf
    return width * _logsumexp([2 * math.log(r) for r in values]) / math.log(2)


def diagonal_smith_invariants(diagonal: Sequence[int]) -> tuple[int, ...]:
    """Smith invariant factors of a positive integral diagonal, including 1s."""
    values = _sizes(diagonal)
    factors = [sp.factorint(value) for value in values]
    primes = sorted({int(prime) for factor in factors for prime in factor})
    answer = [1] * len(values)
    for prime in primes:
        for index, exponent in enumerate(sorted(int(factor.get(prime, 0)) for factor in factors)):
            answer[index] *= prime ** exponent
    return tuple(answer)


def integer_smith_invariants(matrix) -> tuple[int, ...]:
    """Return nonzero Smith factors, including units, of an integer matrix."""
    source = ExactField().matrix(matrix)
    if any(entry.is_Integer is not True for entry in source):
        raise TypeError("Smith invariants require exact integer entries")
    if not source.rows or not source.cols:
        return ()
    smith = smith_normal_form(source, domain=sp.ZZ)
    return tuple(abs(int(smith[i, i])) for i in range(min(smith.shape)) if smith[i, i])


def exact_matrix_rank(matrix, modulus: int | None = None) -> int:
    """Exact rank over Q or F_p using the repository coefficient backend."""
    return ExactField(modulus).rank(matrix)


def flattening_ranks(tensor, modulus: int | None = None) -> tuple[int, ...]:
    """Return exact single-axis flattening ranks; these are not tensor rank."""
    field = ExactField(modulus)
    array = np.asarray(tensor, dtype=object)
    if array.ndim == 0:
        raise ValueError("a tensor must have at least one axis")
    if array.size == 0:
        return (0,) * array.ndim
    return tuple(
        field.rank(np.moveaxis(array, axis, 0).reshape(array.shape[axis], -1))
        for axis in range(array.ndim)
    )


def boundary_matrix(shape: Sequence[int], *, max_entries: int = 1_000_000) -> np.ndarray:
    """Linearize existing bdry on coordinate units, for small reference cases."""
    dimensions = _shape(shape)
    rows = math.prod(size - 1 for size in dimensions)
    columns = math.prod(dimensions)
    limit = _integer(max_entries, "max_entries")
    if limit < 0 or rows * columns > limit:
        raise ValueError("dense boundary matrix exceeds max_entries")
    result: np.ndarray = np.zeros((rows, columns), dtype=np.int64)
    if rows == 0:
        return result
    for column in range(columns):
        basis: np.ndarray = np.zeros(columns, dtype=np.int64)
        basis[column] = 1
        result[:, column] = bdry(basis.reshape(dimensions), exact=True).ravel()
    return result


def boundary_operator_tensor(shape: Sequence[int], *, max_entries: int = 1_000_000) -> np.ndarray:
    """Group each output/input pair of the boundary operator at one site.

    This is the operator (Choi) tensor. The boundary acts on the original
    input subfactors only, not on enlarged axes that include local ancillas.
    """
    dimensions = _shape(shape)
    axes = len(dimensions)
    matrix = boundary_matrix(dimensions, max_entries=max_entries)
    expanded = matrix.reshape(tuple(size - 1 for size in dimensions) + dimensions)
    interleaving = tuple(index for axis in range(axes) for index in (axis, axes + axis))
    return expanded.transpose(interleaving).reshape(tuple(size * (size - 1) for size in dimensions))


def _metric(metric, size: int, name: str) -> np.ndarray:
    result = np.eye(size, dtype=complex) if metric is None else np.asarray(metric, dtype=complex)
    if result.shape != (size, size) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite square matrix of the required size")
    # Measure skew relative to the lengths of the two basis vectors. A
    # fixed absolute tolerance can accept a predominantly imaginary diagonal.
    lengths = np.sqrt(np.abs(result.diagonal().real))
    if np.any(np.abs(result - result.conj().T) > 1e-12 * np.outer(lengths, lengths)):
        raise ValueError(f"{name} must be Hermitian")
    # Cholesky uses the lower triangle and real diagonal. Use the same
    # Hermitian matrix for the adjoint solve in the presence of roundoff.
    if not np.array_equal(result, result.conj().T):
        lower = np.tril(result, -1)
        result = lower + lower.conj().T + np.diag(result.diagonal().real)
    try:
        np.linalg.cholesky(result)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{name} must be positive definite") from exc
    return result


def hermitian_adjoint(matrix, domain_metric=None, codomain_metric=None) -> np.ndarray:
    """Return G_domain^-1 M* G_codomain, using positive Hermitian metrics."""
    source = np.asarray(matrix, dtype=complex)
    if source.ndim != 2 or not np.all(np.isfinite(source)):
        raise ValueError("matrix must be a finite two-dimensional array")
    domain = _metric(domain_metric, source.shape[1], "domain_metric")
    codomain = _metric(codomain_metric, source.shape[0], "codomain_metric")
    return np.linalg.solve(domain, source.conj().T @ codomain)


def hermitian_singular_values(matrix, domain_metric=None, codomain_metric=None) -> np.ndarray:
    """Numerical singular values after isometric orthonormalization."""
    source = np.asarray(matrix, dtype=complex)
    if source.ndim != 2 or not np.all(np.isfinite(source)):
        raise ValueError("matrix must be a finite two-dimensional array")
    domain = _metric(domain_metric, source.shape[1], "domain_metric")
    codomain = _metric(codomain_metric, source.shape[0], "codomain_metric")
    domain_root = np.linalg.cholesky(domain).conj().T
    codomain_root = np.linalg.cholesky(codomain).conj().T
    orthonormal = np.linalg.solve(domain_root.T, (codomain_root @ source).T).T
    return np.linalg.svd(orthonormal, compute_uv=False)


def _local_price(logs: Sequence[float], distance: float, lam: float, *, archimedean: bool) -> float:
    """Combine log norms at scale distance + lam/2 (infinite) or distance (finite)."""
    if not logs:
        return -math.inf
    largest = max(logs)
    if not archimedean and distance == 0:
        return lam * largest

    # Center before scaling. For very small distances the ratio can be
    # infinite, but every maximal term still contributes exactly one.
    ratio = 1 / (distance / lam + 0.5) if archimedean else lam / distance
    # Leave one maximizer out of the sum to retain small positive tails.
    pivot = logs.index(largest)
    tail = math.fsum(
        1.0 if value == largest else math.exp((value - largest) * ratio)
        for i, value in enumerate(logs) if i != pivot
    )
    correction = math.log1p(tail) if tail < 1 else math.log(1 + tail)
    # Factor out the larger multiplier before combining opposite signs.
    # This also avoids forming distance + lam/2 at the limits of binary64.
    coefficient = largest + correction / 2 if archimedean else largest
    if not correction or not coefficient:
        return lam * coefficient + distance * correction
    if distance > lam:
        return distance * (lam / distance * coefficient + correction)
    return lam * (coefficient + distance / lam * correction)


def matrix_archimedean_price(
    matrix, *, distance: float = 1.0, lam: float = 2.0,
    domain_metric=None, codomain_metric=None, rank_tolerance: float | None = None,
) -> float:
    """Numerical matrix local price, in natural logarithms.

    Small singular values are removed at an explicit absolute tolerance;
    the default is max(shape)*eps*largest_singular_value. This numerical
    rank convention must not be used to certify arithmetic rank.
    """
    length, coefficient = float(distance), float(lam)
    if not math.isfinite(length) or length < 0 or not math.isfinite(coefficient) or coefficient <= 0:
        raise ValueError("distance must be nonnegative and lam positive, both finite")
    singular = hermitian_singular_values(matrix, domain_metric, codomain_metric)
    tolerance = (max(np.shape(matrix), default=0) * np.finfo(float).eps * singular[0]
                 if rank_tolerance is None and singular.size else 0.0)
    if rank_tolerance is not None:
        tolerance = float(rank_tolerance)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("rank_tolerance must be finite and nonnegative")
    positive = singular[singular > tolerance]
    logs = [math.log(float(value)) for value in positive]
    return _local_price(logs, length, coefficient, archimedean=True)


def _rational(value) -> Fraction:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("arithmetic values must be exact rational scalars")
    scalar = ExactField().scalar(value)
    return Fraction(int(scalar.p), int(scalar.q))


def _prime(value) -> int:
    prime = _integer(value, "prime")
    if not sp.isprime(prime):
        raise ValueError("prime must be a prime integer")
    return prime


def p_adic_valuation(value, prime: int) -> int:
    """Exact normalized valuation of a nonzero rational number."""
    prime = _prime(prime)
    rational = _rational(value)
    if rational == 0:
        raise ValueError("zero has no finite p-adic valuation")
    numerator, denominator = abs(rational.numerator), rational.denominator
    result = 0
    while numerator % prime == 0:
        numerator //= prime
        result += 1
    while denominator % prime == 0:
        denominator //= prime
        result -= 1
    return result


def _log_abs(value: Fraction) -> float:
    """Compute log|value| for a nonzero rational without cancellation near one."""
    numerator, denominator = abs(value.numerator), value.denominator
    if denominator <= 2 * numerator and numerator <= 2 * denominator:
        return math.log1p((numerator - denominator) / denominator)
    return math.log(numerator) - math.log(denominator)


def diagonal_local_price(
    diagonal, *, prime: int | None = None, distance: float = 1.0, lam: float = 2.0,
) -> float:
    """Exact-diagonal formula evaluated numerically, in natural logarithms.

    prime=None is the archimedean place. Zero diagonal entries are omitted;
    a zero operator has price -infinity. Entries are exact rationals.
    """
    values = tuple(_rational(value) for value in diagonal)
    length, coefficient = float(distance), float(lam)
    if not math.isfinite(length) or length < 0 or not math.isfinite(coefficient) or coefficient <= 0:
        raise ValueError("distance must be nonnegative and lam positive, both finite")
    if prime is None:
        logs = [_log_abs(value) for value in values if value]
    else:
        prime = _prime(prime)
        logs = [-p_adic_valuation(value, prime) * math.log(prime) for value in values if value]
    return _local_price(logs, length, coefficient, archimedean=prime is None)
