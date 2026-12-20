"""Adjoints and finite spectral filters for the diagonal tensor boundary.

The functions in this module use the entrywise Euclidean/Frobenius inner
product.  The diagonal face ``d_i`` deletes index ``i`` along every tensor
axis, so its adjoint inserts a tensor in the complementary positions and
fills all deleted hyperplanes with zero.

For a tensor of order ``k`` and simplicial degree ``p = min(shape) - 1``,
the non-zero eigenvalues of the lower Hodge operator
``L = bdry_adjoint @ bdry`` are the integers
``2, ..., min(k, p) + 1``.  This finite spectrum permits exact, matrix-free
polynomial evaluation of the cycle projector, Moore--Penrose boundary
decoder, and Sobolev resolvent.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MappingView, Sequence, Set as AbstractSet
import math
import operator
from typing import SupportsFloat, SupportsIndex

import numpy as np

from .tensor_ops import bdry

Shape = tuple[int, ...]


def _as_inexact_array(value: np.ndarray) -> np.ndarray:
    """Promote numerical inputs before signed or subtractive arithmetic.

    The exact coefficient arithmetic in tensor_ops is a separate API.
    These Euclidean operators use at least float64 or complex128, retaining
    wider floating-point types and all complex components.
    """

    array = np.asarray(value)
    if array.dtype.kind not in "buifc":
        raise TypeError("numerical boundary operators require a Boolean or numeric dtype")
    return array.astype(np.result_type(array.dtype, np.float64), copy=False)


def _exact_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, SupportsIndex):
        raise ValueError(f"{name} must be an exact integer")
    return operator.index(value)


def _validate_finite_real(
    value: object,
    name: str,
    *,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray, complex, np.complexfloating)):
        raise ValueError(f"{name} must be a finite real number")
    if not isinstance(value, (int, float, np.integer, np.floating, SupportsFloat)):
        raise ValueError(f"{name} must be a finite real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if strictly_positive:
        if number <= 0.0:
            raise ValueError(f"{name} must be positive")
    elif number < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _validate_original_shape(original_shape: Sequence[int]) -> Shape:
    """Return a validated tuple of exact positive integer dimensions."""

    if isinstance(original_shape, (str, bytes, bytearray, Mapping, AbstractSet, MappingView)):
        raise ValueError("original_shape must be a non-empty sequence of integers")
    if isinstance(original_shape, np.ndarray) and original_shape.ndim != 1:
        raise ValueError("original_shape must be a non-empty sequence of integers")
    try:
        items = list(original_shape)
    except TypeError as exc:
        raise ValueError("original_shape must be a non-empty sequence of integers") from exc
    if not items:
        raise ValueError("original_shape must not be empty")
    shape = tuple(_exact_int(size, "original_shape entry") for size in items)
    if any(size < 1 for size in shape):
        raise ValueError("every dimension of original_shape must be at least 1")
    return shape


def _validate_boundary_shape(y: np.ndarray, original_shape: Sequence[int]) -> Shape:
    shape = _validate_original_shape(original_shape)
    expected = tuple(size - 1 for size in shape)
    if y.shape != expected:
        raise ValueError(
            f"boundary tensor has shape {y.shape}; expected {expected} "
            f"for original shape {shape}"
        )
    return shape


def face_adjoint(y: np.ndarray, original_shape: tuple[int, ...], i: int) -> np.ndarray:
    """Return the Frobenius adjoint of the diagonal face map ``d_i``.

    ``d_i`` deletes index ``i`` along every axis.  This adjoint places ``y``
    at the entries whose indices all avoid ``i`` and sets the complementary
    hyperplanes to zero.
    """

    y = _as_inexact_array(y)
    shape = _validate_boundary_shape(y, original_shape)
    face_index = _exact_int(i, "face index")
    if face_index < 0 or face_index >= min(shape):
        raise IndexError(f"face index {face_index} out of bounds for tensor shape {shape}")

    result = np.zeros(shape, dtype=y.dtype)
    keep = tuple(np.delete(np.arange(size), face_index) for size in shape)
    result[np.ix_(*keep)] = y
    return result


def bdry_adjoint(y: np.ndarray, original_shape: tuple[int, ...]) -> np.ndarray:
    """Return the Frobenius adjoint of the diagonal boundary map.

    Inputs are promoted to at least float64 or complex128 before applying
    signs, so unsigned and fixed-width integer arithmetic cannot wrap.
    """

    y = _as_inexact_array(y)
    shape = _validate_boundary_shape(y, original_shape)
    result = np.zeros(shape, dtype=y.dtype)
    for i in range(min(shape)):
        keep = tuple(np.delete(np.arange(size), i) for size in shape)
        result[np.ix_(*keep)] += y if i % 2 == 0 else -y
    return result


def lower_hodge_laplacian(w: np.ndarray) -> np.ndarray:
    """Return ``bdry_adjoint(bdry(w))`` with the same shape as ``w``."""

    w = _as_inexact_array(w)
    shape = _validate_original_shape(w.shape)
    return bdry_adjoint(bdry(w), shape)


def boundary_homeostasis_gradient(
    w: np.ndarray,
    target_boundary: np.ndarray | None = None,
) -> np.ndarray:
    """Return the gradient of ``0.5 * ||bdry(w) - target_boundary||_F**2``."""

    w = _as_inexact_array(w)
    shape = _validate_original_shape(w.shape)
    residual = bdry(w)
    if target_boundary is not None:
        target = _as_inexact_array(target_boundary)
        _validate_boundary_shape(target, shape)
        residual = residual - target
    return bdry_adjoint(residual, shape)


def boundary_homeostasis_feedback(
    w: np.ndarray,
    target_boundary: np.ndarray | None = None,
    alpha: float = 1e-3,
    eps: float = 1e-12,
) -> np.ndarray:
    """Return norm-matched negative boundary feedback.

    When the gradient is nonzero, the returned perturbation has Frobenius
    norm ``alpha * ||w||_F``.  A numerically zero gradient returns zeros.
    """

    alpha_val = _validate_finite_real(alpha, "alpha", strictly_positive=False)
    eps_val = _validate_finite_real(eps, "eps", strictly_positive=True)
    w = _as_inexact_array(w)
    gradient = boundary_homeostasis_gradient(w, target_boundary)
    gradient_norm = float(np.linalg.norm(gradient))
    if gradient_norm <= eps_val:
        return np.zeros_like(gradient)
    scale = alpha_val * float(np.linalg.norm(w)) / max(gradient_norm, eps_val)
    return -scale * gradient


def _spectral_nodes(shape: Sequence[int]) -> tuple[int, ...]:
    """Return the distinct eigenvalues of ``bdry_adjoint @ bdry``."""

    checked = _validate_original_shape(shape)
    degree = min(checked) - 1
    rank_parameter = min(len(checked), degree)
    return (0, *range(2, rank_parameter + 2))


def boundary_spectral_values(shape: Sequence[int]) -> tuple[int, ...]:
    """Return the exact distinct spectrum ``(0, 2, ..., r + 1)``.

    Here ``r = min(order, min(shape) - 1)``.  Some listed nonzero values can
    have zero multiplicity only in the trivial degree-zero case, for which
    the tuple is simply ``(0,)``.
    """

    return _spectral_nodes(shape)


def _newton_coefficients(nodes: Sequence[float], values: Sequence[float]) -> np.ndarray:
    """Return Newton divided-difference coefficients."""

    x = np.asarray(nodes, dtype=float)
    coefficients = np.asarray(values, dtype=float).copy()
    if x.ndim != 1 or coefficients.shape != x.shape:
        raise ValueError("nodes and values must be one-dimensional arrays of equal length")
    for order in range(1, len(x)):
        denominator = x[order:] - x[:-order]
        coefficients[order:] = (
            coefficients[order:] - coefficients[order - 1 : -1]
        ) / denominator
    return coefficients


def _apply_spectral_function(
    w: np.ndarray,
    values: Sequence[float],
    operator: Callable[[np.ndarray], np.ndarray] = lower_hodge_laplacian,
) -> np.ndarray:
    """Apply an interpolating polynomial in the lower Hodge operator."""

    w = _as_inexact_array(w)
    nodes = _spectral_nodes(w.shape)
    if len(values) != len(nodes):
        raise ValueError(f"expected {len(nodes)} spectral values, received {len(values)}")
    coefficients = _newton_coefficients(nodes, values)
    dtype = np.result_type(w.dtype, np.float64)
    source: np.ndarray = w.astype(dtype, copy=False)
    result = coefficients[-1] * source
    for position in range(len(coefficients) - 2, -1, -1):
        result = operator(result) - nodes[position] * result + coefficients[position] * source
    return result


def exact_cycle_projection(w: np.ndarray) -> np.ndarray:
    """Orthogonally project ``w`` onto ``ker(bdry)`` in finitely many passes.

    The implementation evaluates

    ``prod_lambda (I - L / lambda) w``

    over ``lambda = 2, ..., min(order, degree) + 1`` and
    ``L = bdry_adjoint @ bdry``.  It requires no dense matrix or SVD.
    """

    w = _as_inexact_array(w)
    _validate_original_shape(w.shape)
    dtype = np.result_type(w.dtype, np.float64)
    result: np.ndarray = w.astype(dtype, copy=True)
    for eigenvalue in _spectral_nodes(w.shape)[1:]:
        result = result - lower_hodge_laplacian(result) / eigenvalue
    return result


def boundary_range_projection(w: np.ndarray) -> np.ndarray:
    """Orthogonally project ``w`` onto ``range(bdry_adjoint)``."""

    w = _as_inexact_array(w)
    return w - exact_cycle_projection(w)


def boundary_pseudoinverse(y: np.ndarray, original_shape: tuple[int, ...]) -> np.ndarray:
    """Apply the Moore--Penrose pseudoinverse of ``bdry`` to ``y``.

    For an arbitrary ``y`` this returns the minimum-norm preimage of the
    orthogonal projection of ``y`` onto ``range(bdry)``.  For a realizable
    boundary it is the exact minimum-Frobenius-norm decoder.
    """

    y = _as_inexact_array(y)
    shape = _validate_boundary_shape(y, original_shape)
    adjoint_signal = bdry_adjoint(y, shape)
    nodes = _spectral_nodes(shape)
    inverse_values = [0.0, *(1.0 / value for value in nodes[1:])]
    return _apply_spectral_function(adjoint_signal, inverse_values)


def project_to_boundary(w: np.ndarray, target_boundary: np.ndarray | None = None) -> np.ndarray:
    """Return the closest tensor with the requested realizable boundary.

    If ``target_boundary`` is not in ``range(bdry)``, its orthogonal
    projection onto that range is used.  With no target this is identical to
    :func:`exact_cycle_projection` up to roundoff.
    """

    w = _as_inexact_array(w)
    shape = _validate_original_shape(w.shape)
    current = bdry(w)
    if target_boundary is None:
        target = np.zeros_like(current)
    else:
        target = _as_inexact_array(target_boundary)
        _validate_boundary_shape(target, shape)
    correction = boundary_pseudoinverse(current - target, shape)
    return w - correction


def boundary_sobolev_filter(w: np.ndarray, mu: float = 1.0, normalized: bool = True) -> np.ndarray:
    """Apply the exact resolvent ``(I + mu * L_hat)^-1`` to ``w``.

    ``L_hat`` is ``L / lambda_max`` when ``normalized`` is true and ``L``
    otherwise.  The resolvent is evaluated as a degree-``min(order, degree)``
    polynomial using the exact finite spectrum, so it needs no iterative
    linear solver.
    """

    mu_val = _validate_finite_real(mu, "mu", strictly_positive=False)
    w = _as_inexact_array(w)
    nodes = _spectral_nodes(w.shape)
    if len(nodes) == 1 or mu_val == 0.0:
        return np.result_type(w.dtype, np.float64).type(1) * w
    scale = float(nodes[-1]) if normalized else 1.0
    values = [1.0 / (1.0 + mu_val * node / scale) for node in nodes]
    return _apply_spectral_function(w, values)
