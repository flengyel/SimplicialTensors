"""Typed architecture-boundary operations for feed-forward networks.

Unlike the diagonal tensor boundary, the incidence boundary of a network's
directed architecture does not identify the row and column labels of a
weight matrix.  For squared edge weights, its restriction to hidden nodes is
the familiar incoming-minus-outgoing synaptic balance residual.

This module is deliberately NumPy-only.  It provides diagnostics and exact
function-preserving positive rescalings without adding a neural-network
framework dependency to the package. Numerical inputs are promoted to a common
dtype with at least float64 precision before products and squared norms;
complex inputs retain their imaginary components.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import operator
from typing import SupportsFloat, SupportsIndex

import numpy as np


def _require_numeric_array(value: np.ndarray, label: str = "network array") -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "buifc":
        raise TypeError(f"{label} must have a Boolean or numeric dtype")
    return array


def _validate_nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, SupportsIndex):
        raise ValueError(f"{name} must be a non-negative integer")
    integer = operator.index(value)
    if integer < 0:
        raise ValueError(f"{name} must be non-negative")
    return integer


def _validate_finite_real(
    value: object,
    name: str,
    *,
    min_value: float = 0.0,
    strictly_greater: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray, complex, np.complexfloating)):
        raise ValueError(f"{name} must be a finite real number")
    if not isinstance(value, (int, float, np.integer, np.floating, SupportsFloat)):
        raise ValueError(f"{name} must be a finite real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if strictly_greater:
        if number <= min_value:
            raise ValueError(f"{name} must be greater than {min_value}")
    elif number < min_value:
        raise ValueError(f"{name} must be at least {min_value}")
    return number


def _promote_arrays(arrays: Sequence[np.ndarray]) -> list[np.ndarray]:
    dtype = np.result_type(*(array.dtype for array in arrays), np.float64)
    return [array.astype(dtype, copy=False) for array in arrays]


def _validate_network(
    weights: Sequence[np.ndarray], biases: Sequence[np.ndarray] | None = None
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    arrays = [_require_numeric_array(weight, "weight matrix") for weight in weights]
    if len(arrays) < 2:
        raise ValueError("at least two weight matrices are required")
    if any(weight.ndim != 2 for weight in arrays):
        raise ValueError("every weight must be a matrix")
    for left, right in zip(arrays, arrays[1:]):
        if left.shape[0] != right.shape[1]:
            raise ValueError(
                "adjacent weights have incompatible hidden widths: "
                f"{left.shape} followed by {right.shape}"
            )
        if left.shape[0] == 0:
            raise ValueError("hidden layers must have positive width")

    if biases is None:
        return _promote_arrays(arrays), None
    bias_arrays = [_require_numeric_array(bias, "bias vector") for bias in biases]
    if len(bias_arrays) != len(arrays):
        raise ValueError("there must be one bias vector per weight matrix")
    for weight, bias in zip(arrays, bias_arrays):
        if bias.shape != (weight.shape[0],):
            raise ValueError(
                f"bias shape {bias.shape} is incompatible with weight shape {weight.shape}"
            )
    promoted = _promote_arrays(arrays + bias_arrays)
    return promoted[: len(arrays)], promoted[len(arrays) :]


def hidden_balance_residuals(
    weights: Sequence[np.ndarray], biases: Sequence[np.ndarray] | None = None
) -> list[np.ndarray]:
    """Return architecture-boundary residuals at every hidden layer.

    For hidden neuron ``v``, the residual is

    ``sum_{e enters v} weight_e**2 - sum_{e leaves v} weight_e**2``.

    A hidden bias is treated as an edge entering from a fixed constant node.
    Output biases do not enter a hidden-node residual.
    """

    matrices, vectors = _validate_network(weights, biases)
    residuals: list[np.ndarray] = []
    for layer in range(len(matrices) - 1):
        incoming = np.sum(np.abs(matrices[layer]) ** 2, axis=1)
        if vectors is not None:
            incoming = incoming + np.abs(vectors[layer]) ** 2
        outgoing = np.sum(np.abs(matrices[layer + 1]) ** 2, axis=0)
        residuals.append(incoming - outgoing)
    return residuals


def hidden_balance_energy(
    weights: Sequence[np.ndarray], biases: Sequence[np.ndarray] | None = None
) -> float:
    """Return ``0.5`` times the squared hidden architecture boundary norm."""

    return 0.5 * sum(
        float(np.vdot(residual, residual).real)
        for residual in hidden_balance_residuals(weights, biases)
    )


def hidden_balance_gradients(
    weights: Sequence[np.ndarray], biases: Sequence[np.ndarray] | None = None
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    """Return analytic gradients of :func:`hidden_balance_energy`.

    Inputs and gradient arrays share a promoted numerical dtype. For complex
    parameters, gradients use the real inner product ``Re(vdot(g, delta))``.
    """

    matrices, vectors = _validate_network(weights, biases)
    residuals = hidden_balance_residuals(matrices, vectors)
    weight_gradients = [np.zeros_like(weight) for weight in matrices]
    bias_gradients = None if vectors is None else [np.zeros_like(bias) for bias in vectors]

    for layer, residual in enumerate(residuals):
        weight_gradients[layer] += 2.0 * residual[:, None] * matrices[layer]
        weight_gradients[layer + 1] -= 2.0 * matrices[layer + 1] * residual[None, :]
        if bias_gradients is not None and vectors is not None:
            bias_gradients[layer] += 2.0 * residual * vectors[layer]
    return weight_gradients, bias_gradients


def equinormalize_relu_network(
    weights: Sequence[np.ndarray],
    biases: Sequence[np.ndarray] | None = None,
    *,
    max_sweeps: int = 25,
    tolerance: float = 1e-10,
    eps: float = 1e-15,
    max_scale: float = 1e6,
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    """Balance hidden nodes by positive function-preserving ReLU rescaling.

    Scaling all incoming parameters of a ReLU neuron by ``c > 0`` and its
    outgoing weights by ``1/c`` leaves the represented function unchanged.
    The locally optimal scale is the fourth root of the ratio of outgoing to
    incoming squared norm.  Repeated coordinate sweeps converge to the
    architecture-balanced representative under ordinary nonzero conditions.
    """

    sweeps = _validate_nonnegative_int(max_sweeps, "max_sweeps")
    tol = _validate_finite_real(tolerance, "tolerance", min_value=0.0)
    eps_val = _validate_finite_real(eps, "eps", min_value=0.0, strictly_greater=True)
    max_scale_val = _validate_finite_real(max_scale, "max_scale", min_value=1.0)
    matrices, vectors = _validate_network(weights, biases)
    balanced_weights = [matrix.copy() for matrix in matrices]
    balanced_biases = None if vectors is None else [vector.copy() for vector in vectors]

    for _ in range(sweeps):
        for layer in range(len(balanced_weights) - 1):
            incoming = np.sum(np.abs(balanced_weights[layer]) ** 2, axis=1)
            if balanced_biases is not None:
                incoming = incoming + np.abs(balanced_biases[layer]) ** 2
            outgoing = np.sum(np.abs(balanced_weights[layer + 1]) ** 2, axis=0)
            scale = np.power((outgoing + eps_val) / (incoming + eps_val), 0.25)
            scale = np.clip(scale, 1.0 / max_scale_val, max_scale_val)
            balanced_weights[layer] *= scale[:, None]
            if balanced_biases is not None:
                balanced_biases[layer] *= scale
            balanced_weights[layer + 1] /= scale[None, :]

        residual_norm = np.sqrt(
            sum(
                float(np.vdot(residual, residual).real)
                for residual in hidden_balance_residuals(
                    balanced_weights, balanced_biases
                )
            )
        )
        edge_energy = np.sqrt(
            sum(float(np.vdot(weight, weight).real) for weight in balanced_weights)
        )
        if residual_norm <= tol * max(edge_energy**2, eps_val):
            break

    return balanced_weights, balanced_biases


def path_product_tensor(incoming: np.ndarray, outgoing: np.ndarray) -> np.ndarray:
    """Return all two-edge path products through one hidden layer.

    ``incoming`` has shape ``(hidden, input)`` and ``outgoing`` has shape
    ``(output, hidden)``.  The result has shape ``(output, hidden, input)``.
    It is invariant under positive hidden-neuron gauge rescaling and is merely
    relabeled under hidden permutations.
    """

    incoming = _require_numeric_array(incoming, "incoming weight matrix")
    outgoing = _require_numeric_array(outgoing, "outgoing weight matrix")
    if incoming.ndim != 2 or outgoing.ndim != 2:
        raise ValueError("incoming and outgoing weights must be matrices")
    if incoming.shape[0] != outgoing.shape[1]:
        raise ValueError("incoming and outgoing hidden widths must agree")
    incoming, outgoing = _promote_arrays([incoming, outgoing])
    return np.einsum("oh,hi->ohi", outgoing, incoming)


def path_diamond_energy(incoming: np.ndarray, outgoing: np.ndarray) -> float:
    """Return a permutation- and positive-gauge-invariant path discrepancy.

    This is the squared variation, across hidden vertices, of two-edge path
    products.  Up to a constant it equals the sum of squared differences over
    every pair of parallel two-edge paths (the boundaries of path diamonds).
    """

    products = path_product_tensor(incoming, outgoing)
    if products.shape[1] == 0:
        raise ValueError("hidden width must be positive to compute path diamond energy")
    centered = products - np.mean(products, axis=1, keepdims=True)
    return 0.5 * float(np.vdot(centered, centered).real)
