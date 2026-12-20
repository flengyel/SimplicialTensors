# cyclic_tensor_ops.py
# -*- coding: utf-8 -*-
import operator
from typing import SupportsIndex, Union

import numpy as np


def _exact_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, SupportsIndex):
        raise TypeError(f"{name} must be an exact integer")
    return operator.index(value)


def _validate_axis(tensor: np.ndarray, axis: int) -> int:
    if tensor.ndim == 0:
        raise ValueError("Per-axis operations require a tensor with at least one axis.")
    ax = _exact_int(axis, "axis")
    if not (0 <= ax < tensor.ndim):
        raise IndexError(f"Axis {ax} out of bounds for tensor with {tensor.ndim} axes.")
    return ax


def _validate_axis_index(tensor: np.ndarray, axis: int, index: int) -> tuple[int, int]:
    ax = _validate_axis(tensor, axis)
    idx = _exact_int(index, "index")
    if not (0 <= idx < tensor.shape[ax]):
        raise IndexError(
            f"Index {idx} out of bounds for axis {ax} of length {tensor.shape[ax]}."
        )
    return ax, idx


def face_axis(tensor: np.ndarray, axis: int, index: int) -> np.ndarray:
    """
    Remove the slice at position `index` along the given `axis`.

    This is the per‐axis simplicial face:
      d_i^{(axis)} : Tensor[..., shape[axis], ...] → Tensor[..., shape[axis]-1, ...]

    Parameters:
    -----------
    tensor : np.ndarray
        The input tensor of arbitrary order.
    axis : int
        Which axis to delete (0 ≤ axis < tensor.ndim).
    index : int
        Which coordinate along that axis to remove
        (0 ≤ index < tensor.shape[axis]).

    Returns:
    --------
    np.ndarray
        A new array with the same number of dimensions,
        but with size along `axis` decreased by one.
    """
    ax, idx = _validate_axis_index(tensor, axis, index)
    return np.delete(tensor, idx, axis=ax)


def degen_axis(tensor: np.ndarray, axis: int, index: int) -> np.ndarray:
    """
    Insert a duplicate of the slice at position `index` along the given `axis`.

    This is the per‐axis simplicial degeneracy:
      s_i^{(axis)} : Tensor[..., shape[axis], ...] → Tensor[..., shape[axis]+1, ...]

    Parameters:
    -----------
    tensor : np.ndarray
        The input tensor of arbitrary order.
    axis : int
        Which axis to duplicate (0 ≤ axis < tensor.ndim).
    index : int
        The coordinate along `axis` whose slice gets duplicated
        (0 ≤ index < tensor.shape[axis]).

    Returns:
    --------
    np.ndarray
        A new array with the same number of dimensions,
        but with size along `axis` increased by one.
    """
    ax, idx = _validate_axis_index(tensor, axis, index)
    slicer: list[Union[int, slice]] = [slice(None)] * tensor.ndim
    slicer[ax] = idx
    slice_i = tensor[tuple(slicer)]
    return np.insert(tensor, idx, slice_i, axis=ax)


def cyclic(tensor: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    The simplicial-cycle operator τ on a chosen axis:
      τ : C_n → C_n,   τ(x_0, x_1, …, x_n) = (x_n, x_0, x_1, …, x_{n-1}).

    In array‐terms, it right‐rotates the entries along `axis` by one step
    (moving the last slice to the front).

    Parameters:
    -----------
    tensor : np.ndarray
      The input array whose `axis`‐th dimension has length d+1.
    axis : int, optional
      Which axis to cycle (default 0).

    Returns:
    --------
    np.ndarray
      A new array with the same shape, but with the `axis`‐th coordinate
      rolled so that index d→0, 0→1, …, d−1→d.
    """
    ax = _validate_axis(tensor, axis)
    if tensor.shape[ax] == 0:
        raise ValueError(f"Axis {ax} must have positive length for cyclic shift.")
    return np.roll(tensor, shift=1, axis=ax)


def cyclic_signed(tensor: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    Connes’ signed cycle λ = (−1)^d τ, where d = dimen(tensor) along `axis`.

    Parameters:
    -----------
    tensor : np.ndarray
    axis   : int, optional
      Which axis to treat as the simplicial axis (default 0).

    Returns:
    --------
    np.ndarray
      The same as `cyclic(tensor, axis)` but multiplied by (−1)^d, where
      d = tensor.shape[axis] − 1.
    """
    ax = _validate_axis(tensor, axis)
    if tensor.shape[ax] == 0:
        raise ValueError(f"Axis {ax} must have positive length for signed cyclic shift.")
    d = tensor.shape[ax] - 1
    sign = -1 if (d % 2) else 1
    return sign * cyclic(tensor, ax)
