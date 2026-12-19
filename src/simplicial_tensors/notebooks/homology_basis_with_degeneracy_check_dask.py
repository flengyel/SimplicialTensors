"""Coordinate-unit diagnostics and exact relative homology examples.

This module requires no Dask and executes examples only when run as a module.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MappingView, Set as AbstractSet
import operator
from typing import SupportsIndex

import numpy as np

from ..homology import relative_horn_homology
from ..tensor_ops import is_degen


def _exact_int(value: object, name: str) -> int:
    if isinstance(value, bool) or getattr(getattr(value, "dtype", None), "kind", None) == "b":
        raise TypeError(f"{name} must be an exact integer, not a Boolean.")
    if not isinstance(value, SupportsIndex):
        raise TypeError(f"{name} must be an exact integer.")
    return operator.index(value)


def _ordered_items(value: object, name: str) -> list[object]:
    if isinstance(value, (str, bytes, bytearray, Mapping, AbstractSet, MappingView)):
        raise TypeError(f"{name} must be an ordered sequence of exact integers.")
    if not isinstance(value, Iterable):
        raise TypeError(f"{name} must be an ordered sequence of exact integers.")
    return list(value)


def standard_basis_tensor(idx, shape):
    """Return the coordinate tensor E_idx of the supplied shape."""
    shape_items = _ordered_items(shape, "shape")
    if not shape_items:
        raise ValueError("shape must have at least one axis.")
    validated_shape = tuple(_exact_int(size, "shape entry") for size in shape_items)
    if any(size <= 0 for size in validated_shape):
        raise ValueError("shape entries must be positive integers.")

    if isinstance(idx, np.ndarray):
        if idx.ndim != 1:
            raise ValueError("idx must be a one-dimensional coordinate sequence.")
        if idx.dtype.kind == "b" or idx.dtype.kind not in "iuO":
            raise TypeError("idx entries must be exact integers.")
        idx_items = idx.tolist()
    else:
        idx_items = _ordered_items(idx, "idx")
    if any(isinstance(item, (list, tuple, np.ndarray)) for item in idx_items):
        raise ValueError("idx must be a one-dimensional coordinate sequence.")
    if len(idx_items) != len(validated_shape):
        raise ValueError(
            f"idx length {len(idx_items)} does not match shape rank {len(validated_shape)}."
        )

    coords = []
    for axis, (coord_raw, limit) in enumerate(zip(idx_items, validated_shape)):
        coord = _exact_int(coord_raw, f"idx[{axis}]")
        if not 0 <= coord < limit:
            raise IndexError(
                f"coordinate {coord} out of bounds for axis {axis} of length {limit}."
            )
        coords.append(coord)

    tensor = np.zeros(validated_shape, dtype=object)
    tensor[tuple(coords)] = 1
    return tensor


def get_non_degenerate_indices(shape):
    """Return coordinate-unit indices whose tensors lie outside the degeneracy span.

    Their images need not be linearly independent in the normalized module.
    """
    return {index for index in np.ndindex(shape)
            if not is_degen(standard_basis_tensor(index, shape))}


def demonstrate_degeneracy(shape):
    """Print coordinate-unit counts, without identifying them with dimensions."""
    total = int(np.prod(shape))
    count = len(get_non_degenerate_indices(shape))
    print(f"shape={shape}, coordinate units={total}, "
          f"units in degeneracy span={total - count}, units outside span={count}")


def compute_homology_dimension(shape, j=0, *, tensor=None, seed=123, modulus=None):
    """Return top homology relative to the submodule of included horn faces.

    Use the supplied tensor, or fixed-seed integer entries in -5,...,5.
    The coefficient field is Q unless a prime modulus is supplied.
    """
    shape = tuple(shape)
    if tensor is None:
        tensor = np.random.default_rng(seed).integers(-5, 6, size=shape)
    elif np.shape(tensor) != shape:
        raise ValueError("The supplied tensor must have the stated shape.")
    result = relative_horn_homology(tensor, j, modulus=modulus)
    degree = min(shape) - 1
    return result.homology_dimensions[degree] if degree < len(result.homology_dimensions) else 0


def main():
    for shape in [(2, 2), (3, 3), (2, 2, 2)]:
        demonstrate_degeneracy(shape)
        dimension = compute_homology_dimension(shape)
        print(f"shape={shape}, seed=123, omitted face=0, top relative Betti number={dimension}")


if __name__ == "__main__":
    main()
