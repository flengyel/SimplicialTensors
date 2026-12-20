"""Compare horn missing-coordinate sets against direct face annihilation.

For a positive shape ``a = (a_1, ..., a_k)``, degree ``n = min(a) - 1``, and
omitted face ``0 <= horn_j <= n``, this script compares:
1. The combinatorial missing-index set from
   ``simplicial_tensors.notebooks.horn_map_reduce.compute_missing_indices_dask``
   (which lazily imports optional ``dask[bag]`` only on nontrivial sets), and
2. The coordinate units ``E_m`` directly annihilated by every included diagonal
   face ``d_i`` (``i != horn_j``) via ``simplicial_tensors.tensor_ops.face``.

This checks the horn kernel's coordinate support; it does not construct a
homotopy or compute a homology group.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, MappingView, Sequence, Set as AbstractSet
import itertools
import operator
from typing import Optional

import numpy as np

from simplicial_tensors.notebooks.horn_map_reduce import compute_missing_indices_dask
from simplicial_tensors.tensor_ops import face

DEFAULT_SHAPES: tuple[tuple[int, ...], ...] = (
    (3, 3),
    (4, 4, 4),
    (3, 4, 5),
    (4, 4, 4, 4),
)


def _exact_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an exact integer, not bool")
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be an exact integer") from exc


def _validate_positive_shape(shape: Sequence[int]) -> tuple[int, ...]:
    if isinstance(shape, (str, bytes, bytearray, Mapping, AbstractSet, MappingView)):
        raise ValueError("shape must be a nonempty ordered sequence of positive integers")
    if isinstance(shape, np.ndarray) and shape.ndim != 1:
        raise ValueError("shape must be a 1-dimensional sequence of positive integers")
    try:
        items = list(shape)
    except TypeError as exc:
        raise ValueError("shape must be a nonempty ordered sequence of positive integers") from exc
    if not items:
        raise ValueError("shape must be nonempty")
    validated = tuple(_exact_int(dim, "shape entry") for dim in items)
    if any(dim <= 0 for dim in validated):
        raise ValueError(f"shape entries must be positive integers; got {validated}")
    return validated


def _validate_horn_index(shape: tuple[int, ...], horn_j: int) -> int:
    idx = _exact_int(horn_j, "horn_j")
    degree = min(shape) - 1
    if not (0 <= idx <= degree):
        raise ValueError(f"horn_j={idx} is out of bounds for degree n={degree} (shape={shape})")
    return idx


def standard_basis_tensor(idx: Sequence[int], shape: Sequence[int]) -> np.ndarray:
    """Return the integer standard basis tensor ``E_idx`` of the given shape."""
    shape_tuple = _validate_positive_shape(shape)
    if isinstance(idx, (str, bytes, bytearray, Mapping, AbstractSet, MappingView)):
        raise ValueError("idx must be an ordered sequence of exact integer coordinates")
    if isinstance(idx, np.ndarray) and idx.ndim != 1:
        raise ValueError("idx must be a 1-dimensional coordinate sequence")
    try:
        raw_coord = list(idx)
    except TypeError as exc:
        raise ValueError("idx must be an ordered sequence of exact integer coordinates") from exc
    if len(raw_coord) != len(shape_tuple):
        raise ValueError("Index length must match shape rank.")
    coord = tuple(_exact_int(c, "coordinate") for c in raw_coord)
    for axis, (c, dim) in enumerate(zip(coord, shape_tuple)):
        if not (0 <= c < dim):
            raise IndexError(f"coordinate {c} out of range for axis {axis} of length {dim}")
    tensor = np.zeros(shape_tuple, dtype=int)
    tensor[coord] = 1
    return tensor


def direct_annihilated_coordinates(
    shape: Sequence[int],
    horn_j: int,
    *,
    face_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
) -> set[tuple[int, ...]]:
    """Independently find all coordinates ``m`` where ``d_i(E_m) == 0`` for all ``i != horn_j``."""
    shape_tuple = _validate_positive_shape(shape)
    horn_idx = _validate_horn_index(shape_tuple, horn_j)
    degree = min(shape_tuple) - 1
    target_shape = tuple(dim - 1 for dim in shape_tuple)
    op = face if face_fn is None else face_fn

    included_faces = [i for i in range(degree + 1) if i != horn_idx]
    all_indices = set(itertools.product(*(range(s) for s in shape_tuple)))
    if not included_faces:
        return all_indices

    annihilated = set(all_indices)
    for i in included_faces:
        zero_set: set[tuple[int, ...]] = set()
        for m in all_indices:
            image = np.asarray(op(standard_basis_tensor(m, shape_tuple), i))
            if image.shape == target_shape and not np.any(image != 0):
                zero_set.add(m)
        annihilated.intersection_update(zero_set)
    return annihilated


def verify_constraints(
    shape: Sequence[int],
    horn_j: int,
    *,
    face_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
    missing_indices_fn: Optional[
        Callable[[tuple[int, ...], int], set[tuple[int, ...]]]
    ] = None,
) -> bool:
    """Compare combinatorial missing indices with direct annihilation by all included faces."""
    shape_tuple = _validate_positive_shape(shape)
    horn_idx = _validate_horn_index(shape_tuple, horn_j)
    print(f"\n--- Verifying Constraints for shape={shape_tuple}, horn_j={horn_idx} ---")

    combinatorial_fn = (
        compute_missing_indices_dask if missing_indices_fn is None else missing_indices_fn
    )
    expected_indices = set(combinatorial_fn(shape_tuple, horn_idx))
    print(f"Combinatorial method found {len(expected_indices)} missing indices.")

    indices_surviving_constraints = direct_annihilated_coordinates(
        shape_tuple, horn_idx, face_fn=face_fn
    )
    print(
        f"Direct face-annihilation method found {len(indices_surviving_constraints)} "
        "indices annihilated by all included faces."
    )

    if indices_surviving_constraints == expected_indices:
        print("Result: PASSED. The two sets are identical.")
        return True

    print("Result: FAILED. The sets are not identical.")
    missed_by_constraint = expected_indices - indices_surviving_constraints
    extra_in_constraint = indices_surviving_constraints - expected_indices
    if missed_by_constraint:
        print(f"  - Missing indices not found by constraint method: {sorted(missed_by_constraint)}")
    if extra_in_constraint:
        print(f"  - Indices found by constraint method that are not missing: {sorted(extra_in_constraint)}")
    return False


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    shapes: Optional[Sequence[Sequence[int]]] = None,
    face_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
    missing_indices_fn: Optional[
        Callable[[tuple[int, ...], int], set[tuple[int, ...]]]
    ] = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Compare horn missing-coordinate sets against direct face annihilation."
    )
    parser.parse_args(argv)
    shapes_to_test = DEFAULT_SHAPES if shapes is None else tuple(shapes)

    all_passed = True
    for shape in shapes_to_test:
        shape_tuple = _validate_positive_shape(shape)
        n_dim = min(shape_tuple) - 1
        if not verify_constraints(
            shape_tuple, 0, face_fn=face_fn, missing_indices_fn=missing_indices_fn
        ):
            all_passed = False
        if n_dim > 0:
            if not verify_constraints(
                shape_tuple, 1, face_fn=face_fn, missing_indices_fn=missing_indices_fn
            ):
                all_passed = False

    print("\n-------------------------------------------")
    if all_passed:
        print("All tested shapes passed the constraint verification.")
        return 0
    print("Some shapes failed the constraint verification.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
