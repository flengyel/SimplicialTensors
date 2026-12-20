"""Verify surviving coordinate face images and horn annihilation constraints.

Step 1 checks the prescribed coordinate-basis action of each diagonal face
``d_i`` on all coordinate units ``E_u`` (together with a floating-point matrix
rank diagnostic on nonempty surviving domains).
Step 2 compares the combinatorial missing-index set from
``simplicial_tensors.notebooks.horn_map_reduce.compute_missing_indices_dask``
(which lazily imports optional ``dask[bag]`` only on nontrivial sets) against
direct annihilation by all included faces ``d_i`` (``i != horn_j``).

Despite the historical filename, this script checks coordinate-basis faces and
horn kernel support; it constructs no homotopy and computes no homology group.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, MappingView, Sequence, Set as AbstractSet
import itertools
import math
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
    (2, 2),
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


def _validate_index(shape: tuple[int, ...], index: int, name: str) -> int:
    idx = _exact_int(index, name)
    degree = min(shape) - 1
    if not (0 <= idx <= degree):
        raise ValueError(f"{name}={idx} is out of bounds for degree n={degree} (shape={shape})")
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


def _matches_coordinate_unit(image: np.ndarray, expected_coord: tuple[int, ...]) -> bool:
    if image.dtype.kind not in "iuifc" and image.dtype != object:
        return False
    nz = np.argwhere(image != 0)
    if len(nz) != 1:
        return False
    actual_coord = tuple(int(c) for c in nz[0])
    if actual_coord != expected_coord:
        return False
    val = image[expected_coord]
    if isinstance(val, (bool, np.bool_)):
        return False
    return bool(val == 1)


def verify_face_map_coordinate_bijection(
    shape: Sequence[int],
    face_index: int,
    *,
    face_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
    include_rank_diagnostic: bool = True,
) -> bool:
    """Verify the prescribed coordinate-basis action of ``d_{face_index}``.

    Checks that every killed unit (``face_index in u``) vanishes, every
    surviving unit (``face_index not in u``) maps to ``E_v`` with
    ``v_r = u_r - 1_{u_r > face_index}``, and optionally reports the
    floating-point rank diagnostic on nonempty surviving domains.
    """
    shape_tuple = _validate_positive_shape(shape)
    idx = _validate_index(shape_tuple, face_index, "face_index")
    target_shape = tuple(dim - 1 for dim in shape_tuple)
    expected_survivors = math.prod(target_shape)
    op = face if face_fn is None else face_fn

    print(
        f"\n--- Testing Coordinate Basis Bijection & Independence for "
        f"shape={shape_tuple}, face_index={idx} ---"
    )

    non_zero_faces: list[np.ndarray] = []
    for u in itertools.product(*(range(dim) for dim in shape_tuple)):
        image = np.asarray(op(standard_basis_tensor(u, shape_tuple), idx))
        if image.shape != target_shape:
            print(f"Result: FAILED. Unit {u} mapped to shape {image.shape}; expected {target_shape}.")
            return False
        if idx in u:
            if np.any(image != 0):
                print(f"Result: FAILED. Killed unit {u} did not vanish under face {idx}.")
                return False
        else:
            expected_v = tuple(c - 1 if c > idx else c for c in u)
            recovered_u = tuple(c + 1 if c >= idx else c for c in expected_v)
            if recovered_u != u or not _matches_coordinate_unit(image, expected_v):
                print(f"Result: FAILED. Surviving unit {u} did not map to expected unit {expected_v}.")
                return False
            if include_rank_diagnostic:
                non_zero_faces.append(image.ravel())

    if expected_survivors == 0:
        print("Result: PASSED (surviving coordinate domain is empty).")
        return True

    if include_rank_diagnostic:
        if len(non_zero_faces) != expected_survivors:
            print(
                f"Result: FAILED. Expected {expected_survivors} surviving images; "
                f"got {len(non_zero_faces)}."
            )
            return False
        matrix_of_faces = np.asarray(non_zero_faces, dtype=float)
        matrix_rank = int(np.linalg.matrix_rank(matrix_of_faces))
        print(f"Number of surviving coordinate images: {len(non_zero_faces)}")
        print(f"Floating-point rank diagnostic: {matrix_rank}")
        if matrix_rank != expected_survivors:
            print("Result: FAILED. Surviving face images are linearly dependent.")
            return False

    print("Result: PASSED. Surviving images form the prescribed target coordinate basis.")
    return True


def test_face_map_linear_independence(
    shape: Sequence[int],
    face_index: int,
    *,
    face_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
) -> bool:
    """Retained entry point enforcing :func:`verify_face_map_coordinate_bijection`."""
    return verify_face_map_coordinate_bijection(
        shape, face_index, face_fn=face_fn, include_rank_diagnostic=True
    )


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
    horn_idx = _validate_index(shape_tuple, horn_j, "horn_j")
    degree = min(shape_tuple) - 1
    target_shape = tuple(dim - 1 for dim in shape_tuple)
    op = face if face_fn is None else face_fn
    print(f"\n--- Verifying Constraints for shape={shape_tuple}, horn_j={horn_idx} ---")

    combinatorial_fn = (
        compute_missing_indices_dask if missing_indices_fn is None else missing_indices_fn
    )
    expected_indices = set(combinatorial_fn(shape_tuple, horn_idx))
    print(f"Combinatorial method found {len(expected_indices)} missing indices.")

    horn_face_indices = [i for i in range(degree + 1) if i != horn_idx]
    all_indices = set(itertools.product(*(range(dim) for dim in shape_tuple)))
    indices_surviving_constraints = set(all_indices)

    for i in horn_face_indices:
        zero_set: set[tuple[int, ...]] = set()
        for m in all_indices:
            image = np.asarray(op(standard_basis_tensor(m, shape_tuple), i))
            if image.shape == target_shape and not np.any(image != 0):
                zero_set.add(m)
        indices_surviving_constraints.intersection_update(zero_set)

    print(
        f"Direct face-annihilation method found {len(indices_surviving_constraints)} "
        "indices annihilated by all included faces."
    )

    if indices_surviving_constraints == expected_indices:
        print("Result: PASSED. The two sets are identical.")
        return True
    print("Result: FAILED. The sets are not identical.")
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
        description="Verify diagonal face coordinate bijections and horn support constraints."
    )
    parser.parse_args(argv)
    shapes_to_test = DEFAULT_SHAPES if shapes is None else tuple(shapes)

    print("======================================================")
    print(" STEP 1: VERIFYING COORDINATE BASIS BIJECTION & RANK ")
    print("======================================================")
    li_passed = True
    for shape in shapes_to_test:
        shape_tuple = _validate_positive_shape(shape)
        n_dim = min(shape_tuple) - 1
        for i in range(n_dim + 1):
            if not verify_face_map_coordinate_bijection(
                shape_tuple, i, face_fn=face_fn
            ):
                li_passed = False

    print("\n-------------------------------------------")
    if li_passed:
        print("Coordinate basis bijection holds for all tested cases.")
    else:
        print("Coordinate basis bijection FAILED for one or more cases.")

    print("\n\n======================================================")
    print(" STEP 2: VERIFYING THE HORN SUPPORT CONSTRAINTS ")
    print("======================================================")
    constraints_passed = True
    for shape in shapes_to_test:
        shape_tuple = _validate_positive_shape(shape)
        n_dim = min(shape_tuple) - 1
        for j in range(n_dim + 1):
            if not verify_constraints(
                shape_tuple,
                j,
                face_fn=face_fn,
                missing_indices_fn=missing_indices_fn,
            ):
                constraints_passed = False

    print("\n-------------------------------------------")
    if constraints_passed:
        print("All tested shapes passed the constraint verification.")
    else:
        print("Some shapes failed the constraint verification.")

    return 0 if (li_passed and constraints_passed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
