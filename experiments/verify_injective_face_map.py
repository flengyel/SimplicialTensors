"""Verify that the diagonal face d_i induces the prescribed basis bijection.

For a positive shape ``(a_1, ..., a_k)`` and face index ``0 <= i < min(shape)``,
coordinate unit ``E_u`` is killed by ``d_i`` whenever ``i`` occurs in ``u`` and
survives precisely when ``i not in u``.  On the surviving coordinate units,
``d_i(E_u) = E_v`` where ``v_r = u_r - 1_{u_r > i}``, with inverse
``u_r = v_r + 1_{v_r >= i}``.  This establishes a basis bijection onto the
target coordinate basis over any coefficient ring.

Importing this module performs no I/O and does not modify the root logger.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, MappingView, Sequence, Set as AbstractSet
import itertools
import logging
import math
import operator
from pathlib import Path
from typing import Optional

import numpy as np

from simplicial_tensors.tensor_ops import face

DEFAULT_SHAPES: tuple[tuple[int, ...], ...] = (
    (3, 3),
    (3, 4, 5),
    (2, 3, 4),
)

FULL_SHAPES: tuple[tuple[int, ...], ...] = (
    (3, 3),
    (3, 3, 3),
    (4, 4, 4),
    (3, 4, 5),
    (2, 3, 4, 5),
    (2, 2, 2, 2, 2),
    (5, 5, 5, 5, 5),
    (6, 7, 8),
    (10, 10),
    (4, 5, 6, 7),
    (4, 4, 4, 4, 5, 5),
    (4, 4, 4, 5, 5, 5),
    (4, 4, 5, 5, 5, 5),
)

DEFAULT_LOG_PATH = (
    Path("experiments")
    / "results"
    / "verify_injective_face_map"
    / "runs"
    / "injectivity_verification.log"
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


def _validate_face_index(shape: tuple[int, ...], face_index: int) -> int:
    idx = _exact_int(face_index, "face_index")
    degree = min(shape) - 1
    if not (0 <= idx <= degree):
        raise ValueError(f"face_index={idx} is out of bounds for degree n={degree} (shape={shape})")
    return idx


def standard_basis_tensor(idx: Sequence[int], shape: Sequence[int]) -> np.ndarray:
    """Return the integer coordinate unit ``E_idx`` of the specified shape."""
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


def _configure_local_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"verify_injective_face_map.{id(log_path)}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)
    return logger


def _close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass


def _matches_coordinate_unit(image: np.ndarray, expected_coord: tuple[int, ...]) -> bool:
    """Return True iff ``image`` has value 1 at ``expected_coord`` and 0 elsewhere."""
    if image.dtype.kind not in "iuifc":
        # Reject object/bool/string lossy coercions unless exact numeric 0/1.
        if image.dtype != object:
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
    logger: Optional[logging.Logger] = None,
) -> bool:
    """Verify the prescribed coordinate-unit action of ``d_{face_index}``.

    For every coordinate unit ``E_u`` of ``shape``:
    - if ``face_index in u``, requires ``d_{face_index}(E_u) == 0`` with target
      shape ``(a_1 - 1, ..., a_k - 1)``;
    - if ``face_index not in u``, requires ``d_{face_index}(E_u) == E_v`` where
      ``v_r = u_r - 1_{u_r > face_index}`` (with exact inverse
      ``u_r = v_r + 1_{v_r >= face_index}``).

    This stronger predicate checks exact image shape, values, and positions
    without storing flattened arrays for every unit and rejects dropped
    survivors, collisions, zero substitutes, wrong target permutations, and
    distinct but linearly dependent images.
    """
    shape_tuple = _validate_positive_shape(shape)
    idx = _validate_face_index(shape_tuple, face_index)
    target_shape = tuple(dim - 1 for dim in shape_tuple)
    expected_survivors = math.prod(target_shape)
    expected_killed = math.prod(shape_tuple) - expected_survivors
    op = face if face_fn is None else face_fn

    if logger is not None:
        logger.info(
            "\n--- Verifying Coordinate Basis Bijection for shape=%s, face_index=%s ---",
            shape_tuple,
            idx,
        )

    killed_count = 0
    survivor_count = 0
    for u in itertools.product(*(range(dim) for dim in shape_tuple)):
        unit = standard_basis_tensor(u, shape_tuple)
        image = np.asarray(op(unit, idx))
        if image.shape != target_shape:
            if logger is not None:
                logger.error(
                    "Result: FAILED. Unit %s mapped to shape %s; expected %s.",
                    u,
                    image.shape,
                    target_shape,
                )
            return False

        if idx in u:
            if np.any(image != 0):
                if logger is not None:
                    logger.error(
                        "Result: FAILED. Killed unit %s did not vanish under face %s.",
                        u,
                        idx,
                    )
                return False
            killed_count += 1
        else:
            expected_v = tuple(c - 1 if c > idx else c for c in u)
            recovered_u = tuple(c + 1 if c >= idx else c for c in expected_v)
            if recovered_u != u or not _matches_coordinate_unit(image, expected_v):
                if logger is not None:
                    logger.error(
                        "Result: FAILED. Surviving unit %s did not map to coordinate unit %s.",
                        u,
                        expected_v,
                    )
                return False
            survivor_count += 1

    if killed_count != expected_killed or survivor_count != expected_survivors:
        if logger is not None:
            logger.error(
                "Result: FAILED. Expected %d killed and %d surviving units; observed %d and %d.",
                expected_killed,
                expected_survivors,
                killed_count,
                survivor_count,
            )
        return False

    if logger is not None:
        if expected_survivors == 0:
            logger.info(
                "Verified %d killed units and 0 surviving units (surviving domain is empty).",
                killed_count,
            )
            logger.info("Result: PASSED (surviving coordinate domain is empty).")
        else:
            logger.info(
                "Verified %d killed units and %d surviving coordinate units mapping bijectively to %s.",
                killed_count,
                survivor_count,
                target_shape,
            )
            logger.info(
                "Result: PASSED. d_%s induces the prescribed coordinate-basis bijection.",
                idx,
            )
    return True


def verify_face_map_injectivity(
    shape: Sequence[int],
    face_index: int,
    *,
    face_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """Retained entry point enforcing :func:`verify_face_map_coordinate_bijection`."""
    return verify_face_map_coordinate_bijection(
        shape,
        face_index,
        face_fn=face_fn,
        logger=logger,
    )


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    face_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Verify the prescribed coordinate-basis bijection of diagonal faces."
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run the historical large shape sweep (up to six axes).",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help="Path for the local run log (parent directories are created).",
    )
    args = parser.parse_args(argv)
    shapes = FULL_SHAPES if args.full else DEFAULT_SHAPES

    logger = _configure_local_logger(args.log_file)
    try:
        logger.info("======================================================")
        logger.info(" VERIFYING COORDINATE BASIS BIJECTION OF d_i ")
        logger.info("======================================================")
        all_passed = True
        for shape in shapes:
            n_dim = min(shape) - 1
            for i in range(n_dim + 1):
                if not verify_face_map_coordinate_bijection(
                    shape, i, face_fn=face_fn, logger=logger
                ):
                    all_passed = False
        logger.info("\n-------------------------------------------")
        if all_passed:
            logger.info("OVERALL RESULT: PASSED.")
            return 0
        logger.error("OVERALL RESULT: FAILED.")
        return 1
    finally:
        _close_logger(logger)


if __name__ == "__main__":
    raise SystemExit(main())
