"""Verify that the diagonal face d_i is injective on surviving coordinate units.

For a shape ``(a_1, ..., a_k)`` and face index ``0 <= i < min(shape)``,
coordinate unit ``E_m`` is killed by ``d_i`` whenever ``i`` occurs in ``m``,
and survives precisely when ``i not in m``.  On the surviving coordinate units
(and hence on their linear span), ``d_i`` maps each ``E_m`` bijectively to the
coordinate unit obtained by decrementing every component of ``m`` greater than
``i`` by one.

Importing this module performs no I/O and does not modify the root logger.
"""

from __future__ import annotations

import argparse
import itertools
import logging
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from simplicial_tensors.tensor_ops import dimen, face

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


def standard_basis_tensor(idx: Sequence[int], shape: Sequence[int]) -> np.ndarray:
    """Return the integer coordinate unit E_idx of the specified shape."""
    shape_tuple = tuple(int(s) for s in shape)
    coord = tuple(int(c) for c in idx)
    if len(coord) != len(shape_tuple):
        raise ValueError("Index length must match shape rank.")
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


def verify_face_map_injectivity(
    shape: Sequence[int],
    face_index: int,
    *,
    face_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """Verify injectivity of ``d_{face_index}`` on surviving coordinate units.

    A coordinate unit ``E_m`` survives precisely when ``face_index not in m``.
    Returns ``True`` vacuously only when the surviving domain itself is empty
    (for example, when an axis has length 1 and ``face_index == 0``).  On a
    nonempty surviving domain, returns ``False`` if any surviving unit maps to
    zero or if two distinct surviving units share the same image.
    """
    shape_tuple = tuple(shape)
    op = face if face_fn is None else face_fn
    if logger is not None:
        logger.info(
            "\n--- Verifying Injectivity on Surviving Units for shape=%s, face_index=%s ---",
            shape_tuple,
            face_index,
        )

    domain_indices = [
        m
        for m in itertools.product(*(range(dim) for dim in shape_tuple))
        if face_index not in m
    ]
    if not domain_indices:
        if logger is not None:
            logger.info("Result: Vacuously TRUE (surviving coordinate domain is empty).")
        return True

    seen_faces: dict[tuple[int, ...], tuple[int, ...]] = {}
    for m in domain_indices:
        unit = standard_basis_tensor(m, shape_tuple)
        image = op(unit, face_index)
        if not np.any(image):
            if logger is not None:
                logger.error(
                    "Result: FAILED. Surviving unit %s mapped to zero under face %s.",
                    m,
                    face_index,
                )
            return False
        image_key = tuple(int(v) for v in image.ravel())
        if image_key in seen_faces:
            if logger is not None:
                logger.error(
                    "Result: FAILED. Duplicate image for surviving units %s and %s.",
                    seen_faces[image_key],
                    m,
                )
            return False
        seen_faces[image_key] = m

    if logger is not None:
        logger.info(
            "Generated %d distinct nonzero images from %d surviving coordinate units.",
            len(seen_faces),
            len(domain_indices),
        )
        logger.info(
            "Result: PASSED. d_%s is injective on the surviving coordinate units.",
            face_index,
        )
    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify injectivity of diagonal faces on surviving coordinate units."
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
        logger.info(" VERIFYING INJECTIVITY OF d_i ON SURVIVING UNITS ")
        logger.info("======================================================")
        all_passed = True
        for shape in shapes:
            n_dim = dimen(np.empty(shape))
            for i in range(n_dim + 1):
                if not verify_face_map_injectivity(shape, i, logger=logger):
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
