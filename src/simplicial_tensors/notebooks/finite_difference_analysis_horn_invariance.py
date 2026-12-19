"""Horn-invariance finite-difference analysis along the canonical greedy path.

Shares exact count, canonical path, finite-difference, and logging routines
with :mod:`simplicial_tensors.notebooks.finite_difference_analysis` and does
not require Dask.
"""

from __future__ import annotations

from collections.abc import Iterable
import logging
from pathlib import Path
from typing import Union

from .finite_difference_analysis import (
    _analyze_shape_calculus,
    _generate_greedy_path,
    calculate_missing_indices_wrapper as _shared_count_wrapper,
    close_logger,
    compute_finite_differences,
    setup_logger,
    stirling2,
)

__all__ = [
    "setup_logger",
    "close_logger",
    "stirling2",
    "calculate_missing_indices_wrapper",
    "generate_greedy_path",
    "compute_finite_differences",
    "analyze_shape_calculus",
    "main",
]


def calculate_missing_indices_wrapper(shape: Iterable[int], horn_j: int = 0) -> int:
    """Return the exact missing-index count with validated memoization."""
    return _shared_count_wrapper(shape, horn_j)


def generate_greedy_path(
    target_shape: Iterable[int], horn_j: int = 0
) -> list[tuple[int, ...]]:
    """Generate the canonical minimal-step path forwarding ``horn_j``."""
    return _generate_greedy_path(
        target_shape, horn_j, calculate_missing_indices_wrapper
    )


def analyze_shape_calculus(
    target_shape: Iterable[int], logger: logging.Logger, horn_j: int = 0
) -> None:
    """Analyze exact counts and finite differences for the requested ``horn_j``."""
    _analyze_shape_calculus(
        target_shape,
        logger,
        horn_j,
        generate_greedy_path,
        calculate_missing_indices_wrapper,
    )


def main(log_dir: Union[str, Path, None] = None) -> str:
    logger, logfile_name = setup_logger(log_dir=log_dir)
    try:
        logger.info("The analyzer forwards horn_j through path selection and exact counts.")
        logger.info(f"Log file for this session: {logfile_name}\n")

        target_shape = (5, 4, 3, 3)

        logger.info("\n--- Analyzing shape (3,3,4,5) with outer horn j=0 ---")
        analyze_shape_calculus(target_shape, logger, horn_j=0)

        logger.info("\n" + "=" * 80 + "\n")

        logger.info("\n--- Analyzing shape (3,3,4,5) with inner horn j=1 ---")
        analyze_shape_calculus(target_shape, logger, horn_j=1)
    finally:
        close_logger(logger)
    return logfile_name


if __name__ == "__main__":
    main()
