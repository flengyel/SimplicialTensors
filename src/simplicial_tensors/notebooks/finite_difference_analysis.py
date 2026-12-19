"""Canonical path generation and exact finite-difference analysis for horn counts.

Counts use exact arbitrary-precision Python-integer inclusion-exclusion from
:mod:`simplicial_tensors.notebooks.horn_map_reduce` and do not require Dask.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, MappingView, Set as AbstractSet
from datetime import datetime
import itertools
import logging
import math
from pathlib import Path
from typing import Union

import numpy as np

from .horn_map_reduce import (
    _exact_int,
    _validate_horn_j,
    _validate_shape,
    count_missing_indices,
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

_wrapper_cache: dict[tuple[tuple[int, ...], int], int] = {}
_stirling_cache: dict[tuple[int, int], int] = {}
_logger_sequence = itertools.count(1)


def setup_logger(log_dir: Union[str, Path, None] = None) -> tuple[logging.Logger, str]:
    """Create a dedicated logger writing to console and a unique timestamped file.

    Each call returns ``(logger, logfile_name)`` with an isolated logger name
    and ``propagate = False`` so rapid repeated calls honor directory changes
    and never collide or duplicate output. Call :func:`close_logger` when done.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    seq = next(_logger_sequence)
    if log_dir is None:
        resolved_dir = (
            Path.cwd()
            / "experiments"
            / "results"
            / "finite_difference_analysis"
            / "runs"
            / "logs"
        )
    else:
        resolved_dir = Path(log_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)
    logfile_name = str(resolved_dir / f"analysis_log_{timestamp}_{seq:04d}.txt")

    logger = logging.getLogger(f"simplicial_tensors.calculus_analyzer.{seq}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    fh = logging.FileHandler(logfile_name, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)

    return logger, logfile_name


def close_logger(logger: logging.Logger) -> None:
    """Close and detach all handlers owned by ``logger``."""
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass


def stirling2(n: int, k: int) -> int:
    """Compute the Stirling number of the second kind ``S2(n, k)`` with memoization."""
    n = _exact_int(n, "n must be an exact integer")
    k = _exact_int(k, "k must be an exact integer")
    if (n, k) in _stirling_cache:
        return _stirling_cache[(n, k)]
    if k > n or k < 0 or n < 0:
        return 0
    if k == 0 and n == 0:
        return 1
    if k == 0 and n > 0:
        return 0
    if k == n:
        return 1
    if k == 1 and n > 0:
        return 1
    result = k * stirling2(n - 1, k) + stirling2(n - 1, k - 1)
    _stirling_cache[(n, k)] = result
    return result


def calculate_missing_indices_wrapper(shape: Iterable[int], horn_j: int = 0) -> int:
    """Return the exact missing-index count with validated memoization."""
    validated_shape = _validate_shape(shape)
    if not validated_shape:
        _validate_horn_j(horn_j, None)
        return 0
    validated_horn_j = _validate_horn_j(horn_j, min(validated_shape) - 1)
    cache_key = (tuple(sorted(validated_shape)), validated_horn_j)
    if cache_key in _wrapper_cache:
        return _wrapper_cache[cache_key]
    result = count_missing_indices(validated_shape, validated_horn_j)
    _wrapper_cache[cache_key] = result
    return result


def _generate_greedy_path(
    target_shape: Iterable[int],
    horn_j: int,
    count_fn: Callable[[tuple[int, ...], int], int],
    *,
    reverse_candidates: bool = False,
) -> list[tuple[int, ...]]:
    validated_target = _validate_shape(target_shape)
    if not validated_target:
        _validate_horn_j(horn_j, None)
        return []
    sorted_target = tuple(sorted(validated_target))
    min_val = sorted_target[0]
    validated_horn_j = _validate_horn_j(horn_j, min_val - 1)
    k = len(sorted_target)
    current_shape = (min_val,) * k
    path: list[tuple[int, ...]] = [current_shape]

    while current_shape != sorted_target:
        candidates = [
            current_shape[:i] + (current_shape[i] + 1,) + current_shape[i + 1 :]
            for i in range(k)
            if current_shape[i] < sorted_target[i]
        ]
        if reverse_candidates:
            candidates.reverse()
        if not candidates:
            break
        candidate_counts = {
            cand: count_fn(cand, validated_horn_j) for cand in candidates
        }
        best_next_shape = min(
            candidate_counts,
            key=lambda cand: (candidate_counts[cand], cand),
        )
        current_shape = best_next_shape
        path.append(current_shape)

    return path


def generate_greedy_path(
    target_shape: Iterable[int], horn_j: int = 0
) -> list[tuple[int, ...]]:
    """Generate the canonical minimal-step path from the fundamental shape to the target.

    Each move increments one axis without exceeding the sorted target and
    minimizes ``(count(candidate, horn_j), candidate)`` lexicographically,
    which fills coordinates from right to left.
    """
    return _generate_greedy_path(
        target_shape, horn_j, calculate_missing_indices_wrapper
    )


def compute_finite_differences(sequence: Iterable[int]) -> list[list[int]]:
    """Compute all orders of forward finite differences using exact Python integers."""
    if isinstance(sequence, np.ndarray):
        if sequence.ndim != 1:
            raise ValueError("sequence must be one-dimensional")
        if sequence.dtype.kind == "b" or sequence.dtype.kind not in "iuO":
            raise ValueError("sequence entries must be exact integers")
        raw_items: Iterable[object] = sequence.tolist()
    else:
        if isinstance(sequence, (str, bytes, bytearray, Mapping, AbstractSet, MappingView)):
            raise ValueError("sequence must be an ordered sequence of exact integers")
        if not isinstance(sequence, Iterable):
            raise ValueError("sequence must be an ordered sequence of exact integers")
        raw_items = sequence

    current_seq = [
        _exact_int(item, "sequence entries must be exact integers")
        for item in raw_items
    ]
    if len(current_seq) <= 1:
        return []
    all_diffs: list[list[int]] = []
    while len(current_seq) > 1:
        next_seq = [b - a for a, b in zip(current_seq, current_seq[1:])]
        all_diffs.append(next_seq)
        current_seq = next_seq
    return all_diffs


def _analyze_shape_calculus(
    target_shape: Iterable[int],
    logger: logging.Logger,
    horn_j: int,
    path_fn: Callable[[Iterable[int], int], list[tuple[int, ...]]],
    count_fn: Callable[[tuple[int, ...], int], int],
) -> None:
    logger.info(f"--- Analyzing Path to Shape: {target_shape} (horn_j={horn_j}) ---")
    path = path_fn(target_shape, horn_j)
    if not path:
        logger.info("Empty target shape; no path generated.")
        return
    fundamental_shape = path[0]
    k = len(fundamental_shape)
    dim_n = min(fundamental_shape) - 1
    predicted_count = (
        math.factorial(dim_n) * stirling2(k + 1, dim_n + 1)
        if k >= dim_n >= 0
        else 0
    )

    logger.info(f"Fundamental Shape: {fundamental_shape} (k={k}, N={dim_n})")
    logger.info(f"Predicted Count for Fundamental Shape: {predicted_count}")
    logger.info(f"Path contains {len(path)} steps.")
    logger.info(f"\nComputing exact counts along the path (horn_j={horn_j})...")
    counts = [count_fn(s, horn_j) for s in path]
    logger.info("Computation complete.")
    differences = compute_finite_differences(counts)

    log_output = "\n--- Finite Difference Calculus Table ---\n"
    max_shape_width = max(len(str(s)) for s in path)
    max_count_width = max(len(str(c)) for c in counts)
    check_col_width = len(f"(Predicted: {predicted_count}, Matches!)") + 2

    diff_widths = [
        max(max((len(str(d)) for d in diff_seq), default=0), 3)
        for diff_seq in differences
    ]
    header_parts = [
        f"{'Shape':<{max_shape_width}}",
        f"{'Count':>{max_count_width}}",
        f"{'Prediction Check':<{check_col_width}}",
    ]
    diff_headers = [f"D{i + 1}".rjust(w) for i, w in enumerate(diff_widths)]
    header = " | ".join(header_parts + diff_headers)
    log_output += header + "\n" + "-" * len(header) + "\n"

    for i, (shape, count) in enumerate(zip(path, counts)):
        row_parts = [f"{str(shape):<{max_shape_width}}", f"{count:>{max_count_width}}"]
        if i == 0:
            check_str = "Matches!" if count == predicted_count else "MISMATCH!"
            check_msg = f"(Predicted: {predicted_count}, {check_str})"
            row_parts.append(f"{check_msg:<{check_col_width}}")
        else:
            row_parts.append(f"{'':<{check_col_width}}")
        for j, diff_seq in enumerate(differences):
            if i < len(diff_seq):
                row_parts.append(str(diff_seq[i]).rjust(diff_widths[j]))
            else:
                row_parts.append(" " * diff_widths[j])
        log_output += " | ".join(row_parts) + "\n"
    logger.info(log_output)


def analyze_shape_calculus(
    target_shape: Iterable[int], logger: logging.Logger, horn_j: int = 0
) -> None:
    """Tabulate exact counts and finite differences along the canonical path."""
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
        logger.info(f"Log file for this session: {logfile_name}\n")
        logger.info("Running exact finite-difference analysis along canonical paths.")

        # k = 3 < n = 16 -> zero missing indices along the entire path.
        target_shape_k3_n16 = (17, 19, 23)
        analyze_shape_calculus(target_shape_k3_n16, logger)

        # k = 5 >= n = 3 -> canonical right-to-left path.
        target_shape_k5_n3 = (4, 4, 5, 7, 9)
        analyze_shape_calculus(target_shape_k5_n3, logger)
    finally:
        close_logger(logger)
    return logfile_name


if __name__ == "__main__":
    main()
