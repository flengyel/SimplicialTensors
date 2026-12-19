"""Tests for canonical greedy paths, exact finite differences, and analysis logging."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from simplicial_tensors.notebooks import (
    finite_difference_analysis as fda,
    finite_difference_analysis_horn_invariance as fdahi,
)
from simplicial_tensors.notebooks.horn_map_reduce import count_missing_indices


def _independent_right_to_left_path(target_shape: tuple[int, ...]) -> list[tuple[int, ...]]:
    if not target_shape:
        return []
    t = tuple(sorted(target_shape))
    m = t[0]
    current = [m] * len(t)
    path = [tuple(current)]
    for axis in range(len(t) - 1, -1, -1):
        while current[axis] < t[axis]:
            current[axis] += 1
            path.append(tuple(current))
    return path


def _oracle_missing_count(shape: tuple[int, ...], horn_j: int) -> int:
    dim_n = min(shape) - 1
    required = [k for k in range(dim_n + 1) if k != horn_j]
    return sum(
        1
        for coord in itertools.product(*(range(s) for s in shape))
        if all(label in coord for label in required)
    )


def test_both_count_wrappers_match_independent_enumeration_1274_cases():
    cases = 0
    for k in range(1, 5):
        for shape in itertools.product(range(1, 6), repeat=k):
            dim_n = min(shape) - 1
            for horn_j in range(dim_n + 1):
                expected = _oracle_missing_count(shape, horn_j)
                assert fda.calculate_missing_indices_wrapper(shape, horn_j) == expected
                assert fdahi.calculate_missing_indices_wrapper(shape, horn_j) == expected
                if len(set(shape)) == 1:
                    stirling_expected = (
                        math.factorial(dim_n) * fda.stirling2(k + 1, dim_n + 1)
                        if k >= dim_n
                        else 0
                    )
                    assert expected == stirling_expected
                cases += 1
    assert cases == 1274


def test_validation_precedes_cache_and_runs_even_with_no_moves():
    # Warm cache with integer 1, then ensure 1.0 / True are still rejected.
    assert fda.calculate_missing_indices_wrapper((2, 2), 1) == 3
    assert fdahi.calculate_missing_indices_wrapper((2, 2), 1) == 3

    for mod in (fda, fdahi):
        with pytest.raises(ValueError, match="horn_j"):
            mod.calculate_missing_indices_wrapper((2, 2), 1.0)
        with pytest.raises(ValueError, match="horn_j"):
            mod.calculate_missing_indices_wrapper((2, 2), True)
        with pytest.raises(ValueError, match="shape"):
            mod.calculate_missing_indices_wrapper((2.0, 2), 1)
        with pytest.raises(ValueError, match="shape"):
            mod.calculate_missing_indices_wrapper((True, 2), 0)
        # No move made on fundamental shape (3, 3), yet invalid horn_j must fail.
        with pytest.raises(ValueError, match="horn_j"):
            mod.generate_greedy_path((3, 3), horn_j=3)
        with pytest.raises(ValueError, match="horn_j"):
            mod.generate_greedy_path((3, 3), horn_j=-1)
        with pytest.raises(ValueError, match="shape"):
            mod.generate_greedy_path((0, 3), horn_j=0)
        assert mod.generate_greedy_path(()) == []


def test_canonical_path_and_third_difference_for_5_4_3_3():
    expected_path = [
        (3, 3, 3, 3),
        (3, 3, 3, 4),
        (3, 3, 3, 5),
        (3, 3, 4, 5),
    ]
    for mod in (fda, fdahi):
        path = mod.generate_greedy_path((5, 4, 3, 3), horn_j=0)
        assert path == expected_path
        counts = [mod.calculate_missing_indices_wrapper(s, 0) for s in path]
        assert counts == [50, 62, 74, 90]
        diffs = mod.compute_finite_differences(counts)
        assert diffs == [[12, 12, 16], [0, 4], [4]]

    # Reversed candidate order produces the identical canonical path.
    reversed_path = fda._generate_greedy_path(
        (5, 4, 3, 3), 0, fda.calculate_missing_indices_wrapper, reverse_candidates=True
    )
    assert reversed_path == expected_path

    # Verify the alternative greedy choice gives third difference -2.
    alt_path = [(3, 3, 3, 3), (3, 3, 4, 3), (3, 3, 4, 4), (3, 3, 4, 5)]
    alt_counts = [count_missing_indices(s, 0) for s in alt_path]
    assert alt_counts == [50, 62, 76, 90]
    assert fda.compute_finite_differences(alt_counts)[-1] == [-2]


def test_canonical_path_matches_right_to_left_and_step_minimum_oracle():
    total_feasible = 0
    total_target_step_pairs = 0
    for k in range(1, 6):
        for target in itertools.combinations_with_replacement(range(1, 7), k):
            path = fda.generate_greedy_path(target)
            expected = _independent_right_to_left_path(target)
            assert path == expected
            m = target[0]
            assert len(path) == 1 + sum(a - m for a in target)
            assert path[0] == (m,) * k and path[-1] == target

            # Group all feasible shapes m <= a_i <= target_i by step = sum(a_i - m).
            by_step: dict[int, list[tuple[int, ...]]] = {}
            for feasible in itertools.product(*(range(m, bound + 1) for bound in target)):
                step = sum(a - m for a in feasible)
                by_step.setdefault(step, []).append(feasible)
                total_feasible += 1

            for step, shapes_at_step in by_step.items():
                total_target_step_pairs += 1
                min_count = min(count_missing_indices(s, 0) for s in shapes_at_step)
                assert count_missing_indices(path[step], 0) == min_count

    assert total_feasible == 36530
    assert total_target_step_pairs == 3562

    # Permuted targets, k < n, n = 0, repeated entries, and fundamental shapes.
    assert fda.generate_greedy_path((7, 5, 4, 9, 4)) == _independent_right_to_left_path(
        (4, 4, 5, 7, 9)
    )
    assert fda.generate_greedy_path((17, 19, 23)) == _independent_right_to_left_path((17, 19, 23))
    assert fda.generate_greedy_path((1, 3, 2)) == [(1, 1, 1), (1, 1, 2), (1, 1, 3), (1, 2, 3)]
    assert fda.generate_greedy_path((4, 4, 4)) == [(4, 4, 4)]


@pytest.mark.parametrize("module", [fda, fdahi])
def test_horn_j_is_forwarded_through_analysis_path_and_counts(module, monkeypatch, tmp_path):
    seen_counts: list[tuple[tuple[int, ...], int]] = []
    seen_paths: list[tuple[tuple[int, ...], int]] = []
    real_count = module.calculate_missing_indices_wrapper
    real_path = module.generate_greedy_path

    def spy_count(shape, horn_j=0):
        seen_counts.append((tuple(shape), horn_j))
        return real_count(shape, horn_j)

    def spy_path(target_shape, horn_j=0):
        seen_paths.append((tuple(target_shape), horn_j))
        return real_path(target_shape, horn_j)

    monkeypatch.setattr(module, "calculate_missing_indices_wrapper", spy_count)
    monkeypatch.setattr(module, "generate_greedy_path", spy_path)

    logger, logfile = module.setup_logger(log_dir=tmp_path)
    try:
        module.analyze_shape_calculus((5, 4, 3, 3), logger, horn_j=1)
    finally:
        module.close_logger(logger)

    assert seen_paths == [((5, 4, 3, 3), 1)]
    assert len(seen_counts) > 0
    assert all(j == 1 for _, j in seen_counts)
    assert Path(logfile).exists()


def test_compute_finite_differences_exact_python_integers():
    for mod in (fda, fdahi):
        assert mod.compute_finite_differences([]) == []
        assert mod.compute_finite_differences([42]) == []
        assert mod.compute_finite_differences([0, 2**63, 0]) == [
            [2**63, -(2**63)],
            [-(2**64)],
        ]
        assert mod.compute_finite_differences([2**100, 2**100 + 3, 2**100 + 9]) == [
            [3, 6],
            [3],
        ]
        assert mod.compute_finite_differences(np.array([-128, 127], dtype=np.int8)) == [[255]]
        assert mod.compute_finite_differences(np.array([255, 0], dtype=np.uint8)) == [[-255]]
        assert mod.compute_finite_differences(np.array([2**63, 0], dtype=np.uint64)) == [
            [-(2**63)]
        ]


def test_setup_logger_honors_directory_changes_and_avoids_duplicates(tmp_path, monkeypatch):
    dir1 = tmp_path / "logs_a"
    dir2 = tmp_path / "logs_b"
    logger1, file1 = fda.setup_logger(log_dir=dir1)
    logger2, file2 = fdahi.setup_logger(log_dir=dir2)
    logger3, file3 = fda.setup_logger(log_dir=dir1)
    try:
        logger1.info("ONLY_IN_1")
        logger2.info("ONLY_IN_2")
        logger3.info("ONLY_IN_3")
    finally:
        fda.close_logger(logger1)
        fdahi.close_logger(logger2)
        fda.close_logger(logger3)

    assert len({file1, file2, file3}) == 3
    assert Path(file1).parent == dir1
    assert Path(file2).parent == dir2
    assert Path(file3).parent == dir1
    assert Path(file1).read_text(encoding="utf-8").strip() == "ONLY_IN_1"
    assert Path(file2).read_text(encoding="utf-8").strip() == "ONLY_IN_2"
    assert Path(file3).read_text(encoding="utf-8").strip() == "ONLY_IN_3"
    assert not logger1.handlers and not logger2.handlers and not logger3.handlers

    # Default directory under current working directory.
    monkeypatch.chdir(tmp_path)
    default_logger, default_file = fda.setup_logger()
    try:
        default_logger.info("DEFAULT_LOG_OK")
    finally:
        fda.close_logger(default_logger)
    expected_dir = tmp_path / "experiments" / "results" / "finite_difference_analysis" / "runs" / "logs"
    assert Path(default_file).parent == expected_dir
    assert "DEFAULT_LOG_OK" in Path(default_file).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("module_name", "expected_fragments"),
    [
        (
            "simplicial_tensors.notebooks.finite_difference_analysis",
            ["(4, 4, 5, 7, 9)", "870", "(17, 19, 23)"],
        ),
        (
            "simplicial_tensors.notebooks.finite_difference_analysis_horn_invariance",
            ["(3, 3, 3, 4)", "(3, 3, 3, 5)", "50", "62", "74", "90", "horn_j=1"],
        ),
    ],
)
def test_finite_difference_modules_execute_main_and_write_tables(
    module_name, expected_fragments, tmp_path
):
    result = subprocess.run(
        [sys.executable, "-m", module_name],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    log_dir = tmp_path / "experiments" / "results" / "finite_difference_analysis" / "runs" / "logs"
    logs = list(log_dir.glob("analysis_log_*.txt"))
    assert len(logs) == 1
    content = logs[0].read_text(encoding="utf-8")
    for fragment in expected_fragments:
        assert fragment in content
    assert "MISMATCH" not in content
    assert result.returncode == 0
