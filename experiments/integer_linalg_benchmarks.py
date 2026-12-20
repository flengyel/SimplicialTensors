"""Auditable coefficient-growth and timing benchmarks for integer_linalg.

Measures intermediate bit-length growth separately from uninstrumented timings
and process peak RSS by importing ``simplicial_tensors.integer_linalg`` directly
inside fresh worker processes without duplicating normal-form algorithms.

Independent verification checks exact input rank over Q, certificate match to
the actual input matrix, and full integral kernel primitivity via an
independent SymPy Hermite normal form check on ``K.T``.

Outputs are written only under ``experiments/results/integer_linalg_benchmarks/runs/``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np
import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form as sympy_hnf
from sympy.polys.matrices import DomainMatrix

from simplicial_tensors import integer_linalg as impl_mod
from simplicial_tensors.integer_linalg import (
    HermiteResult,
    SmithResult,
    column_hnf,
    integral_kernel,
    smith_normal_form,
)
from simplicial_tensors.integral_tensor_complex import integral_generated_complex
from simplicial_tensors.tensor_geometry import incidence_matrix

DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "results"
    / "integer_linalg_benchmarks"
    / "runs"
)
DEFAULT_DENSE_SEEDS = (20261219, 20261220, 20261221)
DEFAULT_DENSE_SIZES = (8, 12, 16, 20)
DEFAULT_PROBE_SIZES = (25, 30)
DEFAULT_ROUTINES = ("column_hnf", "smith_normal_form", "integral_kernel")
VALID_ROUTINES = frozenset(DEFAULT_ROUTINES)
CENSORED_STATUSES = frozenset({"censored_bits", "censored_timeout", "censored_memory"})


class BitLengthLimitExceeded(RuntimeError):
    """Raised by the private observer when a tracked integer exceeds ``max_bits``."""

    def __init__(self, *, step: int, matrix_name: str, observed_bits: int, max_bits: int):
        super().__init__(
            f"{matrix_name} exceeded {max_bits}-bit limit at step {step} (observed {observed_bits} bits)"
        )
        self.step = step
        self.matrix_name = matrix_name
        self.observed_bits = observed_bits
        self.max_bits = max_bits


def max_bit_length(values: Any) -> int:
    """Return max ``abs(int(x)).bit_length()`` over a matrix or iterable (0 if empty)."""
    if values is None:
        return 0
    if isinstance(values, sp.MatrixBase):
        best = 0
        for entry in values:
            bits = abs(int(entry)).bit_length()
            if bits > best:
                best = bits
        return best
    if isinstance(values, list) and values and isinstance(values[0], list):
        best = 0
        for row in values:
            for entry in row:
                bits = abs(int(entry)).bit_length()
                if bits > best:
                    best = bits
        return best
    best = 0
    for entry in values:
        bits = abs(int(entry)).bit_length()
        if bits > best:
            best = bits
    return best


def matrix_digest(rows: list[list[int]]) -> str:
    """Return SHA-256 of compact JSON ``separators=(',', ':')`` encoding of rows."""
    payload = json.dumps(rows, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def dense_matrix(seed: int, size: int) -> list[list[int]]:
    """Draw a ``size x size`` matrix in ``[-5, 5]`` with a fresh generator."""
    return (
        np.random.default_rng(seed)
        .integers(-5, 6, size=(size, size), dtype=np.int64)
        .tolist()
    )


def dense_rect_matrix(seed: int, rows: int, cols: int) -> list[list[int]]:
    """Draw a ``rows x cols`` matrix in ``[-5, 5]`` with a fresh generator."""
    return (
        np.random.default_rng(seed)
        .integers(-5, 6, size=(rows, cols), dtype=np.int64)
        .tolist()
    )


def _matrix_to_rows(matrix: sp.MatrixBase) -> list[list[int]]:
    return [[int(matrix[i, j]) for j in range(matrix.cols)] for i in range(matrix.rows)]


def _is_exact_sympy_int_matrix(value: Any) -> bool:
    return isinstance(value, sp.MatrixBase) and all(
        isinstance(entry, sp.Integer) for entry in value
    )


def _independent_rank_over_q(matrix: sp.MatrixBase) -> int:
    """Compute exact rank over Q independently of simplicial_tensors.integer_linalg."""
    if not _is_exact_sympy_int_matrix(matrix):
        raise TypeError("Expected an exact SymPy integer matrix.")
    if matrix.rows == 0 or matrix.cols == 0:
        return 0
    return int(DomainMatrix.from_Matrix(matrix).to_field().rank())


class BitLengthObserver:
    """Private observer recording op counts and bit-length peaks at every elementary update."""

    def __init__(self, *, max_bits: int | None = None):
        self.max_bits = max_bits
        self.ops: Counter[str] = Counter()
        self.steps: int = 0
        self.inverse_peak_observable: bool = False
        self.peaks: dict[str, int | None] = {
            "work": None,
            "left": None,
            "right": None,
            "left_inverse": None,
            "right_inverse": None,
        }

    def _update(self, name: str, values: Any, *, step: int) -> None:
        bits = max_bit_length(values)
        prev = self.peaks[name]
        if prev is None or bits > prev:
            self.peaks[name] = bits
        if self.max_bits is not None and bits > self.max_bits:
            raise BitLengthLimitExceeded(
                step=step,
                matrix_name=name,
                observed_bits=bits,
                max_bits=self.max_bits,
            )

    def on_init(
        self,
        *,
        work: list[list[int]],
        left: list[list[int]] | None = None,
        right: list[list[int]] | None = None,
        left_inverse: list[list[int]] | None = None,
        right_inverse: list[list[int]] | None = None,
        inverse_peak_observable: bool = False,
    ) -> None:
        self.inverse_peak_observable = bool(inverse_peak_observable)
        self._update("work", work, step=0)
        if left is not None:
            self._update("left", left, step=0)
        if right is not None:
            self._update("right", right, step=0)
        if left_inverse is not None:
            self._update("left_inverse", left_inverse, step=0)
        if right_inverse is not None:
            self._update("right_inverse", right_inverse, step=0)

    def on_op(
        self,
        kind: str,
        *,
        work_slice: Any = None,
        left_slice: Any = None,
        right_slice: Any = None,
        left_inv_slice: Any = None,
        right_inv_slice: Any = None,
    ) -> None:
        next_step = self.steps + 1
        if work_slice is not None:
            self._update("work", work_slice, step=next_step)
        if left_slice is not None:
            self._update("left", left_slice, step=next_step)
        if right_slice is not None:
            self._update("right", right_slice, step=next_step)
        if left_inv_slice is not None:
            self._update("left_inverse", left_inv_slice, step=next_step)
        if right_inv_slice is not None:
            self._update("right_inverse", right_inv_slice, step=next_step)
        self.steps = next_step
        self.ops[kind] += 1

    def op_counts(self) -> dict[str, int]:
        counts = {
            "swap_row": self.ops["swap_row"],
            "swap_col": self.ops["swap_col"],
            "add_row": self.ops["add_row"],
            "add_col": self.ops["add_col"],
            "neg_row": self.ops["neg_row"],
            "neg_col": self.ops["neg_col"],
        }
        counts["total_ops"] = sum(counts.values())
        return counts


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    family: str
    shape: tuple[int, int]
    rows: list[list[int]]
    generator: dict[str, Any]

    @property
    def digest(self) -> str:
        return matrix_digest(self.rows)

    @property
    def input_id(self) -> dict[str, Any]:
        return {"shape": list(self.shape), "digest": self.digest}

    def to_matrix_input(self) -> sp.ImmutableMatrix:
        m, n = self.shape
        if m == 0 or n == 0:
            return sp.ImmutableMatrix.zeros(m, n)
        return sp.ImmutableMatrix(self.rows)


def build_smoke_cases() -> list[BenchmarkCase]:
    """Deterministic small suite covering edge shapes, large entries, kernels, and homology."""
    large = 2**120 + 17
    inc_complex = integral_generated_complex(incidence_matrix((2, 1, 0)))
    hom_gen = _matrix_to_rows(inc_complex.generator_matrices[1])
    raw_cases: list[tuple[str, tuple[int, int], list[list[int]], dict[str, Any]]] = [
        ("zero_0x0", (0, 0), [], {"kind": "empty", "shape": [0, 0]}),
        ("empty_0x3", (0, 3), [], {"kind": "empty", "shape": [0, 3]}),
        ("empty_3x0", (3, 0), [[], [], []], {"kind": "empty", "shape": [3, 0]}),
        ("zero_3x4", (3, 4), [[0] * 4 for _ in range(3)], {"kind": "zero", "shape": [3, 4]}),
        (
            "tall_5x3_full",
            (5, 3),
            [[2, 1, -1], [0, 3, 2], [1, -2, 4], [3, 0, -1], [-1, 2, 1]],
            {"kind": "fixed", "description": "tall full column rank"},
        ),
        (
            "wide_3x5_dep",
            (3, 5),
            [[2, 4, 1, 3, -1], [0, 6, 3, 9, 3], [2, 10, 4, 12, 2]],
            {"kind": "fixed", "description": "wide dependent columns"},
        ),
        (
            "square_4x4_dep",
            (4, 4),
            [[2, 4, 6, 8], [1, 3, 5, 7], [3, 7, 11, 15], [1, 1, 1, 1]],
            {"kind": "fixed", "description": "dependent rank-2 square"},
        ),
        (
            "square_4x4_full",
            (4, 4),
            [[3, -1, 2, 0], [1, 4, -2, 1], [0, 2, 5, -3], [-2, 1, 1, 4]],
            {"kind": "fixed", "description": "full-rank square"},
        ),
        (
            "large_entries_2x3",
            (2, 3),
            [[large, large + 1, -large], [2 * large, 2 * large + 2, large]],
            {"kind": "fixed", "description": "entries exceeding 64 bits with nontrivial kernel"},
        ),
        (
            "kernel_2_1_1",
            (1, 3),
            [[2, 1, 1]],
            {"kind": "fixed", "description": "integral parity kernel witness"},
        ),
        (
            "kernel_2_3_5",
            (1, 3),
            [[2, 3, 5]],
            {"kind": "fixed", "description": "rational-clearing regression"},
        ),
        (
            "integral_homology_inc_210_deg1",
            (len(hom_gen), len(hom_gen[0]) if hom_gen else 0),
            hom_gen,
            {"kind": "integral_tensor_complex", "input": "incidence((2,1,0))", "degree": 1},
        ),
    ]
    return [
        BenchmarkCase(name=name, family="smoke", shape=shape, rows=rows, generator=gen)
        for name, shape, rows, gen in raw_cases
    ]


def build_nullity_cases() -> list[BenchmarkCase]:
    """Deterministic selection with nonzero nullity for kernel comparisons."""
    inc_complex = integral_generated_complex(incidence_matrix((2, 1, 0)))
    hom_gen = _matrix_to_rows(inc_complex.generator_matrices[1])
    w8x12 = dense_rect_matrix(20261219, 8, 12)
    w10x15 = dense_rect_matrix(20261219, 10, 15)
    # 12x12 rank-deficient product (12x8) * (8x12) with nullity >= 4.
    rng = np.random.default_rng(20261219)
    left_f = rng.integers(-3, 4, size=(12, 8), dtype=np.int64)
    right_f = rng.integers(-3, 4, size=(8, 12), dtype=np.int64)
    dep12 = (left_f @ right_f).tolist()

    raw_cases: list[tuple[str, tuple[int, int], list[list[int]], dict[str, Any]]] = [
        (
            "integral_homology_inc_210_deg1",
            (len(hom_gen), len(hom_gen[0]) if hom_gen else 0),
            hom_gen,
            {"kind": "integral_tensor_complex", "input": "incidence((2,1,0))", "degree": 1},
        ),
        (
            "wide_3x5_dep",
            (3, 5),
            [[2, 4, 1, 3, -1], [0, 6, 3, 9, 3], [2, 10, 4, 12, 2]],
            {"kind": "fixed", "description": "wide dependent columns (nullity 3)"},
        ),
        (
            "wide_s20261219_8x12",
            (8, 12),
            w8x12,
            {
                "kind": "numpy_default_rng",
                "seed": 20261219,
                "low": -5,
                "high": 6,
                "size": [8, 12],
                "dtype": "int64",
            },
        ),
        (
            "wide_s20261219_10x15",
            (10, 15),
            w10x15,
            {
                "kind": "numpy_default_rng",
                "seed": 20261219,
                "low": -5,
                "high": 6,
                "size": [10, 15],
                "dtype": "int64",
            },
        ),
        (
            "dep_s20261219_12x12",
            (12, 12),
            dep12,
            {
                "kind": "numpy_default_rng_product",
                "seed": 20261219,
                "left_shape": [12, 8],
                "right_shape": [8, 12],
                "low": -3,
                "high": 4,
            },
        ),
    ]
    return [
        BenchmarkCase(name=name, family="nullity", shape=shape, rows=rows, generator=gen)
        for name, shape, rows, gen in raw_cases
    ]


def build_dense_cases(
    seeds: tuple[int, ...] = DEFAULT_DENSE_SEEDS,
    sizes: tuple[int, ...] = DEFAULT_DENSE_SIZES,
) -> list[BenchmarkCase]:
    """Build dense ``n x n`` integer cases over ``[-5, 5]`` with fresh RNG per size."""
    cases: list[BenchmarkCase] = []
    for seed in seeds:
        for size in sizes:
            rows = dense_matrix(seed, size)
            cases.append(
                BenchmarkCase(
                    name=f"dense_s{seed}_n{size}",
                    family="dense",
                    shape=(size, size),
                    rows=rows,
                    generator={
                        "kind": "numpy_default_rng",
                        "seed": seed,
                        "low": -5,
                        "high": 6,
                        "size": [size, size],
                        "dtype": "int64",
                    },
                )
            )
    return cases


def _run_routine(
    routine: str,
    matrix: sp.ImmutableMatrix,
    *,
    observer: BitLengthObserver | None = None,
):
    if routine == "column_hnf":
        return column_hnf(matrix, _observer=observer)
    if routine == "smith_normal_form":
        return smith_normal_form(matrix, _observer=observer)
    if routine == "integral_kernel":
        return integral_kernel(matrix, _observer=observer)
    raise ValueError(f"Unknown routine: {routine}")


def _verify_output(routine: str, matrix: sp.MatrixBase, result: Any) -> tuple[bool, int]:
    """Independently verify exact normal-form certificates or full integral kernels.

    Always returns ``(passed, input_rank)`` where ``input_rank`` is computed
    independently of ``result``.  For ``integral_kernel``, verifies exact
    integer entries, shape ``(n, n - r)``, annihilation ``A * K == 0``, and
    existence of an integral left inverse via SymPy's ``hermite_normal_form(K.T) == I_z``.
    For ``column_hnf`` and ``smith_normal_form``, verifies that the certificate
    applies to the actual supplied input ``matrix`` as well as ``result.verify()``.
    """
    if routine not in VALID_ROUTINES:
        raise ValueError(f"Unknown routine: {routine}")
    if not _is_exact_sympy_int_matrix(matrix):
        raise TypeError("Benchmark input matrix must be an exact SymPy integer matrix.")
    A = sp.ImmutableMatrix(matrix)
    input_rank = _independent_rank_over_q(A)
    m, n = A.shape

    if routine == "column_hnf":
        try:
            ok = (
                isinstance(result, HermiteResult)
                and _is_exact_sympy_int_matrix(result.original)
                and result.original == A
                and bool(result.verify())
                and result.rank == input_rank
            )
        except (TypeError, ValueError, AttributeError):
            ok = False
        return bool(ok), input_rank

    if routine == "smith_normal_form":
        try:
            ok = (
                isinstance(result, SmithResult)
                and _is_exact_sympy_int_matrix(result.original)
                and result.original == A
                and bool(result.verify())
                and result.rank == input_rank
            )
        except (TypeError, ValueError, AttributeError):
            ok = False
        return bool(ok), input_rank

    # routine == "integral_kernel"
    nullity = n - input_rank
    if not _is_exact_sympy_int_matrix(result):
        return False, input_rank
    if result.shape != (n, nullity):
        return False, input_rank
    try:
        K = sp.ImmutableMatrix(result)
        if any(A * K):
            return False, input_rank
        if nullity == 0:
            return True, input_rank
        # Independent primitivity / integral left-inverse check: im_Z(K^T) == Z^z.
        hnf_kt = sympy_hnf(K.T)
        return bool(hnf_kt == sp.eye(nullity)), input_rank
    except (TypeError, ValueError, AttributeError):
        return False, input_rank


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_info_for_path(path: Path) -> tuple[str, bool | None]:
    directory = path.parent if path.is_file() else path
    try:
        rev_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=False,
        )
        if rev_proc.returncode != 0:
            return "unknown", None
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=False,
        )
        dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        return rev_proc.stdout.strip(), dirty
    except OSError:
        return "unknown", None


def _provenance_metadata() -> dict[str, Any]:
    driver_path = Path(__file__).resolve()
    impl_path = Path(impl_mod.__file__).resolve()
    driver_rev, driver_dirty = _git_info_for_path(driver_path)
    impl_rev, impl_dirty = _git_info_for_path(impl_path)
    return {
        "driver_path": str(driver_path),
        "driver_source_sha256": _file_sha256(driver_path),
        "driver_git_revision": driver_rev,
        "driver_git_dirty": driver_dirty,
        "impl_module_path": str(impl_path),
        "impl_source_sha256": _file_sha256(impl_path),
        "impl_git_revision": impl_rev,
        "impl_git_dirty": impl_dirty,
        "python_executable": sys.executable,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "sympy": sp.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _check_expected_impl_rev(provenance: dict[str, Any], expected_impl_rev: str | None) -> None:
    if not expected_impl_rev:
        return
    actual = provenance["impl_git_revision"]
    if not actual or actual == "unknown" or not actual.startswith(expected_impl_rev):
        raise RuntimeError(
            f"Worker loaded implementation revision {actual!r} from "
            f"{provenance['impl_module_path']}, expected prefix {expected_impl_rev!r}."
        )


def _peak_rss_kib() -> int:
    # On Linux, ru_maxrss is reported in kibibytes (KiB); on macOS, bytes.
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw // 1024
    return raw


def _apply_mem_limit(mem_mb: int | None) -> tuple[bool, str]:
    if mem_mb is None:
        return False, "No memory limit requested."
    if mem_mb <= 0:
        return False, f"Invalid nonpositive memory limit: {mem_mb}."
    limit_bytes = mem_mb * 1024 * 1024
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        target = limit_bytes if hard == resource.RLIM_INFINITY else min(limit_bytes, hard)
        resource.setrlimit(resource.RLIMIT_AS, (target, hard))
        new_soft, _ = resource.getrlimit(resource.RLIMIT_AS)
        if new_soft == target:
            return True, f"RLIMIT_AS soft limit applied: {new_soft} bytes ({mem_mb} MiB requested)."
        return False, f"RLIMIT_AS soft limit after setrlimit was {new_soft}, expected {target}."
    except (ValueError, OSError) as exc:
        return False, f"Failed to apply RLIMIT_AS ({mem_mb} MiB): {exc}"


def measure_growth(
    case: BenchmarkCase,
    routine: str,
    *,
    max_bits: int | None = None,
    check_observer_invariance: bool = True,
) -> dict[str, Any]:
    """Run an instrumented growth measurement and validate outputs independently."""
    matrix = case.to_matrix_input()
    observer = BitLengthObserver(max_bits=max_bits)
    provenance = _provenance_metadata()
    record: dict[str, Any] = {
        "case": case.name,
        "family": case.family,
        "routine": routine,
        "shape": list(case.shape),
        "digest": case.digest,
        "input_id": case.input_id,
        "generator": case.generator,
        "max_bits_limit": max_bits,
        "provenance": provenance,
    }
    try:
        result = _run_routine(routine, matrix, observer=observer)
    except BitLengthLimitExceeded as exc:
        record.update(
            {
                "status": "censored_bits",
                "rank": "unknown",
                "verified": None,
                "verification_status": "skipped",
                "verification_note": "Skipped because execution stopped at configured max_bits limit.",
                "observer_invariant": None,
                "observer_comparison_status": "skipped",
                "observer_comparison_note": "Skipped because instrumented run stopped at max_bits limit.",
                "last_completed_step": observer.steps,
                "exceeded_at_step": exc.step,
                "exceeded_matrix": exc.matrix_name,
                "observed_lower_bound_bits": exc.observed_bits,
                "op_counts": observer.op_counts(),
                "peaks": {
                    "working": observer.peaks["work"],
                    "left": observer.peaks["left"],
                    "right": observer.peaks["right"],
                    "left_inverse": (
                        observer.peaks["left_inverse"]
                        if observer.inverse_peak_observable
                        else ("unknown" if observer.peaks["left"] is not None else None)
                    ),
                    "right_inverse": (
                        observer.peaks["right_inverse"]
                        if observer.inverse_peak_observable
                        else "unknown"
                    ),
                },
                "finals": None,
                "inverse_peak_observable": observer.inverse_peak_observable,
                "inverse_observation_note": (
                    "Incremental inverse updates observed at every elementary step."
                    if observer.inverse_peak_observable
                    else "Library matrix.inv() internal intermediate peaks are not observable."
                ),
            }
        )
        return record

    verified, rank = _verify_output(routine, matrix, result)
    verification_status = "passed" if verified else "failed"

    observer_invariant: bool | None = None
    if check_observer_invariance:
        plain = _run_routine(routine, matrix, observer=None)
        observer_invariant = bool(result == plain)
        observer_comparison_status = "passed" if observer_invariant else "failed"
        observer_comparison_note = (
            "Ran uninstrumented second call and confirmed exact equality."
            if observer_invariant
            else "Instrumented output differed from uninstrumented control call."
        )
    else:
        observer_comparison_status = "skipped"
        observer_comparison_note = (
            "Skipped by caller configuration (check_observer_invariance=False)."
        )

    if routine == "column_hnf":
        finals: dict[str, Any] = {
            "form": max_bit_length(result.basis),
            "kernel": None,
            "left_transform": None,
            "right_transform": max_bit_length(result.transform),
            "left_inverse": None,
            "right_inverse": max_bit_length(result.inverse_transform),
        }
        finals_note = "All returned HNF matrices observed directly."
        peaks = {
            "working": observer.peaks["work"],
            "left": None,
            "right": observer.peaks["right"],
            "left_inverse": None,
            "right_inverse": (
                observer.peaks["right_inverse"]
                if observer.inverse_peak_observable
                else "unknown"
            ),
        }
    elif routine == "smith_normal_form":
        finals = {
            "form": max_bit_length(result.diagonal),
            "kernel": None,
            "left_transform": max_bit_length(result.left),
            "right_transform": max_bit_length(result.right),
            "left_inverse": max_bit_length(result.left_inverse),
            "right_inverse": max_bit_length(result.right_inverse),
        }
        finals_note = "All returned Smith matrices observed directly."
        peaks = {
            "working": observer.peaks["work"],
            "left": observer.peaks["left"],
            "right": observer.peaks["right"],
            "left_inverse": (
                observer.peaks["left_inverse"]
                if observer.inverse_peak_observable
                else "unknown"
            ),
            "right_inverse": (
                observer.peaks["right_inverse"]
                if observer.inverse_peak_observable
                else "unknown"
            ),
        }
    else:
        left_used = observer.peaks["left"] is not None
        finals = {
            "form": max_bit_length(result),
            "kernel": max_bit_length(result),
            "left_transform": "unknown" if left_used else None,
            "right_transform": "unknown",
            "left_inverse": "unknown" if left_used else None,
            "right_inverse": "unknown",
        }
        finals_note = (
            "integral_kernel returns only the n x z kernel basis K; full transform and inverse "
            "final sizes are not returned and are marked unknown."
        )
        peaks = {
            "working": observer.peaks["work"],
            "left": observer.peaks["left"],
            "right": observer.peaks["right"],
            "left_inverse": (
                observer.peaks["left_inverse"]
                if observer.inverse_peak_observable
                else ("unknown" if left_used else None)
            ),
            "right_inverse": (
                observer.peaks["right_inverse"]
                if observer.inverse_peak_observable
                else "unknown"
            ),
        }

    status = "completed"
    if not verified:
        status = "verification_failed"
    elif observer_comparison_status == "failed":
        status = "observer_mismatch"

    record.update(
        {
            "status": status,
            "rank": rank,
            "nullity": case.shape[1] - rank,
            "verified": verified,
            "verification_status": verification_status,
            "observer_invariant": observer_invariant,
            "observer_comparison_status": observer_comparison_status,
            "observer_comparison_note": observer_comparison_note,
            "op_counts": observer.op_counts(),
            "peaks": peaks,
            "finals": finals,
            "finals_note": finals_note,
            "inverse_peak_observable": observer.inverse_peak_observable,
            "inverse_observation_note": (
                "Incremental inverse updates observed at every elementary step."
                if observer.inverse_peak_observable
                else "Library matrix.inv() internal intermediate peaks are not observable."
            ),
        }
    )
    return record


def _snapshot_result(result: Any) -> Any:
    """Protect against in-place mutation of mutable matrices without coercing entries."""
    if isinstance(result, (sp.MutableDenseMatrix, sp.MutableSparseMatrix)):
        return result.copy()
    return result


def _run_timing_in_process(
    case: BenchmarkCase,
    routine: str,
    *,
    warmup: int = 1,
    repeats: int = 3,
    expected_impl_rev: str | None = None,
) -> dict[str, Any]:
    """Run uninstrumented timing inside a fresh worker process.

    Retains all ``repeats`` measured returns through the peak-RSS sample and
    independently verifies every measured return in order outside the timed
    intervals.
    """
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    provenance = _provenance_metadata()
    _check_expected_impl_rev(provenance, expected_impl_rev)

    matrix = case.to_matrix_input()
    for _ in range(warmup):
        _run_routine(routine, matrix, observer=None)
    times: list[float] = []
    measured_results: list[Any] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = _run_routine(routine, matrix, observer=None)
        t1 = time.perf_counter()
        times.append(t1 - t0)
        measured_results.append(_snapshot_result(result))

    # Sample RSS BEFORE post-run verification so verification memory is excluded;
    # retained measured outputs are included in ru_maxrss and labeled explicitly.
    rss_kib = _peak_rss_kib()

    repetition_verifications: list[dict[str, Any]] = []
    failed_repetitions: list[int] = []
    rank: int | None = None
    for rep_idx, measured in enumerate(measured_results, start=1):
        rep_ok, rep_rank = _verify_output(routine, matrix, measured)
        if rank is None:
            rank = rep_rank
        elif rep_rank != rank:
            rep_ok = False
        repetition_verifications.append(
            {
                "repetition": rep_idx,
                "verified": bool(rep_ok),
                "verification_status": "passed" if rep_ok else "failed",
            }
        )
        if not rep_ok:
            failed_repetitions.append(rep_idx)

    assert rank is not None
    verified_count = len(repetition_verifications) - len(failed_repetitions)
    all_verified = (
        len(times) == repeats
        and len(measured_results) == repeats
        and len(failed_repetitions) == 0
    )
    return {
        "case": case.name,
        "family": case.family,
        "routine": routine,
        "shape": list(case.shape),
        "digest": case.digest,
        "input_id": case.input_id,
        "status": "completed" if all_verified else "verification_failed",
        "rank": rank,
        "nullity": case.shape[1] - rank,
        "verified": all_verified,
        "verification_status": "passed" if all_verified else "failed",
        "repetition_verifications": repetition_verifications,
        "failed_repetitions": failed_repetitions,
        "verified_count": verified_count,
        "measured_count": len(times),
        "observer_comparison_status": "skipped",
        "observer_comparison_note": "Uninstrumented timing run does not invoke observer.",
        "warmup": warmup,
        "repeats": repeats,
        "wall_times_s": times,
        "median_s": statistics.median(times) if all_verified else None,
        "peak_rss_kib": rss_kib,
        "peak_rss_mib": round(rss_kib / 1024.0, 3),
        "rss_scope": "sampled_after_timed_loop_before_verification",
        "rss_note": (
            "Linux ru_maxrss process high-water mark including interpreter startup, "
            "imports, warm-up, timed calls, and retained outputs for all measured "
            "repetitions; sampled before post-run verification."
        ),
        "retained_results_during_rss_sample": True,
        "rss_units": "KiB (Linux ru_maxrss) / MiB",
        "timing_scope": {
            "includes_import": False,
            "includes_generator": False,
            "includes_input_assembly": False,
            "includes_input_validation": True,
            "includes_warmup": False,
            "includes_verification": False,
            "includes_observer_comparison": False,
            "instrumented": False,
        },
        "provenance": provenance,
    }


def _worker_cmd(impl_python: str | None, worker_flag: str) -> list[str]:
    exe = impl_python or sys.executable
    return [exe, str(Path(__file__).resolve()), worker_flag]


def measure_growth_subprocess(
    case: BenchmarkCase,
    routine: str,
    *,
    max_bits: int | None = None,
    check_observer_invariance: bool = True,
    timeout_s: float = 120.0,
    impl_python: str | None = None,
    expected_impl_rev: str | None = None,
) -> dict[str, Any]:
    """Run an instrumented growth measurement inside a fresh worker process."""
    payload = json.dumps(
        {
            "name": case.name,
            "family": case.family,
            "shape": list(case.shape),
            "rows": case.rows,
            "generator": case.generator,
            "routine": routine,
            "max_bits": max_bits,
            "check_observer_invariance": check_observer_invariance,
            "expected_impl_rev": expected_impl_rev,
        }
    )
    cmd = _worker_cmd(impl_python, "--_worker-growth")
    try:
        proc = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "case": case.name,
            "family": case.family,
            "routine": routine,
            "shape": list(case.shape),
            "digest": case.digest,
            "input_id": case.input_id,
            "status": "censored_timeout",
            "timeout_s": timeout_s,
            "rank": "unknown",
            "verified": None,
            "verification_status": "skipped",
            "observer_comparison_status": "skipped",
        }
    if proc.returncode != 0:
        return {
            "case": case.name,
            "family": case.family,
            "routine": routine,
            "shape": list(case.shape),
            "digest": case.digest,
            "input_id": case.input_id,
            "status": "worker_error",
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip()[-1000:],
            "rank": "unknown",
            "verified": False,
            "verification_status": "failed",
            "observer_comparison_status": "skipped",
        }
    return json.loads(proc.stdout)


def measure_timing_subprocess(
    case: BenchmarkCase,
    routine: str,
    *,
    warmup: int = 1,
    repeats: int = 3,
    timeout_s: float = 120.0,
    impl_python: str | None = None,
    expected_impl_rev: str | None = None,
) -> dict[str, Any]:
    """Measure uninstrumented wall time and peak RSS in a fresh Python subprocess."""
    payload = json.dumps(
        {
            "name": case.name,
            "family": case.family,
            "shape": list(case.shape),
            "rows": case.rows,
            "generator": case.generator,
            "routine": routine,
            "warmup": warmup,
            "repeats": repeats,
            "expected_impl_rev": expected_impl_rev,
        }
    )
    cmd = _worker_cmd(impl_python, "--_worker-time")
    try:
        proc = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "case": case.name,
            "family": case.family,
            "routine": routine,
            "shape": list(case.shape),
            "digest": case.digest,
            "input_id": case.input_id,
            "status": "censored_timeout",
            "timeout_s": timeout_s,
            "rank": "unknown",
            "verified": None,
            "verification_status": "skipped",
            "observer_comparison_status": "skipped",
        }
    if proc.returncode != 0:
        return {
            "case": case.name,
            "family": case.family,
            "routine": routine,
            "shape": list(case.shape),
            "digest": case.digest,
            "input_id": case.input_id,
            "status": "worker_error",
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip()[-1000:],
            "rank": "unknown",
            "verified": False,
            "verification_status": "failed",
            "observer_comparison_status": "skipped",
        }
    return json.loads(proc.stdout)


def run_bounded_probe_subprocess(
    seed: int,
    size: int,
    routine: str = "column_hnf",
    *,
    max_bits: int = 32768,
    timeout_s: float = 30.0,
    mem_mb: int = 2048,
    check_observer_invariance: bool = False,
    impl_python: str | None = None,
    expected_impl_rev: str | None = None,
) -> dict[str, Any]:
    """Run a bounded growth probe (e.g. 25x25, 30x30 HNF) in an isolated subprocess."""
    rows = dense_matrix(seed, size)
    case = BenchmarkCase(
        name=f"probe_s{seed}_n{size}",
        family="probe",
        shape=(size, size),
        rows=rows,
        generator={
            "kind": "numpy_default_rng",
            "seed": seed,
            "low": -5,
            "high": 6,
            "size": [size, size],
            "dtype": "int64",
        },
    )
    payload = json.dumps(
        {
            "name": case.name,
            "family": case.family,
            "shape": list(case.shape),
            "rows": case.rows,
            "generator": case.generator,
            "routine": routine,
            "max_bits": max_bits,
            "mem_mb": mem_mb,
            "check_observer_invariance": check_observer_invariance,
            "expected_impl_rev": expected_impl_rev,
        }
    )
    cmd = _worker_cmd(impl_python, "--_worker-probe")
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "case": case.name,
            "family": "probe",
            "routine": routine,
            "shape": [size, size],
            "digest": case.digest,
            "input_id": case.input_id,
            "generator": case.generator,
            "status": "censored_timeout",
            "limits": {"max_bits": max_bits, "timeout_s": timeout_s, "mem_mb": mem_mb},
            "limits_applied": {
                "max_bits_applied": True,
                "timeout_s_applied": True,
                "mem_limit_applied": "unknown",
                "mem_limit_note": "Subprocess timed out before reporting resource limit status.",
            },
            "probe_elapsed_s": round(time.perf_counter() - t0, 4),
            "probe_elapsed_scope": "includes_process_startup_import_observation_and_verification",
            "rank": "unknown",
            "verified": None,
            "verification_status": "skipped",
            "observer_comparison_status": "skipped",
        }
    elapsed = round(time.perf_counter() - t0, 4)
    if proc.returncode != 0:
        return {
            "case": case.name,
            "family": "probe",
            "routine": routine,
            "shape": [size, size],
            "digest": case.digest,
            "input_id": case.input_id,
            "generator": case.generator,
            "status": "worker_error",
            "limits": {"max_bits": max_bits, "timeout_s": timeout_s, "mem_mb": mem_mb},
            "probe_elapsed_s": elapsed,
            "probe_elapsed_scope": "includes_process_startup_import_and_failure",
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip()[-1000:],
            "rank": "unknown",
            "verified": False,
            "verification_status": "failed",
            "observer_comparison_status": "skipped",
        }
    result = json.loads(proc.stdout)
    result["limits"] = {"max_bits": max_bits, "timeout_s": timeout_s, "mem_mb": mem_mb}
    result["limits_applied"]["timeout_s_applied"] = True
    result["limits_applied"]["max_bits_applied"] = True
    result["probe_elapsed_s"] = elapsed
    result["probe_elapsed_scope"] = (
        "includes_process_startup_import_observation_and_verification"
    )
    return result


def _parse_int_list(raw: str) -> tuple[int, ...]:
    if not raw.strip():
        return ()
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def _record_failed(record: dict[str, Any]) -> bool:
    status = record.get("status")
    if status in CENSORED_STATUSES:
        return False
    if status != "completed":
        return True
    if record.get("verification_status") == "failed":
        return True
    if record.get("observer_comparison_status") == "failed":
        return True
    return False


def _validate_cli_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[
    tuple[str, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]
]:
    routines = tuple(r.strip() for r in args.routines.split(",") if r.strip())
    if not routines:
        parser.error("--routines must specify at least one routine.")
    unknown = [r for r in routines if r not in VALID_ROUTINES]
    if unknown:
        parser.error(
            f"Unknown routine(s): {', '.join(unknown)}. Valid choices: {', '.join(DEFAULT_ROUTINES)}."
        )
    if args.warmup < 0:
        parser.error(f"--warmup must be >= 0 (got {args.warmup}).")
    if args.repeats < 1:
        parser.error(f"--repeats must be >= 1 (got {args.repeats}).")
    if args.max_bits < 1:
        parser.error(f"--max-bits must be >= 1 (got {args.max_bits}).")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error(f"--timeout must be a finite positive number (got {args.timeout}).")
    if args.mem_mb < 1:
        parser.error(f"--mem-mb must be >= 1 (got {args.mem_mb}).")

    try:
        seeds = _parse_int_list(args.seeds)
        sizes = _parse_int_list(args.sizes)
        probe_sizes = _parse_int_list(args.probe_sizes)
    except ValueError as exc:
        parser.error(f"Invalid integer list argument: {exc}")

    if any(s < 0 for s in sizes):
        parser.error("--sizes entries must be nonnegative integers.")
    if any(s < 0 for s in probe_sizes):
        parser.error("--probe-sizes entries must be nonnegative integers.")

    if args.suite in ("smoke", "dense", "nullity") and args.skip_growth and args.skip_timing:
        parser.error("Cannot set both --skip-growth and --skip-timing for this suite (no work would run).")
    if args.suite == "dense" and (not seeds or not sizes):
        parser.error("--suite dense requires nonempty --seeds and --sizes.")
    if args.suite == "probe" and not probe_sizes:
        parser.error("--suite probe requires nonempty --probe-sizes.")
    if args.suite == "all" and args.skip_growth and args.skip_timing and not probe_sizes:
        parser.error("No work selected for --suite all.")

    return routines, seeds, sizes, probe_sizes


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("smoke", "dense", "nullity", "probe", "all"),
        default="smoke",
        help="Benchmark suite to execute (default: smoke).",
    )
    parser.add_argument(
        "--routines",
        default=",".join(DEFAULT_ROUTINES),
        help="Comma-separated routines: column_hnf,smith_normal_form,integral_kernel.",
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(s) for s in DEFAULT_DENSE_SEEDS),
        help="Comma-separated dense RNG seeds (default: 20261219,20261220,20261221).",
    )
    parser.add_argument(
        "--sizes",
        default=",".join(str(s) for s in DEFAULT_DENSE_SIZES),
        help="Comma-separated dense matrix sizes (default: 8,12,16,20).",
    )
    parser.add_argument(
        "--probe-sizes",
        default=",".join(str(s) for s in DEFAULT_PROBE_SIZES),
        help="Comma-separated bounded probe sizes for column_hnf (default: 25,30).",
    )
    parser.add_argument(
        "--probe-seed",
        type=int,
        default=20261219,
        help="Seed for bounded 25x25 / 30x30 HNF probes (default: 20261219).",
    )
    parser.add_argument(
        "--probe-check-observer",
        action="store_true",
        help="Also run uninstrumented second call inside bounded probes to verify observer invariance.",
    )
    parser.add_argument("--max-bits", type=int, default=32768)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--mem-mb", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--impl-python",
        default=None,
        help="Optional Python executable for fresh workers (e.g. a detached worktree venv).",
    )
    parser.add_argument(
        "--expected-impl-rev",
        default=None,
        help="Optional Git SHA prefix that every worker's loaded implementation must match.",
    )
    parser.add_argument(
        "--skip-timing",
        action="store_true",
        help="Run only instrumented growth measurements.",
    )
    parser.add_argument(
        "--skip-growth",
        action="store_true",
        help="Run only uninstrumented timings.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for run JSON files (under experiments/results/integer_linalg_benchmarks/runs/).",
    )
    parser.add_argument("--tag", default=None, help="Optional filename tag for the run report.")
    parser.add_argument("--no-write", action="store_true", help="Do not write a JSON file.")
    parser.add_argument("--_worker-growth", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_worker-time", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_worker-probe", action="store_true", help=argparse.SUPPRESS)

    args = parser.parse_args(argv)

    if args._worker_growth:
        data = json.loads(sys.stdin.read())
        provenance = _provenance_metadata()
        _check_expected_impl_rev(provenance, data.get("expected_impl_rev"))
        case = BenchmarkCase(
            name=data["name"],
            family=data["family"],
            shape=tuple(data["shape"]),
            rows=data["rows"],
            generator=data["generator"],
        )
        out = measure_growth(
            case,
            data["routine"],
            max_bits=data.get("max_bits"),
            check_observer_invariance=bool(data.get("check_observer_invariance", True)),
        )
        print(json.dumps(out))
        return out

    if args._worker_time:
        data = json.loads(sys.stdin.read())
        case = BenchmarkCase(
            name=data["name"],
            family=data["family"],
            shape=tuple(data["shape"]),
            rows=data["rows"],
            generator=data["generator"],
        )
        out = _run_timing_in_process(
            case,
            data["routine"],
            warmup=int(data["warmup"]),
            repeats=int(data["repeats"]),
            expected_impl_rev=data.get("expected_impl_rev"),
        )
        print(json.dumps(out))
        return out

    if args._worker_probe:
        data = json.loads(sys.stdin.read())
        provenance = _provenance_metadata()
        _check_expected_impl_rev(provenance, data.get("expected_impl_rev"))
        mem_applied, mem_note = _apply_mem_limit(data.get("mem_mb"))
        case = BenchmarkCase(
            name=data["name"],
            family=data["family"],
            shape=tuple(data["shape"]),
            rows=data["rows"],
            generator=data["generator"],
        )
        try:
            out = measure_growth(
                case,
                data["routine"],
                max_bits=data["max_bits"],
                check_observer_invariance=bool(data.get("check_observer_invariance", False)),
            )
            out["peak_rss_kib"] = _peak_rss_kib()
            out["peak_rss_mib"] = round(out["peak_rss_kib"] / 1024.0, 3)
            out["rss_scope"] = "sampled_after_probe_and_verification"
        except MemoryError:
            out = {
                "case": case.name,
                "family": case.family,
                "routine": data["routine"],
                "shape": list(case.shape),
                "digest": case.digest,
                "input_id": case.input_id,
                "generator": case.generator,
                "status": "censored_memory",
                "rank": "unknown",
                "verified": None,
                "verification_status": "skipped",
                "observer_comparison_status": "skipped",
                "provenance": provenance,
            }
        out["limits_applied"] = {
            "mem_limit_applied": mem_applied,
            "mem_limit_note": mem_note,
        }
        print(json.dumps(out))
        return out

    routines, seeds, sizes, probe_sizes = _validate_cli_args(parser, args)

    cases: list[BenchmarkCase] = []
    if args.suite in ("smoke", "all"):
        cases.extend(build_smoke_cases())
    if args.suite in ("nullity", "all"):
        cases.extend(build_nullity_cases())
    if args.suite in ("dense", "all"):
        cases.extend(build_dense_cases(seeds=seeds, sizes=sizes))

    growth_records: list[dict[str, Any]] = []
    timing_records: list[dict[str, Any]] = []
    probe_records: list[dict[str, Any]] = []

    worker_timeout = max(args.timeout, 120.0)
    if not args.skip_growth:
        for case in cases:
            for routine in routines:
                growth_records.append(
                    measure_growth_subprocess(
                        case,
                        routine,
                        check_observer_invariance=True,
                        timeout_s=worker_timeout,
                        impl_python=args.impl_python,
                        expected_impl_rev=args.expected_impl_rev,
                    )
                )

    if not args.skip_timing:
        for case in cases:
            for routine in routines:
                timing_records.append(
                    measure_timing_subprocess(
                        case,
                        routine,
                        warmup=args.warmup,
                        repeats=args.repeats,
                        timeout_s=worker_timeout,
                        impl_python=args.impl_python,
                        expected_impl_rev=args.expected_impl_rev,
                    )
                )

    if args.suite in ("probe", "all"):
        for size in probe_sizes:
            probe_records.append(
                run_bounded_probe_subprocess(
                    args.probe_seed,
                    size,
                    routine="column_hnf",
                    max_bits=args.max_bits,
                    timeout_s=args.timeout,
                    mem_mb=args.mem_mb,
                    check_observer_invariance=args.probe_check_observer,
                    impl_python=args.impl_python,
                    expected_impl_rev=args.expected_impl_rev,
                )
            )

    all_records = growth_records + timing_records + probe_records
    failed_count = sum(1 for rec in all_records if _record_failed(rec))
    censored_count = sum(1 for rec in all_records if rec.get("status") in CENSORED_STATUSES)
    completed_count = sum(
        1 for rec in all_records if not _record_failed(rec) and rec.get("status") == "completed"
    )
    overall_status = (
        "failed" if failed_count else ("completed_with_censoring" if censored_count else "passed")
    )

    report = {
        "overall_status": overall_status,
        "summary": {
            "total_records": len(all_records),
            "completed": completed_count,
            "censored": censored_count,
            "failed": failed_count,
        },
        "environment": _provenance_metadata(),
        "parameters": {
            "suite": args.suite,
            "routines": list(routines),
            "seeds": list(seeds),
            "sizes": list(sizes),
            "probe_seed": args.probe_seed,
            "probe_sizes": list(probe_sizes),
            "probe_check_observer": bool(args.probe_check_observer),
            "max_bits": args.max_bits,
            "timeout_s": args.timeout,
            "mem_mb": args.mem_mb,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "impl_python": args.impl_python,
            "expected_impl_rev": args.expected_impl_rev,
        },
        "growth": growth_records,
        "timings": timing_records,
        "probes": probe_records,
    }

    if not args.no_write:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        suffix = f"_{args.tag}" if args.tag else ""
        out_path = args.output_dir / f"run_{stamp}_{args.suite}{suffix}.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote benchmark report to {out_path}")
    else:
        print(json.dumps(report, indent=2))

    if failed_count:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    main()
