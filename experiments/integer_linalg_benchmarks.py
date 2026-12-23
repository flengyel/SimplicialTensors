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
    if seed < 0:
        raise ValueError(f"seed must be nonnegative, got {seed}")
    if size < 0:
        raise ValueError(f"size must be nonnegative, got {size}")
    return (
        np.random.default_rng(seed)
        .integers(-5, 6, size=(size, size), dtype=np.int64)
        .tolist()
    )


def dense_rect_matrix(seed: int, rows: int, cols: int) -> list[list[int]]:
    """Draw a ``rows x cols`` matrix in ``[-5, 5]`` with a fresh generator."""
    if seed < 0:
        raise ValueError(f"seed must be nonnegative, got {seed}")
    if rows < 0 or cols < 0:
        raise ValueError(f"rows and cols must be nonnegative, got ({rows}, {cols})")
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


EXPECTED_IMPL_RELPATH = "src/simplicial_tensors/integer_linalg.py"
REQUIRED_OP_KEYS = (
    "swap_row",
    "swap_col",
    "add_row",
    "add_col",
    "neg_row",
    "neg_col",
)
REQUIRED_PEAK_KEYS = ("working", "left", "right", "left_inverse", "right_inverse")
REQUIRED_FINAL_KEYS = (
    "form",
    "kernel",
    "left_transform",
    "right_transform",
    "left_inverse",
    "right_inverse",
)
OBSERVER_MATRIX_TO_PEAK_KEY = {
    "work": "working",
    "left": "left",
    "right": "right",
    "left_inverse": "left_inverse",
    "right_inverse": "right_inverse",
}
EXPECTED_TIMING_RSS_SCOPE = "sampled_after_timed_loop_before_verification"
EXPECTED_PROBE_RSS_SCOPE = "sampled_after_probe_and_verification"
EXPECTED_TIMING_SCOPE: dict[str, bool] = {
    "includes_import": False,
    "includes_generator": False,
    "includes_input_assembly": False,
    "includes_input_validation": True,
    "includes_warmup": False,
    "includes_verification": False,
    "includes_observer_comparison": False,
    "instrumented": False,
}


class RevisionMismatchError(RuntimeError):
    """Raised when the loaded implementation module fails --expected-impl-rev."""


def _is_hex_sha_prefix(value: str) -> bool:
    return 4 <= len(value) <= 40 and all(
        ch in "0123456789abcdefABCDEF" for ch in value
    )


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonneg_int(value: Any) -> bool:
    return _is_strict_int(value) and value >= 0


def _is_finite_nonneg_num(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        fval = float(value)
    except OverflowError:
        return False
    return math.isfinite(fval) and fval >= 0.0


def _safe_float_median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return ordered[mid - 1] / 2.0 + ordered[mid] / 2.0


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdefABCDEF" for ch in value)
    )


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_info_for_file(path: Path) -> dict[str, Any]:
    """Inspect Git identity strictly bound to the resolved file itself.

    Never ascribes an enclosing checkout's HEAD revision to an untracked or
    ignored file (such as an installed wheel inside an ignored ``.venv/``).
    """
    resolved = path.resolve()
    unverified_base: dict[str, Any] = {
        "git_revision": "unknown",
        "git_dirty": None,
        "git_tracked": False,
        "git_relpath": None,
        "git_worktree_root": None,
        "git_blob_matches_head": False,
        "source_identity_status": "unverified_non_git_module",
    }
    if not resolved.is_file():
        return unverified_base
    try:
        top_proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=resolved.parent,
            capture_output=True,
            text=True,
            check=False,
        )
        if top_proc.returncode != 0 or not top_proc.stdout.strip():
            return unverified_base
        toplevel = Path(top_proc.stdout.strip()).resolve()
        try:
            relpath = resolved.relative_to(toplevel).as_posix()
        except ValueError:
            return unverified_base

        # Require the resolved file itself to be tracked in the Git index.
        ls_proc = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", relpath],
            cwd=toplevel,
            capture_output=True,
            text=True,
            check=False,
        )
        if ls_proc.returncode != 0:
            return {
                **unverified_base,
                "source_identity_status": "unverified_untracked_or_ignored_module",
            }

        rev_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=toplevel,
            capture_output=True,
            text=True,
            check=False,
        )
        if rev_proc.returncode != 0 or not rev_proc.stdout.strip():
            return {
                **unverified_base,
                "git_tracked": True,
                "git_relpath": relpath,
                "git_worktree_root": str(toplevel),
                "source_identity_status": "unverified_unborn_head",
            }
        head_rev = rev_proc.stdout.strip()

        # Compare exact bytes on disk against the Git blob at HEAD:<relpath>.
        blob_proc = subprocess.run(
            ["git", "cat-file", "-p", f"HEAD:{relpath}"],
            cwd=toplevel,
            capture_output=True,
            check=False,
        )
        disk_bytes = resolved.read_bytes()
        blob_matches_head = (
            blob_proc.returncode == 0 and blob_proc.stdout == disk_bytes
        )

        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=toplevel,
            capture_output=True,
            text=True,
            check=False,
        )
        worktree_dirty = (
            bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        )
        dirty = True if not blob_matches_head else worktree_dirty
        identity_status = (
            "verified_tracked_git_blob"
            if blob_matches_head
            else "modified_tracked_git_file"
        )
        return {
            "git_revision": head_rev,
            "git_dirty": dirty,
            "git_tracked": True,
            "git_relpath": relpath,
            "git_worktree_root": str(toplevel),
            "git_blob_matches_head": blob_matches_head,
            "source_identity_status": identity_status,
        }
    except OSError:
        return unverified_base


def _git_info_for_path(path: Path) -> tuple[str, bool | None]:
    """Compatibility helper returning ``(git_revision, git_dirty)`` for a resolved file."""
    info = _git_info_for_file(path)
    return str(info["git_revision"]), info["git_dirty"]


def _provenance_metadata(
    *,
    driver_path: Path | None = None,
    impl_path: Path | None = None,
) -> dict[str, Any]:
    resolved_driver = (driver_path or Path(__file__)).resolve()
    resolved_impl = (impl_path or Path(impl_mod.__file__)).resolve()
    driver_info = _git_info_for_file(resolved_driver)
    impl_info = _git_info_for_file(resolved_impl)
    return {
        "driver_path": str(resolved_driver),
        "driver_source_sha256": _file_sha256(resolved_driver),
        "driver_git_revision": driver_info["git_revision"],
        "driver_git_dirty": driver_info["git_dirty"],
        "driver_git_tracked": driver_info["git_tracked"],
        "driver_git_relpath": driver_info["git_relpath"],
        "driver_git_worktree_root": driver_info["git_worktree_root"],
        "driver_blob_matches_head": driver_info["git_blob_matches_head"],
        "driver_source_identity_status": driver_info["source_identity_status"],
        "impl_module_path": str(resolved_impl),
        "impl_source_sha256": _file_sha256(resolved_impl),
        "impl_git_revision": impl_info["git_revision"],
        "impl_git_dirty": impl_info["git_dirty"],
        "impl_git_tracked": impl_info["git_tracked"],
        "impl_git_relpath": impl_info["git_relpath"],
        "impl_git_worktree_root": impl_info["git_worktree_root"],
        "impl_blob_matches_head": impl_info["git_blob_matches_head"],
        "impl_source_identity_status": impl_info["source_identity_status"],
        "python_executable": sys.executable,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "sympy": sp.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _check_expected_impl_rev(
    provenance: dict[str, Any], expected_impl_rev: str | None
) -> None:
    if expected_impl_rev is None:
        return
    expected = expected_impl_rev.strip().lower()
    if not _is_hex_sha_prefix(expected):
        raise RevisionMismatchError(
            f"Invalid expected implementation revision {expected_impl_rev!r}; "
            "must be a 4-40 character hexadecimal Git commit SHA prefix."
        )
    if not provenance.get("impl_git_tracked"):
        raise RevisionMismatchError(
            f"Loaded module {provenance.get('impl_module_path')} is not a tracked Git file "
            f"({provenance.get('impl_source_identity_status')}); cannot verify revision "
            f"{expected_impl_rev!r}."
        )
    if provenance.get("impl_git_relpath") != EXPECTED_IMPL_RELPATH:
        raise RevisionMismatchError(
            f"Loaded tracked module path {provenance.get('impl_git_relpath')!r} "
            f"does not match {EXPECTED_IMPL_RELPATH!r}."
        )
    actual = str(provenance.get("impl_git_revision", "unknown")).lower()
    if not actual or actual == "unknown" or not actual.startswith(expected):
        raise RevisionMismatchError(
            f"Worker loaded implementation revision {actual!r} from "
            f"{provenance.get('impl_module_path')}, expected prefix {expected_impl_rev!r}."
        )
    worktree_root = provenance.get("impl_git_worktree_root")
    if not worktree_root:
        raise RevisionMismatchError(
            "Missing Git worktree root for tracked implementation module."
        )
    verify_proc = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{expected}^{{commit}}"],
        cwd=worktree_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if verify_proc.returncode != 0 or verify_proc.stdout.strip().lower() != actual:
        raise RevisionMismatchError(
            f"Requested revision {expected_impl_rev!r} did not resolve uniquely to HEAD "
            f"{actual!r} in {worktree_root}."
        )
    if not provenance.get("impl_blob_matches_head"):
        raise RevisionMismatchError(
            f"Tracked module {provenance.get('impl_module_path')} bytes on disk differ "
            f"from Git blob HEAD:{EXPECTED_IMPL_RELPATH} at commit {actual}."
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
        censored_at_init = exc.step == 0
        record.update(
            {
                "status": "censored_bits",
                "censoring_reason": (
                    "max_bits_exceeded_at_init"
                    if censored_at_init
                    else "max_bits_exceeded_during_operation"
                ),
                "rank": "unknown",
                "nullity": "unknown",
                "verified": None,
                "verification_status": "skipped",
                "verification_note": "Skipped because execution stopped at configured max_bits limit.",
                "observer_invariant": None,
                "observer_comparison_status": "skipped",
                "observer_comparison_note": "Skipped because instrumented run stopped at max_bits limit.",
                "censored_at_init": censored_at_init,
                "exceeded_phase": "initialization" if censored_at_init else "operation",
                "last_completed_step": observer.steps,
                "completed_operations": observer.steps,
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


def _make_worker_error_record(
    case: BenchmarkCase,
    routine: str,
    *,
    mode: str,
    stage: str,
    error: str,
    verification_status: str = "skipped",
    observer_comparison_status: str = "skipped",
    returncode: int | None = None,
    stderr: str | None = None,
    provenance: dict[str, Any] | None = None,
    limits: dict[str, Any] | None = None,
    probe_elapsed_s: float | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "case": case.name,
        "family": case.family,
        "routine": routine,
        "shape": list(case.shape),
        "digest": case.digest,
        "input_id": case.input_id,
        "status": "worker_error",
        "error_stage": stage,
        "error": error,
        "rank": "unknown",
        "nullity": "unknown",
        "verified": None,
        "verification_status": verification_status,
        "observer_invariant": None,
        "observer_comparison_status": observer_comparison_status,
    }
    if mode in ("growth", "probe"):
        rec["generator"] = case.generator
    if returncode is not None:
        rec["returncode"] = returncode
    if stderr:
        rec["stderr"] = stderr[-1000:]
    if provenance is not None:
        rec["provenance"] = provenance
    if mode == "probe":
        if limits is not None:
            rec["limits"] = limits
        if probe_elapsed_s is not None:
            rec["probe_elapsed_s"] = probe_elapsed_s
            rec["probe_elapsed_scope"] = "includes_process_startup_import_and_failure"
    return rec


def _validate_provenance_dict(
    prov: Any, *, expected_impl_rev: str | None
) -> str | None:
    if not isinstance(prov, dict):
        return "Missing or non-object provenance metadata."
    required_strings = (
        "driver_path",
        "driver_git_revision",
        "driver_source_identity_status",
        "impl_module_path",
        "impl_git_revision",
        "impl_source_identity_status",
        "python_executable",
        "python",
        "platform",
        "numpy",
        "sympy",
        "timestamp_utc",
    )
    for key in required_strings:
        val = prov.get(key)
        if not isinstance(val, str) or not val.strip():
            return f"Missing or empty provenance field {key!r}."
    if not _is_sha256_hex(prov.get("driver_source_sha256")):
        return "Invalid or missing provenance.driver_source_sha256."
    if not _is_sha256_hex(prov.get("impl_source_sha256")):
        return "Invalid or missing provenance.impl_source_sha256."
    for key in ("driver_git_dirty", "impl_git_dirty"):
        val = prov.get(key)
        if val is not None and not isinstance(val, bool):
            return f"Invalid provenance.{key!r} (expected bool or null)."
    for key in (
        "driver_git_tracked",
        "impl_git_tracked",
        "driver_blob_matches_head",
        "impl_blob_matches_head",
    ):
        if not isinstance(prov.get(key), bool):
            return f"Invalid provenance.{key!r} (expected bool)."
    if expected_impl_rev is not None:
        expected = expected_impl_rev.strip().lower()
        if not _is_hex_sha_prefix(expected):
            return f"Invalid requested expected_impl_rev {expected_impl_rev!r}."
        if prov.get("impl_git_tracked") is not True:
            return "Worker provenance reports untracked/ignored implementation module despite --expected-impl-rev."
        if prov.get("impl_git_relpath") != EXPECTED_IMPL_RELPATH:
            return (
                f"Worker provenance impl_git_relpath {prov.get('impl_git_relpath')!r} "
                f"does not equal {EXPECTED_IMPL_RELPATH!r}."
            )
        if prov.get("impl_blob_matches_head") is not True:
            return "Worker provenance reports implementation bytes do not match HEAD blob."
        if prov.get("impl_source_identity_status") != "verified_tracked_git_blob":
            return "Worker provenance did not certify tracked Git blob identity."
        actual_rev = str(prov.get("impl_git_revision", "")).lower()
        if not actual_rev.startswith(expected):
            return (
                f"Worker provenance impl_git_revision {actual_rev!r} does not match "
                f"expected prefix {expected_impl_rev!r}."
            )
    return None


def _validate_op_counts(op_counts: Any) -> str | None:
    if not isinstance(op_counts, dict):
        return "Missing or non-object op_counts."
    total = 0
    for key in REQUIRED_OP_KEYS:
        val = op_counts.get(key)
        if not _is_nonneg_int(val):
            return f"Invalid op_counts.{key!r}."
        total += val
    reported_total = op_counts.get("total_ops")
    if not _is_nonneg_int(reported_total) or reported_total != total:
        return "op_counts.total_ops is missing or inconsistent with op breakdown."
    return None


def _validate_rss_fields(
    record: dict[str, Any],
    *,
    expected_scope: str,
    require_retained: bool = False,
) -> str | None:
    rss_kib = record.get("peak_rss_kib")
    rss_mib = record.get("peak_rss_mib")
    if not _is_nonneg_int(rss_kib):
        return "Record has invalid peak_rss_kib (expected exact nonnegative integer)."
    if not _is_finite_nonneg_num(rss_mib):
        return "Record has invalid peak_rss_mib (expected finite nonnegative number)."
    try:
        expected_mib = round(rss_kib / 1024.0, 3)
    except OverflowError:
        return "Record peak_rss_kib overflows IEEE-754 float conversion."
    if not math.isclose(float(rss_mib), expected_mib, rel_tol=0.0, abs_tol=1e-9):
        return (
            f"Record peak_rss_mib ({rss_mib}) disagrees with round(peak_rss_kib / 1024.0, 3) "
            f"({expected_mib})."
        )
    scope = record.get("rss_scope")
    if not isinstance(scope, str) or scope != expected_scope:
        return f"Record rss_scope {scope!r} does not equal {expected_scope!r}."
    if require_retained and record.get("retained_results_during_rss_sample") is not True:
        return "Timing record must report retained_results_during_rss_sample=True."
    return None


def _validate_peaks(
    peaks: Any,
    *,
    routine: str,
    inverse_peak_observable: Any,
    shape: tuple[int, int],
    input_bits: int,
    max_bits: int | None = None,
    enforce_dominance: bool = False,
    is_bit_stop: bool = False,
    censored_at_init: bool = False,
    exceeded_matrix: str | None = None,
    observed_lower_bound_bits: int | None = None,
) -> str | None:
    if not isinstance(inverse_peak_observable, bool):
        return "Missing or non-boolean inverse_peak_observable."
    if not isinstance(peaks, dict) or set(peaks.keys()) != set(REQUIRED_PEAK_KEYS):
        return "Missing or malformed peaks dictionary."

    m, n = shape
    working = peaks["working"]
    left = peaks["left"]
    right = peaks["right"]
    left_inv = peaks["left_inverse"]
    right_inv = peaks["right_inverse"]

    if not _is_nonneg_int(working):
        return "Invalid peaks.working (expected exact nonnegative integer)."

    if is_bit_stop and censored_at_init:
        if working != input_bits:
            return (
                f"Initialization bit stop peaks.working ({working}) must equal "
                f"input max bit length ({input_bits})."
            )
        if max_bits is not None and max_bits > 0:
            if input_bits <= max_bits:
                return (
                    f"Initialization bit stop with positive max_bits ({max_bits}) is "
                    f"impossible when input max bit length ({input_bits}) fits within limit."
                )
            if exceeded_matrix != "work":
                return (
                    f"Initialization bit stop with positive max_bits must occur on "
                    f"'work' (got {exceeded_matrix!r})."
                )
        if max_bits is not None and input_bits > max_bits:
            if exceeded_matrix != "work":
                return (
                    f"Initialization bit stop when input ({input_bits} bits) exceeds "
                    f"max_bits ({max_bits}) must occur on 'work' (got {exceeded_matrix!r})."
                )
            if left is not None or right is not None or left_inv is not None:
                return (
                    "Initialization input bit stop occurs before sampling any identity; "
                    "peaks.left, peaks.right, and peaks.left_inverse must be None."
                )
            expected_ri = None if inverse_peak_observable else "unknown"
            if right_inv != expected_ri:
                return (
                    f"Initialization input bit stop peaks.right_inverse must be "
                    f"{expected_ri!r} (got {right_inv!r})."
                )
        elif max_bits == 0:
            # input_bits == 0: work passed (0 <= 0), so only an identity in positive
            # dimension sampled in order (left, then right) can exceed max_bits == 0.
            expected_ri = None if inverse_peak_observable else "unknown"
            if exceeded_matrix == "left":
                if routine == "column_hnf" or m <= 0:
                    return (
                        f"Initialization bit stop on 'left' with max_bits=0 is invalid "
                        f"for routine {routine!r} and row dimension {m}."
                    )
                if not _is_nonneg_int(left) or left != 1 or right is not None:
                    return (
                        "Initialization bit stop on 'left' with max_bits=0 requires "
                        "exact integer peaks.left=1 and peaks.right=None."
                    )
                expected_li = None if inverse_peak_observable else "unknown"
                if left_inv != expected_li or right_inv != expected_ri:
                    return (
                        f"Initialization bit stop on 'left' with max_bits=0 requires "
                        f"left_inverse={expected_li!r} and right_inverse={expected_ri!r}."
                    )
            elif exceeded_matrix == "right":
                if n <= 0 or not _is_nonneg_int(right) or right != 1:
                    return (
                        f"Initialization bit stop on 'right' with max_bits=0 requires "
                        f"column dimension > 0 and exact integer peaks.right=1 (got n={n}, right={right!r})."
                    )
                if routine == "column_hnf":
                    if left is not None or left_inv is not None:
                        return "column_hnf init bit-stop peaks must report left=None and left_inverse=None."
                elif routine == "smith_normal_form":
                    if not _is_nonneg_int(left) or m != 0 or left != 0:
                        return (
                            "smith_normal_form init bit stop on 'right' with max_bits=0 "
                            "requires m=0 and exact integer peaks.left=0."
                        )
                    expected_li = None if inverse_peak_observable else "unknown"
                    if left_inv != expected_li:
                        return f"Invalid peaks.left_inverse at init bit stop (expected {expected_li!r})."
                else:
                    if left is None:
                        if left_inv is not None:
                            return "integral_kernel init bit stop requires left_inverse=None when left is None."
                    else:
                        if not _is_nonneg_int(left) or m != 0 or left != 0:
                            return (
                                "Smith-based integral_kernel init bit stop on 'right' with "
                                "max_bits=0 requires m=0 and exact integer peaks.left=0."
                            )
                        expected_li = None if inverse_peak_observable else "unknown"
                        if left_inv != expected_li:
                            return f"Invalid peaks.left_inverse at init bit stop (expected {expected_li!r})."
                if right_inv != expected_ri:
                    return f"Invalid peaks.right_inverse at init bit stop (expected {expected_ri!r})."
            else:
                return (
                    f"Initialization bit stop on {exceeded_matrix!r} is impossible "
                    f"for shape {list(shape)} with input_bits={input_bits} and max_bits=0."
                )
        else:
            return "censored_bits initialization stop requires an active max_bits limit."
    elif routine == "column_hnf":
        if left is not None:
            return "column_hnf peaks.left must be None."
        if not _is_nonneg_int(right):
            return "column_hnf peaks.right must be an exact nonnegative integer."
        if left_inv is not None:
            return "column_hnf peaks.left_inverse must be None."
        if inverse_peak_observable:
            if not _is_nonneg_int(right_inv):
                return "column_hnf observable peaks.right_inverse must be an exact nonnegative integer."
        elif right_inv != "unknown":
            return "column_hnf unobservable peaks.right_inverse must be 'unknown'."
    elif routine == "smith_normal_form":
        if not _is_nonneg_int(left):
            return "smith_normal_form peaks.left must be an exact nonnegative integer."
        if not _is_nonneg_int(right):
            return "smith_normal_form peaks.right must be an exact nonnegative integer."
        if inverse_peak_observable:
            if not _is_nonneg_int(left_inv) or not _is_nonneg_int(right_inv):
                return "smith_normal_form observable inverse peaks must be exact nonnegative integers."
        else:
            if left_inv != "unknown" or right_inv != "unknown":
                return "smith_normal_form unobservable inverse peaks must be 'unknown'."
    else:
        # integral_kernel: supports both HNF-based (left=None) and Smith-based (left=int).
        if left is not None and not _is_nonneg_int(left):
            return "integral_kernel peaks.left must be None or an exact nonnegative integer."
        if not _is_nonneg_int(right):
            return "integral_kernel peaks.right must be an exact nonnegative integer."
        left_used = left is not None
        if not left_used:
            if left_inv is not None:
                return "integral_kernel peaks.left_inverse must be None when left is not used."
        elif inverse_peak_observable:
            if not _is_nonneg_int(left_inv):
                return "integral_kernel observable peaks.left_inverse must be an exact nonnegative integer."
        elif left_inv != "unknown":
            return "integral_kernel unobservable peaks.left_inverse must be 'unknown'."
        if inverse_peak_observable:
            if not _is_nonneg_int(right_inv):
                return "integral_kernel observable peaks.right_inverse must be an exact nonnegative integer."
        elif right_inv != "unknown":
            return "integral_kernel unobservable peaks.right_inverse must be 'unknown'."

    if enforce_dominance or is_bit_stop:
        if working < input_bits:
            return f"peaks.working ({working}) is smaller than input max bit length ({input_bits})."
        if input_bits == 0 and working != 0:
            return f"Zero input must keep peaks.working=0 (got {working})."
        for peak_key, dim in (
            ("left", m),
            ("left_inverse", m),
            ("right", n),
            ("right_inverse", n),
        ):
            val = peaks[peak_key]
            if _is_nonneg_int(val):
                if dim > 0 and val < 1:
                    return (
                        f"peaks.{peak_key} ({val}) must be positive in positive "
                        f"dimension {dim} (starts at identity)."
                    )
                if dim == 0 and val != 0:
                    return f"peaks.{peak_key} ({val}) must be 0 in dimension 0."

    if is_bit_stop:
        if not censored_at_init and max_bits is not None and input_bits > max_bits:
            return (
                f"Operation bit stop is impossible when input max bit length "
                f"({input_bits}) already exceeds max_bits ({max_bits})."
            )
        if not isinstance(exceeded_matrix, str) or exceeded_matrix not in OBSERVER_MATRIX_TO_PEAK_KEY:
            return f"censored_bits exceeded_matrix {exceeded_matrix!r} is not a recognized observer matrix."
        peak_key = OBSERVER_MATRIX_TO_PEAK_KEY[exceeded_matrix]
        peak_val = peaks[peak_key]
        if not _is_nonneg_int(peak_val) or (
            observed_lower_bound_bits is not None and peak_val != observed_lower_bound_bits
        ):
            return (
                f"censored_bits peaks.{peak_key} ({peak_val!r}) disagrees with "
                f"observed_lower_bound_bits ({observed_lower_bound_bits!r})."
            )
        if max_bits is not None:
            for other_key in REQUIRED_PEAK_KEYS:
                if other_key == peak_key:
                    continue
                other_val = peaks[other_key]
                if _is_nonneg_int(other_val) and other_val > max_bits:
                    return (
                        f"censored_bits peaks.{other_key} ({other_val}) exceeds "
                        f"max_bits ({max_bits}) for a non-exceeded matrix."
                    )
    elif enforce_dominance and max_bits is not None:
        for peak_key in REQUIRED_PEAK_KEYS:
            peak_val = peaks[peak_key]
            if _is_nonneg_int(peak_val) and peak_val > max_bits:
                return (
                    f"Completed peaks.{peak_key} ({peak_val}) exceeds configured "
                    f"max_bits ({max_bits})."
                )
    return None


def _validate_finals(
    finals: Any,
    *,
    routine: str,
    peaks: dict[str, Any],
    shape: tuple[int, int],
    rank: int,
    nullity: int,
    status: str,
) -> str | None:
    if not isinstance(finals, dict) or set(finals.keys()) != set(REQUIRED_FINAL_KEYS):
        return "Missing or malformed finals dictionary."
    m, n = shape
    form = finals["form"]
    kernel = finals["kernel"]
    lt = finals["left_transform"]
    rt = finals["right_transform"]
    li = finals["left_inverse"]
    ri = finals["right_inverse"]

    if not _is_nonneg_int(form):
        return "Invalid finals.form (expected exact nonnegative integer)."

    if routine == "column_hnf":
        if kernel is not None or lt is not None or li is not None:
            return "column_hnf finals must report kernel=None, left_transform=None, left_inverse=None."
        if not _is_nonneg_int(rt) or not _is_nonneg_int(ri):
            return "column_hnf finals right_transform and right_inverse must be exact nonnegative integers."
        if status == "completed":
            if form > peaks["working"]:
                return f"column_hnf finals.form ({form}) exceeds peaks.working ({peaks['working']})."
            if (rank > 0) != (form > 0):
                return f"column_hnf finals.form ({form}) disagrees with rank ({rank})."
            if rt > peaks["right"]:
                return f"column_hnf finals.right_transform ({rt}) exceeds peaks.right ({peaks['right']})."
            if (n > 0) != (rt > 0):
                return f"column_hnf finals.right_transform ({rt}) disagrees with column dimension {n}."
            if (n > 0) != (ri > 0):
                return f"column_hnf finals.right_inverse ({ri}) disagrees with column dimension {n}."
            if _is_nonneg_int(peaks["right_inverse"]) and ri > peaks["right_inverse"]:
                return (
                    f"column_hnf finals.right_inverse ({ri}) exceeds "
                    f"peaks.right_inverse ({peaks['right_inverse']})."
                )
    elif routine == "smith_normal_form":
        if kernel is not None:
            return "smith_normal_form finals.kernel must be None."
        if not all(_is_nonneg_int(v) for v in (lt, rt, li, ri)):
            return "smith_normal_form transform and inverse finals must be exact nonnegative integers."
        if status == "completed":
            if form > peaks["working"]:
                return f"smith_normal_form finals.form ({form}) exceeds peaks.working ({peaks['working']})."
            if (rank > 0) != (form > 0):
                return f"smith_normal_form finals.form ({form}) disagrees with rank ({rank})."
            if lt > peaks["left"]:
                return f"smith_normal_form finals.left_transform ({lt}) exceeds peaks.left ({peaks['left']})."
            if (m > 0) != (lt > 0):
                return f"smith_normal_form finals.left_transform ({lt}) disagrees with row dimension {m}."
            if (m > 0) != (li > 0):
                return f"smith_normal_form finals.left_inverse ({li}) disagrees with row dimension {m}."
            if _is_nonneg_int(peaks["left_inverse"]) and li > peaks["left_inverse"]:
                return (
                    f"smith_normal_form finals.left_inverse ({li}) exceeds "
                    f"peaks.left_inverse ({peaks['left_inverse']})."
                )
            if rt > peaks["right"]:
                return f"smith_normal_form finals.right_transform ({rt}) exceeds peaks.right ({peaks['right']})."
            if (n > 0) != (rt > 0):
                return f"smith_normal_form finals.right_transform ({rt}) disagrees with column dimension {n}."
            if (n > 0) != (ri > 0):
                return f"smith_normal_form finals.right_inverse ({ri}) disagrees with column dimension {n}."
            if _is_nonneg_int(peaks["right_inverse"]) and ri > peaks["right_inverse"]:
                return (
                    f"smith_normal_form finals.right_inverse ({ri}) exceeds "
                    f"peaks.right_inverse ({peaks['right_inverse']})."
                )
    else:
        if not _is_nonneg_int(kernel) or kernel != form:
            return "integral_kernel finals.kernel must be an exact nonnegative integer equal to finals.form."
        if status == "completed":
            if kernel > peaks["right"]:
                return f"integral_kernel finals.kernel ({kernel}) exceeds peaks.right ({peaks['right']})."
            if (nullity > 0) != (kernel > 0):
                return f"integral_kernel finals.kernel ({kernel}) disagrees with nullity ({nullity})."
        left_used = peaks["left"] is not None
        expected_left = "unknown" if left_used else None
        if lt != expected_left or li != expected_left:
            return f"integral_kernel left final fields must be {expected_left!r}."
        if rt != "unknown" or ri != "unknown":
            return "integral_kernel right_transform and right_inverse finals must be 'unknown'."
    return None


def _validate_worker_record(
    record: dict[str, Any],
    *,
    mode: str,
    case: BenchmarkCase,
    routine: str,
    expected_impl_rev: str | None,
    check_observer_invariance: bool = False,
    warmup: int | None = None,
    repeats: int | None = None,
    max_bits: int | None = None,
) -> str | None:
    """Validate structural, mathematical-verdict, and provenance consistency of a worker reply.

    Returns ``None`` if consistent, or a concise error message describing the first defect.
    """
    case_val = record.get("case")
    if not isinstance(case_val, str) or case_val != case.name:
        return f"Worker reply case {case_val!r} does not match requested {case.name!r}."
    family_val = record.get("family")
    if not isinstance(family_val, str) or family_val != case.family:
        return f"Worker reply family {family_val!r} does not match requested {case.family!r}."
    routine_val = record.get("routine")
    if not isinstance(routine_val, str) or routine_val != routine:
        return f"Worker reply routine {routine_val!r} does not match requested {routine!r}."
    shape_val = record.get("shape")
    if (
        not isinstance(shape_val, list)
        or len(shape_val) != 2
        or not all(_is_strict_int(dim) for dim in shape_val)
        or shape_val != list(case.shape)
    ):
        return f"Worker reply shape {shape_val!r} does not match requested {list(case.shape)!r}."
    digest_val = record.get("digest")
    if not isinstance(digest_val, str) or digest_val != case.digest:
        return "Worker reply digest does not match requested input digest."
    input_id_val = record.get("input_id")
    if (
        not isinstance(input_id_val, dict)
        or set(input_id_val.keys()) != {"shape", "digest"}
        or not isinstance(input_id_val["shape"], list)
        or len(input_id_val["shape"]) != 2
        or not all(_is_strict_int(dim) for dim in input_id_val["shape"])
        or input_id_val["shape"] != list(case.shape)
        or not isinstance(input_id_val["digest"], str)
        or input_id_val["digest"] != case.digest
    ):
        return "Worker reply input_id does not match requested input_id."

    prov_err = _validate_provenance_dict(
        record.get("provenance"), expected_impl_rev=expected_impl_rev
    )
    if prov_err is not None:
        return prov_err

    status = record.get("status")
    allowed_statuses = {
        "growth": {"completed", "verification_failed", "observer_mismatch", "censored_bits"},
        "timing": {"completed", "verification_failed"},
        "probe": {
            "completed",
            "verification_failed",
            "observer_mismatch",
            "censored_bits",
            "censored_memory",
        },
    }[mode]
    if not isinstance(status, str) or status not in allowed_statuses:
        return f"Unexpected worker status {status!r} for mode {mode!r}."

    if status in ("censored_bits", "censored_memory"):
        if record.get("rank") != "unknown" or record.get("nullity") != "unknown":
            return "Censored record must report rank='unknown' and nullity='unknown'."
        if record.get("verified") is not None or record.get("verification_status") != "skipped":
            return "Censored record must report verified=None and verification_status='skipped'."
        if (
            record.get("observer_invariant") is not None
            or record.get("observer_comparison_status") != "skipped"
        ):
            return "Censored record must report observer_invariant=None and observer_comparison_status='skipped'."
        censor_reason = record.get("censoring_reason")
        if not isinstance(censor_reason, str) or not censor_reason:
            return "Censored record is missing censoring_reason."
        if status == "censored_bits":
            if max_bits is None:
                return "Received censored_bits when no max_bits limit was requested."
            last_step = record.get("last_completed_step")
            completed_ops = record.get("completed_operations")
            exc_step = record.get("exceeded_at_step")
            at_init = record.get("censored_at_init")
            phase = record.get("exceeded_phase")
            obs_bits = record.get("observed_lower_bound_bits")
            if not _is_nonneg_int(last_step):
                return "censored_bits record has invalid last_completed_step."
            if not _is_nonneg_int(completed_ops) or completed_ops != last_step:
                return "censored_bits record has inconsistent completed_operations."
            if not _is_nonneg_int(exc_step):
                return "censored_bits record has invalid exceeded_at_step."
            if not isinstance(at_init, bool):
                return "censored_bits record is missing boolean censored_at_init."
            if at_init:
                if exc_step != 0 or last_step != 0 or phase != "initialization":
                    return "censored_bits init stop must have exceeded_at_step=0, last_completed_step=0, exceeded_phase='initialization'."
            else:
                if exc_step != last_step + 1 or exc_step < 1 or phase != "operation":
                    return "censored_bits operation stop must have exceeded_at_step=last_completed_step+1 and exceeded_phase='operation'."
            exc_mat = record.get("exceeded_matrix")
            if not isinstance(exc_mat, str) or not exc_mat:
                return "censored_bits record is missing exceeded_matrix."
            if not _is_nonneg_int(obs_bits) or obs_bits <= max_bits:
                return "censored_bits record has observed_lower_bound_bits <= max_bits."
            if record.get("finals") is not None:
                return "censored_bits record must report finals=None."
            op_err = _validate_op_counts(record.get("op_counts"))
            if op_err is not None:
                return op_err
            if record["op_counts"]["total_ops"] != completed_ops:
                return "censored_bits op_counts.total_ops disagrees with completed_operations."
            peak_err = _validate_peaks(
                record.get("peaks"),
                routine=routine,
                inverse_peak_observable=record.get("inverse_peak_observable"),
                shape=case.shape,
                input_bits=max_bit_length(case.rows),
                max_bits=max_bits,
                is_bit_stop=True,
                censored_at_init=at_init,
                exceeded_matrix=exc_mat,
                observed_lower_bound_bits=obs_bits,
            )
            if peak_err is not None:
                return peak_err
        if mode == "probe":
            lim = record.get("limits_applied")
            if (
                not isinstance(lim, dict)
                or not isinstance(lim.get("mem_limit_applied"), bool)
                or not isinstance(lim.get("mem_limit_note"), str)
                or lim.get("max_bits_applied") is not True
            ):
                return "Probe worker reply has missing or invalid limits_applied."
            if status == "censored_bits":
                rss_err = _validate_rss_fields(
                    record, expected_scope=EXPECTED_PROBE_RSS_SCOPE
                )
                if rss_err is not None:
                    return rss_err
        return None

    # Non-censored statuses: completed, verification_failed, observer_mismatch.
    m, n = case.shape
    rank = record.get("rank")
    nullity = record.get("nullity")
    if not _is_strict_int(rank) or not (0 <= rank <= min(m, n)):
        return f"Invalid rank {rank!r} for shape {list(case.shape)}."
    if not _is_strict_int(nullity) or nullity != n - rank:
        return f"Inconsistent nullity {nullity!r} for rank {rank} and cols {n}."

    verified = record.get("verified")
    ver_status = record.get("verification_status")
    if not isinstance(verified, bool):
        return "Missing or non-boolean verified flag."
    expected_ver_status = "passed" if verified else "failed"
    if not isinstance(ver_status, str) or ver_status != expected_ver_status:
        return f"Contradictory verified={verified!r} and verification_status={ver_status!r}."

    obs_status = record.get("observer_comparison_status")
    obs_inv = record.get("observer_invariant")
    if not isinstance(obs_status, str):
        return f"Invalid observer_comparison_status {obs_status!r}."
    if mode == "timing":
        if obs_status != "skipped" or obs_inv is not None:
            return "Timing record must have observer_comparison_status='skipped'."
    else:
        if check_observer_invariance:
            if obs_status not in ("passed", "failed"):
                return (
                    f"Observer comparison was required, but reply reported "
                    f"observer_comparison_status={obs_status!r}."
                )
            expected_inv = obs_status == "passed"
            if obs_inv is not expected_inv:
                return "Contradictory observer_invariant and observer_comparison_status."
        else:
            if obs_status != "skipped" or obs_inv is not None:
                return "Unrequested observer comparison must be reported as skipped with observer_invariant=None."

    if status == "completed":
        if not verified or ver_status != "passed":
            return "Status 'completed' contradicts failed verification."
        if mode in ("growth", "probe") and check_observer_invariance and obs_status != "passed":
            return "Status 'completed' requires passed observer comparison."
        if obs_status == "failed":
            return "Status 'completed' contradicts failed observer comparison."
    elif status == "verification_failed":
        if verified or ver_status != "failed":
            return "Status 'verification_failed' contradicts verification flags."
    elif status == "observer_mismatch":
        if not verified or ver_status != "passed" or obs_status != "failed":
            return "Status 'observer_mismatch' requires verified=True and observer_comparison_status='failed'."

    if mode in ("growth", "probe"):
        op_err = _validate_op_counts(record.get("op_counts"))
        if op_err is not None:
            return op_err
        peak_err = _validate_peaks(
            record.get("peaks"),
            routine=routine,
            inverse_peak_observable=record.get("inverse_peak_observable"),
            shape=case.shape,
            input_bits=max_bit_length(case.rows),
            max_bits=max_bits,
            enforce_dominance=(status == "completed"),
        )
        if peak_err is not None:
            return peak_err
        final_err = _validate_finals(
            record.get("finals"),
            routine=routine,
            peaks=record["peaks"],
            shape=case.shape,
            rank=rank,
            nullity=nullity,
            status=status,
        )
        if final_err is not None:
            return final_err
        if mode == "probe":
            lim = record.get("limits_applied")
            if (
                not isinstance(lim, dict)
                or not isinstance(lim.get("mem_limit_applied"), bool)
                or not isinstance(lim.get("mem_limit_note"), str)
                or lim.get("max_bits_applied") is not True
            ):
                return "Probe worker reply has missing or invalid limits_applied."
            rss_err = _validate_rss_fields(
                record, expected_scope=EXPECTED_PROBE_RSS_SCOPE
            )
            if rss_err is not None:
                return rss_err
        return None

    # mode == "timing"
    assert warmup is not None and repeats is not None
    if not _is_strict_int(record.get("warmup")) or record["warmup"] != warmup:
        return f"Timing warmup {record.get('warmup')!r} does not match requested {warmup}."
    if not _is_strict_int(record.get("repeats")) or record["repeats"] != repeats:
        return f"Timing repeats {record.get('repeats')!r} does not match requested {repeats}."
    if not _is_strict_int(record.get("measured_count")) or record["measured_count"] != repeats:
        return "Timing measured_count does not match requested repeats."
    wall_times = record.get("wall_times_s")
    if (
        not isinstance(wall_times, list)
        or len(wall_times) != repeats
        or not all(_is_finite_nonneg_num(t) for t in wall_times)
    ):
        return "Timing wall_times_s must contain exactly repeats finite nonnegative numbers."
    rep_vers = record.get("repetition_verifications")
    if not isinstance(rep_vers, list) or len(rep_vers) != repeats:
        return "Timing repetition_verifications must have one entry per requested repeat."
    expected_failed: list[int] = []
    for idx, entry in enumerate(rep_vers, start=1):
        if not isinstance(entry, dict):
            return f"repetition_verifications[{idx}] is not an object."
        rep_num = entry.get("repetition")
        if not _is_strict_int(rep_num) or rep_num != idx:
            return f"repetition_verifications[{idx}] has non-integer or non-sequential 1-based index."
        rep_ok = entry.get("verified")
        if not isinstance(rep_ok, bool):
            return f"repetition_verifications[{idx}] has non-boolean verified flag."
        rep_ver_status = entry.get("verification_status")
        if not isinstance(rep_ver_status, str) or rep_ver_status != (
            "passed" if rep_ok else "failed"
        ):
            return f"repetition_verifications[{idx}] has contradictory verification_status."
        if not rep_ok:
            expected_failed.append(idx)
    failed_reps = record.get("failed_repetitions")
    if (
        not isinstance(failed_reps, list)
        or not all(_is_strict_int(item) for item in failed_reps)
        or failed_reps != expected_failed
    ):
        return "Timing failed_repetitions disagrees with repetition_verifications."
    expected_verified_count = repeats - len(expected_failed)
    if not _is_strict_int(record.get("verified_count")) or record["verified_count"] != expected_verified_count:
        return "Timing verified_count disagrees with repetition_verifications."
    if verified != (len(expected_failed) == 0):
        return "Timing overall verified flag disagrees with per-repetition verdicts."
    if status == "completed":
        med = record.get("median_s")
        if not _is_finite_nonneg_num(med):
            return "Completed timing record is missing finite nonnegative median_s."
        float_times = [float(t) for t in wall_times]
        expected_med = _safe_float_median(float_times)
        if not math.isfinite(expected_med) or not math.isclose(
            float(med), expected_med, rel_tol=1e-12, abs_tol=1e-15
        ):
            return "Completed timing median_s disagrees with wall_times_s."
    else:
        if record.get("median_s") is not None:
            return "Failed timing record must withhold median_s (expected None)."
    rss_err = _validate_rss_fields(
        record, expected_scope=EXPECTED_TIMING_RSS_SCOPE, require_retained=True
    )
    if rss_err is not None:
        return rss_err
    tscope = record.get("timing_scope")
    if not isinstance(tscope, dict):
        return "Timing record is missing timing_scope object."
    for flag, expected_val in EXPECTED_TIMING_SCOPE.items():
        if tscope.get(flag) is not expected_val:
            return f"Timing record timing_scope.{flag} must be {expected_val!r}."
    return None


def _invoke_worker_subprocess(
    *,
    mode: str,
    worker_flag: str,
    case: BenchmarkCase,
    routine: str,
    payload_dict: dict[str, Any],
    timeout_s: float,
    impl_python: str | None,
    expected_impl_rev: str | None,
    check_observer_invariance: bool = False,
    warmup: int | None = None,
    repeats: int | None = None,
    max_bits: int | None = None,
    mem_mb: int | None = None,
) -> dict[str, Any]:
    """Shared subprocess runner and reply validator for growth, timing, and probe workers."""
    payload_bytes = json.dumps(payload_dict).encode("utf-8")
    cmd = _worker_cmd(impl_python, worker_flag)
    limits_dict = (
        {"max_bits": max_bits, "timeout_s": timeout_s, "mem_mb": mem_mb}
        if mode == "probe"
        else None
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            input=payload_bytes,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except OSError as exc:
        elapsed = round(time.perf_counter() - t0, 4) if mode == "probe" else None
        return _make_worker_error_record(
            case,
            routine,
            mode=mode,
            stage="worker_launch",
            error=f"{type(exc).__name__}: {exc}",
            verification_status="skipped",
            observer_comparison_status="skipped",
            limits=limits_dict,
            probe_elapsed_s=elapsed,
        )
    except subprocess.TimeoutExpired:
        elapsed = round(time.perf_counter() - t0, 4)
        timeout_rec: dict[str, Any] = {
            "case": case.name,
            "family": case.family,
            "routine": routine,
            "shape": list(case.shape),
            "digest": case.digest,
            "input_id": case.input_id,
            "status": "censored_timeout",
            "censoring_reason": "timeout_exceeded",
            "timeout_s": timeout_s,
            "rank": "unknown",
            "nullity": "unknown",
            "verified": None,
            "verification_status": "skipped",
            "observer_invariant": None,
            "observer_comparison_status": "skipped",
        }
        if mode == "probe":
            timeout_rec["generator"] = case.generator
            timeout_rec["limits"] = limits_dict
            timeout_rec["limits_applied"] = {
                "timeout_s_applied": True,
                "max_bits_applied": "unknown",
                "max_bits_note": "Subprocess timed out before confirming bit-length observer installation.",
                "mem_limit_applied": "unknown",
                "mem_limit_note": "Subprocess timed out before reporting resource limit status.",
            }
            timeout_rec["completed_operations"] = "unknown"
            timeout_rec["last_completed_step"] = "unknown"
            timeout_rec["probe_elapsed_s"] = elapsed
            timeout_rec["probe_elapsed_scope"] = (
                "includes_process_startup_import_until_parent_timeout"
            )
        else:
            if mode == "growth":
                timeout_rec["generator"] = case.generator
                timeout_rec["completed_operations"] = "unknown"
                timeout_rec["last_completed_step"] = "unknown"
            timeout_rec["limits_applied"] = {
                "timeout_s_applied": True,
                "max_bits_applied": "unknown" if max_bits is not None else False,
            }
        return timeout_rec

    elapsed = round(time.perf_counter() - t0, 4)
    stderr_clean = proc.stderr.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        stage = "worker_execution"
        err_msg = (
            stderr_clean.splitlines()[-1]
            if stderr_clean
            else f"Worker exited with return code {proc.returncode}."
        )
        worker_prov: dict[str, Any] | None = None
        stdout_fallback = proc.stdout.decode("utf-8", errors="replace").strip()
        if stdout_fallback:
            try:
                parsed_err = json.loads(stdout_fallback)
                if isinstance(parsed_err, dict) and parsed_err.get("_worker_error") is True:
                    if isinstance(parsed_err.get("stage"), str) and parsed_err["stage"]:
                        stage = parsed_err["stage"]
                    if isinstance(parsed_err.get("error"), str) and parsed_err["error"]:
                        err_msg = parsed_err["error"]
                    if isinstance(parsed_err.get("provenance"), dict):
                        worker_prov = parsed_err["provenance"]
            except (json.JSONDecodeError, ValueError):
                pass
        return _make_worker_error_record(
            case,
            routine,
            mode=mode,
            stage=stage,
            error=err_msg,
            verification_status="skipped",
            observer_comparison_status="skipped",
            returncode=proc.returncode,
            stderr=stderr_clean,
            provenance=worker_prov,
            limits=limits_dict,
            probe_elapsed_s=elapsed if mode == "probe" else None,
        )

    try:
        raw_stdout = proc.stdout.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        return _make_worker_error_record(
            case,
            routine,
            mode=mode,
            stage="worker_reply_parse",
            error=f"Worker emitted non-UTF-8 bytes: {exc}",
            verification_status="unknown",
            observer_comparison_status="unknown",
            returncode=proc.returncode,
            stderr=stderr_clean,
            limits=limits_dict,
            probe_elapsed_s=elapsed if mode == "probe" else None,
        )

    if not raw_stdout:
        return _make_worker_error_record(
            case,
            routine,
            mode=mode,
            stage="worker_reply_parse",
            error="Worker exited 0 with empty stdout.",
            verification_status="unknown",
            observer_comparison_status="unknown",
            returncode=proc.returncode,
            stderr=stderr_clean,
            limits=limits_dict,
            probe_elapsed_s=elapsed if mode == "probe" else None,
        )

    try:
        parsed = json.loads(raw_stdout)
    except (json.JSONDecodeError, ValueError) as exc:
        return _make_worker_error_record(
            case,
            routine,
            mode=mode,
            stage="worker_reply_parse",
            error=f"Worker emitted invalid JSON: {exc}",
            verification_status="unknown",
            observer_comparison_status="unknown",
            returncode=proc.returncode,
            stderr=stderr_clean,
            limits=limits_dict,
            probe_elapsed_s=elapsed if mode == "probe" else None,
        )

    if not isinstance(parsed, dict):
        return _make_worker_error_record(
            case,
            routine,
            mode=mode,
            stage="worker_reply_parse",
            error=f"Worker emitted non-object JSON of type {type(parsed).__name__}.",
            verification_status="unknown",
            observer_comparison_status="unknown",
            returncode=proc.returncode,
            stderr=stderr_clean,
            limits=limits_dict,
            probe_elapsed_s=elapsed if mode == "probe" else None,
        )

    validation_err = _validate_worker_record(
        parsed,
        mode=mode,
        case=case,
        routine=routine,
        expected_impl_rev=expected_impl_rev,
        check_observer_invariance=check_observer_invariance,
        warmup=warmup,
        repeats=repeats,
        max_bits=max_bits,
    )
    if validation_err is not None:
        return _make_worker_error_record(
            case,
            routine,
            mode=mode,
            stage="worker_reply_validation",
            error=validation_err,
            verification_status="unknown",
            observer_comparison_status="unknown",
            returncode=proc.returncode,
            stderr=stderr_clean,
            provenance=(
                parsed.get("provenance")
                if isinstance(parsed.get("provenance"), dict)
                else None
            ),
            limits=limits_dict,
            probe_elapsed_s=elapsed if mode == "probe" else None,
        )

    if mode == "probe":
        parsed["limits"] = limits_dict
        parsed["limits_applied"]["timeout_s_applied"] = True
        parsed["probe_elapsed_s"] = elapsed
        parsed["probe_elapsed_scope"] = (
            "includes_process_startup_import_observation_and_verification"
        )
    return parsed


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
    return _invoke_worker_subprocess(
        mode="growth",
        worker_flag="--_worker-growth",
        case=case,
        routine=routine,
        payload_dict={
            "name": case.name,
            "family": case.family,
            "shape": list(case.shape),
            "rows": case.rows,
            "generator": case.generator,
            "routine": routine,
            "max_bits": max_bits,
            "check_observer_invariance": check_observer_invariance,
            "expected_impl_rev": expected_impl_rev,
        },
        timeout_s=timeout_s,
        impl_python=impl_python,
        expected_impl_rev=expected_impl_rev,
        check_observer_invariance=check_observer_invariance,
        max_bits=max_bits,
    )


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
    return _invoke_worker_subprocess(
        mode="timing",
        worker_flag="--_worker-time",
        case=case,
        routine=routine,
        payload_dict={
            "name": case.name,
            "family": case.family,
            "shape": list(case.shape),
            "rows": case.rows,
            "generator": case.generator,
            "routine": routine,
            "warmup": warmup,
            "repeats": repeats,
            "expected_impl_rev": expected_impl_rev,
        },
        timeout_s=timeout_s,
        impl_python=impl_python,
        expected_impl_rev=expected_impl_rev,
        warmup=warmup,
        repeats=repeats,
    )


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
    if routine != "column_hnf":
        raise ValueError(
            f"Bounded probes support only 'column_hnf' (got {routine!r})."
        )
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
    return _invoke_worker_subprocess(
        mode="probe",
        worker_flag="--_worker-probe",
        case=case,
        routine=routine,
        payload_dict={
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
        },
        timeout_s=timeout_s,
        impl_python=impl_python,
        expected_impl_rev=expected_impl_rev,
        check_observer_invariance=check_observer_invariance,
        max_bits=max_bits,
        mem_mb=mem_mb,
    )


def _parse_int_list(raw: str) -> tuple[int, ...]:
    if not raw.strip():
        return ()
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def _record_failed(record: dict[str, Any]) -> bool:
    status = record.get("status")
    if isinstance(status, str) and status in CENSORED_STATUSES:
        return False
    if status != "completed":
        return True
    if record.get("verified") is not True:
        return True
    if record.get("verification_status") != "passed":
        return True
    if record.get("observer_comparison_status") == "failed":
        return True
    return False


def _validate_cli_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[
    tuple[str, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]
]:
    if args.routines is None:
        routines = ("column_hnf",) if args.suite == "probe" else DEFAULT_ROUTINES
    else:
        parsed_routines = [r.strip() for r in args.routines.split(",") if r.strip()]
        if not parsed_routines:
            parser.error("--routines must specify at least one routine.")
        unknown = [r for r in parsed_routines if r not in VALID_ROUTINES]
        if unknown:
            parser.error(
                f"Unknown routine(s): {', '.join(unknown)}. Valid choices: {', '.join(DEFAULT_ROUTINES)}."
            )
        routines = tuple(dict.fromkeys(parsed_routines))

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
    if args.probe_seed < 0:
        parser.error(f"--probe-seed must be a nonnegative integer (got {args.probe_seed}).")

    try:
        seeds = _parse_int_list(args.seeds)
        sizes = _parse_int_list(args.sizes)
        probe_sizes = _parse_int_list(args.probe_sizes)
    except ValueError as exc:
        parser.error(f"Invalid integer list argument: {exc}")

    if any(s < 0 for s in seeds):
        parser.error("--seeds entries must be nonnegative integers.")
    if any(s < 0 for s in sizes):
        parser.error("--sizes entries must be nonnegative integers.")
    if any(s < 0 for s in probe_sizes):
        parser.error("--probe-sizes entries must be nonnegative integers.")

    if args.suite == "probe" and routines != ("column_hnf",):
        parser.error(
            f"--suite probe is Hermite-only ('column_hnf'); got --routines {','.join(routines)}."
        )
    if (
        args.suite == "all"
        and probe_sizes
        and args.routines is not None
        and "column_hnf" not in routines
    ):
        parser.error(
            "--suite all with probes enabled requires 'column_hnf' in --routines "
            "(bounded probes are Hermite-only)."
        )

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
        default=None,
        help=(
            "Comma-separated regular routines (column_hnf,smith_normal_form,integral_kernel). "
            "Defaults to all three for regular suites and to column_hnf for --suite probe; "
            "bounded probes always run column_hnf only."
        ),
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(s) for s in DEFAULT_DENSE_SEEDS),
        help="Comma-separated nonnegative dense RNG seeds (default: 20261219,20261220,20261221).",
    )
    parser.add_argument(
        "--sizes",
        default=",".join(str(s) for s in DEFAULT_DENSE_SIZES),
        help="Comma-separated nonnegative dense matrix sizes (default: 8,12,16,20).",
    )
    parser.add_argument(
        "--probe-sizes",
        default=",".join(str(s) for s in DEFAULT_PROBE_SIZES),
        help="Comma-separated nonnegative bounded probe sizes for column_hnf only (default: 25,30).",
    )
    parser.add_argument(
        "--probe-seed",
        type=int,
        default=20261219,
        help="Nonnegative RNG seed for bounded HNF probes (default: 20261219).",
    )
    parser.add_argument(
        "--probe-check-observer",
        action="store_true",
        help="Also run uninstrumented second call inside bounded probes to verify observer invariance.",
    )
    parser.add_argument("--max-bits", type=int, default=32768)
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help=(
            "Wall-time timeout in seconds for bounded probes (default: 30.0). "
            "Regular growth and timing workers use max(--timeout, 120.0) seconds."
        ),
    )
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
        try:
            _check_expected_impl_rev(provenance, data.get("expected_impl_rev"))
        except RevisionMismatchError as exc:
            print(
                json.dumps(
                    {
                        "_worker_error": True,
                        "stage": "worker_revision_check",
                        "error": str(exc),
                        "provenance": provenance,
                    }
                )
            )
            raise SystemExit(1) from exc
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
        provenance = _provenance_metadata()
        try:
            _check_expected_impl_rev(provenance, data.get("expected_impl_rev"))
        except RevisionMismatchError as exc:
            print(
                json.dumps(
                    {
                        "_worker_error": True,
                        "stage": "worker_revision_check",
                        "error": str(exc),
                        "provenance": provenance,
                    }
                )
            )
            raise SystemExit(1) from exc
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
        try:
            _check_expected_impl_rev(provenance, data.get("expected_impl_rev"))
        except RevisionMismatchError as exc:
            print(
                json.dumps(
                    {
                        "_worker_error": True,
                        "stage": "worker_revision_check",
                        "error": str(exc),
                        "provenance": provenance,
                    }
                )
            )
            raise SystemExit(1) from exc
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
            out["rss_note"] = (
                "Linux ru_maxrss process high-water mark for the probe subprocess, "
                "including interpreter startup, imports, observation, optional observer "
                "comparison, and verification; separate from probe_elapsed_s."
            )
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
                "censoring_reason": "memory_limit_exceeded",
                "rank": "unknown",
                "nullity": "unknown",
                "verified": None,
                "verification_status": "skipped",
                "observer_invariant": None,
                "observer_comparison_status": "skipped",
                "provenance": provenance,
            }
        out["limits_applied"] = {
            "max_bits_applied": True,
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
    censored_count = sum(
        1
        for rec in all_records
        if isinstance(rec.get("status"), str) and rec["status"] in CENSORED_STATUSES
    )
    completed_count = sum(
        1 for rec in all_records if not _record_failed(rec) and rec.get("status") == "completed"
    )
    overall_status = (
        "failed" if failed_count else ("completed_with_censoring" if censored_count else "passed")
    )

    probes_enabled = args.suite == "probe" or (args.suite == "all" and bool(probe_sizes))
    regular_routines = [] if args.suite == "probe" else list(routines)
    probe_routine = "column_hnf" if probes_enabled else None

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
            "regular_routines": regular_routines,
            "probe_routine": probe_routine,
            "seeds": list(seeds),
            "sizes": list(sizes),
            "probe_seed": args.probe_seed,
            "probe_sizes": list(probe_sizes),
            "probe_check_observer": bool(args.probe_check_observer),
            "max_bits": args.max_bits,
            "timeout_s": args.timeout,
            "probe_timeout_s": args.timeout,
            "worker_timeout_s": worker_timeout,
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
