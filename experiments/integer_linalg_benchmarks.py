"""Reproducible coefficient-growth and timing benchmarks for integer_linalg.

Measures intermediate bit-length growth separately from uninstrumented timings
and process peak RSS by importing the installed ``simplicial_tensors.integer_linalg``
routines directly without duplicating normal-form algorithms.

Outputs are written only under ``experiments/results/integer_linalg_benchmarks/runs/``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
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

from simplicial_tensors.integer_linalg import (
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
    """Draw an ``size x size`` matrix in ``[-5, 5]`` with a fresh generator."""
    return (
        np.random.default_rng(seed)
        .integers(-5, 6, size=(size, size), dtype=np.int64)
        .tolist()
    )


def _matrix_to_rows(matrix: sp.MatrixBase) -> list[list[int]]:
    return [[int(matrix[i, j]) for j in range(matrix.cols)] for i in range(matrix.rows)]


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


def _run_routine(routine: str, matrix: sp.ImmutableMatrix, *, observer: BitLengthObserver | None = None):
    if routine == "column_hnf":
        return column_hnf(matrix, _observer=observer)
    if routine == "smith_normal_form":
        return smith_normal_form(matrix, _observer=observer)
    if routine == "integral_kernel":
        return integral_kernel(matrix, _observer=observer)
    raise ValueError(f"Unknown routine: {routine}")


def _verify_output(routine: str, matrix: sp.ImmutableMatrix, result: Any) -> tuple[bool, int]:
    if routine == "column_hnf":
        return bool(result.verify()), int(result.rank)
    if routine == "smith_normal_form":
        return bool(result.verify()), int(result.rank)
    if routine == "integral_kernel":
        ok = (
            isinstance(result, sp.MatrixBase)
            and result.rows == matrix.cols
            and not any(matrix * result)
            and result.rank() == result.cols
            and result.cols == matrix.cols - matrix.rank()
        )
        return bool(ok), int(matrix.cols - result.cols)
    raise ValueError(f"Unknown routine: {routine}")


def measure_growth(
    case: BenchmarkCase,
    routine: str,
    *,
    max_bits: int | None = None,
    check_observer_invariance: bool = True,
) -> dict[str, Any]:
    """Run an instrumented growth measurement and validate outputs."""
    matrix = case.to_matrix_input()
    observer = BitLengthObserver(max_bits=max_bits)
    record: dict[str, Any] = {
        "case": case.name,
        "family": case.family,
        "routine": routine,
        "shape": list(case.shape),
        "digest": case.digest,
        "generator": case.generator,
        "max_bits_limit": max_bits,
    }
    try:
        result = _run_routine(routine, matrix, observer=observer)
    except BitLengthLimitExceeded as exc:
        record.update(
            {
                "status": "censored_bits",
                "rank": "unknown",
                "verified": False,
                "observer_invariant": None,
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
                        else "unknown"
                    ),
                    "right_inverse": (
                        observer.peaks["right_inverse"]
                        if observer.inverse_peak_observable
                        else "unknown"
                    ),
                },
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
    observer_invariant: bool | None = None
    if check_observer_invariance:
        plain = _run_routine(routine, matrix, observer=None)
        observer_invariant = bool(result == plain)

    if routine == "column_hnf":
        finals = {
            "form": max_bit_length(result.basis),
            "left": None,
            "right": max_bit_length(result.transform),
            "left_inverse": None,
            "right_inverse": max_bit_length(result.inverse_transform),
        }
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
            "left": max_bit_length(result.left),
            "right": max_bit_length(result.right),
            "left_inverse": max_bit_length(result.left_inverse),
            "right_inverse": max_bit_length(result.right_inverse),
        }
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
        finals = {
            "form": max_bit_length(result),
            "left": None,
            "right": max_bit_length(result),
            "left_inverse": None,
            "right_inverse": None,
        }
        peaks = {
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
        }

    record.update(
        {
            "status": "completed",
            "rank": rank,
            "verified": verified,
            "observer_invariant": observer_invariant,
            "op_counts": observer.op_counts(),
            "peaks": peaks,
            "finals": finals,
            "inverse_peak_observable": observer.inverse_peak_observable,
            "inverse_observation_note": (
                "Incremental inverse updates observed at every elementary step."
                if observer.inverse_peak_observable
                else "Library matrix.inv() internal intermediate peaks are not observable."
            ),
        }
    )
    return record


def _peak_rss_kib() -> int:
    # On Linux, ru_maxrss is reported in kibibytes (KiB).
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw // 1024
    return raw


def _run_timing_in_process(
    case: BenchmarkCase,
    routine: str,
    *,
    warmup: int = 1,
    repeats: int = 3,
) -> dict[str, Any]:
    """Run uninstrumented timing inside the current process (called by fresh subprocess)."""
    matrix = case.to_matrix_input()
    for _ in range(warmup):
        _run_routine(routine, matrix, observer=None)
    times: list[float] = []
    last_result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        last_result = _run_routine(routine, matrix, observer=None)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    verified, rank = _verify_output(routine, matrix, last_result)
    rss_kib = _peak_rss_kib()
    return {
        "case": case.name,
        "family": case.family,
        "routine": routine,
        "shape": list(case.shape),
        "digest": case.digest,
        "status": "completed",
        "rank": rank,
        "verified": verified,
        "warmup": warmup,
        "repeats": repeats,
        "wall_times_s": times,
        "median_s": statistics.median(times),
        "peak_rss_kib": rss_kib,
        "peak_rss_mib": round(rss_kib / 1024.0, 3),
        "timing_scope": {
            "includes_import": False,
            "includes_verification": False,
            "includes_input_conversion": True,
            "instrumented": False,
        },
    }


def _apply_mem_limit(mem_mb: int | None) -> None:
    if mem_mb is None or mem_mb <= 0:
        return
    limit_bytes = mem_mb * 1024 * 1024
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        target = limit_bytes if hard == resource.RLIM_INFINITY else min(limit_bytes, hard)
        resource.setrlimit(resource.RLIMIT_AS, (target, hard))
    except (ValueError, OSError):
        pass


def measure_timing_subprocess(
    case: BenchmarkCase,
    routine: str,
    *,
    warmup: int = 1,
    repeats: int = 3,
    timeout_s: float = 120.0,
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
        }
    )
    cmd = [sys.executable, str(Path(__file__).resolve()), "--_worker-time"]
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
            "status": "censored_timeout",
            "timeout_s": timeout_s,
            "rank": "unknown",
            "verified": False,
        }
    if proc.returncode != 0:
        return {
            "case": case.name,
            "family": case.family,
            "routine": routine,
            "shape": list(case.shape),
            "digest": case.digest,
            "status": "failed",
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip()[-1000:],
            "rank": "unknown",
            "verified": False,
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
        }
    )
    cmd = [sys.executable, str(Path(__file__).resolve()), "--_worker-probe"]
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
            "generator": case.generator,
            "status": "censored_timeout",
            "limits": {"max_bits": max_bits, "timeout_s": timeout_s, "mem_mb": mem_mb},
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "rank": "unknown",
            "verified": False,
        }
    elapsed = round(time.perf_counter() - t0, 4)
    if proc.returncode != 0:
        return {
            "case": case.name,
            "family": "probe",
            "routine": routine,
            "shape": [size, size],
            "digest": case.digest,
            "generator": case.generator,
            "status": "censored_memory_or_error",
            "limits": {"max_bits": max_bits, "timeout_s": timeout_s, "mem_mb": mem_mb},
            "elapsed_s": elapsed,
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip()[-1000:],
            "rank": "unknown",
            "verified": False,
        }
    result = json.loads(proc.stdout)
    result["limits"] = {"max_bits": max_bits, "timeout_s": timeout_s, "mem_mb": mem_mb}
    result["elapsed_s"] = elapsed
    return result


def _git_revision() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except OSError:
        pass
    return "unknown"


def _environment_metadata() -> dict[str, Any]:
    return {
        "git_revision": _git_revision(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "sympy": sp.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _parse_int_list(raw: str) -> tuple[int, ...]:
    if not raw.strip():
        return ()
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("smoke", "dense", "probe", "all"),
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
    parser.add_argument("--max-bits", type=int, default=32768)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--mem-mb", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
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
    parser.add_argument("--_worker-time", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_worker-probe", action="store_true", help=argparse.SUPPRESS)

    args = parser.parse_args(argv)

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
        )
        print(json.dumps(out))
        return out

    if args._worker_probe:
        data = json.loads(sys.stdin.read())
        _apply_mem_limit(data.get("mem_mb"))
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
                check_observer_invariance=False,
            )
            out["peak_rss_kib"] = _peak_rss_kib()
            out["peak_rss_mib"] = round(out["peak_rss_kib"] / 1024.0, 3)
        except MemoryError:
            out = {
                "case": case.name,
                "family": case.family,
                "routine": data["routine"],
                "shape": list(case.shape),
                "digest": case.digest,
                "generator": case.generator,
                "status": "censored_memory",
                "rank": "unknown",
                "verified": False,
            }
        print(json.dumps(out))
        return out

    routines = tuple(r.strip() for r in args.routines.split(",") if r.strip())
    seeds = _parse_int_list(args.seeds)
    sizes = _parse_int_list(args.sizes)
    probe_sizes = _parse_int_list(args.probe_sizes)

    cases: list[BenchmarkCase] = []
    if args.suite in ("smoke", "all"):
        cases.extend(build_smoke_cases())
    if args.suite in ("dense", "all"):
        cases.extend(build_dense_cases(seeds=seeds, sizes=sizes))

    growth_records: list[dict[str, Any]] = []
    timing_records: list[dict[str, Any]] = []
    probe_records: list[dict[str, Any]] = []

    if not args.skip_growth:
        for case in cases:
            for routine in routines:
                growth_records.append(measure_growth(case, routine))

    if not args.skip_timing:
        for case in cases:
            for routine in routines:
                timing_records.append(
                    measure_timing_subprocess(
                        case,
                        routine,
                        warmup=args.warmup,
                        repeats=args.repeats,
                        timeout_s=max(args.timeout, 120.0),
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
                )
            )

    report = {
        "environment": _environment_metadata(),
        "parameters": {
            "suite": args.suite,
            "routines": list(routines),
            "seeds": list(seeds),
            "sizes": list(sizes),
            "probe_seed": args.probe_seed,
            "probe_sizes": list(probe_sizes),
            "max_bits": args.max_bits,
            "timeout_s": args.timeout,
            "mem_mb": args.mem_mb,
            "warmup": args.warmup,
            "repeats": args.repeats,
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
    return report


if __name__ == "__main__":
    main()
