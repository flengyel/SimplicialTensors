"""Bounded tests for experiments/integer_linalg_benchmarks.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import sympy as sp

from experiments import integer_linalg_benchmarks as bench
from simplicial_tensors.integer_linalg import (
    column_hnf,
    free_homology,
    integral_kernel,
    smith_normal_form,
)


def test_review_dense_20x20_digest_and_final_labels() -> None:
    rows = bench.dense_matrix(20261219, 20)
    assert len(rows) == 20 and all(len(r) == 20 for r in rows)
    assert (
        bench.matrix_digest(rows)
        == "16c0780eba56129dca3f7e6479447d4f01fa383d984a86b2b1f72febb2661d76"
    )
    case = bench.BenchmarkCase(
        name="dense_s20261219_n20",
        family="dense",
        shape=(20, 20),
        rows=rows,
        generator={"kind": "numpy_default_rng", "seed": 20261219, "size": [20, 20]},
    )
    hnf_rec = bench.measure_growth(case, "column_hnf", check_observer_invariance=False)
    assert hnf_rec["status"] == "completed"
    assert hnf_rec["verification_status"] == "passed"
    assert hnf_rec["observer_comparison_status"] == "skipped"
    assert hnf_rec["rank"] == 20
    assert hnf_rec["finals"]["form"] == 62
    assert hnf_rec["finals"]["right_transform"] == 61
    assert hnf_rec["finals"]["right_inverse"] == 5
    assert hnf_rec["finals"]["kernel"] is None

    ker_rec = bench.measure_growth(case, "integral_kernel", check_observer_invariance=False)
    assert ker_rec["status"] == "completed"
    assert ker_rec["verification_status"] == "passed"
    assert ker_rec["rank"] == 20 and ker_rec["nullity"] == 0
    assert ker_rec["finals"]["kernel"] == 0
    assert ker_rec["finals"]["right_transform"] == "unknown"


def test_verify_output_integral_kernel_rejects_improper_sublattices_and_inexact() -> None:
    # A = (1, 0): accept +/- (0, 1)^T; reject index-2, fractional, float, non-kernel, malformed.
    A = sp.ImmutableMatrix([[1, 0]])
    assert bench._verify_output("integral_kernel", A, sp.Matrix([0, 1])) == (True, 1)
    assert bench._verify_output("integral_kernel", A, sp.Matrix([0, -1])) == (True, 1)

    bad_candidates = (
        sp.Matrix([0, 2]),
        sp.Matrix([0, sp.Rational(1, 2)]),
        sp.Matrix([0, sp.Float(1.0)]),
        sp.Matrix([1, 0]),
        sp.Matrix([[0, 0], [1, 1]]),
        sp.zeros(2, 0),
        sp.zeros(1, 1),
        sp.Matrix([0, 0]),
        None,
        [[0], [1]],
        "not a matrix",
    )
    for bad in bad_candidates:
        assert bench._verify_output("integral_kernel", A, bad) == (False, 1), repr(bad)


def test_verify_output_parity_2_1_1_and_2_3_5_and_zero_sublattice() -> None:
    # A = (2, 1, 1): full basis [w, v] and unimodular change pass; incomplete basis fails.
    A = sp.ImmutableMatrix([[2, 1, 1]])
    w = sp.ImmutableMatrix([[-1], [1], [1]])
    v = sp.ImmutableMatrix([[0], [1], [-1]])
    full_basis = w.row_join(v)
    unimodular = sp.ImmutableMatrix([[1, 2], [1, 3]])
    assert bench._verify_output("integral_kernel", A, full_basis) == (True, 1)
    assert bench._verify_output("integral_kernel", A, full_basis * unimodular) == (True, 1)
    assert bench._verify_output("integral_kernel", A, integral_kernel(A)) == (True, 1)

    incomplete = sp.ImmutableMatrix([[-1, -1], [2, 0], [0, 2]])
    assert not any(A * incomplete)
    assert bench._verify_output("integral_kernel", A, incomplete) == (False, 1)

    # Preserve incoming column 2*w giving H = Z (+) Z/2.
    h = free_homology(A, 2 * w)
    assert h.verify() and (h.free_rank, h.torsion) == (1, (2,))

    # A = (2, 3, 5) regression: production kernel passes, rational-cleared basis fails.
    A235 = sp.ImmutableMatrix([[2, 3, 5]])
    assert bench._verify_output("integral_kernel", A235, integral_kernel(A235)) == (True, 1)
    incomplete_235 = sp.ImmutableMatrix([[-3, -5], [2, 0], [0, 2]])
    assert bench._verify_output("integral_kernel", A235, incomplete_235) == (False, 1)

    # Full-rank proper sublattice of a zero map must be rejected.
    Z2 = sp.ImmutableMatrix.zeros(2, 2)
    assert bench._verify_output("integral_kernel", Z2, sp.eye(2)) == (True, 0)
    assert bench._verify_output("integral_kernel", Z2, sp.diag(1, 2)) == (False, 0)
    assert bench._verify_output("integral_kernel", Z2, 2 * sp.eye(2)) == (False, 0)

    # Empty rectangles, full column rank, tall/wide, and >64-bit entries.
    for mat in (
        sp.ImmutableMatrix.zeros(0, 0),
        sp.ImmutableMatrix.zeros(0, 3),
        sp.ImmutableMatrix.zeros(3, 0),
        sp.ImmutableMatrix([[1, 0], [0, 1], [1, 1]]),
        sp.ImmutableMatrix([[2**120 + 17, 2**120 + 18, -(2**120 + 17)]]),
    ):
        K = integral_kernel(mat)
        ok, rank = bench._verify_output("integral_kernel", mat, K)
        assert ok is True and rank == mat.cols - K.cols


def test_verify_output_rejects_certificate_for_wrong_input_matrix() -> None:
    A = sp.ImmutableMatrix([[1, 0]])
    B = sp.ImmutableMatrix([[0, 1]])
    hnf_B = column_hnf(B)
    smith_B = smith_normal_form(B)
    assert hnf_B.verify() and smith_B.verify()
    assert bench._verify_output("column_hnf", B, hnf_B) == (True, 1)
    assert bench._verify_output("smith_normal_form", B, smith_B) == (True, 1)
    assert bench._verify_output("column_hnf", A, hnf_B) == (False, 1)
    assert bench._verify_output("smith_normal_form", A, smith_B) == (False, 1)
    assert bench._verify_output("column_hnf", A, None) == (False, 1)
    assert bench._verify_output("smith_normal_form", A, "bad") == (False, 1)


def test_smoke_growth_observer_invariance_and_input_ids() -> None:
    cases = bench.build_smoke_cases()
    # Zero-dimensional shapes 0x0 and 0x3 share empty row digest but have distinct input_ids.
    by_name = {case.name: case for case in cases}
    assert by_name["zero_0x0"].input_id != by_name["empty_0x3"].input_id
    assert by_name["zero_0x0"].input_id != by_name["empty_3x0"].input_id

    for case in cases:
        for routine in bench.DEFAULT_ROUTINES:
            rec = bench.measure_growth(case, routine, check_observer_invariance=True)
            assert rec["status"] == "completed"
            assert rec["verified"] is True
            assert rec["verification_status"] == "passed"
            assert rec["observer_invariant"] is True
            assert rec["observer_comparison_status"] == "passed"
            assert isinstance(rec["rank"], int)
            assert rec["peaks"]["working"] is not None
            assert rec["finals"]["form"] >= 0
            if routine == "integral_kernel":
                assert rec["finals"]["kernel"] == rec["finals"]["form"]
                assert rec["finals"]["right_transform"] == "unknown"


def test_bounded_probe_subprocess_censors_cleanly_and_reports_limits() -> None:
    rec = bench.run_bounded_probe_subprocess(
        20261219,
        12,
        routine="column_hnf",
        max_bits=10,
        timeout_s=20.0,
        mem_mb=1024,
    )
    assert rec["status"] == "censored_bits"
    assert rec["rank"] == "unknown"
    assert rec["verified"] is None
    assert rec["verification_status"] == "skipped"
    assert rec["observer_comparison_status"] == "skipped"
    assert rec["observed_lower_bound_bits"] > 10
    assert rec["last_completed_step"] >= 0
    assert rec["exceeded_at_step"] == rec["last_completed_step"] + 1
    assert "mem_limit_applied" in rec["limits_applied"]
    assert rec["limits_applied"]["max_bits_applied"] is True
    assert rec["limits_applied"]["timeout_s_applied"] is True


def test_cli_rejects_invalid_controls_with_nonzero_exit() -> None:
    invalid_argvs = (
        ["--suite", "dense", "--sizes", "2", "--seeds", "20261219", "--routines", "integral_kernel", "--skip-growth", "--repeats", "0", "--no-write"],
        ["--suite", "smoke", "--warmup", "-1", "--no-write"],
        ["--suite", "smoke", "--max-bits", "0", "--no-write"],
        ["--suite", "smoke", "--timeout", "0", "--no-write"],
        ["--suite", "smoke", "--timeout", "nan", "--no-write"],
        ["--suite", "smoke", "--mem-mb", "0", "--no-write"],
        ["--suite", "smoke", "--routines", "", "--no-write"],
        ["--suite", "smoke", "--routines", "nonexistent_routine", "--no-write"],
        ["--suite", "smoke", "--skip-growth", "--skip-timing", "--no-write"],
        ["--suite", "dense", "--seeds", "", "--sizes", "4", "--no-write"],
        ["--suite", "probe", "--probe-sizes", "", "--no-write"],
    )
    for argv in invalid_argvs:
        proc = subprocess.run(
            [sys.executable, "-m", "experiments.integer_linalg_benchmarks", *argv],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 2, (argv, proc.returncode, proc.stderr)


def test_cli_exits_nonzero_on_worker_failure_retaining_diagnostics(tmp_path: Path) -> None:
    # Requesting an impossible expected-impl-rev forces a worker_error and exit code 1.
    out_dir = tmp_path / "runs"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.integer_linalg_benchmarks",
            "--suite",
            "dense",
            "--seeds",
            "20261219",
            "--sizes",
            "2",
            "--routines",
            "integral_kernel",
            "--skip-growth",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--expected-impl-rev",
            "0000000000000000000000000000000000000000",
            "--output-dir",
            str(out_dir),
            "--tag",
            "faildiag",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 1
    files = list(out_dir.glob("run_*_dense_faildiag.json"))
    assert len(files) == 1
    report = json.loads(files[0].read_text(encoding="utf-8"))
    assert report["overall_status"] == "failed"
    assert report["summary"]["failed"] == 1
    assert report["timings"][0]["status"] == "worker_error"


def test_record_failed_distinguishes_completed_censored_and_failures() -> None:
    assert bench._record_failed({"status": "completed", "verification_status": "passed", "observer_comparison_status": "passed"}) is False
    assert bench._record_failed({"status": "completed", "verification_status": "passed", "observer_comparison_status": "skipped"}) is False
    assert bench._record_failed({"status": "censored_bits", "verification_status": "skipped", "observer_comparison_status": "skipped"}) is False
    assert bench._record_failed({"status": "censored_timeout", "verification_status": "skipped", "observer_comparison_status": "skipped"}) is False
    assert bench._record_failed({"status": "censored_memory", "verification_status": "skipped", "observer_comparison_status": "skipped"}) is False
    assert bench._record_failed({"status": "worker_error", "verification_status": "failed", "observer_comparison_status": "skipped"}) is True
    assert bench._record_failed({"status": "verification_failed", "verification_status": "failed", "observer_comparison_status": "passed"}) is True
    assert bench._record_failed({"status": "observer_mismatch", "verification_status": "passed", "observer_comparison_status": "failed"}) is True


def test_uninstrumented_timing_subprocess_and_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "runs"
    report = bench.main(
        [
            "--suite",
            "dense",
            "--seeds",
            "20261219",
            "--sizes",
            "4",
            "--routines",
            "column_hnf,integral_kernel",
            "--warmup",
            "1",
            "--repeats",
            "3",
            "--output-dir",
            str(out_dir),
            "--tag",
            "unit",
        ]
    )
    assert report["overall_status"] == "passed"
    files = list(out_dir.glob("run_*_dense_unit.json"))
    assert len(files) == 1
    loaded = json.loads(files[0].read_text(encoding="utf-8"))
    assert len(loaded["growth"]) == 2
    assert len(loaded["timings"]) == 2
    for timing in loaded["timings"]:
        assert timing["status"] == "completed"
        assert timing["verified"] is True
        assert timing["verification_status"] == "passed"
        assert timing["observer_comparison_status"] == "skipped"
        assert len(timing["wall_times_s"]) == 3
        assert timing["median_s"] >= 0.0
        assert timing["peak_rss_kib"] > 0
        assert timing["rss_scope"] == "sampled_after_timed_loop_before_verification"
        assert timing["timing_scope"]["instrumented"] is False
        assert timing["timing_scope"]["includes_import"] is False
        assert timing["timing_scope"]["includes_verification"] is False
        assert timing["provenance"]["impl_source_sha256"]
        assert timing["provenance"]["driver_source_sha256"]
    assert report["environment"]["python"]
