"""Bounded tests for experiments/integer_linalg_benchmarks.py."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import stat
import subprocess
import sys

import pytest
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
    assert rec["censoring_reason"] == "max_bits_exceeded_during_operation"
    assert rec["censored_at_init"] is False
    assert rec["exceeded_phase"] == "operation"
    assert rec["rank"] == "unknown"
    assert rec["nullity"] == "unknown"
    assert rec["verified"] is None
    assert rec["verification_status"] == "skipped"
    assert rec["observer_comparison_status"] == "skipped"
    assert rec["observed_lower_bound_bits"] > 10
    assert rec["last_completed_step"] >= 1
    assert rec["completed_operations"] == rec["last_completed_step"]
    assert rec["op_counts"]["total_ops"] == rec["completed_operations"]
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
        ["--suite", "dense", "--seeds", "-1", "--sizes", "1", "--no-write"],
        ["--suite", "dense", "--seeds", "0,-5", "--sizes", "1", "--no-write"],
        ["--suite", "probe", "--probe-seed", "-1", "--probe-sizes", "1", "--no-write"],
        ["--suite", "probe", "--probe-sizes", "", "--no-write"],
        ["--suite", "probe", "--probe-sizes", "1", "--routines", "smith_normal_form", "--no-write"],
        ["--suite", "probe", "--probe-sizes", "1", "--routines", "integral_kernel", "--no-write"],
        ["--suite", "probe", "--probe-sizes", "1", "--routines", "column_hnf,smith_normal_form", "--no-write"],
        ["--suite", "all", "--routines", "smith_normal_form", "--probe-sizes", "1", "--no-write"],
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
    timing = report["timings"][0]
    assert timing["status"] == "worker_error"
    assert timing["error_stage"] == "worker_revision_check"
    assert timing["verified"] is None
    assert timing["verification_status"] == "skipped"
    assert timing["observer_comparison_status"] == "skipped"


def test_record_failed_distinguishes_completed_censored_and_failures() -> None:
    assert bench._record_failed({"status": "completed", "verified": True, "verification_status": "passed", "observer_comparison_status": "passed"}) is False
    assert bench._record_failed({"status": "completed", "verified": True, "verification_status": "passed", "observer_comparison_status": "skipped"}) is False
    assert bench._record_failed({"status": "completed"}) is True
    assert bench._record_failed({"status": "censored_bits", "verification_status": "skipped", "observer_comparison_status": "skipped"}) is False
    assert bench._record_failed({"status": "censored_timeout", "verification_status": "skipped", "observer_comparison_status": "skipped"}) is False
    assert bench._record_failed({"status": "censored_memory", "verification_status": "skipped", "observer_comparison_status": "skipped"}) is False
    assert bench._record_failed({"status": "worker_error", "verified": None, "verification_status": "skipped", "observer_comparison_status": "skipped"}) is True
    assert bench._record_failed({"status": "worker_error", "verified": None, "verification_status": "unknown", "observer_comparison_status": "unknown"}) is True
    assert bench._record_failed({"status": "verification_failed", "verified": False, "verification_status": "failed", "observer_comparison_status": "passed"}) is True
    assert bench._record_failed({"status": "observer_mismatch", "verified": True, "verification_status": "passed", "observer_comparison_status": "failed"}) is True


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
        assert timing["retained_results_during_rss_sample"] is True
        assert "ru_maxrss" in timing["rss_note"]
        assert timing["repetition_verifications"] == [
            {"repetition": 1, "verified": True, "verification_status": "passed"},
            {"repetition": 2, "verified": True, "verification_status": "passed"},
            {"repetition": 3, "verified": True, "verification_status": "passed"},
        ]
        assert timing["failed_repetitions"] == []
        assert timing["verified_count"] == 3
        assert timing["measured_count"] == 3
        assert timing["timing_scope"]["instrumented"] is False
        assert timing["timing_scope"]["includes_import"] is False
        assert timing["timing_scope"]["includes_warmup"] is False
        assert timing["timing_scope"]["includes_verification"] is False
        assert timing["provenance"]["impl_source_sha256"]
        assert timing["provenance"]["driver_source_sha256"]
    assert report["environment"]["python"]


def test_timing_certifies_every_repetition_for_kernel_hnf_and_smith(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    A = sp.ImmutableMatrix([[1, 0]])
    B = sp.ImmutableMatrix([[0, 1]])
    case = bench.BenchmarkCase(
        name="witness_1x2",
        family="smoke",
        shape=(1, 2),
        rows=[[1, 0]],
        generator={"kind": "fixed"},
    )
    good_k = sp.ImmutableMatrix([[0], [1]])
    bad_k = sp.ImmutableMatrix([[0], [2]])
    good_h, bad_h = column_hnf(A), column_hnf(B)
    good_s, bad_s = smith_normal_form(A), smith_normal_form(B)

    orig_verify = bench._verify_output

    for routine, good, bad in (
        ("integral_kernel", good_k, bad_k),
        ("column_hnf", good_h, bad_h),
        ("smith_normal_form", good_s, bad_s),
    ):
        cases = (
            ([bad, good], 0, False, [1]),
            ([good, bad], 0, False, [2]),
            ([good, bad, good], 0, False, [2]),
            ([bad, good, bad], 0, False, [1, 3]),
            ([good, "malformed", None], 0, False, [2, 3]),
            ([good, good, good], 0, True, []),
            ([good], 0, True, []),
        )
        for seq, warmup, expect_ok, expect_failed in cases:
            events: list[str] = []
            checked_objs: list[object] = []
            call_idx = 0
            clock_tick = 0.0

            def fake_clock() -> float:
                nonlocal clock_tick
                clock_tick += 0.25
                events.append(f"clock:{clock_tick:.2f}")
                return clock_tick

            def fake_run(
                r: str,
                m: sp.ImmutableMatrix,
                *,
                observer=None,
                _seq=seq,
            ):
                nonlocal call_idx
                assert observer is None
                obj = _seq[call_idx]
                call_idx += 1
                events.append(f"run:{call_idx}")
                return obj

            def fake_rss() -> int:
                events.append("rss")
                return 4096

            def spy_verify(r: str, m: sp.MatrixBase, res: object):
                checked_objs.append(res)
                events.append(f"verify:{len(checked_objs)}")
                return orig_verify(r, m, res)

            monkeypatch.setattr(bench.time, "perf_counter", fake_clock)
            monkeypatch.setattr(bench, "_run_routine", fake_run)
            monkeypatch.setattr(bench, "_peak_rss_kib", fake_rss)
            monkeypatch.setattr(bench, "_verify_output", spy_verify)

            rec = bench._run_timing_in_process(
                case, routine, warmup=warmup, repeats=len(seq)
            )
            assert call_idx == warmup + len(seq)
            assert len(checked_objs) == len(seq)
            assert all(a is b for a, b in zip(checked_objs, seq, strict=True))
            # Sequencing: all runs and clocks precede RSS, which precedes all verifications.
            rss_pos = events.index("rss")
            assert all(
                not ev.startswith("verify:") for ev in events[:rss_pos]
            )
            assert all(
                ev.startswith("verify:") for ev in events[rss_pos + 1 :]
            )
            assert rec["warmup"] == warmup
            assert rec["repeats"] == len(seq)
            assert rec["measured_count"] == len(seq)
            assert len(rec["wall_times_s"]) == len(seq)
            assert rec["failed_repetitions"] == expect_failed
            assert rec["verified_count"] == len(seq) - len(expect_failed)
            assert [
                r["repetition"] for r in rec["repetition_verifications"]
            ] == list(range(1, len(seq) + 1))
            if expect_ok:
                assert rec["status"] == "completed"
                assert rec["verified"] is True
                assert rec["verification_status"] == "passed"
                assert rec["median_s"] == pytest.approx(0.25)
            else:
                assert rec["status"] == "verification_failed"
                assert rec["verified"] is False
                assert rec["verification_status"] == "failed"
                assert rec["median_s"] is None


def test_timing_distinct_warmup_and_mutable_snapshot_protection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = bench.BenchmarkCase(
        name="witness_1x2",
        family="smoke",
        shape=(1, 2),
        rows=[[1, 0]],
        generator={"kind": "fixed"},
    )
    warmup_obj = sp.ImmutableMatrix([[99], [99]])
    good_k = sp.ImmutableMatrix([[0], [1]])
    events: list[str] = []
    checked_objs: list[object] = []
    orig_verify = bench._verify_output
    seq = [warmup_obj, good_k]
    idx = 0
    tick = 1.0

    def fake_clock() -> float:
        nonlocal tick
        tick += 0.5
        events.append("clock")
        return tick

    def fake_run(r: str, m: sp.ImmutableMatrix, *, observer=None):
        nonlocal idx
        obj = seq[idx]
        idx += 1
        events.append(f"run:{idx}")
        return obj

    def fake_rss() -> int:
        events.append("rss")
        return 2048

    def spy_verify(r: str, m: sp.MatrixBase, res: object):
        checked_objs.append(res)
        events.append("verify")
        return orig_verify(r, m, res)

    monkeypatch.setattr(bench.time, "perf_counter", fake_clock)
    monkeypatch.setattr(bench, "_run_routine", fake_run)
    monkeypatch.setattr(bench, "_peak_rss_kib", fake_rss)
    monkeypatch.setattr(bench, "_verify_output", spy_verify)

    rec = bench._run_timing_in_process(case, "integral_kernel", warmup=1, repeats=1)
    assert idx == 2
    assert checked_objs == [good_k] and checked_objs[0] is good_k
    # Warm-up runs before the first clock; RSS runs after timed call and before verify.
    assert events == ["run:1", "clock", "run:2", "clock", "rss", "verify"]
    assert rec["status"] == "completed"
    assert rec["warmup"] == 1 and rec["repeats"] == 1
    assert rec["median_s"] == pytest.approx(0.5)

    # Mutable matrix returned on call 1 and overwritten to valid on call 2 must still fail call 1.
    shared_mutable = sp.Matrix([[0], [2]])
    mut_calls = 0

    def mutating_run(r: str, m: sp.ImmutableMatrix, *, observer=None):
        nonlocal mut_calls
        mut_calls += 1
        if mut_calls == 2:
            shared_mutable[1, 0] = 1
        return shared_mutable

    monkeypatch.setattr(bench, "_run_routine", mutating_run)
    monkeypatch.setattr(bench, "_verify_output", orig_verify)
    rec_mut = bench._run_timing_in_process(case, "integral_kernel", warmup=0, repeats=2)
    assert rec_mut["status"] == "verification_failed"
    assert rec_mut["verified"] is False
    assert rec_mut["failed_repetitions"] == [1]
    assert rec_mut["median_s"] is None


def test_parent_cli_fails_when_first_timed_repetition_is_bad(tmp_path: Path) -> None:
    # Temporary worker wrapper that injects a bad first return and valid second return.
    repo_root = Path(__file__).resolve().parent.parent
    wrapper = tmp_path / "bad_first_worker.py"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        "import sympy as sp\n"
        "from experiments import integer_linalg_benchmarks as bench\n"
        "from simplicial_tensors.integer_linalg import column_hnf, smith_normal_form\n"
        "orig = bench._run_routine\n"
        "wrong_mat = sp.ImmutableMatrix([[0, 1]])\n"
        "calls = 0\n"
        "def patched(routine, matrix, *, observer=None):\n"
        "    global calls\n"
        "    calls += 1\n"
        "    if calls == 1:\n"
        "        if routine == 'column_hnf':\n"
        "            return column_hnf(wrong_mat)\n"
        "        if routine == 'smith_normal_form':\n"
        "            return smith_normal_form(wrong_mat)\n"
        "        return sp.ImmutableMatrix([[0], [2]])\n"
        "    return orig(routine, matrix, observer=observer)\n"
        "bench._run_routine = patched\n"
        "bench.main(sys.argv[2:])\n",
        encoding="utf-8",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)

    out_dir = tmp_path / "runs"
    for extra_args, check_file in (
        (["--no-write"], False),
        (["--output-dir", str(out_dir), "--tag", "badfirst"], True),
    ):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.integer_linalg_benchmarks",
                "--suite",
                "dense",
                "--seeds",
                "3",
                "--sizes",
                "1",
                "--routines",
                "column_hnf,smith_normal_form,integral_kernel",
                "--skip-growth",
                "--warmup",
                "0",
                "--repeats",
                "2",
                "--impl-python",
                str(wrapper),
                *extra_args,
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 1, proc.stderr
        if check_file:
            files = list(out_dir.glob("run_*_dense_badfirst.json"))
            assert len(files) == 1
            report = json.loads(files[0].read_text(encoding="utf-8"))
        else:
            report = json.loads(proc.stdout)
        assert report["overall_status"] == "failed"
        assert report["summary"]["failed"] == 3
        assert report["summary"]["completed"] == 0
        for rec in report["timings"]:
            assert rec["status"] == "verification_failed"
            assert rec["verified"] is False
            assert rec["verification_status"] == "failed"
            assert rec["failed_repetitions"] == [1]
            assert rec["verified_count"] == 1
            assert len(rec["wall_times_s"]) == 2
            assert rec["median_s"] is None


def test_minimal_completed_worker_rejected_for_growth_timing_and_probe(
    tmp_path: Path,
) -> None:
    fake = tmp_path / "minimal_completed.sh"
    fake.write_text('#!/bin/sh\ncat >/dev/null\necho \'{"status":"completed"}\'\n', encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)

    # Dense growth + timing must both fail with worker_reply_validation.
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.integer_linalg_benchmarks",
            "--suite",
            "dense",
            "--sizes",
            "1",
            "--seeds",
            "3",
            "--routines",
            "integral_kernel",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--impl-python",
            str(fake),
            "--no-write",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 1
    rep = json.loads(proc.stdout)
    assert rep["overall_status"] == "failed"
    assert rep["summary"] == {"total_records": 2, "completed": 0, "censored": 0, "failed": 2}
    for rec in rep["growth"] + rep["timings"]:
        assert rec["status"] == "worker_error"
        assert rec["error_stage"] == "worker_reply_validation"
        assert rec["case"] == "dense_s3_n1"
        assert rec["family"] == "dense"
        assert rec["routine"] == "integral_kernel"
        assert rec["shape"] == [1, 1]
        assert rec["verified"] is None
        assert rec["verification_status"] == "unknown"
        assert rec["observer_comparison_status"] == "unknown"

    # Probe mode must also reject the minimal completed reply.
    probe_rec = bench.run_bounded_probe_subprocess(
        3, 1, impl_python=str(fake), timeout_s=10.0
    )
    assert probe_rec["status"] == "worker_error"
    assert probe_rec["error_stage"] == "worker_reply_validation"
    assert probe_rec["verified"] is None
    assert probe_rec["verification_status"] == "unknown"


def test_validate_worker_record_rejects_swapped_contradictory_missing_and_spurious_skip() -> None:
    case = bench.BenchmarkCase(
        name="dense_s3_n2",
        family="dense",
        shape=(2, 2),
        rows=bench.dense_matrix(3, 2),
        generator={"kind": "numpy_default_rng", "seed": 3, "size": [2, 2]},
    )
    valid_growth = bench.measure_growth(case, "integral_kernel", check_observer_invariance=True)
    assert (
        bench._validate_worker_record(
            valid_growth,
            mode="growth",
            case=case,
            routine="integral_kernel",
            expected_impl_rev=None,
            check_observer_invariance=True,
        )
        is None
    )

    # Swapped digest, rank/nullity inconsistency, contradictory flags, spurious observer skip.
    bad_digest = {**valid_growth, "digest": "0" * 64}
    assert bench._validate_worker_record(
        bad_digest, mode="growth", case=case, routine="integral_kernel",
        expected_impl_rev=None, check_observer_invariance=True
    ) is not None

    bad_nullity = {**valid_growth, "nullity": 99}
    assert bench._validate_worker_record(
        bad_nullity, mode="growth", case=case, routine="integral_kernel",
        expected_impl_rev=None, check_observer_invariance=True
    ) is not None

    contradictory = {**valid_growth, "verified": False, "verification_status": "passed"}
    assert bench._validate_worker_record(
        contradictory, mode="growth", case=case, routine="integral_kernel",
        expected_impl_rev=None, check_observer_invariance=True
    ) is not None

    spurious_skip = {
        **valid_growth,
        "observer_invariant": None,
        "observer_comparison_status": "skipped",
    }
    assert bench._validate_worker_record(
        spurious_skip, mode="growth", case=case, routine="integral_kernel",
        expected_impl_rev=None, check_observer_invariance=True
    ) is not None

    # Documented skip on probe without --probe-check-observer is allowed; with it is rejected.
    probe_rec = bench.measure_growth(case, "column_hnf", max_bits=32768, check_observer_invariance=False)
    probe_rec["peak_rss_kib"] = 1024
    probe_rec["peak_rss_mib"] = 1.0
    probe_rec["rss_scope"] = bench.EXPECTED_PROBE_RSS_SCOPE
    probe_rec["limits_applied"] = {
        "max_bits_applied": True,
        "mem_limit_applied": True,
        "mem_limit_note": "ok",
    }
    assert bench._validate_worker_record(
        probe_rec, mode="probe", case=case, routine="column_hnf",
        expected_impl_rev=None, check_observer_invariance=False, max_bits=32768
    ) is None
    assert bench._validate_worker_record(
        probe_rec, mode="probe", case=case, routine="column_hnf",
        expected_impl_rev=None, check_observer_invariance=True, max_bits=32768
    ) is not None

    # Timing: missing repetition, negative/NaN sample, bad median, non-None median on failure.
    valid_timing = bench._run_timing_in_process(case, "integral_kernel", warmup=0, repeats=2)
    assert bench._validate_worker_record(
        valid_timing, mode="timing", case=case, routine="integral_kernel",
        expected_impl_rev=None, warmup=0, repeats=2
    ) is None
    missing_rep = {**valid_timing, "wall_times_s": valid_timing["wall_times_s"][:1]}
    assert bench._validate_worker_record(
        missing_rep, mode="timing", case=case, routine="integral_kernel",
        expected_impl_rev=None, warmup=0, repeats=2
    ) is not None
    neg_time = {**valid_timing, "wall_times_s": [-0.01, 0.02]}
    assert bench._validate_worker_record(
        neg_time, mode="timing", case=case, routine="integral_kernel",
        expected_impl_rev=None, warmup=0, repeats=2
    ) is not None
    bad_med = {**valid_timing, "median_s": 999.0}
    assert bench._validate_worker_record(
        bad_med, mode="timing", case=case, routine="integral_kernel",
        expected_impl_rev=None, warmup=0, repeats=2
    ) is not None
    failed_with_med = {
        **valid_timing,
        "status": "verification_failed",
        "verified": False,
        "verification_status": "failed",
        "repetition_verifications": [
            {"repetition": 1, "verified": False, "verification_status": "failed"},
            {"repetition": 2, "verified": True, "verification_status": "passed"},
        ],
        "failed_repetitions": [1],
        "verified_count": 1,
        "median_s": 0.01,
    }
    assert bench._validate_worker_record(
        failed_with_med, mode="timing", case=case, routine="integral_kernel",
        expected_impl_rev=None, warmup=0, repeats=2
    ) is not None


def test_worker_error_diagnostics_and_sibling_preservation(tmp_path: Path) -> None:
    scripts: dict[str, tuple[str, str, str]] = {}

    def make_script(name: str, body: str) -> str:
        path = tmp_path / name
        path.write_text("#!/bin/sh\ncat >/dev/null\n" + body + "\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return str(path)

    scripts["nonexistent"] = (str(tmp_path / "no_such_python"), "worker_launch", "skipped")
    scripts["nonzero"] = (make_script("exit7.sh", "echo 'boom' >&2\nexit 7"), "worker_execution", "skipped")
    scripts["empty"] = (make_script("empty.sh", "exit 0"), "worker_reply_parse", "unknown")
    scripts["invalid_json"] = (make_script("badjson.sh", "echo '{not json'"), "worker_reply_parse", "unknown")
    scripts["non_object"] = (make_script("array.sh", "echo '[1, 2, 3]'"), "worker_reply_parse", "unknown")

    out_dir = tmp_path / "diag_runs"
    for label, (exe, expected_stage, expected_ver_status) in scripts.items():
        for use_file in (False, True):
            extra = (
                ["--output-dir", str(out_dir), "--tag", label]
                if use_file
                else ["--no-write"]
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experiments.integer_linalg_benchmarks",
                    "--suite",
                    "dense",
                    "--seeds",
                    "3",
                    "--sizes",
                    "1",
                    "--routines",
                    "integral_kernel",
                    "--skip-growth",
                    "--warmup",
                    "0",
                    "--repeats",
                    "1",
                    "--impl-python",
                    exe,
                    *extra,
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert proc.returncode == 1, (label, proc.stderr)
            if use_file:
                files = list(out_dir.glob(f"run_*_dense_{label}.json"))
                assert len(files) == 1
                report = json.loads(files[0].read_text(encoding="utf-8"))
            else:
                report = json.loads(proc.stdout)
            assert report["overall_status"] == "failed"
            assert report["summary"]["failed"] == 1
            rec = report["timings"][0]
            assert rec["status"] == "worker_error"
            assert rec["error_stage"] == expected_stage
            assert rec["error"]
            assert rec["case"] == "dense_s3_n1"
            assert rec["family"] == "dense"
            assert rec["routine"] == "integral_kernel"
            assert rec["shape"] == [1, 1]
            assert rec["verified"] is None
            assert rec["verification_status"] == expected_ver_status
            assert rec["verification_status"] != "failed"

    # Keep valid sibling records when one routine fails inside a multi-routine run.
    repo_root = Path(__file__).resolve().parent.parent
    partial_worker = tmp_path / "partial_worker.py"
    partial_worker.write_text(
        f"#!{sys.executable}\n"
        "import io, json, sys\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        "raw = sys.stdin.read()\n"
        "payload = json.loads(raw)\n"
        "if payload['routine'] == 'column_hnf':\n"
        "    sys.stderr.write('simulated worker crash on column_hnf\\n')\n"
        "    raise SystemExit(3)\n"
        "sys.stdin = io.StringIO(raw)\n"
        "from experiments import integer_linalg_benchmarks as bench\n"
        "bench.main(sys.argv[2:])\n",
        encoding="utf-8",
    )
    partial_worker.chmod(partial_worker.stat().st_mode | stat.S_IXUSR)
    proc_sib = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.integer_linalg_benchmarks",
            "--suite",
            "dense",
            "--seeds",
            "3",
            "--sizes",
            "1",
            "--routines",
            "column_hnf,integral_kernel",
            "--skip-growth",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--impl-python",
            str(partial_worker),
            "--no-write",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_sib.returncode == 1
    sib_rep = json.loads(proc_sib.stdout)
    assert sib_rep["overall_status"] == "failed"
    assert sib_rep["summary"] == {"total_records": 2, "completed": 1, "censored": 0, "failed": 1}
    by_routine = {r["routine"]: r for r in sib_rep["timings"]}
    assert by_routine["column_hnf"]["status"] == "worker_error"
    assert by_routine["column_hnf"]["verification_status"] == "skipped"
    assert by_routine["integral_kernel"]["status"] == "completed"
    assert by_routine["integral_kernel"]["verified"] is True


def test_enclosing_checkout_ignored_module_and_source_identity_binding(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "enclosing_repo"
    repo.mkdir()
    (repo / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    tracked = repo / "src" / "simplicial_tensors" / "integer_linalg.py"
    tracked.parent.mkdir(parents=True)
    tracked.write_text("# tracked control implementation\n", encoding="utf-8")

    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", ".gitignore", "src/simplicial_tensors/integer_linalg.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial tracked module"], cwd=repo, check=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()

    # Place a DIFFERENT module under ignored .venv/ while git status stays completely clean.
    ignored_mod = (
        repo
        / ".venv"
        / "lib"
        / "python3.13"
        / "site-packages"
        / "simplicial_tensors"
        / "integer_linalg.py"
    )
    ignored_mod.parent.mkdir(parents=True)
    ignored_mod.write_text("# different wheel implementation\n", encoding="utf-8")
    clean_status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert clean_status == ""

    # 1. Ignored module must NEVER inherit the enclosing checkout's SHA and must fail --expected-impl-rev.
    ignored_info = bench._git_info_for_file(ignored_mod)
    assert ignored_info["git_revision"] == "unknown"
    assert ignored_info["git_dirty"] is None
    assert ignored_info["git_tracked"] is False
    assert ignored_info["git_blob_matches_head"] is False
    assert ignored_info["source_identity_status"] == "unverified_untracked_or_ignored_module"

    prov_ignored = bench._provenance_metadata(impl_path=ignored_mod)
    assert prov_ignored["impl_git_revision"] == "unknown"
    assert prov_ignored["driver_git_revision"] != "unknown"
    # Allowed when no expected revision is requested (wheel / unverified mode).
    bench._check_expected_impl_rev(prov_ignored, None)
    with pytest.raises(bench.RevisionMismatchError):
        bench._check_expected_impl_rev(prov_ignored, sha)

    # 2. Standalone non-Git wheel module reports honest unverified source identity.
    standalone_mod = tmp_path / "standalone_site" / "simplicial_tensors" / "integer_linalg.py"
    standalone_mod.parent.mkdir(parents=True)
    standalone_mod.write_text("# standalone wheel\n", encoding="utf-8")
    standalone_info = bench._git_info_for_file(standalone_mod)
    assert standalone_info["git_revision"] == "unknown"
    assert standalone_info["git_tracked"] is False
    assert standalone_info["source_identity_status"] == "unverified_non_git_module"
    prov_standalone = bench._provenance_metadata(impl_path=standalone_mod)
    bench._check_expected_impl_rev(prov_standalone, None)
    with pytest.raises(bench.RevisionMismatchError):
        bench._check_expected_impl_rev(prov_standalone, sha)

    # 3. Clean tracked positive control passes (even with a different driver commit!).
    prov_tracked = bench._provenance_metadata(impl_path=tracked)
    assert prov_tracked["impl_git_revision"] == sha
    assert prov_tracked["impl_git_dirty"] is False
    assert prov_tracked["impl_git_tracked"] is True
    assert prov_tracked["impl_git_relpath"] == bench.EXPECTED_IMPL_RELPATH
    assert prov_tracked["impl_blob_matches_head"] is True
    assert prov_tracked["impl_source_identity_status"] == "verified_tracked_git_blob"
    assert prov_tracked["driver_git_revision"] != sha
    bench._check_expected_impl_rev(prov_tracked, sha)
    bench._check_expected_impl_rev(prov_tracked, sha[:12])

    # 4. Missing revision fails against clean tracked module.
    with pytest.raises(bench.RevisionMismatchError):
        bench._check_expected_impl_rev(prov_tracked, "0000000000000000000000000000000000000000")

    # 5. Changed tracked module fails even when HEAD equals the requested SHA.
    tracked.write_text("# modified on disk\n", encoding="utf-8")
    prov_modified = bench._provenance_metadata(impl_path=tracked)
    assert prov_modified["impl_git_revision"] == sha
    assert prov_modified["impl_git_dirty"] is True
    assert prov_modified["impl_blob_matches_head"] is False
    assert prov_modified["impl_source_identity_status"] == "modified_tracked_git_file"
    with pytest.raises(bench.RevisionMismatchError):
        bench._check_expected_impl_rev(prov_modified, sha)


def test_zero_size_and_seed_zero_and_timeout_parameter_reporting() -> None:
    # Seed 0 and size 0 are valid for dense and probe suites; zero stays distinct from 'unknown'.
    proc_dense = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.integer_linalg_benchmarks",
            "--suite",
            "dense",
            "--seeds",
            "0",
            "--sizes",
            "0",
            "--routines",
            "column_hnf,integral_kernel",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--timeout",
            "15",
            "--no-write",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_dense.returncode == 0, proc_dense.stderr
    rep_d = json.loads(proc_dense.stdout)
    assert rep_d["overall_status"] == "passed"
    assert rep_d["parameters"]["probe_timeout_s"] == 15.0
    assert rep_d["parameters"]["worker_timeout_s"] == 120.0
    assert rep_d["parameters"]["regular_routines"] == ["column_hnf", "integral_kernel"]
    assert rep_d["parameters"]["probe_routine"] is None
    for rec in rep_d["growth"] + rep_d["timings"]:
        assert rec["status"] == "completed"
        assert rec["rank"] == 0 and rec["nullity"] == 0

    proc_probe = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.integer_linalg_benchmarks",
            "--suite",
            "probe",
            "--probe-seed",
            "0",
            "--probe-sizes",
            "0",
            "--timeout",
            "15",
            "--no-write",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_probe.returncode == 0, proc_probe.stderr
    rep_p = json.loads(proc_probe.stdout)
    assert rep_p["overall_status"] == "passed"
    assert rep_p["parameters"]["routines"] == ["column_hnf"]
    assert rep_p["parameters"]["regular_routines"] == []
    assert rep_p["parameters"]["probe_routine"] == "column_hnf"
    assert rep_p["parameters"]["probe_timeout_s"] == 15.0
    assert rep_p["parameters"]["worker_timeout_s"] == 120.0
    assert rep_p["probes"][0]["rank"] == 0 and rep_p["probes"][0]["nullity"] == 0

    with pytest.raises(ValueError, match="column_hnf"):
        bench.run_bounded_probe_subprocess(0, 1, routine="smith_normal_form")


def test_bit_stop_init_vs_later_and_mem_limit_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Step-0 initialization bit stop: dense_matrix(20261219, 4) has entries in [-5, 5] (3 bits).
    rec_init = bench.run_bounded_probe_subprocess(
        20261219, 4, max_bits=2, timeout_s=20.0, mem_mb=1024
    )
    assert rec_init["status"] == "censored_bits"
    assert rec_init["censored_at_init"] is True
    assert rec_init["exceeded_phase"] == "initialization"
    assert rec_init["censoring_reason"] == "max_bits_exceeded_at_init"
    assert rec_init["exceeded_at_step"] == 0
    assert rec_init["last_completed_step"] == 0
    assert rec_init["completed_operations"] == 0
    assert rec_init["op_counts"]["total_ops"] == 0
    assert rec_init["observed_lower_bound_bits"] > 2
    assert rec_init["rank"] == "unknown" and rec_init["nullity"] == "unknown"

    # Simulated RLIMIT_AS installation failure is reported honestly as False with note.
    def fail_setrlimit(res_id: int, limits: tuple[int, int]) -> None:
        raise OSError("simulated setrlimit failure")

    monkeypatch.setattr(bench.resource, "setrlimit", fail_setrlimit)
    applied, note = bench._apply_mem_limit(1024)
    assert applied is False
    assert "Failed to apply RLIMIT_AS" in note


def test_probe_pre_reply_timeout_and_mixed_censoring_vs_failure(tmp_path: Path) -> None:
    # Deterministic pre-reply timeout: parent timeout applied, worker controls 'unknown'.
    sleeper = tmp_path / "sleep_worker.sh"
    sleeper.write_text("#!/bin/sh\ncat >/dev/null\nsleep 5\n", encoding="utf-8")
    sleeper.chmod(sleeper.stat().st_mode | stat.S_IXUSR)

    proc_to = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.integer_linalg_benchmarks",
            "--suite",
            "probe",
            "--probe-sizes",
            "1",
            "--timeout",
            "0.2",
            "--impl-python",
            str(sleeper),
            "--no-write",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_to.returncode == 0, proc_to.stderr
    rep_to = json.loads(proc_to.stdout)
    assert rep_to["overall_status"] == "completed_with_censoring"
    assert rep_to["summary"] == {"total_records": 1, "completed": 0, "censored": 1, "failed": 0}
    prec = rep_to["probes"][0]
    assert prec["status"] == "censored_timeout"
    assert prec["censoring_reason"] == "timeout_exceeded"
    assert prec["limits_applied"]["timeout_s_applied"] is True
    assert prec["limits_applied"]["max_bits_applied"] == "unknown"
    assert prec["limits_applied"]["mem_limit_applied"] == "unknown"
    assert prec["rank"] == "unknown"
    assert prec["nullity"] == "unknown"
    assert prec["completed_operations"] == "unknown"
    assert prec["last_completed_step"] == "unknown"
    assert prec["verified"] is None
    assert prec["verification_status"] == "skipped"

    # Intentional censoring alongside a completed probe exits 0 with completed_with_censoring.
    proc_cen = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.integer_linalg_benchmarks",
            "--suite",
            "probe",
            "--probe-seed",
            "20261219",
            "--probe-sizes",
            "1,12",
            "--max-bits",
            "10",
            "--timeout",
            "20",
            "--no-write",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_cen.returncode == 0, proc_cen.stderr
    rep_cen = json.loads(proc_cen.stdout)
    assert rep_cen["overall_status"] == "completed_with_censoring"
    assert rep_cen["summary"] == {"total_records": 2, "completed": 1, "censored": 1, "failed": 0}

    # Mixed report: failure dominates censoring in both stdout (--no-write) and saved report.
    repo_root = Path(__file__).resolve().parent.parent
    mixed_worker = tmp_path / "mixed_probe_worker.py"
    mixed_worker.write_text(
        f"#!{sys.executable}\n"
        "import io, json, sys\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        "raw = sys.stdin.read()\n"
        "payload = json.loads(raw)\n"
        "if payload['name'] == 'probe_s20261219_n1':\n"
        "    sys.stderr.write('forced failure on n1\\n')\n"
        "    raise SystemExit(2)\n"
        "sys.stdin = io.StringIO(raw)\n"
        "from experiments import integer_linalg_benchmarks as bench\n"
        "bench.main(sys.argv[2:])\n",
        encoding="utf-8",
    )
    mixed_worker.chmod(mixed_worker.stat().st_mode | stat.S_IXUSR)

    out_dir = tmp_path / "mixed_runs"
    for extra_args, use_file in (
        (["--no-write"], False),
        (["--output-dir", str(out_dir), "--tag", "mixed"], True),
    ):
        proc_mix = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.integer_linalg_benchmarks",
                "--suite",
                "probe",
                "--probe-seed",
                "20261219",
                "--probe-sizes",
                "1,12",
                "--max-bits",
                "10",
                "--timeout",
                "20",
                "--impl-python",
                str(mixed_worker),
                *extra_args,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc_mix.returncode == 1
        if use_file:
            files = list(out_dir.glob("run_*_probe_mixed.json"))
            assert len(files) == 1
            rep_mix = json.loads(files[0].read_text(encoding="utf-8"))
        else:
            rep_mix = json.loads(proc_mix.stdout)
        assert rep_mix["overall_status"] == "failed"
        assert rep_mix["summary"] == {"total_records": 2, "completed": 0, "censored": 1, "failed": 1}
        by_case = {p["case"]: p for p in rep_mix["probes"]}
        assert by_case["probe_s20261219_n1"]["status"] == "worker_error"
        assert by_case["probe_s20261219_n1"]["verification_status"] == "skipped"
        assert by_case["probe_s20261219_n12"]["status"] == "censored_bits"


def _make_dense_s3_n1_records() -> tuple[bench.BenchmarkCase, dict, dict]:
    case = bench.build_dense_cases((3,), (1,))[0]
    assert case.name == "dense_s3_n1" and case.rows == [[3]]
    growth = bench.measure_growth(
        case, "integral_kernel", check_observer_invariance=True
    )
    timing = bench._run_timing_in_process(
        case, "integral_kernel", warmup=0, repeats=1
    )
    return case, growth, timing


@pytest.mark.parametrize(
    ("label", "mutator"),
    [
        ("status_list", lambda d: d.__setitem__("status", [])),
        ("status_dict", lambda d: d.__setitem__("status", {})),
        ("peaks_right_neg", lambda d: d["peaks"].__setitem__("right", -1)),
        ("finals_kernel_neg", lambda d: d["finals"].__setitem__("kernel", -1)),
        ("shape_bool", lambda d: d.__setitem__("shape", [True, 1])),
        ("shape_float", lambda d: d.__setitem__("shape", [1.0, 1])),
        ("input_id_shape_bool", lambda d: d["input_id"].__setitem__("shape", [True, 1])),
        ("input_id_shape_float", lambda d: d["input_id"].__setitem__("shape", [1.0, 1])),
        ("peaks_working_bool", lambda d: d["peaks"].__setitem__("working", True)),
        ("peaks_right_str", lambda d: d["peaks"].__setitem__("right", "bad")),
        (
            "peaks_right_inv_unknown_when_observable",
            lambda d: d["peaks"].__setitem__("right_inverse", "unknown"),
        ),
        (
            "peaks_right_inv_zero_when_unobservable",
            lambda d: (
                d.__setitem__("inverse_peak_observable", False),
                d["peaks"].__setitem__("right_inverse", 0),
            ),
        ),
        (
            "finals_right_transform_int_on_kernel",
            lambda d: d["finals"].__setitem__("right_transform", 0),
        ),
        (
            "finals_kernel_nonzero_when_nullity_zero",
            lambda d: (
                d["finals"].__setitem__("form", 1),
                d["finals"].__setitem__("kernel", 1),
            ),
        ),
        (
            "provenance_dirty_int",
            lambda d: d["provenance"].__setitem__("driver_git_dirty", 1),
        ),
    ],
)
def test_validate_growth_rejects_single_field_mutations(
    label: str, mutator
) -> None:
    case, valid_growth, _ = _make_dense_s3_n1_records()
    assert (
        bench._validate_worker_record(
            valid_growth,
            mode="growth",
            case=case,
            routine="integral_kernel",
            expected_impl_rev=None,
            check_observer_invariance=True,
        )
        is None
    )
    mutated = copy.deepcopy(valid_growth)
    mutator(mutated)
    err = bench._validate_worker_record(
        mutated,
        mode="growth",
        case=case,
        routine="integral_kernel",
        expected_impl_rev=None,
        check_observer_invariance=True,
    )
    assert err is not None, label
    assert bench._record_failed({"status": []}) is True
    assert bench._record_failed({"status": {}}) is True


@pytest.mark.parametrize(
    ("label", "mutator"),
    [
        ("status_list", lambda d: d.__setitem__("status", [])),
        ("wall_times_huge_int", lambda d: d.__setitem__("wall_times_s", [10**400])),
        ("wall_times_nonnumeric", lambda d: d.__setitem__("wall_times_s", ["0.1"])),
        ("wall_times_bool", lambda d: d.__setitem__("wall_times_s", [True])),
        ("wall_times_inf", lambda d: d.__setitem__("wall_times_s", [float("inf")])),
        ("retained_false", lambda d: d.__setitem__("retained_results_during_rss_sample", False)),
        ("rss_scope_wrong", lambda d: d.__setitem__("rss_scope", "after_verification")),
        ("timing_scope_includes_import", lambda d: d["timing_scope"].__setitem__("includes_import", True)),
        ("timing_scope_includes_generator", lambda d: d["timing_scope"].__setitem__("includes_generator", True)),
        ("timing_scope_includes_assembly", lambda d: d["timing_scope"].__setitem__("includes_input_assembly", True)),
        ("timing_scope_excludes_validation", lambda d: d["timing_scope"].__setitem__("includes_input_validation", False)),
        ("timing_scope_includes_warmup", lambda d: d["timing_scope"].__setitem__("includes_warmup", True)),
        ("timing_scope_includes_verification", lambda d: d["timing_scope"].__setitem__("includes_verification", True)),
        ("timing_scope_includes_observer", lambda d: d["timing_scope"].__setitem__("includes_observer_comparison", True)),
        ("timing_scope_instrumented", lambda d: d["timing_scope"].__setitem__("instrumented", True)),
        ("peak_rss_mib_zero", lambda d: d.__setitem__("peak_rss_mib", 0)),
        ("peak_rss_mib_off", lambda d: d.__setitem__("peak_rss_mib", round(d["peak_rss_kib"] / 1024.0, 3) + 0.01)),
        ("peak_rss_kib_bool", lambda d: d.__setitem__("peak_rss_kib", True)),
        ("peak_rss_kib_overflow", lambda d: d.__setitem__("peak_rss_kib", 10**400)),
        ("rep_index_bool", lambda d: d["repetition_verifications"][0].__setitem__("repetition", True)),
        ("rep_index_float", lambda d: d["repetition_verifications"][0].__setitem__("repetition", 1.0)),
        (
            "failed_reps_bool",
            lambda d: (
                d.__setitem__("status", "verification_failed"),
                d.__setitem__("verified", False),
                d.__setitem__("verification_status", "failed"),
                d.__setitem__("median_s", None),
                d.__setitem__("verified_count", 0),
                d["repetition_verifications"][0].__setitem__("verified", False),
                d["repetition_verifications"][0].__setitem__("verification_status", "failed"),
                d.__setitem__("failed_repetitions", [True]),
            ),
        ),
    ],
)
def test_validate_timing_rejects_single_field_mutations(
    label: str, mutator
) -> None:
    case, _, valid_timing = _make_dense_s3_n1_records()
    assert (
        bench._validate_worker_record(
            valid_timing,
            mode="timing",
            case=case,
            routine="integral_kernel",
            expected_impl_rev=None,
            warmup=0,
            repeats=1,
        )
        is None
    )
    mutated = copy.deepcopy(valid_timing)
    mutator(mutated)
    err = bench._validate_worker_record(
        mutated,
        mode="timing",
        case=case,
        routine="integral_kernel",
        expected_impl_rev=None,
        warmup=0,
        repeats=1,
    )
    assert err is not None, label


def test_validate_accepts_control_smith_kernel_and_rejects_bad_bit_stop_peaks() -> None:
    case, valid_growth, _ = _make_dense_s3_n1_records()
    # Simulate control (Smith-based) integral_kernel record with unobservable inverse peaks.
    ctrl_rec = copy.deepcopy(valid_growth)
    ctrl_rec["inverse_peak_observable"] = False
    ctrl_rec["peaks"] = {
        "working": 2,
        "left": 1,
        "right": 1,
        "left_inverse": "unknown",
        "right_inverse": "unknown",
    }
    ctrl_rec["finals"] = {
        "form": 0,
        "kernel": 0,
        "left_transform": "unknown",
        "right_transform": "unknown",
        "left_inverse": "unknown",
        "right_inverse": "unknown",
    }
    assert (
        bench._validate_worker_record(
            ctrl_rec,
            mode="growth",
            case=case,
            routine="integral_kernel",
            expected_impl_rev=None,
            check_observer_invariance=True,
        )
        is None
    )

    # Bit-stop peak validation on genuine init and operation stops.
    case_init = bench.build_dense_cases((20261219,), (4,))[0]
    bit_stop = bench.measure_growth(
        case_init, "column_hnf", max_bits=2, check_observer_invariance=False
    )
    assert bit_stop["status"] == "censored_bits" and bit_stop["censored_at_init"] is True
    assert (
        bench._validate_worker_record(
            bit_stop,
            mode="growth",
            case=case_init,
            routine="column_hnf",
            expected_impl_rev=None,
            check_observer_invariance=False,
            max_bits=2,
        )
        is None
    )
    for bad_mut in (
        lambda d: d["peaks"].__setitem__("working", -1),
        lambda d: d["peaks"].__setitem__("working", d["observed_lower_bound_bits"] + 1),
        lambda d: d["peaks"].__setitem__("right", -1),
        lambda d: d.__setitem__("finals", {"form": 0}),
    ):
        m = copy.deepcopy(bit_stop)
        bad_mut(m)
        assert (
            bench._validate_worker_record(
                m,
                mode="growth",
                case=case_init,
                routine="column_hnf",
                expected_impl_rev=None,
                check_observer_invariance=False,
                max_bits=2,
            )
            is not None
        )


def test_cli_rejects_review_mutations_invalid_bytes_and_preserves_surrounding_siblings(
    tmp_path: Path,
) -> None:
    case, valid_growth, valid_timing = _make_dense_s3_n1_records()
    cli_mutations = [
        ("growth", "status_list", "worker_reply_validation", lambda d: d.__setitem__("status", [])),
        ("timing", "wall_times_10_400", "worker_reply_validation", lambda d: d.__setitem__("wall_times_s", [10**400])),
        ("growth", "peaks_right_neg", "worker_reply_validation", lambda d: d["peaks"].__setitem__("right", -1)),
        ("growth", "finals_kernel_neg", "worker_reply_validation", lambda d: d["finals"].__setitem__("kernel", -1)),
        ("timing", "retained_false", "worker_reply_validation", lambda d: d.__setitem__("retained_results_during_rss_sample", False)),
        ("timing", "includes_ver_true", "worker_reply_validation", lambda d: d["timing_scope"].__setitem__("includes_verification", True)),
        ("timing", "peak_rss_mib_zero", "worker_reply_validation", lambda d: d.__setitem__("peak_rss_mib", 0)),
        ("timing", "rep_bool", "worker_reply_validation", lambda d: d["repetition_verifications"][0].__setitem__("repetition", True)),
        ("timing", "nonnumeric_time", "worker_reply_validation", lambda d: d.__setitem__("wall_times_s", ["oops"])),
    ]
    for mode, label, expected_stage, mut in cli_mutations:
        rec = copy.deepcopy(valid_growth if mode == "growth" else valid_timing)
        mut(rec)
        payload_file = tmp_path / f"{label}.json"
        payload_file.write_text(json.dumps(rec), encoding="utf-8")
        worker = tmp_path / f"w_{label}.sh"
        worker.write_text(f"#!/bin/sh\ncat >/dev/null\ncat '{payload_file}'\n", encoding="utf-8")
        worker.chmod(worker.stat().st_mode | stat.S_IXUSR)
        skip_flag = "--skip-timing" if mode == "growth" else "--skip-growth"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.integer_linalg_benchmarks",
                "--suite",
                "dense",
                "--sizes",
                "1",
                "--seeds",
                "3",
                "--routines",
                "integral_kernel",
                "--warmup",
                "0",
                "--repeats",
                "1",
                skip_flag,
                "--impl-python",
                str(worker),
                "--no-write",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 1, (label, proc.stderr)
        report = json.loads(proc.stdout)
        assert report["overall_status"] == "failed", label
        assert report["summary"] == {"total_records": 1, "completed": 0, "censored": 0, "failed": 1}
        target_rec = report["growth"][0] if mode == "growth" else report["timings"][0]
        assert target_rec["status"] == "worker_error"
        assert target_rec["error_stage"] == expected_stage
        assert target_rec["verified"] is None
        assert target_rec["verification_status"] == "unknown"
        assert target_rec["observer_comparison_status"] == "unknown"
        assert target_rec["digest"] == case.digest

    # Invalid UTF-8 bytes and malformed JSON from worker must return diagnostic JSON (no crash).
    for label, py_body in (
        ("bad_utf8", "sys.stdout.buffer.write(b'\\xff\\xfe')"),
        ("bad_json", "sys.stdout.write('{malformed')"),
    ):
        worker = tmp_path / f"w_{label}.py"
        worker.write_text(
            f"#!{sys.executable}\nimport sys\nsys.stdin.buffer.read()\n{py_body}\n",
            encoding="utf-8",
        )
        worker.chmod(worker.stat().st_mode | stat.S_IXUSR)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.integer_linalg_benchmarks",
                "--suite",
                "dense",
                "--sizes",
                "1",
                "--seeds",
                "3",
                "--routines",
                "integral_kernel",
                "--warmup",
                "0",
                "--repeats",
                "1",
                "--skip-growth",
                "--impl-python",
                str(worker),
                "--no-write",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 1, (label, proc.stderr)
        rep = json.loads(proc.stdout)
        assert rep["overall_status"] == "failed"
        rec = rep["timings"][0]
        assert rec["status"] == "worker_error"
        assert rec["error_stage"] == "worker_reply_parse"
        assert rec["verified"] is None
        assert rec["verification_status"] == "unknown"

    # Malformed probe reply (peak_rss_mib=0) rejected cleanly via CLI.
    probe_bad = bench.run_bounded_probe_subprocess(3, 1, timeout_s=20.0)
    assert probe_bad["status"] == "completed"
    probe_bad["peak_rss_mib"] = 0
    probe_file = tmp_path / "probe_bad.json"
    probe_file.write_text(json.dumps(probe_bad), encoding="utf-8")
    probe_worker = tmp_path / "w_probe_bad.sh"
    probe_worker.write_text(f"#!/bin/sh\ncat >/dev/null\ncat '{probe_file}'\n", encoding="utf-8")
    probe_worker.chmod(probe_worker.stat().st_mode | stat.S_IXUSR)
    p_probe = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.integer_linalg_benchmarks",
            "--suite",
            "probe",
            "--probe-seed",
            "3",
            "--probe-sizes",
            "1",
            "--impl-python",
            str(probe_worker),
            "--no-write",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_probe.returncode == 1
    p_rep = json.loads(p_probe.stdout)
    assert p_rep["overall_status"] == "failed"
    assert p_rep["probes"][0]["status"] == "worker_error"
    assert p_rep["probes"][0]["error_stage"] == "worker_reply_validation"

    # Preserve valid siblings both BEFORE (column_hnf) and AFTER (integral_kernel) a bad middle worker (smith_normal_form).
    repo_root = Path(__file__).resolve().parent.parent
    middle_bad_worker = tmp_path / "middle_bad_worker.py"
    middle_bad_worker.write_text(
        f"#!{sys.executable}\n"
        "import io, json, sys\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        "raw = sys.stdin.read()\n"
        "payload = json.loads(raw)\n"
        "if payload['routine'] == 'smith_normal_form':\n"
        "    if '--_worker-growth' in sys.argv:\n"
        "        print(json.dumps({'status': []}))\n"
        "    else:\n"
        "        print(json.dumps({'wall_times_s': [10**400]}))\n"
        "    raise SystemExit(0)\n"
        "sys.stdin = io.StringIO(raw)\n"
        "from experiments import integer_linalg_benchmarks as bench\n"
        "bench.main(sys.argv[2:])\n",
        encoding="utf-8",
    )
    middle_bad_worker.chmod(middle_bad_worker.stat().st_mode | stat.S_IXUSR)
    out_dir = tmp_path / "sibling_runs"
    for extra_args, use_file in (
        (["--no-write"], False),
        (["--output-dir", str(out_dir), "--tag", "midbad"], True),
    ):
        proc_sib = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.integer_linalg_benchmarks",
                "--suite",
                "dense",
                "--sizes",
                "1",
                "--seeds",
                "3",
                "--routines",
                "column_hnf,smith_normal_form,integral_kernel",
                "--warmup",
                "0",
                "--repeats",
                "1",
                "--impl-python",
                str(middle_bad_worker),
                *extra_args,
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc_sib.returncode == 1, proc_sib.stderr
        if use_file:
            files = list(out_dir.glob("run_*_dense_midbad.json"))
            assert len(files) == 1
            rep_sib = json.loads(files[0].read_text(encoding="utf-8"))
        else:
            rep_sib = json.loads(proc_sib.stdout)
        assert rep_sib["overall_status"] == "failed"
        assert rep_sib["summary"] == {
            "total_records": 6,
            "completed": 4,
            "censored": 0,
            "failed": 2,
        }
        for section in ("growth", "timings"):
            by_r = {r["routine"]: r for r in rep_sib[section]}
            assert by_r["column_hnf"]["status"] == "completed"
            assert by_r["column_hnf"]["verified"] is True
            assert by_r["smith_normal_form"]["status"] == "worker_error"
            assert by_r["smith_normal_form"]["error_stage"] == "worker_reply_validation"
            assert by_r["smith_normal_form"]["verified"] is None
            assert by_r["integral_kernel"]["status"] == "completed"
            assert by_r["integral_kernel"]["verified"] is True


def test_degree_one_incidence_case_shape_digest_and_kernel_in_both_suites() -> None:
    expected_rows = [[0, 1, -1], [0, 1, -1], [1, 0, -1]]
    expected_digest = "9d0c4c86bee4882698113f1d308f7c38303cc8650c850e339abe603c56b781b0"
    for suite_cases in (bench.build_smoke_cases(), bench.build_nullity_cases()):
        matches = [c for c in suite_cases if c.name == "integral_homology_inc_210_deg1"]
        assert len(matches) == 1
        case = matches[0]
        assert case.shape == (3, 3)
        assert case.rows == expected_rows
        assert case.digest == expected_digest
        K = integral_kernel(case.to_matrix_input())
        ok, rank = bench._verify_output("integral_kernel", case.to_matrix_input(), K)
        assert ok is True and rank == 2 and K.shape == (3, 1)
        assert K.tolist() in ([[1], [1], [1]], [[-1], [-1], [-1]])


@pytest.mark.parametrize(
    ("routine", "label", "mutator"),
    [
        ("integral_kernel", "peaks_working_0", lambda d: d["peaks"].__setitem__("working", 0)),
        ("integral_kernel", "peaks_working_1", lambda d: d["peaks"].__setitem__("working", 1)),
        ("integral_kernel", "peaks_right_0", lambda d: d["peaks"].__setitem__("right", 0)),
        ("integral_kernel", "peaks_right_inv_0", lambda d: d["peaks"].__setitem__("right_inverse", 0)),
        ("column_hnf", "finals_form_99", lambda d: d["finals"].__setitem__("form", 99)),
        ("column_hnf", "finals_form_0_rank_pos", lambda d: d["finals"].__setitem__("form", 0)),
        ("column_hnf", "finals_rt_99", lambda d: d["finals"].__setitem__("right_transform", 99)),
        ("column_hnf", "finals_rt_0_dim_pos", lambda d: d["finals"].__setitem__("right_transform", 0)),
        ("column_hnf", "finals_ri_99", lambda d: d["finals"].__setitem__("right_inverse", 99)),
        ("column_hnf", "finals_ri_0_dim_pos", lambda d: d["finals"].__setitem__("right_inverse", 0)),
        ("smith_normal_form", "finals_form_99", lambda d: d["finals"].__setitem__("form", 99)),
        ("smith_normal_form", "finals_lt_99", lambda d: d["finals"].__setitem__("left_transform", 99)),
        ("smith_normal_form", "finals_rt_99", lambda d: d["finals"].__setitem__("right_transform", 99)),
        ("smith_normal_form", "finals_li_99", lambda d: d["finals"].__setitem__("left_inverse", 99)),
        ("smith_normal_form", "finals_ri_99", lambda d: d["finals"].__setitem__("right_inverse", 99)),
        ("smith_normal_form", "peaks_left_0", lambda d: d["peaks"].__setitem__("left", 0)),
    ],
)
def test_validate_peak_and_final_dominance_rejects_contradictions(
    routine: str, label: str, mutator
) -> None:
    case = bench.build_dense_cases((3,), (1,))[0]
    valid = bench.measure_growth(case, routine, check_observer_invariance=True)
    assert (
        bench._validate_worker_record(
            valid,
            mode="growth",
            case=case,
            routine=routine,
            expected_impl_rev=None,
            check_observer_invariance=True,
        )
        is None
    )
    mutated = copy.deepcopy(valid)
    mutator(mutated)
    err = bench._validate_worker_record(
        mutated,
        mode="growth",
        case=case,
        routine=routine,
        expected_impl_rev=None,
        check_observer_invariance=True,
    )
    assert err is not None, (routine, label)


def test_validate_peak_dominance_edge_shapes_control_and_max_bits() -> None:
    smoke = {c.name: c for c in bench.build_smoke_cases()}
    # Zero 3x4, 0x3, 3x0, 0x0, tall full-column-rank 5x3, and positive-nullity wide 3x5.
    for name in (
        "zero_3x4",
        "empty_0x3",
        "empty_3x0",
        "zero_0x0",
        "tall_5x3_full",
        "wide_3x5_dep",
    ):
        case = smoke[name]
        for routine in bench.DEFAULT_ROUTINES:
            rec = bench.measure_growth(case, routine, check_observer_invariance=True)
            assert (
                bench._validate_worker_record(
                    rec,
                    mode="growth",
                    case=case,
                    routine=routine,
                    expected_impl_rev=None,
                    check_observer_invariance=True,
                )
                is None
            ), (name, routine)

    # Zero 3x4 and 0x3: working peak 0, kernel basis 1 bit <= right peak 1.
    for zname in ("zero_3x4", "empty_0x3"):
        zcase = smoke[zname]
        krec = bench.measure_growth(zcase, "integral_kernel", check_observer_invariance=True)
        assert krec["peaks"]["working"] == 0
        assert krec["peaks"]["right"] == 1
        assert krec["finals"]["kernel"] == 1

        # Zero input with nonzero working peak must fail.
        bad_work = copy.deepcopy(krec)
        bad_work["peaks"]["working"] = 1
        assert bench._validate_worker_record(
            bad_work, mode="growth", case=zcase, routine="integral_kernel",
            expected_impl_rev=None, check_observer_invariance=True,
        ) is not None

        # Positive nullity with zero kernel final or kernel > right peak must fail.
        bad_k0 = copy.deepcopy(krec)
        bad_k0["finals"]["form"] = 0
        bad_k0["finals"]["kernel"] = 0
        assert bench._validate_worker_record(
            bad_k0, mode="growth", case=zcase, routine="integral_kernel",
            expected_impl_rev=None, check_observer_invariance=True,
        ) is not None

        bad_k2 = copy.deepcopy(krec)
        bad_k2["finals"]["form"] = 2
        bad_k2["finals"]["kernel"] = 2
        assert bench._validate_worker_record(
            bad_k2, mode="growth", case=zcase, routine="integral_kernel",
            expected_impl_rev=None, check_observer_invariance=True,
        ) is not None

    # Dimension-0 transform peak must be 0, not positive.
    c3x0 = smoke["empty_3x0"]
    rec_3x0 = bench.measure_growth(c3x0, "column_hnf", check_observer_invariance=True)
    assert rec_3x0["peaks"]["right"] == 0 and rec_3x0["finals"]["right_transform"] == 0
    bad_3x0 = copy.deepcopy(rec_3x0)
    bad_3x0["peaks"]["right"] = 1
    assert bench._validate_worker_record(
        bad_3x0, mode="growth", case=c3x0, routine="column_hnf",
        expected_impl_rev=None, check_observer_invariance=True,
    ) is not None

    # Unobserved ("unknown") inverse peaks on historical control Smith are not compared against finals.
    case_3 = bench.build_dense_cases((3,), (1,))[0]
    sm_ctrl = bench.measure_growth(case_3, "smith_normal_form", check_observer_invariance=True)
    sm_ctrl["inverse_peak_observable"] = False
    sm_ctrl["peaks"]["left_inverse"] = "unknown"
    sm_ctrl["peaks"]["right_inverse"] = "unknown"
    assert bench._validate_worker_record(
        sm_ctrl, mode="growth", case=case_3, routine="smith_normal_form",
        expected_impl_rev=None, check_observer_invariance=True,
    ) is None

    # Completed record with peak > max_bits must be rejected.
    hnf_3 = bench.measure_growth(case_3, "column_hnf", max_bits=32768, check_observer_invariance=False)
    assert bench._validate_worker_record(
        hnf_3, mode="growth", case=case_3, routine="column_hnf",
        expected_impl_rev=None, check_observer_invariance=False, max_bits=1,
    ) is not None


def test_cli_peak_dominance_contradictions_siblings_and_probe(tmp_path: Path) -> None:
    case = bench.build_dense_cases((3,), (1,))[0]
    base_by_routine = {
        r: bench.measure_growth(case, r, check_observer_invariance=True)
        for r in bench.DEFAULT_ROUTINES
    }
    cli_cases = [
        ("integral_kernel", "work0", lambda d: d["peaks"].__setitem__("working", 0)),
        ("integral_kernel", "work1", lambda d: d["peaks"].__setitem__("working", 1)),
        ("integral_kernel", "right0", lambda d: d["peaks"].__setitem__("right", 0)),
        ("column_hnf", "form99", lambda d: d["finals"].__setitem__("form", 99)),
        ("column_hnf", "rt99", lambda d: d["finals"].__setitem__("right_transform", 99)),
        ("column_hnf", "ri99", lambda d: d["finals"].__setitem__("right_inverse", 99)),
        ("smith_normal_form", "form99", lambda d: d["finals"].__setitem__("form", 99)),
        ("smith_normal_form", "li99", lambda d: d["finals"].__setitem__("left_inverse", 99)),
    ]
    for routine, tag, mut in cli_cases:
        rec = copy.deepcopy(base_by_routine[routine])
        mut(rec)
        jf = tmp_path / f"{routine}_{tag}.json"
        jf.write_text(json.dumps(rec), encoding="utf-8")
        w = tmp_path / f"w_{routine}_{tag}.sh"
        w.write_text(f"#!/bin/sh\ncat >/dev/null\ncat '{jf}'\n", encoding="utf-8")
        w.chmod(w.stat().st_mode | stat.S_IXUSR)
        p = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.integer_linalg_benchmarks",
                "--suite",
                "dense",
                "--sizes",
                "1",
                "--seeds",
                "3",
                "--routines",
                routine,
                "--skip-timing",
                "--impl-python",
                str(w),
                "--no-write",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert p.returncode == 1, (routine, tag, p.stderr)
        rep = json.loads(p.stdout)
        assert rep["overall_status"] == "failed"
        assert rep["summary"] == {"total_records": 1, "completed": 0, "censored": 0, "failed": 1}
        g = rep["growth"][0]
        assert g["status"] == "worker_error"
        assert g["error_stage"] == "worker_reply_validation"
        assert g["verified"] is None
        assert g["verification_status"] == "unknown"
        assert g["observer_comparison_status"] == "unknown"

    # Mixed run preserving good siblings before and after a contradictory peak reply (both --no-write and saved).
    repo_root = Path(__file__).resolve().parent.parent
    bad_mid = tmp_path / "bad_peak_mid.py"
    bad_mid.write_text(
        f"#!{sys.executable}\n"
        "import io, json, sys\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        "raw = sys.stdin.read()\n"
        "payload = json.loads(raw)\n"
        "sys.stdin = io.StringIO(raw)\n"
        "from experiments import integer_linalg_benchmarks as bench\n"
        "if payload['routine'] == 'smith_normal_form':\n"
        "    case = bench.BenchmarkCase(payload['name'], payload['family'], tuple(payload['shape']), payload['rows'], payload['generator'])\n"
        "    rec = bench.measure_growth(case, 'smith_normal_form', check_observer_invariance=True)\n"
        "    rec['finals']['form'] = 99\n"
        "    print(json.dumps(rec))\n"
        "    raise SystemExit(0)\n"
        "bench.main(sys.argv[2:])\n",
        encoding="utf-8",
    )
    bad_mid.chmod(bad_mid.stat().st_mode | stat.S_IXUSR)
    out_dir = tmp_path / "peak_runs"
    for extra_args, use_file in (
        (["--no-write"], False),
        (["--output-dir", str(out_dir), "--tag", "peakmix"], True),
    ):
        p_mix = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.integer_linalg_benchmarks",
                "--suite",
                "dense",
                "--sizes",
                "1",
                "--seeds",
                "3",
                "--routines",
                "column_hnf,smith_normal_form,integral_kernel",
                "--skip-timing",
                "--impl-python",
                str(bad_mid),
                *extra_args,
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert p_mix.returncode == 1
        if use_file:
            files = list(out_dir.glob("run_*_dense_peakmix.json"))
            assert len(files) == 1
            rep_mix = json.loads(files[0].read_text(encoding="utf-8"))
        else:
            rep_mix = json.loads(p_mix.stdout)
        assert rep_mix["overall_status"] == "failed"
        assert rep_mix["summary"] == {"total_records": 3, "completed": 2, "censored": 0, "failed": 1}
        by_r = {r["routine"]: r for r in rep_mix["growth"]}
        assert by_r["column_hnf"]["status"] == "completed" and by_r["column_hnf"]["verified"] is True
        assert by_r["smith_normal_form"]["status"] == "worker_error"
        assert by_r["smith_normal_form"]["error_stage"] == "worker_reply_validation"
        assert by_r["integral_kernel"]["status"] == "completed" and by_r["integral_kernel"]["verified"] is True

    # Actual probe reply with contradictory finals.form=99 rejected with worker_reply_validation.
    probe_rec = bench.run_bounded_probe_subprocess(3, 1, timeout_s=20.0)
    assert probe_rec["status"] == "completed"
    probe_rec["finals"]["form"] = 99
    pf = tmp_path / "probe_form99.json"
    pf.write_text(json.dumps(probe_rec), encoding="utf-8")
    pw = tmp_path / "w_probe_form99.sh"
    pw.write_text(f"#!/bin/sh\ncat >/dev/null\ncat '{pf}'\n", encoding="utf-8")
    pw.chmod(pw.stat().st_mode | stat.S_IXUSR)
    p_pr = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.integer_linalg_benchmarks",
            "--suite",
            "probe",
            "--probe-seed",
            "3",
            "--probe-sizes",
            "1",
            "--impl-python",
            str(pw),
            "--no-write",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_pr.returncode == 1
    rep_pr = json.loads(p_pr.stdout)
    assert rep_pr["overall_status"] == "failed"
    assert rep_pr["probes"][0]["status"] == "worker_error"
    assert rep_pr["probes"][0]["error_stage"] == "worker_reply_validation"


def test_validate_init_bit_stop_sampling_order_and_zero_limit_edge_cases() -> None:
    """Enforce exact input-stop invariants across all routines while preserving zero-limit and op stops."""
    case_3 = bench.build_dense_cases((3,), (1,))[0]
    assert case_3.rows == [[3]]

    # Genuine positive-limit initialization stop on (3) with max_bits=1 for all three routines.
    for routine in bench.DEFAULT_ROUTINES:
        rec = bench.measure_growth(
            case_3, routine, max_bits=1, check_observer_invariance=False
        )
        assert rec["status"] == "censored_bits"
        assert rec["censored_at_init"] is True
        assert rec["exceeded_phase"] == "initialization"
        assert rec["exceeded_matrix"] == "work"
        assert rec["last_completed_step"] == 0
        assert rec["completed_operations"] == 0
        assert rec["exceeded_at_step"] == 0
        assert rec["observed_lower_bound_bits"] == 2
        assert rec["verified"] is None
        assert rec["verification_status"] == "skipped"
        assert rec["peaks"] == {
            "working": 2,
            "left": None,
            "right": None,
            "left_inverse": None,
            "right_inverse": None,
        }
        assert (
            bench._validate_worker_record(
                rec,
                mode="growth",
                case=case_3,
                routine=routine,
                expected_impl_rev=None,
                check_observer_invariance=False,
                max_bits=1,
            )
            is None
        )

        # Historical unobservable inverse peaks report right_inverse="unknown", left_inverse=None.
        ctrl = copy.deepcopy(rec)
        ctrl["inverse_peak_observable"] = False
        ctrl["peaks"]["right_inverse"] = "unknown"
        assert (
            bench._validate_worker_record(
                ctrl,
                mode="growth",
                case=case_3,
                routine=routine,
                expected_impl_rev=None,
                check_observer_invariance=False,
                max_bits=1,
            )
            is None
        )

        # Reject impossible samples before an input stop on both observable and historical control replies.
        for base_rec in (rec, ctrl):
            for label, mut in (
                ("right_peak_1", lambda d: d["peaks"].__setitem__("right", 1)),
                (
                    "working_and_lb_7",
                    lambda d: (
                        d["peaks"].__setitem__("working", 7),
                        d.__setitem__("observed_lower_bound_bits", 7),
                    ),
                ),
                ("left_peak_1", lambda d: d["peaks"].__setitem__("left", 1)),
                ("left_inv_peak_1", lambda d: d["peaks"].__setitem__("left_inverse", 1)),
                ("right_inv_peak_1", lambda d: d["peaks"].__setitem__("right_inverse", 1)),
                (
                    "wrong_exceeded_matrix_right",
                    lambda d: (
                        d.__setitem__("exceeded_matrix", "right"),
                        d["peaks"].__setitem__("right", 2),
                    ),
                ),
            ):
                bad = copy.deepcopy(base_rec)
                mut(bad)
                assert (
                    bench._validate_worker_record(
                        bad,
                        mode="growth",
                        case=case_3,
                        routine=routine,
                        expected_impl_rev=None,
                        check_observer_invariance=False,
                        max_bits=1,
                    )
                    is not None
                ), (routine, label)

        # Forged initialization stop when input already fits (max_bits=2 >= input_bits=2).
        forged_fit = copy.deepcopy(rec)
        forged_fit["peaks"]["working"] = 3
        forged_fit["observed_lower_bound_bits"] = 3
        assert (
            bench._validate_worker_record(
                forged_fit,
                mode="growth",
                case=case_3,
                routine=routine,
                expected_impl_rev=None,
                check_observer_invariance=False,
                max_bits=2,
            )
            is not None
        ), routine

        # Forged operation stop when input already exceeds max_bits.
        forged_op = copy.deepcopy(rec)
        forged_op["censored_at_init"] = False
        forged_op["exceeded_phase"] = "operation"
        forged_op["exceeded_at_step"] = 1
        forged_op["peaks"]["right"] = 1
        forged_op["peaks"]["right_inverse"] = 1
        if routine == "smith_normal_form":
            forged_op["peaks"]["left"] = 1
            forged_op["peaks"]["left_inverse"] = 1
        assert (
            bench._validate_worker_record(
                forged_op,
                mode="growth",
                case=case_3,
                routine=routine,
                expected_impl_rev=None,
                check_observer_invariance=False,
                max_bits=1,
            )
            is not None
        ), routine

    # Genuine later operation stop remains accepted.
    case_op = bench.build_dense_cases((20261219,), (12,))[0]
    op_stop = bench.measure_growth(
        case_op, "column_hnf", max_bits=10, check_observer_invariance=False
    )
    assert op_stop["status"] == "censored_bits" and op_stop["censored_at_init"] is False
    assert (
        bench._validate_worker_record(
            op_stop,
            mode="growth",
            case=case_op,
            routine="column_hnf",
            expected_impl_rev=None,
            check_observer_invariance=False,
            max_bits=10,
        )
        is None
    )

    # Zero limit (max_bits=0) via direct API on nonzero, zero, and empty shapes.
    smoke = {c.name: c for c in bench.build_smoke_cases()}
    for name in ("zero_0x0", "empty_0x3", "empty_3x0", "zero_3x4"):
        scase = smoke[name]
        for routine in bench.DEFAULT_ROUTINES:
            zrec = bench.measure_growth(
                scase, routine, max_bits=0, check_observer_invariance=False
            )
            assert (
                bench._validate_worker_record(
                    zrec,
                    mode="growth",
                    case=scase,
                    routine=routine,
                    expected_impl_rev=None,
                    check_observer_invariance=False,
                    max_bits=0,
                )
                is None
            ), (name, routine, zrec["status"], zrec.get("peaks"))
    for routine in bench.DEFAULT_ROUTINES:
        zrec_3 = bench.measure_growth(
            case_3, routine, max_bits=0, check_observer_invariance=False
        )
        assert zrec_3["status"] == "censored_bits" and zrec_3["exceeded_matrix"] == "work"
        assert (
            bench._validate_worker_record(
                zrec_3,
                mode="growth",
                case=case_3,
                routine=routine,
                expected_impl_rev=None,
                check_observer_invariance=False,
                max_bits=0,
            )
            is None
        )


def test_cli_init_stop_genuine_and_fabricated_probe_and_growth(tmp_path: Path) -> None:
    """CLI preserves genuine cap-1/cap-2 probes and rejects fabricated init stops (--no-write and saved)."""
    # Genuine probe at cap 1 (censored at init, exit 0) and cap 2 (completed & verified, exit 0).
    p_cap1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.integer_linalg_benchmarks",
            "--suite",
            "probe",
            "--probe-seed",
            "3",
            "--probe-sizes",
            "1",
            "--max-bits",
            "1",
            "--probe-check-observer",
            "--no-write",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_cap1.returncode == 0, p_cap1.stderr
    rep_cap1 = json.loads(p_cap1.stdout)
    assert rep_cap1["overall_status"] == "completed_with_censoring"
    assert rep_cap1["summary"] == {"total_records": 1, "completed": 0, "censored": 1, "failed": 0}
    pr1 = rep_cap1["probes"][0]
    assert pr1["status"] == "censored_bits"
    assert pr1["censored_at_init"] is True
    assert pr1["exceeded_matrix"] == "work"
    assert pr1["last_completed_step"] == 0 and pr1["completed_operations"] == 0
    assert pr1["observed_lower_bound_bits"] == 2
    assert pr1["peaks"] == {
        "working": 2,
        "left": None,
        "right": None,
        "left_inverse": None,
        "right_inverse": None,
    }
    assert pr1["verified"] is None and pr1["verification_status"] == "skipped"

    p_cap2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.integer_linalg_benchmarks",
            "--suite",
            "probe",
            "--probe-seed",
            "3",
            "--probe-sizes",
            "1",
            "--max-bits",
            "2",
            "--probe-check-observer",
            "--no-write",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_cap2.returncode == 0, p_cap2.stderr
    rep_cap2 = json.loads(p_cap2.stdout)
    assert rep_cap2["overall_status"] == "passed"
    assert rep_cap2["probes"][0]["status"] == "completed"
    assert rep_cap2["probes"][0]["verified"] is True
    assert rep_cap2["probes"][0]["observer_comparison_status"] == "passed"

    # Fabricated probe replies via disposable worker (both --no-write and saved JSON output).
    probe_mutations = [
        ("right_peak_1", 1, lambda d: d["peaks"].__setitem__("right", 1)),
        (
            "working_and_lb_7",
            1,
            lambda d: (
                d["peaks"].__setitem__("working", 7),
                d.__setitem__("observed_lower_bound_bits", 7),
            ),
        ),
        (
            "forged_init_cap2",
            2,
            lambda d: (
                d["peaks"].__setitem__("working", 3),
                d.__setitem__("observed_lower_bound_bits", 3),
            ),
        ),
    ]
    out_dir = tmp_path / "init_stop_runs"
    for label, cap, mut in probe_mutations:
        bad = copy.deepcopy(pr1)
        mut(bad)
        jf = tmp_path / f"probe_{label}.json"
        jf.write_text(json.dumps(bad), encoding="utf-8")
        w = tmp_path / f"w_probe_{label}.sh"
        w.write_text(f"#!/bin/sh\ncat >/dev/null\ncat '{jf}'\n", encoding="utf-8")
        w.chmod(w.stat().st_mode | stat.S_IXUSR)
        for extra_args, use_file in (
            (["--no-write"], False),
            (["--output-dir", str(out_dir), "--tag", label], True),
        ):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experiments.integer_linalg_benchmarks",
                    "--suite",
                    "probe",
                    "--probe-seed",
                    "3",
                    "--probe-sizes",
                    "1",
                    "--max-bits",
                    str(cap),
                    "--probe-check-observer",
                    "--impl-python",
                    str(w),
                    *extra_args,
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert proc.returncode == 1, (label, cap, proc.stderr)
            if use_file:
                files = list(out_dir.glob(f"run_*_probe_{label}.json"))
                assert len(files) == 1
                rep = json.loads(files[0].read_text(encoding="utf-8"))
            else:
                rep = json.loads(proc.stdout)
            assert rep["overall_status"] == "failed", label
            assert rep["summary"] == {"total_records": 1, "completed": 0, "censored": 0, "failed": 1}
            rec = rep["probes"][0]
            assert rec["status"] == "worker_error"
            assert rec["error_stage"] == "worker_reply_validation"
            assert rec["verified"] is None
            assert rec["verification_status"] == "unknown"
            assert rec["observer_comparison_status"] == "unknown"

    # Uncapped dense CLI rejects any censored_bits reply via its no-limit diagnostic.
    case_3 = bench.build_dense_cases((3,), (1,))[0]
    for routine in ("smith_normal_form", "integral_kernel"):
        forged_g = bench.measure_growth(
            case_3, routine, max_bits=1, check_observer_invariance=False
        )
        forged_g["peaks"]["right"] = 1
        jf = tmp_path / f"growth_{routine}_bad_init.json"
        jf.write_text(json.dumps(forged_g), encoding="utf-8")
        w = tmp_path / f"w_growth_{routine}.sh"
        w.write_text(f"#!/bin/sh\ncat >/dev/null\ncat '{jf}'\n", encoding="utf-8")
        w.chmod(w.stat().st_mode | stat.S_IXUSR)
        pg = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.integer_linalg_benchmarks",
                "--suite",
                "dense",
                "--seeds",
                "3",
                "--sizes",
                "1",
                "--routines",
                routine,
                "--skip-timing",
                "--impl-python",
                str(w),
                "--no-write",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert pg.returncode == 1, (routine, pg.stderr)
        rg = json.loads(pg.stdout)
        assert rg["overall_status"] == "failed"
        assert rg["growth"][0]["status"] == "worker_error"
        assert rg["growth"][0]["error_stage"] == "worker_reply_validation"
        assert "no max_bits limit was requested" in rg["growth"][0]["error"]
        assert rg["growth"][0]["verified"] is None


def test_measure_growth_subprocess_capped_init_stop_and_zero_bit_impostors(
    tmp_path: Path,
) -> None:
    """Test capped positive-limit input stops and reject False/0.0/nonzero left peaks at max_bits=0."""
    def _replay_worker(tag: str, payload: dict) -> str:
        jf = tmp_path / f"reply_{tag}.json"
        jf.write_text(json.dumps(payload), encoding="utf-8")
        w = tmp_path / f"w_{tag}.sh"
        w.write_text(f"#!/bin/sh\ncat >/dev/null\ncat '{jf}'\n", encoding="utf-8")
        w.chmod(w.stat().st_mode | stat.S_IXUSR)
        return str(w)

    # 1. Capped growth subprocess regression (max_bits=1) for Smith and integral_kernel on (3).
    case_3 = bench.build_dense_cases((3,), (1,))[0]
    for routine in ("smith_normal_form", "integral_kernel"):
        genuine = bench.measure_growth_subprocess(
            case_3, routine, max_bits=1, check_observer_invariance=True
        )
        assert genuine["status"] == "censored_bits"
        assert genuine["verified"] is None
        assert genuine["verification_status"] == "skipped"
        assert genuine["peaks"] == {
            "working": 2,
            "left": None,
            "right": None,
            "left_inverse": None,
            "right_inverse": None,
        }

        w_ok = _replay_worker(f"cap1_ok_{routine}", genuine)
        got_ok = bench.measure_growth_subprocess(
            case_3,
            routine,
            max_bits=1,
            check_observer_invariance=True,
            impl_python=w_ok,
        )
        assert got_ok["status"] == "censored_bits"
        assert got_ok["verified"] is None

        bad = copy.deepcopy(genuine)
        bad["peaks"]["right"] = 1
        w_bad = _replay_worker(f"cap1_bad_{routine}", bad)
        got_bad = bench.measure_growth_subprocess(
            case_3,
            routine,
            max_bits=1,
            check_observer_invariance=True,
            impl_python=w_bad,
        )
        assert got_bad["status"] == "worker_error"
        assert got_bad["error_stage"] == "worker_reply_validation"
        assert "before sampling any identity" in got_bad["error"]
        assert got_bad["verified"] is None
        assert got_bad["verification_status"] == "unknown"

    # 2. Zero-bit (max_bits=0) right-identity stop on empty_0x3: reject False, 0.0, and nonzero left.
    smoke = {c.name: c for c in bench.build_smoke_cases()}
    case_0x3 = smoke["empty_0x3"]

    smith_0x3 = bench.measure_growth_subprocess(
        case_0x3, "smith_normal_form", max_bits=0, check_observer_invariance=True
    )
    assert smith_0x3["status"] == "censored_bits"
    assert smith_0x3["peaks"]["working"] == 0 and type(smith_0x3["peaks"]["working"]) is int
    assert smith_0x3["peaks"]["left"] == 0 and type(smith_0x3["peaks"]["left"]) is int
    assert smith_0x3["peaks"]["right"] == 1 and type(smith_0x3["peaks"]["right"]) is int

    hnf_kern_0x3 = bench.measure_growth_subprocess(
        case_0x3, "integral_kernel", max_bits=0, check_observer_invariance=True
    )
    assert hnf_kern_0x3["status"] == "censored_bits"
    assert hnf_kern_0x3["peaks"]["left"] is None and hnf_kern_0x3["peaks"]["right"] == 1

    # Also test the alternative Smith-based kernel layout (left=0, unobservable or observable inverses).
    smith_kern_0x3 = copy.deepcopy(hnf_kern_0x3)
    smith_kern_0x3["peaks"]["left"] = 0
    smith_kern_0x3_ctrl = copy.deepcopy(smith_kern_0x3)
    smith_kern_0x3_ctrl["inverse_peak_observable"] = False
    smith_kern_0x3_ctrl["peaks"]["left_inverse"] = "unknown"
    smith_kern_0x3_ctrl["peaks"]["right_inverse"] = "unknown"

    hnf_0x3 = bench.measure_growth_subprocess(
        case_0x3, "column_hnf", max_bits=0, check_observer_invariance=True
    )
    assert hnf_0x3["status"] == "censored_bits" and hnf_0x3["peaks"]["left"] is None

    for tag, routine, base_rec in (
        ("smith", "smith_normal_form", smith_0x3),
        ("kern_hnf", "integral_kernel", hnf_kern_0x3),
        ("kern_smith_obs", "integral_kernel", smith_kern_0x3),
        ("kern_smith_ctrl", "integral_kernel", smith_kern_0x3_ctrl),
        ("hnf", "column_hnf", hnf_0x3),
    ):
        w_gen = _replay_worker(f"z0_gen_{tag}", base_rec)
        got_gen = bench.measure_growth_subprocess(
            case_0x3,
            routine,
            max_bits=0,
            check_observer_invariance=True,
            impl_python=w_gen,
        )
        assert got_gen["status"] == "censored_bits", tag
        assert got_gen["verified"] is None and got_gen["verification_status"] == "skipped"

        for bad_label, bad_val in (("false", False), ("float0", 0.0), ("nonzero1", 1)):
            mut = copy.deepcopy(base_rec)
            mut["peaks"]["left"] = bad_val
            w_mut = _replay_worker(f"z0_bad_{tag}_{bad_label}", mut)
            got_mut = bench.measure_growth_subprocess(
                case_0x3,
                routine,
                max_bits=0,
                check_observer_invariance=True,
                impl_python=w_mut,
            )
            assert got_mut["status"] == "worker_error", (tag, bad_label, got_mut)
            assert got_mut["error_stage"] == "worker_reply_validation", (tag, bad_label)
            assert got_mut["verified"] is None
            assert got_mut["verification_status"] == "unknown"
