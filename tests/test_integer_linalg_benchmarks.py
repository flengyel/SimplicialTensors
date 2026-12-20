"""Bounded tests for experiments/integer_linalg_benchmarks.py."""

from __future__ import annotations

import json
from pathlib import Path

from experiments import integer_linalg_benchmarks as bench


def test_review_dense_20x20_digest_is_reproducible() -> None:
    rows = bench.dense_matrix(20261219, 20)
    assert len(rows) == 20 and all(len(r) == 20 for r in rows)
    assert (
        bench.matrix_digest(rows)
        == "16c0780eba56129dca3f7e6479447d4f01fa383d984a86b2b1f72febb2661d76"
    )


def test_smoke_growth_observer_invariance_and_verification() -> None:
    cases = bench.build_smoke_cases()
    names = {case.name for case in cases}
    assert {
        "zero_0x0",
        "empty_0x3",
        "empty_3x0",
        "zero_3x4",
        "tall_5x3_full",
        "wide_3x5_dep",
        "square_4x4_dep",
        "square_4x4_full",
        "large_entries_2x3",
        "kernel_2_1_1",
        "kernel_2_3_5",
        "integral_homology_inc_210_deg1",
    }.issubset(names)

    for case in cases:
        for routine in bench.DEFAULT_ROUTINES:
            rec = bench.measure_growth(case, routine, check_observer_invariance=True)
            assert rec["status"] == "completed"
            assert rec["verified"] is True
            assert rec["observer_invariant"] is True
            assert isinstance(rec["rank"], int)
            assert rec["peaks"]["working"] is not None
            assert rec["finals"]["form"] >= 0
            if not rec["inverse_peak_observable"] and routine in ("column_hnf", "smith_normal_form"):
                assert rec["peaks"]["right_inverse"] == "unknown"


def test_bounded_probe_subprocess_censors_cleanly_at_bit_limit() -> None:
    # Seed 20261219 at 12x12 exceeds a tiny 10-bit cap safely in a bounded subprocess.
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
    assert rec["verified"] is False
    assert rec["observed_lower_bound_bits"] > 10
    assert rec["last_completed_step"] >= 0
    assert rec["exceeded_at_step"] == rec["last_completed_step"] + 1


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
    files = list(out_dir.glob("run_*_dense_unit.json"))
    assert len(files) == 1
    loaded = json.loads(files[0].read_text(encoding="utf-8"))
    assert len(loaded["growth"]) == 2
    assert len(loaded["timings"]) == 2
    for timing in loaded["timings"]:
        assert timing["status"] == "completed"
        assert timing["verified"] is True
        assert len(timing["wall_times_s"]) == 3
        assert timing["median_s"] >= 0.0
        assert timing["peak_rss_kib"] > 0
        assert timing["timing_scope"]["instrumented"] is False
        assert timing["timing_scope"]["includes_import"] is False
        assert timing["timing_scope"]["includes_verification"] is False
    assert report["environment"]["python"]
