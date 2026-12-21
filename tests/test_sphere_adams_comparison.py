"""Regression cases for the chart comparisons, without downloading charts in CI."""
from collections import defaultdict
import copy
from hashlib import sha1
from pathlib import Path
import subprocess
import sys

import pytest

from experiments.baer_integral_lambda import d1, reduce_word
from experiments.sphere_adams_comparison import (
    REP_A,
    REP_B,
    REP_T,
    REP_U,
    REP_V,
    REP_Z,
    bidegree,
    check_hopf_chain_map,
    check_low_filtration_charts,
    check_s16_extension,
    compute_lambda_e2,
    encode_chain,
    equal_mod_boundaries,
    hopf_map,
    lambda_basis,
    lambda_differential,
    rank_with_extra_cycles,
    read_chart,
    suspend_chain,
    verify_lambda_low_filtration,
)


def example_chart():
    """Relevant columns with simple suspension paths in the stable layers."""
    rows = {}

    def row(key, **values):
        rows[key] = dict.fromkeys(("E", "H", "h0target", "nulldif", "drtarget"), "")
        rows[key].update(values)

    row("16_33_3", H="31_18_2", h0target="16_33_4_0;16_33_4_1")
    row("16_33_11", H="31_18_10")
    for i in (0, 1):
        row(f"15_33_4_{i}", E=f"16_33_4_{i + 1}")
        row(f"15_33_5_{i}", E=f"16_33_5_{i + 1}")
        row(f"16_33_4_{i}", h0target=f"16_33_5_{i}")
        row(f"16_33_5_{i}", h0target="16_33_6")
    row("15_33_6", E="16_33_6")
    row("15_33_12", E="16_33_12", H="29_19_11")
    row("16_33_12")
    for f in (7, 16, 17):
        for n in range(15, 36):
            row(f"{n}_33_{f}", E=f"{n + 1}_33_{f}")
    for f in (3, 4, 7, 16, 17):
        row(f"36_33_{f}")
    row("31_18_2", h0target="31_18_3")
    row("31_18_3", h0target="31_18_4")
    row("31_18_4")
    row("31_18_10")
    grades = defaultdict(list)
    for key in rows:
        grades[bidegree(key)[:2]].append(key)
    return {8: rows}, grades


def test_s16_graded_cancellation():
    charts, grades = example_chart()
    check_s16_extension(charts, grades)


@pytest.mark.parametrize(("name", "column", "value"), [
    ("15_33_4_1", "E", "16_33_4_1"),  # collapse the filtration-four pair
    ("16_33_3", "h0target", "16_33_4_0"),  # omit one branch
    ("16_33_5_1", "h0target", ""),  # lose the cancellation
    ("16_33_11", "h0target", "16_33_12"),
    ("31_18_3", "h0target", ""),
    ("16_33_11", "H", ""),
    ("15_33_12", "H", ""),  # lose detection of the possible eightfold multiple
    ("25_33_16", "E", ""),
    ("31_18_10", "nulldif", "31_17_13"),
])
def test_s16_rejects_changed_chart_input(name, column, value):
    charts, grades = example_chart()
    charts[8][name][column] = value
    with pytest.raises(AssertionError):
        check_s16_extension(charts, grades)


def test_lambda_basis_edge_cases_xor_and_straightening() -> None:
    assert lambda_basis(1, 0, 0) == ((),)
    assert lambda_basis(1, 1, 0) == ()
    assert lambda_basis(1, 0, 1) == ((0,),)
    # Full lambda basis includes even and zero endings (unlike ordinary_basis).
    b2 = lambda_basis(2, 2, 2)
    assert (1, 1) in b2 and (1, 0) not in b2
    assert (0, 0) in lambda_basis(1, 0, 2)
    # Straightening (a, 2a+1+e): e=0 gives empty sum 0; e=1 gives (a+1, 2a+1).
    assert reduce_word((2, 5)) == frozenset()
    assert reduce_word((2, 6)) == frozenset({(3, 5)})
    # Equal terms cancel by XOR before encoding coordinates.
    idx = {(5, 7, 7): 0, (7, 7, 7): 1}
    assert encode_chain([(5, 7, 7), (5, 7, 7)], idx) == 0
    assert encode_chain([(5, 7, 7), (7, 7, 7), (5, 7, 7)], idx) == 2


def test_lambda_low_filtration_ranks_and_stem34_vanishing() -> None:
    expected_table = {
        (29, 19, 3): (14, 80, 272, 13, 66, 1),
        (30, 19, 3): (14, 80, 272, 13, 66, 1),
        (31, 19, 3): (14, 80, 272, 13, 66, 1),
        (27, 21, 3): (15, 97, 362, 14, 82, 1),
        (10, 34, 4): (27, 470, 3367, 27, 443, 0),
        (11, 34, 4): (39, 587, 3894, 39, 548, 0),
        (14, 34, 4): (85, 902, 5138, 83, 818, 1),
        (15, 34, 4): (100, 990, 5451, 97, 892, 1),
        (16, 34, 4): (114, 1070, 5723, 110, 958, 2),
    }
    computed = verify_lambda_low_filtration()
    for key, (src, mid, tgt, r_in, r_out, dim_e2) in expected_table.items():
        data = computed[key]
        assert (
            data.source_dim,
            data.middle_dim,
            data.target_dim,
            data.rank_in,
            data.rank_out,
            data.dim_e2,
        ) == (src, mid, tgt, r_in, r_out, dim_e2), key
    for n in (10, 11, 14, 15, 16):
        for f in (1, 2, 3):
            assert computed[(n, 34, f)].dim_e2 == 0


def test_lambda_representatives_negative_controls_and_hopf_kernel() -> None:
    assert lambda_differential(REP_U) == frozenset()
    assert lambda_differential(REP_V) == frozenset()
    assert lambda_differential(REP_T) == frozenset()
    assert lambda_differential(REP_A) == frozenset({(7, 5, 7, 7, 7)})
    assert lambda_differential(REP_B) == frozenset({(7, 5, 7, 7, 7)})
    assert lambda_differential(REP_Z) == frozenset()

    d14 = compute_lambda_e2(14, 34, 4)
    d16 = compute_lambda_e2(16, 34, 4)
    d27 = compute_lambda_e2(27, 21, 3)
    d31 = compute_lambda_e2(31, 19, 3)

    # Single word a = (13, 7, 7, 7) is NOT a cycle and must fail the cycle test.
    with pytest.raises(AssertionError, match="not a cycle"):
        rank_with_extra_cycles(d14, [REP_A])

    # A genuine boundary does NOT raise the incoming rank.
    nonzero_boundary = next(d1(w) for w in d14.source_basis if d1(w))
    assert rank_with_extra_cycles(d14, [nonzero_boundary]) == d14.rank_in

    # Repeated generator (z, z) raises S^16 incoming rank by only 1, not 2.
    z16 = suspend_chain(REP_Z, 16)
    assert rank_with_extra_cycles(d16, [z16, z16]) == d16.rank_in + 1
    assert rank_with_extra_cycles(d16, [z16, REP_T]) == d16.rank_in + 2

    # Chain-map compatibility and coset ambiguity under H_16.
    for n in (14, 15, 16):
        check_hopf_chain_map(n, 34, 4)
    assert equal_mod_boundaries(d27, hopf_map(14, REP_Z), REP_V)
    assert equal_mod_boundaries(d31, hopf_map(16, z16), ())
    assert equal_mod_boundaries(d31, hopf_map(16, REP_T), REP_U)
    assert equal_mod_boundaries(d31, hopf_map(16, REP_T ^ z16), REP_U)
    assert not equal_mod_boundaries(d31, hopf_map(16, REP_T), ())


def _synthetic_low_filtration_charts():
    """Minimal synthetic E2..E8 tables matching low-filtration E2 counts, maps, and E8 minima."""
    def make_row(name, *, E="", H=""):
        return {"name": name, "E": E, "H": H}

    base_page = {
        "29_19_3": make_row("29_19_3", E="30_19_3"),
        "30_19_3": make_row("30_19_3", E="31_19_3"),
        "31_19_3": make_row("31_19_3", E="32_19_3"),
        "27_21_3": make_row("27_21_3", E="28_21_3"),
        "14_34_4": make_row("14_34_4", E="15_34_4", H="27_21_3"),
        "15_34_4": make_row("15_34_4", E="16_34_4_0", H=""),
        "16_34_4_0": make_row("16_34_4_0", E="17_34_4_0", H=""),
        "16_34_4_1": make_row("16_34_4_1", E="17_34_4_1", H="31_19_3"),
        "10_34_6": make_row("10_34_6"),
        "11_34_6": make_row("11_34_6"),
    }
    charts = {page: copy.deepcopy(base_page) for page in range(2, 9)}
    grades = defaultdict(list)
    for name in charts[8]:
        grades[bidegree(name)[:2]].append(name)
    return charts, grades


def test_synthetic_low_filtration_charts_and_regressions() -> None:
    lambda_e2 = verify_lambda_low_filtration()
    charts, grades = _synthetic_low_filtration_charts()
    check_low_filtration_charts(charts, grades, lambda_e2)

    # 1. Change a suspension or Hopf map on an intermediate page (E5).
    for name, col, val in (
        ("14_34_4", "E", ""),
        ("15_34_4", "E", "16_34_4_1"),
        ("14_34_4", "H", ""),
        ("16_34_4_1", "H", ""),
        ("15_34_4", "H", "29_20_3"),
        ("16_34_4_0", "H", "31_19_3"),
    ):
        c, g = _synthetic_low_filtration_charts()
        c[5][name][col] = val
        with pytest.raises(AssertionError):
            check_low_filtration_charts(c, g, lambda_e2)

    # 2. Omit target row 27_21_3 or 31_19_3 on a page.
    for omitted in ("27_21_3", "31_19_3"):
        c, g = _synthetic_low_filtration_charts()
        del c[4][omitted]
        with pytest.raises(AssertionError):
            check_low_filtration_charts(c, g, lambda_e2)

    # 3. Collapse the two S^16 (34, 4) classes into one on E2.
    c, g = _synthetic_low_filtration_charts()
    del c[2]["16_34_4_1"]
    with pytest.raises(AssertionError):
        check_low_filtration_charts(c, g, lambda_e2)

    # 4. Change an E8 stem-34 minimum (e.g., S^10 to 5, or S^15 to 5).
    c, g = _synthetic_low_filtration_charts()
    c[8]["10_34_5"] = {"name": "10_34_5", "E": "", "H": ""}
    g[(10, 34)].append("10_34_5")
    with pytest.raises(AssertionError):
        check_low_filtration_charts(c, g, lambda_e2)


def test_read_chart_includes_stem_21_and_rejects_mismatched_blob_hash(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "E2_76.csv"
    content = (
        "name,n,stem,Adams filtration,E,H\n"
        "27_21_3,27,21,3,28_21_3,\n"
        "14_34_4,14,34,4,15_34_4,27_21_3\n"
        "10_99_1,10,99,1,,\n"
    )
    raw = content.encode("utf-8")
    csv_path.write_bytes(raw)
    blob_id = sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()

    rows = read_chart(csv_path, blob_id)
    assert "27_21_3" in rows and "14_34_4" in rows
    assert "10_99_1" not in rows

    with pytest.raises(ValueError, match="expected Git blob"):
        read_chart(csv_path, "0" * 40)


def test_python_optimize_flag_refuses_success_for_file_and_module(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    for cmd in (
        [sys.executable, "-O", str(repo_root / "experiments" / "sphere_adams_comparison.py"), str(tmp_path)],
        [sys.executable, "-O", "-m", "experiments.sphere_adams_comparison", str(tmp_path)],
    ):
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode != 0
        assert "Verified chart inputs" not in proc.stdout
        assert "assertions" in (proc.stderr + proc.stdout).lower()
