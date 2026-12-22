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
    REP_ETA,
    REP_S14_A,
    REP_S15_B,
    REP_T,
    REP_U,
    REP_V,
    REP_X,
    REP_XI,
    REP_Z,
    WITNESS_Y,
    bidegree,
    check_hopf_chain_map,
    check_low_filtration_charts,
    check_s16_extension,
    check_stem33_doubling_charts,
    compute_functional_witnesses,
    compute_lambda_e2,
    encode_chain,
    equal_mod_boundaries,
    find_boundary_primitive,
    hopf_map,
    hopf_section,
    lambda_basis,
    lambda_differential,
    rank_with_extra_cycles,
    read_chart,
    right_h0,
    suspend_chain,
    verify_functional_witnesses,
    verify_hopf_section_criterion,
    verify_lambda_low_filtration,
    verify_primitive_witness,
    verify_stem33_chain_identities,
    verify_stem33_doubling,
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


def test_hopf_section_criterion_and_stem33_chain_identities() -> None:
    verify_hopf_section_criterion(2, 65)
    verify_stem33_chain_identities()
    # Out-of-range or inadmissible tail words are rejected even when duplicated before XOR.
    with pytest.raises(ValueError, match="first-index bound"):
        hopf_section(16, [(31, 0), (31, 0)])
    with pytest.raises(ValueError, match="not admissible"):
        hopf_section(16, [(2, 5), (2, 5)])


def test_stem33_doubling_ranks_primitives_and_functionals() -> None:
    expected_full = {
        (31, 18, 2): (1, 13, 65, 1, 11, 1),
        (31, 18, 3): (13, 73, 233, 12, 60, 1),
        (31, 18, 4): (80, 272, 636, 66, 204, 2),
        (31, 18, 5): (313, 776, 1438, 239, 536, 1),
        (14, 33, 4): (86, 865, 4700, 84, 780, 1),
        (15, 33, 4): (100, 945, 4972, 97, 846, 2),
        (15, 33, 5): (990, 5451, 20564, 892, 4557, 2),
        (16, 33, 3): (4, 113, 962, 4, 108, 1),
        (16, 33, 4): (113, 1018, 5205, 109, 906, 3),
        (16, 33, 5): (1070, 5723, 21200, 958, 4761, 4),
    }
    expected_f6 = {
        (15, 33, 6): (5952, 23315, 5007, 5008, 5008),
        (16, 33, 6): (6265, 24091, 5246, 5247, 5247),
    }
    res = verify_stem33_doubling()

    for key, expected in expected_full.items():
        d = res.full[key]
        assert (
            d.source_dim,
            d.middle_dim,
            d.target_dim,
            d.rank_in,
            d.rank_out,
            d.dim_e2,
        ) == expected, key

    for key, (es, em, er, era, erab) in expected_f6.items():
        inc = res.incoming_f6[key]
        assert (inc.source_dim, inc.middle_dim, *res.f6_ranks[key]) == (
            es,
            em,
            er,
            era,
            erab,
        ), key

    # Confirm explicit primitives Y, SY, W independently.
    assert REP_XI == hopf_section(16, REP_ETA) and REP_X == right_h0(REP_XI)
    assert res.primitive_y == WITNESS_Y and len(res.primitive_y) == 4
    assert lambda_differential(res.primitive_y) == right_h0(REP_ETA, 3)
    assert res.primitive_sy == hopf_section(16, WITNESS_Y) and len(res.primitive_sy) == 4
    assert lambda_differential(res.primitive_sy) == right_h0(REP_XI, 3)
    assert len(res.primitive_w) > 0
    assert res.primitive_w.issubset(set(lambda_basis(15, 34, 5)))
    assert lambda_differential(res.primitive_w) == right_h0(REP_S15_B, 2)

    # Small explicit 2-term functional witness for xi on S^16(33,3).
    assert res.functionals[(16, 33, 3)] == (frozenset({(15, 11, 7), (15, 15, 3)}),)


def test_witness_negative_controls_and_pre_cancellation_membership() -> None:
    d31_5 = compute_lambda_e2(31, 18, 5)
    d16_3 = compute_lambda_e2(16, 33, 3)
    d15_4 = compute_lambda_e2(15, 33, 4)

    r3_eta = right_h0(REP_ETA, 3)
    assert verify_primitive_witness(d31_5, WITNESS_Y, r3_eta) == WITNESS_Y

    # 1. Corrupted primitives: dropped term, extra valid term, out-of-space word, duplicated out-of-space word.
    dropped_y = set(WITNESS_Y) - {(19, 0, 0, 0)}
    with pytest.raises(AssertionError, match="Primitive witness failed"):
        verify_primitive_witness(d31_5, dropped_y, r3_eta)

    extra_word = next(w for w in d31_5.source_basis if w not in WITNESS_Y and d1(w))
    with pytest.raises(AssertionError, match="Primitive witness failed"):
        verify_primitive_witness(d31_5, set(WITNESS_Y) | {extra_word}, r3_eta)

    out_of_space_src = (31, 0, 0, 0)
    assert out_of_space_src not in d31_5.source_index
    with pytest.raises(ValueError, match="not in the stated basis"):
        verify_primitive_witness(d31_5, list(WITNESS_Y) + [out_of_space_src], r3_eta)
    # Duplicated out-of-space word must be rejected BEFORE XOR cancellation can hide it.
    with pytest.raises(ValueError, match="not in the stated basis"):
        verify_primitive_witness(
            d31_5, list(WITNESS_Y) + [out_of_space_src, out_of_space_src], r3_eta
        )

    # Non-boundary target returns None from find_boundary_primitive.
    assert find_boundary_primitive(d16_3, REP_XI) is None

    # 2. Functional negative controls: wrong coefficient breaking l D_- = 0 or breaking l_i(c_j) = delta_ij.
    good_xi_func = frozenset({(15, 11, 7), (15, 15, 3)})
    verify_functional_witnesses(d16_3, [good_xi_func], [REP_XI])

    # Dropping (15, 15, 3) breaks l D_- = 0 on incoming word (15, 19).
    with pytest.raises(AssertionError, match="l_i D_- = 0"):
        verify_functional_witnesses(d16_3, [frozenset({(15, 11, 7)})], [REP_XI])

    # Functional in ker(D_-^T) with a wrong pairing coefficient (l0 ^ l1 pairs 1 with both A and B).
    a15 = suspend_chain(REP_S14_A, 15)
    b15 = REP_S15_B
    f0, f1 = compute_functional_witnesses(d15_4, [a15, b15])
    with pytest.raises(AssertionError, match="pairing with cycle"):
        verify_functional_witnesses(d15_4, [f0 ^ f1, f1], [a15, b15])

    # Out-of-space word and duplicated out-of-space word in a functional rejected BEFORE cancellation.
    out_of_space_mid = (16, 10, 7)
    assert out_of_space_mid not in d16_3.middle_index
    with pytest.raises(ValueError, match="not in the stated basis"):
        verify_functional_witnesses(d16_3, [list(good_xi_func) + [out_of_space_mid]], [REP_XI])
    with pytest.raises(ValueError, match="not in the stated basis"):
        verify_functional_witnesses(
            d16_3,
            [list(good_xi_func) + [out_of_space_mid, out_of_space_mid]],
            [REP_XI],
        )

    # 3. Genuine boundary, repeated classes, dependent classes, noncycle, and out-of-space cycle rejected.
    genuine_bdry = d1((15, 19))
    with pytest.raises(AssertionError, match="dependent modulo"):
        compute_functional_witnesses(d16_3, [genuine_bdry])
    with pytest.raises(AssertionError, match="dependent modulo"):
        compute_functional_witnesses(d15_4, [a15, a15])
    with pytest.raises(AssertionError, match="dependent modulo"):
        compute_functional_witnesses(d15_4, [a15, b15, a15 ^ b15])

    noncycle = frozenset({(12, 7, 7, 7)})
    assert lambda_differential(noncycle) != frozenset()
    with pytest.raises(AssertionError, match="not a cycle"):
        compute_functional_witnesses(d15_4, [noncycle])

    with pytest.raises(ValueError, match="not in the stated basis"):
        compute_functional_witnesses(d16_3, [[out_of_space_mid, out_of_space_mid, (15, 11, 7)]])
    with pytest.raises(ValueError, match="not in the stated basis"):
        rank_with_extra_cycles(d16_3, [[out_of_space_mid, out_of_space_mid, (15, 11, 7)]])


def _synthetic_stem33_doubling_charts():
    """Minimal synthetic E2..E8 tables matching all 10 E2 counts and page-by-page §4 maps."""
    def make_page(page: int) -> dict[str, dict[str, str]]:
        t_16_6 = "16_33_6_1" if page == 2 else "16_33_6"
        t_31_4 = "31_18_4_1" if page == 2 else "31_18_4"
        t_15_6 = "15_33_6_0" if page == 2 else "15_33_6"
        t_16_5_susp = "16_33_5_3" if page == 2 else "16_33_5_2"
        rows: dict[str, dict[str, str]] = {}

        def row(name: str, *, E: str = "", H: str = "", h0target: str = "") -> None:
            rows[name] = {"name": name, "E": E, "H": H, "h0target": h0target}

        row("31_18_2", h0target="31_18_3")
        row("31_18_3", h0target=t_31_4)
        row(t_31_4)
        if page == 2:
            row("31_18_4_0")
            row("31_18_5")
        row("29_19_3")
        row("14_33_4", E="15_33_4_0")
        row("15_33_4_0", E="16_33_4_1", h0target="15_33_5_0")
        row("15_33_4_1", E="16_33_4_2", H="29_19_3", h0target="15_33_5_1")
        row("15_33_5_0", h0target=t_15_6)
        row("15_33_5_1", E=t_16_5_susp, h0target="")
        row(t_15_6)
        row("16_33_3", H="31_18_2", h0target="16_33_4_0;16_33_4_1")
        row("16_33_4_0", H="31_18_3", h0target="16_33_5_0")
        row("16_33_4_1", h0target="16_33_5_1")
        row("16_33_4_2", h0target=t_16_5_susp)
        row("16_33_5_0", H=t_31_4, h0target=t_16_6)
        row("16_33_5_1", h0target=t_16_6)
        row(t_16_5_susp)
        if page == 2:
            row("16_33_5_2")
        row(t_16_6)
        return rows

    return {page: make_page(page) for page in range(2, 9)}


def test_synthetic_stem33_doubling_charts_and_regressions() -> None:
    stem33 = verify_stem33_doubling()
    charts = _synthetic_stem33_doubling_charts()
    check_stem33_doubling_charts(charts, stem33)

    # 1. Changed branch on an intermediate page (E5).
    for name, col, val in (
        ("16_33_3", "h0target", "16_33_4_0"),
        ("16_33_3", "H", ""),
        ("15_33_5_1", "h0target", "15_33_6"),
        ("16_33_5_0", "H", ""),
        ("16_33_4_2", "h0target", "16_33_5_1"),
        ("15_33_4_1", "H", ""),
        ("14_33_4", "E", "15_33_4_1"),
    ):
        c = _synthetic_stem33_doubling_charts()
        c[5][name][col] = val
        with pytest.raises(AssertionError):
            check_stem33_doubling_charts(c, stem33)

    # 2. Omitted target row.
    for page, omitted in (
        (2, "31_18_4_1"),
        (5, "16_33_6"),
        (6, "29_19_3"),
        (4, "15_33_6"),
    ):
        c = _synthetic_stem33_doubling_charts()
        del c[page][omitted]
        with pytest.raises(AssertionError):
            check_stem33_doubling_charts(c, stem33)

    # 3. Collapsed pair (on E2 multiplicity or on map targets).
    c_e2 = _synthetic_stem33_doubling_charts()
    del c_e2[2]["31_18_4_0"]
    with pytest.raises(AssertionError):
        check_stem33_doubling_charts(c_e2, stem33)

    c_susp = _synthetic_stem33_doubling_charts()
    c_susp[4]["15_33_4_1"]["E"] = "16_33_4_1"
    with pytest.raises(AssertionError):
        check_stem33_doubling_charts(c_susp, stem33)

    # 4. Page-two suffix used on a later page (even when both row and references use it).
    for page, old_name, p2_suffix, refs in (
        (3, "16_33_6", "16_33_6_1", [("16_33_5_0", "h0target"), ("16_33_5_1", "h0target")]),
        (4, "31_18_4", "31_18_4_1", [("31_18_3", "h0target"), ("16_33_5_0", "H")]),
        (5, "15_33_6", "15_33_6_0", [("15_33_5_0", "h0target")]),
        (6, "16_33_5_2", "16_33_5_3", [("15_33_5_1", "E"), ("16_33_4_2", "h0target")]),
    ):
        c = _synthetic_stem33_doubling_charts()
        c[page][p2_suffix] = c[page].pop(old_name)
        c[page][p2_suffix]["name"] = p2_suffix
        for src, col in refs:
            c[page][src][col] = p2_suffix
        with pytest.raises(AssertionError):
            check_stem33_doubling_charts(c, stem33)


def test_print_witnesses_cli_and_optimize_rejection() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    for cmd in (
        [sys.executable, str(repo_root / "experiments" / "sphere_adams_comparison.py"), "--print-witnesses"],
        [sys.executable, "-m", "experiments.sphere_adams_comparison", "--print-witnesses"],
    ):
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "Y in C_31(19,4)" in proc.stdout
        assert "W in C_15(34,5)" in proc.stdout
        assert "[(15, 11, 7), (15, 15, 3)]" in proc.stdout

    proc_opt = subprocess.run(
        [sys.executable, "-O", "-m", "experiments.sphere_adams_comparison", "--print-witnesses"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_opt.returncode != 0
    assert "Verified stem-33" not in proc_opt.stdout
    assert "assertions" in (proc_opt.stderr + proc_opt.stdout).lower()
