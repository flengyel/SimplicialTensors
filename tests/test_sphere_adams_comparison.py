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
    DETECTOR_G,
    DETECTOR_H14_P,
    EXPECTED_Z14,
    REP_A,
    REP_B,
    REP_ETA,
    REP_G27,
    REP_L29,
    REP_S14_A,
    REP_S15_B,
    REP_T,
    REP_T29,
    REP_U,
    REP_V,
    REP_X,
    REP_XI,
    REP_Z,
    WITNESS_Y,
    bidegree,
    check_hopf_chain_map,
    check_low_filtration_charts,
    check_s15_lifting_charts,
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
    left_h0,
    rank_with_extra_cycles,
    read_chart,
    right_h0,
    suspend_chain,
    verify_functional_witnesses,
    verify_hopf_left_h0_identity,
    verify_hopf_section_criterion,
    verify_lambda_low_filtration,
    verify_primitive_witness,
    verify_s15_lifting_obstruction,
    verify_stem33_chain_identities,
    verify_stem33_doubling,
)


@pytest.fixture(scope="module")
def stem33_result():
    return verify_stem33_doubling()


@pytest.fixture(scope="module")
def lifting_result(stem33_result):
    return verify_s15_lifting_obstruction(stem33=stem33_result)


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
        n_val, s_val, f_val = bidegree(name)
        return {
            "name": name,
            "n": str(n_val),
            "stem": str(s_val),
            "Adams filtration": str(f_val),
            "E": E,
            "H": H,
        }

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
    c[8]["10_34_5"] = {
        "name": "10_34_5",
        "n": "10",
        "stem": "34",
        "Adams filtration": "5",
        "E": "",
        "H": "",
    }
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


def test_stem33_doubling_ranks_primitives_and_functionals(stem33_result) -> None:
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
    res = stem33_result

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
            n_val, s_val, f_val = bidegree(name)
            rows[name] = {
                "name": name,
                "n": str(n_val),
                "stem": str(s_val),
                "Adams filtration": str(f_val),
                "E": E,
                "H": H,
                "h0target": h0target,
            }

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


def test_synthetic_stem33_doubling_charts_and_regressions(stem33_result) -> None:
    stem33 = stem33_result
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


def test_hopf_left_h0_identity_and_right_product_failure() -> None:
    small_count, c27_count = verify_hopf_left_h0_identity()
    assert (small_count, c27_count) == (1355, 362)

    # Replacing L_0 by right multiplication R in the chain identity fails on G.
    g29 = suspend_chain(REP_G27, 29)
    p = lambda_differential(hopf_section(15, g29))
    assert hopf_map(14, p) == left_h0(REP_G27)
    assert hopf_map(14, p) != right_h0(REP_G27, 1)


def test_s15_lifting_obstruction_ranks_witnesses_and_exponents(
    stem33_result, lifting_result
) -> None:
    expected_full = {
        (27, 20, 4): (97, 362, 937, 82, 279, 1),
        (27, 20, 5): (414, 1124, 2305, 324, 799, 1),
        (29, 19, 3): (14, 80, 272, 13, 66, 1),
        (29, 19, 4): (88, 313, 776, 74, 239, 0),
        (29, 20, 4): (97, 362, 937, 82, 279, 1),
        (14, 33, 5): (902, 5138, 19788, 818, 4318, 2),
    }
    for key, expected in expected_full.items():
        d = lifting_result.full[key]
        assert (
            d.source_dim,
            d.middle_dim,
            d.target_dim,
            d.rank_in,
            d.rank_out,
            d.dim_e2,
        ) == expected, key

    inc14 = lifting_result.incoming_f6[(14, 33, 6)]
    inc15 = lifting_result.incoming_f6[(15, 33, 6)]
    assert (inc14.source_dim, inc14.middle_dim, *lifting_result.f6_ranks[(14, 33, 6)]) == (
        5590,
        22378,
        4727,
        4728,
        4729,
        4729,
    )
    assert (inc15.source_dim, inc15.middle_dim, *lifting_result.f6_ranks[(15, 33, 6)]) == (
        5952,
        23315,
        5007,
        5007,
        5008,
        5008,
    )

    # Check primitives and chains independently.
    assert lifting_result.z_chain == EXPECTED_Z14 and len(lifting_result.z_chain) == 6
    assert len(lifting_result.primitive_z_diff) == 8
    assert len(lifting_result.v_chain) == 59 and lambda_differential(lifting_result.v_chain) == right_h0(EXPECTED_Z14, 1)
    assert len(lifting_result.w_prime) == 62 and lambda_differential(lifting_result.w_prime) == right_h0(REP_S15_B, 2)
    assert len(lifting_result.p_chain) == 13 and hopf_map(14, lifting_result.p_chain) == left_h0(REP_G27)
    assert len(lifting_result.primitive_q) == 16 and lambda_differential(lifting_result.primitive_q) == (left_h0(REP_G27) ^ right_h0(REP_G27, 1))
    assert len(lifting_result.pullback_detector_p) == 8
    assert lifting_result.functionals[(27, 20, 4)] == (DETECTOR_G,)
    assert lifting_result.functionals[(29, 20, 4)] == (DETECTOR_G,)
    assert lifting_result.functionals[(27, 20, 5)] == (DETECTOR_H14_P,)

    # Distinguish both lifts ([B] vs [B+A]) and both exponents (R^1 vs R^2):
    # R^2 kills [B] (so partial_2([u]) = 0) while leaving [B+A] nonzero,
    # YET R^1 kills NEITHER lift (so partial_1([u]) != 0 and no section exists).
    d15_5 = stem33_result.full[(15, 33, 5)]
    a15 = suspend_chain(REP_S14_A, 15)
    b15 = REP_S15_B
    both_lifts = (b15, b15 ^ a15)
    for lift in both_lifts:
        assert hopf_map(15, lift) == REP_U
        # First product is nonzero modulo <[RA]> for BOTH lifts:
        verify_functional_witnesses(
            d15_5, [lifting_result.obstruction_functional_rb], [right_h0(lift, 1)]
        )
    # Second product vanishes ONLY for [B], NOT for [B + A]:
    assert equal_mod_boundaries(inc15, right_h0(b15, 2), ())
    assert not equal_mod_boundaries(inc15, right_h0(b15 ^ a15, 2), ())


def test_strict_word_validation_and_lifting_negative_controls(
    stem33_result, lifting_result
) -> None:
    d16_3 = stem33_result.full[(16, 33, 3)]
    d14_4 = stem33_result.full[(14, 33, 4)]
    d14_5 = lifting_result.full[(14, 33, 5)]
    d27_4 = lifting_result.full[(27, 20, 4)]
    d27_5 = lifting_result.full[(27, 20, 5)]
    d29_4 = lifting_result.full[(29, 19, 4)]
    d31_3 = stem33_result.full[(31, 18, 3)]

    # 1. Raw coordinate type & nonnegativity validation BEFORE lookup or XOR cancellation.
    with pytest.raises(ValueError, match="invalid coordinate"):
        hopf_section(16, [(-1,)])
    with pytest.raises(ValueError, match="invalid coordinate"):
        hopf_section(16, [(-1,), (-1,)])
    with pytest.raises(ValueError, match="invalid coordinate"):
        encode_chain([(11, 7, False), (11, 7, False)], d31_3.middle_index)
    with pytest.raises(ValueError, match="invalid coordinate"):
        verify_functional_witnesses(d16_3, [[(15.0, 11, 7), (15, 15, 3)]], [REP_XI])
    with pytest.raises(ValueError, match="invalid coordinate"):
        verify_primitive_witness(d29_4, list(REP_T29) + [(5, 8, False), (5, 8, False)], right_h0(REP_U, 1))
    with pytest.raises(ValueError, match="not admissible"):
        hopf_section(16, [(2, 5), (2, 5)])
    # Wrong sphere word (first index 14 >= 14 on S^14) rejected even when duplicated.
    with pytest.raises(ValueError, match="not in the stated basis"):
        rank_with_extra_cycles(d14_4, [[(14, 5, 7, 7), (14, 5, 7, 7), (12, 7, 7, 7), (8, 7, 11, 7)]])

    # Legitimate repeated words, zeros, and the empty word are preserved in their proper spaces.
    assert encode_chain([(15, 11, 7), (15, 11, 7)], d16_3.middle_index) == 0
    assert encode_chain([(0,)], {(0,): 0}) == 1
    assert encode_chain([()], {(): 0}) == 1
    assert hopf_section(16, [()]) == frozenset({(15,)})

    # 2. Changed primitives rejected.
    with pytest.raises(AssertionError, match="Primitive witness failed"):
        verify_primitive_witness(d29_4, set(REP_T29) - {(6, 7, 7)}, right_h0(REP_U, 1))
    with pytest.raises(AssertionError, match="Primitive witness failed"):
        verify_primitive_witness(
            lifting_result.full[(29, 20, 4)],
            set(REP_L29) - {(5, 7, 9)},
            hopf_map(15, stem33_result.primitive_w) ^ right_h0(REP_T29, 1),
        )
    with pytest.raises(AssertionError, match="Primitive witness failed"):
        verify_primitive_witness(
            d27_5,
            set(lifting_result.primitive_q) - {next(iter(lifting_result.primitive_q))},
            left_h0(REP_G27) ^ right_h0(REP_G27, 1),
        )

    # 3. Detectors pairing correctly on the target class but failing on an incoming boundary.
    # Lone coordinate (15, 11, 7) pairs 1 with xi but fails on d(15, 19) = (15, 11, 7) + (15, 15, 3).
    with pytest.raises(AssertionError, match="l_i D_- = 0"):
        verify_functional_witnesses(d16_3, [[(15, 11, 7)]], [REP_XI])
    # Lone coordinate (3, 5, 9, 3) pairs 1 with G but fails on d(4, 6, 11).
    with pytest.raises(AssertionError, match="l_i D_- = 0"):
        verify_functional_witnesses(d27_4, [[(3, 5, 9, 3)]], [REP_G27])
    # Corrupted 7-term detector for H_14(p) fails on an incoming boundary in C_27(20,5).
    with pytest.raises(AssertionError, match="l_i D_- = 0"):
        verify_functional_witnesses(
            d27_5, [set(DETECTOR_H14_P) - {(1, 2, 3, 5, 9)}], [right_h0(REP_G27, 1)]
        )

    # 4. Dependent pair and noncycle rejected.
    ra14 = right_h0(REP_S14_A, 1)
    with pytest.raises(AssertionError, match="dependent modulo"):
        compute_functional_witnesses(d14_5, [ra14, lifting_result.z_chain, ra14 ^ lifting_result.z_chain])
    assert lambda_differential({(3, 5, 9, 3)}) != frozenset()
    with pytest.raises(AssertionError, match="not a cycle"):
        compute_functional_witnesses(d27_4, [[(3, 5, 9, 3)]])


def _synthetic_s15_lifting_charts():
    """Minimal synthetic E2..E8 tables matching the 6 full Batch 10 E2 counts and 13 map rows."""
    def make_page(page: int) -> dict[str, dict[str, str]]:
        t_15_6 = "15_33_6_0" if page == 2 else "15_33_6"
        rows: dict[str, dict[str, str]] = {}

        def row(name: str, *, E: str = "", H: str = "", h0target: str = "", P: str = "") -> None:
            n_val, s_val, f_val = bidegree(name)
            rows[name] = {
                "name": name,
                "n": str(n_val),
                "stem": str(s_val),
                "Adams filtration": str(f_val),
                "E": E,
                "H": H,
                "h0target": h0target,
                "P": P,
            }

        row("27_20_4", E="28_20_4", h0target="27_20_5")
        row("28_20_4", E="29_20_4")
        row("29_20_4", P="14_33_6_0")
        row("27_20_5")
        row("29_19_3", h0target="")
        row("14_33_4", h0target="14_33_5_0")
        row("14_33_5_0", E="15_33_5_0", h0target="14_33_6_1")
        row("14_33_5_1", E="15_33_5_1", h0target="")
        row("14_33_6_0", E="", H="27_20_5")
        row("14_33_6_1", E=t_15_6)
        row("15_33_5_0")
        row("15_33_5_1")
        row(t_15_6)
        return rows

    return {page: make_page(page) for page in range(2, 9)}


def test_read_chart_strict_parsing_and_s15_lifting_chart_regressions(
    tmp_path: Path, lifting_result
) -> None:
    def _write_and_hash(filename: str, text: str) -> tuple[Path, str]:
        p = tmp_path / filename
        raw = text.encode("utf-8")
        p.write_bytes(raw)
        blob = sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
        return p, blob

    # 1. read_chart with valid matching blob hash accepts clean CSV, rejects duplicate names
    #    and rejects mismatched numeric n / stem / Adams filtration EVEN when moving outside filter.
    good_csv = (
        "name,n,stem,Adams filtration,E,H,h0target,P\n"
        "27_20_4,27,20,4,28_20_4,,27_20_5,\n"
        "10_99_1,10,99,1,,,,\n"
    )
    p_ok, b_ok = _write_and_hash("good.csv", good_csv)
    parsed = read_chart(p_ok, b_ok)
    assert list(parsed.keys()) == ["27_20_4"]

    for tag, bad_row in (
        ("bad_n_in_filter", "27_20_4,28,20,4,28_20_4,,27_20_5,\n"),
        ("bad_n_hides_filter", "27_20_4,99,20,4,28_20_4,,27_20_5,\n"),
        ("bad_stem_hides_filter", "27_20_4,27,99,4,28_20_4,,27_20_5,\n"),
        ("bad_af", "27_20_4,27,20,99,28_20_4,,27_20_5,\n"),
        ("bad_outside_filter_row", "10_99_1,10,98,1,,,,\n"),
    ):
        p_bad, b_bad = _write_and_hash(
            f"{tag}.csv", "name,n,stem,Adams filtration,E,H,h0target,P\n" + bad_row
        )
        with pytest.raises(ValueError, match="disagrees with numeric columns"):
            read_chart(p_bad, b_bad)

    dup_csv = (
        "name,n,stem,Adams filtration,E,H,h0target,P\n"
        "27_20_4,27,20,4,28_20_4,,27_20_5,\n"
        "27_20_4,27,20,4,28_20_4,,27_20_5,\n"
    )
    p_dup, b_dup = _write_and_hash("dup.csv", dup_csv)
    with pytest.raises(ValueError, match="duplicate row name"):
        read_chart(p_dup, b_dup)

    # 2. check_s15_lifting_charts passes on clean tables and rejects all required mutations.
    charts = _synthetic_s15_lifting_charts()
    check_s15_lifting_charts(charts, lifting_result)

    # Change each numeric coordinate individually in memory with name fixed (page E5).
    for col, bad_val in (("n", "15"), ("stem", "34"), ("Adams filtration", "7")):
        c = _synthetic_s15_lifting_charts()
        c[5]["14_33_6_0"][col] = bad_val
        with pytest.raises(ValueError, match="disagrees with numeric columns"):
            check_s15_lifting_charts(c, lifting_result)

    # Omit a named target row.
    for page, omitted in ((5, "27_20_5"), (6, "14_33_6_0"), (4, "15_33_6")):
        c = _synthetic_s15_lifting_charts()
        del c[page][omitted]
        with pytest.raises(AssertionError):
            check_s15_lifting_charts(c, lifting_result)

    # Interchange targets.
    c_swap = _synthetic_s15_lifting_charts()
    c_swap[5]["14_33_5_0"]["E"], c_swap[5]["14_33_5_1"]["E"] = "15_33_5_1", "15_33_5_0"
    with pytest.raises(AssertionError):
        check_s15_lifting_charts(c_swap, lifting_result)

    # Fill a blank exported field.
    for src, col, filled in (
        ("29_19_3", "h0target", "29_19_4"),
        ("14_33_5_1", "h0target", "14_33_6_0"),
        ("14_33_6_0", "E", "15_33_6"),
    ):
        c = _synthetic_s15_lifting_charts()
        c[5][src][col] = filled
        with pytest.raises(AssertionError):
            check_s15_lifting_charts(c, lifting_result)

    # Reuse the page-two suffix 15_33_6_0 on page E4 (updating both row and target).
    c_suf = _synthetic_s15_lifting_charts()
    c_suf[4]["15_33_6_0"] = c_suf[4].pop("15_33_6")
    c_suf[4]["15_33_6_0"]["name"] = "15_33_6_0"
    c_suf[4]["14_33_6_1"]["E"] = "15_33_6_0"
    with pytest.raises(AssertionError):
        check_s15_lifting_charts(c_suf, lifting_result)

    # Nonzero count in E2 for the zero group (29, 19, 4).
    c_z = _synthetic_s15_lifting_charts()
    c_z[2]["29_19_4"] = {
        "name": "29_19_4",
        "n": "29",
        "stem": "19",
        "Adams filtration": "4",
        "E": "",
        "H": "",
        "h0target": "",
        "P": "",
    }
    with pytest.raises(AssertionError):
        check_s15_lifting_charts(c_z, lifting_result)


def test_print_lifting_witnesses_cli_and_optimize_rejection() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    for cmd in (
        [sys.executable, str(repo_root / "experiments" / "sphere_adams_comparison.py"), "--print-lifting-witnesses"],
        [sys.executable, "-m", "experiments.sphere_adams_comparison", "--print-lifting-witnesses"],
    ):
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "Z = RB + d(ST) in C_14(33,5) (6 terms)" in proc.stdout
        assert "V = W + S(RT) + d(SL) in C_14(34,5) with dV = RZ (59 terms)" in proc.stdout
        assert "p = d(S_15 E^2 G) in C_14(33,6) (13 terms)" in proc.stdout
        assert "Q in C_27(21,4) with dQ = L_0 G + RG (16 terms)" in proc.stdout
        assert "Pullback detector S_14(DETECTOR_H14_P) in C_14(33,6) (8 terms)" in proc.stdout

    proc_opt = subprocess.run(
        [sys.executable, "-O", "-m", "experiments.sphere_adams_comparison", "--print-lifting-witnesses"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_opt.returncode != 0
    assert "Verified S^15" not in proc_opt.stdout
    assert "assertions" in (proc_opt.stderr + proc_opt.stdout).lower()
