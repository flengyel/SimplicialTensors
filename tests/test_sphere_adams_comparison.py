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
    BATCH10_PRIMITIVE_Q,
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
    S8_CONTROL_PRIM_LY_RY,
    S15_CONTROL_PRIM_R3_V8,
    SMALL_REALIZATION_SPECS,
    WITNESS_Y,
    S14DirectProductWitnesses,
    S14ExtensionsResult,
    S14ModuleResult,
    S14ProductsResult,
    SparseLambdaE2Summary,
    SparseModuleRow,
    _construct_sparse_dual_basis,
    _expand_sparse_trace,
    _find_primitive_traced,
    _gf2_mat_mul,
    _sparse_elim_traced,
    bidegree,
    build_cyclic_extension_matrices,
    build_matched_block_m_de,
    check_hopf_chain_map,
    check_low_filtration_charts,
    check_right_section_flag_criterion,
    check_s14_module_charts,
    check_s14_products_charts,
    check_s15_lifting_charts,
    check_s16_extension,
    check_simultaneous_section_candidate,
    check_stem33_doubling_charts,
    compute_extension_invariants_matrix,
    compute_functional_witnesses,
    compute_lambda_e2,
    compute_lambda_e2_sparse,
    compute_left_split_normal_form,
    compute_r_flags_and_deltas,
    derivation_D,
    derivation_D_free,
    encode_chain,
    enumerate_all_section_maps,
    equal_mod_boundaries,
    find_boundary_primitive,
    format_s14_extensions_report,
    format_s14_flags_report,
    format_s14_module_report,
    homotopy_J,
    hopf_map,
    hopf_section,
    lambda_basis,
    lambda_differential,
    left_h0,
    lift_socle_flag_automorphism,
    operator_A,
    operator_B,
    rank_with_extra_cycles,
    read_chart,
    read_chart_with_counts,
    recover_quotient_cycles_sparse,
    right_h0,
    run_s14_expensive_modes,
    solve_right_section_linear,
    straightening_relation_free,
    suspend_chain,
    targets,
    theta_map,
    validate_extension_matrices,
    validate_retained_charts,
    validate_socle_flag_automorphism,
    verify_derivation_identities,
    verify_finite_extension_orbits,
    verify_four_small_realizations,
    verify_functional_witnesses,
    verify_homotopy_J_identities,
    verify_hopf_left_h0_identity,
    verify_hopf_section_criterion,
    verify_j1_j2_exhaustive_extensions,
    verify_j1_j2_j3_socle_orbits,
    verify_lambda_low_filtration,
    verify_left_lowering_and_hopf_identities,
    verify_lr_general_relations,
    verify_primitive_witness,
    verify_s14_direct_product_identities,
    verify_s14_flags_full,
    verify_s15_lifting_obstruction,
    verify_s15_odd_sphere_extension,
    verify_small_realization_spec,
    verify_sparse_detector,
    verify_sparse_dual_basis,
    verify_stem33_chain_identities,
    verify_stem33_doubling,
    verify_three_sphere_hopf_submodules,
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
            timeout=240,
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


def test_connecting_map_proof_regression_and_operator_domains(
    stem33_result, lifting_result
) -> None:
    # 1. Batch 11 §2.1: on both 69-term W and 62-term W' = W + d(SL),
    #    U = W + S(RT) satisfies H(dU) = 0, while H(dU + dW) = R^2 u != 0 as chains.
    r2u = right_h0(REP_U, 2)
    s_rt = hopf_section(15, right_h0(REP_T29, 1))
    rz = right_h0(EXPECTED_Z14, 1)
    for w_cand, expected_len, expected_u_prime_len, expected_a_prime_len in (
        (stem33_result.primitive_w, 69, 80, 14),
        (lifting_result.w_prime, 62, 69, 2),
    ):
        assert len(w_cand) == expected_len
        a_cyc = hopf_map(15, w_cand) ^ right_h0(REP_T29, 1)
        assert lambda_differential(a_cyc) == frozenset()
        u_lift = w_cand ^ s_rt
        assert hopf_map(15, u_lift) == a_cyc
        du = lambda_differential(u_lift)
        dw = lambda_differential(w_cand)
        assert du == rz
        assert hopf_map(15, du) == frozenset()
        assert hopf_map(15, du ^ dw) == r2u and r2u == frozenset({(5, 7, 7, 0, 0)})

        # Independence of lift and representative with homogeneous h = (15, 6, 0) in C_29(21, 3):
        # a' = a + dh lies homogeneously in C_29(20, 4), U' = U + d(Sh) lies homogeneously in C_15(34, 5),
        # H_15(U') = a', and dU' = dU = RZ.
        h = frozenset({(15, 6, 0)})
        assert all(len(w) == 3 and sum(w) == 21 and w[0] < 29 for w in h)
        a_prime = a_cyc ^ lambda_differential(h)
        assert len(a_prime) == expected_a_prime_len
        assert all(len(w) == 4 and sum(w) == 20 and w[0] < 29 for w in a_prime)
        u_prime = u_lift ^ lambda_differential(hopf_section(15, h))
        assert len(u_prime) == expected_u_prime_len
        assert all(len(w) == 5 and sum(w) == 34 and w[0] < 15 for w in u_prime)
        assert hopf_map(15, u_prime) == a_prime
        assert lambda_differential(u_prime) == rz

        # Demonstrate explicitly why the old choice h_old = (15, 6) in C_29(21, 2) mixed filtrations:
        # d(S_15(15, 6)) has filtration 4 while U has filtration 5.
        d_s_old = lambda_differential(hopf_section(15, frozenset({(15, 6)})))
        assert {len(w) for w in d_s_old} == {4}
        assert {len(w) for w in (u_lift ^ d_s_old)} == {4, 5}

        # Defining lift S(a) differs from U by a homogeneous chain in C_14(34, 5) so d(Sa) + dU is a C_14 boundary.
        diff_lifts = hopf_section(15, a_cyc) ^ u_lift
        assert hopf_map(15, diff_lifts) == frozenset()
        assert all(len(w) == 5 and sum(w) == 34 and w[0] < 14 for w in diff_lifts)
        assert lambda_differential(diff_lifts) == (lambda_differential(hopf_section(15, a_cyc)) ^ du)

    # 2. Batch 11 §2.2: strict pre-cancellation domain checks on operators with explicit domains.
    with pytest.raises(ValueError, match="not admissible"):
        suspend_chain([(2, 5), (2, 5)], 16)
    with pytest.raises(ValueError, match="first-index bound"):
        suspend_chain([(16, 0), (16, 0)], 16)
    with pytest.raises(ValueError, match="not admissible"):
        hopf_map(16, [(15, 31)])
    with pytest.raises(ValueError, match="not admissible"):
        hopf_map(16, [(15, 31), (15, 31)])
    with pytest.raises(ValueError, match="first-index bound"):
        hopf_map(15, [(15, 0), (15, 0)])
    with pytest.raises(ValueError, match="not admissible"):
        derivation_D([(2, 5), (2, 5)], sphere=10)
    with pytest.raises(ValueError, match="first-index bound"):
        derivation_D([(10, 0), (10, 0)], sphere=10)
    with pytest.raises(ValueError, match="invalid coordinate"):
        derivation_D([(1, False), (1, False)])
    with pytest.raises(ValueError, match="invalid coordinate"):
        derivation_D_free([(-1,), (-1,)])
    for op in (theta_map, operator_A, operator_B, homotopy_J):
        with pytest.raises(ValueError, match="first-index bound"):
            op(3, [(3, 0), (3, 0)])
        with pytest.raises(ValueError, match="not admissible"):
            op(4, [(2, 5), (2, 5)])

    # Legitimate zeros, duplicates, and the unit () remain preserved.
    assert suspend_chain([(0,), (0,)], 1) == frozenset()
    assert suspend_chain([()], 1) == frozenset({()})
    assert hopf_map(1, [(0,)]) == frozenset({()})
    assert hopf_map(2, [()]) == frozenset()
    assert derivation_D([()], sphere=1) == frozenset()
    assert derivation_D([(0,), (0,)], sphere=1) == frozenset()
    assert derivation_D([(0,)], sphere=1) == frozenset({(1,)})
    assert theta_map(3, [()]) == frozenset({(1, 0)})
    assert operator_A(3, [()]) == frozenset({(2,)})
    assert operator_B(3, [()]) == frozenset()
    assert homotopy_J(3, [()]) == frozenset({(1, 1)})


def test_derivation_D_identities_and_suspension_necessity() -> None:
    counts = verify_derivation_identities(include_c14_33_6=False)
    assert counts == (861, 101, 1205, 362, 0)

    # Free descent check at boundary cases e = 0, 1, 2 before any reduction.
    assert straightening_relation_free(0, 0) == frozenset({(0, 1)})
    assert derivation_D_free(straightening_relation_free(0, 0)) == straightening_relation_free(0, 1)
    assert derivation_D_free(straightening_relation_free(0, 1)) == straightening_relation_free(0, 2)
    assert derivation_D_free(straightening_relation_free(1, 2)) == (
        straightening_relation_free(1, 3) ^ straightening_relation_free(2, 0)
    )

    # Necessity of one suspension at x = (1) on S^2: D(1) = (2) leaves C_2 and kills R(1) on S^3.
    d1_val = derivation_D([(1,)], sphere=2)
    assert d1_val == frozenset({(2,)})
    with pytest.raises(ValueError, match="first-index bound"):
        suspend_chain(d1_val, 2)
    assert lambda_differential(d1_val) == suspend_chain(right_h0([(1,)], 1), 3)


def test_homotopy_J_identities_and_missing_bd_negative_control() -> None:
    small_count, c27_count = verify_homotopy_J_identities()
    assert (small_count, c27_count) == (1355, 362)

    # Check both parities explicitly on cycles/noncycles: odd n = 15 (eps = 1) vs even n = 4 (eps = 0).
    j15_g = homotopy_J(15, REP_G27)
    assert hopf_map(15, j15_g) == frozenset()
    assert lambda_differential(j15_g) == left_h0(theta_map(15, REP_G27))

    g4 = frozenset({(3,)})  # cycle in C_5(3, 1), even n = 4 has eps = 0
    assert lambda_differential(g4) == frozenset()
    j4_g = homotopy_J(4, g4)
    th4_g = theta_map(4, g4)
    assert hopf_map(4, j4_g) == frozenset()
    assert lambda_differential(j4_g) == (left_h0(th4_g) ^ right_h0(th4_g, 1))

    # Omitting B_n d fails H_3(J_3(2)) == 0 at noncycle g = (2).
    bad = homotopy_J(3, [(2,)], include_bd=False)
    assert hopf_map(3, bad) == frozenset({(1, 1), (2, 0)})


def test_sparse_engine_cross_check_direct_witnesses_and_negative_controls(
    stem33_result, lifting_result
) -> None:
    # 1. Cross-check sparse ranks, composites, and detectors against existing bitmask solver.
    cross_cases = (
        (27, 20, 4, [REP_G27], REP_G27),
        (27, 20, 5, [right_h0(REP_G27, 1)], right_h0(REP_G27, 1)),
        (29, 19, 3, [REP_U], REP_U),
        (29, 19, 4, [right_h0(REP_U, 1)], None),
        (14, 33, 5, [right_h0(REP_S14_A, 1), EXPECTED_Z14], EXPECTED_Z14),
        (15, 33, 4, [suspend_chain(REP_S14_A, 15), REP_S15_B], REP_S15_B),
    )
    for n, s, f, extras, det_cyc in cross_cases:
        ref = compute_lambda_e2(n, s, f)
        sparse_sum, det, _ = compute_lambda_e2_sparse(
            n, s, f, extra_cycles=extras, build_detector_for=det_cyc
        )
        assert (
            sparse_sum.source_dim,
            sparse_sum.middle_dim,
            sparse_sum.target_dim,
            sparse_sum.rank_in,
            sparse_sum.rank_out,
            sparse_sum.dim_e2,
        ) == (
            ref.source_dim,
            ref.middle_dim,
            ref.target_dim,
            ref.rank_in,
            ref.rank_out,
            ref.dim_e2,
        ), (n, s, f)
        expected_aug = tuple(
            rank_with_extra_cycles(ref, extras[: i + 1]) for i in range(len(extras))
        )
        assert sparse_sum.augmented_ranks == expected_aug
        if det_cyc is not None:
            assert det is not None
            verify_functional_witnesses(ref, [det], [det_cyc])

    # 2. Direct Batch 11 witnesses and three small S^27 acceptance rows.
    direct = verify_s14_direct_product_identities()
    assert len(direct.dg_chain) == 16
    assert len(direct.dg_plus_q) == 4
    assert direct.dg_plus_q_primitive == frozenset({(6, 9, 7), (14, 5, 3)})
    assert len(direct.dp_chain) == 71
    assert len(direct.j15_g_chain) == 18
    assert len(direct.l0_p_chain) == 29
    assert len(direct.detector_r2g) == 41
    assert len(direct.pullback_detector_rp) == 41
    assert len(direct.primitive_y_r3g) > 0
    assert len(direct.primitive_k_r3p) > 0

    # 3. All six Batch 11 §5 negative controls (with decisive §2.3 incoming-column failure):
    # (a) Wrong domain (out-of-sphere or wrong bidegree, even duplicated before XOR).
    with pytest.raises(ValueError, match="first-index bound"):
        verify_sparse_detector(27, 20, 6, [(27, 0, 0, 0, 0, 0), (27, 0, 0, 0, 0, 0)], right_h0(REP_G27, 2))
    with pytest.raises(ValueError, match="in C_27\\(20,6\\)"):
        verify_sparse_detector(27, 20, 6, [(5, 7, 7)], right_h0(REP_G27, 2))

    # (b) Changed primitives fail differential check.
    p = theta_map(15, REP_G27)
    assert lambda_differential(set(direct.j15_g_chain) - {next(iter(direct.j15_g_chain))}) != direct.l0_p_chain
    assert lambda_differential(set(direct.primitive_y_r3g) - {next(iter(direct.primitive_y_r3g))}) != right_h0(REP_G27, 3)
    assert lambda_differential(set(direct.primitive_k_r3p) - {next(iter(direct.primitive_k_r3p))}) != right_h0(p, 3)

    # (c) Decisive incoming-column control (Batch 12 §2.3): deleting (2, 4, 5, 3, 3, 3) from
    #     the 41-coordinate detector for R^2 G STILL pairs to 1 with R^2 G, but fails l D_- = 0
    #     specifically on the incoming column d(2, 4, 5, 4, 6).
    r2g = right_h0(REP_G27, 2)
    assert (2, 4, 5, 3, 3, 3) in direct.detector_r2g
    corrupted_det = set(direct.detector_r2g) - {(2, 4, 5, 3, 3, 3)}
    assert len(corrupted_det & r2g) % 2 == 1
    assert len(corrupted_det & d1((2, 4, 5, 4, 6))) % 2 == 1
    with pytest.raises(AssertionError, match=r"l D_- = 0 on incoming word \(2, 4, 5, 4, 6\)"):
        verify_sparse_detector(27, 20, 6, corrupted_det, r2g)

    # (d) Dependent vector / boundary cannot increase rank or yield a sparse detector.
    dup_sum, _, _ = compute_lambda_e2_sparse(27, 20, 4, extra_cycles=[REP_G27, REP_G27])
    assert dup_sum.augmented_ranks == (83, 83)
    with pytest.raises(AssertionError, match="in im\\(D_-\\)"):
        compute_lambda_e2_sparse(
            27, 21, 4, build_detector_for=direct.dg_plus_q
        )

    # (e) Conflating DG with Batch 10 Q: equal differentials, same length 16, distinct chains!
    assert len(direct.dg_chain) == len(BATCH10_PRIMITIVE_Q) == 16
    assert lambda_differential(direct.dg_chain) == lambda_differential(BATCH10_PRIMITIVE_Q)
    assert direct.dg_chain != BATCH10_PRIMITIVE_Q

    # (f) Zero Hopf class does NOT imply vanishing: H_14(R^2 A) = 0 while [R^2 A] != 0 on S^14(33,6),
    #     and H_14(R^2 p) = d(R^2 DG + Y) is a boundary on S^27(20,7) while R^2 p is nonzero on S^14(33,8).
    r2a = right_h0(REP_S14_A, 2)
    assert hopf_map(14, r2a) == frozenset()
    inc14_6 = lifting_result.incoming_f6[(14, 33, 6)]
    assert rank_with_extra_cycles(inc14_6, [r2a]) == inc14_6.rank_in + 1
    assert lambda_differential(direct.primitive_h14_r2p) == hopf_map(14, right_h0(p, 2))


def _synthetic_s14_products_charts():
    """Ordinary string-valued synthetic E2..E8 tables covering §2.3 and all 11 §6 entries + 6 E2 counts."""
    def make_page(page: int) -> dict[str, dict[str, str]]:
        rows: dict[str, dict[str, str]] = {}

        def row(
            name: str,
            *,
            E: str = "",
            H: str = "",
            h0target: str = "",
            P: str = "",
            drinfo: str = "",
            drtarget: str = "",
        ) -> None:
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
                "drinfo": drinfo,
                "drtarget": drtarget,
            }

        # Extra retained rows to mirror the Batch 10 review page-4 mutations.
        row("15_32_9", drinfo="4" if page == 4 else "", drtarget="15_31_13_0" if page == 4 else "")
        row("15_31_13_0")
        row("10_33_6", h0target="10_33_7_0")
        row("10_33_7_0")

        # Section 6 rows across E2..E8.
        row("27_20_5", E="28_20_5", h0target="27_20_6")
        row("27_20_6", E="28_20_6", h0target="")
        row("28_20_5", E="29_20_5")
        row("28_20_6", E="29_20_6")
        row("29_20_5", P="14_33_7_0")
        row("29_20_6", P="14_33_8" if page == 2 else "")
        row("14_33_6_0", h0target="14_33_7_0")
        row(
            "14_33_7_0",
            H="27_20_6",
            E="",
            h0target="14_33_8" if page == 2 else "",
        )
        if page == 2:
            row("14_33_6_1")
            row("14_33_6_2")
            row("14_33_7_1")
            row("14_33_7_2")
            row("14_33_8")
            row("14_34_6_0", drinfo="2", drtarget="14_33_8")
        return rows

    return {page: make_page(page) for page in range(2, 9)}


def test_strict_targets_retained_row_revalidation_and_s14_products_charts(
    tmp_path: Path,
) -> None:
    # 1. Strict targets(): literal "" is empty, genuine ";" list preserved, lone ";" or empty component rejected.
    assert targets({"h0target": ""}, "h0target") == ()
    assert targets({"h0target": "16_33_4_0"}, "h0target") == ("16_33_4_0",)
    assert targets({"h0target": "16_33_4_0;16_33_4_1"}, "h0target") == ("16_33_4_0", "16_33_4_1")
    for bad_val in (";", ";;", "16_33_4_0;", ";16_33_4_0", "16_33_4_0;;16_33_4_1"):
        with pytest.raises(ValueError, match="empty target component"):
            targets({"h0target": bad_val}, "h0target")

    # 2. read_chart_with_counts returns distinct parsed vs retained counts on string-valued CSV.
    csv_text = (
        "name,n,stem,Adams filtration,E,H,h0target,P,drinfo,drtarget\n"
        "15_31_13_0,15,31,13,,,,,,\n"
        "10_33_6,10,33,6,,,10_33_7_0,,,\n"
        "10_99_1,10,99,1,,,,,,\n"
    )
    csv_path = tmp_path / "E4_76.csv"
    raw = csv_text.encode("utf-8")
    csv_path.write_bytes(raw)
    blob = sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    kept, parsed_count = read_chart_with_counts(csv_path, blob)
    assert parsed_count == 3 and len(kept) == 2

    # 3. Clean synthetic E2..E8 tables pass validate_retained_charts and check_s14_products_charts.
    charts = _synthetic_s14_products_charts()
    counts = validate_retained_charts(charts)
    assert counts[2] == 18 and all(counts[p] == 12 for p in range(3, 9))
    check_s14_products_charts(charts, products=None)

    # Also test numeric E2 multiplicity comparison against a synthetic S14ProductsResult matching the 6 rows.
    mock_rows = {
        (27, 21, 4): SparseLambdaE2Summary(27, 21, 4, 105, 414, 1124, 90, 324, 0, (90,)),
        (27, 20, 6): SparseLambdaE2Summary(27, 20, 6, 1338, 2879, 4885, 968, 1910, 1, (969,)),
        (27, 20, 7): SparseLambdaE2Summary(27, 20, 7, 3557, 6337, 9097, 2400, 3937, 0, (2400,)),
        (14, 33, 6): SparseLambdaE2Summary(14, 33, 6, 5590, 22378, 67513, 4727, 17648, 3, (4728, 4729)),
        (14, 33, 7): SparseLambdaE2Summary(14, 33, 7, 25193, 78774, 197074, 20031, 58740, 3, (20032,)),
        (14, 33, 8): SparseLambdaE2Summary(14, 33, 8, 91441, 236584, 507692, 68798, 167785, 1, (68799,)),
    }
    dummy_direct = S14DirectProductWitnesses(
        small_rows={},
        dg_chain=frozenset(),
        dg_plus_q=frozenset(),
        dg_plus_q_primitive=frozenset(),
        dp_chain=frozenset(),
        j15_g_chain=frozenset(),
        l0_p_chain=frozenset(),
        primitive_y_r3g=frozenset(),
        primitive_h14_r2p=frozenset(),
        primitive_k_r3p=frozenset(),
        detector_r2g=frozenset(),
        pullback_detector_rp=frozenset(),
    )
    mock_products = S14ProductsResult(
        rows=mock_rows,
        direct=dummy_direct,
        detector_rp_direct=frozenset(),
        detector_r2p=frozenset(),
        derivation_counts=(861, 101, 1205, 362, 22378),
        homotopy_counts=(1355, 362),
    )
    check_s14_products_charts(charts, products=mock_products)

    # 4. Batch 11 §2.3 post-parse mutations on page 4 (one change at a time) MUST fail before comparison succeeds.
    c_filt = _synthetic_s14_products_charts()
    c_filt[4]["15_31_13_0"]["Adams filtration"] = "99"
    with pytest.raises(ValueError, match="disagrees with numeric columns"):
        check_s14_products_charts(c_filt, products=mock_products)

    c_stem = _synthetic_s14_products_charts()
    c_stem[4]["10_33_6"]["stem"] = "500"
    with pytest.raises(ValueError, match="disagrees with numeric columns"):
        check_s14_products_charts(c_stem, products=mock_products)

    c_key = _synthetic_s14_products_charts()
    c_key[4]["10_33_6_WRONG_KEY"] = c_key[4].pop("10_33_6")
    with pytest.raises(ValueError, match="disagrees with row\\['name'\\]"):
        check_s14_products_charts(c_key, products=mock_products)

    # 5. Batch 11 §6 field, blank, absence, reused page-2 target, and E2-multiplicity mutations.
    for page, name, col, bad_val in (
        (2, "27_20_5", "h0target", ""),
        (5, "27_20_6", "h0target", "27_20_7"),
        (4, "27_20_5", "E", ""),
        (4, "27_20_6", "E", "28_20_5"),
        (5, "28_20_5", "E", ""),
        (5, "28_20_6", "E", ""),
        (6, "29_20_5", "P", ""),
        (3, "14_33_6_0", "h0target", ""),
        (7, "14_33_7_0", "H", ""),
        (7, "14_33_7_0", "E", "15_33_7"),
        (2, "14_33_7_0", "h0target", ""),
        (2, "29_20_6", "P", ""),
        (2, "14_34_6_0", "drinfo", "3"),
        (2, "14_34_6_0", "drtarget", ""),
        (3, "14_33_7_0", "h0target", "14_33_8"),
        (3, "29_20_6", "P", "14_33_8"),
    ):
        c = _synthetic_s14_products_charts()
        c[page][name][col] = bad_val
        with pytest.raises(AssertionError):
            check_s14_products_charts(c, products=mock_products)

    # Lone semicolon in an exported blank field rejected with ValueError.
    c_semi = _synthetic_s14_products_charts()
    c_semi[5]["27_20_6"]["h0target"] = ";"
    with pytest.raises(ValueError, match="empty target component"):
        check_s14_products_charts(c_semi, products=mock_products)

    # Reusing page-2 target 14_33_8 (with row present) or keeping 14_34_6_0 on page 3 rejected.
    c_reuse = _synthetic_s14_products_charts()
    c_reuse[3]["14_33_8"] = copy.deepcopy(c_reuse[2]["14_33_8"])
    c_reuse[3]["14_33_7_0"]["h0target"] = "14_33_8"
    with pytest.raises(AssertionError):
        check_s14_products_charts(c_reuse, products=mock_products)

    c_keep_src = _synthetic_s14_products_charts()
    c_keep_src[3]["14_34_6_0"] = copy.deepcopy(c_keep_src[2]["14_34_6_0"])
    with pytest.raises(AssertionError, match="14_34_6_0 to be absent"):
        check_s14_products_charts(c_keep_src, products=mock_products)

    c_keep_tgt = _synthetic_s14_products_charts()
    c_keep_tgt[4]["14_33_8"] = copy.deepcopy(c_keep_tgt[2]["14_33_8"])
    with pytest.raises(AssertionError, match="14_33_8 to be absent"):
        check_s14_products_charts(c_keep_tgt, products=mock_products)

    # Mismatched E2 multiplicity for any of the 6 rows rejected when products is passed.
    c_mult = _synthetic_s14_products_charts()
    del c_mult[2]["14_33_6_2"]
    with pytest.raises(AssertionError, match="E2 numeric multiplicity"):
        check_s14_products_charts(c_mult, products=mock_products)


def test_verify_products_optimize_rejection() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc_opt = subprocess.run(
        [sys.executable, "-O", "-m", "experiments.sphere_adams_comparison", "--verify-products"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_opt.returncode != 0
    assert "Verified Batch 11" not in proc_opt.stdout
    assert "assertions" in (proc_opt.stderr + proc_opt.stdout).lower()


def test_verify_sparse_detector_strict_raw_validation_and_edge_cases() -> None:
    # Batch 12 §2.1: doubled wrong-degree words rejected in EACH slot before XOR.
    v = [(1,)]
    for bad in ((0,), (1, 0)):
        u = v + [bad, bad]
        with pytest.raises(ValueError, match="expected \\(1, 1\\)"):
            verify_sparse_detector(2, 1, 1, u, v)
        with pytest.raises(ValueError, match="expected \\(1, 1\\)"):
            verify_sparse_detector(2, 1, 1, v, u)
        # Single bad copy also rejected in each slot.
        with pytest.raises(ValueError, match="expected \\(1, 1\\)"):
            verify_sparse_detector(2, 1, 1, v + [bad], v)
        with pytest.raises(ValueError, match="expected \\(1, 1\\)"):
            verify_sparse_detector(2, 1, 1, v, v + [bad])

    # Wrong sphere bound, inadmissible pairs, negative/bool/float letters rejected before XOR.
    with pytest.raises(ValueError, match="first-index bound"):
        verify_sparse_detector(2, 2, 1, [(2,), (2,)], [(1,)])
    with pytest.raises(ValueError, match="not admissible"):
        verify_sparse_detector(10, 7, 2, [(2, 5), (2, 5)], [(3, 4)])
    with pytest.raises(ValueError, match="invalid coordinate"):
        verify_sparse_detector(2, 1, 1, [(True,), (True,)], v)
    with pytest.raises(ValueError, match="invalid coordinate"):
        verify_sparse_detector(2, 1, 1, v, [(1.0,), (1.0,)])
    with pytest.raises(ValueError, match="invalid coordinate"):
        verify_sparse_detector(2, 1, 1, [(-1,), (-1,)], v)

    # Invalid domain parameters (sphere <= 0, negative stem/filtration, bool/float) and bit type.
    for bad_n in (0, -1, True, 2.0):
        with pytest.raises(ValueError, match="sphere n"):
            verify_sparse_detector(bad_n, 0, 0, [()], [()])  # type: ignore[arg-type]
    for bad_s in (-1, False, 1.0):
        with pytest.raises(ValueError, match="stem"):
            verify_sparse_detector(2, bad_s, 0, [()], [()])  # type: ignore[arg-type]
    for bad_f in (-1, False, 0.0):
        with pytest.raises(ValueError, match="filtration"):
            verify_sparse_detector(2, 0, bad_f, [()], [()])  # type: ignore[arg-type]
    for bad_bit in (True, False, 1.0, 0.0, 2, -1):
        with pytest.raises(ValueError, match="expected_value"):
            verify_sparse_detector(2, 1, 1, v, v, expected_value=bad_bit)  # type: ignore[arg-type]

    # Valid edge cases: iterators, unit () in (n >= 1, 0, 0) with empty filtration-0 source,
    # zero chains, and legitimate repetitions.
    assert verify_sparse_detector(1, 0, 0, (w for w in [()]), (w for w in [()])) == frozenset({()})
    assert verify_sparse_detector(2, 1, 1, (w for w in [(1,)]), (w for w in [(1,)])) == frozenset({(1,)})
    assert verify_sparse_detector(2, 1, 1, iter([]), iter([]), expected_value=0) == frozenset()
    assert verify_sparse_detector(2, 1, 1, [(1,), (1,)], [(1,)], expected_value=0) == frozenset()
    assert verify_sparse_detector(2, 1, 1, [(1,)], [(1,), (1,)], expected_value=0) == frozenset({(1,)})


def test_lr_general_relations_commutation_and_both_parities() -> None:
    comm_count, parity_checks = verify_lr_general_relations()
    assert comm_count == 1205
    assert parity_checks >= 15


def test_sparse_basis_recovery_traced_dependencies_duals_and_section_negatives() -> None:
    # 1. Basis recovery via nonpivot outgoing elimination on real computed spaces.
    for n, s, f, expected_dim in (
        (14, 33, 4, 1),
        (14, 33, 5, 2),
        (27, 20, 4, 1),
        (27, 20, 5, 1),
    ):
        summary, cycles = recover_quotient_cycles_sparse(n, s, f)
        ref = compute_lambda_e2(n, s, f)
        assert summary.dim_e2 == ref.dim_e2 == expected_dim
        assert (summary.rank_in, summary.rank_out) == (ref.rank_in, ref.rank_out)
        assert len(cycles) == expected_dim
        for cyc in cycles:
            assert lambda_differential(cyc) == frozenset()
        assert rank_with_extra_cycles(ref, cycles) == ref.rank_in + expected_dim

    # 2. Nontrivial sparse dependency trace (cascading reduction, nested parity cancellation, S^2 swap control).
    pivs_syn, log_syn, deps_syn = _sparse_elim_traced([{0}, {0, 1}, {1, 2}, {2}])
    assert len(pivs_syn) == 3 and len(deps_syn) == 1
    dep_col, used = deps_syn[0]
    assert dep_col == 3
    expanded = sorted([dep_col] + _expand_sparse_trace(used, log_syn))
    assert expanded == [0, 1, 2, 3]

    # Batch 14 §2.4 nested cancellation with maximum pivots: [{2}, {2,1}, {2,0}, {1,0}].
    # col0={2} -> piv 2 (log ()); col1={2,1} reduces via col0 -> piv 1 (log (0,));
    # col2={2,0} reduces via col0 -> piv 0 (log (0,));
    # col3={1,0} reduces via col1 then col2 -> dep (3, (1, 2)); expanding (1, 2) enters creator 0 twice and cancels!
    pivs_cancel, log_cancel, deps_cancel = _sparse_elim_traced([{2}, {2, 1}, {2, 0}, {1, 0}])
    assert len(pivs_cancel) == 3
    assert log_cancel == [(), (0,), (0,), (1, 2)]
    assert deps_cancel == [(3, (1, 2))]
    dep_c, used_c = deps_cancel[0]
    expanded_c = _expand_sparse_trace(used_c, log_cancel)
    assert expanded_c == [2, 1]
    assert sorted([dep_c] + expanded_c) == [1, 2, 3]

    # Batch 13 §2.3 S^2 traced primitive control: (1,1,2) -> (1,1,1,0) and (1,2,1) -> 0.
    # Build trace, solve nonzero target, then swap source list AFTER tracing and demand redifferentiation failure.
    s2_src = [(1, 1, 2), (1, 2, 1)]
    assert d1((1, 1, 2)) == frozenset({(1, 1, 1, 0)})
    assert d1((1, 2, 1)) == frozenset()
    s2_mid = list(lambda_basis(2, 3, 4))
    s2_mid_idx = {w: i for i, w in enumerate(s2_mid)}
    s2_pivs, s2_log, _ = _sparse_elim_traced({s2_mid_idx[t] for t in d1(w)} for w in s2_src)
    s2_target = frozenset({(1, 1, 1, 0)})
    s2_prim = _find_primitive_traced(2, 3, 4, s2_target, s2_src, s2_mid_idx, s2_pivs, s2_log)
    assert s2_prim == frozenset({(1, 1, 2)})
    swapped_src = [s2_src[1], s2_src[0]]
    with pytest.raises(AssertionError, match="Traced primitive failed redifferentiation"):
        _find_primitive_traced(2, 3, 4, s2_target, swapped_src, s2_mid_idx, s2_pivs, s2_log)

    # Real traced primitive on (27, 20, 7) for R^3 G:
    src27 = list(lambda_basis(27, 21, 6))
    mid27 = list(lambda_basis(27, 20, 7))
    mid27_idx = {w: i for i, w in enumerate(mid27)}
    pivs27, log27, _ = _sparse_elim_traced({mid27_idx[t] for t in d1(w)} for w in src27)
    r3g = right_h0(REP_G27, 3)
    prim_y = _find_primitive_traced(27, 20, 7, r3g, src27, mid27_idx, pivs27, log27)
    assert prim_y is not None and len(prim_y) == 43
    assert lambda_differential(prim_y) == r3g
    # Corrupted primitive fails redifferentiation.
    bad_y = set(prim_y) - {next(iter(prim_y))}
    assert lambda_differential(bad_y) != r3g

    # 3. Dual basis construction and negative controls on real space C_14(33, 5) with [RA, Z].
    # Also confirm dual verifier checks supplied families only (empty family accepted; caller checks dim).
    assert verify_sparse_dual_basis(2, 1, 1, [], []) == ((), ())
    d14_5 = compute_lambda_e2(14, 33, 5)
    pivs14_5 = {p: set(idx for idx in range(d14_5.middle_dim) if (mask >> idx) & 1) for p, mask in d14_5.incoming_pivots.items()}
    ra14 = right_h0(REP_S14_A, 1)
    duals14_5, pairing14_5 = _construct_sparse_dual_basis(
        pivs14_5, list(d14_5.middle_basis), d14_5.middle_index, [ra14, EXPECTED_Z14], 14, 33, 5
    )
    assert pairing14_5 == ((1, 0), (0, 1))

    # Dependent basis columns rejected.
    with pytest.raises(AssertionError, match="dependent modulo"):
        _construct_sparse_dual_basis(
            pivs14_5, list(d14_5.middle_basis), d14_5.middle_index, [ra14, ra14], 14, 33, 5
        )
    # Wrong-degree doubled word rejected by verify_sparse_dual_basis before XOR.
    with pytest.raises(ValueError, match="expected \\(33, 5\\)"):
        verify_sparse_dual_basis(
            14, 33, 5, [list(duals14_5[0]) + [(1,), (1,)], duals14_5[1]], [ra14, EXPECTED_Z14]
        )
    # Corrupted pairing matrix (swapped duals) rejected.
    with pytest.raises(AssertionError, match="pairing\\[0\\]\\[0\\] = 0"):
        verify_sparse_dual_basis(14, 33, 5, [duals14_5[1], duals14_5[0]], [ra14, EXPECTED_Z14])
    # Corrupted detector (deleting a word that breaks l D_- = 0) rejected on incoming column.
    bad_f0 = None
    for w in sorted(duals14_5[0]):
        cand = set(duals14_5[0]) - {w}
        if (len(cand & ra14) % 2 == 1) and (len(cand & EXPECTED_Z14) % 2 == 0):
            bad_f0 = cand
            break
    assert bad_f0 is not None
    with pytest.raises(AssertionError, match="failed l_i D_- = 0"):
        verify_sparse_dual_basis(14, 33, 5, [bad_f0, duals14_5[1]], [ra14, EXPECTED_Z14])

    # 4. Batch 13 §2.3 strong product controls via the 41-coord pulled-back detector:
    #    pairings on L_0 p (0) and R p (1), forcing BOTH wrong bits through verify_sparse_detector;
    #    separately check LG != RG as chains while d(DG) = LG + RG.
    direct = verify_s14_direct_product_identities()
    p = theta_map(15, REP_G27)
    lp = left_h0(p)
    rp = right_h0(p, 1)
    assert len(direct.pullback_detector_rp) == 41
    verify_sparse_detector(14, 33, 7, direct.pullback_detector_rp, lp, expected_value=0)
    verify_sparse_detector(14, 33, 7, direct.pullback_detector_rp, rp, expected_value=1)
    with pytest.raises(AssertionError, match="pairing with cycle was 0, expected 1"):
        verify_sparse_detector(14, 33, 7, direct.pullback_detector_rp, lp, expected_value=1)
    with pytest.raises(AssertionError, match="pairing with cycle was 1, expected 0"):
        verify_sparse_detector(14, 33, 7, direct.pullback_detector_rp, rp, expected_value=0)
    assert left_h0(REP_G27) != right_h0(REP_G27, 1)
    assert lambda_differential(direct.dg_chain) == (left_h0(REP_G27) ^ right_h0(REP_G27, 1))

    # 5. Purported simultaneous section candidates on M = <x, y, rx, ry, t> fail for the exact intended reason.
    left_m = (
        (0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0),
        (0, 1, 0, 0, 0),
        (0, 0, 0, 1, 0),
    )
    right_m = (
        (0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0),
        (0, 1, 0, 0, 0),
        (0, 0, 1, 1, 0),
    )
    # Non-lift y fails Hopf lift check.
    with pytest.raises(AssertionError, match="does not lift"):
        check_simultaneous_section_candidate((0, 1, 0, 0, 0), left_m=left_m, right_m=right_m)
    # Right section x + y kills r^2 but fails induced left-linearity l(x + y) = ry != 0.
    with pytest.raises(AssertionError, match="induced left-linearity"):
        check_simultaneous_section_candidate((1, 1, 0, 0, 0), left_m=left_m, right_m=right_m)
    # Left-killed lift x has l(x) = 0 but fails r^2(x) = t != 0.
    with pytest.raises(AssertionError, match="violates r\\^2 = 0"):
        check_simultaneous_section_candidate((1, 0, 0, 0, 0), left_m=left_m, right_m=right_m)
    # Exhaustive check of all 8 lifts in x + ker(H_14|_M) (no grading assumed):
    # l(x + c_y y + c_ry ry + c_t t) = c_y ry + c_ry t, while r^2(w) = (1 + c_y) t.
    for c_y in (0, 1):
        for c_ry in (0, 1):
            for c_t in (0, 1):
                pattern = (
                    "induced left-linearity"
                    if (c_y == 1 or c_ry == 1)
                    else "violates r\\^2 = 0"
                )
                with pytest.raises(AssertionError, match=pattern):
                    check_simultaneous_section_candidate(
                        (1, c_y, 0, c_ry, c_t), left_m=left_m, right_m=right_m
                    )


def _synthetic_s14_module_charts():
    """Ordinary string-valued synthetic E2..E8 tables covering Batch 12 §6 rows, labels, and E2 counts."""
    def make_page(page: int) -> dict[str, dict[str, str]]:
        rows: dict[str, dict[str, str]] = {}

        def row(
            name: str,
            *,
            label: str = "",
            E: str = "",
            H: str = "",
            h0target: str = "",
            P: str = "",
            drinfo: str = "",
            drtarget: str = "",
        ) -> None:
            n_val, s_val, f_val = bidegree(name)
            rows[name] = {
                "name": name,
                "n": str(n_val),
                "stem": str(s_val),
                "Adams filtration": str(f_val),
                "label": label,
                "E": E,
                "H": H,
                "h0target": h0target,
                "P": P,
                "drinfo": drinfo,
                "drtarget": drtarget,
            }

        row("14_33_4")
        row("14_33_5_0")
        row("14_33_5_1")
        row("14_33_6_0")
        row("14_33_6_1", label="9 2 3 5 7 7", h0target="", H="")
        row("14_33_7_0")
        if page == 2:
            row(
                "14_33_6_2",
                label="12 3 5 7 3 3",
                h0target="14_33_7_1",
                H="",
                E="15_33_6_1",
                drinfo="2",
                drtarget="14_32_8_0",
            )
            row(
                "14_33_7_1",
                label="10 2 3 5 7 3 3",
                h0target="14_33_8",
                H="",
                E="15_33_7_0",
                drinfo="2",
                drtarget="14_32_9_0",
            )
            row(
                "14_33_7_2",
                label="5 5 3 6 6 5 3",
                h0target="",
                H="",
                E="15_33_7_1",
                drinfo="",
                drtarget="",
            )
            row("14_33_8")
            row("15_33_6_1")
            row("15_33_7_0")
            row("15_33_7_1")
            row("14_32_8_0")
            row("14_32_9_0")
        else:
            row(
                "14_33_7_1",
                label="5 5 3 6 6 5 3",
                h0target="",
                H="",
                E="15_33_7",
                drinfo="",
                drtarget="",
            )
            row("15_33_7")
        return rows

    return {page: make_page(page) for page in range(2, 9)}


def test_s14_module_charts_and_regressions() -> None:
    charts = _synthetic_s14_module_charts()
    check_s14_module_charts(charts, module_result=None)

    # Mock S14ModuleResult matching all 5 E2 multiplicities (1, 2, 3, 3, 1).
    mock_rows = {
        (14, 33, 4): SparseModuleRow(SparseLambdaE2Summary(14, 33, 4, 86, 865, 4700, 84, 780, 1, (85,)), (), (), ()),
        (14, 33, 5): SparseModuleRow(SparseLambdaE2Summary(14, 33, 5, 902, 5138, 19788, 818, 4318, 2, (819, 820)), (), (), ()),
        (14, 33, 6): SparseModuleRow(SparseLambdaE2Summary(14, 33, 6, 5590, 22378, 67513, 4727, 17648, 3, (4728, 4729, 4730)), (), (), ()),
        (14, 33, 7): SparseModuleRow(SparseLambdaE2Summary(14, 33, 7, 25193, 78774, 197074, 20031, 58740, 3, (20032, 20033, 20034)), (), (), ()),
        (14, 33, 8): SparseModuleRow(SparseLambdaE2Summary(14, 33, 8, 91441, 236584, 507692, 68798, 167785, 1, (68799,)), (), (), ()),
    }
    dummy_direct = S14DirectProductWitnesses(
        small_rows={},
        dg_chain=frozenset(),
        dg_plus_q=frozenset(),
        dg_plus_q_primitive=frozenset(),
        dp_chain=frozenset(),
        j15_g_chain=frozenset(),
        l0_p_chain=frozenset(),
        primitive_y_r3g=frozenset(),
        primitive_h14_r2p=frozenset(),
        primitive_k_r3p=frozenset(),
        detector_r2g=frozenset(),
        pullback_detector_rp=frozenset(),
    )
    mock_mod = S14ModuleResult(
        rows=mock_rows,
        basis_labels=(),
        cycle_c=frozenset(),
        cycle_b=frozenset(),
        primitive_r3a=frozenset(),
        primitive_r2c_r2p=frozenset(),
        primitive_rb=frozenset(),
        primitive_v_rz=frozenset(),
        derivation_primitives={},
        left_matrix=(),
        right_matrix=(),
        perfect_pairing=(),
        perfect_pairing_rank=5,
        socle_basis=(),
        hopf_kernel_basis=(),
        right_section_image_rg=(),
        checked_ungraded_lifts=8,
        lr_commutation_count=1205,
        small_homology_parity_checks=15,
        direct_products=dummy_direct,
    )
    check_s14_module_charts(charts, module_result=mock_mod)

    # Field mutations: changed label, differential target, drinfo, blank H/h0target/drtarget, 14_33_6_1 blanks.
    for page, name, col, bad_val in (
        (2, "14_33_6_2", "label", "12 3 5 7 3 4"),
        (2, "14_33_6_2", "drinfo", "3"),
        (2, "14_33_6_2", "H", "27_20_5"),
        (2, "14_33_7_1", "drtarget", ""),
        (2, "14_33_7_2", "h0target", "14_33_8"),
        (2, "14_33_7_2", "drinfo", "2"),
        (3, "14_33_7_1", "label", "10 2 3 5 7 3 3"),
        (4, "14_33_6_1", "h0target", "14_33_7_0"),
        (5, "14_33_6_1", "H", "27_20_5"),
    ):
        c = _synthetic_s14_module_charts()
        c[page][name][col] = bad_val
        with pytest.raises(AssertionError):
            check_s14_module_charts(c, module_result=mock_mod)

    # Batch 13 §2.2: Check precise failure of mutated 14_33_6_2.drtarget.
    c_drt = _synthetic_s14_module_charts()
    c_drt[2]["14_33_6_2"]["drtarget"] = "14_32_8_1"
    with pytest.raises(
        AssertionError,
        match=r"14_33_6_2\.drtarget = \('14_32_8_1',\), expected \('14_32_8_0',\)",
    ):
        check_s14_module_charts(c_drt, module_result=mock_mod)

    # Batch 13 §2.2: Keep 15_33_7 AND add 15_33_7_1 on page 3; unmodified arrow passes,
    # then changing ONLY 14_33_7_1.E to 15_33_7_1 triggers the map diagnostic (not missing row).
    c_both = _synthetic_s14_module_charts()
    c_both[3]["15_33_7_1"] = {
        "name": "15_33_7_1",
        "n": "15",
        "stem": "33",
        "Adams filtration": "7",
        "label": "",
        "E": "",
        "H": "",
        "h0target": "",
        "P": "",
        "drinfo": "",
        "drtarget": "",
    }
    check_s14_module_charts(c_both, module_result=mock_mod)
    c_both[3]["14_33_7_1"]["E"] = "15_33_7_1"
    with pytest.raises(
        AssertionError,
        match=r"14_33_7_1\.E = \('15_33_7_1',\), expected \('15_33_7',\)",
    ):
        check_s14_module_charts(c_both, module_result=mock_mod)

    # Preserve missing-row test separately.
    c_missing = _synthetic_s14_module_charts()
    del c_missing[3]["15_33_7"]
    with pytest.raises(AssertionError, match="missing row 15_33_7"):
        check_s14_module_charts(c_missing, module_result=mock_mod)

    # Retaining 14_33_6_2 or 14_33_7_2 on page 3 rejected.
    for kept_name in ("14_33_6_2", "14_33_7_2"):
        c_keep = _synthetic_s14_module_charts()
        c_keep[3][kept_name] = copy.deepcopy(c_keep[2][kept_name])
        with pytest.raises(AssertionError, match=f"{kept_name} to be absent"):
            check_s14_module_charts(c_keep, module_result=mock_mod)

    # Mismatched E2 multiplicity rejected when module_result is passed.
    c_mult = _synthetic_s14_module_charts()
    del c_mult[2]["14_33_5_1"]
    with pytest.raises(AssertionError, match="E2 numeric multiplicity"):
        check_s14_module_charts(c_mult, module_result=mock_mod)


def test_module_formatter_completeness_and_shared_row8_coordinator() -> None:
    # Batch 13 §2.1: Exercise format_s14_module_report on a bounded fixture checking all 10 bases,
    # filtration-6 order (p, c, R^2 A), all verified primitives, duals, matrices, and 8 lift diagnostics.
    fake_rows = {
        (14, 33, 4): SparseModuleRow(
            SparseLambdaE2Summary(14, 33, 4, 86, 865, 4700, 84, 780, 1, (85,)),
            (frozenset({(12, 7, 7, 7)}),),
            (frozenset({(12, 7, 7, 7)}),),
            ((1,),),
        ),
        (14, 33, 5): SparseModuleRow(
            SparseLambdaE2Summary(14, 33, 5, 902, 5138, 19788, 818, 4318, 2, (819, 820)),
            (frozenset({(12, 7, 7, 7, 0)}), frozenset({(11, 3, 5, 7, 7)})),
            (frozenset({(12, 7, 7, 7, 0)}), frozenset({(11, 3, 5, 7, 7)})),
            ((1, 0), (0, 1)),
        ),
        (14, 33, 6): SparseModuleRow(
            SparseLambdaE2Summary(14, 33, 6, 5590, 22378, 67513, 4727, 17648, 3, (4728, 4729, 4730)),
            (
                frozenset({(13, 4, 7, 3, 3, 3)}),
                frozenset({(12, 3, 5, 7, 3, 3)}),
                frozenset({(12, 7, 7, 7, 0, 0)}),
            ),
            (
                frozenset({(13, 4, 7, 3, 3, 3)}),
                frozenset({(12, 3, 5, 7, 3, 3)}),
                frozenset({(12, 7, 7, 7, 0, 0)}),
            ),
            ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ),
        (14, 33, 7): SparseModuleRow(
            SparseLambdaE2Summary(14, 33, 7, 25193, 78774, 197074, 20031, 58740, 3, (20032, 20033, 20034)),
            (
                frozenset({(13, 4, 7, 3, 3, 3, 0)}),
                frozenset({(12, 3, 5, 7, 3, 3, 0)}),
                frozenset({(5, 5, 3, 6, 6, 5, 3)}),
            ),
            (
                frozenset({(13, 4, 7, 3, 3, 3, 0)}),
                frozenset({(12, 3, 5, 7, 3, 3, 0)}),
                frozenset({(5, 5, 3, 6, 6, 5, 3)}),
            ),
            ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ),
        (14, 33, 8): SparseModuleRow(
            SparseLambdaE2Summary(14, 33, 8, 91441, 236584, 507692, 68798, 167785, 1, (68799,)),
            (frozenset({(13, 4, 7, 3, 3, 3, 0, 0)}),),
            (frozenset({(13, 4, 7, 3, 3, 3, 0, 0)}),),
            ((1,),),
        ),
    }
    fake_direct = S14DirectProductWitnesses(
        small_rows={},
        dg_chain=frozenset({(3, 5, 9, 4)}),
        dg_plus_q=frozenset({(3, 6, 5, 7)}),
        dg_plus_q_primitive=frozenset({(6, 9, 7)}),
        dp_chain=frozenset({(7, 6, 3, 5, 9, 4)}),
        j15_g_chain=frozenset({(7, 7, 3, 5, 9, 3)}),
        l0_p_chain=frozenset({(4, 3, 6, 3, 5, 9, 3)}),
        primitive_y_r3g=frozenset({(3, 5, 9, 3, 1, 0)}),
        primitive_h14_r2p=frozenset({(3, 5, 9, 4, 0, 0)}),
        primitive_k_r3p=frozenset({(12, 5, 3, 3, 3, 3, 3, 2)}),
        detector_r2g=frozenset({(2, 4, 5, 3, 3, 3)}),
        pullback_detector_rp=frozenset({(13, 2, 4, 5, 3, 3, 3)}),
    )
    lifts = tuple(
        (
            (1, cy, 0, cry, ct),
            (0, 0, 0, cy, cry),
            (0, 0, 0, 0, 1 ^ cy),
        )
        for cy in (0, 1)
        for cry in (0, 1)
        for ct in (0, 1)
    )
    fake_mod = S14ModuleResult(
        rows=fake_rows,
        basis_labels=("a", "ra", "z", "x", "y", "r2a", "rx", "ry", "u", "t"),
        cycle_c=frozenset({(12, 3, 5, 7, 3, 3)}),
        cycle_b=frozenset({(5, 5, 3, 6, 6, 5, 3)}),
        primitive_r3a=frozenset({(3, 2, 4, 7, 11, 7)}),
        primitive_r2c_r2p=frozenset({(2, 1, 2, 4, 7, 11, 7)}),
        primitive_rb=frozenset({(1, 1, 2, 4, 8, 11, 7)}),
        primitive_v_rz=frozenset({(6, 9, 11, 7, 1)}),
        derivation_primitives={
            "A": frozenset({(8, 7, 11, 8)}),
            "Z": frozenset({(6, 9, 11, 7, 1)}),
            "c": frozenset({(2, 3, 5, 9, 7, 8)}),
            "b": frozenset({(1, 2, 3, 6, 7, 7, 8)}),
        },
        left_matrix=tuple(tuple(0 for _ in range(10)) for _ in range(10)),
        right_matrix=tuple(tuple(0 for _ in range(10)) for _ in range(10)),
        perfect_pairing=tuple(tuple(1 if i == j else 0 for j in range(5)) for i in range(5)),
        perfect_pairing_rank=5,
        socle_basis=((0, 0, 0, 0, 1),),
        hopf_kernel_basis=((0, 1, 0, 0, 0), (0, 0, 0, 1, 0), (0, 0, 0, 0, 1)),
        right_section_image_rg=(1, 1, 0, 0, 0),
        checked_ungraded_lifts=8,
        lr_commutation_count=1205,
        small_homology_parity_checks=30,
        direct_products=fake_direct,
        lift_diagnostics=lifts,
        primitive_w_r2b=frozenset({(14, 5, 7, 7, 1)}),
    )
    rendered = format_s14_module_report(fake_mod)
    for snippet in (
        "(14, 33, 4)[0] a [A]",
        "(14, 33, 5)[0] ra [RA]",
        "(14, 33, 5)[1] z [Z]",
        "(14, 33, 6)[0] x [p]",
        "(14, 33, 6)[1] y [c]",
        "(14, 33, 6)[2] r2a [R^2 A]",
        "(14, 33, 7)[0] rx [Rp]",
        "(14, 33, 7)[1] ry [Rc]",
        "(14, 33, 7)[2] u [b]",
        "(14, 33, 8)[0] t [R^2 p]",
        "Rechecked V in C_14(34,5) with dV = RZ (1 terms): [(6, 9, 11, 7, 1)]",
        "DG in C_27(21,4)",
        "Y in C_27(21,6)",
        "R^2 DG + Y in C_27(21,6)",
        "R^0 J_15 G in C_14(34,6)",
        "R^1 J_15 G in C_14(34,7)",
        "R^2 J_15 G in C_14(34,8)",
        "K = A_15(R^3 G) + d(A_15 Y) in C_14(34,8)",
        "w=[1, 0, 0, 0, 0]: l(w)=[0, 0, 0, 0, 0], r^2(w)=[0, 0, 0, 0, 1]",
        "w=[1, 1, 0, 0, 0]: l(w)=[0, 0, 0, 1, 0], r^2(w)=[0, 0, 0, 0, 0]",
        "W in C_15(34,5) with dW = R^2 B (1 terms): [(14, 5, 7, 7, 1)]",
        "Q in C_27(21,4) with dQ = L_0 G + RG (16 terms):",
        "Primitive for DG + Q in C_27(22,3) with d(prim) = DG + Q (1 terms): [(6, 9, 7)]",
        "R DG in C_27(21,5) with d(R DG) = R L_0 G + R^2 G (1 terms): [(3, 5, 9, 4, 0)]",
        "R DA in C_14(34,5) with d(R DA) = L_0(RA) + R^2 A (1 terms): [(8, 7, 11, 8, 0)]",
        "R^2 DA in C_14(34,6) with d(R^2 DA) = L_0(R^2 A) + R^3 A (1 terms): [(8, 7, 11, 8, 0, 0)]",
        "R Dc in C_14(34,7) with d(R Dc) = L_0(Rc) + R^2 c (1 terms): [(2, 3, 5, 9, 7, 8, 0)]",
        "Db + prim_Rb in C_14(34,7) with d(Db + prim_Rb) = L_0 b (2 terms):",
        "DZ + V in C_14(34,5) with d(DZ + V) = L_0 Z (0 terms): []",
        "R^2 DA + prim_R3A in C_14(34,6) with d(R^2 DA + prim_R3A) = L_0(R^2 A) (2 terms):",
    ):
        assert snippet in rendered, snippet
    assert rendered.index("(14, 33, 6)[0] x [p]") < rendered.index("(14, 33, 6)[1] y [c]")
    assert rendered.index("(14, 33, 6)[1] y [c]") < rendered.index("(14, 33, 6)[2] r2a [R^2 A]")

    # Batch 13 §2.4: Bounded call-count test confirming row 8 is solved ONCE when all expensive flags are requested.
    calls = {"row8_solves": 0, "products_shared": False, "extensions_shared": False}

    def fake_mod_fn():
        calls["row8_solves"] += 1
        return fake_mod

    def fake_prod_fn(*, shared_row8=None, shared_direct=None):
        if shared_row8 is None:
            calls["row8_solves"] += 1
        else:
            calls["products_shared"] = True
            assert shared_row8 is fake_mod.rows[(14, 33, 8)]
            assert shared_direct is fake_mod.direct_products
        return S14ProductsResult(
            rows={(14, 33, 8): fake_mod.rows[(14, 33, 8)].summary},
            direct=fake_direct,
            detector_rp_direct=frozenset(),
            detector_r2p=fake_mod.rows[(14, 33, 8)].dual_functionals[0],
            derivation_counts=(861, 101, 1205, 362, 22378),
            homotopy_counts=(1355, 362),
        )

    def fake_ext_fn(*, module_result=None):
        if module_result is None:
            calls["row8_solves"] += 1
        else:
            calls["extensions_shared"] = True
            assert module_result is fake_mod
        return "MOCK_EXT"

    def fake_flags_fn(*, module_result=None):
        if module_result is not None:
            calls["flags_shared"] = True
            assert module_result is fake_mod
        return "MOCK_FLAGS"

    # Combined run: all four flags share ONE row-8 solve.
    prods, mod, exts, flgs = run_s14_expensive_modes(
        verify_products=True,
        verify_module=True,
        verify_extensions=True,
        verify_flags=True,
        products_fn=fake_prod_fn,
        module_fn=fake_mod_fn,
        extensions_fn=fake_ext_fn,
        flags_fn=fake_flags_fn,
    )
    assert prods is not None and mod is not None and exts == "MOCK_EXT" and flgs == "MOCK_FLAGS"
    assert calls["row8_solves"] == 1
    assert calls["products_shared"] is True
    assert calls["extensions_shared"] is True
    assert calls["flags_shared"] is True

    # Standalone --verify-flags must NOT invoke the expensive stem-33 module solver!
    standalone_calls = {"mod": 0, "flags_got_none": False}

    def _never_mod():
        standalone_calls["mod"] += 1
        raise AssertionError("Standalone --verify-flags should not solve stem 33")

    def _standalone_flags(*, module_result=None):
        standalone_calls["flags_got_none"] = module_result is None
        return "STANDALONE_FLAGS"

    p0, m0, e0, f0 = run_s14_expensive_modes(
        verify_flags=True,
        module_fn=_never_mod,
        flags_fn=_standalone_flags,
    )
    assert (p0, m0, e0, f0) == (None, None, None, "STANDALONE_FLAGS")
    assert standalone_calls == {"mod": 0, "flags_got_none": True}


def test_verify_module_optimize_rejection() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc_opt = subprocess.run(
        [sys.executable, "-O", "-m", "experiments.sphere_adams_comparison", "--verify-module"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_opt.returncode != 0
    assert "Verified" not in proc_opt.stdout
    assert "assertions" in (proc_opt.stderr + proc_opt.stdout).lower()


def test_left_lowering_second_hopf_and_small_homology_identities() -> None:
    res = verify_left_lowering_and_hopf_identities()
    assert res.chain_word_count == 1205
    assert res.second_hopf_count == 1355
    assert res.homology_source_count == 30
    assert res.sharp_l2 == frozenset({(1, 1)})
    assert res.l_2_4 == frozenset({(1, 2, 3)})
    assert res.h2_p3_unit == frozenset({(0,)})
    # Sharpness: L(2) = (1, 1) lies in C_2 but NOT in C_1.
    with pytest.raises(ValueError, match="first-index bound"):
        suspend_chain(res.sharp_l2, 1)


def test_finite_extension_orbits_and_negative_controls() -> None:
    orbits = verify_finite_extension_orbits()
    assert len(orbits) == 4
    for d, oc in zip((1, 2, 3, 4), orbits):
        assert oc.d == d
        assert oc.total_pairs == 256
        assert oc.compatible_pairs == 64
        assert oc.orbit_count == 16
        assert oc.orbit_sizes == (4,) * 16
        assert (oc.right_section_orbits, oc.left_section_orbits, oc.simultaneous_section_orbits) == (4, 4, 1)

    r_k = (
        (0, 0, 0, 0),
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 0, 0),
    )
    # Non-bits rejected.
    with pytest.raises(ValueError, match="exact bits"):
        build_cyclic_extension_matrices(r_k, 1, (True, 0, 0, 0), (0, 0, 0, 0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exact bits"):
        build_cyclic_extension_matrices(r_k, 1, (2, 0, 0, 0), (0, 0, 0, 0))
    with pytest.raises(ValueError, match="exact int >= 1"):
        build_cyclic_extension_matrices(r_k, 0, (0, 0, 0, 0), (0, 0, 0, 0))
    # Incompatible pair rejected.
    with pytest.raises(ValueError, match="Incompatible extension pair"):
        build_cyclic_extension_matrices(r_k, 2, (1, 0, 0, 0), (0, 0, 0, 0))
    # Wrong degree lengths rejected.
    lv, rv, qm, ri = build_cyclic_extension_matrices(r_k, 1, (0, 0, 0, 1), (0, 0, 0, 0))
    with pytest.raises(ValueError, match="must match dim_v=5 and dim_i=1"):
        enumerate_all_section_maps(lv, rv, qm, ri, degrees_v=(1, 2), degrees_i=(1,))
    # Corrupted matrix failing l^2 = lr rejected with specific ValueError.
    bad_lv = ((0, 1), (1, 0))
    bad_rv = ((0, 0), (0, 0))
    with pytest.raises(ValueError, match="violates algebra relation l_V\\^2 = l_V r_V"):
        compute_extension_invariants_matrix(bad_lv, bad_rv, ((0, 1),), ((0,),))

    # Batch 14 §2.2: Strict matrix & grading validation BEFORE counting or computing invariants.
    # 1. Degree-preserving l w = k counterexample from Batch 13 review (basis (k, w), q=(0,1), degrees (1,1) and (1,)).
    l_deg0 = ((0, 1), (0, 0))
    z2 = ((0, 0), (0, 0))
    q_kw = ((0, 1),)
    z1 = ((0,),)
    for fn in (validate_extension_matrices, compute_extension_invariants_matrix, enumerate_all_section_maps):
        with pytest.raises(ValueError, match="Left action l_V is not degree 1"):
            fn(l_deg0, z2, q_kw, z1, degrees_v=(1, 1), degrees_i=(1,))
    # Same extension with valid shifted exact-int degrees (e.g. (-3, -4) and (-4,)) succeeds!
    assert enumerate_all_section_maps(l_deg0, z2, q_kw, z1, degrees_v=(-3, -4), degrees_i=(-4,)) == (1, 1, 0, 1, 0)

    # 2. Wrong shifts for EACH map separately: q, l_V, r_V, r_I.
    with pytest.raises(ValueError, match="Quotient map q is not degree 0"):
        enumerate_all_section_maps(z2, z2, q_kw, z1, degrees_v=(2, 1), degrees_i=(2,))
    with pytest.raises(ValueError, match="Left action l_V is not degree 1"):
        enumerate_all_section_maps(l_deg0, z2, q_kw, z1, degrees_v=(5, 1), degrees_i=(1,))
    with pytest.raises(ValueError, match="Right action r_V is not degree 1"):
        enumerate_all_section_maps(z2, l_deg0, q_kw, z1, degrees_v=(5, 1), degrees_i=(1,))
    r2_shift = ((0, 0), (1, 0))
    id2 = ((1, 0), (0, 1))
    with pytest.raises(ValueError, match="Quotient action r_I is not degree 1"):
        enumerate_all_section_maps(z2, z2, id2, r2_shift, degrees_v=(1, 3), degrees_i=(1, 3))
    with pytest.raises(ValueError, match="Right action r_V is not degree 1"):
        enumerate_all_section_maps(z2, r2_shift, id2, r2_shift, degrees_v=(1, 3), degrees_i=(1, 3))

    # 3. Booleans, floats, unpaired gradings, wrong shapes, nonsurjection, and algebra violations.
    for bad_dv, bad_di in (
        ((True, 0), (0,)),
        ((1, 0), (False,)),
        ((1.0, 0), (0,)),
        ((1, 0), (0.0,)),
    ):
        with pytest.raises(ValueError, match="exact int"):
            enumerate_all_section_maps(z2, z2, q_kw, z1, degrees_v=bad_dv, degrees_i=bad_di)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must both be provided"):
        enumerate_all_section_maps(z2, z2, q_kw, z1, degrees_v=(1, 0))
    with pytest.raises(ValueError, match="must both be provided"):
        enumerate_all_section_maps(z2, z2, q_kw, z1, degrees_i=(0,))
    with pytest.raises(ValueError, match="must have 2 rows matching left_v"):
        enumerate_all_section_maps(z2, z1, q_kw, z1)
    with pytest.raises(ValueError, match="must have 1 rows matching r_i"):
        enumerate_all_section_maps(z2, z2, id2, z1)
    with pytest.raises(ValueError, match="q_mat row must have length 2"):
        enumerate_all_section_maps(z2, z2, ((1,),), z1)
    # Nonsurjection q = ((0,),) raises specific ValueError (NOT KeyError!).
    with pytest.raises(ValueError, match="Quotient map q is not surjective"):
        enumerate_all_section_maps(z1, z1, z1, z1)
    with pytest.raises(ValueError, match="Quotient map q is not surjective"):
        compute_extension_invariants_matrix(z1, z1, z1, z1)
    # Other extension axiom violations raise specific ValueError diagnostics.
    with pytest.raises(ValueError, match="violates commutation"):
        validate_extension_matrices(((0, 1), (0, 0)), ((1, 0), (0, 0)), q_kw, z1)
    with pytest.raises(ValueError, match="Induced left action on I is not zero"):
        validate_extension_matrices(((0, 0), (0, 1)), ((0, 0), (0, 1)), q_kw, z1)
    with pytest.raises(ValueError, match="not right-linear"):
        validate_extension_matrices(z2, z2, q_kw, ((1,),))
    with pytest.raises(ValueError, match="disagree on kernel"):
        validate_extension_matrices(z2, ((1, 0), (0, 0)), q_kw, z1)

    # 4. Zero quotient (dim_i = 0), zero spaces (dim_v = dim_i = 0), zero kernel (dim_k = 0),
    #    and zero-dimensional intermediate matrix product.
    inv_zero_q = compute_extension_invariants_matrix(r2_shift, r2_shift, (), (), degrees_v=(0, 1), degrees_i=())
    assert inv_zero_q.beta_zero and inv_zero_q.gamma_zero and len(inv_zero_q.k_basis) == 2
    assert enumerate_all_section_maps(r2_shift, r2_shift, (), (), degrees_v=(0, 1), degrees_i=()) == (1, 1, 1, 1, 1)
    inv_zero_all = compute_extension_invariants_matrix((), (), (), (), degrees_v=(), degrees_i=())
    assert inv_zero_all.beta_zero and inv_zero_all.gamma_zero
    assert enumerate_all_section_maps((), (), (), (), degrees_v=(), degrees_i=()) == (1, 1, 1, 1, 1)
    inv_zero_k = compute_extension_invariants_matrix(z2, r2_shift, id2, r2_shift, degrees_v=(0, 1), degrees_i=(0, 1))
    assert inv_zero_k.beta_zero and inv_zero_k.gamma_zero and inv_zero_k.k_basis == ()
    assert enumerate_all_section_maps(z2, r2_shift, id2, r2_shift, degrees_v=(0, 1), degrees_i=(0, 1)) == (1, 1, 1, 1, 1)
    assert _gf2_mat_mul(((), ()), (), cols=3) == ((0, 0, 0), (0, 0, 0))

    # Changing a coefficient flips beta/gamma predictably.
    lv0, rv0, q0, ri0 = build_cyclic_extension_matrices(((0,),), 1, (0,), (0,))
    inv0 = compute_extension_invariants_matrix(lv0, rv0, q0, ri0)
    assert inv0.beta_matrix == ((0,),) and inv0.gamma_matrix == ((0,),)
    lv1, rv1, q1, ri1 = build_cyclic_extension_matrices(((0,),), 1, (0,), (1,))
    inv1 = compute_extension_invariants_matrix(lv1, rv1, q1, ri1)
    assert inv1.beta_matrix == ((1,),) and inv1.gamma_matrix == ((1,),)


def test_four_small_realizations_and_corrupted_witness_controls() -> None:
    realizations = verify_four_small_realizations()
    assert len(realizations) == 4
    summary = [(w.n, w.stem, w.filtration, w.beta_bit, w.gamma_bit) for w in realizations]
    assert summary == [
        (4, 9, 3, 0, 0),
        (6, 7, 3, 1, 0),
        (6, 11, 3, 0, 1),
        (4, 4, 2, 1, 1),
    ]
    # Check specific examples noted in Batch 13 §5:
    w_673 = realizations[1]
    assert w_673.prim_lw == frozenset({(3, 2, 3)})
    assert w_673.prim_rw == frozenset({(2, 2, 4), (4, 2, 2), (5, 1, 2)})
    w_442 = realizations[3]
    assert w_442.prim_lw == frozenset()
    assert w_442.prim_rw == frozenset({(3, 2)})
    # In (4, 4, 2), right section exists even though gamma = 1!
    assert w_442.section_counts_graded == (1, 1, 0, 1, 0)
    assert w_442.section_counts_ungraded == (2, 2, 0, 2, 0)
    # Batch 14 §2.3: Retain submitted primitive fixture at (6, 7, 3), remove (2, 2, 4),
    # and require verify_primitive_witness against actual RW + C to fail!
    submitted_prim_673 = frozenset({(2, 2, 4), (4, 2, 2), (5, 1, 2)})
    d1_673 = compute_lambda_e2(6, 7, 4)
    actual_rw_plus_c = right_h0(w_673.w_chain, 1) ^ w_673.c_chain
    assert verify_primitive_witness(d1_673, submitted_prim_673, actual_rw_plus_c) == submitted_prim_673
    with pytest.raises(AssertionError, match="Primitive witness failed"):
        verify_primitive_witness(d1_673, submitted_prim_673 - {(2, 2, 4)}, actual_rw_plus_c)

    # Batch 14 §2.3: Force false action, false beta, false gamma, (False, 0), and (0, 0.0)
    # through the REAL verifier verify_small_realization_spec with intended diagnostics.
    spec0 = list(SMALL_REALIZATION_SPECS[0])  # (4, 9, 3), actual lw=0, rw=0, beta=0, gamma=0
    bad_action = list(spec0)
    bad_action[6] = (1, 0)
    with pytest.raises(AssertionError, match="Measured action \\(lw, rw\\) = \\(0, 0\\) != expected \\(1, 0\\)"):
        verify_small_realization_spec(tuple(bad_action))
    bad_beta = list(spec0)
    bad_beta[7] = (1, 0)
    with pytest.raises(AssertionError, match="Measured beta = 0 != expected 1"):
        verify_small_realization_spec(tuple(bad_beta))
    bad_gamma = list(spec0)
    bad_gamma[7] = (0, 1)
    with pytest.raises(AssertionError, match="Measured gamma = 0 != expected 1"):
        verify_small_realization_spec(tuple(bad_gamma))
    bad_bool = list(spec0)
    bad_bool[6] = (False, 0)
    with pytest.raises(ValueError, match="expected_lw must be an exact int bit"):
        verify_small_realization_spec(tuple(bad_bool))
    bad_float = list(spec0)
    bad_float[6] = (0, 0.0)
    with pytest.raises(ValueError, match="expected_rw must be an exact int bit"):
        verify_small_realization_spec(tuple(bad_float))

    # Wrong bit on verified detector rejected.
    with pytest.raises(AssertionError, match="pairing with cycle was 1, expected 0"):
        verify_sparse_detector(4, 4, 3, w_442.det_c, w_442.c_chain, expected_value=0)


def test_stem33_extension_matrix_counts_and_s15_odd_sphere_check() -> None:
    # Explicit 10x10 V and 5x5 M action matrices matching Batch 12/13 basis (a, ra, z, x, y, r2a, rx, ry, u, t).
    l_v_list = [[0] * 10 for _ in range(10)]
    r_v_list = [[0] * 10 for _ in range(10)]
    for i, j in ((1, 0), (5, 1), (7, 4), (9, 7)):
        l_v_list[i][j] = 1
    for i, j in ((1, 0), (5, 1), (6, 3), (7, 4), (9, 6), (9, 7)):
        r_v_list[i][j] = 1
    l_v = tuple(tuple(row) for row in l_v_list)
    r_v = tuple(tuple(row) for row in r_v_list)
    m_idx = (3, 4, 6, 7, 9)
    l_m = tuple(tuple(l_v[i][j] for j in m_idx) for i in m_idx)
    r_m = tuple(tuple(r_v[i][j] for j in m_idx) for i in m_idx)
    q_m = ((1, 0, 0, 0, 0), (0, 0, 1, 0, 0))
    q_v = ((0, 0, 0, 1, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 1, 0, 0, 0))
    ri_2 = ((0, 0), (1, 0))

    m_inv = compute_extension_invariants_matrix(l_m, r_m, q_m, ri_2)
    v_inv = compute_extension_invariants_matrix(l_v, r_v, q_v, ri_2)
    assert m_inv.beta_zero and not m_inv.gamma_zero
    assert v_inv.beta_zero and not v_inv.gamma_zero

    assert enumerate_all_section_maps(l_m, r_m, q_m, ri_2, degrees_v=(6, 6, 7, 7, 8), degrees_i=(6, 7)) == (2, 4, 1, 1, 0)
    assert enumerate_all_section_maps(l_m, r_m, q_m, ri_2) == (8, 64, 4, 4, 0)
    assert enumerate_all_section_maps(l_v, r_v, q_v, ri_2, degrees_v=(4, 5, 5, 6, 6, 6, 7, 7, 7, 8), degrees_i=(6, 7)) == (4, 16, 4, 2, 0)
    assert enumerate_all_section_maps(l_v, r_v, q_v, ri_2) == (256, 65536, 256, 64, 0)

    # Bounded odd-sphere S^15 check (without large f=7 S^14 primitive).
    s15 = verify_s15_odd_sphere_extension()
    assert len(s15.primitive_da_c15) == 8
    assert len(s15.primitive_db_s16u_c15) == 11
    assert len(s15.primitive_w_r2b) == 69
    assert s15.ranks_f5 == (892, 4557, 893, 894)
    assert s15.ranks_f6_in == (5007, 5008, 5008)
    assert s15.beta_zero is False and s15.gamma_zero is True
    assert s15.section_counts_ungraded == (16, 16, 0, 0, 0)

    # Exercise format_s14_extensions_report on bounded computed objects + mock module.
    ext_fixture = S14ExtensionsResult(
        lowering=verify_left_lowering_and_hopf_identities(),
        orbit_counts=verify_finite_extension_orbits(),
        small_realizations=verify_four_small_realizations(),
        module_result=None,  # type: ignore[arg-type]
        m_invariants=m_inv,
        v_invariants=v_inv,
        u_rv_chain=frozenset({(13, 4, 7, 3, 3, 3, 0, 0)}),
        section_table=(
            ("M", True, 2, 4, 1, 1, 0),
            ("M", False, 8, 64, 4, 4, 0),
            ("V", True, 4, 16, 4, 2, 0),
            ("V", False, 256, 65536, 256, 64, 0),
        ),
        s15_odd_check=s15,
    )
    text = format_s14_extensions_report(ext_fixture)
    assert "Verified Batch 13 Hopf-quotient extension obstructions" in text
    assert "V (ungraded): first=256, pairs=65536, left=256, right=64, both=0" in text
    assert "beta(v)=[RB] mod rK != 0" in text


def test_verify_extensions_optimize_rejection() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc_opt = subprocess.run(
        [sys.executable, "-O", "-m", "experiments.sphere_adams_comparison", "--verify-extensions"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_opt.returncode != 0
    assert "Verified" not in proc_opt.stdout
    assert "assertions" in (proc_opt.stderr + proc_opt.stdout).lower()


def test_right_section_flag_criterion_counterexamples_and_linear_solver() -> None:
    # Non-nilpotent operator rejected by compute_r_flags_and_deltas.
    with pytest.raises(ValueError, match="not nilpotent"):
        compute_r_flags_and_deltas(((1,),))

    # Helper to build 6-dim extension on I = K = J_1 (+) J_2 for given 2x2 (beta, gamma).
    r_j12 = ((0, 0, 0), (0, 0, 0), (0, 1, 0))
    q_j12 = ((0, 0, 0, 1, 0, 0), (0, 0, 0, 0, 1, 0), (0, 0, 0, 0, 0, 1))

    def _ext_j12(beta: tuple[tuple[int, int], tuple[int, int]], gamma: tuple[tuple[int, int], tuple[int, int]]):
        (b00, b01), (b10, b11) = beta
        (g00, g01), (g10, g11) = gamma
        lv = (
            (0, 0, 0, b00, b01, 0),
            (0, 0, 0, b10, b11, 0),
            (0, 1, 0, 0, 0, b11),
            (0, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 0, 0),
        )
        rv = (
            (0, 0, 0, g00 ^ b00, 0, g01),
            (0, 0, 0, b10, 0, 0),
            (0, 1, 0, g10, 0, g11 ^ b11),
            (0, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 0, 0),
            (0, 0, 0, 0, 1, 0),
        )
        return lv, rv

    # Counterexample 1 (Batch 14 §3): top coefficient from length 1 -> length 2 (b10=1, rest 0).
    # Both diagonal blocks of beta and gamma are 0, yet beta(P_1(I)) fails containment in P_1(K)!
    lv1, rv1 = _ext_j12(((0, 0), (1, 0)), ((0, 0), (0, 0)))
    res1 = check_right_section_flag_criterion(lv1, rv1, q_j12, r_j12)
    assert res1.beta_preserves_p is False
    assert res1.gamma_preserves_s is True
    assert res1.right_section_exists is False
    assert res1.right_section_matrix is None

    # Counterexample 2 (Batch 14 §3): socle coefficient from length 2 -> length 1 (g01=1, rest 0).
    # Both diagonal blocks are 0, yet gamma(S_2(I)) fails containment in S_2(K)!
    lv2, rv2 = _ext_j12(((0, 0), (0, 0)), ((0, 1), (0, 0)))
    res2 = check_right_section_flag_criterion(lv2, rv2, q_j12, r_j12)
    assert res2.beta_preserves_p is True
    assert res2.gamma_preserves_s is False
    assert res2.right_section_exists is False
    assert res2.right_section_matrix is None

    # Counterexample 3 (Batch 14 §3): equal-rank distinct matrices on repeated same-length strings J_2 (+) J_2!
    # Basis of J_2 (+) J_2 (dim 4): [g1, r g1, g2, r g2].
    r_j22 = (
        (0, 0, 0, 0),
        (1, 0, 0, 0),
        (0, 0, 0, 0),
        (0, 0, 1, 0),
    )
    q_j22 = tuple(tuple(1 if c == 4 + r else 0 for c in range(8)) for r in range(4))

    def _ext_j22(beta: tuple[tuple[int, int], tuple[int, int]], gamma: tuple[tuple[int, int], tuple[int, int]]):
        # String 1: w1 (col 4), rw1 (col 5); String 2: w2 (col 6), rw2 (col 7).
        # K: k1 (0), rk1 (1), k2 (2), rk2 (3).
        lv = [[0] * 8 for _ in range(8)]
        rv = [[0] * 8 for _ in range(8)]
        lv[1][0] = rv[1][0] = lv[3][2] = rv[3][2] = 1
        rv[5][4] = rv[7][6] = 1
        for src in range(2):
            w_col = 4 + 2 * src
            rw_col = w_col + 1
            for tgt in range(2):
                b = beta[tgt][src]
                g = gamma[tgt][src]
                lv[2 * tgt][w_col] = b
                lv[2 * tgt + 1][rw_col] = b
                rv[2 * tgt + 1][rw_col] = g ^ b  # a = gamma(r g_src) + r b
        return tuple(tuple(r) for r in lv), tuple(tuple(r) for r in rv)

    # beta = I_2 (rank 2), gamma = swap [[0,1],[1,0]] (rank 2): flags pass, equal ranks, YET delta_2^K beta_2 != gamma_2 delta_2^I!
    lv_bad_agree, rv_bad_agree = _ext_j22(((1, 0), (0, 1)), ((0, 1), (1, 0)))
    res_bad = check_right_section_flag_criterion(
        lv_bad_agree, rv_bad_agree, q_j22, r_j22,
        degrees_v=(1, 2, 1, 2, 0, 1, 0, 1),
        degrees_i=(0, 1, 0, 1),
    )
    assert res_bad.beta_preserves_p is True
    assert res_bad.gamma_preserves_s is True
    assert res_bad.deltas_agree is False
    assert res_bad.right_section_exists is False
    assert res_bad.right_section_matrix is None

    # Matching beta = gamma = I_2 passes all tests AND exhibits verified right section & r-linear b!
    lv_ok_agree, rv_ok_agree = _ext_j22(((1, 0), (0, 1)), ((1, 0), (0, 1)))
    res_ok = check_right_section_flag_criterion(
        lv_ok_agree, rv_ok_agree, q_j22, r_j22,
        degrees_v=(1, 2, 1, 2, 0, 1, 0, 1),
        degrees_i=(0, 1, 0, 1),
    )
    assert res_ok.beta_preserves_p and res_ok.gamma_preserves_s and res_ok.deltas_agree
    assert res_ok.right_section_exists and res_ok.right_section_matrix is not None and res_ok.b_map_matrix is not None
    assert solve_right_section_linear(
        lv_ok_agree, rv_ok_agree, q_j22, r_j22,
        degrees_v=(1, 2, 1, 2, 0, 1, 0, 1),
        degrees_i=(0, 1, 0, 1),
    ) is not None


def test_left_split_normal_form_bounded_checks_and_controls() -> None:
    # 1. Batch 14 §4.1: J_1 (+) J_2 exhaustive 256 pairs x 512 sections.
    j12 = verify_j1_j2_exhaustive_extensions()
    assert j12.total_pairs == 256 and j12.sections_per_pair == 512
    assert dict(j12.histogram) == {
        (0, 0, 0): 226,
        (64, 0, 0): 14,
        (0, 32, 0): 14,
        (64, 32, 0): 1,
        (64, 32, 16): 1,
    }

    # 2. Batch 14 §4.2: J_1 (+) J_2 (+) J_3 512 socle matrices, 34 orbits, 8 strict in 5 orbits, 9 matched blocks.
    j123 = verify_j1_j2_j3_socle_orbits()
    assert (j123.total_matrices, j123.automorphism_group_size, j123.orbit_count) == (512, 8, 34)
    assert dict(j123.orbit_size_histogram) == {1: 2, 2: 3, 4: 6, 8: 8, 16: 8, 32: 5, 64: 2}
    assert (j123.strict_matrix_count, j123.strict_orbit_count) == (8, 5)

    # 3. Repeated-length reduction verifying P, P^{-1}, Q, Q^{-1}, recovery, and multiplicities.
    g_rep = (
        (1, 0, 1),
        (1, 1, 0),
        (0, 1, 1),
    )
    nf_rep = compute_left_split_normal_form(g_rep, (2, 2, 1), (3, 2, 2))
    assert nf_rep.strict_right_split is False
    assert sum(cnt for _, _, cnt in nf_rep.multiplicities) == 2

    # 4. Shifted graded normal form across multiple degrees (including negative degrees) + lifting auts!
    # First non-strict (col 1 of len 2 hits row 0 of len 2 -> matches (2,2) and (1,3) in deg -3, (2,3) in deg 5):
    g_shift = (
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
    )
    nf_shift = compute_left_split_normal_form(
        g_shift,
        (1, 2, 2),
        (2, 3, 3),
        source_socle_degrees=(-3, -3, 5),
        target_socle_degrees=(-2, -2, 6),
    )
    assert nf_shift.strict_right_split is False
    assert nf_shift.per_degree_multiplicities == ((-3, ((1, 3, 1), (2, 2, 1))), (5, ((2, 3, 1),)))
    lift_p, _ = lift_socle_flag_automorphism(nf_shift.p_mat, (2, 3, 3), degrees=(-2, -2, 6))
    lift_q, _ = lift_socle_flag_automorphism(nf_shift.q_mat, (1, 2, 2), degrees=(-3, -3, 5))
    assert len(lift_p) == 8 and len(lift_q) == 5
    # Second strictly right-split (col 1 of len 2 lands strictly in row 1 of len 3 -> matches (1,2),(2,3) and (2,3)):
    g_shift_strict = (
        (1, 0, 0),
        (1, 1, 0),
        (0, 0, 1),
    )
    nf_shift_strict = compute_left_split_normal_form(
        g_shift_strict,
        (1, 2, 2),
        (2, 3, 3),
        source_socle_degrees=(-3, -3, 5),
        target_socle_degrees=(-2, -2, 6),
    )
    assert nf_shift_strict.strict_right_split is True
    assert nf_shift_strict.per_degree_multiplicities == ((-3, ((1, 2, 1), (2, 3, 1))), (5, ((2, 3, 1),)))

    # 5. Empty-end tests (source empty, target empty, both empty).
    nf_empty_src = compute_left_split_normal_form(((), ()), (), (1, 2), source_socle_degrees=(), target_socle_degrees=(1, 2))
    assert nf_empty_src.matched_pairs == () and nf_empty_src.unmatched_k_lengths == (1, 2)
    nf_empty_tgt = compute_left_split_normal_form((), (1, 2), (), source_socle_degrees=(0, 1), target_socle_degrees=())
    assert nf_empty_tgt.matched_pairs == () and nf_empty_tgt.unmatched_i_lengths == (1, 2)
    nf_empty_both = compute_left_split_normal_form((), (), (), source_socle_degrees=(), target_socle_degrees=())
    assert nf_empty_both.matched_pairs == () and nf_empty_both.strict_right_split is True

    # 6. Matched blocks including e = 1 (dual basis, 1-dim common socle, right iff e > d, never common).
    for d in (1, 2, 3):
        blk_e1 = build_matched_block_m_de(d, 1, top_degree=10)
        assert blk_e1.dual_left_matches and blk_e1.dual_right_matches
        assert blk_e1.common_socle_dim == 1
        assert blk_e1.right_section_exists is False and blk_e1.common_section_exists is False
    blk_23 = build_matched_block_m_de(2, 3, top_degree=5)
    assert blk_23.right_section_exists is True and blk_23.right_lift_vec == (1, 0, 1, 0, 0)

    # 7. Negative controls: degree-changing matching and forbidden flag direction rejected with specific ValueError!
    with pytest.raises(ValueError, match="gamma_mat is not degree 1"):
        compute_left_split_normal_form(
            ((1,),), (1,), (2,), source_socle_degrees=(3,), target_socle_degrees=(3,)
        )
    with pytest.raises(ValueError, match="not degree 0"):
        validate_socle_flag_automorphism(((1, 1), (0, 1)), (2, 2), degrees=(1, 2))
    with pytest.raises(ValueError, match="violates descending socle flag"):
        validate_socle_flag_automorphism(((1, 1), (0, 1)), (1, 2))
    with pytest.raises(ValueError, match="violates descending socle flag"):
        lift_socle_flag_automorphism(((1, 1), (0, 1)), (1, 2))


def test_three_sphere_hopf_submodules_isomorphism_and_negative_controls() -> None:
    # Run full §5 verification standalone and check all 25 rows, 5 proper tails, controls, and isomorphism.
    flags = verify_s14_flags_full()
    assert flags.compared_to_computed_module is False
    assert flags.m23_to_s14_iso_shift == 3 and flags.m23_dual_algebra_iso_checked is True
    assert len(flags.sphere_witnesses) == 3
    total_rows = sum(len(sw.source_rows) + len(sw.target_rows) for sw in flags.sphere_witnesses)
    assert total_rows == 25
    tail_pairs = [(tw.d, tw.e) for sw in flags.sphere_witnesses for tw in sw.tails]
    assert tail_pairs == [(2, 3), (1, 3), (3, 4), (2, 4), (1, 4)]
    assert len(flags.sphere_witnesses[0].tails) == 0  # S^4 has D=1, no proper tail.

    # Independent S^8 and S^15 controls and formatted report check.
    assert flags.s8_control_ly_ry == S8_CONTROL_PRIM_LY_RY
    assert flags.s15_control_r3_v8 == S15_CONTROL_PRIM_R3_V8
    rendered = format_s14_flags_report(flags)
    for snippet in (
        "Section 4.1 J_1 (+) J_2 exhaustive check",
        "Section 4.2 J_1 (+) J_2 (+) J_3 socle orbits",
        "S^4 (m=1, s=4, D=1)",
        "S^8 (m=3, s=10, D=3)",
        "S^16 (m=7, s=22, D=4)",
        "Tail j=1 -> M_{2,3}",
        "Tail j=3 -> M_{1,4}",
        "S^8 tail j=1 (M_{2,3}) shifted by +3 is isomorphic to stem-33 summand M on S^14",
    ):
        assert snippet in rendered, snippet

    # Verify combined-mode comparison against an explicit 10x10 module_result (and rejection of a mutated one!).
    l_v_10 = [[0] * 10 for _ in range(10)]
    r_v_10 = [[0] * 10 for _ in range(10)]
    for i, j in ((1, 0), (5, 1), (7, 4), (9, 7)):
        l_v_10[i][j] = 1
    for i, j in ((1, 0), (5, 1), (6, 3), (7, 4), (9, 6), (9, 7)):
        r_v_10[i][j] = 1
    dummy_direct = S14DirectProductWitnesses(
        small_rows={},
        dg_chain=frozenset(),
        dg_plus_q=frozenset(),
        dg_plus_q_primitive=frozenset(),
        dp_chain=frozenset(),
        j15_g_chain=frozenset(),
        l0_p_chain=frozenset(),
        primitive_y_r3g=frozenset(),
        primitive_h14_r2p=frozenset(),
        primitive_k_r3p=frozenset(),
        detector_r2g=frozenset(),
        pullback_detector_rp=frozenset(),
    )
    mock_mod_good = S14ModuleResult(
        rows={},
        basis_labels=(),
        cycle_c=frozenset(),
        cycle_b=frozenset(),
        primitive_r3a=frozenset(),
        primitive_r2c_r2p=frozenset(),
        primitive_rb=frozenset(),
        primitive_v_rz=frozenset(),
        derivation_primitives={},
        left_matrix=tuple(tuple(r) for r in l_v_10),
        right_matrix=tuple(tuple(r) for r in r_v_10),
        perfect_pairing=(),
        perfect_pairing_rank=5,
        socle_basis=(),
        hopf_kernel_basis=(),
        right_section_image_rg=(),
        checked_ungraded_lifts=8,
        lr_commutation_count=1205,
        small_homology_parity_checks=30,
        direct_products=dummy_direct,
    )
    _, _, _, _, _, compared = verify_three_sphere_hopf_submodules(module_result=mock_mod_good)
    assert compared is True
    # Mutate one entry in M inside mock_mod and verify rejection!
    bad_l_10 = [list(r) for r in l_v_10]
    bad_l_10[7][4] = 0
    mock_mod_bad = S14ModuleResult(
        rows={},
        basis_labels=(),
        cycle_c=frozenset(),
        cycle_b=frozenset(),
        primitive_r3a=frozenset(),
        primitive_r2c_r2p=frozenset(),
        primitive_rb=frozenset(),
        primitive_v_rz=frozenset(),
        derivation_primitives={},
        left_matrix=tuple(tuple(r) for r in bad_l_10),
        right_matrix=tuple(tuple(r) for r in r_v_10),
        perfect_pairing=(),
        perfect_pairing_rank=5,
        socle_basis=(),
        hopf_kernel_basis=(),
        right_section_image_rg=(),
        checked_ungraded_lifts=8,
        lr_commutation_count=1205,
        small_homology_parity_checks=30,
        direct_products=dummy_direct,
    )
    with pytest.raises(AssertionError, match="Computed S\\^14 M disagreed with fixture"):
        verify_three_sphere_hopf_submodules(module_result=mock_mod_bad)

    # Batch 14 §5.2 four required negative controls (asserting the intended diagnostic for each!):
    sw8 = flags.sphere_witnesses[1]
    sw16 = flags.sphere_witnesses[2]

    # 1. Shortened string: R^2 v_8 in C_15(3,3) is NOT a boundary, and forcing r^2 v_8 = 0 violates right-linearity q r_V = r_I q!
    d15_3 = compute_lambda_e2(15, 3, 3)
    assert find_boundary_primitive(d15_3, right_h0(sw8.v_chain, 2)) is None
    short_ri = ((0, 0, 0), (1, 0, 0), (0, 0, 0))  # falsely kills r^2 v_8
    with pytest.raises(ValueError, match="not right-linear"):
        validate_extension_matrices(sw8.full_left_v, sw8.full_right_v, sw8.full_q_mat, short_ri)

    # 2. Corrupted primitives: drop one term from Z_8, from S^8 LY_8+RY_8 control, and from prim_theta_8.
    d15_4 = compute_lambda_e2(15, 3, 4)
    with pytest.raises(AssertionError, match="Primitive witness failed"):
        verify_primitive_witness(d15_4, sw8.primitive_z - {(4, 0, 0)}, right_h0(sw8.v_chain, 3))
    d8_4 = compute_lambda_e2(8, 10, 4)
    with pytest.raises(AssertionError, match="Primitive witness failed"):
        verify_primitive_witness(
            d8_4, S8_CONTROL_PRIM_LY_RY - {(4, 3, 4)}, left_h0(sw8.y_chain) ^ right_h0(sw8.y_chain, 1)
        )
    d8_5 = compute_lambda_e2(8, 10, 5)
    with pytest.raises(AssertionError, match="Primitive witness failed"):
        verify_primitive_witness(
            d8_5,
            sw8.primitive_theta_plus_ry - {(7, 1, 1, 2)},
            theta_map(9, right_h0(sw8.v_chain, 2)) ^ right_h0(sw8.y_chain, 2),
        )

    # 3. Modified detector: drop a term from the 4-term detector of R Y_8 in C_8(10, 4) -> breaks l D_- = 0!
    det_ry8 = sw8.separating_detectors[(8, 10, 4)][1]
    assert len(det_ry8) == 4
    with pytest.raises(AssertionError, match="failed l D_- = 0"):
        verify_sparse_detector(8, 10, 4, det_ry8 - {(2, 2, 3, 3)}, right_h0(sw8.y_chain, 1), expected_value=1)
    with pytest.raises(AssertionError, match="pairing with cycle was 1, expected 0"):
        verify_sparse_detector(8, 10, 4, det_ry8, right_h0(sw8.y_chain, 1), expected_value=0)

    # 4. Omission of EITHER term of Y_16 = (8, 7, 7) + (14, 5, 3) fails the cycle test!
    d16_3 = compute_lambda_e2(16, 22, 3)
    for lone_term in ((8, 7, 7), (14, 5, 3)):
        assert lambda_differential([lone_term]) != frozenset()
        with pytest.raises(AssertionError, match="not a cycle"):
            rank_with_extra_cycles(d16_3, [frozenset({lone_term})])
    assert sw16.y_chain == frozenset({(8, 7, 7), (14, 5, 3)})


def test_verify_flags_optimize_rejection() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc_opt = subprocess.run(
        [sys.executable, "-O", "-m", "experiments.sphere_adams_comparison", "--verify-flags"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_opt.returncode != 0
    assert "Verified" not in proc_opt.stdout
    assert "assertions" in (proc_opt.stderr + proc_opt.stdout).lower()
