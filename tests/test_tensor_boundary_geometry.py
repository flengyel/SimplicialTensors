"""Integration certificates for the bounded boundary-geometry experiment."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tensor_boundary_geometry.py"


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("tensor_boundary_geometry_study", EXPERIMENT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def results(study):
    return study.run_study()


def test_operator_has_integral_face_label_normal_form(results):
    cases = {tuple(case["shape"]): case for case in results["operator_cases"]}
    for shape in ((2, 2), (3, 3), (3, 4), (2, 2, 2), (3, 3, 3)):
        choi = cases[shape]["choi"]
        faces = min(shape)
        assert choi["integral_split_recovery"]
        assert choi["integral_reconstruction_from_face_label"]
        assert choi["local_deletion_family_ranks"] == [faces] * len(shape)
        assert choi["single_axis_flattening_ranks"] == [faces] * len(shape)
        assert all(ranks == [faces] * len(shape) for ranks in choi["single_axis_flattening_ranks_mod_prime"].values())
        assert choi["ancilla_input_product"] and choi["ancilla_output_equals_choi"]


def test_degree_zero_and_one_site_exceptions_are_explicit(results):
    cases = {tuple(case["shape"]): case for case in results["operator_cases"]}
    assert cases[(1, 2)]["choi"]["zero_operator"]
    assert cases[(1, 2)]["choi"]["exact_price"] == "-infinity"
    assert cases[(1, 2)]["hodge"]["operator_norm_squared_exact"] == 0
    assert cases[(3,)]["choi"]["one_site_price"] == 0
    assert cases[(3,)]["choi"]["price_at_mean_width_one"] is None


def test_integer_boundary_and_hermitian_gram_have_different_modular_ranks(results):
    cases = {tuple(case["shape"]): case for case in results["operator_cases"]}
    assert cases[(2, 2)]["boundary_smith_nonzero"] == [1]
    assert cases[(2, 2)]["gram_smith_nonzero"] == [2]
    assert cases[(2, 2)]["boundary_field_ranks"]["F_2"] == 1
    assert cases[(2, 2)]["gram_field_ranks"]["F_2"] == 0
    assert cases[(3, 3)]["boundary_field_ranks"]["F_3"] == 3
    assert cases[(3, 3)]["gram_field_ranks"]["F_3"] == 1
    assert cases[(3, 3)]["gram_smith_nonzero"] == [1, 3, 3]


def test_exact_hodge_spectrum_matches_numerical_norm(results):
    cases = {tuple(case["shape"]): case for case in results["operator_cases"]}
    assert cases[(3, 3)]["hodge"]["exact_eigenvalue_multiplicities"] == [[0, 6], [2, 1], [3, 2]]
    for case in cases.values():
        assert case["hodge"]["exact_annihilating_polynomial_zero"]
        assert case["hodge"]["norm_squared_error"] < 1e-10


def test_adjacent_degrees_and_finite_norm_include_degree_zero(results):
    cases = {tuple(case["shape"]): case for case in results["operator_cases"]}
    for shape, case in cases.items():
        assert case["consecutive_boundaries_zero"]
        assert case["integral_contraction_identity"]
        assert case["maximum_absolute_entry"] == int(min(shape) > 1)
    assert cases[(1, 2)]["hodge"]["full_hodge_diagonal"] == [2, 2]
    # At (3,4) the last column is a tail, never an additional active label.
    assert cases[(3, 4)]["hodge"]["full_hodge_diagonal"] == [
        2, 3, 3, 2, 3, 2, 3, 2, 3, 3, 2, 2,
    ]


def test_boundary_can_destroy_gram_positivity(results):
    witness = results["matrix_examples"]["gram_noncommutation"]
    assert witness["incidence"] == [[1, 1, 0], [0, 0, 1]]
    assert witness["boundary"] == [[-1, 1]]
    assert witness["boundary_of_gram"] == [[-1]]
    assert witness["gram_of_boundary"] == [[2]]


def test_diagonal_boundary_creates_price_while_one_axis_boundaries_do_not(results):
    examples = results["matrix_examples"]
    assert examples["nonmonotonicity"]["boundary"] == [[1, 0], [0, 1]]
    assert examples["nonmonotonicity"]["face_ranks_exact"] == [1, 0, 1]
    assert examples["nonmonotonicity"]["input_two_site_price_bits"] == 0
    assert examples["nonmonotonicity"]["boundary_two_site_price_bits"] == 1
    assert examples["one_axis_boundaries"]["ranks_exact"] == [1, 1]
    assert examples["degeneracy"]["frobenius_norm_squared_after"] == 4
    assert examples["degeneracy"]["price_bits"] == 0


def test_cobdry_is_alternating_degeneracy_not_adjoint(results):
    example = results["matrix_examples"]["cobdry_is_not_boundary_adjoint"]
    assert example["cobdry"] == [[1, 1], [1, 1]]
    assert example["boundary_adjoint"] == [[-1, 0], [0, 1]]
    assert example["ranks_exact"] == [1, 2]


def test_fiber_lift_commutes_with_boundary_but_gram_does_not(results):
    example = results["ordered_fibers"]
    assert [record["surviving_fiber_sizes_including_zero"] for record in example["faces"]] == [[2, 1], [1, 1], [1, 2]]
    assert example["boundary_commutes_with_diagonal_lift"]
    assert not example["degeneracy_commutes_with_diagonal_lift"]
    assert example["incidence_boundary"] == [[1, 0, 1], [0, 1, 1]]
    assert example["original_gram"] == [[1, 0, 0], [0, 2, 0], [0, 0, 1]]
    assert example["original_gram_smith"] == [1, 1, 2]
    assert example["original_gram_cokernel_torsion"] == [2]
    assert example["gram_after_boundary"] == [[2, 1], [1, 2]]
    assert example["boundary_after_gram"] == [[2, 0], [0, 2]]
    assert example["gram_after_boundary_smith"] == [1, 3]
    assert example["boundary_after_gram_smith"] == [2, 2]
    assert example["gram_after_boundary_cokernel_torsion"] == [3]
    assert example["boundary_after_gram_cokernel_torsion"] == [2, 2]


def test_relabeling_preserves_fibers_but_changes_boundary_price(results):
    example = results["ordered_fibers"]
    assert example["boundary_single_axis_flattening_ranks"] == [2, 3, 3]
    assert example["relabeling"]["boundary_single_axis_flattening_ranks"] == [2, 2, 2]
    assert example["boundary_price"]["lower_bound_bits"] > example["relabeling"]["boundary_exact_price_bits"]
    assert not example["boundary_price"]["exact_value_claimed"]


def test_lift_preserves_moore_kernels_but_not_the_normalization_projection(results):
    normalization = results["ordered_fibers"]["normalization"]
    assert normalization["moore_kernel_preserved"]
    assert normalization["moore_differential_d0_commutes"]
    assert not normalization["moore_projection_commutes"]
    assert not normalization["descends_to_degenerate_quotient"]
    assert normalization["degenerate_source"] == [[1, 1], [1, 1]]
    assert not np.any(normalization["source_moore_projection"])
    assert np.any(normalization["lift_moore_projection"])


def test_seeded_complex_adjoint_and_descent_checks(study, results):
    first = results["hermitian"]
    second = study.hermitian_checks(first["seed"])
    assert first == second
    assert max(first["face_adjoint_relative_errors"]) < 1e-10
    assert first["weighted_metric_adjoint_relative_error"] < 1e-10
    assert first["boundary_energy_after"] < first["boundary_energy_before"]
    assert np.isfinite(first["weighted_matrix_local_archimedean_price_nats"])


def test_import_is_silent_and_main_writes_finite_json(study, tmp_path):
    imported = subprocess.run(
        [sys.executable, "-c", f"import runpy; runpy.run_path({str(EXPERIMENT)!r})"],
        check=True, capture_output=True, text=True, timeout=30,
    )
    assert imported.stdout == imported.stderr == ""
    output = tmp_path / "nested" / "summary.json"
    study.main(["--seed", "37", "--output", str(output)])
    result = json.loads(output.read_text())
    assert result["config"]["seed"] == 37
    assert result["all_checks_passed"]
    assert "NaN" not in output.read_text() and "Infinity" not in output.read_text()


def test_invalid_seed_is_rejected(study):
    for seed in (-1, True, 1.5):
        with pytest.raises(ValueError, match="seed"):
            study.run_study(seed)
