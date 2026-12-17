"""Independent finite checks of the permutation fiber experiment."""

import importlib.util
from itertools import combinations, permutations
import json
from pathlib import Path

import pytest
import sympy as sp


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def experiment():
    spec = importlib.util.spec_from_file_location(
        "fiber_enumeration_geometry_experiment",
        ROOT / "experiments/fiber_enumeration_geometry.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rows(experiment):
    return experiment.a289587_report(max_n=8, mesh_max=7)


def test_maximum_insertion_generator_against_triple_definition(experiment):
    levels = experiment.av321_levels(5)
    for n, generated in enumerate(levels):
        expected = {
            p for p in permutations(range(1, n + 1))
            if not any(p[i] > p[j] > p[k] for i, j, k in combinations(range(n), 3))
        }
        assert set(generated) == expected


def test_singleton_deletion_fibers_are_the_stated_permutations(experiment):
    cores, sequences = experiment.core_and_sequence_levels(experiment.av321_levels(5))
    assert [len(level) for level in cores] == [0, 0, 1, 1, 3, 7]
    assert experiment.singleton_fibers(3, sequences) == {
        (3, 1, 2): ((3, 1, 2),),
        (2, 1): ((1, 3, 2), (2, 1, 3)),
    }
    assert set(experiment.singleton_fibers(5, sequences)[(2, 1, 4, 3)]) == {
        (1, 3, 2, 5, 4), (2, 1, 3, 5, 4), (2, 1, 4, 3, 5),
    }


def test_compression_does_not_remove_separated_singleton_components(experiment, rows):
    assert experiment.compress_lr_runs((2, 3, 4, 1)) == (2, 1)
    assert experiment.compress_lr_runs((3, 4, 1, 2)) == (3, 1, 2)
    # This permutation has no linked pair but has two singleton components.
    assert experiment.compress_lr_runs((1, 3, 2, 4)) == (1, 3, 2, 4)
    assert experiment.contains_mesh_12((1, 3, 2, 4))
    assert rows[5]["run_compression"] == {
        "source_count": 14,
        "core_count": 12,
        "fiber_size_histogram": {1: 10, 2: 2},
        "binomial_fiber_formula_checked": True,
    }


def test_compression_requires_adjacent_positions_and_successive_values(experiment):
    assert experiment.compress_lr_runs((3, 1, 4, 2)) == (3, 1, 4, 2)
    assert experiment.compress_lr_runs((2, 4, 1, 3)) == (2, 4, 1, 3)
    assert experiment.compress_lr_runs((2, 3, 1)) == (2, 1)


def test_a289587_counts_and_fiber_distributions(rows):
    assert [row["a_n"] for row in rows] == [1, 1, 1, 3, 6, 18, 47, 139, 405]
    assert [row["j_n"] for row in rows] == [0, 0, 1, 1, 3, 7, 19, 53, 153]
    assert [row["b_n"] for row in rows] == [1, 0, 1, 1, 4, 9, 27, 76, 227]
    assert rows[5]["fiber_size_histogram"] == {1: 9, 2: 3, 3: 1}
    assert rows[8]["fiber_size_histogram"] == {1: 227, 2: 53, 3: 20, 4: 3}
    assert rows[8]["integer_moments"] == {"0": 303, "1": 405, "2": 667, "3": 1383}
    assert all(row["raw_mesh_counts"] == {"174": row["a_n"], "234": row["a_n"]} for row in rows[:8])
    assert rows[8]["raw_mesh_counts"] is None


def test_integral_gram_smith_form_and_averaging_denominators(rows):
    fifth = rows[5]
    assert fifth["torsion_cyclic_order_histogram"] == {2: 3, 3: 1}
    assert fifth["smith_invariant_histogram"] == {1: 10, 2: 2, 6: 1}
    assert fifth["torsion_order_decimal"] == "24"
    assert fifth["dense_gram_check"]["averaging_denominator"] == 6
    assert [row["torsion_exponent"] for row in rows] == [1, 1, 1, 2, 2, 6, 6, 12, 12]


def test_p_primary_layers_against_formal_generating_function(rows):
    x = sp.Symbol("x")
    j_series = sum(row["j_n"] * x ** row["n"] for row in rows)
    for prime, layer in ((2, 1), (2, 2), (3, 1), (5, 1)):
        prime_power = prime ** layer
        expression = x * j_series ** (prime_power - 1) / (1 - j_series ** prime_power)
        expanded = sp.series(expression, x, 0, len(rows)).removeO().expand()
        for row in rows:
            recorded = {
                item["j"]: item["tau"]
                for item in row["p_primary"][str(prime)]["layers"]
            }.get(layer, 0)
            assert recorded == expanded.coeff(x, row["n"])
    assert rows[3]["p_primary"]["2"]["layers"][0]["tau"] == 1
    assert rows[5]["p_primary"]["3"]["layers"][0]["tau"] == 1
    assert rows[7]["p_primary"]["2"]["layers"][1]["tau"] == 1


def test_hermitian_example_keeps_amplitudes_and_masses_distinct(experiment):
    result = experiment.hermitian_example()
    assert result["fiber_counts"] == [2, 3]
    assert result["amplitude_sums"] == ["0", "3 + I"]
    assert result["hermitian_masses"] == [2, 6]
    assert result["coarse_probabilities"] == ["1/4", "3/4"]
    assert result["total_count"] == 5
    assert result["total_hermitian_mass"] == 8


def test_same_flattening_ranks_have_different_moments_and_torsion(experiment):
    first, second = experiment.equal_rank_example()
    assert first["flattening_ranks"] == second["flattening_ranks"] == [3, 6, 6]
    assert first["moment_2_over_3"] < second["moment_2_over_3"]
    assert first["smith_invariants"] == [1, 1, 4]
    assert second["smith_invariants"] == [2, 2, 2]


def test_occupancy_profile_fibers_and_nontrivial_level_grouping(experiment):
    result = experiment.occupancy_profile_example()
    assert result["source_count"] == 3480
    assert result["profile_count"] == 5
    assert result["level_counts"] == {2: 1080, 3: 840, 4: 1440, 6: 120}
    by_profile = {tuple(row["profile"]): row["fiber_size"] for row in result["profiles"]}
    assert by_profile == {
        (0, 2, 2, 0): 1080,
        (0, 3, 0, 1): 480,
        (1, 0, 3, 0): 360,
        (1, 1, 1, 1): 1440,
        (2, 0, 0, 2): 120,
    }


def test_cli_writes_reproducible_json_without_timestamp(experiment, tmp_path, capsys):
    args = ["--max-n", "4", "--mesh-max", "4", "--output-dir", str(tmp_path)]
    assert experiment.main(args) == 0
    first = (tmp_path / "report.json").read_bytes()
    report = json.loads(first)
    assert [row["a_n"] for row in report["a289587"]] == [1, 1, 1, 3, 6]
    assert report["parameters"]["randomness"] == "none; exhaustive enumeration"
    assert "timestamp" not in report
    assert experiment.main(args) == 0
    assert (tmp_path / "report.json").read_bytes() == first
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("kwargs", [
    {"max_n": -1}, {"max_n": 13}, {"max_n": True},
    {"mesh_max": 9}, {"mesh_max": -1}, {"primes": ()}, {"primes": (4,)},
])
def test_invalid_bounds_fail_before_enumeration(experiment, kwargs):
    with pytest.raises(ValueError):
        experiment.a289587_report(**kwargs)
