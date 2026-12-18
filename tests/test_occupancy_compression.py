"""Exact occupancy compression, including the 96,096,000-object example."""

import unittest
from unittest.mock import patch

from experiments.integral_tensor_homology.fiber_experiments import occupancy_profile_map
from experiments.integral_tensor_homology.occupancy import (
    occupancy_compression as compression,
)
from simplicial_tensors.fiber_compression import finite_fiber_tensor
from simplicial_tensors.integral_tensor_complex import integral_generated_complex


def homology_signature(complex_):
    return tuple((h.free_rank, h.torsion) for h in complex_.homology())


class OccupancyCompressionTests(unittest.TestCase):
    def test_compression_matches_full_small_enumerations(self):
        for m, n in ((4, 3), (4, 4)):
            full = occupancy_profile_map(m, n)
            compact = compression.compress_occupancy_map(m, n)
            q = len(full["profiles"])
            self.assertEqual(compact["profiles"], full["profiles"])
            self.assertEqual(compact["fiber_sizes"], full["counts"])
            self.assertEqual(compact["source_count"], len(full["functions"]))
            self.assertEqual(compact["first_functions"], full["functions"][:q])
            self.assertEqual(compact["first_labels"], full["labels"][:q])
            self.assertEqual(compact["tail_profile_labels"], tuple(sorted(set(full["labels"][q:]))))
            self.assertLessEqual(compact["compressed_source_count"], 2 * q)
            for relation in (False, True):
                original = integral_generated_complex(
                    finite_fiber_tensor(full["labels"], q, relation=relation)
                )
                reduced = integral_generated_complex(
                    finite_fiber_tensor(compact["compressed_labels"], q, relation=relation)
                )
                self.assertTrue(original.verify() and reduced.verify())
                self.assertEqual(original.dimensions, reduced.dimensions)
                self.assertEqual(homology_signature(original), homology_signature(reduced))
                self.assertEqual(original.saturation_invariants(), reduced.saturation_invariants())
                self.assertEqual(
                    original.base_change(2).fresh_homology, reduced.base_change(2).fresh_homology
                )

    def test_l23_profile_data_and_three_distinct_tensor_constructions(self):
        report = compression.build_report(13, 5)
        self.assertEqual(report["profiles"], ((0, 0, 2, 3), (0, 1, 0, 4)))
        self.assertEqual(report["fiber_sizes"], (72072000, 24024000))
        self.assertEqual(report["source_count"], 96096000)
        self.assertEqual(
            report["first_functions"],
            (tuple(map(int, "0001112223334")), tuple(map(int, "0001112223343"))),
        )
        self.assertEqual(report["first_labels"], (1, 1))
        self.assertEqual(report["tail_fiber_sizes"], (72072000, 24023998))
        self.assertEqual(report["tail_profile_labels"], (0, 1))
        self.assertEqual(report["compressed_labels"], (1, 1, 0, 1))
        self.assertEqual(report["generated_function_count"], 2)
        for kind in ("incidence", "relation"):
            self.assertEqual(report[kind]["chain_ranks"], [2, 1])
            self.assertEqual(report[kind]["differentials"][1]["rows"], [[-1], [1]])
            self.assertEqual(
                report[kind]["homology"],
                [{"free_rank": 1, "torsion": []}, {"free_rank": 0, "torsion": []}],
            )
            self.assertTrue(report[kind]["witnesses_verified"])
            self.assertTrue(report[kind]["independent_normal_forms_agree"])
        vector = report["count_vector"]
        self.assertEqual(vector["chain_ranks"], [1, 1])
        self.assertEqual(vector["differentials"][1]["rows"], [[2]])
        self.assertEqual(
            vector["homology"], [{"free_rank": 0, "torsion": [2]}, {"free_rank": 0, "torsion": []}]
        )
        self.assertEqual(vector["base_change"]["abstract_homology"], [1, 1])
        self.assertEqual(vector["base_change"]["fresh_homology"], [0, 0])
        self.assertEqual(vector["base_change"]["degree_defects"], [1, 1])

    def test_only_the_required_prefix_is_generated(self):
        original = compression._lex_bounded_functions
        requested = []

        def guarded(m, n):
            for i, function in enumerate(original(m, n)):
                if i >= 2:
                    raise AssertionError("The computation requested an unnecessary third function.")
                requested.append(function)
                yield function

        with patch.object(compression, "_lex_bounded_functions", guarded):
            report = compression.compress_occupancy_map(13, 5)
        self.assertEqual(len(requested), 2)
        self.assertEqual(report["source_count"], 96096000)

    def test_validation_and_empty_domain(self):
        for m, n in ((True, 5), (13, False), (13.0, 5), (13, 5.0), ("13", 5)):
            with self.subTest(m=m, n=n), self.assertRaises(TypeError):
                compression.compress_occupancy_map(m, n)
        for m, n in ((-1, 5), (1, 0), (1, -1), (16, 5)):
            with self.subTest(m=m, n=n), self.assertRaises(ValueError):
                compression.compress_occupancy_map(m, n)
        empty = compression.compress_occupancy_map(0, 2)
        self.assertEqual(empty["profiles"], ((2, 0, 0, 0),))
        self.assertEqual(empty["fiber_sizes"], (1,))
        self.assertEqual(empty["first_functions"], ((),))
        self.assertEqual(empty["compressed_labels"], (0,))
        self.assertEqual(empty["tail_profile_labels"], ())


if __name__ == "__main__":
    unittest.main()
