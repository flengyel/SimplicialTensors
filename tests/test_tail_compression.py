"""Regression tests for the integral simplicial tail-compression maps."""

import unittest

from experiments.integral_tensor_homology.fiber_experiments import occupancy_profile_map
from simplicial_tensors.fiber_compression import (
    FiberTailCompression,
    finite_fiber_tensor,
)
from simplicial_tensors.integral_tensor_complex import (
    integral_generated_complex,
    normalized_faces,
)
from simplicial_tensors.rank_shifted import SparseTensor


class TailCompressionTests(unittest.TestCase):
    def test_inverse_on_generators_faces_and_degeneracies(self):
        for labels, q in [
            ((0,), 1),
            ((1, 0), 2),
            ((2, 1, 0, 1, 1, 2), 3),
            ((0, 3, 2, 0, 1), 4),
            ((1, 2, 3, 0, 0, 1, 2, 3, 3), 4),
        ]:
            compression = FiberTailCompression(labels, q)
            for relation in (False, True):
                t = finite_fiber_tensor(labels, q, relation=relation)
                small = finite_fiber_tensor(compression.compressed_labels, q, relation=relation)
                self.assertEqual(compression.compress(t), small)
                self.assertEqual(compression.expand(small), t)
                for degree in range(min(t.degree, len(t.shifts)) + 1):
                    for _, z in normalized_faces(t, degree):
                        c = compression.compress(z)
                        self.assertEqual(compression.expand(c), z)
                        for i in range(degree + 1):
                            self.assertEqual(compression.compress(z.degeneracy(i)), c.degeneracy(i))
                            self.assertEqual(compression.expand(c.degeneracy(i)), z.degeneracy(i))
                            if degree:
                                self.assertEqual(compression.compress(z.face(i)), c.face(i))
                                self.assertEqual(compression.expand(c.face(i)), z.face(i))

    def test_tail_off_diagonals_and_mixed_blocks(self):
        c = FiberTailCompression((0, 1, 0, 0, 1), 2)
        # The joint tail map kills unused mixed and off-diagonal blocks.
        for index in [(0, 0, 2), (1, 2, 0), (0, 2, 3)]:
            t = SparseTensor.unit(1, (0, 3, 3), index)
            self.assertFalse(c.compress(t))
            for i in (0, 1):
                self.assertEqual(c.compress(t.degeneracy(i)), c.compress(t).degeneracy(i))
                self.assertEqual(c.compress(t.face(i)), c.compress(t).face(i))

    def test_compressed_homology_matches_small_originals(self):
        for labels, q in [((2, 1, 0, 1, 1, 2), 3), ((0, 3, 2, 0, 1), 4)]:
            c = FiberTailCompression(labels, q)
            for relation in (False, True):
                a = integral_generated_complex(finite_fiber_tensor(labels, q, relation=relation))
                b = integral_generated_complex(
                    finite_fiber_tensor(c.compressed_labels, q, relation=relation)
                )
                self.assertEqual(
                    tuple((h.free_rank, h.torsion) for h in a.homology()),
                    tuple((h.free_rank, h.torsion) for h in b.homology()),
                )
                for prime in (2, 3):
                    ac, bc = a.base_change(prime), b.base_change(prime)
                    self.assertEqual(ac.abstract_homology, bc.abstract_homology)
                    self.assertEqual(ac.fresh_homology, bc.fresh_homology)
                    self.assertEqual(ac.degree_defects, bc.degree_defects)

    def test_original_rshec_profile_example_compresses_to_ten_objects(self):
        data = occupancy_profile_map(6, 4)
        c = FiberTailCompression(data["labels"], len(data["profiles"]))
        self.assertEqual(c.compressed_labels, (4, 3, 3, 3, 3, 0, 1, 2, 3, 4))
        self.assertEqual(len(data["functions"]), 3480)
        for relation, ranks in [(False, (5, 5, 1)), (True, (5, 6, 3, 1))]:
            original = finite_fiber_tensor(data["labels"], 5, relation=relation)
            small = finite_fiber_tensor(c.compressed_labels, 5, relation=relation)
            self.assertEqual(c.compress(original), small)
            self.assertEqual(c.expand(small), original)
            model = integral_generated_complex(small)
            self.assertTrue(model.verify())
            self.assertEqual(model.dimensions, ranks)
            self.assertEqual(
                tuple((h.free_rank, h.torsion) for h in model.homology()),
                ((1, ()),) + ((0, ()),) * (len(ranks) - 1),
            )

    def test_sparse_constructions_match_dense_geometry_and_horn_quotients(self):
        from simplicial_tensors.tensor_geometry import (
            fiber_relation_tensor,
            incidence_matrix,
        )

        labels = (0, 2, 1, 1, 0, 1, 0)
        compression = FiberTailCompression(labels, 3)
        for relation, dense in ((False, incidence_matrix), (True, fiber_relation_tensor)):
            t = finite_fiber_tensor(labels, 3, relation=relation)
            reference = dense(labels)
            self.assertEqual(t.shape, reference.shape)
            self.assertEqual(len(t.entries), int(reference.sum()))
            self.assertTrue(all(reference[i] == value for i, value in t.entries.items()))
            for face in range(3):
                full = integral_generated_complex(t, missing_face=face)
                small = integral_generated_complex(compression.compress(t), missing_face=face)
                self.assertEqual(full.chain_groups(), small.chain_groups())
                self.assertEqual(full.saturation_invariants(), small.saturation_invariants())
                self.assertEqual(
                    full.base_change(2).degree_defects, small.base_change(2).degree_defects
                )
                self.assertTrue(full.verify() and small.verify())

    def test_invalid_inputs(self):
        for labels, q in [((0, 0), 2), ((True, 1), 2), ((0,), 0), ((0,), True)]:
            with self.assertRaises((TypeError, ValueError)):
                FiberTailCompression(labels, q)


if __name__ == "__main__":
    unittest.main()
