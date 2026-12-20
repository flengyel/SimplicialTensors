"""Regression tests for integral generation, relative groups, and base change."""

import math
import random
import unittest
from dataclasses import replace
from fractions import Fraction

import numpy as np
import sympy as sp

from simplicial_tensors.chain_complex import ChainComplex
from simplicial_tensors.chain_maps import ChainMap
from simplicial_tensors.integer_linalg import column_hnf
from simplicial_tensors.integral_tensor_complex import (
    IntegralComplex,
    _verify_hermite,
    integral_generated_complex,
    relative_homology,
)
from simplicial_tensors.rank_shifted import SparseTensor
from simplicial_tensors.tensor_chain_complex import generated_chain_complex
from simplicial_tensors.tensor_geometry import fiber_relation_tensor as relation_tensor
from simplicial_tensors.tensor_geometry import incidence_matrix as incidence


def invariants(complex_):
    return tuple((h.free_rank, h.torsion) for h in complex_.homology())


def field_betti(complex_):
    ranks = tuple(complex_.field.rank(d) for d in complex_.differentials)
    return tuple(
        n - ranks[q] - (ranks[q + 1] if q + 1 < len(ranks) else 0)
        for q, n in enumerate(complex_.dimensions)
    )


class IntegralTensorRegression(unittest.TestCase):
    def assertCertified(self, complex_):
        self.assertTrue(complex_.verify())
        for homology in complex_.homology():
            self.assertTrue(homology.verify())

    def test_vector_one_three(self):
        c = integral_generated_complex([1, 3])
        self.assertEqual(c.dimensions, (1, 1))
        self.assertEqual(c.lifts, (sp.ImmutableMatrix([[1]]), sp.ImmutableMatrix([[2]])))
        self.assertEqual(c.differentials[1], sp.ImmutableMatrix([[2]]))
        self.assertEqual(invariants(c), ((0, (2,)), (0, ())))
        h0 = c.homology()[0]
        self.assertEqual(h0.class_coordinates(sp.Matrix([[1]])), sp.Matrix([[1]]))
        self.assertEqual(h0.class_coordinates(sp.Matrix([[2]])), sp.Matrix([[0]]))
        relation, chain = h0.boundary_witness(sp.Matrix([[2]]))
        self.assertEqual(c.relations[0] * relation + c.differentials[1] * chain, sp.Matrix([[2]]))
        with self.assertRaises(ValueError):
            h0.boundary_witness(sp.Matrix([[1]]))
        self.assertCertified(c)

    def test_reject_saturated_lattice_forged_with_rational_witness(self):
        a = sp.ImmutableMatrix([[2]])
        original = column_hnf(a)
        forged = replace(
            original,
            basis=sp.ImmutableMatrix([[1]]),
            basis_to_generator=sp.ImmutableMatrix([[sp.Rational(1, 2)]]),
            generator_to_basis=sp.ImmutableMatrix([[2]]),
        )
        self.assertEqual(a * forged.basis_to_generator, forged.basis)
        self.assertEqual(forged.basis * forged.generator_to_basis, a)
        self.assertFalse(_verify_hermite(a, forged))
        self.assertFalse(forged.verify())
        c = integral_generated_complex([2])
        corrupt = replace(c, lifts=(sp.ImmutableMatrix([[1]]),), generation_witnesses=(forged,))
        self.assertFalse(corrupt.verify())
        wrong_shape = replace(original, generator_to_basis=sp.zeros(0, 1))
        self.assertFalse(_verify_hermite(a, wrong_shape))

    def test_reject_forged_homology_metadata_and_representatives(self):
        h = integral_generated_complex([1, 3]).homology()[0]
        self.assertFalse(
            replace(
                h, torsion=(4,), orders=(4,), torsion_bounding_chains=2 * h.torsion_bounding_chains
            ).verify()
        )
        self.assertFalse(replace(h, orders=(0,)).verify())
        self.assertFalse(replace(h, free_rank=1).verify())
        self.assertFalse(
            replace(
                h, representatives=sp.zeros(1, 1), torsion_bounding_chains=sp.zeros(1, 1)
            ).verify()
        )
        free = integral_generated_complex([1, 1]).homology()[0]
        self.assertFalse(replace(free, representatives=sp.zeros(1, 1)).verify())
        redundant = relative_homology(sp.zeros(0, 1), sp.Matrix([[2, 4]]))
        rational_bound = sp.ImmutableMatrix([[sp.Rational(1, 2)], [sp.Rational(1, 4)]])
        self.assertEqual(
            redundant.next_differential * rational_bound, 2 * redundant.representatives
        )
        self.assertFalse(replace(redundant, torsion_bounding_chains=rational_bound).verify())

    def test_reject_corrupted_nested_transforms(self):
        c = integral_generated_complex([1, 3])
        h = c.homology()[0]
        bad_smith = replace(h.homology_smith, original=sp.ImmutableMatrix([[3]]))
        self.assertFalse(replace(h, homology_smith=bad_smith).verify())
        first, second = c.generation_witnesses
        bad = replace(second, inverse_transform=sp.ImmutableMatrix([[2]]))
        self.assertFalse(replace(c, generation_witnesses=(first, bad)).verify())
        self.assertFalse(replace(h, cycle_relations=sp.zeros(1, 2)).verify())

    def test_native_chain_maps_and_ambient_coordinates(self):
        c = integral_generated_complex(incidence((2, 1, 0)))
        comparison = c.base_change(2)
        abstract = comparison.abstract_complex
        fresh = comparison.fresh_complex
        kernel = comparison.kernel_complex
        self.assertIsInstance(fresh, ChainComplex)
        self.assertEqual(fresh.ambient_bases, c.ambient_labels)
        p = ChainMap(abstract, fresh, comparison.comparison)
        i = ChainMap(kernel, abstract, kernel.lifts)
        self.assertTrue(i.is_injective())
        self.assertTrue(all(not any(m) for m in p.compose(i).matrices))
        h = c.homology()[1]
        self.assertEqual(h.ambient_representatives, c.lifts[1] * h.representatives)
        self.assertEqual(kernel.homology().homology_dimensions, (0, 0, 1))

    def test_reject_incomplete_base_change_comparison(self):
        b = integral_generated_complex([1, 3]).base_change(2)
        self.assertTrue(b.verify())
        self.assertFalse(replace(b, comparison=()).verify())
        self.assertFalse(replace(b, comparison=b.comparison[:1]).verify())
        self.assertFalse(replace(b, comparison=b.comparison + b.comparison[:1]).verify())
        for name in ("abstract_complex", "fresh_complex", "kernel_complex"):
            c = getattr(b, name)
            short = replace(
                c,
                dimensions=c.dimensions[:1],
                differentials=c.differentials[:1],
                lifts=c.lifts[:1],
                ambient_bases=c.ambient_bases[:1],
            )
            self.assertFalse(replace(b, **{name: short}).verify())
            self.assertFalse(replace(b, **{name: replace(c, modulus=3)}).verify())
        self.assertFalse(replace(b, modulus=3).verify())
        self.assertFalse(replace(b, modulus=None).verify())

    def test_reject_truncated_generated_complex_witness(self):
        c = integral_generated_complex([1, 3])
        names = (
            "dimensions",
            "differentials",
            "relations",
            "lifts",
            "ambient_labels",
            "generator_matrices",
            "generator_vertices",
            "generation_witnesses",
            "relation_generators",
            "relation_witnesses",
        )
        short = replace(c, **{name: getattr(c, name)[:1] for name in names})
        self.assertFalse(short.verify())
        self.assertEqual(invariants(short), ((1, ()),))
        self.assertEqual(invariants(c), ((0, (2,)), (0, ())))
        for name in (
            "generator_matrices",
            "generator_vertices",
            "generation_witnesses",
            "relation_generators",
            "relation_witnesses",
        ):
            self.assertFalse(replace(c, **{name: getattr(c, name)[:1]}).verify())
            self.assertFalse(replace(c, **{name: None}).verify())

    def test_abstract_mod_two_differs_from_fresh_generation(self):
        c = integral_generated_complex([1, 3])
        b = c.base_change(2)
        self.assertEqual(b.abstract_complex.dimensions, (1, 1))
        self.assertEqual(b.fresh_complex.dimensions, (1, 0))
        self.assertEqual(b.abstract_homology, (1, 1))
        self.assertEqual(b.fresh_homology, (1, 0))
        self.assertEqual(b.degree_defects, (0, 1))
        self.assertEqual(c.saturation_invariants(), ((1,), (2,)))
        self.assertTrue(b.verify())

    def test_all_small_vectors_against_gcd_formula(self):
        for a in range(-3, 4):
            for b in range(-3, 4):
                with self.subTest(a=a, b=b):
                    c = integral_generated_complex([a, b])
                    g = math.gcd(a, b)
                    if not g:
                        expected = ((0, ()), (0, ()))
                    elif a == b:
                        expected = ((1, ()), (0, ()))
                    else:
                        d = abs(b - a) // g
                        expected = ((0, (d,) if d > 1 else ()), (0, ()))
                    self.assertEqual(invariants(c), expected)
                    self.assertCertified(c)

    def test_arbitrary_precision(self):
        m = 2**100 + 37
        c = integral_generated_complex([1, 1 + m])
        self.assertEqual(c.homology()[0].torsion, (m,))
        self.assertCertified(c)

    def test_zero_tensor_and_degree_zero(self):
        c = integral_generated_complex(np.zeros((2, 2), dtype=int))
        self.assertEqual(c.dimensions, (0, 0))
        self.assertEqual(invariants(c), ((0, ()), (0, ())))
        self.assertCertified(c)
        z = integral_generated_complex([6])
        self.assertEqual(invariants(z), ((1, ()),))
        self.assertEqual(z.saturation_invariants(), ((6,),))
        self.assertEqual(z.base_change(3).abstract_homology, (1,))
        self.assertEqual(z.base_change(3).fresh_homology, (0,))

    def test_torsion_without_saturation_defect(self):
        c = integral_generated_complex([[1, 2], [1, 3]])
        self.assertEqual(invariants(c), ((0, (2,)), (0, ())))
        self.assertEqual(c.saturation_invariants(), ((1,), (1,)))
        b = c.base_change(2)
        self.assertEqual(b.degree_defects, (0, 0))
        self.assertEqual(b.abstract_homology, (1, 1))
        self.assertEqual(b.fresh_homology, (1, 1))
        self.assertTrue(b.verify())

    def test_saturation_defect_without_homology_torsion(self):
        c = integral_generated_complex([2, 4])
        self.assertEqual(invariants(c), ((0, ()), (0, ())))
        b = c.base_change(2)
        self.assertEqual(b.degree_defects, (1, 1))
        self.assertEqual(b.abstract_homology, (0, 0))
        self.assertEqual(b.fresh_homology, (0, 0))
        self.assertTrue(b.verify())

    def test_matrix_family_arbitrary_h1_torsion(self):
        for m in (1, 2, 3, 6, 101):
            a = [[m - 1, m, 0], [m, m - 1, m - 1], [0, m - 1, m]]
            c = integral_generated_complex(a)
            self.assertEqual(c.dimensions, (1, 2, 1))
            self.assertEqual(invariants(c), ((0, ()), (0, (m,) if m > 1 else ()), (0, ())))
            self.assertCertified(c)

    def test_reverse_permutation_matrix_and_relation_tensor(self):
        p = integral_generated_complex(incidence((2, 1, 0)))
        t = integral_generated_complex(relation_tensor((2, 1, 0)))
        self.assertEqual(invariants(p), ((0, ()), (0, (2,)), (0, ())))
        self.assertEqual(invariants(t), ((0, ()), (1, ()), (0, ())))
        self.assertCertified(p)
        self.assertCertified(t)

    def test_three_axis_relation_tensor_torsion(self):
        c = integral_generated_complex(relation_tensor((1, 2, 3, 0)))
        self.assertEqual(invariants(c), ((0, ()), (0, (2,)), (0, ()), (0, ())))
        self.assertCertified(c)

    def test_sparse_explicit_degree_and_tail_shifts(self):
        # Extra tail coordinates do not supply additional simplicial vertices.
        t = SparseTensor(1, (0, 2), {(0, 0): 1, (1, 1): 3, (1, 3): 4})
        c = integral_generated_complex(t)
        self.assertEqual(len(c.dimensions), 2)
        self.assertCertified(c)
        # Positive shifts on every axis are allowed; no ambient acyclicity claim is used.
        tail = SparseTensor(0, (1, 2), {(1, 1): 1})
        self.assertEqual(invariants(integral_generated_complex(tail)), ((1, ()),))

    def test_horn_quotient_retains_chain_torsion(self):
        c = integral_generated_complex([1, 3], missing_face=1)
        self.assertEqual(c.chain_groups(), ((0, (3,)), (1, ())))
        self.assertEqual(invariants(c), ((0, ()), (1, ())))
        h1 = c.homology()[1]
        self.assertEqual(abs(int(h1.representatives[0, 0])), 3)
        self.assertCertified(c)

    def test_horn_homology_is_zero_or_one_top_free_generator(self):
        rng = random.Random(8122026)
        for degree in range(1, 4):
            for axes in range(1, 4):
                shape = (degree + 1,) * axes
                for trial in range(2):
                    a = np.array(
                        [rng.randrange(-3, 4) for _ in range(math.prod(shape))], dtype=object
                    ).reshape(shape)
                    for missing in range(degree + 1):
                        with self.subTest(degree=degree, axes=axes, trial=trial, missing=missing):
                            c = integral_generated_complex(a, missing_face=missing)
                            h = c.homology()
                            for q, group in enumerate(h):
                                self.assertFalse(group.torsion)
                                self.assertEqual(
                                    group.free_rank, 0
                                ) if q != degree else self.assertIn(group.free_rank, (0, 1))
                            for q, (free, torsion) in enumerate(c.chain_groups()):
                                if q < degree - 1 or degree > axes:
                                    self.assertEqual((free, torsion), (0, ()))
                            self.assertCertified(c)

    def test_general_relative_precycles_and_dependent_relations(self):
        h = relative_homology(sp.Matrix([[2]]), sp.zeros(1, 0), sp.zeros(1, 0), sp.Matrix([[3, 6]]))
        self.assertEqual((h.free_rank, h.torsion), (1, ()))
        self.assertEqual(h.precycle_basis, sp.Matrix([[3]]))
        self.assertTrue(h.verify())
        h0 = relative_homology(sp.zeros(0, 1), sp.zeros(1, 0), sp.Matrix([[2, 4]]))
        self.assertEqual((h0.free_rank, h0.torsion), (0, (2,)))
        self.assertTrue(h0.verify())
        r, b = h0.boundary_witness(sp.Matrix([[6]]))
        self.assertEqual(sp.Matrix([[2, 4]]) * r, sp.Matrix([[6]]))

    def test_mapping_cone_resolves_relative_quotient(self):
        c = IntegralComplex((1,), (sp.zeros(0, 1),), (sp.Matrix([[2]]),))
        self.assertEqual(invariants(c), ((0, (2,)),))
        free = c.relative_free_model()
        self.assertEqual(invariants(free), ((0, (2,)), (0, ())))
        self.assertEqual(c.base_change(2).abstract_homology, (1,))
        self.assertEqual(free.base_change(2).abstract_homology, (1, 1))
        horn = integral_generated_complex([1, 3], missing_face=1)
        cone = horn.relative_free_model()
        self.assertEqual(invariants(cone)[:2], invariants(horn))
        self.assertEqual(cone.base_change(3).abstract_homology, (0, 1, 0))
        self.assertEqual(horn.base_change(3).abstract_homology, (0, 0))

    def test_invalid_complex_and_relative_submodule(self):
        with self.assertRaises(ValueError):
            IntegralComplex((1, 1, 1), (sp.zeros(0, 1), sp.eye(1), sp.eye(1)))
        with self.assertRaises(ValueError):
            IntegralComplex((1, 1), (sp.zeros(0, 1), sp.eye(1)), (sp.Matrix([[2]]), sp.eye(1)))

    def test_input_validation(self):
        for a in ([1.0, 3.0], [True, 3], [Fraction(1, 2), 3], [], 2):
            with self.subTest(a=a), self.assertRaises((TypeError, ValueError)):
                integral_generated_complex(a)
        t = SparseTensor(1, (0,), {(0,): Fraction(1, 2)})
        with self.assertRaises(TypeError):
            integral_generated_complex(t)
        for missing in (True, -1, 2, 0.5):
            with self.subTest(missing=missing), self.assertRaises((TypeError, ValueError)):
                integral_generated_complex([1, 3], missing_face=missing)
        for p in (None, 0, 1, 4, True, 2.0):
            with self.subTest(p=p), self.assertRaises(ValueError):
                integral_generated_complex([1, 3]).base_change(p)

    def test_independent_field_implementation(self):
        rng = random.Random(20261217)
        inputs = [[1, 3], [[1, 2], [1, 3]], incidence((2, 1, 0)), relation_tensor((1, 2, 3, 0))]
        inputs += [
            np.array([rng.randrange(-2, 4) for _ in range(9)], dtype=object).reshape(3, 3)
            for _ in range(3)
        ]
        for a in inputs:
            degree = min(np.asarray(a).shape) - 1
            for missing in (None, 0, degree):
                c = integral_generated_complex(a, missing_face=missing)
                q = generated_chain_complex(a, missing_face=missing)
                self.assertEqual(tuple(h.free_rank for h in c.homology()), field_betti(q))
                for p in (2, 3):
                    existing = generated_chain_complex(a, missing_face=missing, modulus=p)
                    comparison = c.base_change(p)
                    self.assertEqual(comparison.fresh_complex.dimensions, existing.dimensions)
                    self.assertEqual(comparison.fresh_homology, field_betti(existing))
                    self.assertTrue(comparison.verify())
                self.assertCertified(c)

    def assertBaseChangeExact(self, complex_, comparison):
        self.assertTrue(comparison.verify())
        field = comparison.abstract_complex.field
        abstract = comparison.abstract_complex
        fresh = comparison.fresh_complex
        kernel = comparison.kernel_complex
        for q in range(len(complex_.dimensions)):
            i_q = kernel.lifts[q]
            f_q = comparison.comparison[q]
            self.assertEqual(field.rank(i_q), i_q.cols)
            self.assertEqual(field.rank(f_q), f_q.rows)
            self.assertFalse(any(field.matmul(f_q, i_q)))
            self.assertEqual(
                kernel.dimensions[q] + fresh.dimensions[q], abstract.dimensions[q]
            )
            if q:
                a_q = abstract.differentials[q]
                b_q = fresh.differentials[q]
                k_q = kernel.differentials[q]
                self.assertEqual(
                    field.matmul(a_q, i_q), field.matmul(kernel.lifts[q - 1], k_q)
                )
                self.assertEqual(
                    field.matmul(b_q, f_q),
                    field.matmul(comparison.comparison[q - 1], a_q),
                )
            h_q = complex_.lifts[q]
            r_q = complex_.relations[q]
            u_q = abstract.lifts[q]
            v_q = fresh.lifts[q]
            hr = field.matmul(h_q, r_q)
            diff = field.matrix(field.matmul(h_q, u_q) - field.matmul(v_q, f_q))
            self.assertEqual(field.rank(hr.row_join(diff)), field.rank(hr))

    def test_custom_lattice_lift_base_change_descent_and_diagnostics(self):
        e1 = sp.Matrix([[1], [0]])
        e2 = sp.Matrix([[0], [1]])

        # 1. Ranks (1, 1), d1 = h0 = [1], h1 = [2].
        c1 = IntegralComplex(
            (1, 1),
            (sp.zeros(0, 1), sp.Matrix([[1]])),
            lifts=(sp.Matrix([[1]]), sp.Matrix([[2]])),
        )
        with self.assertRaisesRegex(ValueError, r"descend.*degree 1.*modulo 2"):
            c1.base_change(2)
        bc1_mod3 = c1.base_change(3)
        self.assertBaseChangeExact(c1, bc1_mod3)
        self.assertTrue(
            ChainMap(
                bc1_mod3.abstract_complex, bc1_mod3.fresh_complex, bc1_mod3.comparison
            ).is_isomorphism()
        )
        self.assertEqual(bc1_mod3.abstract_homology, (0, 0))
        self.assertEqual(bc1_mod3.fresh_homology, (0, 0))

        # 2. Ranks (2, 1), h0 = I2, h1 = [2], R = (e1, zeros(1, 0)), d1 = e1.
        c2 = IntegralComplex(
            (2, 1),
            (sp.zeros(0, 2), e1),
            relations=(e1, sp.zeros(1, 0)),
            lifts=(sp.eye(2), sp.Matrix([[2]])),
        )
        bc2 = c2.base_change(2)
        self.assertBaseChangeExact(c2, bc2)
        self.assertEqual(bc2.abstract_homology, (1, 1))
        self.assertEqual(bc2.fresh_homology, (1, 0))
        self.assertEqual(bc2.degree_defects, (0, 1))

        # 3. Same data except d1 = e2 -> fails descent in degree 1 at p = 2.
        c3 = IntegralComplex(
            (2, 1),
            (sp.zeros(0, 2), e2),
            relations=(e1, sp.zeros(1, 0)),
            lifts=(sp.eye(2), sp.Matrix([[2]])),
        )
        with self.assertRaisesRegex(ValueError, r"descend.*degree 1.*modulo 2"):
            c3.base_change(2)

        # 4. Ranks (2, 2), h0 = h1 = diag(2, 1), d1 = I2 -> descends at p = 2.
        c4 = IntegralComplex(
            (2, 2),
            (sp.zeros(0, 2), sp.eye(2)),
            lifts=(sp.diag(2, 1), sp.diag(2, 1)),
        )
        bc4 = c4.base_change(2)
        self.assertBaseChangeExact(c4, bc4)
        self.assertEqual(bc4.kernel_complex.field.rank(bc4.kernel_complex.differentials[1]), 1)
        self.assertEqual(bc4.fresh_complex.field.rank(bc4.fresh_complex.differentials[1]), 1)
        self.assertEqual(bc4.degree_defects, (1, 1))

        # 5. Control: integral_generated_complex([1, 3]).
        c5 = integral_generated_complex([1, 3])
        self.assertEqual(c5.differentials[1], sp.ImmutableMatrix([[2]]))
        self.assertEqual(c5.homology()[0].torsion, (2,))
        bc5 = c5.base_change(2)
        self.assertBaseChangeExact(c5, bc5)
        self.assertEqual(bc5.abstract_homology, (1, 1))
        self.assertEqual(bc5.fresh_homology, (1, 0))
        self.assertEqual(bc5.degree_defects, (0, 1))

    def test_verifiers_reject_malformed_evidence_and_partial_provenance(self):
        from simplicial_tensors.integer_linalg import column_hnf

        # IntegralComplex tampering (Batch 3 §4 item 3).
        c = integral_generated_complex([1, 3], missing_face=1)
        self.assertTrue(c.verify())

        # generation_witnesses=1 -> returns False instead of raising TypeError.
        self.assertFalse(replace(c, generation_witnesses=1).verify())

        # Unhashable row label -> returns False instead of raising TypeError.
        bad_labels = (([0],), c.ambient_labels[1])
        self.assertFalse(replace(c, ambient_labels=bad_labels).verify())

        # Wrong generator shape -> returns False.
        bad_gens = (sp.zeros(2, 2), c.generator_matrices[1])
        self.assertFalse(replace(c, generator_matrices=bad_gens).verify())

        # Deeper failure: valid matching HNF witness for ill-shaped relation generator matrix.
        bad_rel_gen = sp.Matrix([[1], [0]])
        bad_rel_hnf = column_hnf(bad_rel_gen)
        self.assertTrue(bad_rel_hnf.verify())
        self.assertFalse(
            replace(
                c,
                relation_generators=(bad_rel_gen, c.relation_generators[1]),
                relation_witnesses=(bad_rel_hnf, c.relation_witnesses[1]),
            ).verify()
        )

        # Inconsistent partial provenance: input_tensor=None with generation data still attached.
        self.assertFalse(replace(c, input_tensor=None).verify())

        # Genuinely custom complex without generation data remains valid.
        custom = IntegralComplex((1, 1), (sp.zeros(0, 1), sp.Matrix([[2]])))
        self.assertTrue(custom.verify())

        # RelativeHomology tampering -> returns False instead of raising.
        h0 = c.homology()[0]
        self.assertTrue(h0.verify())
        for tampered in (
            replace(h0, representatives=[[1]]),
            replace(h0, precycle_smith=None),
            replace(h0, precycle_hermite=None),
            replace(h0, homology_smith=None),
            replace(h0, free_rank=True),
            replace(h0, torsion=[2]),
            replace(h0, ambient_lift=[[1]]),
        ):
            self.assertFalse(tampered.verify())

        # BaseChangeComparison tampering & F_3 negative-map authentication distinction (§4 item 5).
        c_abs = integral_generated_complex([1, 3])
        self.assertEqual(c_abs.differentials[1], sp.ImmutableMatrix([[2]]))
        self.assertEqual(c_abs.homology()[0].torsion, (2,))
        bc3 = c_abs.base_change(3)
        self.assertBaseChangeExact(c_abs, bc3)

        # Replacing comparison by its negative over F_3 still satisfies exactness (verify() is True),
        # while origin check against original lifts & relations distinguishes the ambient map.
        neg_comp = tuple(
            bc3.abstract_complex.field.matrix(-m) for m in bc3.comparison
        )
        neg_bc3 = replace(bc3, comparison=neg_comp)
        self.assertTrue(neg_bc3.verify())
        field3 = bc3.abstract_complex.field
        # Ambient compatibility h_0 u_0 - v_0 f_0 in im(h_0 r_0) fails for -f_0 over F_3!
        h0_lift = c_abs.lifts[0]
        u0 = bc3.abstract_complex.lifts[0]
        v0 = bc3.fresh_complex.lifts[0]
        diff_neg = field3.matrix(
            field3.matmul(h0_lift, u0) - field3.matmul(v0, neg_bc3.comparison[0])
        )
        self.assertTrue(any(diff_neg))

        # Malformed BaseChangeComparison fields return False instead of raising.
        for tampered in (
            replace(bc3, comparison=1),
            replace(bc3, comparison=([[1]], [[1]])),
            replace(bc3, abstract_complex=None),
            replace(bc3, modulus=4),
        ):
            self.assertFalse(tampered.verify())

    def test_verify_rejects_malformed_generator_vertices_and_out_of_range_zero_rows(self):
        # 1. Structure & scalar type checks on generator_vertices before equality.
        c = integral_generated_complex([1, 3], missing_face=1)
        self.assertTrue(c.verify())
        for bad_verts in (
            ((False,), (True,)),
            ((0.0,), (1.0,)),
            np.array([[0], [1]]),
            ((np.array([0, 1]),), (1,)),
        ):
            with self.subTest(bad_verts=repr(bad_verts)):
                tampered = replace(c, generator_vertices=(bad_verts, c.generator_vertices[1]))
                self.assertIs(tampered.verify(), False)

        # 2. Out-of-range ambient label on a zero lift row must be rejected even though
        #    its standalone Hermite witness verifies.
        zero_complex = integral_generated_complex([0, 0])
        self.assertTrue(zero_complex.verify())
        zero_gen = sp.ImmutableDenseMatrix(1, 2, [0, 0])
        zero_hnf = column_hnf(zero_gen)
        self.assertTrue(zero_hnf.verify())
        bad_zero_row = replace(
            zero_complex,
            ambient_labels=(((99,),), zero_complex.ambient_labels[1]),
            lifts=(sp.ImmutableDenseMatrix(1, 0, []), zero_complex.lifts[1]),
            generator_matrices=(zero_gen, zero_complex.generator_matrices[1]),
            generation_witnesses=(zero_hnf, zero_complex.generation_witnesses[1]),
        )
        self.assertIs(bad_zero_row.verify(), False)

        # Genuine zero row with valid degree-0 label (0,) still verifies.
        valid_zero_row = replace(
            bad_zero_row,
            ambient_labels=(((0,),), zero_complex.ambient_labels[1]),
        )
        self.assertIs(valid_zero_row.verify(), True)

        # Explicit shifts extend the valid degree-q ambient range to 0 <= i_j < q + 1 + s_j.
        shifted_zero = integral_generated_complex(SparseTensor(1, (2,), {}))
        valid_shifted_zero = replace(
            shifted_zero,
            ambient_labels=(((0,), (2,)), shifted_zero.ambient_labels[1]),
            lifts=(sp.ImmutableDenseMatrix(2, 0, []), shifted_zero.lifts[1]),
            generator_matrices=(sp.ImmutableDenseMatrix(2, 2, [0, 0, 0, 0]), shifted_zero.generator_matrices[1]),
            generation_witnesses=(column_hnf(sp.ImmutableDenseMatrix(2, 2, [0, 0, 0, 0])), shifted_zero.generation_witnesses[1]),
        )
        self.assertIs(valid_shifted_zero.verify(), True)
        oob_shifted_zero = replace(
            valid_shifted_zero,
            ambient_labels=(((0,), (3,)), shifted_zero.ambient_labels[1]),
        )
        self.assertIs(oob_shifted_zero.verify(), False)

        # Custom complexes retain arbitrary ambient names without generated-tensor bounds.
        custom_named = IntegralComplex(
            (1, 1),
            (sp.zeros(0, 1), sp.Matrix([[2]])),
            ambient_labels=(("vertex_a",), ("edge_ab",)),
        )
        self.assertIs(custom_named.verify(), True)

    def test_masked_inputs_rejected_for_integral_tensors_and_relations(self):
        for hidden in (3, 999):
            with self.subTest(hidden=hidden):
                with self.assertRaises(TypeError):
                    integral_generated_complex(np.ma.array([1, hidden], mask=[0, 1]))
                with self.assertRaises(TypeError):
                    integral_generated_complex([np.ma.array([1, hidden], mask=[0, 1])])
                with self.assertRaises(TypeError):
                    relative_homology(sp.zeros(0, 1), np.ma.array([[hidden]], mask=True))
                with self.assertRaises(TypeError):
                    relative_homology(
                        sp.zeros(0, 1),
                        sp.zeros(1, 0),
                        relations=np.ma.array([[hidden]], mask=True),
                    )
                with self.assertRaises(TypeError):
                    relative_homology(sp.zeros(0, 2), [np.ma.array([1, hidden], mask=[0, 1])])
                with self.assertRaises(TypeError):
                    IntegralComplex(
                        (1,),
                        (sp.zeros(0, 1),),
                        relations=(np.ma.array([[hidden]], mask=True),),
                    )
        for obj_bad in (
            np.array([1, np.ma.masked], dtype=object),
            [1, np.ma.masked],
        ):
            with self.assertRaises(TypeError):
                integral_generated_complex(obj_bad)
        with self.assertRaises(TypeError):
            SparseTensor(1, (0,), {(0,): 1, (1,): np.ma.masked})
        with self.assertRaises(TypeError):
            relative_homology(sp.zeros(0, 1), [[np.ma.masked]])
        with self.assertRaises(TypeError):
            relative_homology(sp.zeros(0, 1), np.array([[np.ma.masked]], dtype=object))

        # Positive controls: fully specified arrays including all-false masks.
        c_ok = integral_generated_complex(np.ma.array([1, 3], mask=[0, 0]))
        self.assertEqual(c_ok.differentials[1], sp.ImmutableMatrix([[2]]))
        self.assertTrue(c_ok.verify())
        h_ok = relative_homology(sp.zeros(0, 1), np.ma.array([[2]], mask=False))
        self.assertEqual(h_ok.torsion, (2,))
        self.assertTrue(h_ok.verify())


if __name__ == "__main__":
    unittest.main()
