"""Regression tests for integer lattices and independently checked witnesses.

The independent normal-form oracle is SymPy 1.14's public matrix API.
"""

import random
import unittest
from dataclasses import replace
from fractions import Fraction
from functools import reduce
from itertools import combinations, product
from math import gcd

import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form as reference_hnf
from sympy.matrices.normalforms import smith_normal_form as reference_snf

from simplicial_tensors.integer_linalg import (
    column_hnf,
    coordinates,
    free_homology,
    integer_matrix,
    integral_kernel,
    lattice_quotient,
    saturation,
    smith_normal_form,
)


class IntegerNormalFormTests(unittest.TestCase):
    def check_normal_forms(self, A):
        h = column_hnf(A)
        self.assertTrue(h.verify(), A)
        self.assertEqual(h.basis, reference_hnf(A), A)
        s = smith_normal_form(A)
        self.assertTrue(s.verify(), A)
        expected = reference_snf(A, domain=sp.ZZ)
        expected_invariants = tuple(
            abs(int(expected[i, i])) for i in range(min(A.shape)) if expected[i, i]
        )
        self.assertEqual(s.invariants, expected_invariants, A)

    def test_empty_rectangles_and_zero_matrices(self):
        for rows, cols in product(range(5), repeat=2):
            with self.subTest(rows=rows, cols=cols):
                A = sp.ImmutableMatrix.zeros(rows, cols)
                self.check_normal_forms(A)
                self.assertEqual(integral_kernel(A), sp.eye(cols))
                self.assertEqual(column_hnf(A).basis.shape, (rows, 0))

    def test_exhaustive_two_by_two(self):
        for entries in product(range(-2, 3), repeat=4):
            self.check_normal_forms(sp.ImmutableMatrix(2, 2, entries))

    def test_random_rectangular_forms(self):
        rng = random.Random(20261217)
        for rows, cols in product(range(6), repeat=2):
            for trial in range(10):
                A = sp.ImmutableMatrix(rows, cols, lambda i, j: rng.randrange(-20, 21))
                self.check_normal_forms(A)

    def test_smith_determinantal_divisors(self):
        # This check uses gcds of minors, without a second normal-form routine.
        rng = random.Random(28017)
        for trial in range(40):
            A = sp.ImmutableMatrix(3, 4, lambda i, j: rng.randrange(-9, 10))
            result = smith_normal_form(A)
            previous = 1
            expected = []
            for size in range(1, 4):
                minors = [
                    abs(int(A.extract(rows, cols).det()))
                    for rows in combinations(range(3), size)
                    for cols in combinations(range(4), size)
                ]
                divisor = reduce(gcd, minors, 0)
                if divisor == 0:
                    break
                expected.append(divisor // previous)
                previous = divisor
            self.assertEqual(result.invariants, tuple(expected))

    def test_nondividing_initial_diagonal(self):
        for diag_entries, expected in (
            ((2, 3), (1, 6)),
            ((6, 10), (2, 30)),
            ((6, 10, 15), (1, 30, 30)),
        ):
            with self.subTest(diag=diag_entries):
                result = smith_normal_form(sp.diag(*diag_entries))
                self.assertEqual(result.invariants, expected)
                self.assertTrue(result.verify())

    def test_elementary_operation_inverse_tracking_with_negative_multipliers(self):
        from simplicial_tensors.integer_linalg import (
            _add_column,
            _add_row,
            _identity,
            _matrix,
            _negate_column,
            _swap_columns,
        )

        A = sp.ImmutableMatrix([[3, -2, 5], [1, 4, -7], [-6, 2, 1]])
        m, n = A.shape
        work = [[int(A[i, j]) for j in range(n)] for i in range(m)]
        U, U_inv = _identity(m), _identity(m)
        V, V_inv = _identity(n), _identity(n)

        # Apply a mixed sequence of swaps, negations, and positive/negative row & col adds.
        _add_row(work, 1, 0, -3)
        _add_row(U, 1, 0, -3)
        _add_column(U_inv, 0, 1, 3)

        work[0], work[2] = work[2], work[0]
        U[0], U[2] = U[2], U[0]
        _swap_columns(U_inv, 0, 2)

        work[2] = [-x for x in work[2]]
        U[2] = [-x for x in U[2]]
        _negate_column(U_inv, 2)

        _add_row(work, 0, 2, 4)
        _add_row(U, 0, 2, 4)
        _add_column(U_inv, 2, 0, -4)

        _add_column(work, 2, 1, -5)
        _add_column(V, 2, 1, -5)
        _add_row(V_inv, 1, 2, 5)

        _swap_columns(work, 0, 1)
        _swap_columns(V, 0, 1)
        V_inv[0], V_inv[1] = V_inv[1], V_inv[0]

        _negate_column(work, 1)
        _negate_column(V, 1)
        V_inv[1] = [-x for x in V_inv[1]]

        _add_column(work, 0, 2, 2)
        _add_column(V, 0, 2, 2)
        _add_row(V_inv, 2, 0, -2)

        U_m, U_inv_m = _matrix(U, m, m), _matrix(U_inv, m, m)
        V_m, V_inv_m = _matrix(V, n, n), _matrix(V_inv, n, n)
        W_m = _matrix(work, m, n)
        self.assertEqual(U_m * A * V_m, W_m)
        self.assertEqual(U_inv_m, integer_matrix(U_m.inv()))
        self.assertEqual(V_inv_m, integer_matrix(V_m.inv()))
        self.assertEqual(U_m * U_inv_m, sp.eye(m))
        self.assertEqual(U_inv_m * U_m, sp.eye(m))
        self.assertEqual(V_m * V_inv_m, sp.eye(n))
        self.assertEqual(V_inv_m * V_m, sp.eye(n))

    def test_hnf_and_smith_kernels_have_mutual_unimodular_basis_change(self):
        test_matrices = [sp.ImmutableMatrix(2, 2, e) for e in product((-1, 0, 1), repeat=4)]
        test_matrices.extend(
            [
                sp.ImmutableMatrix.zeros(0, 0),
                sp.ImmutableMatrix.zeros(0, 3),
                sp.ImmutableMatrix.zeros(3, 0),
                sp.ImmutableMatrix.zeros(2, 4),
                sp.ImmutableMatrix([[2, 1, 1]]),
                sp.ImmutableMatrix([[2, 3, 5]]),
                sp.ImmutableMatrix([[2, 4, 6], [1, 2, 3]]),
                sp.ImmutableMatrix([[2**100 + 3, 2**100 + 5, -2**100 - 1]]),
            ]
        )
        rng = random.Random(20261219)
        for rows, cols in ((2, 4), (3, 5), (4, 4)):
            for _ in range(5):
                test_matrices.append(
                    sp.ImmutableMatrix(rows, cols, lambda i, j: rng.randrange(-6, 7))
                )

        for A in test_matrices:
            hnf = column_hnf(A)
            smith = smith_normal_form(A)
            self.assertTrue(hnf.verify())
            self.assertTrue(smith.verify())
            self.assertEqual(hnf.rank, smith.rank)
            self.assertEqual(hnf.Y * hnf.X, sp.eye(hnf.rank))
            z = A.cols - hnf.rank
            K = integral_kernel(A)
            self.assertEqual(K, hnf.transform[:, :z])
            L = smith.right[:, smith.rank :]
            self.assertEqual(K.shape, (A.cols, z))
            self.assertEqual(L.shape, (A.cols, z))
            # Obtain integral transition matrices independently from the two inverse transforms.
            P = integer_matrix(hnf.inverse_transform[:z, :] * L)
            Q = integer_matrix(smith.right_inverse[smith.rank :, :] * K)
            self.assertEqual(K * P, L)
            self.assertEqual(L * Q, K)
            self.assertEqual(P * Q, sp.eye(z))
            self.assertEqual(Q * P, sp.eye(z))

    def test_parity_kernel_2_1_1_and_torsion_homology(self):
        A = sp.ImmutableMatrix([[2, 1, 1]])
        w = sp.ImmutableMatrix([[-1], [1], [1]])
        v = sp.ImmutableMatrix([[0], [1], [-1]])
        self.assertEqual(A * w, sp.zeros(1, 1))
        self.assertEqual(A * v, sp.zeros(1, 1))
        # Incomplete rational-cleared basis misses w.
        incomplete = sp.ImmutableMatrix([[-1, -1], [2, 0], [0, 2]])
        self.assertEqual(A * incomplete, sp.zeros(1, 2))
        with self.assertRaises(ValueError):
            coordinates(incomplete, w)
        # Full integral kernel represents both w and v integrally.
        K = integral_kernel(A)
        self.assertEqual(K * coordinates(K, w), w)
        self.assertEqual(K * coordinates(K, v), v)
        # With incoming column 2*w, H = Z (+) Z/2; w does not bound and 2*w bounds.
        incoming = 2 * w
        h = free_homology(A, incoming)
        self.assertTrue(h.verify())
        self.assertEqual((h.free_rank, h.torsion), (1, (2,)))
        with self.assertRaises(ValueError):
            h.solve_boundary(w)
        bound = h.solve_boundary(2 * w)
        self.assertEqual(incoming * bound, 2 * w)

    def test_arbitrary_precision(self):
        large = 2**180 + 17
        A = sp.ImmutableMatrix([[large, large + 1, -large], [2 * large, 2 * large + 2, large]])
        self.check_normal_forms(A)
        self.assertEqual(smith_normal_form(A).invariants, (1, 3 * large))

    def test_hnf_retains_index(self):
        result = column_hnf(sp.Matrix([[6, 10, 14], [12, 20, 28]]))
        self.assertEqual(result.basis, sp.Matrix([[2], [4]]))
        self.assertEqual(result.original * result.X, result.basis)
        self.assertEqual(result.basis * result.Y, result.original)
        with self.assertRaises(ValueError):
            coordinates(result.basis, sp.Matrix([[1], [2]]))

    def test_input_coefficients_are_exact(self):
        for entry in (True, False, 1.0, 1.5, sp.Float(2), sp.Rational(2, 3), "2"):
            with self.subTest(entry=entry), self.assertRaises(TypeError):
                integer_matrix([[entry]])
        self.assertEqual(integer_matrix([[Fraction(4, 2)]]), sp.Matrix([[2]]))

    def test_tampered_witnesses_are_rejected(self):
        h = column_hnf(sp.Matrix([[2, 3], [0, 5]]))
        self.assertFalse(replace(h, basis=2 * h.basis).verify())
        s = smith_normal_form(sp.Matrix([[2, 0], [0, 6]]))
        self.assertFalse(replace(s, left=2 * s.left).verify())
        self.assertFalse(replace(s, diagonal=sp.diag(1, 12)).verify())


class LatticeAndHomologyTests(unittest.TestCase):
    def test_coordinates_empty_targets(self):
        self.assertEqual(coordinates(sp.Matrix([[2]]), sp.zeros(1, 0)), sp.zeros(1, 0))
        self.assertEqual(coordinates(sp.zeros(4, 0), sp.zeros(4, 3)), sp.zeros(0, 3))
        self.assertEqual(coordinates(sp.zeros(0, 0), sp.zeros(0, 3)), sp.zeros(0, 3))
        with self.assertRaises(ValueError):
            coordinates(sp.zeros(2, 1), sp.zeros(2, 0))

    def test_coordinates_reject_nonmembership_and_dependence(self):
        with self.assertRaises(ValueError):
            coordinates(sp.Matrix([[2]]), sp.Matrix([[1]]))
        with self.assertRaises(ValueError):
            coordinates(sp.Matrix([[1], [0]]), sp.Matrix([[0], [1]]))
        with self.assertRaises(ValueError):
            coordinates(sp.Matrix([[1, 1]]), sp.Matrix([[1]]))
        with self.assertRaises(ValueError):
            coordinates(sp.zeros(1, 0), sp.Matrix([[1]]))

    def test_full_kernel_not_individually_cleared_rational_basis(self):
        A = sp.Matrix([[2, 3, 5]])
        actual = integral_kernel(A)
        witness = sp.Matrix([[-4], [1], [1]])
        self.assertEqual(A * witness, sp.zeros(1, 1))
        self.assertEqual(actual * coordinates(actual, witness), witness)
        # Clearing each rational null vector separately misses this cycle.
        incomplete = sp.Matrix([[-3, -5], [2, 0], [0, 2]])
        with self.assertRaises(ValueError):
            coordinates(incomplete, witness)

    def test_saturation_is_separate(self):
        A = sp.Matrix([[2, 4], [4, 8], [0, 0]])
        result = saturation(A)
        self.assertTrue(result.verify())
        self.assertEqual(result.defect.torsion, (2,))
        self.assertEqual(result.defect.free_rank, 0)
        self.assertEqual(
            result.basis * coordinates(result.basis, sp.Matrix([[1], [2], [0]])),
            sp.Matrix([[1], [2], [0]]),
        )
        self.assertNotEqual(column_hnf(A).basis, result.basis)

    def test_quotient_representatives_and_orders(self):
        relations = sp.Matrix([[2, 4], [0, 6], [0, 0]])
        q = lattice_quotient(relations)
        self.assertTrue(q.verify())
        self.assertEqual(q.torsion, (2, 6))
        self.assertEqual(q.free_rank, 1)
        self.assertEqual(
            relations * q.bounding_coefficients, q.torsion_representatives * sp.diag(2, 6)
        )
        for j, order in enumerate(q.torsion):
            representative = q.torsion_representatives[:, j]
            self.assertTrue(any(q.class_coordinates(representative)))
            for multiplier in range(1, order):
                self.assertTrue(any(q.class_coordinates(multiplier * representative)))
            self.assertEqual(q.class_coordinates(order * representative), sp.zeros(3, 1))
            self.assertEqual(
                relations * q.solve_boundary(order * representative), order * representative
            )
        with self.assertRaises(ValueError):
            q.solve_boundary(q.free_representatives[:, 0])

    def test_free_homology_torsion_bounding_chain(self):
        outgoing = sp.Matrix([[2, 3]])
        incoming = sp.Matrix([[6], [-4]])
        h = free_homology(outgoing, incoming)
        self.assertTrue(h.verify())
        self.assertEqual(h.torsion, (2,))
        self.assertEqual(h.free_rank, 0)
        self.assertEqual(incoming * h.torsion_bounding_chains, 2 * h.torsion_cycles)
        self.assertEqual(h.class_coordinates(h.torsion_cycles), sp.Matrix([[1]]))
        self.assertEqual(incoming * h.solve_boundary(2 * h.torsion_cycles), 2 * h.torsion_cycles)
        with self.assertRaises(ValueError):
            h.solve_boundary(h.torsion_cycles)

    def test_free_homology_mixed_free_and_torsion(self):
        h = free_homology(sp.zeros(0, 3), sp.Matrix([[2, 0], [0, 6], [0, 0]]))
        self.assertTrue(h.verify())
        self.assertEqual((h.free_rank, h.torsion), (1, (2, 6)))
        self.assertEqual(h.representatives, sp.eye(3))

    def test_free_homology_zero_and_acyclic(self):
        for outgoing, incoming in (
            (sp.zeros(0, 0), sp.zeros(0, 0)),
            (sp.zeros(0, 2), sp.eye(2)),
            (sp.eye(2), sp.zeros(2, 0)),
        ):
            h = free_homology(outgoing, incoming)
            self.assertTrue(h.verify())
            self.assertEqual((h.free_rank, h.torsion), (0, ()))

    def test_invalid_chain_is_rejected(self):
        with self.assertRaises(ValueError):
            free_homology(sp.Matrix([[1]]), sp.Matrix([[2]]))
        with self.assertRaises(ValueError):
            free_homology(sp.zeros(1, 2), sp.zeros(3, 1))

    def test_tampered_cycle_completeness_is_rejected(self):
        h = free_homology(sp.Matrix([[2, 3]]), sp.zeros(2, 0))
        self.assertFalse(replace(h, cycles=2 * h.cycles).verify())

    def test_quotient_rejects_nonintegral_or_misshaped_bounding_witness(self):
        q = lattice_quotient(sp.Matrix([[2, 0]]))
        fractional = sp.Matrix([[1], [sp.Rational(1, 2)]])
        # This product identity alone holds, but the second entry is no
        # integer relation coefficient and must not be accepted.
        self.assertEqual(q.relations * fractional, sp.Matrix([[2]]))
        self.assertFalse(replace(q, bounding_coefficients=fractional).verify())
        self.assertFalse(replace(q, bounding_coefficients=sp.Matrix([[1]])).verify())
        self.assertTrue(q.verify())

    def test_homology_rejects_nonintegral_or_misshaped_bounding_chain(self):
        h = free_homology(sp.zeros(0, 1), sp.Matrix([[2, 0]]))
        fractional = sp.Matrix([[1], [sp.Rational(1, 2)]])
        self.assertEqual(h.incoming * fractional, sp.Matrix([[2]]))
        self.assertFalse(replace(h, torsion_bounding_chains=fractional).verify())
        self.assertFalse(replace(h, torsion_bounding_chains=sp.Matrix([[1]])).verify())
        self.assertTrue(h.verify())

    def test_integer_matrix_rejects_nested_arrays_strings_floats_bools_and_masked(self):
        import warnings
        import numpy as np

        bad_inputs = (
            [np.array(["2"])],
            np.array([["2"]], dtype=object),
            [[b"2"]],
            [[True]],
            [[np.bool_(False)]],
            [[1.0]],
            np.array([[1.0]]),
            [[Fraction(1, 2)]],
            [[sp.Rational(3, 2)]],
            [[sp.Float(2)]],
            np.ma.array([[1, 2]], mask=[[True, False]]),
            [np.ma.array([1], mask=[True])],
            [[np.ma.masked]],
            np.array([[np.ma.masked]], dtype=object),
        )
        for bad in bad_inputs:
            with self.subTest(bad=repr(bad)), self.assertRaises((TypeError, ValueError)):
                integer_matrix(bad)

        # Varying hidden masked value must raise TypeError identically.
        for hidden in (2, 777):
            for masked in (
                np.ma.array([[hidden]], mask=True),
                [np.ma.array([1, hidden], mask=[0, 1])],
            ):
                with self.subTest(hidden=hidden), self.assertRaises(TypeError):
                    integer_matrix(masked)

        # All-false mask controls are accepted.
        self.assertEqual(
            integer_matrix(np.ma.array([[2]], mask=False)), sp.ImmutableMatrix([[2]])
        )
        self.assertEqual(
            integer_matrix([np.ma.array([1, 2], mask=[0, 0])]),
            sp.ImmutableMatrix([[1, 2]]),
        )

        # np.matrix subclass normalization without infinite recursion (limit warning to fixture).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PendingDeprecationWarning)
            mat_one = np.matrix([[2]])
            mat_rect = np.matrix([[1, 2], [3, 4]])
            mat_empty = np.matrix(np.zeros((2, 0), dtype=int))
            mat_float = np.matrix([[1.0]])
            mat_bool = np.matrix([[True]])
            mat_str = np.matrix([["2"]])
        self.assertEqual(integer_matrix(mat_one), sp.ImmutableMatrix([[2]]))
        self.assertEqual(integer_matrix(mat_rect), sp.ImmutableMatrix([[1, 2], [3, 4]]))
        self.assertEqual(integer_matrix(mat_empty).shape, (2, 0))
        for bad_mat in (mat_float, mat_bool, mat_str):
            with self.assertRaises(TypeError):
                integer_matrix(bad_mat)

        # Valid controls: exact integer-valued rationals, large ints, empty rectangles, vector convention.
        self.assertEqual(
            integer_matrix([[Fraction(4, 2), sp.Rational(6, 3), 10**40]]),
            sp.ImmutableMatrix([[2, 2, 10**40]]),
        )
        self.assertEqual(integer_matrix([1, 2]), sp.ImmutableMatrix([[1], [2]]))
        self.assertEqual(integer_matrix(sp.zeros(0, 3)).shape, (0, 3))
        self.assertEqual(integer_matrix(np.zeros((2, 0), dtype=int)).shape, (2, 0))

    def test_all_integer_linalg_verifiers_reject_malformed_evidence_as_false(self):
        # 1. HermiteResult
        hnf = column_hnf([[2, 4], [0, 6]])
        self.assertTrue(hnf.verify())
        for tampered in (
            replace(hnf, basis=[[2, 0], [0, 6]]),
            replace(hnf, transform=None),
            replace(hnf, inverse_transform=sp.eye(2)),
            replace(hnf, rank=True),
            replace(hnf, basis_to_generator=sp.zeros(1, 1)),
            replace(hnf, generator_to_basis=sp.ImmutableMatrix([[sp.Float(1), 0], [0, 1]])),
        ):
            self.assertFalse(tampered.verify())

        # 2. SmithResult
        smith = smith_normal_form([[2, 0], [0, 6]])
        self.assertTrue(smith.verify())
        for tampered in (
            replace(smith, diagonal=[[2, 0], [0, 6]]),
            replace(smith, left_inverse=None),
            replace(smith, right_inverse=sp.zeros(2, 2)),
            replace(smith, invariants=(2, 3)),
            replace(smith, invariants=[2, 6]),
            replace(smith, rank=False),
        ):
            self.assertFalse(tampered.verify())

        # 3. QuotientResult
        q = lattice_quotient([[2]])
        self.assertTrue(q.verify())
        for tampered in (
            replace(q, relations=[[2]]),
            replace(q, smith=None),
            replace(q, smith=replace(q.smith, left_inverse=sp.zeros(1, 1))),
            replace(q, free_rank=True),
            replace(q, torsion=[2]),
        ):
            self.assertFalse(tampered.verify())

        # 4. FreeHomologyResult
        fh = free_homology(sp.zeros(0, 1), sp.Matrix([[2]]))
        self.assertTrue(fh.verify())
        for tampered in (
            replace(fh, outgoing=None),
            replace(fh, cycle_smith=None),
            replace(fh, quotient=None),
            replace(fh, cycle_smith=replace(fh.cycle_smith, right_inverse=sp.zeros(1, 1))),
            replace(fh, quotient=replace(fh.quotient, free_rank=5)),
        ):
            self.assertFalse(tampered.verify())

        # 5. SaturationResult (Batch 3 §4 item 2)
        sat = saturation([[2]])
        self.assertTrue(sat.verify())
        self.assertEqual(sat.defect.torsion, (2,))
        for tampered in (
            replace(sat, coordinates=[[2]]),
            replace(sat, coordinates=None),
            replace(sat, coordinates=sp.zeros(2, 1)),
            replace(sat, coordinates=sp.ImmutableMatrix([[sp.Float(2)]])),
            replace(sat, smith=replace(sat.smith, right_inverse=sp.zeros(1, 1))),
            replace(sat, defect=replace(sat.defect, torsion=(3,))),
            replace(sat, basis=[[1]]),
        ):
            self.assertFalse(tampered.verify())


if __name__ == "__main__":
    unittest.main()
