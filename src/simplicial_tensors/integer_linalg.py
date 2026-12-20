"""Exact integer lattices, normal forms and homology with explicit witnesses.

Matrices have columns as generators.  All normal-form transformations and
their unimodular inverses are computed incrementally with integer elementary
operations; SymPy supplies matrix containers and exact linear solves only.
No rational column-space basis is substituted for an integer lattice basis.
"""

from dataclasses import dataclass
from fractions import Fraction
import operator

import numpy as np
import sympy as sp

__all__ = [
    "HermiteResult",
    "SmithResult",
    "QuotientResult",
    "FreeHomologyResult",
    "SaturationResult",
    "integer_matrix",
    "column_hnf",
    "column_lattice_basis",
    "smith_normal_form",
    "integral_kernel",
    "coordinates",
    "lattice_quotient",
    "free_homology",
    "saturation",
]


def _exact_int_scalar(value):
    if (
        isinstance(value, (bool, np.bool_, str, bytes, bytearray, float, np.floating, complex, np.complexfloating, sp.Float))
        or value is None
        or value is sp.true
        or value is sp.false
        or value is np.ma.masked
    ):
        raise TypeError("Every coefficient must be an exact integer.")
    if isinstance(value, sp.Integer):
        return int(value)
    if isinstance(value, (Fraction, sp.Rational)):
        if value.denominator != 1:
            raise TypeError("Every coefficient must be an exact integer.")
        return int(value)
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError("Every coefficient must be an exact integer.") from exc


def _is_exact_int_matrix(value) -> bool:
    return isinstance(value, sp.MatrixBase) and all(
        isinstance(entry, sp.Integer) for entry in value
    )


def _is_exact_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_exact_int_tuple(value) -> bool:
    return isinstance(value, tuple) and all(_is_exact_int(item) for item in value)


def integer_matrix(value):
    """Return an immutable matrix, rejecting nonintegral and inexact entries.

    An integral ``Rational`` or ``Fraction`` is accepted.  Floating-point
    values, including ``1.0``, Boolean values, strings, bytes, and masked
    entries are rejected.  NumPy ``ndarray`` subclasses (such as ``np.matrix``)
    are normalized to base arrays before validation.  To retain an empty
    rectangle's shape, pass ``sp.zeros(rows, columns)`` or an empty 2-D
    integer NumPy array.
    """

    if isinstance(value, sp.MatrixBase):
        return sp.ImmutableMatrix(value.rows, value.cols, [_exact_int_scalar(entry) for entry in value])

    def _validate_nested(item):
        if item is np.ma.masked:
            raise TypeError("Masked values are not integer coefficients.")
        if isinstance(item, np.ma.MaskedArray):
            if np.ma.is_masked(item):
                raise TypeError("Masked values are not integer coefficients.")
            item = np.asarray(item.data)
        elif isinstance(item, np.ndarray) and type(item) is not np.ndarray:
            item = np.asarray(item)
        if isinstance(item, np.ndarray):
            if item.dtype.kind not in "iuO":
                raise TypeError("Floating-point, Boolean, string, and nonintegral arrays are rejected.")
            if item.ndim == 0:
                return _exact_int_scalar(item.item())
            return [_validate_nested(sub) for sub in item]
        if isinstance(item, (list, tuple)):
            return [_validate_nested(entry) for entry in item]
        return _exact_int_scalar(item)

    if value is np.ma.masked:
        raise TypeError("Masked values are not integer coefficients.")
    if isinstance(value, np.ma.MaskedArray):
        if np.ma.is_masked(value):
            raise TypeError("Masked values are not integer coefficients.")
        value = np.asarray(value.data)
    elif isinstance(value, np.ndarray) and type(value) is not np.ndarray:
        value = np.asarray(value)
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "iuO":
            raise TypeError("Floating-point, Boolean, string, and nonintegral arrays are rejected.")
        if value.ndim == 2 and value.size == 0:
            return sp.ImmutableMatrix(value.shape[0], value.shape[1], [])

    validated = _validate_nested(value)
    if not isinstance(validated, list):
        raise TypeError("Supply a two-dimensional matrix of exact integers.")
    matrix = sp.ImmutableMatrix(validated)
    for entry in matrix:
        if entry is sp.true or entry is sp.false or isinstance(entry, bool):
            raise TypeError("Boolean entries are not integer coefficients.")
        if not isinstance(entry, sp.Integer):
            raise TypeError("Every coefficient must be an exact integer.")
    return matrix


def _matrix(rows, nrows, ncols):
    return sp.ImmutableMatrix(nrows, ncols, lambda i, j: rows[i][j])


def _identity(size):
    return [[int(i == j) for j in range(size)] for i in range(size)]


def _swap_columns(matrix, a, b):
    for row in matrix:
        row[a], row[b] = row[b], row[a]


def _add_column(matrix, target, source, multiplier):
    if multiplier:
        for row in matrix:
            row[target] += multiplier * row[source]


def _negate_column(matrix, column):
    for row in matrix:
        row[column] = -row[column]


def _add_row(matrix, target, source, multiplier):
    if multiplier:
        matrix[target] = [x + multiplier * y for x, y in zip(matrix[target], matrix[source])]


@dataclass(frozen=True)
class HermiteResult:
    """Column HNF with ``A*transform = [0,basis]``.

    ``A*basis_to_generator = basis`` and
    ``basis*generator_to_basis = A`` certify equality of integer lattices.
    Pivots are the bottommost nonzero entries of the basis columns, increase
    in row index, are positive, and reduce entries to their right.
    """

    original: sp.ImmutableMatrix
    basis: sp.ImmutableMatrix
    transform: sp.ImmutableMatrix
    inverse_transform: sp.ImmutableMatrix
    basis_to_generator: sp.ImmutableMatrix
    generator_to_basis: sp.ImmutableMatrix
    rank: int

    @property
    def H(self):
        return self.basis

    @property
    def X(self):
        return self.basis_to_generator

    @property
    def Y(self):
        return self.generator_to_basis

    def verify(self):
        """Check the witness identities, inverses and canonical HNF conditions."""
        A, H, V, W = (self.original, self.basis, self.transform, self.inverse_transform)
        if not all(_is_exact_int_matrix(matrix) for matrix in (A, H, V, W, self.X, self.Y)):
            return False
        if not _is_exact_int(self.rank):
            return False
        m, n = A.shape
        r = self.rank
        if (
            not 0 <= r <= min(m, n)
            or H.shape != (m, r)
            or V.shape != (n, n)
            or W.shape != (n, n)
            or self.X.shape != (n, r)
            or self.Y.shape != (r, n)
        ):
            return False
        if V * W != sp.eye(n) or W * V != sp.eye(n):
            return False
        if A * V != sp.zeros(m, n - r).row_join(H):
            return False
        if A * self.X != H or H * self.Y != A or self.Y * self.X != sp.eye(r):
            return False
        last = -1
        for j in range(r):
            support = [i for i in range(m) if H[i, j]]
            if not support:
                return False
            pivot = max(support)
            if pivot <= last or H[pivot, j] <= 0:
                return False
            if any(not 0 <= H[pivot, k] < H[pivot, j] for k in range(j + 1, r)):
                return False
            last = pivot
        return True


def column_hnf(value, *, _observer=None):
    """Compute the column Hermite basis, preserving its integral lattice.

    The Euclidean algorithm works from the bottom row upward and places
    pivots in the rightmost columns, choosing a minimum-magnitude nonzero
    pivot in the active row (ties broken closest to the pivot column).
    Every column operation updates the unimodular transform and its inverse
    incrementally.
    """
    A = integer_matrix(value)
    m, n = A.shape
    work = [[int(A[i, j]) for j in range(n)] for i in range(m)]
    transform = _identity(n)
    transform_inv = _identity(n)
    if _observer is not None:
        _observer.on_init(
            work=work,
            right=transform,
            right_inverse=transform_inv,
            inverse_peak_observable=True,
        )

    def swap(a, b):
        if a == b:
            return
        _swap_columns(work, a, b)
        _swap_columns(transform, a, b)
        transform_inv[a], transform_inv[b] = transform_inv[b], transform_inv[a]
        if _observer is not None:
            _observer.on_op("swap_col")

    def add(target, source, multiple):
        if not multiple:
            return
        _add_column(work, target, source, multiple)
        _add_column(transform, target, source, multiple)
        _add_row(transform_inv, source, target, -multiple)
        if _observer is not None:
            _observer.on_op(
                "add_col",
                work_slice=(row[target] for row in work),
                right_slice=(row[target] for row in transform),
                right_inv_slice=transform_inv[source],
            )

    offset = n
    for row in range(m - 1, -1, -1):
        if offset == 0:
            break
        pivot_col = offset - 1
        while True:
            nonzero = min(
                (j for j in range(pivot_col + 1) if work[row][j]),
                key=lambda j: (abs(work[row][j]), pivot_col - j),
                default=None,
            )
            if nonzero is None:
                break
            swap(nonzero, pivot_col)
            pivot = work[row][pivot_col]
            changed = False
            for j in range(pivot_col - 1, -1, -1):
                if work[row][j]:
                    quotient = work[row][j] // pivot
                    add(j, pivot_col, -quotient)
                    if work[row][j]:
                        changed = True
            if not changed:
                break
        if work[row][pivot_col] == 0:
            continue
        if work[row][pivot_col] < 0:
            _negate_column(work, pivot_col)
            _negate_column(transform, pivot_col)
            transform_inv[pivot_col] = [-x for x in transform_inv[pivot_col]]
            if _observer is not None:
                _observer.on_op("neg_col")
        pivot = work[row][pivot_col]
        for j in range(pivot_col + 1, n):
            add(j, pivot_col, -(work[row][j] // pivot))
        offset -= 1

    V = _matrix(transform, n, n)
    W = _matrix(transform_inv, n, n)
    H = _matrix(work, m, n)[:, offset:]
    return HermiteResult(A, H, V, W, V[:, offset:], W[offset:, :], n - offset)


column_lattice_basis = column_hnf


@dataclass(frozen=True)
class SmithResult:
    """Smith witnesses satisfying ``left*original*right = diagonal``."""

    original: sp.ImmutableMatrix
    diagonal: sp.ImmutableMatrix
    left: sp.ImmutableMatrix
    right: sp.ImmutableMatrix
    left_inverse: sp.ImmutableMatrix
    right_inverse: sp.ImmutableMatrix
    rank: int
    invariants: tuple[int, ...]

    @property
    def U(self):
        return self.left

    @property
    def D(self):
        return self.diagonal

    @property
    def V(self):
        return self.right

    def verify(self):
        A, D, U, V = self.original, self.D, self.U, self.V
        if not all(
            _is_exact_int_matrix(matrix)
            for matrix in (A, D, U, V, self.left_inverse, self.right_inverse)
        ):
            return False
        if not _is_exact_int(self.rank) or not _is_exact_int_tuple(self.invariants):
            return False
        m, n = A.shape
        if (
            not 0 <= self.rank <= min(m, n)
            or D.shape != (m, n)
            or U.shape != (m, m)
            or V.shape != (n, n)
            or self.left_inverse.shape != (m, m)
            or self.right_inverse.shape != (n, n)
        ):
            return False
        if U * A * V != D:
            return False
        if U * self.left_inverse != sp.eye(m) or self.left_inverse * U != sp.eye(m):
            return False
        if V * self.right_inverse != sp.eye(n) or self.right_inverse * V != sp.eye(n):
            return False
        if any(D[i, j] for i in range(m) for j in range(n) if i != j):
            return False
        diag = tuple(int(D[i, i]) for i in range(min(m, n)) if D[i, i])
        if diag != self.invariants or len(diag) != self.rank:
            return False
        if any(x <= 0 for x in diag) or any(b % a for a, b in zip(diag, diag[1:])):
            return False
        return all(D[i, i] != 0 for i in range(self.rank))


def smith_normal_form(value, *, _observer=None):
    """Compute Smith normal form by witnessed integer row/column operations.

    A pivot is cleared by Euclidean division.  If it does not divide an
    entry of the remaining block, adding that entry's row to the pivot row
    forces a strictly smaller pivot at the next Euclidean reduction.  Both
    unimodular transforms and their inverses are updated incrementally.
    """
    A = integer_matrix(value)
    m, n = A.shape
    work = [[int(A[i, j]) for j in range(n)] for i in range(m)]
    left, right = _identity(m), _identity(n)
    left_inv, right_inv = _identity(m), _identity(n)
    if _observer is not None:
        _observer.on_init(
            work=work,
            left=left,
            right=right,
            left_inverse=left_inv,
            right_inverse=right_inv,
            inverse_peak_observable=True,
        )

    def swap_rows(a, b):
        if a == b:
            return
        work[a], work[b] = work[b], work[a]
        left[a], left[b] = left[b], left[a]
        _swap_columns(left_inv, a, b)
        if _observer is not None:
            _observer.on_op("swap_row")

    def swap_cols(a, b):
        if a == b:
            return
        _swap_columns(work, a, b)
        _swap_columns(right, a, b)
        right_inv[a], right_inv[b] = right_inv[b], right_inv[a]
        if _observer is not None:
            _observer.on_op("swap_col")

    def add_row(target, source, multiple):
        if not multiple:
            return
        _add_row(work, target, source, multiple)
        _add_row(left, target, source, multiple)
        _add_column(left_inv, source, target, -multiple)
        if _observer is not None:
            _observer.on_op(
                "add_row",
                work_slice=work[target],
                left_slice=left[target],
                left_inv_slice=(row[source] for row in left_inv),
            )

    def add_col(target, source, multiple):
        if not multiple:
            return
        _add_column(work, target, source, multiple)
        _add_column(right, target, source, multiple)
        _add_row(right_inv, source, target, -multiple)
        if _observer is not None:
            _observer.on_op(
                "add_col",
                work_slice=(row[target] for row in work),
                right_slice=(row[target] for row in right),
                right_inv_slice=right_inv[source],
            )

    rank = 0
    for k in range(min(m, n)):
        location = next(((i, j) for i in range(k, m) for j in range(k, n) if work[i][j]), None)
        if location is None:
            break
        swap_rows(k, location[0])
        swap_cols(k, location[1])
        while True:
            for i in range(k + 1, m):
                while work[i][k]:
                    quotient = work[i][k] // work[k][k]
                    add_row(i, k, -quotient)
                    if work[i][k]:
                        swap_rows(i, k)
            for j in range(k + 1, n):
                while work[k][j]:
                    quotient = work[k][j] // work[k][k]
                    add_col(j, k, -quotient)
                    if work[k][j]:
                        swap_cols(j, k)
            if any(work[i][k] for i in range(k + 1, m)):
                continue
            offending = next(
                (
                    (i, j)
                    for i in range(k + 1, m)
                    for j in range(k + 1, n)
                    if work[i][j] % work[k][k]
                ),
                None,
            )
            if offending is None:
                break
            add_row(k, offending[0], 1)
        if work[k][k] < 0:
            work[k] = [-x for x in work[k]]
            left[k] = [-x for x in left[k]]
            _negate_column(left_inv, k)
            if _observer is not None:
                _observer.on_op("neg_row")
        rank += 1

    U, V, D = _matrix(left, m, m), _matrix(right, n, n), _matrix(work, m, n)
    U_inv, V_inv = _matrix(left_inv, m, m), _matrix(right_inv, n, n)
    return SmithResult(
        A,
        D,
        U,
        V,
        U_inv,
        V_inv,
        rank,
        tuple(int(D[i, i]) for i in range(rank)),
    )


def integral_kernel(value, *, _observer=None):
    """A basis of the full integer kernel, as columns in the source lattice."""
    hnf = column_hnf(value, _observer=_observer)
    return hnf.transform[:, : hnf.original.cols - hnf.rank]


def coordinates(basis, vectors):
    """Solve ``basis*X = vectors`` in integers for an independent basis.

    Failure of integral membership is an error, even when rational membership
    holds.  A non-independent ``basis`` is also an error.
    """
    B, A = integer_matrix(basis), integer_matrix(vectors)
    if B.rows != A.rows:
        raise ValueError("Basis and vectors must have the same number of rows.")
    if B.cols == 0:
        if any(A):
            raise ValueError("The vectors are outside the zero lattice.")
        return sp.ImmutableMatrix.zeros(0, A.cols)
    if A.cols == 0:
        if B.rank() != B.cols:
            raise ValueError("The supplied lattice basis has dependent columns.")
        return sp.ImmutableMatrix.zeros(B.cols, 0)
    try:
        solution, parameters = B.gauss_jordan_solve(A)
    except ValueError as exc:
        raise ValueError("The vectors are outside the rational span of the basis.") from exc
    if parameters.rows:
        raise ValueError("The supplied lattice basis has dependent columns.")
    try:
        result = integer_matrix(solution)
    except TypeError as exc:
        raise ValueError("The vectors are outside the integral lattice.") from exc
    if B * result != A:
        raise ArithmeticError("The coordinate identity failed.")
    return result


@dataclass(frozen=True)
class QuotientResult:
    """The quotient ``Z^n / image(relations)`` and explicit representatives.

    Torsion generators precede free generators.  ``bounding_coefficients``
    gives one relation combination for each torsion order times its lift.
    """

    relations: sp.ImmutableMatrix
    smith: SmithResult
    free_rank: int
    torsion: tuple[int, ...]
    torsion_indices: tuple[int, ...]
    representatives: sp.ImmutableMatrix
    torsion_representatives: sp.ImmutableMatrix
    free_representatives: sp.ImmutableMatrix
    bounding_coefficients: sp.ImmutableMatrix

    @property
    def orders(self):
        return self.torsion + (0,) * self.free_rank

    def class_coordinates(self, vectors):
        """Canonical residues and free coordinates, one class per column."""
        A = integer_matrix(vectors)
        if A.rows != self.relations.rows:
            raise ValueError("Incorrect number of ambient coordinates.")
        transformed = self.smith.left * A
        indices = self.torsion_indices + tuple(range(self.smith.rank, A.rows))
        answer = sp.MutableDenseMatrix.zeros(len(indices), A.cols)
        for row, index in enumerate(indices):
            for column in range(A.cols):
                entry = transformed[index, column]
                answer[row, column] = (
                    entry % self.torsion[row] if row < len(self.torsion) else entry
                )
        return sp.ImmutableMatrix(answer)

    def solve_boundary(self, vectors):
        """Return ``x`` with ``relations*x=vectors``, or raise ``ValueError``."""
        A = integer_matrix(vectors)
        if A.rows != self.relations.rows:
            raise ValueError("Incorrect number of ambient coordinates.")
        transformed = self.smith.left * A
        r = self.smith.rank
        if any(transformed[r:, :]):
            raise ValueError("The class has a nonzero free coordinate.")
        coefficients = sp.MutableDenseMatrix.zeros(self.relations.cols, A.cols)
        for i, order in enumerate(self.smith.invariants):
            for j in range(A.cols):
                if transformed[i, j] % order:
                    raise ValueError("The class has a nonzero torsion coordinate.")
                coefficients[i, j] = transformed[i, j] // order
        answer = sp.ImmutableMatrix(self.smith.right * coefficients)
        if self.relations * answer != A:
            raise ArithmeticError("The boundary witness identity failed.")
        return answer

    def verify(self):
        matrices = (
            self.relations,
            self.representatives,
            self.torsion_representatives,
            self.free_representatives,
            self.bounding_coefficients,
        )
        if not all(_is_exact_int_matrix(matrix) for matrix in matrices):
            return False
        if (
            not isinstance(self.smith, SmithResult)
            or not _is_exact_int(self.free_rank)
            or not _is_exact_int_tuple(self.torsion)
            or not _is_exact_int_tuple(self.torsion_indices)
        ):
            return False
        n, s = self.relations.shape
        t = len(self.torsion)
        if (
            self.free_rank < 0
            or self.representatives.shape != (n, t + self.free_rank)
            or self.torsion_representatives.shape != (n, t)
            or self.free_representatives.shape != (n, self.free_rank)
            or self.bounding_coefficients.shape != (s, t)
        ):
            return False
        if not self.smith.verify() or self.smith.original != self.relations:
            return False
        if self.free_rank != self.relations.rows - self.smith.rank:
            return False
        expected = tuple(i for i, d in enumerate(self.smith.invariants) if d > 1)
        if self.torsion_indices != expected:
            return False
        if self.torsion != tuple(self.smith.invariants[i] for i in expected):
            return False
        Uinv = self.smith.left_inverse
        torsion_lifts = Uinv[:, list(expected)]
        free_lifts = Uinv[:, self.smith.rank :]
        if self.torsion_representatives != torsion_lifts or self.free_representatives != free_lifts:
            return False
        if self.representatives != torsion_lifts.row_join(free_lifts):
            return False
        return (
            self.relations * self.bounding_coefficients
            == self.torsion_representatives * sp.diag(*self.torsion)
        )


def lattice_quotient(relations):
    """Smith classification of a finitely presented abelian group."""
    R = integer_matrix(relations)
    smith = smith_normal_form(R)
    indices = tuple(i for i, d in enumerate(smith.invariants) if d > 1)
    torsion = tuple(smith.invariants[i] for i in indices)
    torsion_lifts = smith.left_inverse[:, list(indices)]
    free_lifts = smith.left_inverse[:, smith.rank :]
    return QuotientResult(
        R,
        smith,
        R.rows - smith.rank,
        torsion,
        indices,
        torsion_lifts.row_join(free_lifts),
        torsion_lifts,
        free_lifts,
        smith.right[:, list(indices)],
    )


@dataclass(frozen=True)
class FreeHomologyResult:
    """Homology of consecutive free differentials ``outgoing*incoming=0``."""

    outgoing: sp.ImmutableMatrix
    incoming: sp.ImmutableMatrix
    cycle_smith: SmithResult
    cycles: sp.ImmutableMatrix
    boundary_coordinates: sp.ImmutableMatrix
    quotient: QuotientResult
    representatives: sp.ImmutableMatrix
    torsion_cycles: sp.ImmutableMatrix
    free_cycles: sp.ImmutableMatrix
    torsion_bounding_chains: sp.ImmutableMatrix

    @property
    def free_rank(self):
        return self.quotient.free_rank

    @property
    def torsion(self):
        return self.quotient.torsion

    @property
    def orders(self):
        return self.quotient.orders

    def class_coordinates(self, cycles):
        return self.quotient.class_coordinates(coordinates(self.cycles, cycles))

    def solve_boundary(self, cycles):
        return self.quotient.solve_boundary(coordinates(self.cycles, cycles))

    def verify(self):
        matrices = (
            self.outgoing,
            self.incoming,
            self.cycles,
            self.boundary_coordinates,
            self.representatives,
            self.torsion_cycles,
            self.free_cycles,
            self.torsion_bounding_chains,
        )
        if not all(_is_exact_int_matrix(matrix) for matrix in matrices):
            return False
        if not isinstance(self.cycle_smith, SmithResult) or not isinstance(
            self.quotient, QuotientResult
        ):
            return False
        if not self.cycle_smith.verify() or self.cycle_smith.original != self.outgoing:
            return False
        if not self.quotient.verify() or self.quotient.relations != self.boundary_coordinates:
            return False
        n, z, t = self.outgoing.cols, self.cycles.cols, len(self.torsion)
        if (
            self.incoming.rows != n
            or self.cycles.rows != n
            or self.boundary_coordinates.shape != (z, self.incoming.cols)
            or self.representatives.shape != (n, t + self.free_rank)
            or self.torsion_cycles.shape != (n, t)
            or self.free_cycles.shape != (n, self.free_rank)
            or self.torsion_bounding_chains.shape != (self.incoming.cols, t)
        ):
            return False
        if self.outgoing * self.incoming != sp.zeros(self.outgoing.rows, self.incoming.cols):
            return False
        if self.cycles != self.cycle_smith.right[:, self.cycle_smith.rank :]:
            return False
        if self.outgoing * self.cycles != sp.zeros(self.outgoing.rows, self.cycles.cols):
            return False
        if self.cycles * self.boundary_coordinates != self.incoming:
            return False
        if self.representatives != self.cycles * self.quotient.representatives:
            return False
        if self.torsion_cycles != self.cycles * self.quotient.torsion_representatives:
            return False
        if self.free_cycles != self.cycles * self.quotient.free_representatives:
            return False
        return self.incoming * self.torsion_bounding_chains == self.torsion_cycles * sp.diag(
            *self.torsion
        )


def free_homology(outgoing, incoming):
    """Compute integral homology with cycle and torsion bounding witnesses."""
    A, B = integer_matrix(outgoing), integer_matrix(incoming)
    if A.cols != B.rows:
        raise ValueError("The two differentials have incompatible dimensions.")
    if any(A * B):
        raise ValueError("Consecutive differentials do not compose to zero.")
    cycle_smith = smith_normal_form(A)
    Z = cycle_smith.right[:, cycle_smith.rank :]
    R = coordinates(Z, B)
    quotient = lattice_quotient(R)
    return FreeHomologyResult(
        A,
        B,
        cycle_smith,
        Z,
        R,
        quotient,
        Z * quotient.representatives,
        Z * quotient.torsion_representatives,
        Z * quotient.free_representatives,
        quotient.bounding_coefficients,
    )


@dataclass(frozen=True)
class SaturationResult:
    """A primitive basis of the rational span and its finite lattice defect."""

    original: sp.ImmutableMatrix
    smith: SmithResult
    basis: sp.ImmutableMatrix
    coordinates: sp.ImmutableMatrix
    defect: QuotientResult

    def verify(self):
        if not all(
            _is_exact_int_matrix(matrix)
            for matrix in (self.original, self.basis, self.coordinates)
        ):
            return False
        if not isinstance(self.smith, SmithResult) or not isinstance(self.defect, QuotientResult):
            return False
        if not self.smith.verify() or self.smith.original != self.original:
            return False
        if self.basis != self.smith.left_inverse[:, : self.smith.rank]:
            return False
        if self.coordinates.shape != (self.smith.rank, self.original.cols):
            return False
        if self.basis * self.coordinates != self.original:
            return False
        return self.defect.verify() and self.defect.relations == self.coordinates


def saturation(generators):
    """Return ``(image(A) tensor Q) intersect Z^m`` and ``saturation/image``.

    This is a separate, explicit operation.  ``column_hnf`` never saturates.
    The basis is a prefix of an ambient unimodular basis, hence primitive.
    """
    A = integer_matrix(generators)
    smith = smith_normal_form(A)
    basis = smith.left_inverse[:, : smith.rank]
    coeff = sp.ImmutableMatrix(smith.diagonal[: smith.rank, :] * smith.right_inverse)
    return SaturationResult(A, smith, basis, coeff, lattice_quotient(coeff))
