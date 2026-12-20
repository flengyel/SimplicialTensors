"""Integral tensor-generated complexes and quotients, with exact witnesses.

All matrices act on columns. A relative chain group is Z^r / im(R), where
R is a relation lattice; it is never replaced by its rational saturation.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np
import sympy as sp

from .chain_complex import ChainComplex, ExactField, _nonnegative_integer
from .chain_maps import ChainMap
from .integer_linalg import (
    HermiteResult,
    SmithResult,
    column_hnf,
    coordinates,
    smith_normal_form,
)
from .rank_shifted import SparseTensor
from .tensor_chain_complex import _normalized_images
from .tensor_geometry import integer_smith_invariants

__all__ = [
    "IntegralComplex",
    "RelativeHomology",
    "BaseChangeComparison",
    "normalized_faces",
    "integral_generated_complex",
    "integral_generated_homology",
    "relative_homology",
]


def _integer(value):
    if value is np.ma.masked:
        raise TypeError("Masked values are not integral coefficients.")
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Boolean values are not integral coefficients.")
    if isinstance(value, (Fraction, sp.Rational)):
        if value.denominator != 1:
            raise TypeError("Integral coefficients cannot have nontrivial denominators.")
        return int(value)
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError("Integral coefficients must be exact integers.") from exc


def _unwrap_unmasked(value):
    if value is np.ma.masked:
        raise TypeError("Masked values are not integral coefficients.")
    if isinstance(value, np.ma.MaskedArray):
        if np.ma.is_masked(value):
            raise TypeError("Masked values are not integral coefficients.")
        return _unwrap_unmasked(np.asarray(value.data))
    if isinstance(value, np.ndarray):
        if type(value) is not np.ndarray:
            value = np.asarray(value)
        if value.dtype == object:
            unwrapped = [_unwrap_unmasked(item) for item in value.flat]
            result = np.empty(value.size, dtype=object)
            result[:] = unwrapped
            return result.reshape(value.shape)
        return value
    if isinstance(value, (list, tuple)):
        return [_unwrap_unmasked(item) for item in value]
    return value


def _matrix(value):
    if isinstance(value, sp.MatrixBase):
        return sp.ImmutableMatrix(value.rows, value.cols, [_integer(x) for x in value])
    a = np.asarray(_unwrap_unmasked(value), dtype=object)
    if a.ndim != 2:
        raise ValueError("Supply an explicitly two-dimensional matrix.")
    return sp.ImmutableMatrix(*a.shape, [_integer(x) for x in a.flat])


def _input_tensor(tensor):
    if isinstance(tensor, SparseTensor):
        return SparseTensor(
            tensor.degree, tensor.shifts, {i: _integer(v) for i, v in tensor.entries.items()}
        )
    a = np.asarray(_unwrap_unmasked(tensor), dtype=object)
    if a.ndim == 0 or min(a.shape) == 0:
        raise ValueError("Homology needs nonempty tensor axes.")
    degree = min(a.shape) - 1
    shifts = tuple(n - degree - 1 for n in a.shape)
    entries = {}
    for i in np.ndindex(a.shape):
        v = _integer(a[i])
        if v:
            entries[i] = v
    return SparseTensor(degree, shifts, entries)


def normalized_faces(tensor, degree):
    """List the retained vertices and normalized images of a sparse tensor."""
    if not isinstance(tensor, SparseTensor):
        raise TypeError("Supply a SparseTensor with explicit degree and shifts.")
    degree = _nonnegative_integer(degree, "Degree")
    return tuple(_normalized_images(tensor, degree))


def _columns(tensors, labels):
    return sp.ImmutableMatrix(
        len(labels), len(tensors), lambda i, j: _integer(tensors[j].entries.get(labels[i], 0))
    )


def _tensor_from_column(degree, shifts, labels, column):
    return SparseTensor(
        degree, shifts, {label: _integer(v) for label, v in zip(labels, column) if v}
    )


def _is_exact_int_matrix(value) -> bool:
    return isinstance(value, sp.MatrixBase) and all(
        isinstance(entry, sp.Integer) for entry in value
    )


def _is_exact_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_exact_int_tuple(value) -> bool:
    return isinstance(value, tuple) and all(_is_exact_int(item) for item in value)


def _is_sequence_like(value) -> bool:
    return isinstance(value, (tuple, list))


def _verify_smith(a, result):
    return isinstance(result, SmithResult) and _is_exact_int_matrix(a) and result.original == a and result.verify()


def _verify_hermite(a, result):
    return isinstance(result, HermiteResult) and _is_exact_int_matrix(a) and result.original == a and result.verify()


@dataclass(frozen=True)
class RelativeHomology:
    """Homology of Z^r/im(R), with explicit cycles and bounding chains.

    ``representatives`` lists torsion generators followed by free generators.
    The corresponding ``orders`` are positive integers >1, or zero for free
    generators. For torsion generator j, order[j]*representative[j] equals
    R*``torsion_relation_coefficients[:,j]`` +
    Dnext*``torsion_bounding_chains[:,j]``. ``cycle_relations`` witnesses
    D*precycle_basis = Rprev*cycle_relations.
    """

    free_rank: int
    torsion: tuple[int, ...]
    orders: tuple[int, ...]
    representatives: sp.ImmutableMatrix
    torsion_bounding_chains: sp.ImmutableMatrix
    torsion_relation_coefficients: sp.ImmutableMatrix
    precycle_basis: sp.ImmutableMatrix
    cycle_relations: sp.ImmutableMatrix
    differential: sp.ImmutableMatrix
    next_differential: sp.ImmutableMatrix
    relations: sp.ImmutableMatrix
    previous_relations: sp.ImmutableMatrix
    precycle_smith: SmithResult
    precycle_hermite: HermiteResult
    boundary_coordinates: sp.ImmutableMatrix
    homology_smith: SmithResult
    ambient_lift: sp.ImmutableMatrix | None = None

    @property
    def ambient_representatives(self):
        """Lift class representatives to sparse ambient coordinates, if supplied."""
        if self.ambient_lift is None:
            return None
        return self.ambient_lift * self.representatives

    def class_coordinates(self, cycle):
        """Return the class of a relative cycle in the Smith generators."""
        z = _matrix(cycle)
        c = coordinates(self.precycle_basis, z)
        c = self.homology_smith.left * c
        slots = [
            i for i in range(self.homology_smith.rank) if self.homology_smith.diagonal[i, i] > 1
        ]
        slots += list(range(self.homology_smith.rank, self.precycle_basis.cols))
        result = sp.zeros(len(slots), z.cols)
        for row, i in enumerate(slots):
            order = int(self.homology_smith.diagonal[i, i]) if i < self.homology_smith.rank else 0
            for j in range(z.cols):
                result[row, j] = int(c[i, j]) % order if order else c[i, j]
        return sp.ImmutableMatrix(result)

    def boundary_witness(self, cycle):
        """Return (relation coefficients, bounding chain), or reject the class."""
        z = _matrix(cycle)
        c = self.homology_smith.left * coordinates(self.precycle_basis, z)
        smith = self.homology_smith
        w = sp.zeros(self.boundary_coordinates.cols, z.cols)
        for i in range(self.precycle_basis.cols):
            if i >= smith.rank:
                if any(c[i, j] for j in range(z.cols)):
                    raise ValueError("The cycle has a nonzero free homology class.")
            else:
                d = int(smith.diagonal[i, i])
                for j in range(z.cols):
                    if int(c[i, j]) % d:
                        raise ValueError("The cycle has a nonzero torsion homology class.")
                    w[i, j] = c[i, j] // d
        coefficients = smith.right * w
        return (
            sp.ImmutableMatrix(coefficients[: self.relations.cols, :]),
            sp.ImmutableMatrix(coefficients[self.relations.cols :, :]),
        )

    def verify(self):
        """Check stored algebraic witnesses, including kernel completeness."""
        d, dn, r, rp = (
            self.differential,
            self.next_differential,
            self.relations,
            self.previous_relations,
        )
        matrices = (
            d,
            dn,
            r,
            rp,
            self.precycle_basis,
            self.cycle_relations,
            self.boundary_coordinates,
            self.representatives,
            self.torsion_bounding_chains,
            self.torsion_relation_coefficients,
        )
        if not all(_is_exact_int_matrix(m) for m in matrices):
            return False
        if (
            not _is_exact_int(self.free_rank)
            or self.free_rank < 0
            or not _is_exact_int_tuple(self.torsion)
            or not _is_exact_int_tuple(self.orders)
            or not isinstance(self.precycle_smith, SmithResult)
            or not isinstance(self.precycle_hermite, HermiteResult)
            or not isinstance(self.homology_smith, SmithResult)
        ):
            return False
        if (
            dn.rows != d.cols
            or r.rows != d.cols
            or rp.rows != d.rows
            or self.precycle_basis.rows != d.cols
            or any(d * dn)
            or self.cycle_relations.shape != (rp.cols, self.precycle_basis.cols)
            or self.boundary_coordinates.shape != (self.precycle_basis.cols, r.cols + dn.cols)
        ):
            return False
        if self.ambient_lift is not None and (
            not _is_exact_int_matrix(self.ambient_lift)
            or self.ambient_lift.cols != d.cols
            or self.ambient_lift.rank() != d.cols
        ):
            return False
        a = d.row_join(-rp)
        if not _verify_smith(a, self.precycle_smith):
            return False
        kernel = self.precycle_smith.right[:, self.precycle_smith.rank :]
        projected = kernel[: d.cols, :]
        if not _verify_hermite(projected, self.precycle_hermite):
            return False
        e = self.precycle_basis
        if e != self.precycle_hermite.basis or d * e != rp * self.cycle_relations:
            return False
        b = r.row_join(dn)
        if e * self.boundary_coordinates != b:
            return False
        if not _verify_smith(self.boundary_coordinates, self.homology_smith):
            return False
        nt = len(self.torsion)
        if self.torsion_bounding_chains.shape != (
            dn.cols,
            nt,
        ) or self.torsion_relation_coefficients.shape != (r.cols, nt):
            return False
        smith = self.homology_smith
        t_slots = [i for i in range(smith.rank) if smith.diagonal[i, i] > 1]
        f_slots = list(range(smith.rank, e.cols))
        slots = t_slots + f_slots
        expected_torsion = tuple(int(smith.diagonal[i, i]) for i in t_slots)
        if self.torsion != expected_torsion or self.free_rank != len(f_slots):
            return False
        if self.orders != expected_torsion + (0,) * len(f_slots):
            return False
        expected_reps = (e * smith.left_inverse).extract(range(e.rows), slots)
        if self.representatives != expected_reps:
            return False
        rep_relation_coefficients = (self.cycle_relations * smith.left_inverse).extract(
            range(rp.cols), slots
        )
        if d * self.representatives != rp * rep_relation_coefficients:
            return False
        for j, order in enumerate(self.torsion):
            if order * self.representatives[:, j] != (
                r * self.torsion_relation_coefficients[:, j]
                + dn * self.torsion_bounding_chains[:, j]
            ):
                return False
        return True


def relative_homology(differential, next_differential, relations=None, previous_relations=None):
    """Compute H for a relative complex by the integer precycle lattice.

    The relation columns may be dependent. Required: D*Dnext=0 and
    D*im(R) is contained in im(Rprev). All input groups before quotienting
    are free with displayed bases.
    """
    d, dn = _matrix(differential), _matrix(next_differential)
    if dn.rows != d.cols or any(d * dn):
        raise ValueError("Consecutive differentials must compose to zero.")
    r = sp.ImmutableMatrix.zeros(d.cols, 0) if relations is None else _matrix(relations)
    rp = (
        sp.ImmutableMatrix.zeros(d.rows, 0)
        if previous_relations is None
        else _matrix(previous_relations)
    )
    if r.rows != d.cols or rp.rows != d.rows:
        raise ValueError("Relation rows must match the corresponding chain rank.")
    a = d.row_join(-rp)
    pre_smith = smith_normal_form(a)
    kernel = pre_smith.right[:, pre_smith.rank :]
    pre_hnf = column_hnf(kernel[: d.cols, :])
    e = pre_hnf.basis
    cycle_relations = sp.ImmutableMatrix(kernel[d.cols :, :] * pre_hnf.basis_to_generator)
    b = r.row_join(dn)
    c = coordinates(e, b)
    hom_smith = smith_normal_form(c)
    torsion_slots = [i for i in range(hom_smith.rank) if hom_smith.diagonal[i, i] > 1]
    free_slots = list(range(hom_smith.rank, e.cols))
    slots = torsion_slots + free_slots
    reps = sp.ImmutableMatrix((e * hom_smith.left_inverse).extract(range(e.rows), slots))
    bound = hom_smith.right.extract(range(b.cols), torsion_slots)
    torsion = tuple(int(hom_smith.diagonal[i, i]) for i in torsion_slots)
    result = RelativeHomology(
        len(free_slots),
        torsion,
        torsion + (0,) * len(free_slots),
        reps,
        sp.ImmutableMatrix(bound[r.cols :, :]),
        sp.ImmutableMatrix(bound[: r.cols, :]),
        e,
        cycle_relations,
        d,
        dn,
        r,
        rp,
        pre_smith,
        pre_hnf,
        c,
        hom_smith,
    )
    return result


@dataclass(frozen=True)
class BaseChangeComparison:
    """The degreewise surjection from abstract reduction to fresh generation."""

    modulus: int
    abstract_complex: ChainComplex
    fresh_complex: ChainComplex
    comparison: tuple[sp.ImmutableMatrix, ...]
    kernel_complex: ChainComplex

    @property
    def abstract_homology(self):
        return self.abstract_complex.homology().homology_dimensions

    @property
    def fresh_homology(self):
        return self.fresh_complex.homology().homology_dimensions

    @property
    def degree_defects(self):
        return self.kernel_complex.dimensions

    def verify(self):
        try:
            field = ExactField(self.modulus)
        except (TypeError, ValueError):
            return False
        complexes = (self.abstract_complex, self.fresh_complex, self.kernel_complex)
        if any(not isinstance(c, ChainComplex) for c in complexes):
            return False
        if not _is_sequence_like(self.comparison):
            return False
        if any(not _is_exact_int_matrix(m) for m in self.comparison):
            return False
        count = len(self.abstract_complex.dimensions)
        if (
            field.modulus is None
            or not count
            or len(self.comparison) != count
            or any(len(c.dimensions) != count or c.modulus != field.modulus for c in complexes)
        ):
            return False
        try:
            projection = ChainMap(self.abstract_complex, self.fresh_complex, self.comparison)
            inclusion = ChainMap(
                self.kernel_complex, self.abstract_complex, self.kernel_complex.lifts
            )
        except (TypeError, ValueError):
            return False
        for f, k in zip(projection.matrices, inclusion.matrices):
            if field.rank(f) != f.rows or field.rank(k) != k.cols:
                return False
            if k.cols != f.cols - f.rows or any(field.matmul(f, k)):
                return False
        return True


@dataclass(frozen=True)
class IntegralComplex:
    """A finite complex of free lattices, optionally quotient by relation lattices."""

    dimensions: tuple[int, ...]
    differentials: tuple[sp.ImmutableMatrix, ...]
    relations: tuple[sp.ImmutableMatrix, ...] | None = None
    lifts: tuple[sp.ImmutableMatrix, ...] | None = None
    ambient_labels: tuple[tuple[object, ...], ...] | None = None
    input_tensor: SparseTensor | None = None
    generator_matrices: tuple[sp.ImmutableMatrix, ...] | None = None
    generator_vertices: tuple[tuple[tuple[int, ...], ...], ...] | None = None
    generation_witnesses: tuple[HermiteResult, ...] | None = None
    relation_generators: tuple[sp.ImmutableMatrix, ...] | None = None
    relation_witnesses: tuple[HermiteResult, ...] | None = None
    missing_face: int | None = None

    def __post_init__(self):
        dimensions = tuple(_nonnegative_integer(x, "Chain rank") for x in self.dimensions)
        if not dimensions or len(self.differentials) != len(dimensions):
            raise ValueError("Supply a nonempty list of degrees and one differential per degree.")
        differentials = tuple(_matrix(x) for x in self.differentials)
        relations = (
            tuple(sp.ImmutableMatrix.zeros(r, 0) for r in dimensions)
            if self.relations is None
            else tuple(_matrix(x) for x in self.relations)
        )
        lifts = (
            tuple(sp.ImmutableMatrix.eye(r) for r in dimensions)
            if self.lifts is None
            else tuple(_matrix(x) for x in self.lifts)
        )
        if len(relations) != len(dimensions) or len(lifts) != len(dimensions):
            raise ValueError("Supply one relation matrix and lift per degree.")
        for q, (rank, d, r, lift) in enumerate(zip(dimensions, differentials, relations, lifts)):
            if d.shape != (dimensions[q - 1] if q else 0, rank):
                raise ValueError("Differential has the wrong shape.")
            if r.rows != rank or lift.cols != rank or lift.rank() != rank:
                raise ValueError("Relations and independent lifts must have the specified ranks.")
            if q:
                if any(differentials[q - 1] * d):
                    raise ValueError("Consecutive differentials must compose to zero.")
                previous_basis = column_hnf(relations[q - 1]).basis
                coordinates(previous_basis, d * r)
        labels = (
            tuple(tuple(range(lift.rows)) for lift in lifts)
            if self.ambient_labels is None
            else tuple(tuple(x) for x in self.ambient_labels)
        )
        if len(labels) != len(dimensions) or any(len(l) != h.rows for l, h in zip(labels, lifts)):
            raise ValueError("Ambient labels must match the lift rows.")
        object.__setattr__(self, "dimensions", dimensions)
        object.__setattr__(self, "differentials", differentials)
        object.__setattr__(self, "relations", relations)
        object.__setattr__(self, "lifts", lifts)
        object.__setattr__(self, "ambient_labels", labels)

    @property
    def chain_ranks(self):
        return self.dimensions

    def differential(self, degree):
        degree = _nonnegative_integer(degree, "Degree")
        if degree < len(self.dimensions):
            return self.differentials[degree]
        return sp.ImmutableMatrix.zeros(
            self.dimensions[-1] if degree == len(self.dimensions) else 0, 0
        )

    def homology(self):
        """Compute each homology group with its integral representatives and witnesses."""
        results = []
        for q, d in enumerate(self.differentials):
            rp = self.relations[q - 1] if q else sp.ImmutableMatrix.zeros(0, 0)
            result = relative_homology(d, self.differential(q + 1), self.relations[q], rp)
            results.append(replace(result, ambient_lift=self.lifts[q]))
        return tuple(results)

    def chain_groups(self):
        """Return (free rank, nontrivial Smith factors) for each chain quotient."""
        result = []
        for rank, r in zip(self.dimensions, self.relations):
            factors = integer_smith_invariants(r)
            result.append((rank - len(factors), tuple(t for t in factors if t > 1)))
        return tuple(result)

    def saturation_invariants(self):
        """Invariant factors of each lattice inclusion into its rational saturation."""
        # A transform on every ambient row can dwarf the generated lattice.
        # Only the invariant factors are requested here.
        return tuple(integer_smith_invariants(h) for h in self.lifts)

    def relative_free_model(self):
        """Return the free mapping cone Cone(R -> L) resolving L/R.

        First take integral bases of the relation lattices. In degree q
        the cone has L_q direct-sum R_(q-1), with differential
        (x,r) -> (D*x + inclusion*r, -D_R*r). Projection to L/R is a
        quasi-isomorphism. Tensor this free model to compute derived
        reduction of the relative complex.
        """
        bases = tuple(column_hnf(r).basis for r in self.relations)
        relation_differentials = [sp.ImmutableMatrix.zeros(0, bases[0].cols)]
        for q in range(1, len(bases)):
            relation_differentials.append(
                coordinates(bases[q - 1], self.differentials[q] * bases[q])
            )
        ranks = tuple(
            self.dimensions[q] + (bases[q - 1].cols if q else 0)
            for q in range(len(self.dimensions))
        ) + (bases[-1].cols,)
        matrices = [sp.ImmutableMatrix.zeros(0, ranks[0])]
        for q in range(1, len(ranks)):
            lq = self.dimensions[q] if q < len(self.dimensions) else 0
            upper = self.differential(q).row_join(bases[q - 1])
            if q == 1:
                matrices.append(sp.ImmutableMatrix(upper))
            else:
                lower = sp.zeros(bases[q - 2].cols, lq).row_join(-relation_differentials[q - 1])
                matrices.append(sp.ImmutableMatrix(upper.col_join(lower)))
        return IntegralComplex(ranks, tuple(matrices))

    def base_change(self, modulus):
        """Compare tensoring the fixed quotient with fresh ambient generation.

        Both results are field complexes. The fresh source is the image of
        the reduced lift matrix; the fresh relations are the images of the
        reduced relation lattice. Generation and normalization commute with
        reduction of their integer formulas, so this image is fresh tensor
        generation whenever the object came from integral_generated_complex.
        """
        field = ExactField(modulus)
        if field.modulus is None:
            raise ValueError("Supply a prime modulus.")
        abstract_bases, abstract_lifts, abstract_relranks = [], [], []
        fresh_bases, fresh_preimages, fresh_relranks, fresh_lifts = [], [], [], []
        for rank, r, h in zip(self.dimensions, self.relations, self.lifts):
            rb = field.column_basis(r)
            combined = field.column_basis(rb.row_join(sp.eye(rank)))
            abstract_bases.append(combined)
            abstract_relranks.append(rb.cols)
            abstract_lifts.append(field.matrix(combined[:, rb.cols :]))
            # Use relation columns before source columns, keeping all preimages.
            preimages = field.matrix(r.row_join(sp.eye(rank)))
            ambient = field.matmul(h, preimages)
            pivots = field.rref(ambient)[1]
            basis = field.matrix(ambient.extract(range(h.rows), pivots))
            pre = field.matrix(preimages.extract(range(rank), pivots))
            rr = field.rank(field.matmul(h, r))
            fresh_bases.append(basis)
            fresh_preimages.append(field.matrix(pre[:, rr:]))
            fresh_relranks.append(rr)
            fresh_lifts.append(field.matrix(basis[:, rr:]))
        adims = tuple(a.cols for a in abstract_lifts)
        fdims = tuple(a.cols for a in fresh_lifts)
        ads, fds, comparisons = [], [], []
        for q, d in enumerate(self.differentials):
            image = field.matmul(self.lifts[q], abstract_lifts[q])
            c = field.coordinates(fresh_bases[q], image)
            comparisons.append(field.matrix(c[fresh_relranks[q] :, :]))
            if q == 0:
                ads.append(sp.ImmutableMatrix.zeros(0, adims[0]))
                fds.append(sp.ImmutableMatrix.zeros(0, fdims[0]))
            else:
                ac = field.coordinates(abstract_bases[q - 1], field.matmul(d, abstract_lifts[q]))
                ads.append(field.matrix(ac[abstract_relranks[q - 1] :, :]))
                fc = field.coordinates(
                    fresh_bases[q - 1],
                    field.matmul(self.lifts[q - 1], field.matmul(d, fresh_preimages[q])),
                )
                fds.append(field.matrix(fc[fresh_relranks[q - 1] :, :]))
                if field.matmul(fds[q], comparisons[q]) != field.matmul(
                    comparisons[q - 1], ads[q]
                ):
                    raise ValueError(
                        "Custom lifts fail to descend the differential "
                        f"in degree {q} modulo {field.modulus}."
                    )
        kernels = tuple(field.nullspace(f) for f in comparisons)
        kdims = tuple(k.cols for k in kernels)
        kds = [sp.ImmutableMatrix.zeros(0, kdims[0])]
        for q in range(1, len(kernels)):
            kds.append(field.coordinates(kernels[q - 1], field.matmul(ads[q], kernels[q])))
        return BaseChangeComparison(
            field.modulus,
            ChainComplex(adims, tuple(ads), field.modulus, tuple(abstract_lifts)),
            ChainComplex(fdims, tuple(fds), field.modulus, tuple(fresh_lifts), self.ambient_labels),
            tuple(comparisons),
            ChainComplex(kdims, tuple(kds), field.modulus, kernels),
        )

    def verify(self):
        """Recheck chain, generation, and relation witnesses in ambient coordinates."""
        if (
            not _is_exact_int_tuple(self.dimensions)
            or not self.dimensions
            or any(rank < 0 for rank in self.dimensions)
        ):
            return False
        count = len(self.dimensions)
        if (
            not _is_sequence_like(self.differentials)
            or len(self.differentials) != count
            or not _is_sequence_like(self.relations)
            or len(self.relations) != count
            or not _is_sequence_like(self.lifts)
            or len(self.lifts) != count
            or not _is_sequence_like(self.ambient_labels)
            or len(self.ambient_labels) != count
        ):
            return False
        for q, (rank, d, r, h, labels) in enumerate(
            zip(
                self.dimensions,
                self.differentials,
                self.relations,
                self.lifts,
                self.ambient_labels,
            )
        ):
            if not (
                _is_exact_int_matrix(d)
                and _is_exact_int_matrix(r)
                and _is_exact_int_matrix(h)
                and _is_sequence_like(labels)
            ):
                return False
            expected_d_shape = (self.dimensions[q - 1] if q else 0, rank)
            if (
                d.shape != expected_d_shape
                or r.rows != rank
                or h.cols != rank
                or h.rank() != rank
                or len(labels) != h.rows
            ):
                return False

        provenance = (
            self.generator_matrices,
            self.generator_vertices,
            self.generation_witnesses,
            self.relation_generators,
            self.relation_witnesses,
            self.missing_face,
        )
        if self.input_tensor is None:
            if any(field is not None for field in provenance):
                return False
        else:
            if not isinstance(self.input_tensor, SparseTensor):
                return False
            if self.missing_face is not None and (
                not _is_exact_int(self.missing_face)
                or self.input_tensor.degree == 0
                or not 0 <= self.missing_face <= self.input_tensor.degree
            ):
                return False
            expected = min(self.input_tensor.degree, len(self.input_tensor.shifts)) + 1
            metadata = provenance[:5]
            if count != expected or any(
                not _is_sequence_like(x) or len(x) != expected for x in metadata
            ):
                return False

        for q, d in enumerate(self.differentials):
            if q:
                if any(self.differentials[q - 1] * d):
                    return False
                try:
                    coordinates(column_hnf(self.relations[q - 1]).basis, d * self.relations[q])
                except (TypeError, ValueError, ArithmeticError):
                    return False

        if self.input_tensor is None:
            return True

        t = self.input_tensor
        if (
            not _is_exact_int(t.degree)
            or t.degree < 0
            or not _is_exact_int_tuple(t.shifts)
            or any(shift < 0 for shift in t.shifts)
        ):
            return False
        order = len(t.shifts)
        for q, h in enumerate(self.lifts):
            try:
                records = normalized_faces(t, q)
            except (TypeError, ValueError):
                return False
            verts_q = self.generator_vertices[q]
            if not isinstance(verts_q, tuple) or not all(
                _is_exact_int_tuple(v) for v in verts_q
            ):
                return False
            if tuple(v for v, _ in records) != verts_q:
                return False
            bounds = tuple(q + 1 + shift for shift in t.shifts)
            labels_q = self.ambient_labels[q]
            if any(
                not isinstance(label, tuple)
                or len(label) != order
                or any(
                    not _is_exact_int(coord) or not (0 <= coord < limit)
                    for coord, limit in zip(label, bounds)
                )
                for label in labels_q
            ):
                return False
            try:
                known = set(labels_q)
            except TypeError:
                return False
            if len(known) != len(labels_q):
                return False
            if any(i not in known for _, image in records for i in image.entries):
                return False
            if not _is_exact_int_matrix(self.generator_matrices[q]):
                return False
            try:
                generated = _columns([x for _, x in records], labels_q)
            except (TypeError, ValueError):
                return False
            if generated != self.generator_matrices[q] or not _verify_hermite(
                generated, self.generation_witnesses[q]
            ):
                return False
            if h != self.generation_witnesses[q].basis:
                return False
            if any(
                not set(range(1, q + 1)).issubset(label)
                for i, label in enumerate(labels_q)
                if any(h[i, j] for j in range(h.cols))
            ):
                return False
            rel_gen = self.relation_generators[q]
            if not _is_exact_int_matrix(rel_gen):
                return False
            if not _verify_hermite(rel_gen, self.relation_witnesses[q]):
                return False
            included = (
                []
                if self.missing_face is None
                else [
                    j
                    for j, (v, _) in enumerate(records)
                    if any(i != self.missing_face and i not in v for i in range(t.degree + 1))
                ]
            )
            if rel_gen.shape != (h.cols, len(included)):
                return False
            expected_relations = generated.extract(range(generated.rows), included)
            if h * rel_gen != expected_relations:
                return False
            if self.relations[q] != self.relation_witnesses[q].basis:
                return False
            if q:
                try:
                    faces = [
                        _tensor_from_column(q, t.shifts, labels_q, h[:, j]).face(0)
                        for j in range(h.cols)
                    ]
                    previous_support = set(self.ambient_labels[q - 1])
                    if any(i not in previous_support for face in faces for i in face.entries):
                        return False
                    image = _columns(faces, self.ambient_labels[q - 1])
                except (TypeError, ValueError):
                    return False
                if image != self.lifts[q - 1] * self.differentials[q]:
                    return False
        return True


def integral_generated_complex(tensor, *, missing_face=None):
    """Integral normalized complex generated by one dense or sparse tensor.

    With ``missing_face=i``, quotient by the submodule generated by all top
    faces other than i. Quotient chain groups remain finitely presented
    abelian groups; torsion is retained. ``dimensions`` gives ranks of the
    free lattices before quotienting. Use ``chain_groups()`` for quotient
    groups. Moore normalization uses SparseTensor.normalize.
    """
    tensor = _input_tensor(tensor)
    n, shifts = tensor.degree, tensor.shifts
    if missing_face is not None:
        missing_face = _nonnegative_integer(missing_face, "Missing face")
        if n == 0 or missing_face > n:
            raise ValueError("The omitted face must belong to a positive-degree horn.")
    top = min(n, len(shifts))
    records = tuple(normalized_faces(tensor, q) for q in range(top + 1))
    labels, generators, vertices, hnf_results, relation_generators, relation_hnfs = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for q, rec in enumerate(records):
        tensors = [x for _, x in rec]
        positions = {i for t in tensors for i in t.entries}
        if q < top:
            positions.update(i for _, t in records[q + 1] for i in t.face(0).entries)
        lab = tuple(sorted(positions))
        a = _columns(tensors, lab)
        hnf = column_hnf(a)
        included = (
            []
            if missing_face is None
            else [
                j
                for j, (v, _) in enumerate(rec)
                if any(i != missing_face and i not in v for i in range(n + 1))
            ]
        )
        ra = sp.ImmutableMatrix(a.extract(range(a.rows), included))
        rc = coordinates(hnf.basis, ra)
        labels.append(lab)
        generators.append(a)
        vertices.append(tuple(v for v, _ in rec))
        hnf_results.append(hnf)
        relation_generators.append(rc)
        relation_hnfs.append(column_hnf(rc))
    lifts = tuple(x.basis for x in hnf_results)
    dimensions = tuple(x.cols for x in lifts)
    differentials = [sp.ImmutableMatrix.zeros(0, dimensions[0])]
    for q in range(1, top + 1):
        faces = [
            _tensor_from_column(q, shifts, labels[q], lifts[q][:, j]).face(0)
            for j in range(dimensions[q])
        ]
        known = set(labels[q - 1])
        if any(i not in known for t in faces for i in t.entries):
            raise ValueError("A boundary has support outside the stored ambient labels.")
        differentials.append(coordinates(lifts[q - 1], _columns(faces, labels[q - 1])))
    return IntegralComplex(
        dimensions,
        tuple(differentials),
        tuple(x.basis for x in relation_hnfs),
        lifts,
        tuple(labels),
        tensor,
        tuple(generators),
        tuple(vertices),
        tuple(hnf_results),
        tuple(relation_generators),
        tuple(relation_hnfs),
        missing_face,
    )


def integral_generated_homology(tensor, *, missing_face=None):
    """Return a tuple of integral homology results in ascending degree."""
    return integral_generated_complex(tensor, missing_face=missing_face).homology()
