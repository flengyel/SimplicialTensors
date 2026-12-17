"""Cross-check geometry formulas against exact algebra and Hermitian identities."""

from fractions import Fraction
import math

import numpy as np
import pytest
import sympy as sp

from simplicial_tensors import tensor_geometry as geometry
from simplicial_tensors.tensor_ops import bdry, degen, face


def test_incidence_gram_and_fiber_conditional_expectation():
    labels = (0, 0, 1, 1, 1, 2)
    incidence = geometry.incidence_matrix(labels)
    relation = geometry.fiber_relation_tensor(labels)
    np.testing.assert_array_equal(relation.sum(axis=2), incidence)
    np.testing.assert_array_equal(incidence @ incidence.T, geometry.fiber_gram(labels))
    assert geometry.fiber_histogram(labels) == {1: 1, 2: 1, 3: 1}
    projector = geometry.fiber_averaging_projection(labels)
    np.testing.assert_allclose(projector @ projector, projector)
    np.testing.assert_allclose(projector, projector.T)
    np.testing.assert_allclose(projector @ np.arange(6), [0.5, 0.5, 3, 3, 3, 5])
    np.testing.assert_array_equal(geometry.fiber_gram(labels, [1, 3, 2, 4, 6, 8]), np.diag([4, 12, 8]))


def test_moment_prices_at_geometry_endpoints_and_products():
    sizes, other = (1, 2, 3), (2, 5)
    assert geometry.fiber_euclidean_price(sizes, wire_distance=0) == pytest.approx(math.log2(3))
    assert geometry.fiber_euclidean_price(sizes, wire_distance=1) == pytest.approx(math.log2(6))
    assert geometry.fiber_multiplication_price(sizes) == pytest.approx(math.log2(14))
    for alpha in (0, 0.25, 2 / 3, 1):
        product = tuple(left * right for left in sizes for right in other)
        expected = geometry.fiber_euclidean_price(sizes, wire_distance=alpha)
        expected += geometry.fiber_euclidean_price(other, wire_distance=alpha)
        assert geometry.fiber_euclidean_price(product, wire_distance=alpha) == pytest.approx(expected)
    assert geometry.fiber_euclidean_price((1,), mean_width=0, wire_distance=0) == 0
    assert geometry.fiber_euclidean_price(()) == -math.inf


@pytest.mark.parametrize("values", [(2, 3), (12, 18, 35), (1,) * 9 + (2, 2, 2, 3)])
def test_diagonal_smith_matches_independent_integer_normal_form(values):
    factors = geometry.diagonal_smith_invariants(values)
    assert factors == geometry.integer_smith_invariants(sp.diag(*values))
    assert math.prod(factors) == math.prod(values)
    assert all(right % left == 0 for left, right in zip(factors, factors[1:]))


def test_archimedean_price_uses_hermitian_not_bilinear_singular_values():
    matrix = np.diag([1, 1j])
    assert geometry.matrix_archimedean_price(matrix) == pytest.approx(2 * math.log(2))
    assert geometry.matrix_archimedean_price(np.zeros((2, 3))) == -math.inf
    assert geometry.matrix_archimedean_price(np.diag([2, 3])) == pytest.approx(2 * math.log(5))


def test_general_hermitian_adjoint_and_orthonormalization():
    matrix = np.array([[1 + 2j, 2, -1j], [3, 1j, 2 - 1j]])
    domain_root = np.array([[2, 1j, 0], [0, 3, 1], [0, 0, 2]], dtype=complex)
    codomain_root = np.array([[2, 1j], [0, 1]], dtype=complex)
    domain = domain_root.conj().T @ domain_root
    codomain = codomain_root.conj().T @ codomain_root
    adjoint = geometry.hermitian_adjoint(matrix, domain, codomain)
    x = np.array([2j, -1, 3 + 1j])
    y = np.array([1 - 1j, 2j])
    assert np.vdot(matrix @ x, codomain @ y) == pytest.approx(np.vdot(x, domain @ adjoint @ y))
    singular = geometry.hermitian_singular_values(matrix, domain, codomain)
    expected = np.linalg.svd(codomain_root @ matrix @ np.linalg.inv(domain_root), compute_uv=False)
    np.testing.assert_allclose(singular, expected)
    np.testing.assert_allclose(np.sort(np.linalg.eigvals(adjoint @ matrix).real), [0, *sorted(singular ** 2)], atol=1e-10)


def test_diagonal_local_prices_and_exact_valuations():
    assert geometry.p_adic_valuation(Fraction(9, 8), 2) == -3
    assert geometry.p_adic_valuation(-45, 3) == 2
    diagonal = (1,) * 9 + (2, 2, 2, 3)
    assert geometry.diagonal_local_price(diagonal) == pytest.approx(2 * math.log(18))
    assert geometry.diagonal_local_price(diagonal, prime=2) == pytest.approx(math.log(10.75))
    assert geometry.diagonal_local_price(diagonal, prime=3) == pytest.approx(math.log(12 + 1 / 9))
    assert geometry.diagonal_local_price(diagonal, prime=5) == pytest.approx(math.log(13))
    assert geometry.diagonal_local_price((Fraction(1, 8), 1), prime=2, distance=0) == pytest.approx(6 * math.log(2))
    assert geometry.diagonal_local_price((0, 0), prime=2) == -math.inf
    for prime in (None, 2, 3):
        assert geometry.diagonal_local_price((1, 2, 3), prime=prime) == pytest.approx(
            geometry.diagonal_local_price((0, 1, 2, 3), prime=prime)
        )


def test_dense_boundary_is_the_repository_operator_on_big_integer_inputs():
    shape = (3, 4)
    operator = geometry.boundary_matrix(shape)
    source = np.arange(12, dtype=object).reshape(shape) * 2 ** 70
    np.testing.assert_array_equal(operator @ source.ravel(), bdry(source).ravel())
    assert geometry.integer_smith_invariants(operator) == (1,) * geometry.exact_matrix_rank(operator)
    for prime in (2, 3, 5):
        assert geometry.exact_matrix_rank(operator, prime) == geometry.exact_matrix_rank(operator)


def test_diagonal_lift_is_semisimplicial_but_not_simplicial():
    matrix = np.array([[1, -2, 3, 0], [4, 0, -1, 2], [0, 5, 2, -3]], dtype=object) * 2 ** 70
    lift = geometry.diagonal_lift(matrix)
    for index in range(3):
        np.testing.assert_array_equal(face(lift, index), geometry.diagonal_lift(face(matrix, index)))
    np.testing.assert_array_equal(bdry(lift), geometry.diagonal_lift(bdry(matrix)))
    assert not np.array_equal(degen(lift, 0), geometry.diagonal_lift(degen(matrix, 0)))


@pytest.mark.parametrize("shape", [(1, 2), (2, 2), (3, 4), (3, 3, 3)])
def test_operator_tensor_regrouping_reconstructs_dense_matrix(shape):
    tensor = geometry.boundary_operator_tensor(shape)
    axes = len(shape)
    interleaved = tensor.reshape(tuple(size for dimension in shape for size in (dimension - 1, dimension)))
    regrouped = interleaved.transpose(tuple(range(0, 2 * axes, 2)) + tuple(range(1, 2 * axes, 2)))
    np.testing.assert_array_equal(regrouped.reshape(math.prod(s - 1 for s in shape), math.prod(shape)), geometry.boundary_matrix(shape))


@pytest.mark.parametrize("call,error", [
    (lambda: geometry.fiber_sizes([]), ValueError),
    (lambda: geometry.fiber_sizes([0, 10000000]), ValueError),
    (lambda: geometry.fiber_sizes([True]), TypeError),
    (lambda: geometry.fiber_sizes([0.0]), TypeError),
    (lambda: geometry.fiber_moment([0], 1), ValueError),
    (lambda: geometry.fiber_gram([0], [1j]), ValueError),
    (lambda: geometry.fiber_euclidean_price([1], wire_distance=2), ValueError),
    (lambda: geometry.p_adic_valuation(0, 2), ValueError),
    (lambda: geometry.p_adic_valuation(3, 4), ValueError),
    (lambda: geometry.diagonal_local_price([0.5]), TypeError),
    (lambda: geometry.integer_smith_invariants([[Fraction(1, 2)]]), TypeError),
    (lambda: geometry.hermitian_adjoint([[1]], [[0]]), ValueError),
    (lambda: geometry.hermitian_adjoint(np.eye(2), [[1, 1j], [1j, 2]]), ValueError),
    (lambda: geometry.boundary_matrix((10, 10), max_entries=100), ValueError),
])
def test_invalid_inputs_cannot_silently_change_the_arithmetic(call, error):
    with pytest.raises(error):
        call()


def test_exact_lift_and_flattenings_preserve_consecutive_large_integers():
    # Inferring a common NumPy dtype for these integers can round both to 2**63.
    n = 2**63
    matrix = [[n + 1, 1], [n, 1]]
    lifted = geometry.diagonal_lift(matrix)
    assert int(lifted[0, 0, 0]) == n + 1
    assert int(lifted[1, 0, 0]) == n
    assert geometry.integer_smith_invariants(matrix) == (1, 1)
    for modulus in (None, 2):
        assert geometry.exact_matrix_rank(matrix, modulus) == 2
        assert geometry.flattening_ranks(matrix, modulus) == (2, 2)
        assert geometry.flattening_ranks(lifted, modulus) == (2, 2, 2)
    assert geometry.diagonal_lift(np.eye(2, dtype=np.complex64)).dtype == np.complex64


def test_exact_inputs_are_validated_before_coercion_or_empty_shortcuts():
    assert geometry.p_adic_valuation(sp.Rational(1, 10), 2) == -1
    with pytest.raises(TypeError):
        geometry.p_adic_valuation(sp.Float("0.1"), 2)
    with pytest.raises(TypeError):
        geometry.diagonal_local_price([sp.Float("0.1")], prime=2)
    with pytest.raises(TypeError):
        geometry.exact_matrix_rank([["1"]])
    with pytest.raises(TypeError):
        geometry.integer_smith_invariants([["1"]])
    with pytest.raises(ValueError, match="prime"):
        geometry.flattening_ranks(np.empty((0, 2)), 4)
    assert geometry.flattening_ranks(np.empty((0, 2)), 3) == (0, 0)


def test_degree_zero_needs_no_basis_vectors(monkeypatch):
    def unexpected_boundary(*args, **kwargs):
        pytest.fail("a degree-zero boundary has no rows")

    monkeypatch.setattr(geometry, "bdry", unexpected_boundary)
    assert geometry.boundary_matrix((1, 200), max_entries=0).shape == (0, 200)
    assert geometry.boundary_operator_tensor((1, 200)).shape == (0, 39800)
    with pytest.raises(ValueError):
        geometry.boundary_matrix((1, 200), max_entries=-1)


def test_moments_with_large_integer_bases_and_representable_results():
    assert geometry.fiber_moment([2**1024], 0) == 1
    assert geometry.fiber_moment([2**1024], 0.5) == pytest.approx(2**512)
    assert geometry.fiber_moment([10**400], -0.5) == pytest.approx(1e-200, rel=1e-12, abs=0)


def test_local_prices_at_extreme_scales_and_near_one():
    diagonal_price = geometry.diagonal_local_price
    assert diagonal_price([2], prime=2, distance=1e-310) == pytest.approx(-2 * math.log(2))
    assert diagonal_price([1, 2], prime=2, distance=1e-310) == 0
    assert diagonal_price([4] * 4, prime=2, distance=1.5e308, lam=1.5e308) == 0
    assert diagonal_price([1, 2**100], prime=2) == pytest.approx(2**-200, rel=1e-12, abs=0)
    assert diagonal_price([Fraction(10**17 + 1, 10**17)], lam=1e17) == pytest.approx(1)
    for distance, lam in ((0, 5e-324), (1.5e308, 1.5e308)):
        assert diagonal_price([1], distance=distance, lam=lam) == 0
        assert geometry.matrix_archimedean_price([[1]], distance=distance, lam=lam) == 0
    assert geometry.matrix_archimedean_price([[1]], rank_tolerance=1) == -math.inf


def test_weight_validation_precedes_float_cast():
    weights = np.array([np.complex128(1 + 2j)], dtype=object)
    with pytest.raises(ValueError):
        geometry.fiber_gram([0], weights)
    with pytest.raises(OverflowError):
        geometry.fiber_gram([0, 0], [1e308, 1e308])


@pytest.mark.parametrize("function", [geometry.hermitian_adjoint, geometry.hermitian_singular_values])
def test_hermitian_validation_scales_with_the_metric(function):
    with pytest.raises(ValueError, match="Hermitian"):
        function([[1]], domain_metric=[[1e-18 - 1e-14j]])
    expected = [[1]] if function is geometry.hermitian_adjoint else [1]
    np.testing.assert_allclose(function([[1]], [[1e-18]], [[1e-18]]), expected)
