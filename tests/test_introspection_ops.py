"""Tests for exact boundary analysis--controller--synthesis operations."""

from __future__ import annotations

import numpy as np
import pytest

from simplicial_tensors.adjoint_ops import (
    bdry_adjoint,
    exact_cycle_projection,
    lower_hodge_laplacian,
)
from simplicial_tensors.introspection_ops import (
    boundary_analyze,
    boundary_controller_feedback,
    boundary_projector_feedback,
    boundary_synthesize,
    boundary_target_update,
    project_boundary_signal,
)
from simplicial_tensors.tensor_ops import bdry


@pytest.mark.parametrize("shape", ((4, 5), (3, 4, 5), (3, 3, 4, 5)))
def test_analysis_synthesis_is_lossless(shape: tuple[int, ...]) -> None:
    w = np.random.default_rng(1100 + sum(shape)).normal(size=shape)
    analysis = boundary_analyze(w)
    reconstructed = boundary_synthesize(
        analysis.cycle, analysis.syndrome, original_shape=shape
    )

    assert np.allclose(reconstructed, w, rtol=1e-11, atol=1e-11)
    assert np.linalg.norm(bdry(analysis.cycle)) <= 2e-12 * np.linalg.norm(w)
    assert np.allclose(bdry(analysis.syndrome), 0.0, rtol=0.0, atol=1e-12)


def test_target_update_attains_target_and_preserves_cycle() -> None:
    rng = np.random.default_rng(1200)
    shape = (4, 5)
    w = rng.normal(size=shape)
    target = bdry(rng.normal(size=shape))
    updated = boundary_target_update(w, target)

    assert np.allclose(bdry(updated), target, rtol=1e-11, atol=1e-11)
    assert np.allclose(
        exact_cycle_projection(updated),
        exact_cycle_projection(w),
        rtol=1e-11,
        atol=1e-11,
    )


def test_nonrealizable_target_is_projected_before_synthesis() -> None:
    rng = np.random.default_rng(1300)
    shape = (4, 5)
    w = rng.normal(size=shape)
    proposed = rng.normal(size=(3, 4))
    expected = project_boundary_signal(proposed, shape)
    updated = boundary_target_update(w, proposed)

    assert np.allclose(bdry(updated), expected, rtol=1e-11, atol=1e-11)
    assert np.allclose(bdry(expected), 0.0, rtol=0.0, atol=1e-12)


def test_fixed_target_update_is_idempotent() -> None:
    rng = np.random.default_rng(1400)
    shape = (4, 5)
    w = rng.normal(size=shape)
    target = rng.normal(size=(3, 4))
    once = boundary_target_update(w, target)
    twice = boundary_target_update(once, target)

    assert np.allclose(twice, once, rtol=1e-11, atol=1e-11)


def test_identity_controller_reconstructs_original_tensor() -> None:
    w = np.random.default_rng(1500).normal(size=(4, 5))
    updated = boundary_controller_feedback(w, lambda syndrome: syndrome)
    assert np.allclose(updated, w, rtol=1e-11, atol=1e-11)


def test_controller_reaches_returned_realizable_target() -> None:
    rng = np.random.default_rng(1600)
    shape = (4, 5)
    w = rng.normal(size=shape)
    proposed = rng.normal(size=(3, 4))
    updated = boundary_controller_feedback(w, lambda _: proposed)

    assert np.allclose(
        bdry(updated),
        project_boundary_signal(proposed, shape),
        rtol=1e-11,
        atol=1e-11,
    )


@pytest.mark.parametrize("gates", ((0, 0), (1, 0), (0, 1), (1, 1)))
def test_projector_feedback_is_idempotent(gates: tuple[int, int]) -> None:
    w = np.random.default_rng(1700 + sum(gates)).normal(size=(4, 5))
    once = boundary_projector_feedback(w, gates)
    twice = boundary_projector_feedback(once, gates)

    assert np.allclose(twice, once, rtol=1e-10, atol=1e-10)
    assert np.allclose(
        exact_cycle_projection(once),
        exact_cycle_projection(w),
        rtol=1e-10,
        atol=1e-10,
    )


def test_projector_feedback_gate_meanings() -> None:
    w = np.random.default_rng(1800).normal(size=(4, 5))
    cycle = exact_cycle_projection(w)
    only_two = boundary_projector_feedback(w, (1, 0))

    assert np.allclose(boundary_projector_feedback(w, (0, 0)), cycle, atol=1e-11)
    assert np.allclose(boundary_projector_feedback(w, (1, 1)), w, atol=1e-11)
    assert np.allclose(
        lower_hodge_laplacian(only_two - cycle),
        2.0 * (only_two - cycle),
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    ("call", "match"),
    (
        (
            lambda: boundary_synthesize(
                np.zeros((4, 5)), np.zeros((3, 4)), original_shape=(5, 4)
            ),
            "cycle has shape",
        ),
        (
            lambda: boundary_synthesize(
                np.arange(20).reshape(4, 5), np.zeros((3, 4))
            ),
            "cycle must lie in ker",
        ),
        (lambda: boundary_projector_feedback(np.ones((4, 5)), (1,)), "expected 2"),
        (
            lambda: boundary_projector_feedback(np.ones((4, 5)), (1, 0.5)),
            "must be 0 or 1",
        ),
        (
            lambda: boundary_controller_feedback(
                np.ones((4, 5)), lambda _: np.ones((2, 2))
            ),
            "boundary tensor has shape",
        ),
    ),
)
def test_validation(call, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        call()


@pytest.mark.parametrize(
    "dtype",
    (np.bool_, np.uint8, np.int8, np.float16, np.float32, np.float64, np.complex64, np.complex128),
)
def test_analysis_promotes_before_observing_boundary(dtype) -> None:
    w = np.array([1, 0], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        w += np.array([2j, -1j], dtype=dtype)
    numeric = w.astype(np.result_type(w.dtype, np.float64))
    analysis = boundary_analyze(w)
    np.testing.assert_array_equal(analysis.syndrome, bdry(numeric))
    np.testing.assert_allclose(boundary_synthesize(*analysis), numeric, atol=1e-13)
    np.testing.assert_allclose(boundary_target_update(w, analysis.syndrome), numeric, atol=1e-13)
    np.testing.assert_allclose(boundary_controller_feedback(w, lambda signal: signal), numeric, atol=1e-13)
    assert analysis.cycle.dtype == numeric.dtype
    assert analysis.syndrome.dtype == numeric.dtype


@pytest.mark.parametrize("shape", ((4, 5), (4, 4, 4)))
@pytest.mark.parametrize("scale", (1e-200, 1.0, 1e200))
@pytest.mark.parametrize("complex_input", (False, True))
def test_pure_visible_analysis_and_feedback_at_all_scales(
    shape: tuple[int, ...], scale: float, complex_input: bool
) -> None:
    rng = np.random.default_rng(20261112)
    boundary_shape = tuple(size - 1 for size in shape)
    y = rng.normal(size=boundary_shape)
    if complex_input:
        y = y + 1j * rng.normal(size=boundary_shape)
    w = scale * bdry_adjoint(y, shape)
    analysis = boundary_analyze(w)
    for actual in (
        boundary_synthesize(*analysis),
        boundary_target_update(w, analysis.syndrome),
        boundary_controller_feedback(w, lambda signal: signal),
    ):
        np.testing.assert_allclose(actual / scale, w / scale, rtol=2e-12, atol=2e-12)
    # A vanishing new visible channel must not make the analyzed cycle fail
    # its own relative residual test.
    zero_target = np.zeros(boundary_shape, dtype=w.dtype)
    for actual in (
        boundary_target_update(w, zero_target),
        boundary_controller_feedback(w, lambda _: zero_target),
        boundary_projector_feedback(w, (0,) * min(len(shape), min(shape) - 1)),
    ):
        np.testing.assert_allclose(actual / scale, 0.0, atol=2e-12)
        np.testing.assert_allclose(bdry(actual) / scale, 0.0, atol=2e-12)


def test_synthesis_uses_both_channel_scales_for_roundoff() -> None:
    y = np.random.default_rng(20261112).normal(size=(3, 4))
    w = bdry_adjoint(y, (4, 5))
    # The first projection leaves cancellation noise that is small relative
    # to w but need not be a cycle relative to its own tiny norm.
    cycle = exact_cycle_projection(w)
    assert np.linalg.norm(cycle) < 1e-14 * np.linalg.norm(w)
    reconstructed = boundary_synthesize(cycle, bdry(w))
    np.testing.assert_allclose(reconstructed, w, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("scale", (1e-200, 1e-20, 1.0, 1e200))
@pytest.mark.parametrize("complex_input", (False, True))
def test_synthesis_rejects_noncycles_without_absolute_tolerance(
    scale: float, complex_input: bool
) -> None:
    cycle = scale * np.array([1.0, 0.0])
    if complex_input:
        cycle = 1j * cycle
    with pytest.raises(ValueError, match="cycle must lie in ker"):
        boundary_synthesize(cycle, np.zeros(1))
    # A visible channel does not excuse a substantive invalid cycle.
    with pytest.raises(ValueError, match="cycle must lie in ker"):
        boundary_synthesize(cycle, np.array([scale]))


@pytest.mark.parametrize("value", (np.nan, np.inf))
def test_synthesis_rejects_nonfinite_channels(value: float) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        boundary_synthesize(np.array([value, value]), np.zeros(1))
    with pytest.raises(ValueError, match="must be finite"):
        boundary_synthesize(np.zeros(2), np.array([value]))



@pytest.mark.parametrize("dtype", (np.float16, np.float32, np.complex64))
def test_low_precision_cycle_inputs_do_not_weaken_validation(dtype) -> None:
    with pytest.raises(ValueError, match="cycle must lie in ker"):
        boundary_synthesize(np.array([1.0, 0.9], dtype=dtype), np.zeros(1))


# ---------------------------------------------------------------------------
# Independent dense C-order boundary references (no package operator calls)
# ---------------------------------------------------------------------------

import itertools
import math

DENSE_FIXTURES: tuple[tuple[tuple[int, ...], tuple[int, int], int, dict[int, int]], ...] = (
    ((1, 3), (0, 3), 0, {0: 3}),
    ((2, 3), (2, 6), 2, {0: 4, 2: 2}),
    ((3, 4), (6, 12), 4, {0: 8, 2: 2, 3: 2}),
    ((4, 5), (12, 20), 8, {0: 12, 2: 4, 3: 4}),
    ((4, 4, 4), (27, 64), 20, {0: 44, 2: 2, 3: 12, 4: 6}),
    ((3, 3, 3, 3), (16, 81), 15, {0: 66, 2: 1, 3: 14}),
)


def _independent_boundary_matrix(shape: tuple[int, ...]) -> np.ndarray:
    """Build dense C-order boundary matrix directly from coface insertion."""
    target_shape = tuple(size - 1 for size in shape)
    n_cols = math.prod(shape)
    n_rows = math.prod(target_shape)
    matrix = np.zeros((n_rows, n_cols), dtype=float)
    if n_rows == 0:
        return matrix
    degree = min(shape) - 1
    for row_idx, v in enumerate(np.ndindex(target_shape)):
        for i in range(degree + 1):
            u = tuple(c + 1 if c >= i else c for c in v)
            col_idx = int(np.ravel_multi_index(u, shape))
            matrix[row_idx, col_idx] += 1.0 if i % 2 == 0 else -1.0
    return matrix


def _dense_moore_penrose_reference(
    shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    B = _independent_boundary_matrix(shape)
    n_rows, n_cols = B.shape
    if B.size == 0:
        G = np.zeros((n_cols, n_rows), dtype=float)
        rank = 0
    else:
        rcond = 64.0 * max(B.shape) * np.finfo(float).eps
        G = np.linalg.pinv(B, rcond=rcond)
        svals = np.linalg.svd(B, compute_uv=False)
        rank = int(np.sum(svals > rcond * svals[0]))
    K = np.eye(n_cols) - G @ B
    P = B @ G
    return B, G, K, P, rank


def _next_boundary_matrix(shape: tuple[int, ...]) -> np.ndarray:
    target_shape = tuple(size - 1 for size in shape)
    if any(size == 0 for size in target_shape):
        return np.zeros((0, math.prod(target_shape)), dtype=float)
    return _independent_boundary_matrix(target_shape)


@pytest.mark.parametrize("shape,expected_dims,expected_rank,expected_spectrum", DENSE_FIXTURES)
def test_dense_reference_moore_penrose_and_spectrum_fixtures(
    shape: tuple[int, ...],
    expected_dims: tuple[int, int],
    expected_rank: int,
    expected_spectrum: dict[int, int],
) -> None:
    B, G, K, P, rank = _dense_moore_penrose_reference(shape)
    assert B.shape == expected_dims
    assert rank == expected_rank

    # Verify all four Moore--Penrose identities on the dense reference first.
    tol = 128.0 * max(B.shape) * np.finfo(float).eps * max(1.0, float(np.linalg.norm(B)))
    np.testing.assert_allclose(B @ G @ B, B, atol=tol, rtol=0.0)
    np.testing.assert_allclose(G @ B @ G, G, atol=tol, rtol=0.0)
    np.testing.assert_allclose(P, P.T, atol=tol, rtol=0.0)
    np.testing.assert_allclose(G @ B, (G @ B).T, atol=tol, rtol=0.0)
    np.testing.assert_allclose(K, K.T, atol=tol, rtol=0.0)

    # Verify B_next @ B = 0.
    B_next = _next_boundary_matrix(shape)
    if B_next.size > 0:
        np.testing.assert_allclose(B_next @ B, 0.0, atol=tol, rtol=0.0)

    # Verify eigenvalues and multiplicities of B^* B.
    eigvals = np.linalg.eigvalsh(B.T @ B)
    rounded = np.rint(eigvals).astype(int)
    np.testing.assert_allclose(eigvals, rounded, atol=1e-10, rtol=0.0)
    counts: dict[int, int] = {}
    for val in rounded.tolist():
        counts[val] = counts.get(val, 0) + 1
    assert counts == expected_spectrum


@pytest.mark.parametrize("shape,expected_dims,expected_rank,expected_spectrum", DENSE_FIXTURES)
@pytest.mark.parametrize("complex_input", (False, True))
def test_introspection_matches_dense_reference_real_and_complex(
    shape: tuple[int, ...],
    expected_dims: tuple[int, int],
    expected_rank: int,
    expected_spectrum: dict[int, int],
    complex_input: bool,
) -> None:
    from simplicial_tensors.adjoint_ops import boundary_pseudoinverse

    B, G, K, P, _ = _dense_moore_penrose_reference(shape)
    B_next = _next_boundary_matrix(shape)
    target_shape = tuple(size - 1 for size in shape)
    rng = np.random.default_rng(20261219)

    w = rng.normal(size=shape)
    if complex_input:
        w = w + 1j * rng.normal(size=shape)
    w_vec = w.reshape(-1)
    scale_w = max(1.0, float(np.linalg.norm(w_vec)))
    tol = 2e-11 * scale_w

    # Analysis, synthesis, adjoint, and pseudoinverse against independent dense reference.
    analysis = boundary_analyze(w)
    np.testing.assert_allclose(analysis.cycle.reshape(-1), K @ w_vec, atol=tol, rtol=0.0)
    np.testing.assert_allclose(analysis.syndrome.reshape(-1), B @ w_vec, atol=tol, rtol=0.0)
    reconstructed = boundary_synthesize(analysis.cycle, analysis.syndrome, original_shape=shape)
    np.testing.assert_allclose(reconstructed, w, atol=tol, rtol=0.0)

    # Target classes: realizable h = B x, orthogonal h in ker(B^*), and mixed h.
    x = rng.normal(size=shape)
    if complex_input:
        x = x + 1j * rng.normal(size=shape)
    targets = [("realizable", (B @ x.reshape(-1)).reshape(target_shape))]
    if B.shape[0] > expected_rank:
        # Construct nonzero vector strictly in ker(B^*).
        raw = rng.normal(size=B.shape[0])
        if complex_input:
            raw = raw + 1j * rng.normal(size=B.shape[0])
        ker_vec = raw - P @ raw
        assert float(np.linalg.norm(ker_vec)) > 1e-6
        targets.append(("ker_Bstar", ker_vec.reshape(target_shape)))
        targets.append(("mixed", (B @ x.reshape(-1) + ker_vec).reshape(target_shape)))

    for kind, h in targets:
        h_vec = h.reshape(-1)
        scale_h = max(scale_w, float(np.linalg.norm(h_vec)))
        tol_h = 2e-11 * scale_h

        # Adjoint and pseudoinverse directly.
        np.testing.assert_allclose(
            bdry_adjoint(h, shape).reshape(-1), B.T @ h_vec, atol=tol_h, rtol=0.0
        )
        np.testing.assert_allclose(
            boundary_pseudoinverse(h, shape).reshape(-1), G @ h_vec, atol=tol_h, rtol=0.0
        )

        # Signal projection P h and next-boundary metacheck B_next P h = 0.
        proj_h = project_boundary_signal(h, shape)
        np.testing.assert_allclose(proj_h.reshape(-1), P @ h_vec, atol=tol_h, rtol=0.0)
        if B_next.size > 0:
            np.testing.assert_allclose(B_next @ proj_h.reshape(-1), 0.0, atol=tol_h, rtol=0.0)
            np.testing.assert_allclose(bdry(proj_h), 0.0, atol=tol_h, rtol=0.0)

        # Synthesis from (Kw, h) and fixed target update give Kw + Gh.
        expected_updated = (K @ w_vec + G @ h_vec).reshape(shape)
        synth = boundary_synthesize(analysis.cycle, h, original_shape=shape)
        updated = boundary_target_update(w, h)
        np.testing.assert_allclose(synth, expected_updated, atol=tol_h, rtol=0.0)
        np.testing.assert_allclose(updated, expected_updated, atol=tol_h, rtol=0.0)

        # Preservation of Kw, attainment of Ph (exact h when realizable), and idempotence.
        np.testing.assert_allclose(
            boundary_analyze(updated).cycle.reshape(-1), K @ w_vec, atol=tol_h, rtol=0.0
        )
        if kind == "realizable":
            np.testing.assert_allclose(bdry(updated), h, atol=tol_h, rtol=0.0)
        else:
            np.testing.assert_allclose(bdry(updated), proj_h, atol=tol_h, rtol=0.0)
        twice = boundary_target_update(updated, h)
        np.testing.assert_allclose(twice, updated, atol=tol_h, rtol=0.0)


@pytest.mark.parametrize("shape", ((1, 3), (2, 3), (3, 4), (4, 5), (4, 4, 4)))
@pytest.mark.parametrize("complex_input", (False, True))
def test_spectral_gates_match_whole_eigenspace_eigh_projectors(
    shape: tuple[int, ...], complex_input: bool
) -> None:
    B, _, _, _, _ = _dense_moore_penrose_reference(shape)
    L = B.T @ B
    eigvals, eigvecs = np.linalg.eigh(L)
    rounded = np.rint(eigvals).astype(int)
    distinct_eigs = sorted(set(rounded.tolist()))
    projectors: dict[int, np.ndarray] = {}
    for lam in distinct_eigs:
        U = eigvecs[:, rounded == lam]
        E_lam = U @ U.T
        np.testing.assert_allclose(E_lam, E_lam.T, atol=1e-12)
        np.testing.assert_allclose(E_lam @ E_lam, E_lam, atol=1e-12)
        projectors[lam] = E_lam

    nonzero_eigs = [lam for lam in distinct_eigs if lam > 0]
    rng = np.random.default_rng(20261219)
    w = rng.normal(size=shape)
    if complex_input:
        w = w + 1j * rng.normal(size=shape)
    w_vec = w.reshape(-1)
    tol = 5e-11 * max(1.0, float(np.linalg.norm(w_vec)))

    for pattern in itertools.product((0, 1), repeat=len(nonzero_eigs)):
        expected_proj = projectors[0].copy()
        for g, lam in zip(pattern, nonzero_eigs, strict=True):
            if g:
                expected_proj = expected_proj + projectors[lam]
        actual = boundary_projector_feedback(w, pattern)
        np.testing.assert_allclose(actual.reshape(-1), expected_proj @ w_vec, atol=tol, rtol=0.0)
        # Idempotence and self-adjointness of the spectral gate operator.
        twice = boundary_projector_feedback(actual, pattern)
        np.testing.assert_allclose(twice, actual, atol=tol, rtol=0.0)
        v = rng.normal(size=shape)
        if complex_input:
            v = v + 1j * rng.normal(size=shape)
        lhs = np.vdot(boundary_projector_feedback(w, pattern), v)
        rhs = np.vdot(w, boundary_projector_feedback(v, pattern))
        assert np.isclose(lhs, rhs, rtol=1e-10, atol=tol)


def test_controller_mutation_isolation_metacheck_and_projector_idempotence() -> None:
    rng = np.random.default_rng(20261219)
    shape = (4, 5)
    w = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    w_orig = w.copy()
    orig_analysis = boundary_analyze(w)
    orig_syndrome = orig_analysis.syndrome.copy()
    proposed = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))

    def mutating_controller(sig: np.ndarray) -> np.ndarray:
        sig[...] = 999.0 - 777.0j
        return proposed

    updated = boundary_controller_feedback(w, mutating_controller)
    np.testing.assert_array_equal(w, w_orig)
    np.testing.assert_array_equal(orig_analysis.syndrome, orig_syndrome)
    expected_target = project_boundary_signal(proposed, shape)
    np.testing.assert_allclose(bdry(updated), expected_target, atol=1e-11)
    np.testing.assert_allclose(bdry(bdry(updated)), 0.0, atol=1e-11)
    np.testing.assert_allclose(
        boundary_analyze(updated).cycle, orig_analysis.cycle, atol=1e-11
    )

    # Fixed projector controller preserving range(bdry) is idempotent.
    def range_projector_controller(sig: np.ndarray) -> np.ndarray:
        return project_boundary_signal(sig, shape)

    once = boundary_controller_feedback(w, range_projector_controller)
    twice = boundary_controller_feedback(once, range_projector_controller)
    np.testing.assert_allclose(twice, once, atol=1e-11)


def test_introspection_strict_shape_and_gate_validation() -> None:
    w = np.ones((3, 4))
    for bad_gates in (("1", "0"), ("0", "1"), "01", (1.0, 0), (0, 2), (-1, 0), {0, 1}, {0: 1, 1: 0}):
        with pytest.raises(ValueError):
            boundary_projector_feedback(w, bad_gates)  # type: ignore[arg-type]

    cycle = exact_cycle_projection(w)
    syndrome = bdry(w)
    for bad_shape in ((True, 4), (3.0, 4), (3.5, 4), (0, 4), (), {3, 4}):
        with pytest.raises(ValueError):
            boundary_synthesize(cycle, syndrome, original_shape=bad_shape)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            project_boundary_signal(syndrome, bad_shape)  # type: ignore[arg-type]


def test_supplementary_5555_dense_reference_rank_and_residuals() -> None:
    from simplicial_tensors.adjoint_ops import boundary_pseudoinverse

    shape = (5, 5, 5, 5)
    B, G, K, P, rank = _dense_moore_penrose_reference(shape)
    assert B.shape == (256, 625)
    assert rank == 190

    mp1 = float(np.linalg.norm(B @ G @ B - B))
    mp2 = float(np.linalg.norm(G @ B @ G - G))
    mp3 = float(np.linalg.norm(P - P.T))
    mp4 = float(np.linalg.norm(G @ B - (G @ B).T))
    assert max(mp1, mp2, mp3, mp4) < 1e-11

    rng = np.random.default_rng(20261219)
    w = rng.normal(size=shape)
    h = rng.normal(size=(4, 4, 4, 4))
    np.testing.assert_allclose(
        exact_cycle_projection(w).reshape(-1),
        K @ w.reshape(-1),
        atol=1e-10,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        boundary_pseudoinverse(h, shape).reshape(-1),
        G @ h.reshape(-1),
        atol=1e-10,
        rtol=0.0,
    )
