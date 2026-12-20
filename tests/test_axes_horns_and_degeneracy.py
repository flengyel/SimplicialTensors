"""Tests for Batch 3 §6a: axes, cyclic operators, horns, and degeneracy."""

from __future__ import annotations

from fractions import Fraction
import random

import numpy as np
import pytest
import sympy as sp

from simplicial_tensors import cyclic_tensor_ops, tensor_ops


def test_both_cyclic_conventions_periods_singletons_and_bounds():
    t = np.arange(24).reshape(2, 3, 4)

    # tensor_ops.cyclic permutes the first min(min(shape), ndim) = 2 axes -> (3, 2, 4).
    t_cyc = tensor_ops.cyclic(t)
    assert t_cyc.shape == (3, 2, 4)
    np.testing.assert_array_equal(t_cyc, t.transpose(1, 0, 2))
    # Period 2 on the first 2 axes.
    np.testing.assert_array_equal(tensor_ops.cyclic(t_cyc), t)
    # Signed convention: d = min(2,3,4) - 1 = 1 -> (-1)^1 = -1.
    np.testing.assert_array_equal(tensor_ops.cyclic_signed(t), -t_cyc)

    # Period 3 on shape (3, 3, 3).
    c3 = np.arange(27).reshape(3, 3, 3)
    cur = c3
    for _ in range(3):
        cur = tensor_ops.cyclic(cur)
    np.testing.assert_array_equal(cur, c3)
    np.testing.assert_array_equal(tensor_ops.cyclic_signed(c3), tensor_ops.cyclic(c3))

    # Singleton / degree-0 tensor_ops.cyclic returns a copy unchanged.
    s1 = np.array([[5, 6, 7]])
    s1_cyc = tensor_ops.cyclic(s1)
    np.testing.assert_array_equal(s1_cyc, s1)
    assert s1_cyc is not s1
    np.testing.assert_array_equal(tensor_ops.cyclic_signed(s1), s1)

    # cyclic_tensor_ops.cyclic rolls along one axis, preserving shape (2, 3, 4).
    for axis in range(3):
        rolled = cyclic_tensor_ops.cyclic(t, axis=axis)
        assert rolled.shape == t.shape
        # Period equals shape[axis].
        cur = t
        for _ in range(t.shape[axis]):
            cur = cyclic_tensor_ops.cyclic(cur, axis=axis)
        np.testing.assert_array_equal(cur, t)
        expected_sign = -1 if ((t.shape[axis] - 1) % 2) else 1
        np.testing.assert_array_equal(
            cyclic_tensor_ops.cyclic_signed(t, axis=axis), expected_sign * rolled
        )

    # Singleton axis in cyclic_tensor_ops.
    np.testing.assert_array_equal(cyclic_tensor_ops.cyclic(s1, axis=0), s1)
    np.testing.assert_array_equal(cyclic_tensor_ops.cyclic_signed(s1, axis=0), s1)

    # Bounds checks: no silent negative wraparound or bool indices.
    m = np.arange(6).reshape(2, 3)
    for fn, bad in (
        (tensor_ops.hface, -1),
        (tensor_ops.hface, 2),
        (tensor_ops.vface, -1),
        (tensor_ops.vface, 3),
        (tensor_ops.hdegen, -1),
        (tensor_ops.hdegen, 2),
        (tensor_ops.vdegen, -1),
        (tensor_ops.vdegen, 3),
        (tensor_ops.degen_matrix, -1),
        (tensor_ops.degen_matrix, 2),
    ):
        with pytest.raises(IndexError):
            fn(m, bad)
        with pytest.raises(TypeError):
            fn(m, True)  # type: ignore[arg-type]

    for fn in (cyclic_tensor_ops.face_axis, cyclic_tensor_ops.degen_axis):
        with pytest.raises(IndexError):
            fn(m, 0, -1)
        with pytest.raises(IndexError):
            fn(m, -1, 0)
        with pytest.raises(IndexError):
            fn(m, 2, 0)
        with pytest.raises(IndexError):
            fn(m, 0, 2)
        with pytest.raises(TypeError):
            fn(m, 0, False)  # type: ignore[arg-type]

    for fn in (cyclic_tensor_ops.cyclic, cyclic_tensor_ops.cyclic_signed):
        with pytest.raises(IndexError):
            fn(m, axis=-1)
        with pytest.raises(IndexError):
            fn(m, axis=2)
        with pytest.raises(TypeError):
            fn(m, axis=True)  # type: ignore[arg-type]


def test_kan_condition_validation_degree_one_two_and_outer_horns():
    # Malformed shapes, lengths, and out-of-range/bool indices rejected before vacuous loops.
    with pytest.raises(ValueError):
        tensor_ops.kan_condition(np.zeros((2, 2, 2)), 99)
    with pytest.raises(ValueError):
        tensor_ops.kan_condition(np.zeros((2, 2, 2)), -1)
    with pytest.raises(ValueError):
        tensor_ops.kan_condition(np.zeros((1, 2, 2)), 0)
    with pytest.raises(ValueError):
        tensor_ops.kan_condition(np.zeros((2, 0, 2)), 0)
    with pytest.raises(ValueError):
        tensor_ops.kan_condition(np.zeros((2, 2, 2)), 0)  # slots=2 => n=1, but min face axis=2
    with pytest.raises(TypeError):
        tensor_ops.kan_condition(np.zeros((2, 1, 2)), True)  # type: ignore[arg-type]

    # Degree 1 (n=1, face shape (1, 2)): both outer horns k=0 and k=1 are valid.
    t1 = np.array([[1, 2], [3, 4]])
    for k in (0, 1):
        h1 = tensor_ops.horn(t1, k)
        assert tensor_ops.kan_condition(h1, k) is True

    # Degree 2 (n=2, shape (3, 3, 4)): all three omissions k=0, 1, 2.
    t2 = np.arange(36).reshape(3, 3, 4)
    for k in (0, 1, 2):
        h2 = tensor_ops.horn(t2, k)
        assert tensor_ops.kan_condition(h2, k) is True
        # Modify a retained face at an entry that survives the compatibility face check.
        broken = h2.copy()
        retained = 0 if k != 0 else 1
        coord = (1, 1, 1) if k == 2 else (0, 0, 0)
        broken[(retained, *coord)] += 1
        assert tensor_ops.kan_condition(broken, k) is False

    # Actual zero retained face in a valid horn (tensor whose face 0 is all zeros).
    t_zero_f0 = np.zeros((3, 3), dtype=int)
    t_zero_f0[0, :] = [5, 6, 7]
    t_zero_f0[:, 0] = [5, 8, 9]
    assert np.all(tensor_ops.face(t_zero_f0, 0) == 0)
    h_with_zero_retained = tensor_ops.horn(t_zero_f0, 2)
    assert tensor_ops.kan_condition(h_with_zero_retained, 2) is True


def test_check_horn_and_reconstruct_range_tensor_include_k_zero(monkeypatch):
    # Trace actual calls on (5, 5, 6) with proceed_anyway=True -> must include k=0..4!
    called_k: list[int] = []
    orig_check_horn = tensor_ops.check_horn

    def spy_check_horn(t, shape, shape_face, z, i):
        called_k.append(i)
        return orig_check_horn(t, shape, shape_face, z, i)

    monkeypatch.setattr(tensor_ops, "check_horn", spy_check_horn)
    result = tensor_ops.reconstruct_range_tensor_from_horn((5, 5, 6), proceed_anyway=True)
    assert result is True
    assert called_k == [0, 1, 2, 3, 4]

    # Exercise check_horn with an actual zero retained face: face 0 is all zeros, omitted slot is 1.
    # Skipping face_idx == i ONLY means face 0 IS scanned (incrementing entry 0).
    t_zero_retained = np.zeros((2, 2), dtype=int)
    t_zero_retained[0, 0] = 0
    t_zero_retained[0, 1] = 1
    t_zero_retained[1, 0] = 2
    t_zero_retained[1, 1] = 0
    # face(t, 0) == [[0]], face(t, 1) == [[0]] (omitted).
    # If zero face 0 were skipped, occurrence_tensor would be all zeros and argmax == 0 != 1.
    # Because face 0 IS scanned (entry 0 -> (0,0) gets count 1), occurrence_tensor[0,0]=1, [1,1]=0 -> argmax 0 != 1 -> False.
    assert tensor_ops.check_horn(t_zero_retained, (2, 2), np.array([1, 1]), np.zeros((1, 1)), 1) is False


def test_decompose_degen_exact_real_complex_bool_and_errors():
    # 1. Constant complex vector (1+i, 1+i) -> degenerate, exact reconstruction.
    c_const = np.array([1 + 1j, 1 + 1j])
    terms_c = tensor_ops.decompose_degen(c_const)
    assert terms_c is not None and len(terms_c) == 1
    rebuilt_c = tensor_ops.degen(terms_c[0], 0)
    assert [complex(v) for v in rebuilt_c] == [1 + 1j, 1 + 1j]

    # 2. Sum of degeneracies with exact dyadic complex floats (no IEEE-754 addition rounding).
    b0 = np.array([[0.25 + 0.5j, -1.0 + 3.0j], [2.5, 0.0 - 0.5j]])
    b1 = np.array([[-0.5 + 0.25j, 1.0], [0.0, 2.0 - 1.5j]])
    sum_degen = tensor_ops.degen(b0, 0) + tensor_ops.degen(b1, 1)
    terms_sum = tensor_ops.decompose_degen(sum_degen)
    assert terms_sum is not None and len(terms_sum) == 2
    reconstructed = sum(tensor_ops.degen(term, i) for i, term in enumerate(terms_sum))
    for actual, expected in zip(reconstructed.flat, sum_degen.flat):
        exp_exact = sp.Rational(*float(expected.real).as_integer_ratio()) + sp.I * sp.Rational(
            *float(expected.imag).as_integer_ratio()
        )
        assert sp.simplify(actual - exp_exact) == 0

    # 3. Real float 0.1 interpreted via its exact binary integer ratio.
    f01 = np.array([0.1, 0.1], dtype=float)
    terms_01 = tensor_ops.decompose_degen(f01)
    assert terms_01 is not None and len(terms_01) == 1
    assert terms_01[0][0] == sp.Rational(*float(0.1).as_integer_ratio())

    # 4. Exact Fraction and Boolean F_2.
    q_arr = np.array([Fraction(1, 3), Fraction(1, 3)], dtype=object)
    terms_q = tensor_ops.decompose_degen(q_arr)
    assert terms_q is not None and terms_q[0][0] == sp.Rational(1, 3)

    b_arr = np.array([[True, True], [True, True]], dtype=bool)
    terms_b = tensor_ops.decompose_degen(b_arr)
    assert terms_b is not None
    np.testing.assert_array_equal(tensor_ops.degen(terms_b[0], 0), b_arr)

    # 5. Degree zero: only zero is an empty sum of degeneracies.
    assert tensor_ops.decompose_degen(np.array([0.0])) == []
    assert tensor_ops.decompose_degen(np.array([0 + 0j])) == []
    assert tensor_ops.decompose_degen(np.array([1.0])) is None
    assert tensor_ops.decompose_degen(np.array([1j])) is None

    # 6. Nonfinite data MUST raise ValueError (never infer nondegeneracy).
    for bad in (
        np.array([np.nan, np.nan]),
        np.array([np.inf, np.inf]),
        np.array([1.0 + np.inf * 1j, 1.0 + np.inf * 1j]),
    ):
        with pytest.raises(ValueError, match="Nonfinite"):
            tensor_ops.decompose_degen(bad)

    # 7. Unsupported coefficient types MUST raise TypeError (never return None).
    for bad in (
        np.array(["a", "a"]),
        np.array([object(), object()], dtype=object),
        np.array([sp.Symbol("x"), sp.Symbol("x")], dtype=object),
    ):
        with pytest.raises(TypeError):
            tensor_ops.decompose_degen(bad)


def test_decompose_degen_longdouble_clongdouble_and_beyond_binary64():
    x = np.longdouble(1)
    y = np.nextafter(x, np.longdouble(2))
    assert x != y
    ld_info = np.finfo(np.longdouble)
    f64_info = np.finfo(np.float64)
    if ld_info.nmant > f64_info.nmant:
        assert float(x) == float(y)

    # Unequal pair (x, y) and (i*x, i*y) in native and object arrays must not collapse.
    a = np.array([x, y])
    b = np.zeros(2, dtype=np.clongdouble)
    b.imag[:] = a
    for v in (a, b, a.astype(object), b.astype(object)):
        assert tensor_ops.decompose_degen(v) is None
        assert tensor_ops.is_degen(v) is False

    # Constant pairs (y, y) and (i*y, i*y) reconstruct exactly against scalar as_integer_ratio().
    y_exact = sp.Rational(*y.as_integer_ratio())
    yy = np.array([y, y])
    iyy = np.zeros(2, dtype=np.clongdouble)
    iyy.imag[:] = yy
    for v in (yy, yy.astype(object)):
        terms = tensor_ops.decompose_degen(v)
        assert terms is not None and len(terms) == 1
        assert terms[0][0] == y_exact
        rebuilt = tensor_ops.degen(terms[0], 0)
        assert list(rebuilt) == [y_exact, y_exact]
    for v in (iyy, iyy.astype(object)):
        terms = tensor_ops.decompose_degen(v)
        assert terms is not None and len(terms) == 1
        assert terms[0][0] == sp.I * y_exact
        rebuilt = tensor_ops.degen(terms[0], 0)
        assert list(rebuilt) == [sp.I * y_exact, sp.I * y_exact]

    # Mixed real+imag clongdouble pair (x + i*y, x + i*y) preserves both parts' precision.
    z = np.zeros(2, dtype=np.clongdouble)
    z.real[:] = x
    z.imag[:] = y
    x_exact = sp.Rational(*x.as_integer_ratio())
    for v in (z, z.astype(object)):
        terms = tensor_ops.decompose_degen(v)
        assert terms is not None and len(terms) == 1
        assert sp.simplify(terms[0][0] - (x_exact + sp.I * y_exact)) == 0

    # Finite value beyond binary64 range where longdouble supports wider exponent.
    if ld_info.maxexp > f64_info.maxexp:
        big = np.ldexp(np.longdouble(1), f64_info.maxexp + 500)
        assert bool(np.isfinite(big))
        assert not np.isfinite(float(big))
        big_exact = sp.Rational(*big.as_integer_ratio())
        big_pair = np.array([big, big])
        for v in (big_pair, big_pair.astype(object)):
            terms = tensor_ops.decompose_degen(v)
            assert terms is not None and len(terms) == 1
            assert terms[0][0] == big_exact
        big_unequal = np.array([big, np.nextafter(big, np.longdouble(0))])
        assert tensor_ops.decompose_degen(big_unequal) is None
        assert tensor_ops.is_degen(big_unequal) is False


def test_decompose_degen_rejects_masked_entries_and_accepts_unmasked_controls():
    for hidden in (1, 999):
        for bad in (
            np.ma.array([1, hidden], mask=[0, 1]),
            np.ma.array([True, bool(hidden % 2)], mask=[0, 1]),
            [np.ma.array([1, hidden], mask=[0, 1])],
            np.array([1, np.ma.masked], dtype=object),
            [1, np.ma.masked],
        ):
            with pytest.raises(TypeError, match="Masked"):
                tensor_ops.decompose_degen(bad)

    # All-false mask controls remain accepted and match unmasked arrays.
    for control in (
        np.ma.array([1, 1], mask=[0, 0]),
        np.ma.array([1, 1], mask=False),
        [np.ma.array([1, 1], mask=[0, 0]), np.ma.array([1, 1], mask=[0, 0])],
    ):
        terms = tensor_ops.decompose_degen(control)
        assert terms is not None and len(terms) == 1
        assert terms[0].flat[0] == sp.Integer(1)
    assert tensor_ops.decompose_degen([np.ma.array([0, 0], mask=[0, 0])]) == []
    assert tensor_ops.decompose_degen(np.ma.array([1, 2], mask=[0, 0])) is None
    bool_ctrl = np.ma.array([True, True], mask=[0, 0])
    assert tensor_ops.is_degen(bool_ctrl) is True


def test_random_axis_permutation_uses_module_rng_not_global_random():
    state_before = random.getstate()
    p1 = tensor_ops.random_axis_permutation(5, seed=20261219)
    p2 = tensor_ops.random_axis_permutation(5, seed=20261219)
    assert p1 == p2 and sorted(p1) == [0, 1, 2, 3, 4]
    assert random.getstate() == state_before
