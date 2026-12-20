"""Tests for Batch 3 §6b: symbolic horn support, exact fields, homology, rank_shifted, P_3."""

from __future__ import annotations

from fractions import Fraction
from numbers import Rational

import numpy as np
import pytest
import sympy as sp

from simplicial_tensors.chain_complex import ExactField
from simplicial_tensors.homology import generated_homology, relative_horn_homology
from simplicial_tensors.kernel_sequences import kernel_sequence
from simplicial_tensors.notebooks import cocalc_compatible_tensor_ops as cocalc_ops
from simplicial_tensors.rank_shifted import SparseTensor
from simplicial_tensors import sagemath_compatible_tensor_ops as sage_ops
from simplicial_tensors import symbolic_tensor_ops as sym_ops
from simplicial_tensors.tensor_chain_complex import generated_chain_complex
from simplicial_tensors.tensor_ops import horn as dense_horn


class _CustomRational(Rational):
    """Minimal numbers.Rational wrapper to verify ExactField / homology / rank_shifted."""

    def __init__(self, num: int, den: int = 1):
        self._frac = Fraction(num, den)

    @property
    def numerator(self) -> int:
        return self._frac.numerator

    @property
    def denominator(self) -> int:
        return self._frac.denominator

    def as_integer_ratio(self):
        return (self._frac.numerator, self._frac.denominator)

    def __add__(self, other): return self._frac + other
    def __radd__(self, other): return other + self._frac
    def __neg__(self): return -self._frac
    def __pos__(self): return +self._frac
    def __mul__(self, other): return self._frac * other
    def __rmul__(self, other): return other * self._frac
    def __truediv__(self, other): return self._frac / other
    def __rtruediv__(self, other): return other / self._frac
    def __pow__(self, other): return self._frac ** other
    def __rpow__(self, other): return other ** self._frac
    def __abs__(self): return abs(self._frac)
    def __trunc__(self): return int(self._frac)
    def __floor__(self): return self._frac.__floor__()
    def __ceil__(self): return self._frac.__ceil__()
    def __round__(self, ndigits=None): return round(self._frac, ndigits)
    def __floordiv__(self, other): return self._frac // other
    def __rfloordiv__(self, other): return other // self._frac
    def __mod__(self, other): return self._frac % other
    def __rmod__(self, other): return other % self._frac
    def __lt__(self, other): return self._frac < other
    def __le__(self, other): return self._frac <= other
    def __eq__(self, other): return self._frac == other


@pytest.mark.parametrize(
    ("wrapper_cls", "exact_fn", "filler_fn"),
    (
        (sym_ops.SymbolicTensor, sym_ops.check_missing_symbols, sym_ops.check_horn_filler),
        (sage_ops.SymbolicTensor, sage_ops.check_symbolic_corrections, sage_ops.check_horn_filler),
        (cocalc_ops.SymbolicTensor, cocalc_ops.check_symbolic_corrections, sage_ops.check_horn_filler),
    ),
)
def test_symbolic_horn_support_containment_vs_exact_and_quiet_defaults(
    wrapper_cls, exact_fn, filler_fn, capsys
):
    x = sp.Symbol("x")
    base_arr = np.array([[x, x], [x, x]], dtype=object)
    t = wrapper_cls((2, 2), tensor=base_arr)
    h1 = t.horn(1)

    # 1. Changing only (0, 0) preserves horn (proper containment in M_1 = {(0,0),(0,1),(1,0)}).
    one_changed = base_arr.copy()
    one_changed[0, 0] = x + 5
    tp1 = wrapper_cls((2, 2), tensor=one_changed)
    assert filler_fn(t, tp1, h1, 1) is True
    assert exact_fn(t, tp1, h1, 1, exact_support=False) is True
    assert exact_fn(t, tp1, h1, 1) is False
    ok, diag = exact_fn(t, tp1, h1, 1, return_diagnostics=True)
    assert ok is False
    assert diag["missing_indices"] == {(0, 0), (0, 1), (1, 0)}
    assert diag["changed_indices"] == {(0, 0)}
    assert diag["extra_indices"] == set()
    assert diag["unchanged_missing_indices"] == {(0, 1), (1, 0)}
    assert diag["retained_faces_match"] is True

    # 2. Changing (1, 1) violates horn (outside M_1).
    bad_arr = base_arr.copy()
    bad_arr[1, 1] = x + 1
    tp_bad = wrapper_cls((2, 2), tensor=bad_arr)
    assert filler_fn(t, tp_bad, h1, 1) is False
    assert exact_fn(t, tp_bad, h1, 1) is False

    # 3. Changing all three allowed positions in M_1 passes both validity and exact support.
    all_three = base_arr.copy()
    all_three[0, 0] = x + 1
    all_three[0, 1] = x + 2
    all_three[1, 0] = x + 3
    # Expression simplifying to zero at (1, 1) must NOT count as changed.
    all_three[1, 1] = x + (x + 1) ** 2 - (x**2 + 2 * x + 1)
    tp_all = wrapper_cls((2, 2), tensor=all_three)
    assert filler_fn(t, tp_all, h1, 1) is True
    assert exact_fn(t, tp_all, h1, 1) is True

    # 4. Unchanged zero entries vs changed zero entries (never misclassified by stringification).
    zero_orig = np.array([[0, 0], [0, x]], dtype=object)
    zero_changed = np.array([[1, 2], [3, x]], dtype=object)
    h1_zero = dense_horn(zero_orig, 1)
    assert filler_fn(zero_orig, zero_orig, h1_zero, 1) is True
    assert exact_fn(zero_orig, zero_orig, h1_zero, 1) is False
    assert exact_fn(zero_orig, zero_changed, h1_zero, 1) is True

    # 5. Tampered supplied retained face fails even if t and t' agree.
    tampered_horn = [face_obj for face_obj in h1]
    tampered_horn[0] = wrapper_cls((1, 1), tensor=[[x + 99]])
    assert filler_fn(t, tp_all, tampered_horn, 1) is False
    assert exact_fn(t, tp_all, tampered_horn, 1) is False

    # 6. Quiet calls produce zero stdout; verbose=True prints diagnostics.
    assert capsys.readouterr().out == ""
    assert exact_fn(t, tp_all, h1, 1, verbose=True) is True
    assert "Success" in capsys.readouterr().out


def test_inplace_simplify_subs_copy_isolation_latex_init_type_and_cocalc_types():
    x = sp.Symbol("x")
    for cls in (sym_ops.SymbolicTensor, sage_ops.SymbolicTensor, cocalc_ops.SymbolicTensor):
        # Unknown init_type rejected even on empty storage (0, 2).
        with pytest.raises(ValueError, match="Unsupported init_type"):
            cls((0, 2), init_type="bogus")

        # In-place simplify() and subs() return self and do not mutate caller's source array.
        source = np.array([[x + x, (x + 1) ** 2 - x**2 - 2 * x - 1], [1, 2]], dtype=object)
        snapshot = source.copy()
        t = cls((2, 2), tensor=source)
        ret_s = t.simplify()
        assert ret_s is t
        assert t.tensor[0, 0] == 2 * x
        assert t.tensor[0, 1] == 0
        np.testing.assert_array_equal(source, snapshot)

        ret_sub = t.subs({x: 3})
        assert ret_sub is t
        assert t.tensor[0, 0] == 6
        assert t.tensor[1, 0] == 1
        np.testing.assert_array_equal(source, snapshot)

    # symbolic_tensor_ops.to_latex: non-empty for 1D/2D/3D, ValueError for 4D+.
    v1 = sym_ops.SymbolicTensor((3,))
    assert r"\begin{bmatrix}" in v1.to_latex() and "x_{0}" in v1.to_latex()
    m2 = sym_ops.SymbolicTensor((2, 2))
    assert r"\begin{bmatrix}" in m2.to_latex()
    t3 = sym_ops.SymbolicTensor((2, 2, 2))
    assert "Slice 0:" in t3.to_latex() and "Slice 1:" in t3.to_latex()
    with pytest.raises(ValueError, match="order 1, 2, or 3"):
        sym_ops.SymbolicTensor((2, 2, 2, 2)).to_latex()

    # CoCalc subclass preserves display methods and subclass return types on tensor methods.
    cc = cocalc_ops.SymbolicTensor((3, 3))
    assert isinstance(cc.face(0), cocalc_ops.SymbolicTensor)
    assert isinstance(cc.degen(0), cocalc_ops.SymbolicTensor)
    assert isinstance(cc.bdry(), cocalc_ops.SymbolicTensor)
    assert isinstance(cc + cc, cocalc_ops.SymbolicTensor)
    assert isinstance(cc - cc, cocalc_ops.SymbolicTensor)
    assert isinstance(cc.filler(cc.horn(1), 1), cocalc_ops.SymbolicTensor)
    u, terms = cc.decompose_degen()
    assert isinstance(u, cocalc_ops.SymbolicTensor)
    assert all(isinstance(term, cocalc_ops.SymbolicTensor) for term, _ in terms)
    assert r"\begin{bmatrix}" in cc.to_latex()
    assert cocalc_ops.SymbolicTensor((2,)).to_latex() == "LaTeX representation only available for 2D tensors."
    # Base helper re-export belongs to sagemath_compatible_tensor_ops.
    _, _, base_tensor = cocalc_ops.test_symbolic_n_hypergroupoid((2, 2), verbose=False)
    assert type(base_tensor) is sage_ops.SymbolicTensor


def test_homology_exact_field_alignment_and_matmul_value_error():
    # ExactField.matmul raises ValueError (not DMShapeError) on shape mismatch.
    f = ExactField(None)
    with pytest.raises(ValueError, match="Incompatible matrix shapes"):
        f.matmul(f.matrix([[1]]), f.matrix([[1], [2]]))

    # homology accepts sp.Integer, np.int64 prime moduli, numbers.Rational, Fraction, bool tensors.
    mat = np.array([[0, 1], [1, 0]], dtype=int)
    h_py = relative_horn_homology(mat, 0, modulus=2)
    assert relative_horn_homology(mat, 0, modulus=sp.Integer(2)) == h_py
    assert relative_horn_homology(mat, 0, modulus=np.int64(2)) == h_py
    assert generated_homology(mat.astype(bool), modulus=2) == generated_homology(mat, modulus=2)

    rat_mat = np.array([[_CustomRational(1, 3), Fraction(2, 3)], [sp.Rational(4, 3), 0]], dtype=object)
    assert generated_homology(rat_mat) == generated_homology(
        np.array([[1, 2], [4, 0]], dtype=int)
    )
    assert generated_homology(rat_mat, modulus=5).homology_dimensions == (0, 0)

    # Reject denominators divisible by prime, composite/bool moduli, bool missing_face, floats.
    with pytest.raises(ValueError, match="denominator"):
        generated_homology(rat_mat, modulus=3)
    for bad_mod in (4, 1, 0, -2, True, 2.0):
        with pytest.raises(ValueError, match="prime"):
            generated_homology(mat, modulus=bad_mod)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        relative_horn_homology(mat, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        relative_horn_homology(mat, 5)
    with pytest.raises(TypeError):
        generated_homology(np.array([[0.5, 1.0], [1.0, 0.5]]))


def test_rank_shifted_exact_indices_coefficients_and_not_implemented_dispatch():
    # Normalize np.int64 / sp.Integer degree, shifts, coordinates, and simplicial indices.
    t = SparseTensor(
        np.int64(1),
        (sp.Integer(0), np.int64(0)),
        {(np.int64(0), sp.Integer(1)): _CustomRational(3, 2)},
    )
    assert type(t.degree) is int and t.degree == 1
    assert t.shifts == (0, 0) and all(type(s) is int for s in t.shifts)
    assert t.coefficient((0, 1)) == Fraction(3, 2)
    assert t.face(sp.Integer(0)) == SparseTensor.zero(0, (0, 0))
    assert t.degeneracy(np.int64(0)).degree == 2

    # Exact scalar multiplication/division & ZeroDivisionError preserved.
    assert (t * sp.Rational(2, 3)).coefficient((0, 1)) == Fraction(1, 1)
    assert (sp.Integer(2) * t).coefficient((0, 1)) == Fraction(3, 1)
    assert (t / _CustomRational(3, 2)).coefficient((0, 1)) == Fraction(1, 1)
    with pytest.raises(ZeroDivisionError):
        _ = t / 0

    # Unsupported scalar returns NotImplemented so reflected methods run.
    class ReflectedScalar:
        def __rmul__(self, other):
            return ("rmul", other)

        def __mul__(self, other):
            return ("mul", other)

        def __rtruediv__(self, other):
            return ("rtruediv", other)

    rs = ReflectedScalar()
    assert t.__mul__(rs) is NotImplemented
    assert t.__rmul__(rs) is NotImplemented
    assert t.__truediv__(rs) is NotImplemented
    assert (t * rs) == ("rmul", t)
    assert (rs * t) == ("mul", t)
    assert (t / rs) == ("rtruediv", t)


def test_path_p3_ambient_coordinates_preserved_over_q_and_f2():
    # Path 0-1-2 in that order.
    p3 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=int)

    cq = generated_chain_complex(p3, modulus=None)
    c2 = generated_chain_complex(p3, modulus=2)
    kq = kernel_sequence(p3, modulus=None)
    k2 = kernel_sequence(p3, modulus=2)

    assert cq.ambient_bases[2] == ((1, 2), (2, 1))
    assert c2.ambient_bases[2] == ((1, 2), (2, 1))
    assert cq.homology().homology_dimensions == (0, 0, 0)
    assert c2.homology().homology_dimensions == (0, 1, 0)

    # Absolute generator column in degree 2: (2, 2)^T over Q and (0, 0)^T mod 2.
    assert kq.g_matrices[2] == sp.ImmutableMatrix([[2], [2]])
    assert k2.g_matrices[2] == sp.ImmutableMatrix([[0], [0]])
    assert k2.g_matrices[2].shape == (2, 1)
    assert c2.lifts[2].shape == (2, 0)
    assert cq.lifts[2].shape == (2, 1)

    # Check tensor_bases, lifts, representatives, realization, kernel inclusion, and quotient comparison.
    assert len(kq.tensor_bases) == 3 and len(k2.tensor_bases) == 3
    assert cq.ambient_bases == kq.image.ambient_bases
    assert c2.ambient_bases == k2.image.ambient_bases
    reps_q = cq.homology_representatives(1)
    reps_2 = c2.homology_representatives(1)
    assert reps_q.cols == 0
    assert reps_2.cols == 1
    assert all(
        kq.image.field.rank(m) == m.rows for m in kq.realization.matrices
    )
    assert all(
        k2.image.field.rank(m) == m.rows for m in k2.realization.matrices
    )
    assert kq.inclusion.is_injective() and k2.inclusion.is_injective()
    assert kq.comparison.is_isomorphism() and k2.comparison.is_isomorphism()


def test_symbolic_tensor_ops_entrypoint_default_is_small_and_opt_in_large():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-I", "-m", "simplicial_tensors.symbolic_tensor_ops"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert "(4, 4, 4)" in proc.stdout
    assert "(3, 3, 3)" in proc.stdout
    assert "(6, 6, 6, 6, 6)" not in proc.stdout

    help_proc = subprocess.run(
        [sys.executable, "-I", "-m", "simplicial_tensors.symbolic_tensor_ops", "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert "--large" in help_proc.stdout
