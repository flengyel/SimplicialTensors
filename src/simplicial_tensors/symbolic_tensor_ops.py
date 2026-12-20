#    Opérations Tensorielles Simpliciales
#    Simplicial Operations on Matrices and Hypermatrices
#    tensor_ops.py
#    
#    Copyright (C) 2021-2025 Florian Lengyel
#    Email: florian.lengyel at cuny edu, florian.lengyel at gmail
#    Website: https://github.com/flengyel
#
#    This program is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with this program.  If not, see <https://www.gnu.org/licenses/>.


import argparse
import sympy as sp
import numpy as np
from typing import Tuple, List, Optional, Sequence, Union
from . import tensor_ops as ops
from ._symbolic_validation import symbolic_tensor_arguments
from .tensor_ops import (n_hypergroupoid_conjecture,
                       SimplicialException)  # Import the exception



class SymbolicTensor:

    def __init__(self, shape: Tuple[int, ...], tensor=None, init_type: str = 'range'):
        """Initialize a symbolic tensor."""
        self.shape, array = symbolic_tensor_arguments(shape, tensor)

        if array is not None:
            self.tensor = array
        else:
            if init_type not in ("range", "zeros", "ones"):
                raise ValueError(f"Unsupported init_type: {init_type}")
            self.tensor = np.empty(self.shape, dtype=object)
            for idx in np.ndindex(self.shape):
                idx_str = ','.join(map(str, idx))
                if init_type == 'range':
                    self.tensor[idx] = sp.Symbol(f'x_{{{idx_str}}}')
                elif init_type == 'zeros':
                    self.tensor[idx] = sp.S.Zero
                else:
                    self.tensor[idx] = sp.S.One

    # Tensor addition 
    def __add__(self, other: "SymbolicTensor") -> "SymbolicTensor":
        if not isinstance(other, SymbolicTensor):
            return NotImplemented
        if self.shape != other.shape:
            raise ValueError(f"Cannot add tensors of different shapes {self.shape} vs {other.shape}")
        
        sum_tensor = np.empty(self.shape, dtype=object)
        for idx in np.ndindex(self.shape):
            sum_tensor[idx] = self.tensor[idx] + other.tensor[idx]
        return SymbolicTensor(self.shape, tensor=sum_tensor)
    
    def __sub__(self, other: "SymbolicTensor") -> "SymbolicTensor":
        if not isinstance(other, SymbolicTensor):
            return NotImplemented
        if self.shape != other.shape:
            raise ValueError(f"Cannot subtract tensors of different shapes {self.shape} vs {other.shape}")
        # elementwise
        diff = np.empty(self.shape, dtype=object)
        for idx in np.ndindex(self.shape):
            diff[idx] = self.tensor[idx] - other.tensor[idx]
        return SymbolicTensor(self.shape, tensor=diff)
    
    @staticmethod
    def from_tensor(tensor):
        """Create a SymbolicTensor from an existing tensor"""
        shape = tensor.shape
        return SymbolicTensor(shape, tensor=tensor)

    def dimen(self) -> int:
        return min(self.shape) - 1

    def order(self) -> int:
        """
        Calculates the order of this tensor, defined as the number of its dimensions.
        """
        return len(self.shape)

    def _dims(self) -> Tuple[np.ndarray, ...]:
        """
        Get dimensions of the tensor as a tuple of arrays of indices.
        This matches tensor_ops._dims()
        """
        return tuple(np.arange(dim_size) for dim_size in self.shape)
    
    def face(self, i: int) -> "SymbolicTensor":
        """Delete the common index i in every axis."""
        return self.from_tensor(ops.face(self.tensor, i))


    def degen(self, k: int) -> "SymbolicTensor":
        """Repeat the common index k in every axis."""
        return self.from_tensor(ops.degen(self.tensor, k))


    def bdry(self) -> "SymbolicTensor":
        """Compute the alternating diagonal boundary over the scalar domain."""
        return self.from_tensor(ops.bdry(np.asarray(self.tensor, dtype=object)))

    
    def horn(self, k: int) -> List["SymbolicTensor"]:
        """Compute all faces with the omitted face represented by a zero tensor."""
        return [self.from_tensor(value) for value in ops.horn(self.tensor, k)]

    
    def filler(self, horn_list: List["SymbolicTensor"], k: int) -> "SymbolicTensor":
        """Use Moore's algorithm on a compatible horn."""
        return self.from_tensor(ops.filler(np.stack([face.tensor for face in horn_list]), k))

    
    def n_hypergroupoid_comparison(self, outer_horns=False, verbose=False, allow_degen=False) -> bool:
        """Validate Moore fillers and decide uniqueness for the selected horns.

        For each selected horn, checks that the Moore filler reproduces every
        retained face (raising ``SimplicialException`` on disagreement) and
        compares it with ``self`` using exact simplification. Any differing
        filler witnesses nonuniqueness and returns ``False``; when all selected
        fillers agree, uniqueness is decided by ``len(shape) < min(shape) - 1``.
        Empty horn selections (such as inner horns in degree one) return
        ``True`` vacuously. Unless ``allow_degen=True``, a degenerate boundary
        raises ``SimplicialException``. Supports SymPy expressions as well as
        exact Python integer and rational entries; term counts are computed
        only when ``verbose=True``.
        """
        dim = self.dimen()
        horn_range = range(0 if outer_horns else 1, dim + 1 if outer_horns else dim)
        if dim < 1 or not horn_range:
            return True
        boundary = self.bdry()
        if not allow_degen and boundary.is_degen():
            if verbose:
                print("Boundary is degenerate.")
            raise SimplicialException("Degenerate boundary.")

        def _monomial_count(expr) -> int:
            sym = sp.simplify(sp.sympify(expr))
            return len(sym.as_ordered_terms()) if sym != 0 else 0

        for i in horn_range:
            if verbose:
                print(f"Testing horn {i}...")

            horn_i = self.horn(i)
            filler_i = self.filler(horn_i, i)
            horn_i_prime = filler_i.horn(i)

            for j in range(len(horn_i)):
                if j == i:
                    continue
                original = horn_i[j]
                reproduced = horn_i_prime[j]
                for idx in np.ndindex(original.shape):
                    diff = sp.simplify(original.tensor[idx] - reproduced.tensor[idx])
                    if diff != 0:
                        if verbose:
                            print(f"Disagreement at face {j}, index {idx}: {diff}")
                        raise SimplicialException(f"Original horn and filler horn disagree at face {j}, position {idx}.")

            differences = []
            indices_with_correction_terms = 0
            for idx in np.ndindex(self.shape):
                orig = self.tensor[idx]
                fill = filler_i.tensor[idx]
                diff = sp.simplify(orig - fill)
                if diff != 0:
                    if not verbose:
                        return False
                    differences.append((idx, orig, fill, _monomial_count(fill)))
                    indices_with_correction_terms += 1

            if differences:
                if verbose:
                    print("Multiple fillers exist. The original tensor and the filler differ at the following indices:")
                    for idx, orig, fill, count in differences:
                        print(f"  At index {idx}:")
                        print(f"    Original: {sp.pretty(sp.sympify(orig))}")
                        print(f"    Filler:   {sp.pretty(sp.sympify(fill))}")
                        print(f"    Monomial count: {count}")
                    print(f"    Indices with correction terms: {indices_with_correction_terms}")
                return False

        unique = n_hypergroupoid_conjecture(self.shape)
        if verbose:
            print("Unique filler." if unique else "Nonzero horn kernel. Multiple fillers exist.")
        return unique

    ############### Simplification and Substitution Methods ###############
    def simplify(self) -> "SymbolicTensor":
        """Simplify all expressions in ``self.tensor`` in place and return ``self``."""
        for idx in np.ndindex(self.shape):
            self.tensor[idx] = sp.simplify(self.tensor[idx])
        return self

    def subs(self, substitutions: dict) -> "SymbolicTensor":
        """Apply substitutions to ``self.tensor`` in place and return ``self``."""
        for idx in np.ndindex(self.shape):
            val = self.tensor[idx]
            subs_method = getattr(val, "subs", None)
            if callable(subs_method):
                # Only call subs if the element provides such a method (e.g., a SymPy expression)
                self.tensor[idx] = subs_method(substitutions)
            else:
                # Leave non-symbolic entries unchanged
                self.tensor[idx] = val
        return self

    def to_latex(self) -> str:
        """Convert a 1D, 2D, or 3D tensor to a LaTeX representation.

        - Order 1: single-row ``\\begin{bmatrix} ... \\end{bmatrix}``.
        - Order 2: matrix ``\\begin{bmatrix} ... \\end{bmatrix}``.
        - Order 3: sequence of 2D ``Slice i:`` blocks.
        - Order >= 4: raises ``ValueError``.
        """
        order = len(self.shape)
        if order == 1:
            entries = " & ".join(sp.latex(self.tensor[i]) for i in range(self.shape[0]))
            return f"\\begin{{bmatrix}}\n{entries}\n\\end{{bmatrix}}"
        if order == 2:
            rows, cols = self.shape
            latex = "\\begin{bmatrix}\n"
            for i in range(rows):
                for j in range(cols):
                    latex += sp.latex(self.tensor[i, j])
                    if j < cols - 1:
                        latex += " & "
                if i < rows - 1:
                    latex += " \\\\\n"
            latex += "\n\\end{bmatrix}"
            return latex
        if order == 3:
            slices = []
            for i in range(self.shape[0]):
                slice_tensor = SymbolicTensor(
                    (self.shape[1], self.shape[2]),
                    tensor=self.tensor[i, :, :],
                )
                slices.append(f"Slice {i}:\n{slice_tensor.to_latex()}")
            return "\n\n".join(slices)
        raise ValueError(f"to_latex() supports tensors of order 1, 2, or 3; got order {order}.")
    
    def __str__(self) -> str:
        """String representation of the tensor"""
        return str(self.tensor)
    
    def __repr__(self) -> str:
        """Representative string of the tensor"""
        return f"SymbolicTensor(shape={self.shape})"


    def decompose_degen(self) -> Union[List["SymbolicTensor"], None]:
        """Decompose a sum of degeneracies using the Moore projection."""
        if self.dimen() < 0:
            return None
        normalized, terms = ops.split_normalized(self.tensor)
        if any(sp.simplify(value) != 0 for value in normalized.flat):
            return None
        return [self.from_tensor(term) for term in terms]

    
    def is_degen(self) -> bool:
        """
        Determine if the symbolic tensor is degenerate by attempting to find
        an exact additive decomposition.
        """
        return self.decompose_degen() is not None

def _polynomial_coefficient_rank(expressions) -> int:
    """Rank the coefficient vectors of polynomial expressions over Q.

    Columns correspond to monomials, including the constant monomial.
    Nonpolynomial expressions raise ValueError.
    """
    expressions = [sp.expand(sp.sympify(expr)) for expr in expressions]
    variables = sorted(set().union(*(expr.free_symbols for expr in expressions)), key=str)
    try:
        if not variables:
            coefficients = [sp.QQ.convert(expr) for expr in expressions]
            return int(any(coefficient != 0 for coefficient in coefficients))
        polynomials = [sp.Poly(expr, *variables, domain=sp.QQ) for expr in expressions]
    except (sp.PolynomialError, sp.polys.polyerrors.CoercionFailed) as exc:
        raise ValueError("Correction rank requires polynomials with rational coefficients.") from exc
    monomials = sorted(set().union(*(poly.monoms() for poly in polynomials)))
    coefficients = sp.Matrix([[poly.coeff_monomial(monomial) for monomial in monomials]
                              for poly in polynomials])
    return int(coefficients.rank())


def tensor_filler_difference_rank(original: "SymbolicTensor", filler: "SymbolicTensor") -> int:
    """Rank the polynomial coefficient matrix of the entry differences.

    For homogeneous linear entries in independent symbols this is the rank
    of the represented correction map. Scalar multiples count once.
    """
    if original.shape != filler.shape:
        raise ValueError("Tensors must have the same shape to compare.")
    return _polynomial_coefficient_rank((original.tensor - filler.tensor).flat)


def test_symbolic_n_hypergroupoid(shape: Tuple[int, ...], verbose=True):
    """
    Test the n-hypergroupoid conjecture using symbolic tensors.

    Args:
        shape: Shape of the tensor to test
        verbose: Whether to print verbose output

    Returns:
        Tuple of (conjecture_result, comparison_result, symbolic_tensor)
    """
    # Create a symbolic range tensor
    sym_tensor = SymbolicTensor(shape)

    # Evaluate the conjecture condition: should uniqueness hold?
    conjecture = n_hypergroupoid_conjecture(shape, verbose=verbose)

    try:
        # Compare symbolic horn fillers
        comparison = sym_tensor.n_hypergroupoid_comparison(outer_horns=True, verbose=verbose)

        if verbose:
            print(f"Horn-kernel criterion predicts unique fillers: {conjecture}")
            print(f"Filler comparison and kernel criterion: {comparison}")
            if conjecture == comparison:
                print("Moore filler checks agree with the horn-kernel criterion.")
            else:
                print("Moore filler checks disagree with the horn-kernel criterion.")

        return conjecture, comparison, sym_tensor

    except SimplicialException as e:
        if "Degenerate boundary" in str(e):
            if verbose:
                print("Skipping comparison due to degenerate boundary.")
            return conjecture, None, sym_tensor
        raise

def is_generator_symbolic(T: SymbolicTensor) -> bool:
    """Test that T is nonzero and outside the additive degeneracy submodule."""
    return any(sp.simplify(value) != 0 for value in T.tensor.flat) and not T.is_degen()


def _as_symbolic_array(value) -> np.ndarray:
    """Extract an object array from a SymbolicTensor wrapper or raw array-like."""
    raw = value.tensor if hasattr(value, "tensor") else value
    arr = np.asarray(raw, dtype=object)
    if arr.ndim == 0 or min(arr.shape) == 0:
        raise ValueError("Horn checks require nonempty tensor axes.")
    return arr


def _horn_missing_indices(shape: Tuple[int, ...], k: int) -> set[Tuple[int, ...]]:
    """Return M_k: coordinates containing every included label in {0..n} \\ {k}."""
    degree = min(shape) - 1
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise TypeError("Horn index k must be an integer.")
    k_int = int(k)
    if degree < 1 or not (0 <= k_int <= degree):
        raise ValueError(f"Horn index {k_int} out of bounds for positive degree n={degree}.")
    required = {r for r in range(degree + 1) if r != k_int}
    return {
        idx
        for idx in np.ndindex(shape)
        if required.issubset(idx)
    }


def _check_symbolic_horn_support(
    t,
    t_prime,
    horn_faces,
    k: int,
    *,
    exact_support: bool,
    verbose: bool = False,
    return_diagnostics: bool = False,
):
    """Compare multi-index differences against M_k and verify supplied retained faces."""
    t_arr = _as_symbolic_array(t)
    tp_arr = _as_symbolic_array(t_prime)
    if t_arr.shape != tp_arr.shape:
        raise ValueError(f"Tensor shapes must match: {t_arr.shape} vs {tp_arr.shape}.")
    shape = t_arr.shape
    degree = min(shape) - 1
    missing_indices = _horn_missing_indices(shape, k)
    k_int = int(k)
    expected_face_shape = tuple(dim - 1 for dim in shape)

    if len(horn_faces) != degree + 1:
        raise ValueError(f"Expected {degree + 1} horn faces; got {len(horn_faces)}.")

    retained_faces_match = True
    for face_idx in range(degree + 1):
        if face_idx == k_int:
            continue
        supplied = _as_symbolic_array(horn_faces[face_idx])
        if supplied.shape != expected_face_shape:
            retained_faces_match = False
            break
        orig_face = ops.face(t_arr, face_idx)
        fill_face = ops.face(tp_arr, face_idx)
        for subidx in np.ndindex(expected_face_shape):
            if (
                sp.simplify(sp.sympify(orig_face[subidx]) - sp.sympify(supplied[subidx])) != 0
                or sp.simplify(sp.sympify(fill_face[subidx]) - sp.sympify(supplied[subidx])) != 0
            ):
                retained_faces_match = False
                break
        if not retained_faces_match:
            break

    changed_indices: set[Tuple[int, ...]] = set()
    for idx in np.ndindex(shape):
        diff_expr = sp.simplify(sp.sympify(tp_arr[idx]) - sp.sympify(t_arr[idx]))
        if diff_expr != 0:
            changed_indices.add(idx)

    extra_indices = changed_indices - missing_indices
    unchanged_missing = missing_indices - changed_indices
    if exact_support:
        ok = retained_faces_match and (changed_indices == missing_indices)
    else:
        ok = retained_faces_match and (changed_indices <= missing_indices)

    diagnostics = {
        "shape": shape,
        "horn_index": k_int,
        "missing_indices": missing_indices,
        "changed_indices": changed_indices,
        "extra_indices": extra_indices,
        "unchanged_missing_indices": unchanged_missing,
        "retained_faces_match": retained_faces_match,
        "exact_support": exact_support,
    }
    if verbose:
        print(f"Checking horn({degree},{k_int}) on shape {shape} (exact_support={exact_support}).")
        if ok:
            print(
                f"Success: {len(changed_indices)} changed indices "
                f"(M_{k_int} has {len(missing_indices)} indices)."
            )
        else:
            print("Mismatch in horn filler support or retained faces.")
            if not retained_faces_match:
                print("Supplied retained faces do not match t and t_prime.")
            if extra_indices:
                print("Indices changed outside M_k:", sorted(extra_indices))
            if exact_support and unchanged_missing:
                print("Indices in M_k left unchanged:", sorted(unchanged_missing))
    return (ok, diagnostics) if return_diagnostics else ok


def check_horn_filler(
    t,
    t_prime,
    horn_faces,
    k: int,
    *,
    verbose: bool = False,
    return_diagnostics: bool = False,
):
    """Verify filler validity: supplied retained faces agree and supp(t' - t) <= M_k."""
    return _check_symbolic_horn_support(
        t,
        t_prime,
        horn_faces,
        k,
        exact_support=False,
        verbose=verbose,
        return_diagnostics=return_diagnostics,
    )


def check_missing_symbols(
    t,
    t_prime,
    horn_faces,
    k: int,
    *,
    exact_support: bool = True,
    verbose: bool = False,
    return_diagnostics: bool = False,
):
    """Check horn filler support by multi-index and simplified difference.

    When ``exact_support=True`` (the default exact-change diagnostic for
    generic independent indeterminates), requires supplied retained faces to
    match and ``supp(t' - t) == M_k``. Pass ``exact_support=False`` (or call
    :func:`check_horn_filler`) to test general filler validity
    ``supp(t' - t) <= M_k`` on arbitrary data. Quiet by default.
    """
    return _check_symbolic_horn_support(
        t,
        t_prime,
        horn_faces,
        k,
        exact_support=exact_support,
        verbose=verbose,
        return_diagnostics=return_diagnostics,
    )


def main(argv: Optional[Sequence[str]] = None, *, include_large: bool = False) -> None:
    """Run a small symbolic horn self-test; pass ``--large`` for order 4-5 shapes."""
    if argv is not None:
        parser = argparse.ArgumentParser(
            prog="python -m simplicial_tensors.symbolic_tensor_ops",
            description="Run symbolic horn self-tests (pass --large to include order 4-5 shapes).",
        )
        parser.add_argument(
            "--large",
            action="store_true",
            help="Also run order-4 (5,5,5,5) and order-5 (6,6,6,6,6) generic inner-horn checks.",
        )
        parsed = parser.parse_args(list(argv))
        include_large = include_large or parsed.large

    shape: Tuple[int, ...] = (3, 3)  # A shape where fillers are not unique
    conjecture, comparison, sym_tensor = test_symbolic_n_hypergroupoid(shape)

    horn_1 = sym_tensor.horn(1)
    filler_1 = sym_tensor.filler(horn_1, 1)

    print("Original tensor:")
    print(sym_tensor)
    print("\nFiller tensor:")
    print(filler_1)

    print("\nComparison of original and filler tensors:")
    result = check_missing_symbols(sym_tensor, filler_1, horn_1, 1)
    print("Check result:", result)

    def build_shape(n: int) -> Tuple[int, ...]:
        return tuple(n + 1 for _ in range(n))

    max_k = 6 if include_large else 4
    for k in range(3, max_k):
        for j in range(1, k):
            shape = build_shape(k)
            print(f"Building inner Horn({k},{j}) of generic tensor of shape: {shape}")
            sym_tensor = SymbolicTensor(shape=shape)
            inner_horn = sym_tensor.horn(j)
            filler = sym_tensor.filler(inner_horn, j)
            result = check_missing_symbols(sym_tensor, filler, inner_horn, j)
            print(f"Result for shape {shape}: {result}")

    shape = (3, 3, 3)
    conjecture, comparison, sym_tensor = test_symbolic_n_hypergroupoid(shape)
    print(f"Shape: {shape}, Conjecture: {conjecture}, Comparison: {comparison}")


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
