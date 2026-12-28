"""Run all checks without changing the input files."""
from pathlib import Path
from sympy import Matrix
from sympy.polys.matrices import DomainMatrix
import certify
import forms
import quadratic
import rank
from verify import A, N, inside


def check_charts():
    """Test (4) in two bases and (5) at a vertical normalized column."""
    from sympy import eye
    Z = forms.external(N)
    change = Matrix([[2, 1], [1, -1]])
    count = 0
    for C in A:
        W = forms.witness(C)
        G = (W*Z)[:, :2]
        # The two bases have opposite orientations and unequal volume.
        f = G.det()**6 * forms.density(C, W, Z)
        assert f == (change*G).det()**6 * forms.density(C, change*W, Z)
        if len(C) != 6:
            continue
        S = [t[0] for t in C]
        # Every ordered maximal minor of Z is divided by det(Z_S) > 0.
        Z0 = Z * Z[S, :].inv()
        assert Z0[S, :] == eye(6)
        U = change*W
        G0 = (U*Z0)[:, :2]
        M = G0.inv()*U
        assert M[:, S[:2]] == eye(2)
        value = G0.det()**6 * forms.density(C, U, Z0)
        assert abs(value) == abs(forms.residue(C, M, Z0))
        count += 1
    assert count == 28 and len(A) == 176
    print("Basis change on 176 cells and vertical columns on 28 supports verified.")


def crosscheck():
    """Recheck both ranks over Q and the memberships at one integer value."""
    path = Path(__file__).parent
    data = (path / "matrix.txt").read_text().splitlines()
    assert len(data) == 214
    R = Matrix([list(map(int, line.split())) for line in data[1:111]])
    B = Matrix([list(map(int, line)) for line in data[111:]])
    assert R.shape == (110, 176) and B.shape == (103, 176)
    assert (R * B.T).is_zero_matrix
    assert DomainMatrix.from_Matrix(R).rank() == 73
    assert DomainMatrix.from_Matrix(B).rank() == 103
    print("Exact ranks over Q and zero product verified with SymPy.")
    for r, line in enumerate((path / "probes.txt").read_text().splitlines()):
        j, *e = map(int, line.split())
        M = forms.witness(A[j])
        V = [((-1)**i, (-1)**i*i, int(M[0,i]) << (18*e[i]),
              int(M[1,i]) << (18*e[i])) for i in N]
        assert [inside(C,V) for C in A] == list(B.row(r))
    print("All 18128 memberships agree at k_i=i and q=2^18.")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O. Assertions are part of the proof.")
    quadratic.main()
    check_charts()
    forms.main()
    certify.main()
    crosscheck()
    rank.main()


if __name__ == "__main__":
    main()
