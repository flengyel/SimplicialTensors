"""Exact checks for Simplicial face observations of the amplituhedron.

Use Python 3.10+ and SymPy. Indices in the code are zero-based, labels
in printed results are one-based. No sampling or floating-point tests.
"""

from itertools import combinations
from math import comb

from sympy import Matrix, Rational, eye, zeros


def vandermonde(n, p):
    return Matrix(n, p, lambda i, j: (i + 1) ** j)


def positive(A):
    return all(A[:, J].det() > 0 for J in combinations(range(A.cols), A.rows))


def same_span(A, B):
    return A.rank() == B.rank() == A.col_join(B).rank()


def reports(M, Z):
    B = M * Z
    return [B - M[:, i] * Z[i, :] for i in range(Z.rows)]


def reconstruct(M, Z):
    """Use only row spaces to determine lines, then recover rank-one products."""
    B = M * Z
    r, p = B.shape
    singles = reports(M, Z)
    for i, Yi in enumerate(singles):
        A = B.col_join(Yi)
        good = [j for j, Yj in enumerate(singles) if A.col_join(Yj).rank() > r + 1]
        assert len(good) >= r + 1
        if p - r >= 4:
            assert len(good) == Z.rows - 1
        equations = A.nullspace()
        for j in good[:r]:
            Yij = Yi - M[:, j] * Z[j, :]
            equations += singles[j].col_join(Yij).nullspace()
        lines = Matrix.hstack(*equations).T.nullspace()
        assert len(lines) == 1
        line = lines[0].T
        assert same_span(line, Z[i, :])
        witness = next(v for v in Yi.nullspace() if (line * v)[0])
        product = B * witness * line / (line * witness)[0]
        assert product == M[:, i] * Z[i, :]


def perturb(M, Z):
    """Construct an exact deformation keeping B and all single reports fixed."""
    B = M * Z
    r, p = B.shape
    singles = reports(M, Z)
    contributions = [
        (M[:, i] * Yi[j, :]).reshape(r * p, 1)
        for i, Yi in enumerate(singles)
        for j in range(r)
    ]
    weights = Matrix.hstack(*contributions).nullspace()[0].reshape(Z.rows, r)
    Q = Matrix.vstack(*(weights[i, :] * Yi for i, Yi in enumerate(singles)))
    assert M * Q == zeros(r, p)
    h = next(i for i in range(Z.rows) if Q[i, :] != zeros(1, p))
    J = [(h + j) % Z.rows for j in range(p - r)]
    for k in range(1, 65):
        new = Z + Rational(1, 2**k) * Q
        changed = reports(M, new)
        if positive(new.T) and all(same_span(A, C) for A, C in zip(singles, changed)):
            assert M * new == B
            assert not same_span(Z[J, :], new[J, :])
            return k
    raise AssertionError("no small positive perturbation found")


def cyclic(M):
    r, n = M.shape
    return Matrix([M[:, sorted((i + j) % n for j in range(r))].det() for i in range(n)])


def affine_minors(M, h):
    b = cyclic(M)
    G = Matrix.hstack(*(cyclic(M + e * h) - b for e in eye(M.rows).columnspace()))
    probe = Matrix(range(1, M.rows + 1))
    assert b + G * probe == cyclic(M + probe * h)
    return b, G


def lex_bases(G, order):
    """Leading signs in each basis, computed independently by linear algebra."""
    for J in combinations(range(G.rows), G.cols):
        coordinates = G[order, :] * G[J, :].inv()
        if all(next(x for x in column if x) > 0 for column in coordinates.columnspace()):
            yield J


def vertices(b, G):
    candidates = set()
    for J in combinations(range(G.rows), G.cols):
        u = -G[J, :].inv() * b[J, :]
        if min(b + G * u) >= 0:
            candidates.add(tuple(u))
    return candidates


def form_coefficient(M, Z, h, order):
    """Compare the determinant quotient with direct elimination in the fiber."""
    r, n = M.shape
    B = M * Z
    assert B[:, :r].det() > 0
    B = B[:, :r].inv() * B
    L = Z[:-1, :].inv().row_join(zeros(n - 1, 1))
    H = L.col_join(h)
    b, G = affine_minors(B * L, h)
    total = 0
    for J in lex_bases(G, order):
        delta = G[J, :].det()
        if order == list(range(n)):
            assert (-1) ** comb(r, 2) * delta > 0
        u = -G[J, :].inv() * b[J, :]
        values = cyclic(B * L + u * h)
        denominator, remaining = 1, 1
        for i in range(n):
            if i in J:
                assert values[i] == 0
                continue
            E = G.row_join(b)[J + (i,), :].det()
            assert E == delta * values[i] != 0
            denominator *= E
            remaining *= values[i]
        term = (delta / abs(delta)) * delta ** (n - r - 1) / denominator
        assert term == 1 / (abs(delta) * remaining)
        total += term
    return abs(H.det()) ** r * total


def run():
    if not __debug__:
        raise RuntimeError("run without -O so all assertions are checked")
    Z = vandermonde(7, 6)
    a = [comb(6, j) for j in range(7)]
    h = Matrix([[(-1) ** i * x for i, x in enumerate(a)]])
    M = vandermonde(7, 2).T * Matrix.diag(*a)
    assert positive(M) and positive(Z.T) and h * Z == zeros(1, 6)
    for r, m, s in [(1, 2, 0), (2, 2, 1), (2, 4, 0), (3, 4, 2)]:
        n = r + m + s
        test_M, test_Z = vandermonde(n, r).T, vandermonde(n, r + m)
        reconstruct(test_M, test_Z)
        if r > 1:
            perturb(test_M, test_Z)
    small_Z = vandermonde(5, 4)
    small_M = vandermonde(5, 2).T * Matrix.diag(1, 4, 6, 4, 1)
    small_B = small_M * small_Z
    assert small_B[0, :] == 8 * (small_Z[1, :] + small_Z[3, :])
    small_Y = reports(small_M, small_Z)
    assert Matrix.vstack(small_B, small_Y[1], small_Y[3]).rank() == 3
    reconstruct(small_M, small_Z)
    reconstruct(M, Z)
    k = perturb(M, Z)
    print("External lines and rank-one products recovered in six cases.")
    print(f"Seven labels, t=1/2^{k}: same Y and single reports, changed boundary divisor.")
    for i in range(7):
        candidate = M - M[:, i] * h / h[i]
        minors = [candidate[:, J].det() for J in combinations(range(7), 2)]
        assert min(minors) < 0 < max(minors)
    print("All seven zero-column candidates have minors of both signs.")
    b, G = affine_minors(M, h)
    order = list(range(7))
    chosen = list(lex_bases(G, order))
    assert chosen == [(0, 1), (0, 3), (0, 5), (2, 3), (2, 5), (4, 5)]
    print("Selected pairs:", " ".join(f"{i+1}{j+1}" for i, j in chosen))
    points = vertices(b, G)
    picture = sorted((x, 2*t - 8*x) for x, t in points)
    assert picture == [(-Rational(1, 3), 0), (0, -1), (0, 1), (Rational(1, 5), 0)]
    best = min(points, key=lambda u: tuple(b + G * Matrix(u)))
    assert best == (Rational(1, 5), Rational(4, 5))
    assert [i + 1 for i, f in enumerate(b + G * Matrix(best)) if not f] == [1, 6]
    print("Figure 1 vertices:", picture)
    print("Minimum in original coordinates:", best, "in tile 16")
    for r in (1, 2, 3, 4):
        n = r + 5
        data = vandermonde(n, n - 1)
        relation = Matrix([[(-1) ** i * comb(n - 1, i) for i in range(n)]])
        lift = Matrix(r, n, lambda i, j: (j + 2) ** (2 * i + 1))
        args = lift, data, relation
        value = form_coefficient(*args, list(range(n)))
        other = form_coefficient(*args, list(reversed(range(n))))
        assert value == other != 0
        print(f"r={r}, m=4: forward and reverse sums agree, nonzero.")


if __name__ == "__main__":
    run()
