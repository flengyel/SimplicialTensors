"""The Hessian obstruction, nonconvex fiber and the two four-pair cells."""
from forms import external
from verify import N, pairs, D
from sympy import Matrix, symbols, eye, diag, Rational, solve, expand, zeros


def main():
    if not __debug__:
        raise RuntimeError("Run without -O. Assertions are part of the proof.")
    Z = external(N)
    H = Matrix.vstack(*(h.T for h in Z.T.nullspace()))
    P = Matrix([[1]*8, [0, 0, 1, 2, 3, 4, 5, 6]])
    H = H[:, :2].inv()*H
    U = Matrix(2, 2, symbols('a b c d'))
    t = symbols('t')
    for i, j in pairs:
        Q = (P+t*U*H)[:, [i, j]]
        assert expand(Q.det()).coeff(t, 2) == expand(U.det()*H[:, [i, j]].det())
        assert H[:, [i, j]].det()
    print('All 28 quadratic coefficients verified.')
    e = Rational(1, 10000)
    def point(x):
        return P + Matrix([[0, -x], [x, x-e**2/2]])*H
    for x in [e, -e]:
        M = point(x)
        assert M*Z == P*Z and all(M[:, [i, j]].det() > 0 for i, j in pairs)
    assert point(0) == (point(e)+point(-e))/2
    midpoint = point(0)
    assert midpoint[:, :2].det() == -e**2/2
    assert all(midpoint[:, [i, j]].det() > 0 for i, j in pairs if (i, j) != (0, 1))
    print('Strict endpoints, midpoint minor:', point(0)[:, :2].det())
    for C in D:
        P0 = zeros(2, 8)
        for I, A in zip(C, [zeros(2), eye(2), diag(1, -1), Matrix([[0, 1], [1, 0]])]):
            for j in I:
                P0[:, j] = A*H[:, j]
        eq = Matrix([(P0+U*H)[:, list(I)].det() for I in C])
        roots = solve(list(eq), list(U), dict=True)
        assert len(roots) == 2 and all(eq.jacobian(list(U)).subs(r).det() != 0 for r in roots)
    print('Two simple roots for both pairings:', *[list(U.subs(r)) for r in roots])


if __name__ == '__main__':
    main()
