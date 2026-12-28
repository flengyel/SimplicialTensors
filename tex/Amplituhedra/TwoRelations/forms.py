"""Standard BCFW collection, direct fiber residues and matrix Jacobians."""
from itertools import product
from verify import N, A, pairs, cycle, cell, cells, kind, inside, inverse
from sympy import Matrix, prod, zeros, eye
from collections import Counter


def external(nodes, weights=None):
    weights = weights or [1]*8
    return Matrix(8, 6, lambda i, j:weights[i]*nodes[i]**j)


def density(C, M, Z):
    """Coefficient in all twelve output entries, before orientation."""
    S = sorted(i for t in C for i in t)
    u = [M[1, t[0]]/M[0, t[0]] for t in C]
    D = prod(M[0, i] for i in S)*prod(u[j]-u[i] for i, j in cycle(list(range(len(C)))))
    J = zeros(12, 12)
    for h, t in enumerate(C):
        for i in t:
            j = S.index(i)
            J[:6, j] = Z[i, :].T
            J[6:, j] = u[h]*Z[i, :].T
            J[6:, len(S)+h] += M[0, i]*Z[i, :].T
    return 1/(D*J.det(method='domain-ge'))


def witness(C):
    M = zeros(2, 8)
    for k, t in enumerate(C):
        for j in t:
            w = -1 if k == 0 and j > min(C[1]) else 1
            M[:, j] = Matrix([w, w*k])
    return M


def orientations():
    Z = external(list(range(8)))
    return [1 if density(C, witness(C), Z) > 0 else -1 for C in A]


def bcfw(S, k):
    """One positive representative per cell. All five bridge weights equal one."""
    n = len(S)
    if k == 0:
        return [zeros(0, n)]
    if n == k+4:
        return [Matrix(k, n, lambda i, j:(j+1)**i)]
    R = [M.col_insert(n-2, zeros(k, 1)) for M in bcfw(S[:-2]+S[-1:], k)]
    for l in range(k):
        r = k-1-l
        for b in range(2 if not l else 4, n-3-r+1):
            for X, Y in product(bcfw(S[:b]+S[-1:], l), bcfw(S[b-1:], r)):
                M = zeros(k, n)
                if l:
                    M[0, :b] = X[:, :b]
                    M[0, b-2] += M[0, b-1]
                    M[0, -1] = -X[0, -1]
                if r:
                    M[-1, b-1:] = Y
                    M[-1, -2] += M[-1, -1]
                    M[-1, -3] += M[-1, -2]
                M[l, b-2] = M[l, b-1] = 1
                M[l, -3:] = Matrix([[(-1)**r]*3])
                R.append(M)
    return R


def identify(M):
    L = [j for j in N if M[:, j].is_zero_matrix]
    S = [i for i in N if i not in L]
    assert all(M[:, [i, j]].det() >= 0 for i, j in pairs)
    return cell(L, [i for i, j in cycle(S) if M[:, [i, j]].det() == 0])


def tiles():
    T = [identify(M) for M in bcfw(N, 2)]
    assert len(set(T)) == len(T) == 20 and set(T) <= set(A)
    return T


def residue(C, M, Z):
    """Delete loops first, then take the remaining transverse residues."""
    S = sorted(i for t in C for i in t)
    Zs = Z[S, :]
    L = Zs[:6, :].inv().row_join(zeros(6, len(S)-6))
    H = eye(len(S))[6:, :]*(eye(len(S))-Zs*L)
    den = 1
    J = []
    for a, b in cycle(list(range(len(S)))):
        i, j = S[a], S[b]
        h = 1 if i < j else -1
        f = h*M[:, [i, j]].det()
        if any(i in t and j in t for t in C):
            assert f == 0
            J.append([h*(-1)**k*(H[l, a]*M[1-k, j]-H[l, b]*M[1-k, i])
                      for k in range(2) for l in range(H.rows)])
        else:
            den *= f
    return L.col_join(H).det()**2/(Matrix(J).det()*den)


def rotate(C, r):
    return tuple(sorted(tuple(sorted((i+r)%8 for i in t)) for t in C))


def label(C):
    return '/'.join(''.join(str(i+1) for i in t) for t in C)


def check(Z, P):
    B = P*Z
    B = B[:, :2].inv()*B
    V = list(zip(*[list(v) for v in Z.T.nullspace()]+P.tolist()))
    omega = {}
    pos = []
    for C in A:
        Q = Matrix(inverse(C, V))
        M = B[:, :2]*(Q*Z)[:, :2].inv()*Q
        assert M*Z == B
        if inside(C, V):
            pos.append(C)
        W = witness(C)
        rho = residue(C, M, Z)
        tau = density(C, M, Z)
        a = residue(C, W, Z)
        b = density(C, W, Z)
        assert abs(a) == abs(b) and a*tau == b*rho
        omega[C] = rho if a > 0 else -rho
    from pathlib import Path
    lines = (Path(__file__).with_name("matrix.txt")).read_text().splitlines()
    for r in lines[1:111]:
        assert sum(int(x)*omega[C] for x, C in zip(r.split(), A)) == 0
    print("All 110 boundary combinations vanish.")
    T = tiles()
    results = []
    which = []
    for r in range(8):
        U = [rotate(C, r) for C in T]
        tile,= set(U) & set(pos)
        which.append(label(tile))
        results.append(sum(omega[C] for C in U))
    assert len(set(results)) == 1
    print('Open tile in each rotation:', *which)
    for C in T:
        print(label(C), omega[C])
    print('Common coefficient in dX:', results[0])
    print('Standard tile alone:', omega[set(T).intersection(pos).pop()])
    print('176 residues agree with Jacobians. All eight complete sums agree.')


def main():
    if not __debug__:
        raise RuntimeError("Run without -O. Assertions are part of the proof.")
    print('Dimension 8:', sorted(Counter(map(kind, cells(8))).items()))
    print('Standard collection:', *map(label, tiles()))
    for nodes, w, x, y in [
        (N, [1]*8, [1, 3, 2, 1, 4, 2, 3, 1], [1, 3, 4, 8, 9, 15, 17, 22]),
        ([0, 1, 2, 4, 5, 6, 8, 9], [1, 2, 1, 3, 1, 1, 2, 1], [2, 1, 2, 1, 3, 1, 2, 3], [0, 2, 3, 7, 9, 11, 12, 19])]:
        Z = external(nodes, w)
        P = Matrix([x, [a*b for a, b in zip(x, y)]])
        print('Nodes, weights, scales, slopes:', list(nodes), w, x, y, flush=True)
        check(Z, P)


if __name__ == '__main__':
    main()
