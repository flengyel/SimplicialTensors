"""A lower bound on the dimension of the span of the rational forms."""
from forms import external
from verify import N, A, add, inverse, cycle
from random import Random
from sympy import zeros, isprime

p = 1000000007


def determinant(B):
    n = len(B)
    u = 1
    for j in range(n):
        k = next(i for i in range(j, n) if B[i][j])
        if j != k:
            B[j], B[k] = B[k], B[j]
            u = -u
        v = B[j][j]
        u = u*v % p
        r = pow(v, -1, p)
        for i in range(j+1, n):
            if B[i][j]:
                a = r*B[i][j] % p
                for t in range(j+1, n):
                    B[i][t] = (B[i][t]-a*B[j][t]) % p
    return u


def coefficient(C, V, Z):
    x, y = inverse(C, V)
    x, y = [[i%p for i in row] for row in (x, y)]
    x = [(a+b)%p for a, b in zip(x, y)]
    assert all(x[i] for t in C for i in t)
    S = sorted(i for t in C for i in t)
    z = [y[t[0]]*pow(x[t[0]], -1, p)%p for t in C]
    gap = 1
    for i, j in cycle(list(range(len(C)))):
        gap = gap*(z[j]-z[i])%p
    # Columns of the Jacobian with respect to dlog(t_i) and dz_beta.
    J = [[x[i]*a%p for a in Z[i]]+[y[i]*a%p for a in Z[i]] for i in S]
    for t in C:
        J.append([0]*6+[sum(x[i]*Z[i][j] for i in t)%p for j in range(6)])
    g = (sum(x)*sum(i*y[i] for i in N)-sum(y)*sum(i*x[i] for i in N))%p
    assert g and gap
    return pow(g, 6, p)*pow(gap*determinant(J), -1, p)%p


def main():
    if not __debug__:
        raise RuntimeError("Run without -O. Assertions are part of the proof.")
    assert isprime(p)
    Z = external(N)
    L = Z[:6, :].inv().row_join(zeros(6, 2))
    def mod(a):
        return int(a.p)*pow(int(a.q), -1, p)%p
    L = [[mod(a) for a in r] for r in L.tolist()]
    H = [[mod(a) for a in r] for r in Z.T.nullspace()]
    Z = [[int(a) for a in r] for r in Z.tolist()]
    rng = Random(811)
    piv = {}
    for _ in range(103):
        B = [[int(i == j) for j in range(2)]+[rng.randrange(p) for _ in range(4)] for i in range(2)]
        M = [[sum(a*b for a, b in zip(row, col))%p for col in zip(*L)] for row in B]
        V = list(zip(*(H+M)))
        assert add(piv, [coefficient(C, V, Z) for C in A], p)
    assert len(piv) == 103
    print('Form evaluation rank modulo', p, ':', len(piv))


if __name__ == '__main__':
    main()
