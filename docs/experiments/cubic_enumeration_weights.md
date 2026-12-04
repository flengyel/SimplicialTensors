# Which cut count records a filling?

Consider a word with three factors in the normalized chains of the simplicial $r$-sphere. Each factor has $r$ cuts. The **fiber** at position $j$ is the set of factors cut at $j$. Normalization means that every position has a nonempty fiber. A letter can be used in a Lie bracket or in an ordered tensor. The following calculation uses the cubic Lie complex $C=NL^3(\widetilde{\mathbb Z}S^r)$ and its integral Lyndon basis.

We compare two questions about a face. How many new pairs of factors meet? Did all three factors come together? A single boundary can answer both. Let $m_j$ be the size of fiber $j$ and put
$$
e=\sum_j(m_j-1),\qquad b=\sum_j\binom{m_j}{3}.
$$
Here $e$ counts excess cuts and $b$ counts triple fibers. The number of coincident pairs is $e+b$. All three counts are invariant under permuting the factors, so they are defined on a bracket.

A surviving interior face merges two adjacent disjoint fibers. Two singletons merge to a double, increasing $(e,b)$ by $(1,0)$. A singleton and a double merge to a triple, increasing it by $(1,1)$. Endpoint faces vanish on normalized words. In particular $e=3r-j$ in chain degree $j$. Recording $e$ alone records only the drop in degree. The additional information here comes from distinguishing the two merges.

## A differential recording both counts

Let $d_{ca}$ be the integral coefficient of the bracket $c$ in the boundary of $a$. Over the polynomial ring $R=\mathbb Z[u,v]$, use the same basis and set
$$
D a=\sum_{c:\,d_{ca}\ne0} d_{ca}\,u^{e(c)-e(a)}v^{b(c)-b(a)}c .
$$
The exponents are nonnegative. In each two-face path from $a$ to $w$ they add to $e(w)-e(a)$ and $b(w)-b(a)$. Thus the coefficient of $w$ in $D^2a$ is the coefficient in $\partial^2a$ multiplied by a single monomial. It vanishes. Evaluating at $u=v=1$ recovers the integral differential, with its original signs. This is the filtered-chain construction over a polynomial ring, here with two cut statistics. Inverting both variables gives a diagonal change of basis over the Laurent ring. [Zomorodian and Carlsson, *Computing Persistent Homology*, §3](https://geometry.stanford.edu/lgl_2024/papers/zc-cph-05/zc-cph-05.pdf)

There is also a condition for using an enumeration function directly as a coefficient. Suppose a merge of disjoint fibers of sizes $i,j$ carries weight $w(i,j)$ in a commutative ring. Two ways of merging three consecutive disjoint fibers agree if
$$
w(i,j)w(i+j,k)=w(j,k)w(i,j+k).
$$
This suffices for the signed faces to square to zero. Merges on separate pairs commute, overlapping cuts kill both composites when three fibers fail to be pairwise disjoint, and the displayed identity handles the remaining adjacent merges. For example the Gaussian binomial $w(i,j)={i+j\brack i}_t$ satisfies the identity. Both sides count, by inversions, the same words with $i$, $j$ and $k$ occurrences of three respective letters. At $t=0$ all these weights are one. This face weighting and the [Gaussian sum of ordered chains](cut_gaussian_boundaries.md) apply the enumerator to different objects.

## Exact relations for one cycle

Set $r=2,3,4$ and $q=r+3$. Take the [integral chains and mod-three detector](odd_cubic_cutoffs.md) $y\in C_{q+1}$, $z\in C_q$ and $h:C_q\to\mathbb F_3$. They satisfy $\partial y=3z$, $\partial z=0$, $h\partial=0$ and $h(z)\ne0$. The support of $y$ has levels $(2r-4,r-2)$, that of $z$ has levels $(2r-3,r-2)$. Hence
$$
D y=3u z,\qquad D z=0.
$$
In particular the filling increases excess by one and creates no new triple on its surviving terms.

**Claim.** The polynomials $f\in R$ for which $f z$ is a boundary form the ideal $(3u)$.

Indeed, every boundary coefficient is divisible by $u$, and at least one coefficient of $z$ is a nonzero integer. Comparing constant terms in $u$ gives $u\mid f$. To prove $3\mid f$, extend $h$ to an $R$-linear functional $H$ with values in $\mathbb F_3[u,v]$. On a basis bracket $c$ in degree $q$, set
$$
H(c)=h(c)v^{B-b(c)},\qquad B=r-2 .
$$
Every triple uses two units of excess, so $b(c)\le\lfloor(2r-3)/2\rfloor=B$. In the preceding boundary calculation the same bound holds on each incoming bracket $a$, whose excess is $2r-4$. Thus $H(Da)=u v^{B-b(a)}h(\partial a)=0$, while $H(z)=h(z)$ is a nonzero constant. Applying $H$ to $fz$ gives $3\mid f$. Finally $(u)\cap(3)=(3u)$ and $3uz=Dy$.

| Statistic on a face | Substitution | Annihilator of $[z]$ over $\mathbb Z[t]$ |
|---|---|---|
| Coincident pairs | $u=t,\ v=t$ | $(3t)$ |
| Triple fibers | $u=1,\ v=t$ | $(3)$ |

The same proof applies directly after each substitution. In the first row all boundaries are divisible by $t$; in both rows the mod-three functional still takes a nonzero constant value on $z$. Thus in the first complex $[z]$ has infinite additive order, but $t[z]$ has additive order three. In the second complex $[z]$ itself has order three. At $t=1$ both differentials recover the same order-three class in ordinary cubic Lie homology. For $r=3,4$ the previous calculation identifies its sphere images in $\pi_7(S^4)$ and $\pi_8(S^5)$.

## Reproduction

Run the following from the repository root with Python 3 and the project's dependencies.

~~~sh
PYTHONPATH=src python3 experiments/cubic_enumeration_weights.py
~~~

The program checks the two integral chain identities against the library's signed faces and pairs the polynomial functional with every incoming Lyndon column. Each count below is a nonzero matrix entry after combining face terms.

| $r$ | Incoming columns | Entries weighted by $u$ | Entries weighted by $uv$ | $H(z)$ modulo three |
|---:|---:|---:|---:|---:|
| 2 | 30 | 124 | 0 | 2 |
| 3 | 1,890 | 4,492 | 2,314 | 1 |
| 4 | 29,190 | 45,772 | 43,444 | 2 |
