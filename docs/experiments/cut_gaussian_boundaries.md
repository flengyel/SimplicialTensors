# A Gaussian face count and a four-term cubic cycle

Let $A=\widetilde{\mathbb Z}[S^r]$ for the simplicial sphere $S^r=\Delta[r]/\partial\Delta[r]$. A basis word of $N_d(A^{\otimes w})$ is an ordered tuple $W=(D_1,\ldots,D_w)$ of $r$-element subsets of $\{1,\ldots,d\}$ whose union is the whole set. We use normalized chains modulo degeneracies, and take tensor powers degreewise. The fiber $F_j=\{a:j\in D_a\}$ identifies the tensor factors cut at position $j$.

## Count the sources of one boundary coefficient

Read $F_1,\ldots,F_d$ from left to right and read the factor labels inside each fiber in increasing order. Write $I(W)$ for the number of inversions in the resulting string. Form the polynomial chain $U_d(t)=\sum_W t^{I(W)}W$. For any target word $V$ of degree $d-1$, with fibers $F_1,\ldots,F_{d-1}$, the ordinary boundary has coefficient

$$
[V]\,\partial U_d(t)
= t^{I(V)}\sum_{j=1}^{d-1}(-1)^j
     \sum_{s=1}^{|F_j|-1}{|F_j|\brack s}_t.
$$

Indeed, an inverse interior face splits $F_j$ into two nonempty blocks $B,C$. Each label goes into exactly one of them. An endpoint face of a normalized source vanishes because its endpoint carries a cut. The split creates one inversion for each pair $(b,c)\in B\times C$ satisfying $b>c$ and changes no comparisons outside the split. For $|B|=s$ the generating polynomial of these inversions is the Gaussian binomial in the formula. The face index supplies the sign $(-1)^j$.

At $t=-1$ a double fiber contributes $1+t=0$ and a triple contributes $2(1+t+t^2)=2$, before the face and inversion signs. The following counts use three ordered factors. Each row was checked at every power of $t$ against the tensor library's signed boundary, before evaluation at $-1$.

| Cut size $r$ | Boundary degree $d$ | Source words | Target words | Zero coefficients | Absolute value 2 | Absolute value 4 |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 7 | 5,670 | 2,940 | 1,860 | 1,080 | 0 |
| 4 | 8 | 87,570 | 21,840 | 7,200 | 13,020 | 1,620 |

The sizes admit an independent Stirling-number check. If $N_{r,w}(k)$ counts the tuples on a fixed $k$-element union, counting by union inside an $x$-element ambient set gives

$$
\binom{x}{r}^{w}=\sum_k N_{r,w}(k)\binom{x}{k}.
$$

Expand $r!\binom{x}{r}$ in powers of $x$ using signed Stirling numbers of the first kind. After raising to the $w$th power, convert each ordinary power to falling factorials using Stirling numbers of the second kind. This computes the number of source and target words without invoking a boundary.

The parameter weights words in one chain. All face maps and signs remain those of the integral tensor complex. Its ordered tensor calculation does not require a choice of local coefficients.

## An integral lift of the top shuffle

Assume $w=3$ and $r\ge 2$ is even. At degree $3r$ every fiber is a singleton, and $\Omega=U_{3r}(-1)$ is the signed shuffle of the three sphere generators. At degree $3r-1$ every target has exactly one double fiber. The face formula thus gives $\partial\Omega=0$. Interchanging two factor labels of a top word changes the inversion parity by $r^2$, so all six permutations of the same three cut sets have the same sign.

Order the disjoint cut sets lexicographically as $a<b<c$. Set $\epsilon=(-1)^{I(a,b,c)}$, using $I(a,b,c)$ as shorthand for $I((a,b,c))$. In the integral cubic free Lie submodule, take

$$
y=\sum_{a<b<c}\epsilon\bigl([a,[b,c]]+[b,[a,c]]\bigr).
$$

Here the sum runs over unordered partitions of the $3r$ positions into three $r$-element sets, written in the indicated order. In the tensor expansion the coefficient is $\epsilon$ on four orders and $-2\epsilon$ on the two orders with $c$ in the middle. Hence $y$ reduces to $\Omega$ modulo three. In particular $z=\partial y/3$ is an integral cubic Lie cycle. One may divide componentwise in a Lyndon basis, whose bracket expansions have integral unit leading coefficients.

**Why this cycle survives.** In degree $3r$ the integral tensor cycles are precisely the multiples of $\Omega$. Indeed, the shuffle map is a homology equivalence by Eilenberg–Zilber, $N(A)$ has a single generator in degree $r$, and there are no chains above degree $3r$ in the normalized tensor cube. Within the six words from one partition, the integral multilinear Lie component has basis $[a,[b,c]]$ and $[b,[a,c]]$. If their coefficients are $p,q$, the tensor coefficients of $abc,bac,acb$ are $p,q,-p-q$. These cannot all equal the same nonzero integer. Thus the integral Lie cube has zero homology at the top degree. The mod-three cycle represented by $y$ is nonzero and has no incoming top boundary. The connecting homomorphism for reduction modulo three is injective in this degree and sends it to $[z]$. Consequently $[z]$ has exact order three.

This constructs a generator of the known group $H_{3r-1}(N L^3 A)\cong\mathbb Z/3$. In the tabulation of Breen and Mikhailov take $A=\mathbb Z$, $n=r$, $i=r/2$ and $k=4i-1=2r-1$. The computation here gives explicit chain coordinates. [Breen and Mikhailov, equation (8-2), p. 361](https://msp.org/agt/2011/11-1/agt-v11-n1-p09-p.pdf#page=35)

## Which Lyndon coefficients survive?

Fix a target in degree $3r-1$. Its double fiber is at $j$. There are two ways to split that fiber, and their shuffle signs are opposite. Since the three cut sets of each source are disjoint, their lexicographic order is the order of their first appearances. The two coefficients of $y$ cancel unless the split interchanges which set first appeared last. Thus the double fiber must consist of the first appearances of two sets, with the third set already present. Write the target as $a<b<c$, where $\min(a)<\min(b)=\min(c)=j$. In the target word $abc$, the split that puts $b$ before $c$ has coefficient $\epsilon$ and the opposite split has coefficient $-2(-\epsilon)$, with $\epsilon=(-1)^{I(a,b,c)}$ now evaluated on the target. In $acb$ the two coefficients sum to $-3\epsilon$. In $bac$ both middle slots contain $a$, and the sum is zero. Equivalently, the entire Lie contribution is $(-1)^j\epsilon[a,[b,c]]$.

To count the support, let $k=j-1$. The first $k$ singleton fibers all belong to $a$. After the double fiber, the remaining occurrences of $a,b,c$ have multiplicities $r-k,r-1,r-1$. Exchange of the labels $b,c$ counts each unordered pair twice. Hence the number of nonzero coefficients is

$$
\frac12\sum_{k=1}^{r}\frac{(3r-2-k)!}{(r-k)!(r-1)!^2}
=\frac12\binom{2r-2}{r-1}\binom{3r-2}{r-1}.
$$

For $r=2$ write $ab$ for the cut set $\{a,b\}$ and $B(u,v,w)=[u,[v,w]]$. The four terms are

$$
B(12,34,35)-B(13,24,25)+B(14,23,25)-B(15,23,24).
$$

| Even cut size $r$ | Degree of $y$ | Terms of $y$ | Terms of $z$ | Positive / negative terms of $z$ |
|---:|---:|---:|---:|---:|
| 2 | 6 | 30 | 4 | 2 / 2 |
| 4 | 12 | 11,550 | 1,200 | 600 / 600 |

Both rows include the integral checks $\partial y=3z$ and $\partial z=0$. Starting with the four-term $r=2$ cycle and prepending one common cut at each transfer gives four terms also for $r=3,4$. In each case the program also divides the sum of the old and new lifts by three and checks that the boundary of this integral chain is the sum of their cycles. The new representative therefore gives the earlier class up to sign. The previously checked mod-three functionals pair to $1,2,1$ on these three cycles, respectively. Under the [existing comparison with sphere groups](odd_cubic_cutoffs.md), the transfers give nonzero order-three images in $\pi_7(S^4)$ and $\pi_8(S^5)$. At $r=4$ the transferred cycle has degree 7. The independently constructed 1,200-term cycle in degree 11 generates the homology of the third Lie power in that degree. Its image has order three in the second cut quotient. This image lifts through cutoff 94 at the prime three, but has no lift to the sphere. [Bounds on the first obstruction](cubic_obstruction_cutoffs.md)

For five factors on the simplicial two-sphere, the same choice of a distinguished last letter in nested brackets gives an explicit generator of the degree-nine Lie homology group. [The prime-five calculation](prime_shuffle_bockstein.md)

From the repository root run

~~~sh
PYTHONPATH=src python3 experiments/cut_gaussian_boundaries.py
~~~
