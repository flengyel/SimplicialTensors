# Which cut fibers detect the Hopf and Serre classes?

For the standard simplicial sphere of dimension $r\ge1$, let $G=F[S^r]$ be Milnor's free simplicial group. Its realization models the loop space of $S^{r+1}$. A word in its integral Magnus expansion has one $r$-element cut set per letter. Write $\nu$ for the sum over all pairs of letters of the number of their shared cuts. The quotient $Q_t=G/G^t$ retains the Magnus coefficients with $\nu<t$. In particular, $Q_1$ retains only words on pairwise disjoint cut sets. The [cut-fiber filtration](sphere_fiber_filtration.md) defines each $Q_t$ degreewise and proves that faces and degeneracies descend.

## The Hopf map and its suspensions

**Proposition.** The projection to $Q_r$ induces an isomorphism
$$
\pi_{r+2}(S^{r+1})=\pi_{r+1}G
   \longrightarrow \pi_{r+1}Q_r
   \cong
   \begin{cases}
   \mathbb Z & r=1,\\
   \mathbb Z/2 & r\ge2.
   \end{cases}
$$
For $r\ge2$, every earlier positive cutoff has zero homotopy group in this degree. Thus the first detecting cutoff retains words with up to $r-1$ pairs of coincident cuts.

**Comparison with a class-two quotient.** Write $\gamma_iG$ for the degreewise lower central series. An element of $G^r$ has zero linear Magnus term. Its quadratic term is an integral combination of $xy-yx$ on distinct generators. Two distinct $r$-element sets share at most $r-1$ cuts. All these quadratic coefficients are consequently zero, so $G^r\subseteq\gamma_3G$ by the Magnus criterion for free groups. Conversely, in simplicial degree $q\le r+1$, every monomial of length $w\ge3$ has $\nu\ge rw-q\ge r$. Hence the kernel of $Q_r\to G/\gamma_3G$ is trivial through degree $r+1$. The homotopy exact sequence gives an isomorphism on $\pi_{r+1}$. The same holds for $G\to G/\gamma_3G$ since $G$ is $(r-1)$-connected and $\gamma_3G$ is $(r+1)$-connected by Curtis's theorem. For an earlier cutoff $1\le t<r$, every pair of $r$-element cut sets in $q\le r+1$ shares at least $r-1$ cuts. In those degrees only the abelianization remains, and it has zero Moore group in degree $r+1$. [Curtis, Theorem 7.2](https://math.mit.edu/~hrm/palestine/curtis-simplicial-homotopy.pdf#page=59)

**Calculation.** Put $A=\widetilde{\mathbb Z}[S^r]$, the degreewise abelianization of $G$. Its normalized chains consist of $\mathbb Z$ in degree $r$. The central extension with kernel $\gamma_2G/\gamma_3G=\Lambda^2 A$ and quotient $A$ identifies $\pi_{r+1}(G/\gamma_3G)$ with $H_{r+1}(N\Lambda^2 A)$, where $N$ denotes chains modulo degeneracies. If $r=1$, degree two has one normalized bracket on the two distinct cuts. The adjacent degrees have none. The group commutator on those cuts has three trivial faces, and its coefficient on their ordered product is $+1$. This gives the integral generator up to orientation. Wu also computes the homotopy of the square-free quotient of the circle model. [Wu, §6, Theorem 6.7](https://arxiv.org/pdf/math/9508217#page=20)

For $r\ge2$, define the linear map $\delta:A\to A\otimes A$ **on the simplex basis** by $\delta(x)=x\otimes x$. It commutes with faces and degeneracies. Let $D$ be its cokernel. The interchange of factors fixes the diagonal pointwise. By Eilenberg–Zilber, $A\otimes A$ has homology only in degree $2r$, so the connecting map identifies $H_{r+1}(ND)$ with $H_r(NA)=\mathbb Z$, with trivial interchange action. In degrees at most $r$ there are no pairs of distinct generators, so $N_iD=0$ there. Imposing $u+\tau u=0$, where $\tau$ exchanges factors, sends $D$ to $\Lambda^2 A$. This quotient commutes with normalization, since normalization here quotients by the degeneracies. In the lowest possible degree $r+1$, homology is a cokernel, so these relations may be imposed after taking homology. The resulting group is $\mathbb Z/2$.

**The three relations for $S^3$.** Take $r=2$, write $12$ for the cut set $\{1,2\}$, and use the ordered bracket basis $a=[12,13],\,b=[12,23],\,c=[13,23]$ in degree three. Each bracket shares one cut. In degree four the normalized brackets are $[12,34], [13,24], [14,23]$, whose cut sets are disjoint. Their respective boundaries are
$$
 b,\qquad -a+b-c,\qquad a-c.
$$
They give $b=0$, $a=c$ and $2a=0$. The sum of the coefficients of $a$ and $c$ modulo two kills all three boundaries and evaluates to one on $a$. In the original group, $[g_{12},g_{13}]$ has all four faces trivial. It gives the nonzero class in $\pi_4(S^3)$, the suspension of the Hopf map. This calculation uses no table of sphere groups.

## One coincident pair on the simplicial circle

Use $r=1$ here. A normalized tensor in degree $n$ uses every cut $1,\ldots,n$. Thus a normalized word of length $n+1$ has one cut twice and every other cut once. Its pair count is exactly one.

**Detection lemma.** Suppose $z$ is a Moore cycle in $\gamma_{n+1}G_n$ whose weight-$(n+1)$ term gives a nonzero class in $H_n(N L^{n+1}A)$, where $L^k A=\gamma_kG/\gamma_{k+1}G$ is the degreewise free Lie power. Then $z$ has trivial image in $Q_1$ and represents a nonzero class in $\pi_n Q_2$.

**Proof.** A length of at least $n+1$ forces a repeated cut in degree $n$, so the element maps to the identity in $Q_1$. If its image bounded in $Q_2$, lift a filling to a Moore chain $y$ of degree $n+1$ in $G$. Such a lift exists since a degreewise surjection of simplicial groups is surjective on Moore chains (one can kill the extra faces of any lift using degeneracies in the kernel).

Every Moore chain of degree $m$ in $F[S^1]$ lies in $\gamma_m$. Indeed, for $k<m$ each length-$k$ Lie bracket omits a cut in degree $m$ and comes from a degeneracy. Hence $N_m L^k A=0$; projecting successively to the lower central quotients gives the assertion. In particular $y\in\gamma_{n+1}$. Its weight-$(n+1)$ term is therefore a Lie chain. The last face of $y$ agrees with $z$ in $Q_2$. In weight $n+1$ this agreement includes **every normalized monomial** in degree $n$, since each has pair count one. Normalization discards the multidegrees omitting a cut, in both the tensor and Lie groups. The Lie chain of $y$ would thus bound the stipulated class, up to the sign of the last face. This is a contradiction. [Wu, Theorem 4.3 and proof of Theorem 6.7](https://arxiv.org/pdf/math/9508217#page=20)

For any prime $p$, set $n=2p-1$. Bartholdi and Mikhailov identify the first Serre class of order $p$ in $\pi_{2p}(S^2)$ with a surviving class of weight $2p$ in degree $2p-1$ and describe its leading Lie representative. Applying the lemma shows that its image in $\pi_{2p-1}Q_2$ still has order $p$. For example $Q_2$ detects the order-five subgroup of $\pi_{10}(S^2)$ while $Q_1$ kills it. This uses their identification of the class; it gives no value for the separate prime-five stem-38 differential. [Bartholdi and Mikhailov, §1.3, after (1.3)](https://arxiv.org/html/1805.10894#S1.SS3) · [Theorem 8.1 and Examples 8.4–8.5](https://arxiv.org/html/1805.10894#S8)

The Hopf map substitutes the commutator of the singleton cuts at $a$ and $b$ for the generator with cut set $\{a,b\}$. Every term of positive degree in its Magnus expansion uses both cuts. Consequently the substitution induces a map on each cut quotient. The experiment checks the simplicial identities for this map through degree 14 and tests the overlap count on products of two substituted generators. This map identifies the [order-five and order-seven shuffles on the three-sphere](prime_shuffle_bockstein.md) using the detection just proved for the two-sphere.

A [weight-four calculation on the 2-sphere](cut_pair_lie_benchmark.md) uses the first thresholds that distinguish triples from double occurrences.

## Reproduction

At prime five the normalized tensors of length ten in degree nine have exactly 45 profiles, one for each choice of the two factors sharing a cut. Each profile has nine distinct occupied fibers and therefore $9!$ orderings. The program counts all 16,329,600 words by these profiles. It does not expand the prime-five Lie representative.

The first script checks the Hopf commutator, all three columns for its suspension, parity, and the faces in the original free group. The second checks the normalized Lie representatives for the Serre classes at two and three. The all-prime conclusion follows from the detection lemma and the cited result.

~~~sh
PYTHONPATH=src python3 experiments/hopf_fiber_quotients.py
PYTHONPATH=src python3 experiments/sphere_tensor_fibers.py
~~~
