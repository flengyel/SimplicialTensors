# Detecting 2-primary sphere classes in the tensor cut filtration

Let $G=F[S^r]$ be Milnor's free simplicial group, so that $\pi_qG=\pi_{q+1}(S^{r+1})$. A letter of a degree-$q$ Magnus word is an $r$-element subset of $\{1,\ldots,q\}$. If $m_j$ letters contain $j$, the pair count of the word is $\nu=\sum_j\binom{m_j}{2}$. The quotient $Q_t=G/G^t$ retains coefficients with $\nu<t$. We determine the first quotient detecting $\eta_3\eta_4\in\pi_5(S^3)$ and bound the first quotient detecting $\eta_3\eta_4\eta_5\in\pi_6(S^3)$. Here $\eta_n:S^{n+1}\to S^n$ is the suspended Hopf map, and juxtaposition denotes composition, with the rightmost map applied first. [Definition of the filtration](sphere_fiber_filtration.md)

## Two tests on the three-sphere

In $F[S^2]$ write $a=g_{12}, b=g_{13}, c=g_{14}, d=g_{15}$. Let $u=[[a,b],[a,c]]$ in degree four and $v=[u,[[a,b],[a,d]]]$ in degree five, using $[x,y]=x^{-1}y^{-1}xy$. These Moore cycles represent $\eta_3\eta_4$ and $\eta_3\eta_4\eta_5$.

Indeed, the commutator of the generators with cut sets $\{1,\ldots,r\}$ and $\{1,\ldots,r-1,r+1\}$ represents $\eta_{r+1}$ for $r\ge2$. Its faces are trivial. In the quadratic calculation of the Hopf group, lift its exterior product to the ordered product in $A\otimes A$, where $A$ is the abelianization of $G$. Only the face merging positions $r,r+1$ survives. It gives the diagonal tensor of the fundamental simplex, so the connecting map evaluates to $\pm1$ before reduction modulo two. The commutator therefore gives the generator. The corresponding simplicial map $F[S^{r+1}]\to F[S^r]$ sends each generator to the same commutator on its actual cut positions. Applying these maps successively gives $u$ and $v$. [Quadratic calculation and connecting map](hopf_fiber_quotients.md#the-hopf-map-and-its-suspensions)

| Sphere class | Weight of first term | Cut multiplicities of first term | Pair count | First detecting quotient |
|---|---:|---|---:|---|
| $\eta_3\eta_4$ | 4 | $(4,2,1,1)$ | 7 | $Q_8$ |
| $\eta_3\eta_4\eta_5$ | 8 | $(8,4,2,1,1)$ | 35 | Between $Q_{36}$ and $Q_{39}$ inclusive |

The leading tensor polynomials of $u$ and $v$ are the indicated commutators in the free associative algebra, with eight and 128 nonzero ordered terms respectively. Every letter contains cut 1. Thus all higher-weight terms have pair count at least $\binom52=10$ for $u$, and at least $\binom92=36$ for $v$. The actual group words vanish in $Q_7$ and $Q_{35}$ respectively. Their sphere classes are nonzero. For $u$ this also follows from the nonzero stable square $\eta^2$. For $v$, stabilization gives $\eta^3=4\nu_{\mathrm H}\ne0$ at two, where $\nu_{\mathrm H}$ is the stable quaternionic Hopf class. The two-local sphere group $\pi_6(S^3)_{(2)}$ is cyclic of order four, and $v$ represents its element of order two because $\eta_5$ has order two. [Toda, *Composition methods in homotopy groups of spheres*](https://www.jstor.org/stable/j.ctt1bgzb5t) · [Mosher and Tangora, Proposition 5, p. 179, on the stable composition $\eta^3$](https://webhomes.maths.ed.ac.uk/~v1ranick/papers/moshtang.pdf#page=189)

For an independent check of the first leading Lie cycle, the quartic normalized boundary into degree four has 243 rows and 1,080 columns. Its rank modulo two is 224. Adjoining the leading cycle of $u$ raises the rank to 225.

## An upper bound for first detection

Write $\gamma_wG$ for the degreewise lower central subgroups. Their successive quotients are the Lie powers $L^w A$. In the even dimensions $r=2,6$, the 2-local homology of normalized Lie chains above weight one occurs only at powers $2^k$, in degrees at least $r+k$. Thus $\pi_q(\gamma_{W+1}G)_{(2)}=0$ when $q=r+s$ and $W=2^s$. Indeed each successive quotient in this tail has zero degree-$q$ homotopy, and the connectivity of $\gamma_jG$ tends to infinity. [Mikhailov, Theorems 5.3–5.5](https://arxiv.org/pdf/1808.00681#page=11) · [Curtis, Theorem 7.2](https://math.mit.edu/~hrm/palestine/curtis-simplicial-homotopy.pdf#page=59)

To bound the pair count of a normalized word of weight $W$, distribute its $rW$ incidences over $q$ nonempty positions. Each position holds at most $W$. The maximum is obtained by filling one position to capacity before adding surplus to the next. Such occupancies are realized by assigning the incidences at successive positions cyclically to the $W$ letters. No position occurs twice in a letter, and each letter receives $r$ incidences. Every word of smaller weight can be extended to weight $W$ without lowering its count. Let $M$ denote the maximum at weight $W$. A Moore cycle of $G^{M+1}$ in degree $q$ belongs to $\gamma_{W+1}G$. To prove this, examine each successive leading Lie term for weights through $W$. Its projection modulo degeneracies vanishes because every surviving word would have to occupy all $q$ positions and have count greater than $M$. Normalization identifies Moore chains with chains modulo degeneracies, so the entire leading term vanishes at that weight. Now the exact sequence for $G^{M+1}\to G\to Q_{M+1}$ shows that $\pi_qG_{(2)}\to\pi_q(Q_{M+1})_{(2)}$ is injective.

For $(r,q,W)=(2,4,4)$ the maximum is 7. For $(2,5,8)$ it is 38, attained at multiplicities $(8,5,1,1,1)$. This proves the last column of the table. The [four-coordinate calculation](cut_pair_lie_benchmark.md#passage-to-the-sphere) detects an image of order two already in $Q_4$. Since $v$ vanishes in $Q_{35}$, the image of the entire 2-primary part of $\pi_6(S^3)$ has order exactly two in every $Q_t$ for $4\le t\le35$. It has order four for all $t\ge39$. The classical group structure enters in identifying this element as the double of a generator. The quartic boundary calculation alone gives only the first order-two image.

For another instance, take $(r,q,W)=(6,9,8)$. The maximizing profile $(8,8,8,8,8,5,1,1,1)$ gives $M=150$. Thus $Q_{151}$ detects the entire order-eight subgroup of $\pi_{10}(S^7)$. Its order comes from the stable 3-stem.

## Stems 33 and 34

For the five groups previously computed with Adams and EHP, the following cut bounds describe where detection can begin. The second column gives the Adams and EHP results for comparison. Write $C_j$ for the cyclic group of order $j$. [Chart computations and extensions](../research/unstable_sphere_groups_at_two.md)

| 2-local sphere group | Adams and EHP result | Weight below which a representative can be made zero | Image zero through |
|---|---:|---:|---|
| $\pi_{43}(S^{10})_{(2)}$ | $C_4\oplus C_2^3$ | 8 | $Q_{30}$ |
| $\pi_{44}(S^{10})_{(2)}$ | $C_8\oplus C_2^3$ | 8 | $Q_{29}$ |
| $\pi_{44}(S^{11})_{(2)}$ | $C_8\oplus C_2^4$ | 8 | $Q_{37}$ |
| $\pi_{48}(S^{15})_{(2)}$ | $C_8\oplus C_4\oplus C_2^4$ | 4 | $Q_9$ |
| $\pi_{49}(S^{16})_{(2)}$ | Order $2^{13}$ | 4 | $Q_{12}$ |

Write $r=n-1$ for the simplicial sphere dimension and $q=r+s$ in stem $s$. For $r=9,10$ in the first three rows, four letters cannot cover $q$ positions. The normalized chains in weights one through four therefore vanish in degree $q$. The 2-local homology groups of weights five, six and seven also vanish. In even sphere dimension this follows from the Lie-power calculation. For $r=9$, Kan's suspension formula expresses the odd weights in terms of $r=8$, and weight six in terms of weight six on $S^8$ and weight three on $S^{18}$. Neither contributes at two. The homotopy exact sequences of the lower central quotients now put every 2-local sphere class in the image from $\gamma_8G$. The last two rows require only the absence of normalized chains in weights through three. Any degree-$q$ word of weight at least $w$ satisfies $\nu\ge rw-q$, by summing $\binom{m_j}{2}\ge m_j-1$. This gives the fourth column. [Mikhailov, Theorems 5.2–5.5](https://arxiv.org/pdf/1808.00681#page=10)

For the fourth row, $Q_{15}$ can detect at most one order-two factor. In quartic weight and degree 47 on $S^{14}$ the two allowable pairs are $(12,21)$ and $(14,19)$. Double suspension from $S^{12}$ in degree 45 sends the class $(12,21)$ onto the class with the same indices. Every weight-four Moore tensor before suspension has count at least $48-45=3$. The two common cuts add $2\binom42=12$, so this image vanishes in $Q_{15}$. Terms in weights five and higher vanish in $Q_{15}$ through degree 48 because $5\cdot14-48=22$. Hence the map on homotopy from $\gamma_4G$ factors through quartic Lie homology in these degrees, and the remaining class $(14,19)$ bounds the image order by two. Its survival there is open. [Common cuts under suspension](suspended_cubic_obstruction.md#prepending-a-common-cut) · [Mikhailov, Corollary 5.1 and Proposition 5.1](https://arxiv.org/pdf/1808.00681#page=9)

## The order-four summand in Baer’s 33-stem example

Let $H=\pi_{43}(S^{10})_{(2)}$ and $G=F[S^9]$, so that $H=\pi_{42}(G)_{(2)}$. Baer’s Table 2 allows orders 16 and 32. The [extension calculation](../research/unstable_sphere_groups_at_two.md#doubling-in-the-33-stem-of-the-10--and-11-spheres) gives $H\cong C_4\oplus C_2^3$. A generator $x$ of the order-four summand can be chosen in Adams filtration six. Its double $2x$ is the unique nonzero double in $H$ and has Adams filtration exactly seven. Define $D$ to be the least $t$ for which $2x$ has nonzero image in $\pi_{42}Q_t$. [Baer, §§2 and 4.5](https://arxiv.org/html/2609.23984v1#S4.SS5)

**A lower bound from the integral Lie powers.** The weight bound above gives a lift of $x$ to $\pi_{42}(\gamma_8G)_{(2)}$. Kan’s suspension formula identifies $\pi_{42}(L^8 A_9)$ with the direct sum of the degree-41 group of $L^8 A_8$ and the degree-42 group of $L^4 A_{18}$, where $A_r$ is the abelianization of $F[S^r]$. Both groups have exponent two. Doubling the lift therefore gives a class that lifts to $\gamma_9G$. In every weight $w>2$ between successive powers of two, $\pi_{42}(L^w A_9)_{(2)}=0$. Indeed, in odd weight Kan’s formula reduces the calculation to $A_8$. In even weight it gives summands of weights $w$ and $w/2$ on $A_8$ and $A_{18}$ respectively. For either even-dimensional sphere, only powers of two contribute at two in weights above one. Thus $2x$ lifts through weights 9 to 15 to $\gamma_{16}G$. [Mikhailov, Theorems 5.2–5.5](https://arxiv.org/html/1808.00681#S5)

A word of weight 16 in degree 42 has $9\cdot16=144$ cut incidences. Its smallest pair count occurs when 24 positions have three incidences and 18 positions have four. The count is $24\binom32+18\binom42=180$. Greater weights have at least as many pairs. It follows that $2x$ vanishes through $Q_{180}$.

**Testing weight 16.** The bound improves by choosing representatives in $\pi_{42}L^{16}A_9$. Kan’s formula gives two summands. In the first, suspension prepends a common cut to a weight-16 word from $A_8$ in degree 41. The original 128 incidences give at least 138 pairs, and the common cut adds $\binom{16}{2}=120$. In the second, one substitutes the integral generator $\alpha_9\in\pi_{18}L^2 A_9$ into a degree-42 class of $L^8 A_{18}$. Every tensor term of $\alpha_9$ partitions the 18 positions between two complementary sets of nine. Substitution therefore preserves the number of letters at every cut position and hence the pair count. [Kan’s splitting and suspension](https://arxiv.org/html/1808.00681#S5) · [Common cuts under suspension](suspended_cubic_obstruction.md#prepending-a-common-cut)

To choose representatives in the second summand, take the integral Bockstein from degree 43 of $L^8 A_{18}\otimes\mathbb F_2$. It surjects onto the degree-42 integral group because that group has exponent two. The mod-two basis consists of triples of positive indices satisfying
$$
i+j+k=25,\qquad i\le18,\qquad j\le2i,\qquad k\le2j.
$$
An odd final index $k$ gives a reduction of an integral class and hence Bockstein zero. For even $k$, form the triple by composing the mod-two quadratic generators in indices $i,j,k$ with the suspensions prescribed in Proposition 5.1. [Mikhailov, Theorem 5.3 and Proposition 5.1](https://arxiv.org/html/1808.00681#S5.SS1)

The quadratic generator in index $h$ has a mod-two tensor term for each ordered partition of $2h$ cuts into two sets of size $h$. Interior faces cancel in pairs by exchanging the two positions being merged. The two end faces vanish, and there are no normalized chains in degree $2h+1$. This nonzero top cycle represents the generator. It lifts termwise to an integral sum of brackets by choosing an orientation for each unordered partition. For odd $h$ the signed shuffle itself is an integral Lie cycle, giving the representative of $\alpha_9$ used above.

Splitting a cut set between two complementary subsets preserves its occupancies, whereas prepending a common cut to $w$ letters adds $\binom{w}{2}$ pairs. Starting with the outermost quadratic word and making the successive substitutions gives every tensor term of the lifted triple the same count
$$
\binom82(18-i)+\binom42(2i-j)+\binom22(2j-k).
$$
The least count among the 51 even-ending triples is 194, attained only at $(18,5,2)$. The next count is 200 at $(18,3,4)$. Every word covers all 43 positions. A surviving face merges adjacent disjoint sets of letters with positive occupancies $u,v$, adding $uv\ge1$ pairs. The Bockstein takes the integral boundary and divides its coefficients by two. Passing to Moore chains preserves the lower bound since faces and degeneracies never decrease the count of a surviving word.

Thus every weight-16 class has a Moore representative supported at counts at least 195. For a group representative of $2x$, one can change its leading term to that representative by lifting the intervening Lie boundary along $\gamma_{16}G\to L^{16}A_9$ and multiplying by its group boundary. All terms of weight at least 17 have at least 207 pairs in degree 42. This proves that $2x$ vanishes through $Q_{195}$. At $Q_{196}$ only the Bockstein indexed by $(18,5,2)$ could contribute. Whether it represents the double there remains open.

The candidate has an integral coefficient of $-1$ at count 195. A Lie boundary has coefficient $+1$ at the same word, so this coordinate alone cannot detect the class in homology. [Construction and signed coefficient calculation](baer_double_cut_probe.md)

**An upper bound using the Adams class.** Write $\Gamma_jG$ for the mod-two restricted lower central subgroup. In the Bousfield–Curtis construction the Adams filtration $F^sH$ is the image from $\Gamma_{2^s}G$ at two. In particular $2x\notin F^8H$, the image from $\Gamma_{256}G$. The ordinary subgroup $\gamma_{256}G$ lies in $\Gamma_{256}G$. [Bousfield and Curtis, §2](https://math.mit.edu/~hrm/palestine/bousfield-curtis-spectral-sequence.pdf#page=2) · [Pavutnitskiy and Wu on the free simplicial group of a suspension](https://arxiv.org/pdf/1703.03960#page=12)

The largest pair count of a normalized word of weight 128 in degree 42 is $8\binom{128}{2}+\binom{95}{2}=69{,}489$. Eight positions are full, one contains 95 incidences, and the other 33 contain one each. By the Moore-cycle argument above, a class in the kernel at $Q_{69{,}490}$ comes from $\gamma_{129}G$. The 2-local Lie homotopy groups in weights 129 through 255 vanish in degree 42 by the same suspension formula. Every such kernel class therefore lifts to $\gamma_{256}G$ and lies in $F^8H$. This excludes $2x$ from the kernel and gives
$$
196\ \leq\ D\ \leq\ 69{,}490.
$$
In particular the image of $x$ at the upper cutoff has order four. The upper bound uses the earlier Adams computation. Detecting $2x$ directly would require a cycle for it and a proof that its image is a nonboundary in a cut quotient. A cut-only determination of the whole group would also have to recover its order and the rank of its doubling map.

## Recovering the sphere group as an image

There is a finite cut-quotient calculation that would recover the full group for each of the five groups above. Two cutoffs suffice because passing from the larger to the smaller removes classes contributed by truncation. The size of the sufficient cutoffs explains why the Adams calculation is more practical for these examples.

Write $q=r+s$, take $W=2^s$, and let $a$ be one greater than the largest pair count of a normalized word of weight $W$ in degree $q$. By Curtis's connectivity theorem, $\gamma_{W+1}G$ has zero homotopy in degrees through $q$. The Moore-cycle argument above makes $\pi_qG\to\pi_qQ_a$ injective. Choose $m>W$ so large that even the most evenly distributed $rm$ incidences in $q+1$ positions have count at least $a$. In degrees through $q+1$ every word of weight at least $m$ then disappears in $Q_a$. Set $b=1+r\binom{m-1}{2}$. A word of weight less than $m$ has count less than $b$, since any two letters share at most $r$ positions. The Magnus criterion for free groups therefore gives $G^b\subseteq\gamma_mG$ in every degree.

Through degree $q+1$ the comparison $Q_b\to Q_a$ factors through $G/\gamma_mG$. The map $\pi_qG\to\pi_q(G/\gamma_mG)$ is an isomorphism by the same connectivity theorem. Consequently
$$
\mathrm{im}\bigl(\pi_qQ_b\longrightarrow\pi_qQ_a\bigr)
  \cong\pi_{q+1}(S^{r+1}).
$$
This holds integrally and hence at the prime two. For $\pi_6(S^3)$ one can take $a=39$, $m=13$, $b=133$. For $\pi_{43}(S^{10})$ the same sufficient bound gives $a=332{,}041{,}393{,}004{,}649{,}382{,}450$. The script computes the cutoffs by integer arithmetic. Determining the cyclic summands from this formula would require computing the image on homotopy. [Curtis, Theorem 7.2](https://math.mit.edu/~hrm/palestine/curtis-simplicial-homotopy.pdf#page=59) · [Comparison of the cut and Magnus filtrations](sphere_fiber_filtration.md#the-filtration-before-choosing-a-word-length)

Run the checks from the repository root.

~~~sh
PYTHONPATH=src python3 experiments/two_primary_cut_bounds.py
PYTHONPATH=src python3 experiments/baer_double_cut_probe.py
~~~
