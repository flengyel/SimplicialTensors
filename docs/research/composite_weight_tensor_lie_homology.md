# Lie homology at composite weights

At weight six and prime three, the fiber calculation reduces the normalized Lie homology of the simplicial 9-sphere in degrees 19 through 54 to group cohomology with a 120-dimensional coefficient module. This range contains all nine nonzero groups, each of order three, in degrees $21,25,\ldots,53$. The same argument at any weight divisible by $p$ gives an integral comparison starting at chain degree $wr/p+1$. It also turns the known formulas for derived Lie powers into generating series for the cohomology of symmetric groups with Lie coefficients. [Mikhailov, §§4–5 and 10](https://arxiv.org/html/1808.00681)

## The comparison range

Let $A$ be the reduced free simplicial abelian group on the simplicial $r$-sphere $\Delta[r]/\partial\Delta[r]$, where $r\ge1$. Let $L^w$ denote the degree-$w$ part of the free Lie algebra and $N$ the normalized chain functor. Let $\mathrm{Lie}(w)$ be the multilinear component on $w$ formal symbols, with the symmetric group $G=S_w$ acting by renaming the symbols. The coefficient ring $R$ is either $\mathbb Z_{(p)}$ or $\mathbb F_p$. In each case all tensor products in the comparison below are over $R$.

Suppose $p$ divides $w$. Then
$$
H_q\bigl(N(L^w(A)\otimes R)\bigr)
\cong
H^{wr-q}\bigl(S_w;\mathrm{Lie}(w)\otimes_R\mathrm{sgn}^{\,r}\bigr)
$$
for $wr/p+1\le q\le wr$ over $\mathbb Z_{(p)}$, and for $wr/p+2\le q\le wr$ over $\mathbb F_p$. Here $\mathrm{sgn}$ is the one-dimensional sign representation. The [prime-weight argument](prime_weight_tensor_lie_homology.md) uses the same comparison with $w=p$.

Write $T_q=N_q(A^{\otimes w}\otimes R)$ and $D_q=\mathrm{Lie}(w)\otimes_R T_q$. In normalized degree $q$, a tensor word consists of $w$ cut sets, each of size $r$, whose union has size $q$. The stabilizer $K$ of the tuple permutes copies of each repeated cut set. If all multiplicities are divisible by $p$, there are at most $w/p$ distinct cut sets and the union has size at most $wr/p$.

Suppose instead that a cut set has multiplicity $m$ prime to $p$. Mark one formal label in its block and let $K'$ be the subgroup of $K$ fixing that label. The index $[K:K']$ is $m$. The left-nested brackets beginning with the marked label give a freely permuted basis of $\mathrm{Lie}(w)$ under $K'$. Because the index is a unit, the module is a direct summand of the induction to $K$ of its restriction to $K'$. It is therefore projective over $R[K]$. Indeed the induction surjection splits by averaging the section over representatives for $K/K'$.

Substitution sends the coinvariants for $K$ onto the corresponding component of the Lie power. Before forgetting the mark, substitution for $K'$ is an isomorphism. The marked generator occurs exactly once, and left-nested brackets beginning with it are a basis indexed by orderings of the remaining multiset. Jacobi and antisymmetry give spanning. The unique tensor word in each expansion that begins with the marked generator gives independence. Polarizing the chosen cut generator by replacing it with itself plus a new marked generator and taking terms linear in that mark commutes with the transfer from $K$- to $K'$-coinvariants. Each term in the polarization chooses one occurrence. Projecting back from the transfer multiplies by $m$, so the transfer is injective. This proves that substitution for $K$ is also injective.

Consequently for $q>wr/p$ the substitution
$$
(D_q)_G\longrightarrow N_q(L^w(A)\otimes R)
$$
is an isomorphism and $D_q$ is projective over $R[G]$. The argument applies to each orbit, since the diagonal tensor of $\mathrm{Lie}(w)$ with the orbit permutation module is induced from its stabilizer. The norm from coinvariants to invariants is an isomorphism for projective modules. These identifications commute with the boundary. One can form them before normalization and pass to the quotient, which discards the tuples with a common degenerate position.

The tensor complex $T$ has homology only in degree $wr$ by the shuffle equivalence, with one generator carrying the sign twist $\mathrm{sgn}^{\,r}$. It vanishes above that degree, since the union of $w$ cut sets has at most $wr$ positions. Thus the complex $D$, reindexed downward from $wr$, is an exact augmented sequence resolving $\mathrm{Lie}(w)\otimes_R\mathrm{sgn}^{\,r}$ by cochain terms. The terms for $q>wr/p$ are acyclic for invariants. Taking invariants gives the stated comparison where the incoming, current, and outgoing chain groups are all in that range.

For the integral endpoint, substitution is still onto in all degrees and becomes an isomorphism over $\mathbb Q$, where all multiplicity factorials are units. Its kernel is therefore exactly the torsion of the coinvariants, since the normalized Lie chains are torsion-free. The norm has the same kernel. It therefore induces a natural injection from Lie chains into $D_q^G$ in every integral degree. In degree $q=wr/p+1$ the current and incoming chain maps are isomorphisms and the outgoing one is injective. This suffices to identify the cycles and boundaries. The partially acyclic resolution computes $H^{wr-q}$ because the terms through cochain degree $wr-q$ are acyclic and the next term is used only to test the kernel.

## Cohomology series at prime powers and twice odd prime powers

For a fixed $w,p$ and cohomological degree $e$, choose $r$ of either parity sufficiently large that $q=wr-e$ is in the comparison range. Thus one can apply the known derived Lie-power formulas near their top degree. In the following table $w\ge3$, the coefficients count copies of $\mathbb Z/p$ over $\mathbb Z_{(p)}$, and the series variable $t$ records $e$. The two columns correspond to the trivial and sign twists of the coefficient module $\mathrm{Lie}(w)$.

| Weight and prime | Untwisted series | Sign-twisted series |
| --- | --- | --- |
| $w=2^k$, $p=2$ | $B_k(t)$ | $B_k(t)$ |
| $w=p^k$, $p$ odd | $C_{p,k}(t)$ | $t^{w-1}C_{p,k}(t)$ |
| $w=2p^k$, $p$ odd | $0$ | $C_{p,k}(t)$ |
| Other $(w,p)$ | $0$ | $0$ |

Here
$$
B_k(t)=\frac{t}{(1-t^2)\displaystyle\prod_{j=2}^k(1-t^{2^j-1})},
\qquad
C_{p,k}(t)=
\frac{t\displaystyle\prod_{j=1}^{k-1}(1+t^{2p^j-1})}
{\displaystyle\prod_{j=1}^k(1-t^{2(p^j-1)})}.
$$
These formulas concern integral cohomology localized at $p$. Published group homology formulas with related Lie coefficients use different grading and coefficient conventions. [Mikhailov, Theorems 5.2–5.5 and §10](https://arxiv.org/html/1808.00681#S5) · [Arone and Dwyer, Theorem 1.3](https://www.sas.rochester.edu/mth/sites/doug-ravenel/otherpapers/arone-dwyer.pdf)

For $w=2^k$ and even $r$, an allowable sequence $(i_1,\ldots,i_k)$ has $i_1\le r$, $i_{j+1}\le2i_j$ and $i_k$ odd. The homological degree is $r+\sum_j i_j$. Put $a_1=r-i_1$ and $a_j=2i_{j-1}-i_j$ for $j>1$. The deficit $e$ from the top degree $wr$ is $\sum_{j=1}^k (2^{k-j+1}-1)a_j$. Since $a_k$ is odd, counting these nonnegative deficits gives $B_k$. At fixed $e$, all the reconstructed indices are positive for sufficiently large $r$. For odd $r$, the decomposition in Mikhailov §10 gives the series $t^{2^k-1}B_k+B_{k-1}=B_k$.

For $w=p^k$ with $p$ odd, take $r=2n$ and let $\epsilon_j$ be 1 for a lambda letter and 0 for a mu letter. The last letter is lambda. Put $a_1=n-i_1$ and $a_{j+1}=pi_j-i_{j+1}-\epsilon_j$. From the degree $2n+2(p-1)\sum_j i_j-\sum_j\epsilon_j$ one obtains
$$
e=\sum_{j=1}^k2(p^{k-j+1}-1)a_j
  +\sum_{j=1}^k(2p^{k-j}-1)\epsilon_j.
$$
The final $\epsilon_k=1$ supplies the numerator $t$. The other letters and the nonnegative $a_j$ give $C_{p,k}$. Choosing large $n$ again removes the positivity restrictions for each fixed $e$. Suspension for odd weights raises homological degree by one as the input sphere dimension rises by one. The top degree rises by $w$, giving the factor $t^{w-1}$ for the sign twist. For $w=2p^k$ and odd $r$, Kan's decomposition identifies the homology with that of weight $p^k$ on input dimension $2r$. Their top degrees coincide, so the series is $C_{p,k}$. The remaining entries use the vanishing in Theorem 5.5 and the odd-dimensional decomposition in §10. When $p$ does not divide $w$, the Dynkin idempotent makes the coefficient module projective and the positive cohomology vanishes. The untwisted and sign-twisted rational invariant subspaces vanish for $w\ge3$. Symmetrizing a left-nested bracket gives zero by the transposition of its first two letters. Antisymmetrizing over the first three gives twice the Jacobi sum, which is zero.

In particular, for $w=6$, $p=3$, $r=9$, the coefficient module has dimension $(6-1)!=120$ and the comparison starts at $q=19$. Since $C_{3,1}=t/(1-t^4)$, the integral groups are $\mathbb Z/3$ at $q=21,25,\ldots,53$, with zero in the other degrees of the comparison range. The first nonzero group in the same family for $r=1$ is $H_5$. The [direct boundary computation](../experiments/sphere_tensor_fibers.md) already detects it using the uncompressed Lie complex.

## What happens to the four weight-five classes

The [weight-five calculation](prime_weight_tensor_lie_homology.md) gives $\mathbb Z/5$ at Curtis bidegrees $(5,q)$ with $q=16,24,32,40$ for $S^{10}$. The bidegree $(w,q)$ contributes to homotopy degree $q+1$. The differential out of a term raises weight and lowers $q$ by one. The term at $q=16$ survives. At prime five, weights one and two lie in degrees 9 and 18, respectively. Weight five starts at degree 16, weight ten starts at 25, and the weights at least 25 start at degree 23 or above by the allowable-word formulas. Thus there is no lower-weight term in degree 17 that can hit $(5,16)$, no higher-weight term in degree 15 that it can hit, and no other term in degree 16. The abutment in degree 17 is $\mathbb Z/5$, in agreement with the stable 7-stem. [Mikhailov, §§4–5, §10 and equation (14.3)](https://arxiv.org/html/1808.00681#S14.E3) · [Isaksen, Wang and Xu, Table 1.1](https://arxiv.org/html/2001.04511)

The three higher terms support a differential to weight 25. On $S^9$, the first differential of the five-accelerated Curtis sequence is the lambda-algebra differential. It goes from weight five to weight 25, or raises the original filtration index by 20. The four classes in weight five are $\lambda_1,\lambda_2,\lambda_3,\lambda_4$ there. The formula gives
$$
\begin{aligned}
d\lambda_1&=0,\\
d\lambda_2&=3\lambda_1\lambda_1,\\
d\lambda_3&=2\lambda_2\lambda_1+2\lambda_1\lambda_2,\\
d\lambda_4&=\lambda_3\lambda_1+4\lambda_2\lambda_2+\lambda_1\lambda_3.
\end{aligned}
$$
Every monomial shown is admissible and lies within the bound on the first index. To transport these differentials to $S^{10}$, send each free generator of Milnor’s simplicial group to its inverse. This defines a filtered simplicial automorphism that acts by $(-1)^w$ on weight $w$ of the first page, since it acts by $-1$ on the abelianization. The action on each weight of every later page has the same sign. The differential commutes with this action, so at an odd prime a differential between weights of opposite parity is zero. Suspension from $S^9$ to $S^{10}$ is an isomorphism on the first page in odd weights by Kan’s theorem and commutes with the differentials. Inducting on pages gives an isomorphism in odd weights throughout. Thus the three displayed nonzero differentials also kill the terms at $q=24,32,40$ on $S^{10}$. [Ivanov, Mikhailov and Wu, §2](https://arxiv.org/html/1506.00952#S2) · [Suspension and the lambda-algebra formula](https://arxiv.org/html/1503.08314v3#S3.SS2) · [Mikhailov, Theorem 5.2](https://arxiv.org/html/1808.00681#S5)

For the odd sphere $S^{2n+1}$ at an odd prime $p$, the same first differential on weight $p$ has kernel with basis $\lambda_k$ for $p$-powers $k\le n$, including $k=1$. The coefficient on $\lambda_{k-j}\lambda_j$ is
$$
(-1)^{j+1}\binom{(p-1)(k-j)-1}{j},
\qquad
1\le j\le k-\left\lceil(k+1)/p\right\rceil.
$$
The monomials are admissible, and products from distinct $k$ have distinct total indices. Write $k=p^a m$ with $p\nmid m$. If $m>1$, the allowable choice $j=p^a$ gives a nonzero coefficient by Lucas’s theorem. The $a$-th base-$p$ digit of the upper argument is the nonzero residue of $-m$, whereas the $a$-th digit of $j$ is 1. If $k=p^a$, take any allowable $j=p^b u$, where $b<a$ and $p\nmid u$. The $b$-th digit of the upper argument is $(u-1)\bmod p$, smaller than the $b$-th digit $u\bmod p$ of $j$. Every coefficient then vanishes. Any survivors in weight $p$ must still be checked against the later differentials.

## Stem 38 and the order-25 extension

In the accelerated sequence for the $5$-primary homotopy of $S^9$, write $s$ for the stem relative to the sphere dimension. An admissible word of length $k$ ending in lambda has weight $5^k$ and stem $s=8\sum_j i_j-\#\{\text{lambda letters}\}$. A page-$a$ differential sends $(s,k)$ to $(s-1,k+a)$. At $s=37,38,39$, exact elimination gives the following dimensions over $\mathbb F_5$ on the second page.

| Stem | Length 1 | Length 2 | Length 3 | Length 4 | Length 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 37 | 0 | 0 | 0 | 0 | 0 |
| 38 | 0 | 1 | 1 | 1 | 1 |
| 39 | 0 | 1 | 1 | 1 | 1 |

The stem-38 terms in lengths 2 and 3 survive. Every later outgoing differential would land in stem 37, and every later incoming differential would start at length at most 1 in stem 39. In ordinary weights these permanent terms are at 25 and 125. The parity argument carries both to $S^{10}$, with the stem unchanged. [Integral accelerated sequence](https://arxiv.org/html/1506.00952#S2) · [Lambda-algebra relations and differential](https://arxiv.org/html/1503.08314v3#S3.SS3)

The weight-25 term has a short representative,
$$
\lambda_1\lambda_4+2\lambda_2\lambda_3+2\lambda_3\lambda_2+\lambda_4\lambda_1.
$$
More generally, for an odd prime $p$ and $n\ge p-1$, the weight-$p^2$ term on the second page for $S^{2n+1}$ in stem $2p(p-1)-2$ is generated by the cycle
$$
\sum_{i=1}^{p-1}\frac{\binom{p}{i}}{p}\lambda_i\lambda_{p-i}
$$
with coefficients reduced modulo $p$. Every pair or triple of positive indices summing to $p$ is admissible. For $1\le j<k\le p-1$, the coefficient in $d\lambda_k$ reduces to $-\binom{k}{j}$. A triple with indices $x,y,z$ receives two contributions, which cancel by
$$
\binom{p}{x+y}\binom{x+y}{y}=\binom{p}{x}\binom{p-x}{z}.
$$
Taking $y=1$ shows that the coefficient of $\lambda_1\lambda_{p-1}$ determines all other coefficients of any cycle. The only possible incoming first differential would start at $\lambda_p$, which is either absent or has zero first differential.

Toda’s relative homotopy calculation for $(\Omega^2 S^{11},S^9)$ gives a group of order five in degree 48 and zero in degree 47 after localization at five. The absolute group $\pi_{49}(S^{11})_{(5)}$ is the first stable $\beta$-group, of order five. The exact sequence bounds the order of $\pi_{47}(S^9)_{(5)}$ by 25, and Toda’s unstable class has order 25. Thus the two permanent factors exhaust the group. In particular the accelerated second differential must kill the terms in lengths 4 and 5. The length-4 term can only be hit from stem 39 in length 2 via $d^2$. The length-2 source is then exhausted, so the length-5 term must be hit from length 3, also via $d^2$. [Toda, §2.1](https://math.mit.edu/~hrm/manuscripts/toda-unstable-3-primary.pdf#page=12) · [Toda, §3.4](https://math.mit.edu/~hrm/manuscripts/toda-unstable-3-primary.pdf#page=37)

At five, Serre’s splitting identifies $\pi_{48}(S^{10})$ with the sum of $\pi_{47}(S^9)$ and $\pi_{48}(S^{19})$, localized at five. The second summand is zero by the odd-primary stable range and the vanishing of the $5$-primary stable 29-stem. The factors at weights 25 and 125 therefore give the two filtration quotients of the cyclic group $\mathbb Z/25$ for both spheres. The lambda matrices detect the factors, while Toda’s representative determines the extension. [Serre, Proposition 5, Corollary 2](https://www.college-de-france.fr/sites/default/files/media/document/2023-11/Jean-Pierre%20Serre_Groupes%20d%27homotopie%20et%20classes%20de%20groupes%20ab%C3%A9liens.pdf#page=26) · [Toda’s stable range](https://math.mit.edu/~hrm/manuscripts/toda-unstable-3-primary.pdf#page=12) · [Stable stems, Table 1.1](https://arxiv.org/html/2001.04511)

### The differentials from stable Adams

The two accelerated differentials can also be computed by comparison, independently of the order of $\pi_{47}(S^9)_{(5)}$. The map from the integral filtration to the restricted mod-five filtration induces the inclusion $\Lambda\lambda(4)\subseteq\Lambda(4)$ on the first page. Stabilization gives the inclusion into the full lambda algebra $\Lambda$. From the second page on, the stabilized restricted sequence is the classical Adams spectral sequence. [Ivanov, Mikhailov and Wu, Example 3.4](https://arxiv.org/html/1503.08314v3#S3.SS2) · [Equation (22)](https://arxiv.org/pdf/1503.08314#page=13) · [Harper and Miller, p. 319](https://www.sas.rochester.edu/mth/sites/doug-ravenel/otherpapers/harper-miller.pdf#page=1) · [Bousfield et al., §8](https://www.sas.rochester.edu/mth/sites/doug-ravenel/otherpapers/6A.pdf#page=12)

In $\Lambda$ put $a=\mu_0$, $H=\lambda_5$, and let $B$ be the length-two binomial cycle displayed above. Left multiplication and reduction to admissible form give the following classes of $\Lambda\lambda(4)$. The products are formed in $\Lambda$, where $a$ and $H$ are available before reduction. Each resulting vector is a cycle and increases the rank of the incoming boundary matrix by one, both in $\Lambda\lambda(4)$ and in $\Lambda$.

| Class | Stem | Weight | Integral dimension and ranks | Stable dimension and ranks |
| --- | ---: | ---: | --- | --- |
| $[aH]$ | 39 | 25 | $(4,0,3)$ | $(9,1,7)$ |
| $[a^2H]$ | 39 | 125 | $(6,0,5)$ | $(27,5,21)$ |
| $[a^2B]$ | 38 | 625 | $(12,5,6)$ | $(46,21,24)$ |
| $[a^3B]$ | 38 | 3,125 | $(4,3,0)$ | $(56,31,24)$ |

The triples give the dimension of the first-page chain group and the ranks of its incoming and outgoing first differentials. The stable matrices include monomials ending in $\mu$ and those with a $\mu_0$ suffix. Through stem 40, the first-index bound 5 already contains the full stable basis, since a first index of 6 has stem at least 47. Each of the four inclusions therefore induces an isomorphism between one-dimensional second-page terms.

Under the stable identification, $[a]$, $[H]$, and $[B]$ are respectively $a_0$, $h_1$, and $b_0$, up to units. The two Adams formulas are $d_2(a_0h_1)=a_0^2 b_0$ and $d_2(a_0^2h_1)=a_0^3 b_0$. In the filtered Brown–Peterson cobar complex, the reduced coproduct of $5^j t_1^5$ is
$$
5^{j+1}\sum_{i=1}^{4}\frac{\binom{5}{i}}5\,[t_1^i\mid t_1^{5-i}]
$$
for $j=1,2$, since $t_1$ is primitive. The integer coefficients after dividing by $5^{j+1}$ are $(1,2,2,1)$. The secondary Adams comparison takes these cobar differentials to the stated stable formulas. Naturality and injectivity on the two targets give, in the displayed lambda coordinates,
$$
 d^2[aH]=u[a^2B],\qquad d^2[a^2H]=u[a^3B]
 \qquad (u\in\mathbb F_5^\times).
$$
The same unit occurs in both because the stable class identifications preserve the products. Rescaling $B$ makes it one. The weight-125 survivor $[aB]$ also maps nontrivially on the stable second page. Its stable image dies by $d_2(h_1)=a_0b_0$, whose source is absent on $S^9$. [Wang, Wang and Zhang, Theorem 1.1 and §5](https://nyjm.albany.edu/j/2023/29-27p.pdf#page=18)

### Ordered fibers of the graded sources

In the two source terms every admissible word has a prefix of $\mu$ letters and a terminal $\lambda$. Their total index is five. There are four such words of length two and six of length three. The graded representatives can be evaluated by split and merge counts without expanding their whole support.

For a positive even integer $r$ form an integral Lie chain $Q_r$ in degree $5r$. For each partition of $\{1,\ldots,5r\}$ into five $r$-element cut sets, sort the sets lexicographically. Use the sign of the permutation obtained by concatenating these sorted sets. Multiply that sign by the sum of the left-nested brackets beginning with the least set, over the $4!$ orders of the other sets. In its tensor expansion the coefficient of a word with the least set at position $j+1$ acquires the factor $(-1)^j\binom{4}{j}$. Modulo five this factor is one for every position. At an interior face, a surviving word has one shared cut. Its two possible pre-splits have opposite shuffle signs, so every face of $Q_r\bmod 5$ vanishes. The endpoint faces each delete the top label from at least one factor. The class of $Q_{2i}\bmod 5$ gives a $\mu_i$ generator, and the normalized chain $\partial Q_{2i}/5$ gives a $\lambda_i$ generator by the Bockstein. Both are up to units in the standard lambda normalization. [Bousfield et al., Proposition 5.4′](https://www.sas.rochester.edu/mth/sites/doug-ravenel/otherpapers/6A.pdf#page=11) · [Mikhailov, Theorem 5.4](https://arxiv.org/html/1808.00681#S5.SS2)

A suspension adds the same terminal interval of cuts to all factors. In a composite of length $k$, split a proposed tensor word into five consecutive blocks of length $5^{k-1}$. Each prefix is a composite of all-face $\mu$ cycles. Its normalized terms cover all cuts in their degree: before suspension they contain disjoint shuffle partitions, and each substitution replaces an outer cut set by terms that cover that entire set. Consequently the union of the cuts in each block recovers the corresponding outer generator. Re-index the block in that union and apply the same rule recursively. A degenerate term in the terminal $\lambda$ correction omits a cut globally and remains degenerate after substitution. This makes the normalized $\partial Q/5$ computation usable at the outer step.

The experiment constructs one marked word in degree 47 for each graded source basis symbol. The coefficient matrices of the chosen representatives are the identity, of sizes four and six at weights 25 and 125. These probes select coefficients of fixed graded representatives. Computing a free-group boundary still requires calibrating the scales and lifting the source classes in degree 47 through the relevant nilpotent quotients. For the two $d^2$ arrows, the degree-46 last faces must reach weights 625 and 3,125 respectively. The stable comparison computes their page classes through a filtered cobar calculation. The [direct lifting trial](curtis_moore_lifts_at_five.md) computes the naive weight-25 obstruction and constructs integral leading cycles.

## Exact checks

Run from the repository root with Python 3.10 or later.

```sh
python3 experiments/tensor_lie_comparisons.py
python3 experiments/curtis_lambda_at_five.py
PYTHONPATH=src python3 experiments/curtis_stem38_source_fibers.py
```

The program checks first cohomology directly for both twists at $(w,p)=(4,2),(5,5),(6,2),(6,3)$. For a torsion-free coefficient lattice $M$ and generators $g$ of a finite group, $H^1(G;M)$ is the torsion of the cokernel of the stacked matrices $g-1$. Indeed rational cohomology vanishes in positive degrees by averaging, and the sequence $M\to M\otimes\mathbb Q\to (M\otimes\mathbb Q)/M$ identifies $H^1$ with the classes of rational vectors having integral images under all $g-1$, modulo integral vectors and rational invariants. This is the saturated image of the stacked matrix modulo its integral image. The group order $w!$ annihilates positive cohomology by transfer. The calculation uses elementary row elimination modulo a power of $p$ one digit beyond the resulting bound on the Smith valuations. The second program checks the four displayed lambda differentials and the kernel criterion up to index 256 at primes 3, 5, 7 and 11. It also computes the first-differential matrices at five for $S^9$ and $S^{11}$ through stem 40, checks their admissibility and that the differential squares to zero, and verifies the weight-25 cycle.

The lambda calculation also checks all four source and target products in both the integral and stable complexes. The ordered-fiber program checks the two identity coefficient matrices by evaluating one word at a time.
