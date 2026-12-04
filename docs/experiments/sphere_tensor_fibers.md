# Tensor fibers and torsion in Lie powers

The tensor basis associated with the simplicial model of $S^{10}$ has more than $10^{31}$ normalized words of weight five in degree 42. Their 325 fiber profiles give exact counts and signed coefficients for selected faces. At prime five, a separate reduction computes homology in a range containing degree 42 using a 24-dimensional module. This recovers known Lie-power homology. The [unstable sphere-group calculations](../research/unstable_sphere_groups_at_two.md) use Adams charts and EHP.

## Cuts, fibers and faces

Let $r=n-1$ and let $A$ be the reduced free abelian group on the simplicial set $\Delta[r]/\partial\Delta[r]$, taken in each degree. A basis element of $A_q$ is a nondecreasing surjection from $\{0,\ldots,q\}$ to $\{0,\ldots,r\}$. Its $r$ cuts are the positions $1\le j\le q$ at which the value changes between $j-1$ and $j$. In a tensor of $w$ such basis elements let $C_j\subseteq\{1,\ldots,w\}$ be the set of factors that have a cut at position $j$.

Write $N$ for normalized chains, using the quotient by degenerate chains with the alternating face differential. A tensor word $C_1\cdots C_q$ is a basis element of $N_q(A^{\otimes w})$ precisely when every $C_j$ is nonempty and every factor occurs in exactly $r$ of the $C_j$. An empty $C_j$ means that all factors repeat the same vertex position and that the tensor is degenerate. The two endpoint faces vanish on normalized basis words. The internal face $d_j$ merges $C_j$ and $C_{j+1}$ when they are disjoint. If they intersect, removing vertex $j$ skips a value in a factor and the face is zero in the reduced group. The sign of this face is $(-1)^j$.

The **profile** of a word is the family of counts $h_C$ of the nonempty subsets $C$. A fiber consists of the words with a fixed profile. It has size $q!/\prod_C h_C!$. Since

$$
\sum_C (|C|-1)h_C=wr-q,
$$

we can enumerate the overlap subsets first and then deduce the singleton counts from the required $r$ occurrences per factor. For $(w,r,q)=(5,9,42)$ the excess $wr-q$ is three. The counts are as follows.

| Quantity | Exact count |
| --- | ---: |
| Profiles | 325 |
| Normalized tensor words | 16,107,627,337,115,235,386,603,188,050,000 |
| Words admitting a merge at a fixed gap | 12,745,045,800,857,588,541,272,685,450,000 |
| Pairs of a word and a nonzero internal face | 522,546,877,835,161,130,192,180,103,450,000 |

The script counts the disjoint adjacent pairs at one fixed gap in the source. It checks this count by splitting the target column at that position and by applying inclusion–exclusion to the free positions. Every gap has the same count, so the number of word–face pairs is 41 times the fixed-gap count.

## Hypergeometric formulas for the word counts

Allow the $i$th factor to have $r_i$ cuts. Write $W(q;\mathbf r)$ for the number of words with $q$ positions, cut counts $\mathbf r=(r_1,\ldots,r_w)$, and every position occupied. Choose the cut sets independently and apply inclusion–exclusion to the positions that are empty. This gives

$$
W(q;\mathbf r)=\sum_{j=0}^{q-\max_i r_i}(-1)^j
\binom qj\prod_{i=1}^w\binom{q-j}{r_i}.
$$

For $0\le r_i\le q$, the quotient of successive nonzero summands is
$-\prod_i(q-r_i-j)/[(j+1)(q-j)^{w-1}]$. Hence the count is

$$
W(q;\mathbf r)=\left(\prod_i\binom q{r_i}\right)
{}_wF_{w-1}\left(
\begin{matrix}r_1-q,\ldots,r_w-q\\ -q,\ldots,-q\end{matrix};1\right).
$$

Direct termination at $q-\max_i r_i$ keeps all lower rising factorials nonzero on the summation range. The count is zero if any $r_i$ is outside $[0,q]$. In degree 42 the five upper parameters are $-33$ and the four lower parameters are $-42$, with prefactor $\binom{42}{9}^5$. For fixed disjoint, nonempty masks $B,D$ at one gap, remove those two columns and subtract one cut from each factor in $B\cup D$. This gives another evaluation of $W$. At equal cut counts $r$, the number of choices of $B,D$ with union of size $d$ is $\binom wd(2^d-2)$.

To retain the entire profile, give each mask $C$ a variable $y_C$. Let the column of the matrix $M$ indexed by $C$ be $(1,\mathbf 1_C)$, where $\mathbf 1_C$ is the indicator vector of $C$. Put $b=(q,r_1,\ldots,r_w)$. The polynomial that enumerates words by their profiles is

$$
q!\,Z_M(b;\mathbf y)=q!\sum_{Mh=b}\prod_C\frac{y_C^{h_C}}{h_C!}.
$$

Here $Z_M$ is the $M$-hypergeometric polynomial in the sense of Gel'fand, Kapranov and Zelevinsky. Forcing positions with mask counts $u_C$ shifts $b$ to $b-Mu$ and changes the leading factorial to $(q-\sum_C u_C)!$. This counts the weights of the free positions. At a fixed profile $h$, the counts of masks in any $k$ specified positions of a uniform random word have the multivariate hypergeometric law $\prod_C\binom{h_C}{u_C}/\binom qk$. [Takayama, Kuriki and Takemura, §1](https://arxiv.org/abs/1510.02269)

The ordered fibers in the [RSHEC notes](https://github.com/flengyel/RSHEC/blob/main/SPECIFICATION.md) record their sizes. A tensor word records the factors present in each fiber, so both the sizes and the colors of cuts matter. Labeling the $r_i$ cuts of each factor individually gives $\prod_i r_i!$ maps for each tensor word. These are surjections whose restriction to each color class is injective. Thus the unweighted tensor count has a single ordinary hypergeometric expression for fixed $w$, with the direct termination allowed by the RSHEC convention. It is an enumeration with prescribed color totals. The general RSHEC assertion concerns a different family, indexed by the mass and length of words in a regular submonoid.

## OEIS comparisons

For equal cut counts, write $W_w(q,r)=W(q;(r,\ldots,r))$ with $w$ factors. Group an ordered tuple of $w$ subsets of size $r$ of an $x$-element set by the size $j$ of its union. Choosing the union gives the Newton expansion

$$
\binom xr^w=\sum_{j=0}^{wr}\binom xj W_w(j,r).
$$

Thus $W_5(42,9)$ belongs to the Newton coefficient triangle A262706. The formula for the triangle gives this entry, and its first 55 tabulated values agree with the word count. The three- and four-factor triangles are A262704 and A262705. [OEIS A262706](https://oeis.org/A262706) · [OEIS A262704](https://oeis.org/A262704) · [OEIS A262705](https://oeis.org/A262705)

Each word also specifies an alignment of $w$ strings of length $r$. In each column, the strings listed in the mask contribute their next symbols. The remaining strings contribute gaps. Every column has at least one symbol. For $r=2$ the cut sets can also be read as labeled edges of a multigraph on the $q$ positions, with distinct endpoints and no isolated vertices. For $r=3$ the alignments are tabulated separately. [Eger, §5.5](https://arxiv.org/html/1511.00622#S5.SS5) · [OEIS A122193](https://oeis.org/A122193) · [OEIS A299041](https://oeis.org/A299041)

The 325 profiles appear in A133713 at $w=5$ and excess $e=wr-q=3$. The general coefficient in the range $r\ge e$ is

$$
[t^e]\prod_{d=1}^{w-1}(1-t^d)^{-\binom w{d+1}}.
$$

Each repeated mask of size $d+1$ contributes $d$ units of excess. The singleton counts are forced by the cut totals and remain nonnegative since each factor occurs in at most $e$ overlap masks, counted with multiplicity. At $w=5,e=3$ the three partitions of the excess give $\binom{12}{3}+10\cdot10+5=325$. These profiles can be identified with five labeled 9-element sets covering 42 unlabeled positions. Five sets are necessary because four cover at most 36 positions, so the same count is an entry in the table of balanced minimum covers. [OEIS A133713](https://oeis.org/A133713) · [OEIS A133721](https://oeis.org/A133721) · [Burger and van Vuuren](https://doi.org/10.1016/j.disc.2007.03.004)

In the three-factor slice $q=2r$, the count is a central binomial coefficient times the Apéry number for $\zeta(2)$. Choose the first $r$-element cut set. If the second set places $s$ cuts outside the first, it can be chosen in $\binom rs^2$ ways. The first two sets leave $r-s$ positions uncovered. The third contains them and chooses $s$ more from the union. Hence

$$
W_3(2r,r)=\binom{2r}{r}\sum_{s=0}^r \binom rs^2\binom{r+s}s
=\binom{2r}{r}\,{}_3F_2\left(\begin{matrix}-r,-r,r+1\\1,1\end{matrix};1\right).
$$

This positive sum gives $1,6,114,2940,87570,\ldots$. [OEIS A274786](https://oeis.org/A274786) · [OEIS A005258](https://oeis.org/A005258)

There is also a positive recurrence for the entire word count. Choose the last factor's set of $r$ cuts, then choose the $j$ positions in that set missed by all the preceding factors. Those factors cover the remaining $q-j$ positions. Thus for $q\ge r$,

$$
W_{w+1}(q,r)=\binom qr\sum_{j=0}^r\binom rj W_w(q-j,r),
\qquad W_0(q,r)=\mathbf1_{\{q=0\}}.
$$

For positive $w$ take $W_w(q,r)=0$ when $q<r$. This recurrence independently gives the degree-42 count.

The [cut-pair filtration](sphere_fiber_filtration.md) separates these 325 profiles into three levels and gives a higher differential in a small Lie complex.

## Signed coefficients with fixed positions

Use zero-based word indices in this paragraph. Fix some source positions and some target positions, and prescribe that the left and right masks at a particular source gap $i$ are $B$ and $D$. They must be disjoint and nonempty. If the target restrictions specify position $i$, its mask must be $B\cup D$. Transfer every other target restriction at position $j$ to source position $j$ for $j<i$ and to $j+1$ for $j>i$. Unite these prescriptions with the original source prescriptions and the two prescribed masks at the gap. Let $u_C$ count occurrences of $C$ among the $u$ fixed positions of the resulting source prescription. A conflict or an excess $u_C>h_C$ gives zero. Otherwise the signed count is

$$
(-1)^{i+1}\frac{(q-u)!}{\prod_C(h_C-u_C)!}.
$$

All remaining positions are free, which gives the multinomial factor. This also lets us sum over gaps without scanning each one. The unsigned counts stay constant between successive breakpoints at $j-1,j,j+1$ for each fixed source position $j$ and $j,j+1$ for each fixed target position $j$. Between these points the coincidence of prescribed positions and their labels remains constant. Consecutive signs cancel in an interval of even length. An interval of odd length contributes the signed count at its first gap.

For one degree-42 profile take the masks $3,12,20$ once each and use the resulting singleton counts. Here mask $m$ represents the factors whose binary digits are set in $m$, starting at bit zero. Fix source positions $(0,1,2,24,25)$ to $(1,2,4,2,8)$ and target positions $(0,1,16,17)$ to $(3,4,1,16)$. Summing the marked pair $(1,2)$ over all gaps gives $-1{,}089{,}868{,}463{,}933{,}530{,}305{,}024{,}000$. The reversed pair contributes zero. The program checks both sums against a direct sum over the 41 gaps.

There are two limits to using this count in a boundary computation. The words $AABB$ and $ABBA$ have the same profile for disjoint masks $A,B$. The first has one nonzero face, of positive sign. The second has two nonzero faces of negative sign and these have the same target profile. Thus the signed boundary does not descend to a quotient which identifies words by profile alone.

For the degree-42 example each count $h_C-u_C$ is at most nine. A multinomial coefficient is prime to $p$ only if its summands add without carries in base $p$. This follows by applying the factorial valuation formula $v_p(k!)=(k-s_p(k))/(p-1)$, where $s_p(k)$ is the sum of the base-$p$ digits. The largest possible carry-free sum of numbers at most nine is 15 at $p=2$ and 26 at $p=3$. Hence the coefficient for a marked gap is zero modulo two unless at least 27 source positions are fixed, and zero modulo three unless at least 16 are fixed. The same vanishing holds for a gap sum if every term satisfies the bound.

## OEIS coefficients and Curtis chain ranks

Let $A$ be the reduced free simplicial abelian group on the simplicial $r$-sphere, with $r\ge1$. Let $L^w(A)$ be the weight-$w$ part of its degreewise free Lie algebra. In the tensor algebra the Lie bracket is $[a,b]=ab-ba$. Write $N_q$ for the group in degree $q$ of the normalized chain complex. Then

$$
\mathrm{rank}\,N_q L^w(A)
=\frac1w\sum_{d\mid w}\mu(d)W_{w/d}(q,r),
$$

where $\mu$ is the number-theoretic Möbius function. In each simplicial degree $x$ there are $\binom xr$ generators. Witt's formula gives the simplicial degree-$x$ rank as $\frac1w\sum_{d\mid w}\mu(d)\binom xr^{w/d}$. The Dold–Kan decomposition expresses that rank as $\sum_{q=0}^x\binom xq\,\mathrm{rank}\,N_q L^w(A)$ since there are $\binom xq$ nondecreasing surjections $[x]\twoheadrightarrow[q]$. Comparing with the Newton expansions above gives the formula. [Witt's dimension formula](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/1E9387A845BAA2C3973E05F0D26539CB/S0004972700003488a.pdf) · [Dold–Kan decomposition](https://stacks.math.columbia.edu/tag/019D)

For weight five, $W_5(q,r)$ is the entry $T_5(q,r)$ of A262706. Since $W_1(q,r)$ equals one at $q=r$ and zero otherwise, the normalized Lie chain rank is $(T_5(q,r)-\mathbf1_{\{q=r\}})/5$. In particular, at $(q,r)=(42,9)$ it is $3{,}221{,}525{,}467{,}423{,}047{,}077{,}320{,}637{,}610{,}000$. [OEIS A262706](https://oeis.org/A262706)

The homology $H_q(NL^w(A))$ gives the term $E^1_{w,q}$ of the Curtis spectral sequence for $\pi_{q+1}(S^{r+1})$. Thus the degree-42 count determines a chain rank for the calculation in degree 43 of $S^{10}$. Computing the homotopy group requires the Lie boundary, the spectral-sequence differentials, and the extensions in its abutment. [Mikhailov, equation (14.3)](https://arxiv.org/html/1808.00681#S14.E3)

## Order-sensitive checks on known cycles

The script uses the standard Lyndon bracket basis for the normalized Lie chains in the case $r=1$. It takes the cycles $\alpha_2$ and $\alpha_3$ of Bartholdi and Mikhailov and checks every face of each cycle. Here $A$ is the abelianization of the free simplicial group on the simplicial circle. The groups $H_q(NL^w(A))$ enter the first page of the Curtis spectral sequence for $S^2$. [Bartholdi and Mikhailov, §§3 and 8](https://arxiv.org/html/1805.10894#S8)

| $(q,w)$ | Integral $H_q$ | Incoming boundary matrix | Support of a detecting functional |
| --- | --- | --- | ---: |
| $(3,4)$ | $\mathbb Z/2$ | $9\times6$ | 2 |
| $(5,6)$ | $\mathbb Z/3$ | $300\times120$ | 4 |

Integral elimination removes unit pivots and finds a last nonzero Smith factor of 2 or 3, respectively. The outgoing matrix has the complementary rank, as checked by its mod-two rank and the zero composite. Thus there is no free homology in these degrees. With a fixed random seed, row elimination proposes functionals modulo 2 or 3. A separate exact check verifies that each functional vanishes on every incoming boundary and takes value one on its cycle. For the weight-four example, a second functional simply counts adjacent mask pairs $(2,4)$ and $(3,4)$ modulo two. It passes the same checks on the original tensor words.

## Reproduction

Run the experiment from the repository root with Python 3.10 or later. The Lie boundary uses the [library’s sphere cut faces](../api/rank_shifted.md#ordered-sphere-tensors).

```sh
PYTHONPATH=src python3 experiments/sphere_tensor_fibers.py
```

The [prime-weight reduction](../research/prime_weight_tensor_lie_homology.md) gives a different way to use the tensor structure. It retains the permutation action of the factors while avoiding enumeration of the words.
