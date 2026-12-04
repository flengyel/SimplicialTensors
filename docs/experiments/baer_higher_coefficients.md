# Cut coefficients in stems 33 and 34 at two

Let $G=F[S^r]$ be the free simplicial group on the simplicial $r$-sphere, so that $H=\pi_q(G)_{(2)}=\pi_{q+1}(S^{r+1})_{(2)}$. In a tensor word, the *fiber* of cut position $j$ is the set of letters containing that cut. If its size is $m_j$, the pair count is $\nu=\sum_j\binom{m_j}{2}$. The integral quotient $Q_t$ keeps the Magnus coefficients of words with $\nu<t$. We ask when the natural homomorphism $H\to\pi_q(Q_t)_{(2)}$ first detects an element. [Cut filtration](sphere_fiber_filtration.md) · [Ordinary lower central lifts and the Adams comparison](two_primary_cut_bounds.md#stems-33-and-34)

## Integral bounds

The second column specifies the subgroup tested. The [ordinary lower central series calculation](baer_integral_lambda.md) gives the weights in the third column. The last column gives a vanishing bound for the indicated subgroup in the integral cut quotient. Baer's chart identifies the nonzero multiples in the first three rows.

| Sphere group | Subgroup | Weight | Least shuffle count before the boundary | Zero through |
|---|---|---:|---:|---:|
| $\pi_{43}(S^{10})_{(2)}$ | $2H$ | 128 | 17,258 | $Q_{15471}$ |
| $\pi_{44}(S^{10})_{(2)}$ | $4H$ | 256 | 70,186 | $Q_{61056}$ |
| $\pi_{44}(S^{11})_{(2)}$ | $4H$ | 128 | 21,546 | $Q_{18705}$ |
| $\pi_{48}(S^{15})_{(2)}$ | $H$ | 16 | 506 | $Q_{485}$ |
| $\pi_{49}(S^{16})_{(2)}$ | $H$ | 8 | 128 for the surviving first-differential coset | $Q_{126}$ |

Here is how to reproduce the fourth column. Write $A_m$ for the reduced free simplicial abelian group on $S^m$. For even $m$ and weight $W=2^k$, the integral Bocksteins from degree $q+1$ span $\pi_q L^W A_m$ at two. Use sequences $(i_1,\ldots,i_k)$ of positive integers with sum $q+1-m$, with $i_1\le m$, $i_{j+1}\le2i_j$, and with $i_k$ even. Odd-ending sequences lift integrally and have zero Bockstein. Starting at $(h,N)=(m,W)$, a quadratic operation at index $i$ contributes $(h-i)\binom N2$ pairs from suspension. Its complementary shuffle partitions the remaining cuts between two letters, preserving their occupancies. Replace $(h,N)$ by $(2i,N/2)$ and continue. This computes the pair count of every word in the chosen lift for that sequence. [Mikhailov, Theorem 5.3 and Proposition 5.1](https://arxiv.org/html/1808.00681#S5.SS1)

For even $r$, use $(m,W)=(r,w)$ at ordinary weight $w$. For odd $r$, Kan's formula also involves a suspended summand. The fourth column uses $(m,W)=(2r,w/2)$, followed by substitution of the integral complementary bracket on $A_r$. This preserves the counts. Evaluate the suspended summand separately at $(r-1,w)$ in degree $q-1$ and add $\binom w2$ for its common cut. [Kan's formula and the complementary bracket](two_primary_cut_bounds.md#the-order-four-summand-in-baers-33-stem-example)

A surviving face of a covering word merges two nonempty, disjoint fibers and raises the count by at least one. Dividing its integral boundary by two gives the Bockstein. A sphere representative may be chosen with the resulting leading Lie term. Indeed, after clearing odd denominators, a change of Lie representative by a boundary lifts to a change by a group boundary because $\gamma_w G\to L^w A_r$ is onto on Moore chains. Moore normalization preserves the lower bound since faces preserve or increase the count and degeneracies insert an empty fiber. Bound the terms of weight at least $w+1$ separately by distributing their cut incidences evenly. These higher terms limit all five bounds. For example, at weight 128 there are 2,329 even-ending sequences in the complementary summand. The least count is 17,258 at $(18,2,1,1,1,2)$, whereas weight 129 can have count 15,471. Thus the unique nonzero double in $\pi_{43}(S^{10})_{(2)}$ first appears between $Q_{15472}$ and $Q_{69490}$ inclusive. The upper bound uses the known Adams filtration of the double.

## Two signed fiber enumerations

At weight eight the unique least-count sequences for the last two spheres are $(14,18,2)$ and $(17,2)$ respectively. For each one choose the ordered word obtained by merging the first two singleton cuts of the final complementary shuffle, then splitting each earlier shuffle into consecutive halves. Each row counts all pairs consisting of a face index and a normalized word mapping to the chosen word under that face.

| Sphere group | Size of fibers in the chosen word | Inverse faces | Terms in the lift | Integral Bockstein coefficient | One Lie boundary at that word |
|---|---|---:|---:|---:|---:|
| $\pi_{48}(S^{15})$ | ten of size 4, thirty-five of size 2, two of size 1 | 210 | 2 | $+1$ | $-1$ |
| $\pi_{49}(S^{16})$ | thirteen of size 4, thirty-three of size 2, two of size 1 | 248 | 2 | $-1$ | $+1$ |

Independently of the enumeration, a fiber of size $m$ has $2^m-2$ ordered splits into two nonempty parts. Summing gives 210 and 248. Only the two splits of one size-two fiber occur in the chosen shuffle lift. If $u$ records inversions between the two parts, their signed enumerator is $1+u$ for the first target and $-(1+u)$ for the second. At $u=1$, division by two gives the integral coefficients in the table. The comparison boundary comes from bracketing the letters of the first contributing preimage in consecutive pairs at each stage. It has a unit coefficient on the same word, so that coefficient alone cannot detect homology over the integers or after reduction. [Gaussian inverse-face enumeration](cut_gaussian_boundaries.md)

## Excluding the first candidate on the 16-sphere

For $G=F[S^{15}]$, Kan's formula splits $\pi_{48}L^8 A_{15}$ into the suspension of $\pi_{47}L^8 A_{14}$ and the image of $\pi_{48}L^4 A_{30}$ under composition with the top quadratic class $\alpha_{15}$. The suspended summand has representatives at count at least $95+\binom82=123$. Weight nine has minimum count 126. In the remaining summand the first two Bockstein lifts have counts 110 and 116. We can exclude the first for a sphere class by checking a single coefficient of the unstable lambda-algebra differential.

In the restricted Lie algebra the top quadratic class on $A_{15}$ has word $\lambda_{15}$. More generally the mod-two top quadratic cycle on $A_i$ gives $\lambda_i$. The quotient of the restricted quadratic power by the ordinary exterior square is the Frobenius copy of $A_i\otimes\mathbb F_2$, which has no homotopy in degrees $2i$ and $2i+1$. Thus inclusion preserves the nonzero top class. Suspension preserves the index, and composition gives the corresponding lambda word. [Bousfield and Curtis, §§7–8](https://math.mit.edu/~hrm/palestine/bousfield-curtis-spectral-sequence.pdf#page=12)

The suspended summand has first index at most 14. In the other summand reduction of integral Lie homology has basis with words $\lambda_{15}\lambda_a\lambda_b$, where $a+b=18$ and $b$ is odd. In particular $a$ is odd. The inner quadratic class at $a$ lifts integrally, so the Bockstein of the sequence $(a,b+1)$ is the composition with the ordinary quadratic Bockstein in the last position. The latter is the unique nonzero integral class in that degree and reduces to the odd-index generator $\lambda_b$. This identifies $(17,2)$ with precisely $(15,17,1)$. [Mikhailov, Theorem 5.2 and Proposition 5.1](https://arxiv.org/html/1808.00681#S5)

A Moore cycle in $\gamma_8G$ determines a cycle for the first differential of the accelerated restricted lower central spectral sequence. The intervening restricted Lie weights 9 through 15 have zero homotopy on the single spherical generator, so its value in weight eight is the reduction of its ordinary leading Lie class. Among all 113 admissible words of length three, stem 33 and first index at most 15, only $(15,16,2)$ and $(15,17,1)$ contribute to $(15,15,1,1)$ under the differential. The first has even last index and has coefficient zero in the ordinary image. The second must also have coefficient zero for the differential to vanish. This excludes the Bockstein with count-110 lift for every sphere class. The next lift has count 116 at $(15,4)$, so its Bockstein has count at least 117. The full [ordinary differential calculation](baer_integral_lambda.md) leaves one coset, represented by $(15,11,7)$. The Bockstein with indices $(11,8)$ gives this representative and has pair count at least $6(30-11)+(22-8)+1=129$. A sphere lift can be changed by an incoming boundary to have this leading class or zero. Weight nine has minimum 126, so the first integral quotient detecting a filtration-three class lies between $Q_{127}$ and $Q_{284}$ inclusive. [Baer, lambda-algebra formulas](https://arxiv.org/html/2609.23984v1#S2) · [Upper bound](two_primary_cut_bounds.md#stems-33-and-34)

## Reducing tensor coefficients

Let $Q_t(R)$ denote the image of $G$ under the Magnus expansion with coefficients in $R$, discarding words of count at least $t$. This reduction is made on the coefficients of the expansion before taking homotopy. Take $R=\mathbb Z/2^e$. An element in restricted lower central weight $2^s$ has zero coefficients at all positive word lengths below $2^{\max(s-e+1,0)}$. Indeed, a defining generator has the form $h^{2^j}$ with $h$ a commutator of weight $i$ and $2^j i\ge2^s$. In the expansion $(1+U)^{2^j}$ of this generator, $U$ starts in weight at least $i$. For $1\le l\le2^j$, the valuation of $\binom{2^j}{l}$ is $j-v_2(l)$. Hence each surviving $U^l$ has the asserted minimum length. Products and inverses preserve the lower bound. [Bousfield and Curtis, §2](https://math.mit.edu/~hrm/palestine/bousfield-curtis-spectral-sequence.pdf#page=2) · [Chapman and Efrat on Magnus characterizations](https://arxiv.org/abs/1601.08006)

For the filtration-seven double in $\pi_{43}(S^{10})$, the minimum lengths are 128, 64 and 32 at moduli 2, 4 and 8. Distributing their incidences among 42 cut positions gives vanishing through $Q_{15228}(\mathbb F_2)$, $Q_{3666}(\mathbb Z/4)$ and $Q_{846}(\mathbb Z/8)$. The integral bound sharpens all three to at least $Q_{15471}$ by reduction. A case where reduction gives a stronger bound occurs in $\pi_{44}(S^{10})$. The nonzero fourfold multiple has Adams filtration 15. Its image vanishes through $Q_{1011167523}(\mathbb F_2)$, $Q_{252755019}(\mathbb Z/4)$ and $Q_{63170327}(\mathbb Z/8)$. These are bounds on the image of the homotopy class. By contrast, for the free-group test word $[g_{12},g_{13}]^4$ the first nonzero coefficients actually occur in lengths 8, 4 and 2 at the three moduli, as one can check by expanding the word.

Run the calculation from the repository root.

~~~sh
PYTHONPATH=src python3 experiments/baer_higher_coefficients.py
~~~
