# The first lower central differential in stems 33 and 34

Let $G=F[S^r]$ be Milnor's free simplicial group, and let $H=\pi_{r+s}G_{(2)}=\pi_{r+s+1}(S^{r+1})_{(2)}$ in stem $s$. Write $\gamma_jG$ for the ordinary lower central subgroup in weight $j$. In the 33-stem of $S^{15}$, every class lifts to weight 16. In the 33-stem of $S^{16}$, a lift to weight eight has, up to a boundary from weight four, just one possible nonzero leading class. It is represented by the admissible lambda word $(15,11,7)$.

## The ordinary Lie classes and their differential

Put $A_r=G/\gamma_2G$ and $V=A_r\otimes\mathbb F_2$. The weight-$j$ quotient $\gamma_jG/\gamma_{j+1}G$ is the integral Lie power $L^jA_r$. At two, all weights strictly between successive powers of two have zero homotopy. For even $r$ this follows from the Lie-power calculation on an even-dimensional sphere. For odd $r$, Kan's formula reduces the even weight $2j$ to weight $2j$ on $S^{r-1}$ and weight $j$ on $S^{2r}$, and reduces odd weights by suspension. Thus for $w=2^l$, projection from $\gamma_wG/\gamma_{2w}G$ to $L^wA_r$ induces an isomorphism on positive homotopy groups at two. The same projection for the mod-two restricted lower central series $\Gamma_jG$ induces an isomorphism to the homotopy of the weight-$w$ restricted Lie power $R^w V$. Indeed, for a single spherical generator all restricted squaring and lambda operations double weight. [Mikhailov, Theorems 5.2–5.5](https://arxiv.org/html/1808.00681#S5) · [Bousfield and Curtis, §§7–8](https://math.mit.edu/~hrm/palestine/bousfield-curtis-spectral-sequence.pdf#page=11)

In degree $r+s$ the restricted basis consists of words $(i_1,\ldots,i_l)$ of nonnegative indices with sum $s$, first index at most $r$, and $i_{j+1}\le 2i_j$. The first differential of the restricted tower is the mod-two lambda differential. In every source, middle and target degree used below, the natural map from ordinary to restricted Lie homotopy is injective. Its image is spanned by the words with odd last index. Here is the identification.

- In even dimension Mikhailov's basis reduces to composites of quadratic operations with odd last index. Under inclusion in the restricted Lie algebra, each quadratic operation $\beta_i$ maps to $\lambda_i$. In weight two the restricted quotient by ordinary brackets is $V$, via the square modulo brackets, so the nonzero top class in degree $2i$ maps to the nonzero restricted class for $i>0$. Suspension preserves the index, and composition gives the displayed admissible word.
- In odd dimension the suspended summand has first index strictly less than $r$. In weight at least four, the other summand composes the quadratic generator $\alpha_r\in\pi_{2r}L^2 A_r$ with the ordinary basis on $S^{2r}$. The signed sum of complementary shuffles represents $\alpha_r$ and reduces to the nonzero top quadratic class. Its compositions therefore have leading index $r$ followed by the admissible word from $S^{2r}$. The two summands give disjoint sets of basis words. In weight two the free class $\alpha_r$ itself lies in degree $2r$, outside all weight-two entries of the calculation. [Mikhailov, Theorem 5.2 and Proposition 5.1](https://arxiv.org/html/1808.00681#S5.SS1) · [Bousfield and Curtis, definitions 8.1–8.2 and Theorem 8.5](https://math.mit.edu/~hrm/palestine/bousfield-curtis-spectral-sequence.pdf#page=12)

Inclusion $\gamma_jG\subseteq\Gamma_jG$ induces a map of the two towers indexed by the powers of two. Naturality of their connecting maps identifies the first ordinary differential with the restricted differential on the indicated basis. For a middle group of length $l$ and stem $s$, the incoming group has length $l-1$ and stem $s+1$, and the outgoing group has length $l+1$ and stem $s-1$. The computation uses the derivation rule, the formula
$$
d\lambda_i=\sum_{j=1}^{\lfloor i/2\rfloor}\binom{i-j}{j}
                   \lambda_{i-j}\lambda_{j-1},
$$
and the lambda Adem relations, with coefficients reduced modulo two. [Bousfield and Curtis, §§2.3 and 7](https://math.mit.edu/~hrm/palestine/bousfield-curtis-spectral-sequence.pdf#page=3) · [Baer, §2](https://arxiv.org/html/2609.23984v1#S2)

**Passage from a rank calculation to a sphere class.** A class with a lift in $\pi_q\gamma_wG$ determines a cycle $z$ for the first differential in $\pi_q(\gamma_wG/\gamma_{2w}G)$, where $q=r+s$ and homotopy is localized at two. Suppose that $z=d b$. The class $b\in\pi_{q+1}(\gamma_{w/2}G/\gamma_wG)$ has connecting image in $\pi_q\gamma_wG$. This image is zero in $\pi_qG$ and projects to $d b$ modulo $\gamma_{2w}G$. Subtracting it from the given lift preserves the sphere class and makes the projection zero. The resulting lift comes from $\pi_q\gamma_{2w}G$ by exactness. The same subtraction realizes a chosen representative of $z$ modulo incoming ordinary boundaries when the homology is nonzero. This argument only uses the first differential. A surviving coset at this stage alone gives no sphere class.

## Results at two

The entries below are dimensions over $\mathbb F_2$. Here $n=r+1$ is the sphere dimension. The group and stem determine $q=r+s$. The first length in each row is the least $l$ for which $r2^l\ge q$. At smaller powers of two every Lie word misses a cut position and is degenerate. Every sphere class therefore lifts to weight $2^l$ at the first listed length. Successive zero homology groups in the table raise that lower bound by the preceding exactness argument.

| $n$ | Stem | Lengths $l$ | Dimensions of the middle groups | Kernel dimensions | Incoming ranks |
|---:|---:|---|---|---|---|
| 10 | 33 | 3, 4, 5 | 14, 219, 1505 | 0, 14, 210 | 0, 14, 210 |
| 10 | 34 | 3, 4, 5 | 14, 223, 1614 | 0, 13, 217 | 0, 13, 217 |
| 11 | 33 | 3, 4, 5 | 21, 269, 1728 | 0, 20, 259 | 0, 20, 258 |
| 15 | 33 | 2, 3, 4 | 2, 48, 433 | 0, 1, 49 | 0, 1, 47 |
| 16 | 33 | 2, 3 | 2, 54 | 0, 3 | 0, 2 |

For $S^{15}$ the sole ordinary length-three cycle is the differential of $(13,21)$, which is itself an ordinary source word. For $S^{16}$ the two ordinary incoming words are $(13,21)$ and $(15,19)$. The latter has differential $(15,15,3)+(15,11,7)$. The word $(15,11,7)$ is a cycle outside the two-dimensional image, so it represents the whole one-dimensional homology. In particular the first complementary-shuffle candidate, $(15,17,1)$, has coefficient zero in every ordinary cycle. In all 113 restricted words of this length and stem, only $(15,16,2)$ and $(15,17,1)$ contribute to $(15,15,1,1)$ under the differential. The ordinary basis excludes the even-ending contributor.

For an integral word in degree $q$ at weight $j$, distribute its $rj$ cut incidences as evenly as possible among the $q$ positions to get the minimum pair count. At the ordinary powers of two in these degrees the leading Lie group has exponent two. Hence doubling a lift to weight $j$ gives a lift to weight $2j$. The following are inclusive vanishing bounds for the image of the indicated subgroups in the cut quotient $Q_t$. The [Adams and EHP calculations](../research/unstable_sphere_groups_at_two.md) identify the nonzero multiples and provide the positive detection bounds. [Cut quotients and pair-count extrema](two_primary_cut_bounds.md#an-upper-bound-for-first-detection)

| Group $H$ at two | Lower bound on ordinary weight for $H$ | $H$ zero through | $2H$ zero through | $4H$ zero through |
|---|---:|---:|---:|---:|
| $\pi_{43}(S^{10})$ | 64 | $Q_{3666}$ | $Q_{15228}$ | $4H=0$ |
| $\pi_{44}(S^{10})$ | 64 | $Q_{3575}$ | $Q_{14859}$ | $Q_{60579}$ |
| $\pi_{44}(S^{11})$ | 32 | $Q_{1036}$ | $Q_{4445}$ | $Q_{18415}$ |
| $\pi_{48}(S^{15})$ | 16 | $Q_{426}$ | $Q_{1917}$ | $Q_{8094}$ |
| $\pi_{49}(S^{16})$ | 8 | $Q_{126}$ | — | — |

The [shuffle counts at higher ordinary weights](baer_higher_coefficients.md#integral-bounds) further sharpen the first four rows. The last row uses the representative $(15,11,7)$. After the initial quadratic substitution $\alpha_{15}$, choose the Bockstein with indices $(11,8)$ in weight four on $S^{30}$. The index 11 is odd, so the inner quadratic operation lifts integrally. The outer quadratic Bockstein reduces to the operation with index 7, as the degree-49 generator in the mod-two quadratic group on $S^{41}$ maps to its integral order-two class in degree 48. The preboundary has $6(30-11)+(22-8)=128$ pairs. A surviving face adds at least one pair, and the initial substitution preserves cut occupancies. All weight-eight terms of this representative therefore have at least 129 pairs. In higher weights the minimum starts at 126 for weight nine. To use this representative, lift the difference of leading cycles as a Lie boundary along $\gamma_8G\to L^8A_{15}$ and multiply by the inverse of the lifted group boundary. The surjection is onto on Moore chains. If a cycle or boundary is taken only after localization, an odd multiple realizes it integrally and odd multiplication is invertible at two. This proves vanishing through $Q_{126}$. The filtration-three sphere class from the chart is detected by $Q_{284}$, leaving the first detecting quotient between $Q_{127}$ and $Q_{284}$ inclusive.

Run the differential calculation with Python's standard library.

~~~sh
python3 experiments/baer_integral_lambda.py
~~~
