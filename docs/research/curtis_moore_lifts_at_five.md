# Lifting a weight-25 Curtis source at five

The integral Curtis differential from stem 39 to stem 38 for $S^9$ goes from weight 25 to weight 625. Its nonvanishing follows from the [stable comparison](composite_weight_tensor_lie_homology.md#the-differentials-from-stable-adams). To compute it in the free simplicial group itself, take $G=F[S^8]$. Write $\gamma_m=\gamma_mG$ for its ordinary lower central series, and put $L^m=\gamma_m/\gamma_{m+1}$. A representative is a word $x\in(\gamma_{25})_{47}$ such that $d_i x=1$ for $i<47$. The task is to arrange $d_{47}x\in(\gamma_{625})_{46}$ and identify its class there.

## An integral obstruction in weight 25

Use the [shuffle Lie chains $Q_r$](composite_weight_tensor_lie_homology.md#ordered-fibers-of-the-graded-sources). For $i=1,\ldots,4$, take the naive lift of the symbol $\mu_i\lambda_{5-i}$ by substituting the group lift of $Q_{2i}$ into the group lift of the terminal Bockstein. Here a Lie bracket is lifted to the commutator $[a,b]=a^{-1}b^{-1}ab$. To obtain a concrete word, use a product of the resulting commutators in a fixed order. Project each word to the Moore group by successively correcting its first 47 faces.

The four marked source coefficients form the matrix $I_4$. Four marked coefficients of the last faces form $5I_4$. These integers are exact. In particular, a nonzero integral combination of these leading representatives cannot give a weight-25 cycle by Moore projection alone. Reduction modulo five loses the obstruction.

The calculation uses ordered Magnus coefficients. Through weight 29, any nonconstant term in an outer commutator uses exactly five nonconstant inputs of weight at least five. A term using at least six inputs has weight at least 30. A product of two nonconstant outer terms has weight at least 50. Thus a proposed word splits into five consecutive intervals, each of length five through nine. The coefficient in each interval is computed after discarding generators whose images do not occur in the interval. Each cut set has at most two preimages under an interior face. For a word covering every cut, an additively projected degeneracy contributes zero. Up to weight 29, the group Moore corrections induce additive corrections, so the signed normalized boundary gives the actual last-face coefficient on these words.

## Correcting the leading cycle

First substitute the modulo-five cycle $Q_{2i}\bmod 5$ into the suspended cycle $Q_{2(5-i)}\bmod 5$. Denote by $R_i$ the same substitution using the integral chains. The inner cycle modulo five, with all faces zero, defines a simplicial substitution from the free Lie algebra on its sphere. Thus every face of $R_i\bmod 5$ is zero. In the normalized chain complex the connecting homomorphism for reduction modulo five sends its class to the integral cycle represented by $\partial R_i/5$. The four marked coefficients of these cycles form $I_4$.

These cycles also form a basis in homology. The pure $\mu$ composites map to four independent classes in the restricted Lie algebra by the admissible basis theorem. In weight 25 the integral lambda description, localized at five, gives $H_{48}(NL^{25})=0$ and $H_{47}(NL^{25})=(\mathbb Z/5)^4$. Indeed the degree-48 term would require a word of length two, ending in $\lambda$, of stem 40, which is impossible since its stem is eight times the sum of its indices minus its number of $\lambda$ letters. The connecting homomorphism for $NL^{25}\xrightarrow{5}NL^{25}$ therefore identifies $H_{48}(NL^{25}/5)$ with the five-primary group in degree 47. [Bousfield et al., Proposition 5.4′](https://www.sas.rochester.edu/mth/sites/doug-ravenel/otherpapers/6A.pdf#page=11) · [Ivanov, Mikhailov and Wu, §3.4](https://arxiv.org/html/1503.08314v3#S3.SS4)

One can also identify each resulting basis line. Replace $Q_{2i}$ by its additive Moore projection before forming $R_i$. This changes $\partial R_i/5$ by an integral boundary. When a face of an outer generator misses one of its inner vertices, the face on the substituted chain factors through that inner face. Only the last inner face can contribute, and it is divisible by five. The last inner vertex of every outer generator is the final vertex of the suspended outer simplex. Hence an inner last face can occur only at the global last face, where all five inputs are divisible by five. After dividing by five and reducing modulo five, the resulting cycle is the substitution into the terminal Bockstein. This identifies the $\mu_i\lambda_{5-i}$ lines up to units. The relative normalization below identifies the combination for $[\mu_0\lambda_5]$.

There is a group-word recipe for the Bockstein. For a fixed $i$, let $n=8+8i$ be the degree of the inner shuffle after suspension to $S^8$. Lift this shuffle and its one-stage Bockstein by commutators and apply group Moore projection to each, giving $g_i\in(\gamma_5)_n$ and $b_i\in(\gamma_5)_{n-1}$. In $L^5$ one has $d_n[g_i]=5[b_i]$ because $n$ is even. Let $Q_{\mathrm{out}}$ be the outer shuffle suspended to $S^n$ in degree 48. Form two words of degree 47.

- Lift $\partial Q_{\mathrm{out}}/5$ by commutators and substitute degeneracies of $g_i$ for its generators.
- Lift $Q_{\mathrm{out}}$ by commutators. In each generator remove its final cut and use the resulting cut set to specify a degeneracy of $b_i$.

Multiply the first word by the second word raised to $5^4$, then Moore-project the product. In normalized weight 25 the faces before the last contribute the first term. The last face contributes the second term with factor $5^5/5$ and positive sign, since the outer degree is even. The resulting Moore word thus represents the corrected cycle and its last face belongs to $\gamma_{26}$. This recipe specifies products whose complete expansions have not been evaluated.

## Relative normalization of the four leading cycles

Write $V_r=\mathbb F_5[S^r]$ for the reduced free simplicial vector space.
Put $U_i=[Q_{2i}\bmod 5]\in\pi_{10i}(L^5 V_{2i})$ and let
$W_i=\beta U_i\in\pi_{10i-1}(L^5 V_{2i})$, with the Bockstein from
the ordinary integral Lie complex. This is the reduction of
$\partial Q_{2i}/5$. Both classes map nontrivially to the restricted Lie
power. Indeed, the quotient of the restricted weight-five piece by the
ordinary mod-five Lie power is the Frobenius twist of $V_{2i}$, by the
restricted PBW basis. Its sole homotopy is in degree $2i$. The adjacent
degrees in the exact sequence for $U_i$ and $W_i$ are above $2i$. The
integral Lie homology in degree $10i-1$ has five-primary group
$\mathbb Z/5$, so the nonzero integral Bockstein remains nonzero on
reduction. [Weight-five homology](https://arxiv.org/html/1808.00681#S5.SS2)

Bousfield's pension $\varepsilon_5$ is a natural operation on the
homotopy of any reduced endofunctor applied to $\Sigma^n\mathbb F_5$.
It raises the input degree by two and the output degree by ten.
In top degree the natural map
$\pi_{10i}(L^5 V_{2i})\to\pi_{10i}(T^5 V_{2i})$ is an isomorphism.
The image of $U_i$ is exactly the Eilenberg–Zilber shuffle of five
fundamental classes, with its usual signs. The tensor pension
sends this tensor power to the corresponding tensor power in degree
$10i+10$. Naturality gives $\varepsilon_5 U_i=U_{i+1}$.
The ordinary Lie functor is reduced from the integral functor and its
Bockstein commutes with $\varepsilon_5$, so $\varepsilon_5 W_i=W_{i+1}$.
[Fu and Nuiten, Lemma 2.9 and proof of Theorem B(1), citing Bousfield's
Lemma 3.5](https://arxiv.org/html/2610.36942v1#S4.SS4)

In the shifted convention of Fu and Nuiten, the comparison sends the
simplicial restricted Lie operations on $V_{2i}$ to operations on
$\Sigma^{2i+1}\mathbb F_5$. Their two positive-index unary generators
$\rho_i$ and $\beta\rho_i$ are shifted to $\rho_{i+1}$ and
$\beta\rho_{i+1}$ by the same pension. For the second shift one uses
their dual construction with $Q^i$ in place of $\beta Q^i$. Both
Dyer–Lashof generators have pension coefficient one, by Notation 2.11.
Remark 2.8 states that the pension is compatible with shifts of the
input and output. Naturality therefore makes the images of $U_i,W_i$ equal to
$c\rho_i,c'\beta\rho_i$ for two fixed nonzero scalars $c,c'$,
independent of $i$. The comparison with spectral Lie preserves
these positive-index generators and their compositions. This follows from
the natural map of monads used in Construction 4.36 and its injectivity
on positive odd inputs in Corollary 4.8(2).
The suspension that
appends a common terminal cut is the simplicial suspension of
Ivanov, Mikhailov and Wu, §2.2, with vertex orientations fixed by
the ordered simplices. The suspensions of the inner and outer
operations have lengths $8-2i$ and $10i-2$, respectively. Both are even.
[Unary operations and their normalization](https://arxiv.org/html/2610.36942v1#S4.SS4)
· [Simplicial suspension and composition](https://arxiv.org/html/1503.08314v3#S2.SS2)

In the outer-first convention of Fu and Nuiten, their Adem relation
for $\rho_5\rho_0$ and its Bockstein variant give
$$
(\beta\rho_5)\rho_0
  =\sum_{i=1}^4(-1)^{5+i}\binom{4i-1}{5i-5}
                  (\beta\rho_{5-i})\rho_i
  =\sum_{i=1}^4(-1)^{i+1}(\beta\rho_{5-i})\rho_i
  \qquad\text{over }\mathbb F_5.
$$
Their factors are in the reverse order from the Curtis convention.
The four binomials are $1,21,11,1$, all congruent to one modulo five.
The left-hand side is a nonzero unit times the stable $\mu_0\lambda_5$,
after sufficiently many suspensions that both unary operations are
defined. The individual unary spaces are one-dimensional and composition
agrees under the monad map. Thus the alternating integral combination
$$
\sum_{i=1}^4(-1)^{i+1}\frac{\partial R_i}{5}
$$
stabilizes to a nonzero multiple of that class. The stable comparison
is injective on the degree-46 weight-125 first-page target, since its
admissible words inject into the stable lambda algebra. The displayed
integral class is therefore a first-differential cycle and represents
the one-dimensional second-page source. This identifies a leading
cycle. Calculating an exact free-group last face at weight 625 still
requires the filtration corrections. [Fu and Nuiten, Definition 3.13](https://arxiv.org/html/2610.36942v1#S3.SS2)

### A coefficient of the calibrated last face

Let $x$ be the product of the four compact Moore lifts above with
exponents $1,-1,1,-1$ in that order. Each individual last face lies
in $\gamma_{26}$. Their weight-26 coefficients therefore add with
those signs. A covering probe isolates the fourth lift. It splits
into five blocks of sizes $(6,5,5,5,5)$, each using the 39 cuts of a
suspended inner last face. Every other split has a block with more
than 39 cuts. The first three lifts cannot contribute for any
split, since their inner generator degrees are at most 32.

The inner last-face coefficients on these five blocks are
$(1,5,5,5,5)$, and the inner Bockstein coefficients are
$(0,1,1,1,1)$. The outer Bockstein coefficient is one, so the rule
$C(D)-5^5C(B)$ below gives 625 for the fourth lift. The sign of that
lift in $x$ makes the coefficient $-625$. Thus $d_{47}x$ starts
in weight 26.

A second probe isolates the fourth lift with block sizes $(9,5,5,5,5)$.
Its weight-29 coefficient is $625$ before correction. Its adjacent
letters are distinct, so each power correction multiplies this
coefficient by $2^{29}-2^k$ at the weight $k$ being cleared.
After clearing $k=26,27,28$, the last face starts in weight 29,
as witnessed by the nonzero coefficient
$$
625\prod_{k=26}^{28}(2^{29}-2^k).
$$

## One correction as a fiber

Let $N_q L^m$ denote the intersection of the kernels of $d_0,\ldots,d_{q-1}$ in $L^m_q$, with differential $\partial=(-1)^qd_q$. Suppose a Moore word $x$ in degree $q$ has $d_qx\in\gamma_m$. In $L^m$, let $\alpha$ be the image of $d_qx$. The simplicial identities make $\alpha$ a cycle in degree $q-1$.

Keeping the representative modulo $\gamma_m$ fixed, a correction $z\in N_q L^m$ must satisfy $d_qz=-\alpha$. Every such $z$ lifts to a word of $\gamma_m$ with the first $q$ faces trivial, by group Moore projection. Multiplying by that word clears the last face modulo $\gamma_{m+1}$. The fiber is empty if $[\alpha]\ne 0$ in $H_{q-1}(NL^m)$. Otherwise its solutions form a torsor for the cycles $Z_q(NL^m)$, meaning that subtracting any one solution identifies the fiber with that group. If two solutions are identified when their difference is a boundary in the kernel, the fiber is a torsor for $H_q(NL^m)$.

These are fibers over fixed representatives. Iterating the lift records each correction together with the obstruction it gives at the following stage. Counting solutions at successive stages without this dependence can give the wrong total. Allowing homotopies of the lower-stage representative can also identify choices in a fiber.

### The Postnikov version

For a simply connected space $X$, write $P_nX$ for its $n$th Postnikov stage and $A=\pi_nX$. The step $P_nX\to P_{n-1}X$ is modeled by the homotopy fiber of a map representing $k_n\in H^{n+1}(P_{n-1}X;A)$. Fix a map $f:Y\to P_{n-1}X$. In a cochain model, with $\kappa_n$ representing $k_n$, a lift is given by a cochain $b$ satisfying
$$
\delta b=f^*\kappa_n,\qquad b\in C^n(Y;A).
$$
The fiber is empty if $f^*k_n\ne 0$. Otherwise its classes up to homotopy over the fixed $f$ form a torsor for $H^n(Y;A)$. With a prescribed lift on a subcomplex, extend its cochain and subtract its coboundary to get the corresponding relative equation. Here the index is a homotopy degree. In the Curtis lift, it is a lower central weight. [Effective obstruction theory for Postnikov towers](https://link.springer.com/article/10.1007/s00454-023-00513-0)

For example, $P_2S^2=K(\mathbb Z,2)$ and the next invariant is $u^2$ up to sign, where $u$ generates $H^2(K(\mathbb Z,2);\mathbb Z)$. The transgression from $H^3(K(\mathbb Z,3);\mathbb Z)$ must generate $H^4(K(\mathbb Z,2);\mathbb Z)$, because $H^4(P_3S^2;\mathbb Z)=0$. The latter vanishing follows from the fact that $S^2\to P_3S^2$ is 4-connected. Take $Y=(S^2\times S^2)\vee S^3$, and let $a_1,a_2$ be the generators from the two factors. A stage-2 choice $f^*u=r a_1+s a_2$ gives obstruction $2rs\,a_1a_2$ up to sign. Precisely the pairs with $rs=0$ have lifts, and over each fixed representative the lifts form a torsor for $H^3(Y;\mathbb Z)=\mathbb Z$. The next fiber therefore depends on the pair chosen at the preceding stage.

## Two ways to clear an intermediate weight

The fiber description above fixes the lower representative. For the prime-five Curtis calculation we may also multiply its leading homology class by any unit at five. This gives two ways of clearing an intermediate weight.

1. **Use a generator power map.** For an integer $a$, let $P_a$ send each free generator to its $a$th power. This is simplicial because each face or degeneracy takes a generator to a generator or the identity. On $L^m$ it acts by $a^m$. For a Moore word $x\in\gamma_w$ with $d_qx\in\gamma_m$, the word $P_a(x)x^{-a^m}$ has last face in $\gamma_{m+1}$ and multiplies the weight-$w$ class by $a^w-a^m$. At five, take $a=2$. The multiplier is a unit when $w\not\equiv m\bmod4$.

2. **Use a tensor primitive and apply the Dynkin operator.** The normalized tensor power of the reduced free abelian group on $S^8$ contracts below degree $8m$. The cut contraction below gives a tensor primitive $h\alpha$ because $\alpha$ is a cycle of degree 46. The natural map $D_m$ sends a pure tensor to the corresponding left-nested Lie bracket and acts on $L^m$ by multiplication by $m$. Therefore $\partial D_mh\alpha=m\alpha$. Lift $D_mh\alpha$ to a Moore group word $y$. Then $x^m y^{-(-1)^q}$ clears weight $m$ of the last face. Multiplication by $m$ preserves the leading class up to a unit when $5\nmid m$.

For the tensor contraction, write a normalized tensor as a word of nonempty columns. Each column is the set of factors that have a cut there. The differential merges consecutive disjoint columns with the face sign. The standard top word is the sequence of singleton columns in order of factor, each repeated as many times as that factor has cuts. Find the first mismatch with this word, then find the first column at or after the mismatch containing the required factor $b$. If that column is mixed, match the word with the word obtained by splitting the column into its other factors followed by $\{b\}$. If the column is a singleton, the word is the upper member of a match. Indeed its preceding column is off the matched prefix and has no $b$.

To see that this defines a contraction, order the lower members first by the length of the matched prefix and then by the position of the pivot column. In the boundary of a matched upper word, a merge other than the matched one can give another lower word only by shortening the prefix or moving the pivot farther right with the prefix fixed. The part of the boundary matrix from upper to lower members is triangular with diagonal entries $\pm1$. Invert this part to define $h$ on lower members, and put $h=0$ on upper members and on the standard top word. Then $1-\partial h-h\partial$ is idempotent, has zero lower component, and vanishes on upper members. Below the top degree it is zero.

An exact test in $F[S^1]$ raises the last face from weight 26 to weight 29 for a weight-25 word, preserving its leading coefficient up to a unit at five. In the test the weight-29 coefficient is nonzero. The contraction was checked on 426 normalized tensor words below their top degrees. A separate weight-three Lie cycle test lifts its Dynkin primitive and verifies the resulting group last face through weight three. [Bartholdi and Mikhailov, Example 8.4](https://arxiv.org/html/1805.10894#S8)

For the $S^9$ calculation, both rules together give a recipe for reaching $\gamma_{45}$ from a corrected leading cycle. They cover all intermediate weights $26\le m<625$ except $m\equiv 1\bmod4$ with $5\mid m$. The remaining 29 weights are $45,65,\ldots,605$, with 125 the only power of five among them. Away from powers of five the five-local homology of the weight layer vanishes, so a primitive exists after multiplication by a unit at five. The [coloring construction](#a-coloring-fiber-gives-a-primitive-at-weight-45) supplies such primitives. At 125 the obstruction instead tests whether the leading class was the correct second-page cycle. The exact group corrections beyond the leading layers and the weight-625 last face remain to be computed. [Ivanov, Mikhailov and Wu, equation (23)](https://arxiv.org/html/1503.08314v3#S3.SS6)

### Propagating the corrected last face

Let $V$ be the reduced free simplicial abelian group on $S^8$.
In each degree, send a basis word of $T^m(V)$ to its left-nested
group commutator in $\gamma_mG/\gamma_{2m}G$. The target is abelian
because $[\gamma_mG,\gamma_mG]\subseteq\gamma_{2m}G$, so this
assignment extends linearly to a map $K_m$. A simplicial operator
sends each input generator to a single generator or the identity.
Thus $K_m$ commutes with faces and degeneracies. Its leading term is
$D_m$.

Let $b=d_qx$ have leading term $\alpha$ in weight $m$. A normalized
tensor primitive $h$ with $\partial h=\alpha$ determines a correction
by lifting $K_m(h)$ to a Moore group word. In the quotient,
$\partial K_m(h)=K_m(\alpha)$. With the sign for the unsigned last
face included, the new boundary is
$$
b_{\mathrm{new}}=m b-K_m(\alpha)
       \qquad\text{in }\gamma_mG/\gamma_{2m}G.
$$
Its weight-$m$ term vanishes by $D_m(\alpha)=m\alpha$.
The formula uses only the leading boundary $\alpha$ and the old
higher coefficients. It applies through weight $2m-1$, so the
weight-29 correction can be propagated through weight 45 without
constructing the tensor primitive or expanding a correcting word.
The small weight-three
control checks the formula against a direct group Moore projection
through weight five.

### An ordered coefficient in weight 30

Take the six pairs $(12,45,12,67,13,89)$, where $ab$ denotes the
two-element set $\{a,b\}$. Adjoin the common cuts $10,\ldots,46$ to
each pair to give the six increasing 39-cut sets $U_0,\ldots,U_5$.
In local coordinates $1,\ldots,39$, start with five letters in order:
$[1,8]$, $\{1\}\cup[9,15]$, $[16,23]$, $[24,31]$, $[32,39]$,
where the intervals contain both endpoints. For block $k$, fix 1
and rotate $2,\ldots,39$ forward $k$ places cyclically. Sort each
letter and replace each local cut $j$ by the $j$th cut of $U_k$.
Concatenating the six blocks gives the word $w$. Its 30 letters are
distinct even though $U_0=U_2$.

An inner term of weight six through nine uses at most five distinct
letters: it comes from a single five-generator commutator. A product
of two such terms of positive weight starts at weight ten. Hence a
five-input contribution to $w$ would have one input of length ten and
four of length five. The ten-letter interval joins two adjacent full
blocks, whose union has 41 cuts. Every inner simplex has at most 40.
It follows that all six inputs must have length five. Each block covers
39 cuts, which excludes the first three compact lifts. On each block
the inner Bockstein of the fourth lift has coefficient one, and the
last face of the inner shuffle has coefficient five.

For the first factor of that lift, the six-input coefficient of the
outer Bockstein on the chosen pairs is one. Only the last face
contributes. Indeed, the last block uses every cut from 8 through 46.
If an earlier face preserves all 40 inner cuts and contains that block,
the extra cut precedes 8. Thus the corresponding inner word would
omit exactly its first cut. In weight five the initial shuffle covers
all 40 cuts, its zeroth face vanishes, and each later Moore correction
omits a cut other than the first. An earlier face that drops an inner
vertex vanishes by Moore normalization. The last face therefore gives
$5^6$.

For the second factor, enumerate the inverse cut faces of each $U_k$
among the generators with terminal cuts $11,\ldots,47$. In weight five
the inner Bockstein is a Moore cycle, so faces that drop an inner vertex
vanish. Only $d_1$ contributes, with coefficient $-1$ and unsigned
last-face sign $(-1)^{47+1}=1$. This factor occurs with exponent $5^4$.
The fourth lift enters the calibrated source with sign $-1$, giving the
raw coefficient $-(5^6-5^4)=-15000$.

Write $[w]b$ for the coefficient after the three power corrections.
As the letters are distinct, each power substitution contributes only
its linear term in every position. Moreover, a single group comb in
$K_{29}(\alpha)$ uses at most 29 distinct letters, and a product of two
nonconstant terms starts in weight 58. Hence $[w]K_{29}(\alpha)=0$.
The weight-29 term cancels by the Dynkin identity, and
$$
[w]b_{\mathrm{new}}
=-29\cdot15000\prod_{k=26}^{28}(2^{30}-2^k)
=-331306120865389125328227532800000 .
$$
Thus $b_{\mathrm{new}}\in\gamma_{30}\setminus\gamma_{31}$.

### A nonzero coefficient in weight 33

Keep the six blocks and their cut coordinates from the weight-30 calculation.
Append the first letter of each of the first three blocks to that block. Thus
the first block reads $abcdea$ in its own five letters, and the next two
blocks follow the same rule in their respective letters. The last three
blocks keep their original order. Write $v$ for the resulting word of
length 33. It contains 30 distinct letters and has no equal neighbors.

Every outer input has weight at least five, so an outer term contributing
to $v$ has five or six inputs. Suppose one input occupies an interval of
length $s$. Its letters cover at most 40 cuts. They come from at most
$\lfloor s/5\rfloor$ positive commutator terms, each using at most five
distinct letters. These two bounds exclude all 495 five-part splits and
55 of the 56 six-part splits. The surviving split has lengths
$(6,6,6,5,5,5)$ and each interval covers 39 cuts. Only the fourth compact
lift can contribute.

The last face of the inner shuffle has coefficients $(1,1,1,5,5,5)$ on
these intervals. The inner Bockstein has coefficients $(0,0,0,1,1,1)$.
The unchanged final block excludes the early faces of the first compact
factor as in weight 30. Its last face contributes $1^3 5^3$, since the
six-input outer Bockstein coefficient is one. In the second factor,
surjective faces give zero on the first block, and an early face that
misses an inner vertex kills its Moore generator. At the last face
each of its six inputs has weight at least six. The fourth lift has
sign $-1$, so the raw coefficient is $-125$.

Let $b_{33}$ denote the last face after the power corrections at weights
26 through 28, the Dynkin correction at 29, and the power corrections
at 30 through 32. A comb in $K_{29}$ uses at most 29 distinct letters,
so its coefficient on $v$ vanishes. Each power substitution contributes
only its linear term at each position because adjacent letters differ.
Hence
$$
[v]b_{33}=-125\cdot29
\prod_{k\in\{26,27,28,30,31,32\}}(2^{33}-2^k).
$$
The multiplier of $-125$ is a unit at five. This coefficient has
5-adic valuation three. The corrections act on the original weight-25 class by
$29\prod_k(2^{25}-2^k)\equiv1\pmod 5$, with the same six indices.
They kill every lower boundary weight, so $b_{33}\in\gamma_{33}\setminus\gamma_{34}$.

For a second probe, take $abcabcde$ in the first block and keep the other
five blocks at length five. The same bounds leave just $(8,5,5,5,5,5)$.
The first inner last-face coefficient is one and its Bockstein coefficient
is zero, giving a raw coefficient of $-5^5$. The same multiplier applies.

Write $\alpha_{33}$ for the leading Lie term of $b_{33}$. The next
Dynkin correction gives $33b_{33}-K_{33}(\alpha_{33})$ modulo
$\gamma_{66}$. Its weight-33 term is zero since
$D_{33}(\alpha_{33})=33\alpha_{33}$. Multiplication by 33 preserves the
weight-25 source up to a unit at five. The power corrections at weights
34, 35, and 36 then place the boundary in $\gamma_{37}$.

### Exact weight 37

Use the seven pairs $(12,45,13,45,12,67,89)$. As in the weight-30
construction, adjoin cuts $10,\ldots,46$ to each pair, and in block $k$ rotate the coordinates
$2,\ldots,39$ of each local letter by $k$ places, fixing 1. Denote the five resulting letters of each
block by $a,b,c,d,e$ in their original order. Read $abacde$ in each
of the first two blocks and $abcde$ in each of the other five.
The resulting word $w$ has length 37, uses 35 distinct letters, and
covers all 46 cuts.

The weight-33 interval bounds leave one split, $(6,6,5,5,5,5,5)$.
They exclude all 1,820 five-part splits, all 792 six-part splits and
27 of the 28 seven-part splits. Each surviving interval covers 39
cuts, so only the fourth compact lift contributes. The coefficients
of the inner last face on the two long intervals are both 2, and on
each short interval the coefficient is 5. The outer Bockstein
coefficient on the seven pairs is one. The final block again
excludes all early faces of the first factor, giving a contribution
of $2^2 5^5=12500$.

The inner Bockstein coefficient is one on all seven intervals.
For the second factor, inverse cut faces give a nonzero outer shuffle
coefficient only at $d_1$, where it is $+2$. Its unsigned last-face
sign is $(-1)^{47+1}=1$. Face 47 would require seven positive inputs
of weight at least six. Thus the second factor contributes
$2\cdot5^4=1250$. With the sign of the fourth lift, the raw coefficient
is $-13750$. Replacing $abacde$ by $abcdea$ in the first two blocks
gives inner last-face coefficients 1 and inner Bockstein coefficients
0 on those blocks. The raw coefficient of this second word is $-3125$.

Let $b_{37}$ be the last face after the weight-33 Dynkin correction
and the power corrections at 34, 35, and 36. In Magnus weight 37, a group
comb from $K_{29}$ or $K_{33}$ cannot use all 35 letters of $w$.
Products of two positive comb terms have weight at least 58.
Since adjacent letters of $w$ differ, a generator power substitution
contributes only its linear term in every position. With
$J=\{26,27,28,30,31,32,34,35,36\}$ this gives
$$
[w]b_{37}=-13750\cdot29\cdot33\prod_{k\in J}(2^{37}-2^k).
$$
Each factor multiplying $-13750$ is a unit at five. The coefficient
therefore has 5-adic valuation four. On the original weight-25 source,
the multiplier is $29\cdot33\prod_{k\in J}(2^{25}-2^k)\equiv1\pmod5$.
The previous corrections clear every lower boundary weight, so
$b_{37}\in\gamma_{37}\setminus\gamma_{38}$.

Valuation four is attained at the lower bound for this seven-block
family. With 37 positions at least five blocks must have length five.
Each gives a multiple of five in the first factor, and the second
factor already occurs to the power $5^4$. This bound assumes the
unique seven-block split and the final block used above.

Writing $\alpha_{37}$ for the leading term, the next Dynkin correction
has boundary $37b_{37}-K_{37}(\alpha_{37})$ modulo $\gamma_{74}$.
Its weight-37 term cancels. Power corrections at weights 38 through
40 then give a last face $b_{41}\in\gamma_{41}$.

### Exact weight 41

An eight-block word $w$ isolates the second factor of the fourth compact
lift. Use the pairs $(12,45,12,67,12,45,13,89)$ in order, with the same
common cuts and rotations as at weight 37. Read $cadbce$ in the first
block and $abcde$ in each of the other seven. The word has 40 distinct
letters, adjacent letters differ, and together they cover all 46 cuts.

In a block of length $s$, each positive commutator term accounts for at
least five positions and at most five distinct letters. A block must also
lie inside 40 cuts. Of the 10,145 splits into five through eight blocks
of length at least five, only $(6,5,5,5,5,5,5,5)$ satisfies both bounds.
Each of its blocks covers 39 cuts, exceeding the inner dimensions of the
first three lifts.

For the fourth lift the outer Bockstein coefficient is one. As at weight
37, the final short block excludes the early faces of the first factor.
Its terminal face vanishes on $w$ because the inner last-face coefficient
on $cadbce$ is zero. In the second factor the inner Bockstein coefficient
is one on every block. The only contributing outer shuffle face is $d_1$,
with coefficient $-1$ and boundary sign $(-1)^{47+1}=1$. The terminal
face would require eight inputs of weight at least six. The second
factor is raised to $5^4$ and the fourth lift enters with exponent $-1$.
Hence the raw coefficient is $+625$. Changing just $cadbce$ to $abacde$
raises the first inner last-face coefficient to two. Both factors then
contribute, giving the raw coefficient $-(2\cdot5^7-5^4)=-155625$.

Write $J=\{26,27,28,30,31,32,34,35,36,38,39,40\}$ for the weights
cleared by power substitutions. On either word the substitutions act
by scalars because adjacent letters differ. Each comb from $K_{29}$,
$K_{33}$ or $K_{37}$ uses fewer than 40 letters, and a product of two
positive comb terms starts in weight 58. Thus
$$
[w]b_{41}=5^4 M,\qquad M=29\cdot33\cdot37\prod_{k\in J}(2^{41}-2^k).
$$
Since $M\equiv4\pmod5$, this coefficient has 5-adic valuation four and
$b_{41}\in\gamma_{41}\setminus\gamma_{42}$. On the original weight-25
source the multiplier is $29\cdot33\cdot37\prod_{k\in J}(2^{25}-2^k)
\equiv4\pmod5$, so the source still spans the same line.

The Dynkin correction clears weight 41 with multiplier 41, a unit at
five. The power substitutions at weights 42, 43, and 44 put the last
face in $\gamma_{45}$. At weight 45 the Dynkin multiplier is divisible
by five, and $2^{25}-2^{45}\equiv0\pmod5$ as well. To pass this weight
one needs a correction that preserves the weight-25 source modulo five.

One can detect the boundary $b_{45}$ of the representative produced by
these corrections. Take the nine pairs $(12,45,12,67,13,45,12,67,89)$,
rotate by $0,1,2,3,4,5,6,7,17$ respectively, and read $abcde$ in each
block. All 45 letters are distinct. Only the nine-block split survives.
Each inner last-face coefficient is five and each inner Bockstein
coefficient is one. The outer Bockstein coefficient is $-1$, and $d_1$
is the sole contributing outer shuffle face, with coefficient $+1$.
The raw coefficient of this word $v$ is therefore $5^9-5^4$. For
$J'=J\cup\{42,43,44\}$, all four Dynkin combs vanish on $v$, giving
$$
[v]b_{45}=(5^9-5^4)\cdot29\cdot33\cdot37\cdot41
\prod_{k\in J'}(2^{45}-2^k)\equiv1250\pmod{3125}.
$$
Thus $b_{45}\in\gamma_{45}\setminus\gamma_{46}$.

## A coloring fiber gives a primitive at weight 45

Let $\alpha= b_{45}\bmod\gamma_{46}$ be the actual degree-46 Lie cycle.
Mark five positions in an ordered word of length 45 red and the remaining
positions blue. Forgetting the colors has a fiber of size $\binom{45}{5}$
over every word, including words with repeated letters. For the nine-block
word above, the number of markings with $k_i$ red positions in block $i$ is
$$
\prod_{i=1}^9\binom{5}{k_i},\qquad k_1+\cdots+k_9=5.
$$
Dividing by $\binom{45}{5}$ gives the multivariate hypergeometric
distribution. The nine profiles with one entirely red block have one marking each.
Every other profile splits at least two blocks, so its count is divisible by 25. The total
$\binom{45}{5}=1{,}221{,}759$ is therefore a unit at five.

Here is how the count enters the chain equation. Set
$V=\widetilde{\mathbb Z}[S^8]$ and let $A,B$ be the red and blue copies
of $V$. For $0<t<m$, send each generator to the sum of its two copies in
the free Lie ring $L(A\oplus B)$ and take the part with exactly $t$ red
letters. Denote this simplicial linear map on $L^m(V)$ by $c_t$.
Folding both colors back to $V$ gives $\binom{m}{t}$ times the identity.

Lazard elimination identifies the ideal generated by $A$ with $L(W)$,
where $W=\bigoplus_{j\ge0}W_j$ and $W_j=A\otimes B^{\otimes j}$. Its
generator $a\otimes b_1\otimes\cdots\otimes b_j$ represents the
left-nested bracket $[a,b_1,\ldots,b_j]$. The construction works
integrally: right bracketing with a blue generator appends it to the
tensor and extends by the derivation rule to $L(W)$. This gives the
inverse change of generators on Lie expressions containing red.
For example, $c_5(\alpha)$ becomes a Lie chain with five $W$-inputs
of tensor lengths $j_i+1$, where $\sum_i j_i=40$. At least one
input has length nine or greater.
[Lazard elimination](https://arxiv.org/pdf/1312.1960#page=2)

Identify $W_j$ with $V^{\otimes(j+1)}$ as a simplicial abelian group.
Its normalized tensor complex retracts onto the top shuffle in degree
$8(j+1)$. Write $h$ for the ordered cut contraction above and
$E=1-\partial h-h\partial$ for its projection. Use the simplicial
homotopy $H$ from the simplicial map corresponding to $E$ to the
identity, separately on each $W_j$. Concretely, on the tensor cylinder
send $x\otimes[0]$ to $Ex$, $x\otimes[1]$ to $x$, and
$x\otimes[01]$ to $(-1)^n h x$ for $x$ of chain degree $n$.
Precomposing with the Alexander–Whitney map and applying Dold–Kan
gives the linear map $H_\tau$ for each simplex $\tau$ of the interval.
[Dold–Kan and the cylinder, Proposition 3.5.3](https://web.math.ku.dk/~jg/papers/cattop.pdf#page=105)

Use the **same** interval simplex on all the inputs of a Lie bracket.
For a normalized degree-$q$ chain $x$ of weight $m$, define $P_t x$ by
the following sum, using the elimination coordinates of $c_t x$:
$$
P_t x=\mathrm{fold}\sum_{i=0}^q(-1)^i
 L(H_{\tau_i})s_i(c_t x),\qquad
 \tau_i=(0^{i+1},1^{q+1-i}).
$$
Here folding expands each $W_j$-input as its bracket and erases the
colors. The prism identity gives $\partial P_t+P_t\partial$ as the
difference of the two folded endpoints. At $m=45,t=5,q=46$, the
lower endpoint kills every term even before folding: one input has
top degree at least 72, so its simplicial projection is zero through
degree 46. Thus $\partial P_5\alpha=1{,}221{,}759\,\alpha$.
In particular $4P_5\alpha\bmod 5$ fills $\alpha\bmod 5$.
[The simplicial prism identity](https://stacks.math.columbia.edu/tag/019S)

On this even sphere one can also preserve the integral source exactly.
For $j\ge1$, transposing the first two factors of the top shuffle of
$W_j$ multiplies it by $(-1)^{8\cdot8}=1$. Folding the bracket changes
its sign. The shuffle terms therefore cancel in pairs. Since the
projection factors through this top generator on normalized chains,
its composite with the bracket map is zero simplicially as well. Every
mixed coloring contains a $W_j$ with $j\ge1$, so its lower endpoint
vanishes after folding in every degree. Consequently
$\partial P_t\alpha=\binom{45}{t}\alpha$ for $t=1,5,9$. The identity
$$
2\binom{45}{9}-\binom{45}{5}-39{,}357{,}878\binom{45}{1}=1
$$
gives an integral degree-47 Lie chain
$Z=2P_9\alpha-P_5\alpha-39{,}357{,}878P_1\alpha$ with
$\partial Z=\alpha$. In degree 47 the Moore differential is $-d_{47}$.
Thus a Moore group lift of $Z$ has last face $-\alpha$ in weight 45.
Multiplying the current representative by this lift puts its last face
in $\gamma_{46}$ and preserves its weight-25 class.

More generally, for an intermediate weight $m\equiv1\pmod4$ divisible by
five, write $m=5^e u$ with $5\nmid u$ and mark $t=5^e$ positions.
If $m$ is not a power of five, then $u\ge9$. Some tensor input has
length at least $u$ and $\binom{m}{t}\equiv u\pmod5$, by taking the
coefficient of $x^{5^e}$ in $(1+x)^m\equiv(1+x^{5^e})^u\pmod5$.
This gives a correction by a unit at all 28 such weights below 625.
At 125 every mixed binomial coefficient is divisible by five. The
construction up to that layer is recursive; the coefficients of the
resulting weight-125 boundary depend on the chosen lifts. An [ordered coefficient](#a-coefficient-of-the-degree-46-last-face) is computed below for a specified choice.

## Coefficient fibers of the primitive

Given a degree-47 word, the coefficient of $h\alpha$ can be computed by
running the matching backward. No source word contributes unless the probe
is a matched upper word. Its matched lower word always contributes.
For a lower word with pivot column $C$ and pivot factor $b$, the matched
split is $(C\setminus\{b\},\{b\})$. The only possible unmatched upper
word with this lower face splits the same column as
$(\{b\},C\setminus\{b\})$. Indeed a merge that leaves the upper pivot
singleton in place cannot give a lower word unless it first breaks the
sorted prefix. In that case the new demanded factor is precisely the
singleton consumed by the merge. The remaining possibility is the
merge of an upper pivot singleton with its right neighbor.

The transpose of the inverse boundary matrix therefore follows one
chain and multiplies the successive face signs, with a minus sign for
each unmatched step. Along this reverse chain the sorted prefix grows,
or, with the same prefix, the pivot moves left. For a probe in degree
$q$ there are at most $O(q^2)$ contributing source words, independent
of the number of tensor factors. On small complexes the reverse method
gives the same coefficients as forward contraction on 1,750 probes.

For a weight-29 probe on the compact lift of $\mu_1\lambda_4$, there are
two preimages in the contraction. Let $D$ be the suspended inner shuffle's
last face, and let $B$ be the suspended inner Bockstein lift. Write $C$
for the outer Bockstein with the common final cut removed. Through weight
29, each contributing outer term has five nonconstant inputs. On
covering probes the two group products of the compact lift give
$C(D)-5^5 C(B)$, with $C$ evaluated by multilinear substitution.
In the first product the sum of the faces before the last vanishes
because the outer Bockstein is a cycle. In the second product their
sum is the boundary of the outer shuffle with its final cut removed.
That boundary is $5C$, with the negative sign from taking an unsigned
last face in odd degree. Its last raw face substitutes the inner
Bockstein's last face in every input, so begins in weight 30.

For the two probes the only supported split has block sizes
$(5,5,9,5,5)$. The outer Bockstein coefficient of the second is zero.
The first has coefficient $-3750$ before the power corrections at
weights 26 through 28. Neither probe has adjacent equal letters.
Each power correction consequently scales its weight-29 coefficient
by $2^{29}-2^k$ at the cleared weight $k$. The signed reverse
fiber gives the tensor primitive coefficient
$190405816589304095016222720000$.

To query $D_{29}h\alpha$ on the same word, fix the letter that
begins the input of the left-nested commutator. If it occurs after $j$
letters in the output, the inverse terms interleave the reversed left
part and the right part, with sign $(-1)^j$. For this probe the cut
matching never uses up the cuts of the first factor. Thus each choice
of that factor has one reverse fiber shared by every interleaving of
the remaining factors. Any contributing block has length from five to
nine, at most five distinct cut sets, and a union of at most 15 cuts.
Applying these bounds during the interleaving gives 106 candidate
paths, with 12 nonzero contributions. The coefficient of the Lie
primitive at the selected word is $761623266357216380064890880000$.
The full weight-29 group correction requires the other coefficients.

## Finite precision at a weight divisible by five

Suppose $\alpha$ is the weight-$m$ cycle of a last face, where
$m=5^e u$ and $u$ is prime to five. Find a Lie chain $z$ with
$\partial z\equiv\alpha \pmod{5^e}$. In integral normalized chains put
$\beta=(\alpha-\partial z)/5^e$. It is a cycle, so the integral tensor
contraction and Dynkin operator give
$$
\partial\bigl(u z+D_m h\beta\bigr)
 = u\partial z+m\beta
 = u\alpha .
$$
This supplies the desired correction up to the unit $u$. The division
can be checked in the tensor lattice. The integral Lyndon basis
makes the Lie inclusion saturated degree by degree. Normalization is
exact and its image in a degreewise quotient is a direct summand,
so the normalized Lie inclusion remains saturated.

In this approach weight 45 calls for a solve over $\mathbb F_5$. Of the 28 non-prime-power
weights missed by both rules, 24 require one base-five digit, and
weights 225, 325, 425 and 525 require two. The calibration above
shows that the weight-125 obstruction class vanishes. Finding the
actual primitive at that layer still requires the last-face chain.
A degree-two circle cycle in integral weight 10 gives a small exact example. A modular primitive leaves ten
nonzero residual terms after division by five, and the displayed formula
gives an integral primitive of twice the original cycle.

### Weight 45 in degrees 47 and 46

A control in $F[S^8]$ has the same sphere, degrees and weights as
the proposed lift. Its source is constructed independently of the
stem-39 class. In degree 47, take the seven eight-cut intervals
starting at $1,8,15,22,29,36,39$, and the additional cut set
$(1,2,3,4,5,6,7,47)$. For a bracket using all eight cut sets, the only
surviving face is $d_{46}$. Its group Moore projection is
$W(s_{46}d_{46}W)^{-1}$, with last face $(d_{46}W)^{-1}$.

Use two weight-45 left combs $P,Q$ whose repeated first two letters
have different multiplicities. Their normalized boundaries are
independent modulo five. Take
$\alpha=11\partial P-6\partial Q$.
The modular equation has solution $z=P+4Q$, and
$\beta=(\alpha-\partial z)/5$ has 10,656 nonzero ordered
coefficients. In each term of $\beta$, move one occurrence of
cut 46 to 47. The letter containing the moved cut occurs at least
twice, so the unchanged occurrences still kill all earlier faces.
Face 46 restores the term and face 47 kills it. This gives a tensor
chain $h$ with $\partial h=\beta$.

The correction $Z=9z+D_{45}h$ satisfies $\partial Z=9\alpha$ by
the Dynkin identity. Two ordered coefficient checks independently
verify cancellation of the weight-45 terms in the group last face.
The control word starts with an all-face cycle of weight 25 with leading coefficient one,
followed by the Moore lifts of $P^{11}$ and $Q^{-6}$. Raise it to
the ninth power and multiply by the inverse Moore lift of $Z$.
The resulting weight-25 coefficient is nine, and the last face
belongs to $\gamma_{46}$. This control tests the correction in the
desired degrees. The coloring construction above applies directly to the
leading cycle of the stem-39 source.

## The weight-125 obstruction

Let $C=N L^{125}(V)$ for $V=\widetilde{\mathbb Z}[S^8]$. Write $\alpha\in C_{46}$ for the weight-125 part of the last face after the earlier corrections. In the first page of the accelerated sequence, give $\mu_i\lambda_{5-i}$ the coefficient $c_i\in\mathbb F_5$ for $1\le i\le4$. The coordinates of its first differential at $\lambda_i\mu_{4-i}\lambda_1$, for $i=1,2,3$, are
$$
(c_1+c_4,\quad c_2-c_4,\quad c_3+c_4).
$$
The full matrix has twelve rows and rank three. These three rows are independent, so they detect its entire image. The calibrated source $(1,-1,1,-1)$ gives $(0,0,0)$. Taking all four signs positive gives $(2,0,2)$. These are coordinates of **homology classes**. A single ordered tensor coefficient of a boundary can be nonzero. [Lambda differential](https://arxiv.org/html/1503.08314v3#S3.SS3)

A modular filling of the actual chain would suffice to lift it integrally. For the coloring prisms above, $\partial P_t+P_t\partial=\binom{125}{t}\,\mathrm{id}$. Since $\binom{125}{25}\equiv5\pmod{125}$, define
$$
K=P_{25}-\frac{\binom{125}{25}-5}{125}P_1.
$$
Then $\partial K+K\partial=5\,\mathrm{id}$. If $z\in C_{47}$ lifts a solution of $\partial z\equiv\alpha\pmod5$, the integral chain $\beta=(\alpha-\partial z)/5$ is a cycle. Consequently $\partial(z+K\beta)=\alpha$. This replaces the solve modulo 125 in the Dynkin construction by a solve modulo five. The three homology coordinates decide existence. They do not produce $z$.

### A coefficient of the degree-46 last face

For the compact alternating source, there is a choice of lower corrections and an ordered word $w$ of 125 distinct generators for which
$$
[w]b_{125}\equiv1250\pmod{5^8}.
$$
Thus this representative has last face in $\gamma_{125}\setminus\gamma_{126}$. Its coefficient has five-adic valuation four. The homology calculation above says the leading Lie cycle is a boundary. It need not be the zero chain.

Use the five pairs $(12,45,13,89,67)$ in that order, repeated five times. For each pair adjoin cuts $10,\ldots,46$. On these 39 cuts place the five eight-cut letters of the one-stage $\lambda_4$ mark, permuting its local coordinates $2,\ldots,39$ while fixing cut 1. Choose the permutations by the experiment's deterministic search. Every resulting block has inner Bockstein coefficient one and inner last-face coefficient five, and all 125 letters are distinct. The unsigned claim depends on the order of the group products: use lexicographically ordered partitions and orders of the remaining four generators in each commutator, with the least generator first.

Compute the Magnus coefficient in the quotient that kills every word with a repeated generator. Faces and degeneracies preserve this ideal. In this quotient a five-fold group commutator of individual generators equals one plus its homogeneous Lie bracket, since a longer word on those five generators repeats a letter. Consequently each interval used to read $w$ begins and ends on a five-letter block boundary. Two consecutive blocks cover 41 cuts, too many for any one inner factor. Each block covers 39, so only the fourth summand of the compact source can contribute. Any five consecutive blocks cover all 46 cuts, so terms coming from degeneracies of an outer word give zero on every positive interval of that word.

Let $A$ be the matrix for the last face of the first word in the fourth summand of the compact lift. A matrix entry from $j$ to $k$ reads blocks $j+1,\ldots,k$; multiplication sums over their consecutive factorizations. The block with pair 89 excludes earlier faces of the first word: if the inner 40-cut generator survives, the block omits its first cut. The raw top shuffle covers all 40 cuts, its zeroth face vanishes, and each later Moore degeneracy omits a different cut. A face deleting an interior value of the inner generator vanishes by Moore normalization. For the second word (before raising it to $5^4$), enumerating the preimages of the outer pairs leaves only face 1, with matrix $S$. At the last face an inner Bockstein has zero leading boundary, and no single inner factor can cover two blocks. Both surviving faces have positive sign in the unsigned Moore last face in degree 47. The calibrated fourth summand has exponent $-1$, so the matrix to evaluate is $(AS^{625})^{-1}$.

Work modulo $390625$. Every positive entry of this last matrix is divisible by 625, so products of two positive entries vanish. The upper-right entry of $A$ is zero. As a numerical check, the upper-right entries of $(S-I)^j$ for $j=1,\ldots,5$ are $24,703,3714,6150,3125$ modulo $390625$. Higher powers vanish there. The binomial expansion gives $-1250$ for $S^{625}-I$ at that entry, yielding $+1250$ after inversion.

To propagate this coefficient, choose the lower corrections as follows. This specifies a representative independently of the earlier choices at weights 29 through 45. For $26\le m<125$, the weight-$m$ cycle can be filled after multiplication by an integer $d$ prime to five. Indeed some mixed coloring has multiplicity prime to five: take a nonzero base-five digit and choose a proper marking size $5^a$ at that digit. Use the coloring prism on the even sphere. Choose the sign of the resulting Moore Lie chain $Z$ so that its last face is $-d\alpha_m$.

Write $Z$ as an integral sum of iterated brackets and lift the brackets to group commutators $g_j$. In the quotient of distinct-letter words their images are $1+L_j$, where $L_j$ has degree $m$ and $L_j^2=0$. A product $F$ of powers of the $g_j$ has leading term $Z$ in the Lie layer. Through weight 125 its logarithm has at most $\lfloor 125/m\rfloor\le4$ homogeneous terms in these inputs, so all logarithm and exponential denominators are units at five. Successively for $r=2,\ldots,\lfloor125/m\rfloor$ replace the formal word $F$ by
$$
 F(g_1^2,\ldots,g_N^2)\,F(g_1,\ldots,g_N)^{-2^r}.
$$
Squaring each input doubles $L_j$. At stage $r$, the two linear log terms commute with each other and all intervening log terms have been killed. Thus the degree-$r$ log term cancels and the linear one is multiplied by $2-2^r$. The resulting group word projects to $\exp(cZ)$ in distinct-letter words through weight 125, with $c=\prod_r(2-2^r)$ prime to five. Moore-project it in the full group. Since the earlier faces of $Z$ vanish, this preserves that exponential in the quotient.

Choose an integer $s$ with $u=scd\equiv1\pmod{5^8}$. Raise the current source to $u$ and multiply by the $s$th power of the correcting word. The leading last face cancels exactly at weight $m$, and the weight-25 source is unchanged modulo five. In the interval matrix the correcting last face is $\exp(-u\alpha_m)$. All positive entries remain divisible by 625. Consequently multiplication at this precision removes just the weight-$m$ entries while preserving the entries of higher weight. Positive entries have lengths divisible by five throughout the distinct-letter quotient, so the interval matrix used here includes every split that contributes to $w$. Iterating to $m=124$ proves the displayed residue for the corrected last face. The calculation gives one coordinate of this cycle; an explicit filling requires its other coordinates or an operator on the entire cycle.

### How many distinct cut sets matter?

The support of a tensor word here means the set of **distinct eight-cut generators** in the word. Filter $C$ by the number $k$ of elements of this support. A face can identify two generators or send one to the basepoint, so it preserves the filtration. The quotient for support exactly $k$ has a geometric description. Take ordered $k$-tuples of points of the simplicial sphere. Collapse a tuple if a coordinate is the basepoint or two coordinates coincide. Tensor its reduced chains over $\mathbb Z[\Sigma_k]$ with the degree-125 Lie expressions on $k$ named letters in which every name occurs. Substitution of the tuple for the names gives the support quotient degree by degree. Relabeling the tuple accounts for all choices of names.

After realization the pointed space of tuples is the one-point compactification of the ordered configuration space $\mathrm{Conf}_k(\mathbb R^8)$. Its reduced homology in degree $i$ is the Borel–Moore homology of configurations, hence the ordinary cohomology in degree $8k-i$ by oriented duality. Forgetting the last point has fiber $\mathbb R^8$ minus $k-1$ points, homotopy equivalent to a wedge of $7$-spheres for $k\ge2$. The bases are simply connected, and induction using the fibration gives zero cohomology above $7(k-1)$. Thus the tuple complex is exact in degrees $i<k+7$. Its normalized chains are free over $\mathbb Z[\Sigma_k]$ because the action on nondegenerate, nonbasepoint tuples is free. Starting in degree zero, the exact sequences split in this range by induction on degree. Tensoring with the Lie expressions therefore preserves the vanishing even at five. [Fadell and Neuwirth, Theorem 1](https://www.mscand.dk/article/download/10517/8538#page=1)

In degree 46 the inclusion of words with at most **39** distinct generators is surjective on homology. Allowing **40** gives an isomorphism, because all higher support quotients vanish in both degrees 46 and 47. In particular, once a degree-46 boundary has been reduced to at most 39 distinct generators per word, a filling can be sought among words with at most 40. Reducing the original chain to that support also requires keeping the boundaries used in the reduction. The same proof applies at weight 625. Counting distinct letters in a probe can therefore inform a search, even though the probe alone may detect boundaries.

### Testing a horn filler on the missing face

Work over $\mathbb F_5$. Use the Moore convention $N_q=\bigcap_{i<q}\ker d_i$, with differential $(-1)^q d_q$. A filling of the degree-46 cycle $a$ must have $d_0z=\cdots=d_{46}z=0$ and $d_{47}z=-a$. The additive horn filler in `tensor_ops` uses the specified faces and degeneracies. If face 47 is omitted, these data are all zero and the algorithm returns zero. If face 46 is omitted and face 47 is prescribed as $-a$, the algorithm returns $-s_{46}a$. Its faces 46 and 47 are both $-a$, so its signed boundary is zero.

The same algorithm tests candidate Lie chains without a dense array. For a degree-47 candidate $u$, subtract the library's filler of its horn missing face 47. The difference has zero faces through 46. Its signed last face can now be compared with $a$. We tested this procedure on a nonzero degree-46 Lie cycle of weight 125. Take the left-nested bracket on the eight-cut letters $(1,\ldots,7,46)$, $(7,\ldots,14)$, $(14,\ldots,21)$, $(21,\ldots,28)$, $(28,\ldots,35)$, $(35,\ldots,42)$ and $(39,\ldots,46)$, with multiplicities $1,1,1,1,1,20,100$ in that order. Every face kills at least one letter. Searching the inverse cut faces finds a seed $u$ by moving cut 46 of the first letter to 47. Its only nonzero face is $d_{46}u=a$. The horn correction gives $z=u-s_{46}a$. All 47 required zero faces and the signed last face were checked. The target has 400 nonzero ordered tensor coefficients modulo five. This control is independent of the Curtis last face $b_{125}$.

For the latter cycle the support bound above also admits a constructive reduction. To a cut word associate the distinct nonempty initial segments of its cut sets, sorted lexicographically. Group these prefixes by their last cut. In the first disagreement with the sorted singleton levels, split the distinguished prefix to a new level immediately to the right of its peers, if it shares its level. The matching face restores the word with coefficient $(-1)^j$ for a split at cut $j$. Recursively subtract the matched lifts of the other boundary terms. Use zero on words with at most 39 distinct cut sets. The split acts by the same substitution on every occurrence of a letter within a multidegree, so it applies to Lie expressions. A critical word with $k$ distinct eight-cut sets has at least $k+7$ singleton levels. In degree 46 all critical words therefore have at most 39 distinct cut sets. The experiment checks the resulting operator $h$ in small complexes and on a weight-125 Lie control. Applied to a cycle it leaves the residual $a-\partial h(a)$ at support at most 39. For coefficients of the actual residual, see [the weight-125 reduction below](#reducing-the-actual-weight-125-cycle-modulo-five).

### A horn correction on a nonzero part of the Curtis cycle

For the same choice of lower corrections, a second calculation gives an ordered coefficient of $b_{125}$ equal to **one modulo five**. Form 25 blocks of five distinct letters. Their ten successive runs have lengths $(3,3,2,2,2,3,3,3,2,2)$ and use the five pairs of the preceding squarefree calculation twice. Each block covers all 39 cuts in its run. Its two lifts to shuffle partitions of 40 cuts cancel in weight five modulo five. Their order in the group word matters in weights ten and fifteen: the inverse first face of the inner shuffle has coefficient one on each entire run chosen by the reproducible search.

An inner factor contributing modulo five consumes at least two blocks. It cannot cross a run boundary, where the union has 41 cuts. Five inner factors therefore visit five consecutive runs, covering all 46 cuts and including the pair $(8,9)$. This excludes the extra degenerate and early outer faces as in the preceding calculation. The interval matrix on the 26 block endpoints gives one in its upper-right entry after all lower-weight corrections. A second calculation uses the literal outer group word. A product of two nonconstant terms can split the complete probe only between runs five and six. The two parts have widths 12 and 13. Clearing width 12 on the right leaves the complete entry alone. By the time width 13 is cleared, the width-12 left entry is zero.

Permuting the five letters inside any one block preserves the two lifted partitions and their coefficients modulo five. In a lifted partition the order-dependent factor is $(-1)^j\binom4j$, where $j$ is the position of its least letter counted from zero. All five factors equal one modulo five. Consequently $b_{125}$ has coefficient one on **all $(5!)^{25}$** words obtained by independently reordering the letters within the 25 blocks.

There is a single Lie chain matching these coefficients. In each block sum the 24 left-nested brackets obtained by fixing the first letter and permuting the other four. Its tensor expansion has coefficient one on every order modulo five by the same binomial identity. Take the left-nested bracket of the resulting 25 Lie elements in block order. To obtain a degree-47 seed $u$, move cut 46 to 47 in the first letter alone. Subtract the library filler of the horn of $u$ missing face 47. The program computes the resulting $z$ as 5,472 signed substitutions in the same bracket expression and checks every face through 46. In the multiset of the original 125 letters, $-d_{47}z$ is the original bracket expression. Only its straight outer block order contributes to the measured words. Thus the residual vanishes on the entire stated family. Changing the search seed from 0 to 1 gives a second word with Curtis coefficient one. No term of $d_{47}z$ even has that multiset of letters, so its coefficient there is zero. This exhibits a nonzero residual for this particular partial filling.

### Solving for Lie-chain coefficients with Drinfeld isogenies

Suppose a candidate filling is an unknown linear combination of specified degree-47 Lie chains over $\mathbb F_5$. One can solve for the coefficients without first expanding each bracket into tensor words. Take $K=\mathbb F_{5^{128}}$ and let $\tau(x)=x^5$. Assign a scalar $a_c\in K$ to each degree-46 cut generator $c$. In the ring of additive polynomials, substitution of $a_c\tau$ for $c$ sends an ordered word to
$$
c_1\cdots c_{125}\longmapsto
\left(\prod_{j=1}^{125}a_{c_j}^{5^{j-1}}\right)\tau^{125}.
$$
The base-five digits of the exponent of $a_c$ give all positions occupied by $c$. Distinct words therefore give distinct formal monomials, including words with repeated letters. For a fixed nonzero residual and independently uniform assignments in $K$, the polynomial zero bound gives a probability at most $(5^{125}-1)/(4\cdot 5^{128})<1/500$ of evaluating to zero. To evaluate a face of a candidate chain, first apply that face to its letters and then use the same assignment as for the target.

The common factor $\tau^{125}$ leaves one field element for each candidate boundary. To determine their $\mathbb F_5$-span, start with $P(X)=X$. For a boundary value $b$ with $u=P(b)\ne0$, replace $P$ by $P^5-u^4P$. The polynomial $X^5-u^4X$ has kernel $\mathbb F_5u$, so this step enlarges the old kernel by precisely the line represented by $b$ modulo that kernel. Each factor commutes with $\tau^{128}$ and is an isogeny of the Drinfeld $\mathbb F_5[U]$-module over $K$ defined by $U\mapsto\tau^{128}$. The final kernel is the span of the evaluated boundaries. Reversing the factors gives their coefficients for any target in that span. The corresponding chain can then be checked against the original target. [Poonen, Definition 3.8](https://math.mit.edu/~poonen/papers/drinfeld.pdf#page=6)

For a control, use the seven cuts of the weight-125 example above, denoted in their given order by $a,b,c,d,e,f,h$. Form $[a,[b,[c,[d,e]]]]$, take 20 successive right brackets with $f$ and then 100 with $h$. As candidates, lift the 24 left-nested brackets beginning with $a$ and permuting $b,c,d,e$, with the same final 120 brackets. One field evaluation gave 24 independent boundary values. Isogeny division used eight lifts. Direct calculation gave $d_0z=\cdots=d_{46}z=0$ and $-d_{47}z$ equal to the target on its full expansion of 400 tensor words.

For the Curtis cycle $b_{125}$, the entire signed last face of the earlier 5,472-term trial chain can be evaluated this way. Its 2,736 substitutions use 2,355 distinct symmetrized five-letter blocks. The corrected Curtis target is available on two distinct-letter probes. Its coefficient is one on each. This rules out every filling obtained solely by raising the weight of lower-weight chains through substitutions $c\mapsto\sum_j t_j c^{5^j}$ applied separately to each generator: every raised term repeats a letter, and taking a nonzero face preserves that repetition. An evaluation of the full target requires the ordered group lifts used in the lower-weight corrections, including their terms with repeated generators. The distinct-letter calculation omits those terms.

### Repeated generators in the degree-46 last face

Fix the integral lower lifts described below. The weight-125 Curtis target has coefficient one modulo five on a word in **36 distinct eight-cut generators**. Two generators occur twice, fifteen occur three times and nineteen occur four times. All 2,736 terms in the signed last face of the earlier trial use 125 distinct generators. Consequently its coefficient on the new word is zero.

To specify the lower lifts, put $Q=5^8$. In the Magnus expansion $g_c=1+X_c$, discard monomials containing five occurrences of any one generator. Every nonzero face or degeneracy sends each generator to one generator, so substitution preserves the discarded ideal. Put $Y_c=\log(1+X_c)$. The logarithm and its inverse exponential require only denominators prime to five in each individual letter. [Massuyeau, Examples 2.6 and 2.9](https://www.numdam.org/article/BSMF_2012__140_1_101_0.pdf#page=18)

Here is an integral group word that lifts a Lie bracket in these coordinates. Given $A=\exp X$ and $B=\exp Y$, form $q_{st}=(A^s)^{-1}(B^t)^{-1}A^sB^t$ for $1\le s,t\le4$. Each nonconstant term of $q_{st}$ uses both inputs. Put $(h_1,h_2,h_3,h_4)=(48,-36,16,-3)$. The sums $\sum_s h_s s^j$ for $j=1,2,3,4$ are $12,0,0,0$. In $\sum_{s,t}h_sh_t\log q_{st}$ only bidegree $(1,1)$ survives, giving $144[X,Y]$. Start with the lexicographically ordered product of $q_{st}^{h_sh_t}$. Apply the preceding product construction at degrees $2,3,4$ in the $q_{st}$. The resulting word $W$ has logarithm $N[X,Y]$, with $N=144(-2)(-6)(-14)=-24192$. Take $W^{91472}q_{11}^{5665Q}$. Its integral coefficient of the leading bracket is exactly $91472N+5665Q=1$, and $q_{11}^{Q}=1$ in the quotient modulo $Q$. This gives $\exp([X,Y])$ there. The experiment checks all 251 coefficients in the two-letter quotient, including the constant.

Apply this construction recursively to the named leaves of each lower Lie bracket, then identify leaves carrying the same generator. A term using either subtree five times uses some leaf of that subtree at least five times. Thus the same truncation applies at each vertex. At weights $26\le m<125$ at most four weight-$m$ factors fit through weight 125. The earlier product and Moore constructions therefore give the prescribed exponential for a sum of brackets while retaining the integral leading correction. This specifies a representative agreeing with the distinct-letter calculation. The coefficient below concerns that choice of lifts.

Read the new word in 25 successive blocks of five letters with the same ten run lengths as above. Every six successive letters are distinct. An elementary five-fold commutator uses at most five named letters in every monomial, and each nonconstant term has degree at least five. It can therefore consume exactly five letters of this word. This accounts for every split at a block boundary, even though generators recur in later blocks. Each block covers its prescribed 39 cuts. Consecutive runs together cover 41 cuts, and any five consecutive runs cover all 46 and include the pair $(8,9)$. The face exclusions of the distinct-letter calculation still apply. Moreover $X_c^2$ acts as zero on every interval of the word because consecutive letters differ. Thus $Y_c$ and $X_c$ have the same interval matrix. Each lower correction is consequently the exponential of the negative of the current weight component on this interval matrix, applied on the right. The raw and corrected upper-right entries of the 26-by-26 matrix are both one modulo five.

The same coefficient holds for **800778864766211940836966400000000000** distinct orders. Keep the blocks fixed and permute their five letters separately. Every permutation has the same two shuffle lifts and coefficients modulo five. To keep all six-letter windows distinct, a letter shared by adjacent blocks must occupy a strictly later position in the second block. Counting the allowed transitions between the $5!$ permutations of successive blocks gives the stated integer.

There is an explicit partial filling. In each block take the sum of the 24 left-nested brackets beginning with its first letter. Bracket these 25 Lie elements to the left, in order, to obtain $P$ in degree 46. Each block has coefficient one on every ordering modulo five. The first block has a unique multiset, so the first block of a measured word must come from that input. In expanding the outer bracket, all subsequent blocks must have been appended on the right. Hence $P$ has coefficient one on every measured word.

For a Lie polynomial $x$ with this multiset of letters, regard its cuts as degree-47 cuts. Choose a generator $c$ of multiplicity three containing cut 46, and let $c'$ replace its cut 46 with 47. Define $H(x)$ to be twice the coefficient of $t$ after substituting $c+tc'$ for $c$. Extracting the coefficient gives a sum of Lie brackets in which exactly one occurrence has moved. With the normalized quotient differential over $\mathbb F_5$, face 46 folds each of the three choices back onto $x$ with positive sign, and $2\cdot3=1\pmod5$. Face 47 kills $c'$. Every surviving earlier face contains cut 46 just once, inherited from cut 47. Thus $\partial H(x)-x$ is supported entirely on words containing cut 46 once. The measured words contain it 25 times. Taking $x=P$ supplies all their missing coefficients. On the displayed ordered word the normalized boundary has 27 other terms, each containing cut 46 once. Determining the difference between the full target and the candidate requires additional multidegrees.

### The 27 coefficients with one terminal cut

The weight-125 target has coefficient zero modulo five on each of the 27 words produced by the terminal polarization above. The full Lie-chain boundary has coefficient two on nine and three on eighteen. The three occurrences of the polarized generator occupy slots 14, 29 and 89, counted from zero. For each slot the values are as follows.

| Degree-47 face | Curtis target | Polarized boundary |
| --- | ---: | ---: |
| 2, 22, 30 | 0 | 2 |
| 3, 5, 7, 9, 33, 37 | 0 | 3 |

To see the cancellation, fix one of these words and mark the five-letter block containing its unique occurrence of cut 46. Every six successive letters are distinct, so a positive term of an elementary five-fold commutator can use exactly five letters. Every block covers 38 or 39 cuts. This excludes the first three compact summands, whose inner degrees are at most 32. The second group word in the fourth summand occurs to the power 625. This power is the identity on the interval matrices over $\mathbb F_5$, since their strictly upper triangular parts have nilpotence index at most 126.

It remains to consider the top shuffle on 40 cuts and its simplicial pullbacks. A raw partition uses each of the 40 cuts exactly once. For a pullback along a monotone map from $[46]$ to $[40]$ to read the marked block, the map must therefore jump at 46. Every surviving commutator in that pullback then uses cut 46. An interval crossing the marked block can receive a contribution from only one elementary commutator, and that contribution occupies the marked block alone. In degree five the sum of the commutators is the signed tensor shuffle modulo five. The five letters of the marked block use fewer than 40 distinct cuts. At least two successive cuts upstairs must therefore merge. Interchanging these two cuts in their two slots gives the same image with opposite shuffle sign. A merge within one slot gives the basepoint. Thus the coefficient vanishes.

For every raw interval matrix, all entries crossing the marked block are zero. Products and inverses preserve these zeros, as do taking a single weight component and exponentiating it. The Moore products and the prescribed lower lifts consequently give zero for the corrected coefficient. As an independent computation, enumerate all lifts of each five-letter block to ordered shuffle partitions. The cut multiplicities specify the increments of the monotone map. Evaluating the resulting matrices gives zero on every crossing interval in 111 rank-39 and 441 rank-40 pullbacks. On the original word the same procedure recovers all ten nonzero run coefficients.

A different lift preserves the measured unit coefficients and agrees on all 27 zeros. Lift every generator through face 1. When a generator contains cut 1, use its later preimage if the generator also contains 2 or 3, and its earlier preimage otherwise. Apply this substitution to the Lie polynomial $P$ above and take its negative. In the signed boundary, face 1 restores $P$. Every other surviving face has 11 occurrences of cut 1 where the original has 22. All surviving faces have 25 occurrences of cut 46. These counts hold on every permutation appearing in the Lie polynomial.

This still leaves a nonzero residual. On the words obtained in the original block order from faces 23, 31, 34 and 38 of the new lift, the boundary coefficients are respectively $1,1,4,4$. In each case the raw interval matrices have a block position across which every entry vanishes, giving corrected target coefficient zero. The full weight-125 filling remains open.

### A signed sum over the orders of the last 37 cuts

Let $U$ be the degree-47 first-cut lift above, including its minus sign. The four unwanted faces of $U$ merge adjacent cuts. Exchanging two cuts just before their merger gives the same face. This suggests summing lifts with the sign of the cut order.

Keep cuts 1 through 10 fixed upstairs. On the labels 11 through 47 impose $a\prec b$ whenever $a<b$ occur in the same generator, and take the transitive closure. For a linear extension $\sigma$, replace each of these labels by its position in the new order, starting at 11. Write $U_\sigma$ for the Lie polynomial with the relabelled generators. In the normalized ordinary Lie complex over $\mathbb F_5$, put
$$
Z=\sum_\sigma \mathrm{sgn}(\sigma)U_\sigma .
$$
For $11\le i\le46$, consider the two labels occupying positions $i$ and $i+1$. If one generator contains both, $d_i$ kills that generator and hence the multilinear bracket in its named slots. Otherwise the labels are incomparable. Indeed, any strict intermediate element would have to occupy a position between them. Exchanging the two labels gives another linear extension with identical face and opposite sign. Thus $d_iZ=0$ on this entire range. The 125 letter positions in the bracket stay fixed. The permutation acts on their cut coordinates.

Each of those 37 columns occurs 25 times. The four old error words each have a merged late column occurring 50 times. Every surviving early face of $Z$ retains 25 occurrences at each position from 11 through 46. The old error words are therefore absent even as contributions from other faces. The 27 words with a single terminal cut are absent for the same reason.

The partial order splits into a chain of 13 labels, 11 through 23, and a disjoint set of 24 labels with 12 linear extensions. There are $12\binom{37}{13}=42{,}749{,}607{,}600$ orders. Face 1 gives a distinct multiset of generators for each. Downstairs, a generator containing an early cut from 1 through 9 uses only the first group of tail labels. The union of its tail cuts, taken over these generators, recovers the positions of the 13 labels. For each placement the twelve orders of the other labels give pairwise distinct multisets. Face 1 has 22 occurrences of cut 1. The other surviving faces have eleven, so their coefficients cannot interfere.

For each order, the corrected Curtis target on the marked word is $\mathrm{sgn}(\sigma)$ modulo five. To compute it, consider the two lifted shuffle partitions of each five-letter block. In both partitions the two rows containing the split early cut come first in lexicographic order. Their tails come entirely from the group of 13. The last three rows use only the group of 24. Interleaving the groups therefore preserves comparisons between partitions for a fixed order within each group. Every partition uses each tail label once, so the sign of each five-letter factor changes by the sign of the interleaving. For all twelve orders of the second group the finite calculation verifies the signed factor sequence in each of the ten runs. A common sign $s$ on one-block entries acts by diagonal conjugation, multiplying an interval of $k$ blocks by $s^k$. This commutes with matrix products, inversion and the homogeneous lower corrections. At the full interval the multiplier is $s^{25}=s$. The same argument applies to each of the previously counted internal block orders having six different letters in every six successive positions.

The surviving early faces still leave a discrepancy. For the original cut order, the word of face 3 has coefficient one in $\partial Z$. On that word every block covers cuts 11 through 46. An outer Moore mask has vertex map $t\mapsto t+\delta_t$, with $\delta_t$ equal to zero or one. A descent across a required cut omits it. An ascent there skips an interior index of the inner Moore word. Hence only masks constant from 10 through 46 can act. Among these $2^{11}$ masks, at most three distinct outer pairs give nonidentity inner interval matrices for the face-3 word. Each outer Bockstein commutator requires five distinct pairs, so the corrected target is zero there. The earlier compact terms and the 625th power vanish by the preceding support and nilpotence bounds. The first nine cut counts distinguish face 3 from the other surviving faces, and the low-generator test above distinguishes its original order from all other orders.

There is also a missing positive coefficient. In the original degree-46 word, exchange cut labels 10 and 11, sorting the cuts within each generator afterwards. The ten-run calculation gives corrected target one. Four letters now contain $\{1,2,10\}$. In an admissible face-1 order the first tail position can come only from original label 10 or 23, neither of which lies in a generator with both 1 and 2. The other faces have only eleven occurrences of cut 1, whereas this word has 22. Its coefficient in $\partial Z$ is therefore zero. The full filling remains open.

### Cancelling the early faces in the first five runs

There are two errors to correct in the preceding chain. Its third face contributes one on a word whose target is zero. Its first face misses a word of target coefficient one, obtained by exchanging cuts 10 and 11 downstairs.

Keep the 125 slots of the bracket in their original order. In the first 60 slots (the first five runs), exchange upper cuts 3 and 4 and sort the cuts within each generator. Subtract the resulting bracket from the original one. Face 3 identifies cuts 3 and 4, so the two face images agree slot by slot and cancel. The target coefficient on the new face-1 word is $-1$ modulo five. Exchanging the cuts only in the first five runs matters here. Add a second copy of this difference, first exchanging upper cuts 11 and 12 throughout the original bracket. Its face 1 supplies the missing 10/11 word.

The same construction cancels three further faces. Let $H$ be the product of the symmetric groups on $\{3,4,5\}$, $\{6,7\}$ and $\{8,9\}$. Each permutation acts only in the first 60 slots. Let $S$ exchange upper cuts 11 and 12 in all slots, sorting each generator afterwards. For a seed $V$, let $\mathcal A(V)$ be the signed sum of its admissible late-cut orders as defined above, using the order within each generator of $V$. With the minus sign already included in $U$, take
$$
Z'=\sum_{g\in H}\mathrm{sgn}(g)\bigl(\mathcal A(gU)+\mathcal A(gSU)\bigr).
$$
For $i=3,4,6,8$, the adjacent transposition $(i,i+1)$ belongs to $H$. Pair $g$ with $(i,i+1)g$. Their $d_i$ agree on every slot and their signs are opposite. For $i=2,5,7,9$, a generator in the unchanged last five runs contains both adjacent cuts and is killed by $d_i$. The endpoint faces kill a generator, and the late-cut pairing still cancels $d_{11}$ through $d_{46}$ within each seed. Thus $\partial Z'=-d_1 Z'+d_{10} Z'$.

For each of the 48 seeds the interval calculation evaluates the corrected Curtis coefficient on its marked face-1 word. It tests the $2^{11}$ possible outer Moore masks with constant suffix, taking the inner matrices in each Bockstein commutator and applying the prescribed lower corrections. The result is $\mathrm{sgn}(g)$ for both $gU$ and $gSU$. For each of the twelve admissible orders of the high labels, every raw shuffle matrix is conjugate to the original by the diagonal with entries $1,s,s^2,\ldots,s^{25}$, where $s$ is the sign of that order. Interleaving low and high labels preserves the relative order within the two rows with early cuts and within the three rows with only high cuts of each lifted partition. It changes each block sign by the sign of the interleaving. The conjugation therefore passes through Moore normalization and the lower corrections.

There are $48\cdot12=576$ distinct multisets of generators before interleaving. In face 1, the generators containing an early cut recover all thirteen low positions. Hence the marked words give one matching coefficient in each of $576\binom{37}{13}=2{,}051{,}981{,}164{,}800$ distinct multidegrees. Face 10 cannot contribute there because it has eleven occurrences of cut 1 where face 1 has twenty-two. Both remaining faces still have 25 copies of the terminal cut, so the earlier 27 zero coefficients are preserved.

Two words distinguish the trial boundary from the target. The values below are residues modulo five.

| Marked word | Trial boundary | Corrected Curtis target |
| --- | ---: | ---: |
| Original face-3 word | 0 | 0 |
| Exchange of cuts 10 and 11 downstairs | 1 | 1 |
| Original face-10 word | 4 | 0 |
| Exchange of cuts 25 and 26 downstairs | 0 | 4 |

On the original face-10 word, the generators carrying an early cut contain exactly twelve low positions strictly above 10. The thirteenth was therefore the column merged at 10. These positions force the uninterleaved placement. Of its 576 representatives, just the original seed in its original order contributes, with sign $-1$. At most three outer pairs act on any Moore mask there, whereas a Bockstein commutator needs five. In the last row of the table, the generators containing only high labels determine their 24 positions. None of the twelve admissible orders gives their multiset after the exchange. Those two discrepancies remain for the weight-125 filling.

### Reducing the actual weight-125 cycle modulo five

Fix the lower lifts used above and write $b=b_{125}$. All coefficients in this section are taken in the normalized ordered tensor expansion of the ordinary Lie chain over $\mathbb F_5$. Its support on a word is the number of distinct eight-cut generators in that word. The prefix prism $h$ gives the homologous cycle $r=b-\partial h(b)$ with support at most 39. Three calculations determine parts of this reduction.

**One whole multidegree.** A multidegree specifies each generator and its multiplicity, allowing every order of the 125 letters. Take the face-1 multidegree $D$ obtained by exchanging cuts 6 and 7 and cuts 8 and 9 in the first 60 upper slots of the original seed. It has 40 distinct generators. The prism on its alphabet gives one signed substitution. Apply it to the entire Lie component $b_D$. Face 11 of the resulting degree-47 chain restores $b_D$ with positive boundary sign. The other nine surviving faces have distinct output multidegrees, all different from $D$. Thus $b'=b-\partial h(b_D)$ vanishes on the whole of $D$.

Three faces transfer coefficients to smaller supports. At each marked image word the original coefficient of $b$ is zero. To compute the contribution of $b_D$, distribute the merged generator names among their positions in every possible way with the prescribed multiplicities. Exactly one preimage has a nonzero coefficient in each calculation; its value is one. The signed results are as follows.

| Face | Distinct generators | Ordered preimages | Coefficient in $b'$ |
| --- | ---: | ---: | ---: |
| $d_2$ | 39 | 6 | 1 |
| $d_5$ | 39 | 6 | 4 |
| $d_7$ | 38 | 36 | 4 |

The remaining faces $d_3,d_9,d_{23},d_{31},d_{34},d_{38}$ have support 40. Subsequent cancellations can change the three displayed coefficients.

**A surviving coefficient and its correction.** Take the [explicit 35-generator word](../../experiments/curtis_weight125_reduced_unit.py) $w$. Its 125 slots contain 22 generators four times each, eleven three times each, and two twice each. The corrected Curtis coefficient is $[w]b=1$. To compute $[w]r$, enumerate the normalized degree-47 preimages of $w$ for each face. For an interior face a repeated generator may lift in two ways at different occurrences. It suffices to record which of those two lifts occur, since membership in the image of the prefix matching depends only on the set of generators. Of the 3,663 pairs of a face and a possible upper alphabet of size greater than 39, none is an output of the matching. The endpoint faces kill a letter in every normalized upper word. Hence $[w]\partial h(b)=0$ and $[w]r=1$.

There is a degree-47 Lie chain $Z$ on the same 35 names that removes this coefficient. Lift each generator through $d_1$, taking the later lift if it contains cut 1 and either 2 or 3, and the earlier lift otherwise. In the order of the slots of $w$, form the negative left-nested bracket of the lifted generators. This is $Z$. Of its eleven nondegenerate word faces, only $d_1$ contributes to the marked ordered coefficient in the bracket expansion. The boundary sign cancels the initial minus sign, giving $[w]\partial Z=1$. Consequently $[w]\,(r-\partial Z)=0$. Controlling the other coefficients changed by this boundary is a further filling problem.

The same example tests whether a correction is independent of the internal order of five-letter blocks. The ordinary left-nested bracket misses another unit obtained by exchanging the fourth and fifth letters of $w$. Instead, in each lifted block sum the 24 left-nested brackets with fixed first letter. Take the negative left-nested bracket of the 25 resulting Lie elements, in their original block order, and call it $Z_s$. In characteristic five the inner sum has coefficient $(-1)^j\binom4j=1$ on any ordering with $j$ letters before the fixed one. The corrected Curtis coefficient is also constant on the internal orders for which every six consecutive letters are distinct. For these orders the raw shuffle matrices depend only on the unordered blocks, so the outer Moore products and the lower corrections coincide. Counting admissible orders with the 120 possible permutations of the preceding block gives $2{,}132{,}271{,}602{,}244{,}727{,}603{,}200{,}000{,}000{,}000{,}000$ distinct words. On each, $r$ and $\partial Z_s$ have coefficient one.

Changing the **order of the blocks** detects a failure. Move block three to the front and choose the two internal permutations specified in the verifier. The corrected Curtis coefficient is zero. The prism exclusion still applies because the multiset of letters is unchanged, whereas $\partial Z_s$ has coefficient four. Thus $r-\partial Z_s$ has coefficient one on this explicit word.

At the level of a whole multidegree there is an exact alternative. Let $E$ be the multidegree of $w$, and $s$ the generatorwise face-1 lift just used. The upper-alphabet census applies to every ordering in $E$, so $r_E=b_E$. In the boundary of $-s(b_E)$ only face 1 returns to $E$, restoring $b_E$ with positive sign. The ten other surviving face substitutions have support 35 and lead out of $E$. This describes an exact transfer of that component in terms of $b_E$. Its full polynomial and the contributions to those other multidegrees remain to be evaluated.

**A second order of the cuts.** Reflect the cut coordinates of every letter by $j\mapsto q+1-j$ in degree $q$, keeping the letters in their original slots. Write $R_q$ for this reflection. Since $\partial R_q=(-1)^q R_{q-1}\partial$, the prism for the reflected order is $h'_q=(-1)^{q+1}R_{q+1}h_qR_q$. It gives its own representative $r'=b-\partial h'(b)$.

The following criterion determines a coefficient without enumerating the whole chain. In the reflected word suppose some letter begins with $(1,2)$ and the letters lacking cut 1 together contain every cut from 2 through $q$. The only matched upper word that can have this word as a face is its own distinguished lift at face 2. To see this, split an interior cut $i$. For $i>2$ the prefixes $(1,2)$ and $(2)$ still share level 2. For $i=1$ the earliest child of a row beginning with 1 shares its level with an outside row. Either split leaves a misplaced prefix on a shared level and is therefore a lower word. For $i=2$, if a row beginning with $(1,2)$ stays, its second prefix shares a level with a row beginning with 2, or its earliest third prefix shares a level with an outside row. If every $(1,2)$ moves, the prefix $(1,3)$ shares its level whenever a row beginning with 2 also moves. The only remaining split moves all $(1,2)$ prefixes and keeps all $(2)$ prefixes. It preserves the number of distinct generators.

Through reflection this unique lift contributes at the original face 45, with negative boundary sign. Below or at the cutoff of 39 generators it is excluded, so the reduced coefficient equals its input. Above the cutoff the reduced coefficient is zero, so the unique upper has coefficient $-[w]b$ in $h'(b)$. For the original 125-distinct-letter word the input is 1 and the upper coefficient is 4. Direct evaluations on either side of the cutoff give input 4 and residual 4 at support 39, and input 1 and residual 0 at support 40. At support 36 the marked word and its 25/26 exchange retain coefficients 1 and 4 respectively.

Apply the criterion to the signed tail orders counted above. It holds precisely when the last two labels both come from the group of 24 high labels, as checked on the four possible endings of every pair of low and high orders. For each of the 576 representatives there are $\binom{35}{13}$ such interleavings. Of the representatives, 384 have support at most 39 and 192 have larger support. Since their marked Curtis coefficients are units and their multidegrees are distinct, this gives 566,913,715,200 nonzero marked coefficients in $r'$ and 283,456,857,600 specified prism coefficients above the cutoff. This count concerns one marked word in each multidegree. It does not give the entire residual. The degree-47 filling of the reduced cycle remains open.

### A noncommutative reduction and a test on ordered blocks

Work over $\mathbb F_5$ in the ordinary free simplicial Lie algebra $L$ on the eight-sphere. Use Moore representatives in simplicial degree $q+1$, that is, elements $u$ satisfying $d_i u=0$ for $0\le i\le q$. If $r=d_{q+1}u$ and $y\in L_q$, then $[u,s_qy]$ is another Moore element and its last face is $[r,y]$. Thus the Moore boundaries, over all weights, form a Lie ideal of $L_q$. This identity also supplies an upstairs witness for each bracket reduction. For a list $S$ of certified boundaries let $J$ be the Lie ideal they generate. By the Poincaré–Birkhoff–Witt theorem, the two-sided ideal generated by $S$ in the tensor algebra $U(L_q)$ meets $L_q$ in precisely $J$: apply the theorem to $L_q/J$. Proving membership this way still leaves the construction of a Lie filling, for which one must recover a Lie expression or verify an independent lift. In the normalized quotient by degeneracies, a letter missing a cut can become part of a nondegenerate word when another letter supplies that cut. Concatenation of arbitrary representatives therefore does not define the required ideal calculation there. [Moore boundaries in simplicial algebras](https://doi.org/10.1016/j.jpaa.2007.11.016) · [PBW theorem](https://ocw.mit.edu/courses/18-755-lie-groups-and-lie-algebras-ii-spring-2024/mit18_755_s24_lec_full.pdf#page=74)

**A reusable relation in degree 46.** Identify a cut generator $i_1<\cdots<i_8$ with the exterior basis vector $e_{i_1}\wedge\cdots\wedge e_{i_8}$, and change the basis by $v_i=e_i-e_{i-1}$, with $e_0=0$. Each face acts on these wedges by the induced map on the $e_i$; coincident indices give zero. Write $g_J$ for the wedge of the $v_j$ with $j\in J$ in increasing order. In degree 47, let $G_1,\ldots,G_5$ be the generators indexed by the five consecutive intervals of length eight partitioning $1,\ldots,40$. Form the left-nested bracket of these five followed by $g_{\{40,\ldots,47\}}$. Each of its first 47 faces kills a letter, since $d_i v_{i+1}=0$ and all indices occur. On the last face $v_{47}$ becomes $-(v_1+\cdots+v_{46})$ and the first 46 vectors are fixed. Moving the substituted vector past seven factors cancels the minus sign. The resulting Moore boundary is
$$
R=\sum_{j=1}^{39}[G_1,G_2,G_3,G_4,G_5,g_{\{j,40,\ldots,46\}}]_{\rm left}.
$$
The cut operations verify all 48 faces. Choose a degree-lexicographic order with $G_1$ the greatest letter and order the 39 last letters by increasing $j$. The leading word of $R$ is the indicated order of the six letters with $j=39$. It has no proper self-overlap, so this one monic relation is a noncommutative Gröbner basis for the ideal it generates. Its associative expansion has 1,248 terms. The experiment checks a reduction of $[R,y]$ for a fresh $y$, together with its degree-47 lift. Weight six is the first possible weight for a nonzero normalized chain in degree 47, since five eight-cut generators cover at most forty cuts. Relations already of weight 125 allow only scalar combinations in weight 125. The benchmark below has yet to identify lower-weight relations that simplify the actual target in Moore coordinates. [Bergman, Theorem 1.2](https://jthartwig.net/F20-699/papers/Bergman-1978.pdf)

**Testing a Lie expression against the fiber coefficients.** Let $A,B,C,D,E$ denote the first five symmetrized blocks of the 35-generator word. Their unordered block profiles occur nowhere else in the word. Keep the subsequent blocks in their original order and bracket them successively on the right. On the 24 orders of the first four blocks, the left-nested bracket on $A,B,C,D$ misses eight coefficients. Fixed-first left-nested brackets form a basis of the multilinear free Lie component on four letters. In their associative expansions the six words beginning with $A$ read off their respective basis coefficients. Those six fiber evaluations recover $[[A,B],[C,D]]$, and its expansion agrees on all 24 orders. Varying the fifth block gives 120 orders; the extrapolated bracket misses 22.

There is a certificate against *every* Lie expression confined to these five blocks with this suffix. Inserting $C$ into the four-letter word $ABDE$ gives the five coefficients $0,0,1,4,4$, whose sum is four modulo five. For any multilinear Lie polynomial on these letters the sum must vanish: it is the coefficient of $C\otimes ABDE$ in the coproduct in which each letter is primitive. Restriction to this prefix is essential. Inserting $C$ immediately after block six contributes one more; all nineteen later insertions give zero. Thus the complete 25-position shuffle sum vanishes. This establishes one interaction across the sixth block. It neither determines all block coefficients nor supplies a weight-125 filling.

### Factorized tensor faces and bracket trees at weight 125

**Tensor coordinates.** For a sphere generator with eight cuts in degree $q$, take the tensor product of its nine interval indicator vectors on the vertices $0,\ldots,q$. The difference wedge $g_J$ above has a sparse description in these coordinates. If $J=(j_1,\ldots,j_8)$, its support consists of the increasing nine-tuples containing the eight vertices $j_1-1,\ldots,j_8-1$. If the extra vertex occupies position $k$, numbered from zero, the entry is $(-1)^{8-k}$. Indeed on an increasing tuple $(a_0,\ldots,a_8)$ the ordinary cut tensor has value $\prod_i [a_{i-1}<j_i\le a_i]$. Differencing each cut replaces its factor by $[a_{i-1}=j_i-1]-[a_i=j_i-1]$. Every ordinary cut tensor vanishes off increasing tuples.

Consequently each of the six degree-47 factors of the weight-six relation has only 40 entries. After the last face the sixth factor equals the single ordinary cut tensor for $(39,40,\ldots,46)$. Algebraically the 39 alternatives in the difference basis telescope since $v_1+\cdots+v_{39}=e_{39}$ and $e_{39}\wedge v_{40}\wedge\cdots\wedge v_{46}=e_{39}\wedge e_{40}\wedge\cdots\wedge e_{46}$. Applying the library's array faces directly verifies this identity, vanishing of all earlier bracket faces, and an integral coefficient $1$ of the resulting 54-axis bracket. [Weight-six tensor calculation](../../experiments/curtis_tensor_difference_wedges.py)

For the degree-47 lift of the marked 125-slot word, the full product has 1,125 axes. It suffices to apply each diagonal face to the interval factors. For a target cut set $C=(c_1,\ldots,c_8)$ the pure covector $\mathrm{ev}_0\otimes\bigotimes_{i=1}^8(\mathrm{ev}_{c_i}-\mathrm{ev}_{c_i-1})$ extracts its coefficient. The last interval indicator jumps up at its starting cut. Descending over the intervals, strict increase of the probe cuts excludes each negative jump at the next cut already fixed. This gives the Kronecker delta on cut generators. Of the 48 faces of the marked tensor monomial, eleven survive normalization. Only $d_1$ pairs with the marked target; its signed contribution is $-1$, before the overall minus sign of the chosen lift. The other ten surviving faces still enter the boundary. [Weight-125 tensor calculation](../../experiments/curtis_weight125_tensor_readout.py)

**Trees on the chosen blocks.** Work on the same 35-generator multidegree and the same 25 symmetrized five-letter blocks as above. At a binary vertex put the ordinary bracket $[U,V]=UV-VU$. In any word of the expansion, all the leaves of a given subtree occupy consecutive positions. Delete the third block $C$ from the original order. Its sibling subtree in any proposed tree has a fixed multiset of block profiles. For each interval $[i,j)$ of that multiset in the remaining order, exchanging the two children at the parent of $C$ contributes opposite coefficients at insertion positions $i$ and $j$. Thus the vector of insertion coefficients must lie in the span over $\mathbb F_5$ of the endpoint differences for that multiset. This test allows every occurrence of a repeated block profile.

The 24 remaining blocks have 300 nonempty intervals and 296 distinct interval multisets. None alone accounts for $(0,0,1,4,4,1,0,\ldots,0)$. Taking all pairs of distinct multisets leaves two possibilities for the siblings of $C$ in a sum of two trees: $\{D\}$ and $\{F\}$, or $\{D,E\}$ and $\{E,F\}$. Omitting $C$, take the left comb on the remaining blocks. The sum obtained by grafting $[C,D]$ at $D$ in one copy and $[F,C]$ at $F$ in another matches all 25 insertions, but misses 20 of the 120 orders of the first five blocks. Two nonzero measured coefficients exclude *all* two-tree choices. In the order beginning $CEABDF$, neither $D$ nor $F$ is beside $C$. In the order beginning $ABECDF$, neither adjacent two-block interval has profile $\{D,E\}$ or $\{E,F\}$. Both words, followed by the original suffix, have coefficient $4$. Hence a sum of binary bracket trees on these prescribed blocks matching the tested coefficients needs at least three summands. Whether three trees suffice on the tested orders remains open. An explicit Lie filling of the entire weight-125 cycle is still needed. [Grafting and coefficient checks](../../experiments/curtis_weight125_tree_grafts.py)

These grafts use operadic substitution. The project's edge-indexed dendroidal array presheaf restricts coordinates along the map on edge colours. For example, give the four-leaf left comb and the paired tree the same names for their leaves, root and two inner edges. Contract both inner edges. Both colour maps select exactly the leaves and root, and pull a given array back to the same subarray. With commutators at the vertices, the coefficient of $ABDC$ is zero in the left comb and $-1$ in the paired tree. The fiber calculation gives $-1\bmod 5$ on this order with the suffix fixed. A dendroidal filling would require a construction relating its operations and differential to the prescribed Curtis Lie boundary. [Edge-array construction](dendroidal_homology.md) · [Dendroidal nerve of an operad](https://arxiv.org/abs/math/0701293)

### Reducing the weight-125 cycle in tensor coordinates

Work in normalized chains over $\mathbb F_5$, with the alternating face differential. Call an eight-cut generator a *carrier* if its first cut is 1. Every normalized tensor word here has at least one carrier. The following degree-raising operation applies to the actual cycle as a linear expression. Its implementation also evaluates individual coefficients.

Fix a multidegree and choose the least frequent carrier $c$, breaking ties by lexicographic order. Let $m$ be its multiplicity, $n$ the total multiplicity of all carriers, and $k$ the largest power of five dividing $m$ (including $1$). For $k<n$, substitute $s_0x$ for each generator $x\ne c$ and $s_0c+t\,s_1c$ for $c$. On the resulting polynomial take the coefficient of $t^k$ and multiply it by $-\binom mk^{-1}$ in $\mathbb F_5$. Call the result $H(P)$ for an input $P$. For $k=n$, put $H(P)=0$. The inverse exists because $(1+t)^m=(1+t^k)^{m/k}$ in characteristic five. Substitution into a Lie expression and extraction of a homogeneous coefficient preserve the ordinary Lie algebra. Projection to a generator multidegree also preserves it.

The degeneracies duplicate vertex 0 or 1 on the nine interval axes of a generator. Under $s_0$ every cut moves one place to the right. Under $s_1$ the first cut at 1 stays in place. Thus every summand of $H(P)$ has exactly $k$ copies at cut 1, and at least one remaining copy at cut 2. All higher cuts stay covered. Face $d_0$ kills a marked copy. Since $d_1s_0=d_1s_1=\mathrm{id}$, the signed face $-d_1$ restores $P$, including its scalar. For $i\ge2$ every surviving face keeps cut 1 on the same $k$ marked copies of a single name. [Simplicial identities](https://stacks.math.columbia.edu/tag/016C)

It follows that $r-\partial H(r)$ is homologous to $r$ and is supported entirely on words in which a single generator carries cut 1 and occurs $1$, $5$, or $25$ times. Multiplicity $125$ would give a word on one eight-cut generator, which cannot cover all 46 cut positions. Every intermediate word uses at most one additional generator name, so the correction to the support-39 cycle and the resulting representative use at most 40 names per word. This is a single-pass reduction of the allowed support; its proof does not require enumerating all of $r$.

**Measured transfer.** In the marked 35-generator multidegree $E$, four names each carry the first cut four times. Mark one of the four copies of $c=(1,2,10,15,16,17,19,20)$. The four choices return through $d_1$ and cancel the entire $E$-component. The earlier coface check gives $r_E=b_E$. Applied just to $b_E$, this correction transfers its marked unit to 40 explicitly evaluated words, four in each of ten distinct multidegrees. The other 35 names after a surviving face (counting the unmarked $c$) distinguish every preimage name; the single marked name is distinct from all 35. Thus each of the 40 words has just one contributing marked preimage in $E$. All 40 have zero coefficient in $b$, and also in the prism-reduced cycle $r$. To see the second assertion, the sole first-cut name starts with $(1,3)$, and level 3 has at least two prefixes. Every preimage through a face of index at least four keeps these prefixes. Its second prefix $(1,3)$ is misplaced on a shared level, which excludes a matched upper simplex. Direct enumeration of the first three interior faces excludes the remaining candidates. In $r-\partial H(r_E)$ sixteen have coefficient $1$ and twenty-four have coefficient $4$. Subtracting other components can change these values. [Tensor degeneracy and coefficient checks](../../experiments/curtis_first_cut_reduction.py)

When a bracket presentation is given, even the multiplicities $5$ and $25$ admit a reduction to a single occurrence. In each bracket with $n>1$, apply $s_1$ to one specified carrier leaf and $s_0$ to all the other leaves, and negate the bracket. The signed face $-d_1$ returns the original bracket once. Every other surviving face has just one carrier. This construction depends on the chosen expression; a homogeneous Lie basis supplies such expressions in principle. The verifier gives complete fillings by this rule for two explicit degree-46 control cycles of weight 125, one with five copies and one with twenty-five. For a component with a unique carrier $c$ occurring once, the tensor words starting in $c$ determine the Lie element: the left combs $[c,x_2,\ldots,x_{125}]$ span by antisymmetry and Jacobi, and each has exactly one associative term starting with $c$. The full list of coefficients of the concentrated Curtis cycle and its Lie filling remain to be computed.

**An explicit bracket expression on six blocks.** Return to the 25 symmetrized five-letter blocks in the marked word. Let $A,B,C,D,E,F$ be the first six and put $X=[A,B]$. Form the Lie polynomial
$$
[[X,[C,D]],[E,F]]+[X,[C,[[D,F],E]]]
-[[X,[D,E]],[C,F]]+[[X,[C,E]],[D,F]].
$$
Bracket successively on the right with the remaining nineteen blocks in their given order. Lift the generator names through face one as in the preceding tensor calculation and negate to account for the sign of that face. Only this face returns to the marked multidegree. Each of the 720 orders of the first six blocks has the prescribed fiber coefficient: 624 vanish, 48 equal one, and 48 equal minus one. All 25 positions of $C$ in the earlier insertion test agree as well. This four-term expression is a separate calculation from the operation $H$ above. Keeping the first six blocks fixed and exchanging the seventh and eighth gives target coefficient $-1$ and boundary coefficient zero. Hence this bracket expression fills the specified projection only. [Six-block calculation](../../experiments/curtis_weight125_six_block_lift.py)

### A control of exact order five

The same weight and sphere admit a check in a different degree. In degree 1000, the normalized ordered tensors are the partitions of $1,\ldots,1000$ into 125 ordered blocks of eight cuts each. For each unordered partition, hold the block containing cut 1 first, sum the left-nested brackets over all orders of the other blocks, and multiply by the shuffle sign. Permuting whole blocks preserves that sign since eight is even. Call the resulting integral Lie chain $Q$.

The coefficient of an ordered top tensor is its shuffle sign times $c_j=(-1)^j\binom{124}{j}$, where $j$ is the zero-based position of the block containing cut 1. Indeed exactly $j$ of the other blocks must be inserted on its left by expanding the bracket. All $c_j$ equal one modulo five, so $Q$ reduces to the top shuffle cycle. Thus $A=\partial Q/5$ is an integral Lie cycle in degree 999 by saturation.

A surviving interior face merges two adjacent cuts belonging to different blocks. Its two ordered preimages have opposite shuffle signs. Unless the first two cuts are merged, the distinguished block is the same in both preimages. For a merge of cuts 1 and 2 in slots $j$ and $k$, the absolute coefficient of $A$ is $|c_j-c_k|/5$. Among the 125 slots the residues $1,21,6$ of $c_j$ modulo 25 occur with multiplicities $50,50,25$. Thus exactly $5{,}000$ unordered slot pairs contribute a nonzero coefficient modulo five. Each pair gives $998!/((7!)^2(8!)^{123})$ possible arrangements of the other cuts. The experiment constructs one such face, enumerates its two normalized preimages with the sphere library and recovers a coefficient congruent to one.

There is also a test that $A$ survives in homology. If $\partial z\equiv A\pmod5$, then $Q-5z$ is a top tensor cycle modulo 25. Adjacent exchanges connect every distribution of the ordered cuts; their two preimages force opposite coefficients. Hence the cycle is a scalar multiple of the signed shuffle, with scalar one modulo five. Fix a partition and two prescribed orders on disjoint sublists of 25 and 100 blocks. Summing the coefficients over their interleavings gives zero for every ordinary Lie element: it is a mixed coefficient of the tensor algebra coproduct with primitive generators. For the putative cycle the same sum is, up to sign, a unit times $\binom{125}{25}\equiv5\pmod{25}$. This contradiction shows that $[A]$ has exact order five, since $5A=\partial Q$. The control and the degree-46 last face have different homology classes and different degrees.

## Searching for a weight-625 detector

Let $\ell$ be a coefficient functional on normalized tensor words of
degree 46 and weight 625. To test whether $\ell$ annihilates ordinary
Lie boundaries, let $D_m$ take an ordered word of length $m$ to its
left-nested bracket. These brackets span the free Lie layer by the
Jacobi identity. Assign an independent variable $u_{c,j}$ to each
degree-47 cut set $c$ and position $j$. The polynomial
$$
P_\ell=\sum_{w=(c_1,\ldots,c_m)}
      \ell(\partial D_m(w))\prod_{j=1}^m u_{c_j,j}
$$
vanishes identically exactly when $\ell$ kills all those boundaries.
Distinct words give distinct monomials. Each evaluation is therefore a
valid linear equation for the coefficients of $\ell$. The interval
recurrence for a left-nested bracket evaluates this polynomial using
inverse cut faces. Products of sums of coordinate functionals use
the same recurrence, by summing each factor's contributions before
the next step. An invertible sampled matrix excludes the candidate
space exactly.

The 12 marked words of the weight-625 lambda basis all contain cut 46
in every factor. With seed 625, the 12 random evaluations have rank 12
over $\mathbb F_5$. There is also a direct boundary witness for each
mark. In degree 47, leave the final cut of the first letter at 46 and
move the final cut of every other letter to 47. Face 46 restores the mark
and face 47 kills the bracket. Every earlier surviving face gives a
letter lacking cut 46. The marks have distinct multisets of cut sets
and each first letter occurs only once. Hence the left-nested bracket
has coefficient one at its own mark and zero at the other marks.

Six further probes allow two choices in every factor. Retain its cut
set or replace the final cut by the least or greatest unused earlier
cut. These choices retain all earlier cuts. Subtract the one word
whose factors all omit the final cut, which represents a degeneration.
Each resulting probe contains words at every final-cut multiplicity
from 1 through 625 and is evaluated as a difference of factored products.
The six random equations over $\mathbb F_5$ have rank six, so this
factored family also contains no ordinary cocycle.

### The final cut and a smaller complex

Suppose a left-nested bracket of degree $q$ uses the final cut in $k$
factors. Form a degree-$(q+1)$ bracket by moving that cut to $q+1$ in
exactly $j$ of them, where $1\le j<k$. Apart from the sign, face $q$
restores the bracket. Face $q+1$ is zero, and every earlier surviving
face has final-cut multiplicity $j$. Any functional annihilating Lie
boundaries therefore pairs trivially with the original bracket if its
support omits multiplicity $j$. A detector for a cycle all of whose
words use the final cut in all $m$ factors must have at least one probe
at each of the $m$ multiplicities.

Taking $j=1$ instead gives a reduction of the complex. In degree $q$
write the normalized Lie chains as the sum of the multidegrees with
one final cut and those with more than one. Choose a homogeneous Lie
basis and let $s_q$ lift each multiple-cut basis element by moving one
occurrence to the new final cut. Include the sign $(-1)^q$. Then
$\partial s_q$ has multiple-cut projection equal to the original basis
element. The subcomplex with chains
$\mathrm{im}s_{q-1}\oplus\mathrm{im}(\partial s_q)$ is
contractible, since the boundary identifies its first summand with
the second summand one degree down. The quotient thus keeps the
single-cut multidegrees modulo $\mathrm{im}s_{q-1}$, with the
differential induced by the original boundary. In weight four for
$S^1$ over $\mathbb F_2$, the quotient reduces dimension nine to four
in degree three. A functional on one quotient coordinate pulls back
to a detector that vanishes on every original boundary in that degree.

The weight-625 quotient still requires a computable detector and the
constraints from the incoming $d^1$-images. The full-rank support tests
concern ordinary Lie boundaries and precede those extra constraints.

The [one-cut calculation](curtis_one_cut_at_five.md) computes a nonzero coefficient difference of the full projected weight-125 cycle, corrects it inside the Lie complex, and tests Connes’ operator on the cut model.

## Reproduce the calculations

The experiments use the [library’s sphere cut operations](../api/rank_shifted.md#ordered-sphere-tensors) for group faces, Moore degeneracies and normalized tensor boundaries. Run from the repository root with the project’s Python dependencies installed.

```sh
PYTHONPATH=src python3 experiments/curtis_stem38_group_probes.py
PYTHONPATH=src python3 experiments/curtis_moore_weight_steps.py
PYTHONPATH=src python3 experiments/curtis_weight45_control.py
PYTHONPATH=src python3 experiments/curtis_colored_primitive.py
PYTHONPATH=src python3 experiments/curtis_weight125.py
PYTHONPATH=src python3 experiments/curtis_weight125_squarefree.py
PYTHONPATH=src python3 experiments/curtis_weight125_unit_probe.py
PYTHONPATH=src python3 experiments/curtis_weight125_horn.py
PYTHONPATH=src python3 experiments/curtis_drinfeld_at_five.py
PYTHONPATH=src python3 experiments/curtis_capped_commutator.py
PYTHONPATH=src python3 experiments/curtis_weight125_repeated_probe.py
PYTHONPATH=src python3 experiments/curtis_weight125_terminal_faces.py
PYTHONPATH=src python3 experiments/curtis_weight125_alternating_cuts.py
PYTHONPATH=src python3 experiments/curtis_weight125_early_orbits.py
PYTHONPATH=src python3 experiments/curtis_support_prism.py
PYTHONPATH=src python3 experiments/curtis_weight125_prism_transfer.py
PYTHONPATH=src python3 experiments/curtis_weight125_reduced_unit.py
PYTHONPATH=src python3 experiments/curtis_weight125_support_reduction.py
PYTHONPATH=src python3 experiments/curtis_weight125_support_families.py
PYTHONPATH=src python3 experiments/curtis_moore_word_rule.py
PYTHONPATH=src python3 experiments/curtis_weight125_block_normal_form.py
PYTHONPATH=src python3 experiments/curtis_stem38_group_probes.py --detector
```
