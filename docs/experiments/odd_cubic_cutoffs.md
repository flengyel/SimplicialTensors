# Cut fibers for order-three images from the 4- and 5-spheres

The same sphere can carry classes that occupy opposite ends of a cut filtration. In $\pi_7(S^4)$ the [Whitehead square](whitehead_cut_squares.md) is already visible when the two factors share no cuts. An integral cubic cycle giving an order-three image needs the largest overlap present in its degree. The distinction affects which boundary calculations one can shorten.

Use Milnor's free simplicial group $G=F[S^r]$, with $\pi_q G\cong\pi_{q+1}(S^{r+1})$, and write $A$ for its abelianization. A letter in degree $q$ is indexed by an $r$-element subset of $\{1,\dots,q\}$. A word survives normalization modulo degeneracies when its letters together cover every position. Let $m_j$ count its letters containing $j$. The pair count is $\nu=\sum_j\binom{m_j}{2}$. The quotient $Q_t$ retains the Magnus coefficients of words with $\nu<t$. Signed boundaries in a Lie power of $A$ use ordinary integral brackets. [Definition of the filtration](sphere_fiber_filtration.md)

Use the normalized complex $C=NL^3 A$ of length-three Lie brackets, and take $q=r+3$. In both examples there are integral chains $y\in C_{q+1}$ and $z\in C_q$ with $\partial y=3z$ and $\partial z=0$. A functional $h:C_q\to\mathbb F_3$ vanishes on every incoming boundary and has $h(z)\ne0$. Thus $[z]$ has order exactly three. Adding a common first cut to every letter of a smaller example gives candidate chains. The integral identities and the nonzero pairing are checked separately in each degree.

| Sphere group | Incoming matrix (rows × columns) | Integer nonzeros | $\nu$ on the support of $z$ | First detecting quotient |
|---|---:|---:|---:|---:|
| $\pi_7(S^4)$ | 980 × 1,890 | 6,806 | 4 | $Q_5$ |
| $\pi_8(S^5)$ | 7,280 × 29,190 | 89,216 | 7 | $Q_8$ |

The $\pi_7(S^4)$ target has 620 rows at level 3 and 360 at level 4. The $\pi_8(S^5)$ target has 1,680 rows at level 5, 4,340 at level 6 and 1,260 at level 7. The first detecting quotient retains the entire incoming matrix in each case.

## Passage from the Lie cube to the sphere

Write $\gamma_i G$ for the lower central series. Curtis's connectivity estimate gives $\pi_{r+2}\gamma_5G=0$. Hence $\pi_{r+2}\gamma_4G$ injects into $H_{r+2}(NL^4 A)$. Multiplication by four on $L^4 A$ factors through $A^{\otimes4}$ by the Dynkin–Specht–Wever identity. By the shuffle equivalence the tensor power has homology only in degree $4r$. It follows that the group containing the obstruction to lifting $[z]$ is annihilated by four. The obstruction is also annihilated by three, so $[z]$ lifts integrally to $\pi_q\gamma_3G$. Write $\alpha$ for its image in the sphere group. [Curtis, Theorems 7.2 and 7.5](https://math.mit.edu/~hrm/palestine/curtis-simplicial-homotopy.pdf#page=59) · [Dynkin–Specht–Wever lemma](https://arxiv.org/abs/2407.20718)

For the stated detecting threshold $t$, every word of length $w\ge4$ in degree $d\le q+1$ satisfies $\nu\ge rw-d\ge t$. In those degrees the image of $\gamma_3 G$ in $Q_t$ is therefore the projected cubic layer, which is central. Its normalized basis consists of the Lyndon brackets with $\nu<t$, because permuting letters preserves the pair count. At a smaller cutoff the projection of the displayed normalized cycle vanishes. At the stated cutoff its image has order three in the central layer by the functional $h$.

To see that this image still has order three in $Q_t$, put $P_2=G/\gamma_3G$. Since $t>r$, every linear and quadratic coefficient is retained and $Q_t$ maps onto $P_2$. A class in the central layer could be lost to the connecting map from $\pi_{q+1}P_2$. This group vanishes after localization at three. Indeed, $A$ has homotopy only in degree $r$, and after inverting two the quadratic layer $\Lambda^2 A$ is the antisymmetric summand of $A^{\otimes2}$. The latter has homology only in degree $2r$, where interchange acts by $(-1)^r$. When $r=3$ the possible degree is $6$, below $q+1=7$. When $r=4$ the possible degree is $8=q+1$, but interchange acts as the identity. Exactness gives the asserted vanishing in both cases. The image of $\alpha$ in $\pi_q Q_t$ consequently has order exactly three.

For $r=4$, Freudenthal suspension identifies $\pi_8(S^5)$ with the third stable stem, whose classical value is $\mathbb Z/24$. Hence the detector is injective on the order-three subgroup of this sphere group. [Isaksen–Wang–Xu, Table 1](https://arxiv.org/pdf/2001.04247#page=3)

## Verifying the functional by inverse faces

For the larger example $h$ is supported on 106 of the 7,280 target brackets. Each face substitutes one new letter for each old letter, and conversion back to the Lyndon basis preserves the multiset of letters. Thus a source can contribute only if some face maps its multiset to one in the support of $h$.

For each supported multiset and each face, enumerate the inverse images of its three letters with the tensor library. Keep triples covering every source position and take all their Lyndon orderings. The resulting set contains every column that can meet the support. Its size, and the number of columns actually meeting the support before pairing, are as follows.

| Sphere group | Support of $h$ | Candidate columns | Actual hits | Distinct incoming columns for both $h\partial=0$ and $\partial y=3z$ |
|---|---:|---:|---:|---:|
| $\pi_7(S^4)$ | 33 | 166 of 1,890 | 112 | 190 of 1,890 |
| $\pi_8(S^5)$ | 106 | 944 of 29,190 | 659 | 968 of 29,190 |

The pairings $h(z)$ are $1$ and $2$ modulo three, respectively. Enumerating inverse faces reduces the incoming column count for the cocycle check by 91.2% and 96.8%. These are costs of verifying a supplied functional. The tabulated functionals were found by elimination on the full matrices.

For the larger example, three fresh Python processes per method timed the cocycle test with the same signed-column routine. Starting with the target functional in memory, enumerating candidates and testing them took a median of 0.20 seconds. Enumerating all sources and testing them took 5.22 seconds. Those times exclude finding the cycle and the functional.

## Finding a detector from the cycle

The integral chains in both dimensions come from the same 30-column calculation on the simplicial 2-sphere. Take the integral lift $y$ listed in the program and put $z=\partial y/3$. For each increase in $r$, replace each cut set $D$ by $\{1\}\cup\{j+1:j\in D\}$, keep the coefficients of $y$ and reverse the signs of those of $z$. This produces 45 nonzero coordinates of $z$ in each new dimension.

Given $z$, start with the single equation $h(z)=1$ over $\mathbb F_3$. Set free coordinates to zero and solve the current equations. Enumerate inverse faces of the support of this trial $h$. For each resulting source $b$ on which $h(\partial b)\ne0$, impose $h(\partial b)=0$ and solve again after the batch. A violated equation increases the rank of the system unless another equation in the same batch already implies it. The process therefore terminates with a separating functional or an inconsistent system. In the latter case $z$ lies in the span of the incoming boundaries modulo three. In the former case the inverse-face enumeration proves that every remaining column pairs to zero.

| Sphere group | Rounds | Distinct incoming columns computed | Fraction of columns avoided |
|---|---:|---:|---:|
| $\pi_7(S^4)$ | 8 | 532 of 1,890 | 71.9% |
| $\pi_8(S^5)$ | 9 | 3,060 of 29,190 | 89.5% |

Both searches started with the cycle alone. Each returned a functional taking the value $1$ on the cycle. An exhaustive check by direct face substitution gives zero on every incoming column for each returned functional.

## Varying the fiber enumeration

Let $N_{r,w}(k)$ count ordered $w$-tuples of $r$-element subsets whose union is a fixed $k$-element set. Counting tuples in an $x$-element set by the size of their union gives
$$
\binom{x}{r}^{w}=\sum_k N_{r,w}(k)\binom{x}{k}.
$$
This gives an independent rank check using both kinds of Stirling number. The signed numbers of the first kind expand the falling factorial $r!\binom{x}{r}$ in ordinary powers of $x$. The numbers of the second kind convert each power back to falling factorials. For cubic words with $k>r$, all cyclic orbits have size three, giving $N_{r,3}(k)/3$ Lyndon rows.

A different refinement retains the order of the fibers. Fix a total order on their types. For a profile with $h_C$ fibers of type $C$, the Gaussian multinomial is the generating polynomial for inversions in the orderings of that profile. At parameter $1$ it gives the current multinomial count. The pair count is constant on all these orderings. Inverting the order of whole fibers gives signed tensor cycles whose integral Lie combinations pair to zero with the two detectors. Counting inversions of the individual factor labels instead yields a four-term representative of the cubic class. [Whole-fiber signs](cubic_signed_profiles.md) · [Gaussian inverse-face counts and the four-term cycle](cut_gaussian_boundaries.md)

A separate signed count pulls a cochain back through inverse faces and identifies exactly which boundary columns violate it. Keeping two cut statistics in the differential distinguishes a filling that creates a coincident pair from one that creates a triple fiber. [Signed inverse faces](cubic_adjoint_enumeration.md) · [Relations for the two cut counts](cubic_enumeration_weights.md)

## Reproduction

From the repository root, the first command verifies the integral cycles and the functionals using inverse faces. The second finds the functionals from the cycles and then constructs every incoming boundary to check them independently. Both commands include the simplicial 2-sphere as a control.

~~~sh
PYTHONPATH=src python3 experiments/odd_cubic_cutoffs.py
PYTHONPATH=src python3 experiments/odd_cubic_cutoffs.py --discover --full
~~~
