# Why the top cubic class fails to lift to the five-sphere

Let $G=F[S^4]$ be Milnor's free simplicial group on the four-sphere. Its eleventh homotopy group is $\pi_{12}(S^5)$. The [integral shuffle calculation](cut_gaussian_boundaries.md#which-lyndon-coefficients-survive) gives a cycle $z$ with 1,200 bracket terms in the third Lie power of the abelianization of $G$. It detects an element of order three when only words with at most one pair of coincident cuts are retained. This element lifts through cutoff 94 after localization at three, yet it has no lift to the sphere group. A different class, in weight nine, accounts for the $3$-primary part of $\pi_{12}(S^5)$.

## The cubic class in the second quotient

Let $\gamma_w G$ denote the degreewise lower central series, and let $A=G/\gamma_2G$. Its free Lie power $L^w A$ identifies with $\gamma_w G/\gamma_{w+1}G$. A word of weight $w$ has $w$ letters, each cutting at four positions. If $m_j$ letters cut at position $j$, let $\nu=\sum_j\binom{m_j}{2}$. An element belongs to $G^t$ if every nonconstant monomial in its integral Magnus expansion has $\nu\ge t$. The [cut quotient](sphere_fiber_filtration.md) is $Q_t=G/G^t$.

We use two descriptions of normalized Lie chains. In the quotient by degeneracies a word survives precisely when its letters cover every position. The isomorphic Moore complex consists of chains whose faces, except possibly the last, vanish. Its differential is the signed last face. For groups we use the multiplicative Moore complex. A degreewise surjection of simplicial groups is surjective on Moore chains, since degeneracies in the kernel correct the unwanted faces of any lift.

The cycle $z$ generates $H_{11}(NL^3 A)=\mathbb Z/3$, and there is an integral chain $y$ of degree 12 with $\partial y=3z$. Choose Moore representatives and lift $z$ to a Moore chain $u$ of degree 11 in $\gamma_3G$. Its last face lies in $\gamma_4G$. In degree 10 every monomial of weight at least four has $\nu\ge 16-10=6$, by $\binom{m}{2}\ge m-1$. Thus $u$ projects to a cycle in $Q_2$. In degree 11 all monomials of weight at least four have $\nu\ge 5$. Lifting $y$ therefore exhibits the cube of the projected cycle as a boundary, up to the sign convention for the last face.

Suppose this projected cycle bounded. Lift a filling to a Moore chain $v$ of degree 12 in $G$. Its linear and quadratic terms vanish in succession. Indeed, one or two letters cover at most eight positions, so the normalized chain groups $N_{12}A$ and $N_{12}L^2A$ are zero. Hence $v\in\gamma_3G$. Every normalized cubic word in degree 11 has exactly one double position and ten single positions. The passage to $Q_2$ preserves all these coefficients. Consequently the cubic part of the last face of $v$ would bound $z$ in $NL^3A$. This contradicts the order of $[z]$. Denote its image of exact order three in $\pi_{11}Q_2$ by $a$. The same counting argument shows that $Q_1$ kills it: already 12 incidences in 11 positions require a repeated cut.

## The obstruction in the lower central tower

Localize at three. The Curtis spectral sequence has $E^1_{w,q}=H_q(NL^w A)_{(3)}$, differential $d^s:(w,q)\to(w+s,q-1)$, and abuts to $\pi_q(G)_{(3)}$. In positive weights above one, only powers of three occur. At weight $3^k$, a basis is indexed by admissible words of length $k$ in $\lambda_i,\mu_i$, ending in a $\lambda$. Here the first index is at most two and the degree is $4+4\sum i-\#\lambda$. In particular, weight at least 27 requires degree at least 13. [Curtis, §7](https://math.mit.edu/~hrm/palestine/curtis-simplicial-homotopy.pdf#page=59) · [Mikhailov, §4 and Theorems 5.4–5.5](https://arxiv.org/pdf/1808.00681#page=11)

| Degree $q$ | Weight 3 | Weight 9 |
|---:|:---|:---|
| 10 | — | $\lambda_1\lambda_1$ |
| 11 | $\lambda_2$ | $\mu_1\lambda_1$ |
| 12 | — | — |

The class $[z]$ generates the $\lambda_2$ entry. The weight-nine class in degree 10 has no outgoing differential. Toda gives $\pi_{11}(S^5)_{(3)}=0$, so that entry must receive a differential. The only possible source is $[z]$, and both groups have order three. Thus $d^6$ is an isomorphism from $(3,11)$ to $(9,10)$. The weight-nine entry in degree 11 has neither an incoming nor an outgoing differential. It supplies $\pi_{12}(S^5)_{(3)}\cong\mathbb Z/3$. In Toda's notation its generator is $\alpha_2(5)$ up to a unit. [Toda, §2.4, printed p. 14, with $q=4$ in his notation](https://math.mit.edu/~hrm/manuscripts/toda-unstable-3-primary.pdf#page=21)

## Bounds for the first obstructed cut quotient

For $t\ge2$, consider whether $a$ lies in the image of $\pi_{11}(Q_t)_{(3)}\to\pi_{11}(Q_2)_{(3)}$. These images decrease with $t$. Let $T$ be the first cutoff at which the image omits $a$. The elementary lower central comparison gives $49\le T\le112$. Splitting cut positions and double suspension first give a lift through cutoff 86. [Composing two cubic cycles](composed_cubic_cut.md) gives the sharper bounds
$$
95\le T\le112.
$$

For the preliminary lower bound, $[z]$ survives through weights strictly less than nine. Equivalently, its cubic class lifts through $G/\gamma_9G$ after localization. One can see the lift directly by lifting successively along the central extensions with kernels $L^w A$, for $4\le w\le8$. Their degree-ten obstruction groups vanish at three. Clear the finitely many denominators to obtain an integral Moore chain in $G$ whose last face lies in $\gamma_9G$ and whose cubic class is a multiple of $[z]$ prime to three. In degree 10 a word of weight nine distributes 36 incidences among ten positions. Moving an incidence from a larger fiber to a smaller one reduces $\nu$ whenever their sizes differ by at least two. Thus the minimum is $6\binom42+4\binom32=48$. Extra letters can only increase the count. The chain defines a cycle in $Q_{48}$; its image in $Q_2$ is the stipulated multiple of $a$. Multiplication by its inverse modulo three gives a lift of $a$.

For the upper bound, let $b$ be a degree-ten Moore element of $G^{112}$. We claim $b\in\gamma_{10}G$. If $b\in\gamma_wG$ for $w\le9$, its degree-$w$ Magnus term is a Moore element of $L^w A\subseteq A^{\otimes w}$. In the quotient by degeneracies, the surviving monomials cover all ten positions. For $w=9$ each fiber size is between one and nine, with sum 36. Moving an incidence to a larger fiber increases $\nu$ until the larger fiber is full or the smaller fiber has size one. The maximum therefore occurs at sizes $9,9,9,3,1,1,1,1,1,1$, giving $3\binom92+\binom32=111$. A word of smaller weight can be extended to weight nine without decreasing its count. Hence no normalized term at any weight through nine can occur in $b$. The isomorphism from the Moore complex to the quotient by degeneracies gives zero for the entire degree-$w$ term. It follows that $b\in\gamma_{w+1}G$. Induction proves the claim.

A lift of $a$ through $Q_{112}$ would give, after clearing a denominator prime to three, a degree-eleven Moore chain in $G$ whose last face is such a $b$. It would define a cycle in $G/\gamma_{10}G$ with nonzero cubic class. Indeed, lower Moore weights vanish in degrees 11 and 12, and equality up to a boundary in $Q_2$ gives equality of the cubic homology classes by the filling argument above. This contradicts the lower central $d^6$. Thus $T$ exists and lies in the stated interval. Determining $T$ inside this interval requires the lifting obstruction with respect to the cut filtration itself.

## The correction from cutoff 48 to cutoff 49

The first target words have four cut positions used three times and six used four times. Choose a position used four times in a Lie bracket and split its occurrences between two adjacent positions, two on each side. This gives a bracket in degree eleven. The split reduces the pair count from 48 to 44. Its inverse face recovers the original bracket, with the sign of that face in the boundary. Each endpoint face kills a letter. Every other surviving interior face merges either an inserted pair with at least three old occurrences, or two old positions with at least three occurrences each. It adds at least six to the count. Consequently the projected signed boundary at cutoff 49 consists of the original bracket with coefficient $+1$ after orienting the lift. To split repeated generators, fix a bracket expression and lift each occurrence at its leaf. Applying the distinguished face then restores the entire bracket.

This gives an integral correction for every coefficient in the weight-nine residual at count 48, irrespective of its value. Lift each correcting Lie chain to a Moore chain in $\gamma_9 G$ and adjust the original degree-eleven chain by their product. The weights added above nine have at least 40 cut incidences in degree ten and hence pair count at least 60. Moore normalization preserves the lower bound on the remaining weight-nine terms because faces can only increase their pair count and degeneracies preserve it. Thus the corrected group chain gives the required lift to $Q_{49}$.

For a target whose smallest occupancy is $m\ge2$, split such a position into $1$ and $m-1$. The inverse face adds $m-1$ and every other surviving merger adds at least $m$. The first possible singleton among 36 incidences distributed over ten positions occurs at count 51. The same correction in increasing order of count therefore gives a lift to $Q_{51}$. The [double-suspension calculation](suspended_cubic_obstruction.md) gives the lift through $Q_{86}$.

## Counting the possible weight-nine terms

The normalized degree-ten words are ordered lists of nine four-element subsets of ten labeled positions. The nine subsets must cover all ten positions. Let $h_j$ count the positions used exactly $j$ times in a partial word. A new letter chooses $t_j$ positions of multiplicity $j$, with $\sum_j t_j=4$. This gives $\prod_j\binom{h_j}{t_j}$ choices. Each chosen position moves from multiplicity $j$ to $j+1$. After nine letters, keep the states with $h_0=0$ and count them by $\nu=\sum_j h_j\binom j2$.

Each primitive cyclic orbit of nine letters has one Lyndon word. Every other word repeats a triple of letters three times. If the triple has pair count $q$, then its repetition has pair count $9q+36$, since the triple has twelve cut incidences. Subtract the repeated triples at their respective counts and divide the remainder by nine.

| Pair count | Ordered words | Lyndon brackets |
|---|---:|---:|
| 48 (minimum) | 1,289,144,584,143,523,800 | 143,238,287,127,058,200 |
| 111 (maximum) | 50,803,200 | 5,644,800 |
| All counts | 716,041,380,608,881,082,700 | 79,560,153,400,986,762,000 |

The upper endpoint admits a direct count. Choose the three common cuts, choose one of the seven other cuts to occur three times, and arrange those three occurrences with the six singletons. This gives $\binom{10}{3}\,7\,(9!/3!)=50{,}803{,}200$ words.

Run `PYTHONPATH=src python3 experiments/cubic_obstruction_cutoffs.py` from the repository root for the full distribution. The program checks the totals for $w=3,9$ by inclusion–exclusion, using $\sum_{k=0}^{10}(-1)^{10-k}\binom{10}{k}\binom{k}{4}^w$. For one- and two-cut letters on three positions it also enumerates the normalized words directly, tests the Lyndon condition, and checks the change of pair count under each surviving internal face. The census establishes that normalized bracket coordinates exist at both endpoints. The census by itself gives no coefficient of an obstruction representative.
