# Detecting a class in the sixth homotopy group of the 3-sphere

An integral boundary calculation on the simplicial 2-sphere detects an order-two image of a class in $\pi_6(S^3)$. Counting pairs of factors that use the same cut removes 570 of the 1,080 rows of the decisive boundary matrix. Four of the remaining coordinates give a parity test for the class.

## Which rows can be omitted?

Let $G=F[S^2]$ be Milnor's free simplicial group, so $\pi_5 G=\pi_6(S^3)$. Its degreewise abelianization $A$ is the reduced free abelian group on the simplicial 2-sphere. A generator in simplicial degree $q$ is specified by two cuts $1\le a<b\le q$. Write $x_{ab}$ for this generator. We work first in $C=N L^4 A$, the integral normalized chain complex of brackets of length four. Normalization here means quotienting by degeneracies. A basis consists of standard Lyndon brackets whose four letters together use every cut.

If $m_j$ letters use cut $j$, the excess $e=\sum_{j:m_j>0}(m_j-1)$ counts repeat occurrences. The pair count $\nu=\sum_j\binom{m_j}{2}$ counts pairs of letters at each cut. In degree six every normalized word has eight cut occurrences, hence excess two. Two double occurrences give $\nu=2$, while one triple gives $\nu=3$. Retaining $\nu<3$ distinguishes these two possibilities. In degree five the excess is three. There the threshold $\nu<4$ retains three doubles and discards a triple with a double, or a quadruple.

Each matrix below uses one row per target bracket and one column per source bracket. The nonzero counts are over the integers. At each threshold, the excess rule retains the whole matrix in the displayed degrees.

| Boundary | Retained by | Rows | Columns | Nonzero signed coefficients | Rank over $\mathbb F_2$ |
|---|---|---:|---:|---:|---:|
| $C_7\to C_6$ | $e<3$ | 2,115 | 1,890 | 9,601 | 1,260 |
| | $\nu<3$ | 1,755 | 1,890 | 7,194 | 1,239 |
| $C_6\to C_5$ | $e<4$ | 1,080 | 2,115 | 8,117 | 854 |
| | $\nu<4$ | 510 | 2,115 | 3,088 | 486 |

Fiber enumeration predicts the row counts before any boundary is built. For a profile with $h_U$ occurrences of fiber $U$, the number of ordered words is $q!/\prod_U h_U!$. In degrees five through seven, every cyclic orbit of these words has four members. A shorter orbit would have at most two distinct letters and could cover at most four cuts. Each orbit has exactly one Lyndon word. Summing over the retained profiles and dividing by four gives the row counts in the table.

For each surviving interior face, merging adjacent cuts $i,i+1$ adds $m_i m_{i+1}$ to the pair count. This permits an entire face of a bracket to be discarded before expansion. The program also expands every bracket without a cutoff, applies the signed tensor boundary, and checks the two constructions coefficient by coefficient. [Cut profiles and signed faces](sphere_fiber_filtration.md)

## A certificate over the integers

Take the integral chain $y\in C_6$ specified by the 27 basis indices in the [verifier](../../experiments/cut_pair_lie_benchmark.py), each with coefficient $+1$. Every coefficient of $\partial y$ is even. Thus $z=\partial y/2$ is an integral cycle in degree five, and twice its class bounds. The cycle $z$ has 42 nonzero coordinates, of which 32 remain at $\nu<4$.

To see that $z$ does not bound, sum its coefficients on the following four Lyndon words modulo two. Here $12$ abbreviates $x_{12}$, and each tuple denotes its standard Lyndon bracket.

$$
(12,34,12,35),\quad (12,35,12,45),\quad
(12,45,13,45),\quad (13,45,23,45).
$$

The coefficients of $z$ on these words are $0,-1,0,0$, respectively. Their sum is even on every one of the 2,115 integral boundary columns. All four words have $\nu=3$. Thus the test proves exact order two for the class of $z$ both in $C$ and after projection to $\nu<4$. Every weight-four word in degree five has $\nu\ge3$, so the projection to $\nu<3$ kills it.

One degree higher, $y$ modulo two represents the unique nonzero class in $H_6(C;\mathbb F_2)$, whose dimension is $2115-854-1260=1$. A six-coordinate parity test detects it after projection to $\nu<3$ and vanishes on all 1,890 incoming columns. Recovering an original class requires an original cycle: at this cutoff the quotient alone has $1755-1239=516$ independent degree-six classes modulo two.

## Passage to the sphere

Write $\gamma_i G$ for the lower central series. Degreewise freeness identifies $\gamma_i G/\gamma_{i+1}G$ with $L^i A$. Curtis's connectivity theorem gives $\pi_4(\gamma_5 G)=0$. The exact sequence for $\gamma_5 G\to\gamma_4 G\to L^4 A$ thus lifts $[z]$ to $\pi_5(\gamma_4 G)$. Denote its image in $\pi_5 G$ by $\alpha$. [Curtis, Theorems 7.2 and 7.5](https://math.mit.edu/~hrm/palestine/curtis-simplicial-homotopy.pdf#page=59)

Let $Q_t$ retain Magnus coefficients of pair count less than $t$. Every word of length $w$ in degree $q$ satisfies $\nu\ge 2w-q$. In degree five $Q_3$ therefore kills $\gamma_4G$. In degrees through six $Q_4$ kills $\gamma_5G$, so the quartic Magnus term determines the image of a weight-four element there. The image of $2\alpha$ in $\pi_5 Q_4$ is zero since twice its lift comes from $\pi_5(\gamma_5 G)$.

It remains to exclude a group filling for $\alpha$ in $Q_4$. Choose a Moore cycle in $\gamma_4G$ for the lift. A hypothetical filling of its image lifts to a Moore chain in $G_6$: degreewise surjections of simplicial groups are surjective on Moore chains. Its first two lower central components vanish successively, since one or two letters cannot cover six cuts. The weight-three component must be a cycle. Indeed, its last face in degree five agrees with zero on all retained cubic terms, and every normalized cubic there has pair count one. Here we use the canonical isomorphism between Moore chains in a simplicial abelian group and chains modulo degeneracies.

The integral cubic boundary in degree six has 30 columns and rank 30 modulo two. It is injective over the integers. The Moore filling would therefore lie in $\gamma_4G_6$. Its quartic component would bound the projection of $[z]$ in the normalized Lie complex, contrary to the four-coordinate parity test. The image of $\alpha$ in $\pi_5 Q_4$ has order exactly two. In particular, $\alpha$ is a nonzero sphere class.

One can also identify the image of the entire 2-primary part. In weight three the degree-five chain rank is 60 and the adjacent boundary ranks modulo two are both 30. Thus degree-five cubic homology vanishes after localization at two, by finite generation and the universal coefficient theorem. Weights one and two have no degree-five normalized chains. Successive lower central extensions now give $\pi_5(G/\gamma_4G)_{(2)}=0$, so every 2-local sphere class comes through $\pi_5(\gamma_4G)_{(2)}$. On $\pi_5(\gamma_4G)_{(2)}$ the map to $\pi_5(Q_4)_{(2)}$ factors through $H_5(C)_{(2)}$, which is $\mathbb Z/2$ by the derived Lie-power calculation (allowable sequence $(2,1)$). The detected class generates this image. Determining the order of a sphere lift from these matrices would also require the extension between lower central layers. [Mikhailov, §4 and Theorem 5.3](https://arxiv.org/html/1808.00681#S5.SS1)

## Reproduction

From the repository root run

~~~sh
PYTHONPATH=src python3 experiments/cut_pair_lie_benchmark.py
~~~

The program verifies the signed matrices, both parity tests, the relations $\partial^2=0$ and $\partial y=2z$, and the two cubic ranks. To time matrix assembly alone in separate processes, use

~~~sh
PYTHONPATH=src python3 experiments/cut_pair_lie_benchmark.py --assemble excess
PYTHONPATH=src python3 experiments/cut_pair_lie_benchmark.py --assemble pairs
~~~

In six fresh processes per rule, with one warm-up per rule and alternating run order, median wall times for assembling the two matrices together were 0.91 seconds for excess and 0.62 seconds for pairs. The 62% reduction in integer nonzero entries applies to the degree-six boundary alone.
