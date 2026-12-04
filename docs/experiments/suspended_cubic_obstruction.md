# Moving the cubic obstruction to two common cuts

Let $G_r=F[S^r]$ and $A_r=G_r/\gamma_2G_r$, where $\gamma_w$ is the degreewise lower central series. For a Magnus word let $m_j$ count the letters cutting at position $j$, and put $\nu=\sum_j\binom{m_j}{2}$. The cut quotient $Q_t(G_r)$ retains coefficients with $\nu<t$. Let $a\in\pi_{11}Q_2(G_4)$ be the order-three class of the top cubic shuffle. Then $a$ lifts to $\pi_{11}Q_{86}(G_4)$ after localization at three. The lift uses a representative of the weight-nine obstruction for which every letter has two common cuts. [The cubic class and its obstruction](cubic_obstruction_cutoffs.md)

## Prepending a common cut

A generator $g_D$ of $(G_r)_q$ has cut set $D\subseteq\{1,\ldots,q\}$ of size $r$. Define a degree-raising homomorphism $P:(G_r)_q\to (G_{r+1})_{q+1}$ by
$$
P(g_D)=g_{\{1\}\cup\{d+1:d\in D\}}.
$$
The zeroth face kills every image generator. The first interior face merges the common cut with the first old position, killing a generator precisely when its old cut set contains $1$. Hence $d_1P=P d_0$. The remaining faces act on the old cuts, giving $d_iP=P d_{i-1}$ for $1\le i\le q+1$. Thus $P$ takes a Moore cycle to a Moore cycle and preserves its lower central subgroup. It also acts on the free Lie powers $L^w A_r=\gamma_wG_r/\gamma_{w+1}G_r$.

On normalized Lie homology $P$ induces suspension, up to orientation. To see this, take the shuffle cross product with the fundamental 1-simplex of $S^1$, and apply the map which tensors every letter of a bracket with that same simplex of $S^1$. This is the natural map used in the suspension theorem for Lie powers. Identify its target using the simplicial collapse $S^1\wedge S^r\to S^{r+1}$ which retains the top shuffle simplex whose circle cut precedes the $r$ other cuts. All other top simplices and the entire $r$-skeleton go to the basepoint. The fundamental shuffle has coefficient $\pm1$ on the retained simplex, so this collapse gives a homotopy equivalence on reduced free simplicial abelian groups. Applying a Lie power preserves simplicial homotopy equivalences.

In the shuffle cross product of a normalized Lie word there is one summand for each insertion position of the new circle cut. If the insertion follows an old position, some letter uses that position because the word covers all old positions. The collapse kills that letter and hence the whole bracket. Inserting the cut first sends every letter to $P(g_D)$ on the associated Lie power. Iterating gives $P^2$ for double suspension. For a tensor word $U$ of weight $w$, each of the $k$ new positions in $P^k U$ belongs to all $w$ letters. Therefore
$$
\nu(P^k U)=\nu(U)+k\binom{w}{2}.
$$ Mikhailov's Corollary 5.1 makes double suspension starting at $A_2$ injective on Lie homology. Its construction preserves weight. [Mikhailov, Theorem 5.1, display (5.1), and Corollary 5.1](https://arxiv.org/pdf/1808.00681#page=9)

## A group cycle for the obstruction

Work at the prime three. In the integral lower central series of $G_2$, the word $\lambda_1\lambda_1$ generates $H_8(NL^9 A_2)\cong\mathbb Z/3$. Below weight nine only weight one in degree two and weight three in degree five occur. At weights $3^k$ for $k\ge3$, the minimum degree is at least $2+3k\ge11$. Thus the generator has no incoming differential from degree nine and no outgoing differential to degree seven. Convergence gives a Moore cycle $u\in (\gamma_9G_2)_8$ whose leading Lie class generates this group. Here and below integral representatives of localized classes may be multiplied by an integer prime to three. [Mikhailov, §4 and Theorems 5.3–5.5](https://arxiv.org/pdf/1808.00681#page=8) · [Curtis, Theorems 7.2–7.5](https://math.mit.edu/~hrm/palestine/curtis-simplicial-homotopy.pdf#page=59)

## Removing the two lowest cut counts

A normalized weight-nine word of $A_2$ in degree eight has 18 incidences. Its minimum pair count is 12, attained at six double positions and two triple positions. We can change the leading Lie cycle of $u$ by an integral boundary so that every term has pair count at least 14.

First consider a bracket monomial with all eight positions occupied at least twice. Pick a position of smallest multiplicity $m$ and split it into two adjacent new positions of multiplicities $1$ and $m-1$. This defines a degree-nine bracket by assigning each of the $m$ occurrences of the old cut to one of the two positions. Occurrences in different leaves of the bracket may be lifted separately even when the old letters agree. Merging the split recovers the original monomial. The split reduced the pair count by $m-1$, whereas every other surviving merger costs at least $m$. The endpoint faces kill a letter. Thus the signed boundary of the lifted bracket gives the original bracket plus terms of strictly larger pair count.

A profile of count 13 containing a singleton must have multiplicities $1,2,2,2,2,3,3,3$, in some order. Indeed 17 incidences distributed among the seven other positions have minimum pair count 13, attained only at that distribution. Choose one of the four double positions which is not adjacent to the singleton and split it into two singles. The only adjacent pair of singles in the lifted word is the chosen split. Every other surviving merger costs at least two. Again the boundary replaces the original bracket by terms of strictly larger count.

Lie brackets on fixed letters are homogeneous for the cut count. Applying these replacements first at count 12 and then at count 13 gives the asserted homologous cycle in chains modulo degeneracies. Passing to its Moore representative preserves the lower bound: Moore normalization subtracts terms obtained by faces followed by degeneracies, and nonzero faces never lower the count. Lift the correcting Lie chain to a Moore chain of $\gamma_9G_2$ by surjectivity on Moore chains. Multiplying $u$ by its boundary, with the appropriate sign, gives a group cycle $u'$ with the corrected weight-nine term. [Cut counts under faces and degeneracies](sphere_fiber_filtration.md)

Now take $c=P^2u'\in (\gamma_9G_4)_{10}$. Its leading class in $H_{10}(NL^9 A_4)\cong\mathbb Z/3$ is nonzero by double suspension. Every weight-nine term of its Magnus expansion has two new universal cuts, contributing $2\binom92=72$ in addition to at least 14 from the old cuts. Every term of weight $w\ge10$ already has $2\binom{w}{2}\ge90$ from the two universal cuts alone. Hence every nonconstant term of this Moore cycle has $\nu\ge86$.

## Lifting the cubic class

Put $G=G_4$. The tail of its lower central series gives $\pi_{10}(\gamma_{10}G)_{(3)}=0$. Indeed the weights $10$ through $26$ have no three-local Lie homology, and all later contributing weights $3^k$ have minimum degree at least $4+3k\ge13$. The connectivity of $\gamma_wG$ tends to infinity, so the same finite-tower argument used for $G$ applies to the tail starting at $\gamma_{10}G$. The homotopy exact sequence therefore makes
$$
\pi_{10}(\gamma_9G)_{(3)}\longrightarrow H_{10}(NL^9 A_4)_{(3)}
$$
injective. The cycle $c$ maps to a generator, so $[c]$ generates the group on the left as well. [Mikhailov, §5](https://arxiv.org/pdf/1808.00681#page=11) · [Curtis, Theorem 7.2](https://math.mit.edu/~hrm/palestine/curtis-simplicial-homotopy.pdf#page=59)

The cubic class lifts to $\pi_{11}(G/\gamma_9G)_{(3)}$ since $H_{10}(NL^w A_4)_{(3)}=0$ for $4\le w\le8$. Its connecting class in $\pi_{10}(\gamma_9G)_{(3)}$ is consequently a multiple of $[c]$. Write $J$ for the image of $\gamma_9G$ in $Q_{86}(G)$. The connecting class maps to zero in $\pi_{10}J$ after localization: the quotient kills the actual cycle $c$. Naturality of the homotopy exact sequence for $G\to G/\gamma_9G$ and $Q_{86}(G)\to Q_{86}(G)/J$ now lifts the image of the cubic class to $\pi_{11}Q_{86}(G)_{(3)}$. In degrees through twelve, $J$ maps trivially into $Q_2(G)$, since a length-nine word has at least 36 incidences. Therefore the new lift restricts to $a$. This argument does not specify a Moore word for $u$ or the last cutoff at which $a$ lifts.

Together with the upper bound, this places the first obstructed quotient $Q_T$ in the interval $87\le T\le112$. At old count 14 the occupancy sequence $(1,1,2,2,3,3,3,3)$ permits a tie between the distinguished face and another face. The one-face argument leaves these terms unresolved. An [explicit composite cycle](composed_cubic_cut.md) avoids this count altogether and gives a lift through $Q_{94}$.

## Reproduction and comparisons

Run the following commands from the repository root.

~~~sh
PYTHONPATH=src python3 experiments/suspended_cubic_obstruction.py
PYTHONPATH=src python3 experiments/cubic_obstruction_cutoffs.py
~~~

The first checks both simplicial identities for prepending a cut and verifies the shuffle formula and its boundary sign on 384 normalized tensor words. It checks the strictly increasing corrections for all 316 ordered occupancy sequences with old count 12 or 13. The second checks the signed boundary on weight-nine brackets, including a repeated generator, and compares integral corrections with the full boundary on a smaller example. The sphere-level lift uses the suspension and connectivity theorems above.

The lower central series distinguishes weights three and nine in this example. It determines which leading class obstructs the lift to the sphere. The cut filtration distinguishes representatives within weight nine. The integral splitting argument and the two common cuts record how long the obstruction remains invisible in the quotients $Q_t$.

Two points of comparison concern earlier uses of repetitions and shuffles. Audoux, Meilhan and Yasuhara impose a bound on the maximum repetition of an index in Magnus expansions for links. Here a letter already has several cut positions, and $\nu$ sums pairs over those positions. For instance, two words with maximum occupancy two can have different numbers of double positions. Bartholdi and Mikhailov give shuffle representatives for the first Serre classes on the two-sphere. Our [prime-seven count](shuffle_fiber_support.md) determines which multisets support the signed shuffle boundary in the two-cut model, and the present calculation uses cut multiplicities to change an obstruction representative. [Audoux, Meilhan and Yasuhara](https://arxiv.org/abs/2205.04768) · [Bartholdi and Mikhailov, §8](https://arxiv.org/html/1805.10894#S8)
