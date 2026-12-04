# Which cut pairs detect the first odd-primary sphere class?

Let $p$ be an odd prime. The first element of order $p$ in $\pi_{2p}(S^3)$ can be detected in a quotient where two tensor factors may share one cut. Which two cuts must the quotient remember? Each factor has a first cut and a last cut. Allowing a first cut of one factor to coincide with a last cut of another contributes nothing to this test. Coincidences of two first cuts and of two last cuts are both necessary.

## Three species on a cut fiber

Use the [integral shuffle representative](prime_shuffle_bockstein.md) in the free simplicial group on the simplicial two-sphere. In a tensor word, factor $a$ has two cut positions $i_a<j_a$. At position $k$, the label set $U_k$ is the disjoint union of the labels $F_k$ with $i_a=k$ and the labels $L_k$ with $j_a=k$. On this two-sorted set consider the following species of marked pairs. All other labels remain unmarked.

| Species | Structure on the fiber | Number |
|---|---|---:|
| $FF$ | Two labels opening at this cut | $\binom{\lvert F_k\rvert}{2}$ |
| $FL$ | One label opening and one closing | $\lvert F_k\rvert\,\lvert L_k\rvert$ |
| $LL$ | Two labels closing at this cut | $\binom{\lvert L_k\rvert}{2}$ |

Every bijection preserving the two sorts transports each structure. Forgetting the sorts and adding the three counts recovers $\binom{\lvert U_k\rvert}{2}$. For any subset $A$ of the three species, keep words with at most one coincident pair in total, whose type, if present, belongs to $A$. A nonzero face merges disjoint neighboring fibers and preserves every old coincidence and its type. Concatenation also preserves them. The discarded words therefore define a simplicial quotient of the Magnus expansion. Write $Q(A)$ for the image of the free simplicial group in this quotient.

**Proposition.** The image of the order-$p$ Serre class in $\pi_{2p-1}Q(A)$ has order $p$ if $FF,LL\in A$, and is zero otherwise.

In degree $2p$, a normalized tensor word of weight $p$ uses every position once. It is a perfect matching of the positions together with an ordering of its $p$ factors. In degree $2p-1$ precisely one position is shared. A target word there has two parents, obtained by splitting its shared position in the two possible orders. Both parents enter the boundary with the same face sign. Before imposing the restriction to $A$, the [comparison with the sphere](prime_shuffle_bockstein.md#the-first-detecting-cut-quotient) identifies the image of the Serre class, up to a unit modulo $p$, with an integral Lie cycle $z=\partial y/p$. Here $y$ is the right-nested bracket lift of the signed top shuffle, with its last bracket letter chosen to be the last factor to open. In the degrees of the candidate and of its possible fillings, the normalized Moore groups of the quotient are the corresponding projected weight-$p$ Lie chains. Indeed, shorter words miss a position and longer words exceed the pair bound. Further restricting the allowed pair types still acts on whole multisets of letters.

**Necessity.** Two parents have opposite shuffle signs. Their bracket contributions cancel whenever they induce the same distinguished letter after the merge. The last factor to open can change only at an $FF$ collision. Consequently $z$ projects to zero if $FF$ is omitted. Instead choose the last factor to close as the distinguished letter in the lift, giving a chain $y'$. Both lifts reduce to the same signed shuffle modulo $p$. Their difference divided by $p$ is integral in the Lie lattice: for each matching, the tensor words ending in one fixed letter give the integral coordinates in the right-nested bracket basis. Thus $\partial y'/p$ represents the same class and is supported on $LL$ collisions. Omitting $LL$ kills this representative. In particular, keeping the entire support of $z$ alone would give the wrong test for a boundary.

In degree $2p-1$, every normalized weight-$p$ target has one double fiber and $2p-2$ singleton fibers. For any species $D$ on ordinary finite sets, the sum of its cardinalities over the fibers is therefore $|D[2]|+(2p-2)|D[1]|$ on every target, where $D[m]$ denotes its structures on a fixed $m$-element set. The first and last cut of a factor supply the extra data used by the three species above.

## A cocycle from cyclic permutations

Here is a test using only $FF$ and $LL$. Choose the ordered word $v_0$ whose factors have cuts $(1,p+1),\ldots,(p,2p)$. Its $p$ cyclic orderings $v_0,\ldots,v_{p-1}$ have all their opening cuts before all their closing cuts. A top tensor word of this form is specified by the successive factor labels in each half. Pass from one cyclic ordering to the next by moving the leading label to the end of the opening list by adjacent swaps, then doing the same in the closing list. Choose the direction of the cyclic orderings to agree with these moves. Each path has even length $2(p-1)$. An adjacent swap in the first list gives an $FF$ target, and a swap in the second gives an $LL$ target. Its two parents are exactly the words just before and just after the swap.

For an integral top Lie chain $c$, write $c(v)$ for its coefficient on the ordered tensor word $v$. The coefficients on the cyclic orderings satisfy

$$
\sum_{t=0}^{p-1}c(v_t)=0.
$$

Indeed, in a commutator $ab-ba$ each word in $ab$ and the corresponding word in $ba$ are cyclic rotations, with opposite coefficients. Every top Lie chain here is a sum of commutators.

On the path from $v_{t-1}$ to $v_t$, let $u_{ts}$ be the target of swap $s$, and let $j_{ts}$ be its one-based face index. Its boundary coefficient is $(-1)^{j_{ts}}$ times the sum of the two parent coefficients. Taking the alternating sum along this even path gives

$$
c(v_t)-c(v_{t-1})
=\sum_{s=1}^{2(p-1)}(-1)^{s+j_{ts}}(\partial c)(u_{ts}).
$$

Define the integral functional $\lambda$ on target chains by summing these evaluations with the weight $p-t$ on path $t$, for $1\le t\le p-1$. Telescoping and the cyclic identity give $\lambda(\partial c)=-p\,c(v_0)$. Thus $\lambda\bmod p$ vanishes on every incoming Lie boundary. Applying the same identity to $y$ gives $\lambda(z)=-y(v_0)=\pm1$, since the distinguished letter occurs last in $v_0$. The class survives using at most $2(p-1)^2$ ordered tensor coordinates. Together with $pz=\partial y$ and the sphere comparison above, this proves sufficiency.

## Sizes and controls

A target multiset consists of three cut positions joined by two factors, and a matching of the other $2p-4$ positions. Taking the shared position to be the smallest, middle or largest of the three gives $FF$, $FL$ or $LL$, respectively. Each species therefore accounts for exactly one third of the target multisets. At $p=3$, keeping $FF$ and $LL$ gives an incoming matrix of rank 23 over $\mathbb F_3$. Adjoining $z$ raises the rank to 24. Keeping $FF$ and $FL$ gives the same number of rows, with rank 28 both before and after adjoining $z$.

For the larger matrix check, restrict to top words with all openings before all closings and retain the $FF$ and $LL$ faces. Both parents of every such target stay in this block. It has $p!$ top matchings and $(p-1)p!$ target multisets. For example, an $FF$ target has $p-1$ choices of the double opening slot and $p!/2$ choices of partners. The $LL$ count is equal. Each multiset contributes $(p-1)!$ integral Lie basis elements.

| Prime | All target multisets | Target multisets in the block | Ordered coordinates used by $\lambda$ |
|---:|---:|---:|---:|
| 3 | 30 | 12 | 8 |
| 5 | 3,780 | 480 | 32 |
| 7 | 810,810 | 30,240 | 72 |

At $p=5$, elimination on the $11{,}520$-row, $2{,}880$-column block gives rank $2{,}879$ over $\mathbb F_5$, rising to $2{,}880$ upon adjoining $z$. The cyclic calculation gives an independent check directly on the ordered tensor coefficients. At $p=11$ and $13$ it uses 200 and 288 coordinates, respectively.

Run the [experiment](../../experiments/odd_prime_cut_species.py) from the repository root.

~~~sh
PYTHONPATH=src python3 experiments/odd_prime_cut_species.py
~~~
