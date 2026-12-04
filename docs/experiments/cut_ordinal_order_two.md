# Four rows detect an order-two image from the 3-sphere

The [pair filtration](cut_pair_lie_benchmark.md) detects an order-two image of a class $\alpha\in\pi_6(S^3)$. A smaller quotient detects the same image. Its integral certificate consists of four quartic Lie coordinates. In those coordinates the candidate is $(0,-1,0,0)$, and the boundaries are exactly the vectors with even coordinate sum.

## The quotient

Let $G=F[S^2]$. A factor in a word in the integral Magnus expansion has two cuts, in increasing order. Write $w$ for the number of factors, $\nu$ for the number of pairs of factors sharing a cut, counted at each common cut, and $M$ for the number of such pairs in which that cut is first in one factor and second in the other. Let $P$ be the image of $G$ after discarding words with $\nu>3$ or $w+M>4$. These words span a two-sided ideal since concatenation preserves all pairs and adds lengths. A nonzero face preserves each factor's cut order and merges only disjoint neighboring fibers. It therefore preserves length and can only increase the two pair counts. Degeneracies insert an empty cut. Thus $P$ is a simplicial group quotient of the pair quotient $Q_4$.

The length term is consequential. A cubic word covering the six cuts of simplicial degree six has no pair at a common cut. A cubic word covering five cuts has just one such pair and hence $M\le1$. The cubic boundary in degrees six to five consequently remains intact. Requiring $M=0$ at every length would lower its rank over $\mathbb F_2$ from 30 to 24, losing the known proof of integral injectivity.

## The integral certificate

Let $y$ denote the [specified integral quartic chain](../../experiments/cut_pair_lie_benchmark.py) in degree six and let $z=\partial y/2$. Its projection is an integral cycle in degree five. In the signed matrix of the quartic boundary, join a row to a column when its coefficient is nonzero. Each connected component gives a separate integer matrix. The following dimensions include zero columns in the entire matrix and omit them in the individual components.

| Retained words | Incoming matrix | Nonzero integer entries | Smallest component detecting $z$ modulo two |
|---|---:|---:|---:|
| $\nu\le3$ | 510 × 2,115 | 3,088 | 510 × 1,695 |
| $\nu\le3$ and $w+M\le4$ | 156 × 1,005 | 933 | 4 × 12 |

Write $ij$ for the factor with cuts $i,j$. The four rows are the standard Lyndon brackets on the following words, in order.

$$
(12,34,12,35),\quad(12,35,12,45),\quad(12,45,13,45),\quad(13,45,23,45).
$$

In their basis $e_1,\ldots,e_4$ the twelve columns are, up to sign, $e_i-e_j$ and $e_i+e_j$ for all $i<j$. The differences identify all four generators, and a sum gives twice the common generator. Total parity kills every column. The cokernel is therefore $\mathbb Z/2$, detected by the second coordinate of $z$ together with the other three in the parity sum. The full projected chain satisfies $\partial y=2z$. These same four coordinates already gave a parity functional in $Q_4$. The refinement makes them an integral direct summand of the target chain group to which just twelve columns contribute.

For the sphere comparison use the Moore cycle in $\gamma_4G$ representing $\alpha$ from the [pair-quotient calculation](cut_pair_lie_benchmark.md#passage-to-the-sphere), where $\gamma_i$ denotes the lower central series. If its image bounded in $P$, a Moore filling would lift to a Moore chain in degree six in $G$, since a degreewise surjection of simplicial groups is surjective on Moore chains. Linear and quadratic normalized chains there vanish since one or two factors cannot cover six cuts. The cubic component of the filling would be a cycle in the intact cubic matrix. Its 30 columns have rank 30 modulo two, which gives integral injectivity. The filling would consequently lie in $\gamma_4G$, where its quartic component would bound the projected Lie class of $z$. The four-row certificate excludes that possibility. Twice the image already vanishes in $Q_4$ and hence in $P$. Thus the image has exact order two. The order of a lift in the sphere group requires separate information.

## A comparison with colorings

Keep $\nu\le3$ in weight four. Choose three tensor labels, color them with three colors, and require distinct colors on labels that meet. Permutations of the palette are the morphisms. Taking a face can add constraints, so retaining words at or above a chosen [groupoid cardinality](baer_fiber_species.md#counting-structures-with-automorphisms) defines a quotient of this fixed-weight chain complex. For ordinary cardinality and for the cardinality counting involutions, 12 is the largest attained threshold at which $z$ still gives a non-boundary modulo two. Both retain precisely the same 90 rows and 1,755 columns, with 496 nonzero entries. Their rank is 84, rising to 85 on adjoining $z$. On this example the ordinary coloring count suffices.

Run from the repository root.

~~~sh
PYTHONPATH=src python3 experiments/cut_ordinal_order_two.py
~~~
