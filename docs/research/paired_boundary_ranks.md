# Joint boundary-rank distributions of two Latin square graphs

Let $P$ be the Latin square graph of addition in $\mathbb F_5$ and let $L$ be the graph of the square with rows 01234, 14320, 23401, 30142, 42013. Both have vertex set $V=\mathbb F_5^2$. Two distinct cells are adjacent if they share a row, column, or symbol. The graphs have spectrum $12^1,2^{12},(-3)^{12}$ and automorphism groups of orders 600 and 72. They are graphs P25.15 and P25.12 in Brouwer's table and rows 2 and 1 in McKay's graph6 file, respectively. [Brouwer, *Paulus graphs*](https://aeb.win.tue.nl/graphs/Paulus.html) · [McKay, census data](https://users.cecs.anu.edu.au/~bdm/data/sr251256.g6)

[Reproduction guide](../experiments/paired_boundary_ranks.md) · [Complete tables](../../experiments/results/paired_boundary_ranks)

## 1. The group and the statistic

Fix a permutation group $H\le\operatorname{Aut}(P)\cap\operatorname{Aut}(L)$ on the common vertex set. Equivalently one can start with two $H$-actions and an equivariant identification of their vertex sets. The identification specifies what it means to use the same order in both graphs. For a family $\Omega$ of orders preserved by $H$, define the joint polynomial

$$
B_\Omega(x,y)=\sum_{[\pi]\in H\backslash\Omega}x^{\rho_P(\pi)}y^{\rho_L(\pi)}.
$$
For the ordinary rank, $\rho_G(\pi)$ is the rank over $\mathbb F_2$ of the sum of all principal one-index deletions of the ordered adjacency matrix. For the rank after insertion, adjoin an isolated vertex between every two successive entries of $\pi$, then take the same boundary. For a tuple of distinct vertices, use the induced graph in their specified order. If $N_\pi$ is the strict upper triangle of its adjacency matrix, the rank after insertion is $2\operatorname{rank}_{\mathbb F_2}N_\pi$. Its maximum possible value on 25 vertices is 48. [Lengyel, Proposition 6.6](https://arxiv.org/abs/2512.10281v3)

The ordered adjacency matrices are unchanged under $\pi\mapsto h\pi$ for $h\in H$. Both ranks are consequently well-defined on orbits. The action on full orders is free. For every $H$-stable family of full orders, the orbit polynomial is therefore the labeled joint polynomial divided by $|H|$. Taking the $H$-orbit of a single fixed order always gives one joint rank pair. The information comes from comparing both ranks on many common orbits. If $\Omega$ is specified from the graphs and the group action, simultaneous relabeling preserves this polynomial. The two marginals are $B_\Omega(x,1)$ and $B_\Omega(1,y)$.

In the displayed cell coordinates the full intersection of the two automorphism groups is

$$
H=\langle h\rangle\cong C_4,\qquad h(r,c)=(3c,3r+4).
$$
It fixes $(1,2)$ and has six orbits of length four. Every nonidentity element fixes only $(1,2)$. To verify the intersection, observe that each five-clique is a coordinate line. Of any four neighbors of a vertex in a clique, two must lie on the same coordinate line through it. A vertex off that line has only two neighbors on it. The three families of lines are recovered from disjointness. Thus an automorphism permutes coordinate families and their labels. Exhausting those permutations gives the claimed intersection ([common_actions.py](../../experiments/paired_boundary_ranks/common_actions.py)).

A different identification can yield a common dihedral group of order 12, and 12 is maximal over identifications. On the Paley coordinates its generators can be taken to be $(r,c)\mapsto(-r-c,c)$ and $(r,c)\mapsto(-r,r+c)$; [common_actions.py](../../experiments/paired_boundary_ranks/common_actions.py) gives the transport to the second square. Any common subgroup has order dividing 24 and fixes a vertex, since every automorphism of $L$ fixes its unique vertex lying in four intercalates. A common subgroup of order 24 would be a full Paley vertex stabilizer. Such a stabilizer contains an element of order 12, whereas the element orders in $\operatorname{Aut}(L)$ are $1,2,3,4,6$. The computations in §§2–4 use the original labeling and $H=C_4$.

## 2. Complete vertex orders with consecutive rows or columns

Choose all full orders in which every row occurs consecutively, and all those in which every column occurs consecutively. The two families are disjoint. This prescription depends only on the simultaneously labeled pair: among the eleven common five-cliques the disjointness graph is $K_5\sqcup K_5\sqcup K_1$. Its two five-vertex components recover the row and column partitions. The generator $h$ exchanges them. There are $2(5!)^6$ orders and $1,492,992,000,000$ free $H$-orbits.

**Joint counts after insertion.** An entry counts orbits with the stated rank in the Paley graph (row) and in the other Latin square graph (column). All omitted ranks have zero count.

| $P$ / $L$ | 40 | 42 | 44 | 46 | 48 |
|---:|---:|---:|---:|---:|---:|
| 40 | 16,598,016 | 285,668,352 | 705,567,744 | 202,890,240 | 718,848 |
| 42 | 309,344,256 | 10,922,711,040 | 45,512,239,104 | 21,312,774,144 | 188,614,656 |
| 44 | 896,117,760 | 47,132,328,960 | 337,975,948,800 | 265,473,709,056 | 5,505,191,424 |
| 46 | 292,386,816 | 22,939,499,520 | 266,433,343,488 | 405,766,370,304 | 22,899,382,272 |
| 48 | 995,328 | 193,471,488 | 5,483,828,736 | 22,915,611,648 | 9,626,688,000 |

Each graph has 38,220,595,200 full-rank orbits. Each row block is a clique. The only possible failures of Hamiltonian adjacency are at the four transitions between blocks. From the last cell of one row precisely two of the five cells in the next row are adjacent. The fraction of full-rank orders in either graph is therefore $(2/5)^4$. Exactly 9,626,688,000 orbits have full rank in both. These are precisely the orders in the family that trace Hamiltonian paths in the intersection graph $P\cap L$. For example, 995,328 orbits have rank 48 in $P$ and 40 in $L$. The marginal counts differ at each lower rank.

**Verification.** In each ordered five-clique, the first four rows and last four columns of $N_\pi$ form a unit upper triangular matrix. Eliminate these 20 pivots in the five blocks. What remains is a strictly upper triangular $5\times5$ matrix $F$, and the inserted boundary rank is $40+2\operatorname{rank}F$. Only the last entry of the first block and the first entry of the last block affect $F$. The code counts the $(4!)^2$ possible completions of these two blocks with their exact multiplicity, enumerates the three middle block orders and computes both ranks for the same order. A separate dynamic program counts the orders satisfying the four Hamiltonian adjacency conditions in one or both graphs ([lines/check_joint_max.py](../../experiments/paired_boundary_ranks/lines/check_joint_max.py)). The literal 49 principal deletions were checked against the elimination on 240 full orders. All 1,296 row-block orders of the cyclic square of order three were checked exhaustively as a further test.

## 3. Complete vertex orders defined by the subgroup alone

Choose either generator of $H$. Put each of its six four-cycles in a consecutive block, read in that generator's direction, with any starting vertex. Place the six blocks and the singleton in any order. The generator is chosen once for the whole order. These choices give $2\cdot7!\cdot4^6=41,287,680$ distinct full orders, or 10,321,920 orbits under $H$. Two independent enumerations gave the following marginals. Counts are in $H$-orbits.

| Ordinary rank | $P$ | $L$ | Inserted rank | $P$ | $L$ |
|---:|---:|---:|---:|---:|---:|
| 18 | 2,180 | 2,360 | 34 | 0 | 64 |
| 20 | 378,464 | 382,268 | 36 | 1,520 | 13,280 |
| 22 | 6,066,676 | 6,097,652 | 38 | 281,136 | 209,488 |
| 24 | 3,874,600 | 3,839,640 | 40 | 5,493,984 | 5,324,672 |
| | | | 42 | 4,545,280 | 4,774,416 |

An example, labeling $(r,c)$ by $5r+c$, is the order

    7 1 19 13 20 12 5 2 9 18 23 21 16 3 24 11 15 0 4 14 10 6 17 8 22

Its ordinary ranks are $(24,22)$ and its ranks after insertion are $(40,34)$. The two graphs agree on each of the seven individual $H$-orbits. One four-cycle of the permutation induces an independent set in both graphs, so no order in this family traces a Hamiltonian path. The rank difference detects how the orbits are joined. The full joint table, including the coupling between the ordinary and inserted ranks, is [cyclic_orders.csv](../../experiments/results/paired_boundary_ranks/cyclic_orders.csv).

For comparison, the 12,000 images of row-major order under $\mathrm{AGL}(2,5)$ give ordinary ranks 20, 22, 24 with respective counts $(600,4200,7200)$ for $P$ and $(292,6860,4848)$ for $L$. These are labeled orders. The affine group supplies an order family, while $C_4$ preserves both graphs. In particular, one cannot divide the affine counts by 12,000 to count graph-automorphism orbits. The complete affine joint distributions are in [affine_ranks.txt](../../experiments/results/paired_boundary_ranks/affine_ranks.txt).

## 4. Six vertices suffice for the fifteen-graph census

For each graph take all ordered six-tuples of distinct vertices and insert an isolated vertex between successive entries. This is a uniform domain of $25\cdot24\cdot23\cdot22\cdot21\cdot20=127,512,000$ tuples, without any choice of subgroup. The rank-two bin alone has fifteen distinct values in McKay's census. The full-rank bin is 3,420,000 in all fifteen. For the chosen pair the full distributions are as follows.

| Rank after insertion | $P$, tuples | $L$, tuples |
|---:|---:|---:|
| 0 | 0 | 0 |
| 2 | 111,600 | 79,488 |
| 4 | 6,574,800 | 6,792,336 |
| 6 | 60,996,000 | 61,117,200 |
| 8 | 56,409,600 | 56,102,976 |
| 10 | 3,420,000 | 3,420,000 |

The tuples of rank two in both graphs form 1,728 $H$-orbits. There are 301,250 orbits of simultaneous rank ten. No nonidentity element of $H$ fixes an ordered six-tuple of distinct vertices, so turning tuple counts into orbit counts divides by four. Both joint tables, before and after insertion, are included. Before insertion the six-tuple distributions give seven distinct profiles among the fifteen graphs.

There is an elementary check on the separating coefficient. The boundary has rank two exactly when the forward matrix has rank one. Its nonzero entries then occupy a rectangle $U\times W$. Strict upper triangularity forces every element of $U$ to precede every element of $W$. The induced graph must be $K_{a,b}$ together with isolated vertices, where $a=|U|$ and $b=|W|$ are positive. Each such six-vertex induced graph contributes $2\cdot6!/\binom{a+b}{a}$ orders. The code verifies this formula on each isomorphism class of six-vertex graphs, then sums the counts over induced subgraphs of each census graph.

Two other domains give direct comparisons with the previous degree-word calculation.

- **Common neighbors of an edge.** For each edge $uv$, induce on its five common neighbors and take all $5!$ orders. All fifteen graphs have 18,000 trials. The ordinary rank-four frequency alone separates them. In $P$ and $L$ it is 5,400 and 7,416. The ranks after insertion also separate the pair: rank six occurs 0 and 2,880 times. For a Latin square of order five the five common neighbors induce $K_3\sqcup2K_1$, except when the edge belongs to an intercalate, when they induce $K_3\sqcup K_2$. After insertion the ranks for these two disjoint unions of cliques are respectively 4 and 6 for every order.
- **Closed six-step walks.** For each rooted, oriented walk $v_0,\ldots,v_6=v_0$, apply the ordinary boundary to the matrix on the seven occurrences, allowing repeated vertices. The counts at ranks $(0,2,4,6)$ are $(95100,297600,1791000,811800)$ for $P$ and $(92676,302328,1794408,806088)$ for $L$. Each sums to $\operatorname{tr}A^6=2,995,500$. The rank-zero frequencies distinguish all fifteen graphs. The number of induced six-cycles alone also distinguishes all fifteen. The census records both counts. The boundary vanishes precisely when the induced adjacency on the six cyclic positions is $C_6$ or the complete bipartite graph between even and odd positions. The latter allows repeated vertices within a parity class. An independent enumeration of induced subgraphs verifies the rank-zero count. For the original $C_4$, the action on positive-length rooted walks is free. For the alternative dihedral identification some walks have stabilizers, and [common_walks.cpp](../../experiments/paired_boundary_ranks/common_walks.cpp) uses Burnside's formula for the joint distribution on walks admissible in both graphs.

No nontrivial subgroup can be used simultaneously for all fifteen graphs, since two members have trivial automorphism group. The six-tuple counts and the closed-walk counts above are graph invariants for the whole family. [Brouwer, table of automorphism groups](https://aeb.win.tue.nl/graphs/Paulus.html)

## 5. Unrestricted orders

The complete distributions on all $25!$ orders of $P$ and $L$ have not been evaluated. The exact rank-48 counts after insertion on that domain, from the Hamiltonian path calculation, are 943,480,095,510,337,200 and 943,505,529,760,863,360. The separately identified sample in [supplement/sample.csv](../../experiments/results/paired_boundary_ranks/supplement/sample.csv) gives both joint distributions on the same four million pseudorandomly shuffled orders (seed 20261124). For example, inserted rank 38 occurred 59,447 times in $P$ and 148,921 times in $L$. The sample is not used in any of the exact tables above. [Previous calculations and reproduction code](cospectral_degree_fibers.md)

For the connected cospectral tree pair of order 17 in the previous note, the entire distribution on all $17!$ orders after insertion is computed in [trees/tree_rank.cpp](../../experiments/paired_boundary_ranks/trees/tree_rank.cpp). Its maximum ranks are 26 and 28. The same program also treats a pair with a common transposition, obtained by attaching two twin leaves. On this pair the maxima are 24 and 26. The appendix gives the counts and the recurrence.

## Appendix. Complete boundary-rank distributions on 17 vertices

Let the two trees have, respectively, the following edges on vertices 0 through 9.

* First tree: 01, 02, 23, 34, 05, 56, 67, 68, 89.
* Second tree: 01, 02, 03, 34, 35, 56, 67, 78, 89.

Here 01 is the edge joining vertices 0 and 1. In each tree adjoin the path
0,10,11,12,13,14,15 and the edge joining 14 and 16. The transposition
of 15 and 16 acts as an automorphism of both trees in this labeling.
Their matching counts for matchings of sizes zero through seven are
1,16,100,311,506,413,146,16, with no larger matchings. The characteristic
polynomial of a forest has these matching counts as its unsigned
coefficients, so the trees have the same adjacency spectrum.

For every order insert an isolated vertex between successive vertices, and
take the binary rank of the adjacency boundary. The table counts labeled
orders; halving each entry gives the number of orbits under the common
transposition, since it fixes no full order.

| Rank | First tree | Second tree |
|---:|---:|---:|
|14|39,171,675,756,800|34,407,965,802,624|
|16|125,590,992,231,040|123,117,707,437,504|
|18|130,716,813,833,088|136,435,077,550,016|
|20|53,050,791,084,416|54,680,094,870,496|
|22|6,952,710,711,712|6,780,006,688,640|
|24|204,444,478,944|265,193,849,632|
|26|0|1,381,897,088|

Each column sums to 17!. The maximum numbers of edges in spanning linear
forests of the two trees are 12 and 13. The path-cover formula consequently
gives maximum ranks 24 and 26.

For the trees of the previous degree-word calculation replace edge (14,16)
by (15,16) in both trees. Their full distributions are also returned by
tree_rank.cpp.

### Counting linear extensions

All 2^16 orientations of either tree are acyclic. For an orientation O,
compute its binary adjacency rank by Gaussian elimination. Its contribution
to twice that rank is its number of linear extensions. To compute this
number, root the tree at vertex 0. In each subtree record the number of
linear extensions for each position of its root. When merging an ordered
part of size a with its next child subtree of size b, let p be the zero-based
position of the parent, q the position of the child, and t the number of
vertices of the child subtree placed before the parent. There are
binomial(p+t,p) binomial(a-1-p+b-t,a-1-p) interleavings. Accept exactly
t <= q when the parent precedes the child, and t > q otherwise. The new
parent position is p+t. This recurrence accounts for every linear
extension exactly once. The reproduction guide gives the compile command.
