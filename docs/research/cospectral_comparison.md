# What do boundary-rank distributions distinguish?

For a single graph, the mod-two boundary ranks on ordered subsets detect local induced subgraphs. For a pair on a common vertex set, the joint distribution measures what happens when the *same order* is used in both graphs. These questions have different controls. For the first, compare with counts of individual paths and cycles. For the second, hold the graphs and their common permutation action fixed and vary their identification. [Degree words](cospectral_degree_fibers.md) · [Joint boundary ranks](paired_boundary_ranks.md)

## Four strongly regular graph families

For each ordered $j$-tuple of distinct vertices, take the induced adjacency matrix, insert one isolated vertex between successive entries, and compute the rank of its simplicial boundary over $\mathbb F_2$. Let $b_j$ count the orders giving rank two, and let $c_j$ count induced unoriented $j$-cycles. The entries below count distinct invariant values within each complete parameter family. [McKay's graph catalogues](https://users.cecs.anu.edu.au/~bdm/data/graphs.html) · [Program and reproduction commands](../../experiments/paired_boundary_ranks/comparison/README.md)

| Parameters | Graphs | $b_6$ | $b_7$ | $(b_6,b_7)$ | $c_6$ | $c_7$ | $(c_6,c_7)$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| $(25,12,5,6)$ | 15 | 15 | 13 | 15 | 15 | 14 | 15 |
| $(26,10,3,4)$ | 10 | 9 | 10 | 10 | 9 | 10 | 10 |
| $(28,12,6,4)$ | 4 | 4 | 1 | 4 | 4 | 4 | 4 |
| $(29,14,6,7)$ | 41 | 40 | 30 | 41 | 36 | 36 | 41 |

The two rank counts together distinguish the members of each family. The two cycle counts do also. A single coefficient can lose information as $j$ increases: all four graphs on 28 vertices have the same $b_7$, although $b_6$ distinguishes them. In the 29-vertex family the entire six-vertex rank distribution has 41 distinct values. [Comparison tables](../../experiments/results/paired_boundary_ranks/comparison/)

At order 25, 54 of the 156 unlabeled six-vertex graphs, including 47 connected ones, distinguish all fifteen graphs individually by their induced-subgraph counts. The induced path $P_6$ alone suffices. The two Latin square graphs contain respectively 2,100 and 2,808 induced copies, counting each six-vertex subset once. The vector of *all* 34 five-vertex pattern counts gives eight classes. Thus six is the least order of an induced pattern that can distinguish the whole family. For the two Latin square graphs alone, the four-clique counts already differ, 75 and 79. [Complete pattern counts](../../experiments/results/paired_boundary_ranks/census/induced_profiles25.csv)

### What limits a fixed tuple length?

Let $i(F,G)$ count the subsets of $V(G)$ inducing a graph isomorphic to $F$. If $w_r(F)$ is the number of orders of $V(F)$ for which the boundary has rank $r$, then the rank-$r$ count over all ordered $j$-tuples in $G$ is
$
\sum_{\substack{[F]\\ |V(F)|=j}} w_r(F)\,i(F,G).
$
This follows by grouping orders according to their underlying subset. It applies to both the ordinary and inserted boundaries. For the inserted boundary, $w_2(F)$ is zero unless $F$ is the disjoint union of a complete bipartite graph $K_{a,b}$, with $a,b>0$, and isolates. In that case $w_2(F)=2j!/\binom{a+b}{a}$. Indeed the strictly upper triangular adjacency matrix of an ordered graph has binary rank one exactly when its support is a nonempty rectangle with all its row vertices preceding all its column vertices.

McKay's 26-vertex graphs in rows 6 and 7 agree on all 156 six-vertex induced-subgraph counts. Consequently **every** rank frequency computed on ordered induced six-tuples agrees for that pair. At seven vertices $b_7$ has values 383,376 and 363,888, and $c_7$ has values 526 and 534. [26-vertex table](../../experiments/results/paired_boundary_ranks/comparison/26.csv)

No fixed tuple length can distinguish all Latin square graphs. To see this, fix $j$. On $n$ vertices each induced-pattern coordinate through order $j$ is an integer between zero and $n^j$, and the number of coordinates depends only on $j$. There are therefore only polynomially many such profiles in $n$. For a Latin square of order $q\ge5$, the $q$-cliques recover the rows, columns and symbols. Indeed, among four neighbors of a vertex in a clique, two share a coordinate line through that vertex; a cell outside that line has only two neighbors on it. Disjointness of lines recovers the three coordinate families up to permutation. Each graph thus represents at most $6(q!)^3$ labeled squares. The lower bound $(q!)^{2q}/q^{q^2}$ for the number of labeled Latin squares gives superpolynomially many nonisomorphic graphs in $n=q^2$, all with the same strongly regular parameters for each $q$. For every fixed $j$ and all sufficiently large $q$, two of those graphs have identical induced-pattern counts through order $j$. [Donovan and Grannell, *On the number of transversal designs*, introduction](https://grannell.net/Papers/TDgrowth.pdf)

## A test for the joint invariant

For a pair $G_1,G_2$ on $V$, a vertex order has full inserted boundary rank in both graphs if and only if it is an ordered Hamiltonian path of $G_1\cap G_2$. Therefore the simultaneous full-rank count depends only on the intersection for an unrestricted common order family (and on the family if it is restricted). On full orders the common subgroup acts freely, so conversion to orbit counts simply divides by its order. To test what intermediate joint ranks add, keep the individual graphs, the labeled intersection, the common group, and the order family fixed.

Here is a six-vertex example. Use the following edge lists, in which $uv$ denotes the edge with endpoints $u$ and $v$. Let $B'$ be the image of $B$ under the transposition $(2\,3)$.

| Graph | Edges |
|---|---|
| $A$ | 01, 14, 15, 23, 24, 25, 45 |
| $B$ | 01, 02, 03, 04, 05, 13, 45 |
| $B'$ | 01, 02, 03, 04, 05, 12, 45 |

Both pairs $(A,B)$ and $(A,B')$ have intersection $\{01,45\}$ and full common automorphism group $\langle(4\,5)\rangle$. The three adjacency characteristic polynomials are $t^6-7t^4-4t^3+7t^2+4t-1$. The individual rank distributions agree across the two comparisons since $A$ is fixed and $B'\cong B$. Nevertheless, among the 360 common-group orbits of full orders, **32** have inserted rank $(8,8)$ for $(A,B)$ and **30** for $(A,B')$. This intermediate coefficient distinguishes the identifications with the specified data held fixed. [Exact verifier](../../experiments/paired_boundary_ranks/comparison/paired_alignments.cpp)

There is a stronger example on seven vertices. Take the two placements below of the connected cospectral Atlas graphs G384 and G391. Write the first graph in each placement in column $A$ and the second in column $B$.

| Placement | Edges of $A$ | Edges of $B$ |
|---|---|---|
| 1 | 01, 02, 04, 14, 24, 25, 26, 34 | 03, 13, 15, 16, 23, 24, 35, 36 |
| 2 | 03, 04, 13, 14, 15, 16, 24, 34 | 01, 02, 23, 24, 25, 26, 35, 36 |

The labeled unions coincide. The labeled intersections are both the single edge $24$, and the full common subgroup in both placements is $H=\langle(5\,6)\rangle$. Consider every one of the $7!$ full vertex orders. Counting $H$-orbits, the coefficient of joint inserted rank $(6,6)$ is **576** in the first placement and **554** in the second. Thus the joint intermediate ranks retain information about the two placements even after specifying the two graph isomorphism types, both individual distributions, the labeled union and intersection, and the common group action. This is an invariant of the pair under simultaneous relabeling. [Enumeration and checks](../../experiments/paired_boundary_ranks/comparison/paired_alignments.cpp)
