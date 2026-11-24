# Degree words for the fifteen strongly regular graphs with parameters (25,12,5,6)

Two finite enumerations distinguish all fifteen isomorphism classes. The first counts realizations of the open degree word $(10,10,10,10)$. The second tests whether the word $(10,12,10)$ occurs on a three-step return at a specified root. Both use degrees after deleting the endpoints of an edge. The sums range over all edges, so they are invariants under graph isomorphism. Neither sum uses an affine presentation or requires vertex transitivity.

## 1. Choice of graphs

Among strongly regular graphs, the first adjacency spectrum above order 16 shared by nonisomorphic graphs occurs at order 25. There are fifteen graphs with parameters $(v,k,\lambda,\mu)=(25,12,5,6)$. Their adjacency matrices satisfy $A^2=6I-A+6J$ and have spectrum $12^1,2^{12},(-3)^{12}$. At orders 17 and 21 each realizable primitive parameter set determines one graph. Disconnected strongly regular graphs are disjoint unions of equal cliques and are determined by their parameters. Without strong regularity two cospectral trees already occur at order 17 (§6). [Brouwer and Van Maldeghem, *Strongly Regular Graphs*, parameter table](https://homepages.cwi.nl/~aeb/math/srg/rk3/srgw.pdf)

Take $P$ to be the Latin square graph of addition in $\mathbb Z/5$, and $L$ the Latin square graph on the rows below. The vertices are cells. Distinct cells are adjacent if they share a row, a column, or a symbol.

    0 1 2 3 4
    1 4 3 2 0
    2 3 4 0 1
    3 0 1 4 2
    4 2 0 1 3

These are the two main classes of Latin squares of order five. Brouwer calls the graphs $P25.15$ (Paley) and $P25.12$ (LS(5)). They occur in rows 2 and 1, respectively, in McKay's graph6 data. These two numbering systems differ. [Brouwer, *Paulus graphs*](https://aeb.win.tue.nl/graphs/Paulus.html) · [McKay, graph6 data](https://users.cecs.anu.edu.au/~bdm/data/sr251256.g6)

## 2. The ordinary boundary and the Hamiltonian calculation

For each rooted oriented closed walk $a,b,c,d,a$, form the adjacency matrix on its five occurrences and sum its five principal deletions in $\mathbb F_2$. Rank two occurs exactly when all four vertices span a clique. Indeed, writing $x=A_{ac}$ and $y=A_{bd}$, the boundary vanishes for $x=y=0$, has rank two for $x=y=1$, and has Pfaffian $x+y$.

| Count | $P$ | $L$ |
|---|---:|---:|
| Intercalates | 0 | 4 |
| Four-cliques | 75 | 79 |
| Closed four-step walks of boundary rank 0 | 8,700 | 8,796 |
| Closed four-step walks of boundary rank 2 | 1,800 | 1,896 |
| Closed four-step walks of boundary rank 4 | 11,400 | 11,208 |
| Vertex orders with full-rank boundary after isolated-vertex insertion | 943,480,095,510,337,200 | 943,505,529,760,863,360 |

An intercalate is a two-by-two Latin subsquare. Each coordinate line contains five cells and accounts for five four-cliques. A vertex outside a line has precisely two neighbors on it. A four-clique off the lines must use each of the three coordinate types exactly once for each vertex's three neighbors. Its cells therefore form an intercalate. The cyclic square has none, since a nonzero difference in $\mathbb Z/5$ cannot have order two. The four in the displayed square have zero-based row and column pairs $(01,23),(12,12),(13,02),(14,24)$, where, for example, $01$ denotes the pair $(0,1)$.

For any of the fifteen graphs, if $K$ is the four-clique count, there are $24K$ rank-two words. For one specified chord, the number of closed four-step walks on which it occurs is $25\cdot12\cdot5^2=7500$. Both chords occur on the $24K$ rank-two words. Inclusion-exclusion and $\operatorname{tr}(A^4)=21900$ give the other two columns of ranks. The last row in the table uses a different matrix. It counts the ordered Hamiltonian paths using Proposition 6.6 of *Computations with diagonal simplicial tensor modules*. The code checks the ordered path counts by two decompositions, one at the middle vertex and one at the middle edge. [Lengyel, arXiv:2512.10281v3](https://arxiv.org/abs/2512.10281v3)

## 3. Degrees along an open walk

Write $d_i=\deg(v_i)$ for a word of adjacent successive vertices; repetitions are allowed. The rational-submonoid hypergeometric enumeration conjecture (RSHEC) concerns functions with prescribed ordered fiber sizes. The condition on $f:[m]\to[n]$ is $|f^{-1}(i)|=d_i$ for $1\le i\le n$, where $m=\sum d_i$. There are $m!/\prod_i d_i!$ functions for a fixed degree word. A word can have many distinct vertex-walk realizations. If $D_j$ projects onto the vertices of degree $j$, their number for a specified word is
$$
\mathbf1^\top D_{d_1}A D_{d_2}\cdots A D_{d_n}\mathbf1.
$$
For length two this is the joint degree matrix with diagonal entries doubled, using the convention that each undirected edge is counted once in the joint degree matrix. On a $12$-regular graph on 25 vertices the only degree word of length $n\ge1$ is $(12,\ldots,12)$. It has $25\cdot12^{n-1}$ open-walk realizations and $(12n)!/(12!)^n$ associated functions. [Czabarka et al., *On realizations of a joint degree matrix*](https://arxiv.org/abs/1302.3548)

For an unordered edge $e=uv$, put $X_e=G-\{u,v\}$ and $H_e=G[N(u)\cap N(v)]$. Degrees read in $X_e$ are 10, 11, and 12, with multiplicities 5, 12, and 6. The degree-10 vertices induce $H_e$. Define
$$
S_j(G)=\sum_{e\in E(G)}\mathbf1^\top A(H_e)^{j-1}\mathbf1.
$$
Thus $S_j$ counts pairs of a deleted edge and a realization of the open constant degree word of length $j$ and mass $10j$. In McKay's file order the fifteen $S_4$ values are

3648, 3600, 2856, 2580, 2800, 2436, 2916, 2940, 2944, 2574, 2430, 2810, 2930, 2910, 2904.

All fifteen differ. The analogous totals for lengths 1, 2, and 3 give respectively one, seven, and seven different values. The multiset over edges of the length-three counts already distinguishes all fifteen. The program verifies $S_4$ by enumerating the $5^4$ four-tuples for each edge; it also computes it from the degrees in $H_e$.

For every finite simple graph,
$$
\operatorname{hom}(K_2\vee P_4,G)=2\sum_e\mathbf1^\top A(H_e)^3\mathbf1
=4\sum_e M_2(H_e),
$$
where $\vee$ is graph join and $M_2(H)=\sum_{xy\in E(H)}d_H(x)d_H(y)$ is the second Zagreb index. Choose the images of the distinguished $K_2$ in either order. The remaining four images form a walk in $H_e$. Fixing its oriented middle edge $xy$ leaves $d_H(x)d_H(y)$ choices. This identifies the six-vertex graph whose homomorphism count separates the whole family. It has treewidth three, since each consecutive pair of path vertices together with the distinguished edge gives a bag of size four and the graph contains $K_4$. The bounded-treewidth homomorphism theorem therefore also implies separation by three-dimensional Weisfeiler–Leman. [Gutman et al., *Beyond the Zagreb indices*](https://doi.org/10.1016/j.akcej.2018.05.002) · [Dell, Grohe and Rattan](https://arxiv.org/abs/1802.08876)

For any Latin square of order $q\ge3$, $H_e$ consists of $K_{q-2}$ and two other vertices, with no edges between the two parts. Those two vertices are adjacent exactly when $e$ belongs to an intercalate. For an edge in a row, they are the two cells that share one's column and the other's symbol. Exchange coordinates for the other edge types. An edge belongs to at most one intercalate and an intercalate has six edges. Hence, for $j\ge2$,
$$
S_j=|E(G)|(q-2)(q-3)^{j-1}+12I,
$$
where $I$ is the number of intercalates. For the two squares of order five the difference is 48 for every $j\ge2$.

## 4. Distinct degree words and the RSHEC

For each edge $e$ and each root $r\in V(X_e)$, let $L_{e,r}$ be the language of arrival degrees of walks in $X_e$ beginning and ending at $r$. Record one letter per step, including the final arrival at $r$. Include the empty word. This is a rational submonoid. Concatenation of rooted walks concatenates their arrival words. A finite automaton remembers the current vertex and guesses a next vertex of the prescribed degree. In the RSHEC each accepted word contributes once, regardless of the number of accepting walks.

Let $T(G)$ count the pairs $(e,r)$ for which $(10,12,10)\in L_{e,r}$. This is the existence of a triangle $r,s,t,r$ with $\deg_{X_e}(s)=10,\deg_{X_e}(t)=12,\deg_{X_e}(r)=10$. In McKay order the counts are

498, 450, 474, 648, 666, 576, 683, 699, 702, 636, 564, 674, 687, 675, 670.

They are pairwise distinct. For the cyclic Latin graph each edge admits three roots. For the other Latin graph 126 edges admit three roots and 24 admit five. Each such $(e,r)$ contributes $32!/(10!12!10!)$ functions with that ordered fiber word. Every pair $(e,r)$ has the same weight in the count. An equivalent orbit computation must weight each orbit by its size.

The entire ordinary RSHEC coefficient at $(m,n)=(32,3)$ also separates the family after summing over $e,r$. Specifically,
$$
R(G)=\sum_{e,r}E_{L_{e,r}}(32,3)=3792416540640\,(11A_G+12B_G).
$$
Here $A_G$ counts supported words of multiset $\{10,10,12\}$ across $(e,r)$ and $B_G$ those of multiset $\{10,11,11\}$. The same ordered word appearing on two triangles through the same root is counted only once. The two multinomial weights are in the ratio $11:12$, which gives the formula. The fifteen values of $R(G)/3792416540640$ are distinct; see the [census table](../../experiments/results/cospectral_degree_fibers/census.csv). They are 72,000 for $P$ and 73,056 for $L$. An independent subset-automaton enumeration agreed with triangle enumeration.

Closure at a specified root matters. In both Latin graphs, for every $e$, every word over $\{10,11,12\}$ occurs along some open walk in $X_e$. The code verifies this for words of arbitrary length by checking the reachable subsets of the finite state set. Thus the two Latin examples have identical unrooted open degree languages even after a single pair deletion, while their numbers of realizations and their rooted languages distinguish them. Rationality of the normalized generating function for each $L_{e,r}$ follows from its finite automaton. A finite hypergeometric representation is the further assertion addressed by the RSHEC. See F. Lengyel, *Finite hypergeometric representations of fiber enumeration arrays*, §2 (manuscript).

## 5. Prescribing every vertex multiplicity

A second interpretation fixes an enumeration $v_1,\ldots,v_{25}$ of the vertices and requires the function values to describe the walk: $v_{f(i)}\sim v_{f(i+1)}$. Its ordered fiber sizes are the vertex degrees. Let $N(G)$ count these open 300-letter words with each vertex occurring twelve times. Starting and ending vertices are unrestricted. Then
$$
N(P)\equiv4,\qquad N(L)\equiv11\pmod {13}.
$$
This calculation uses the original graphs. The displayed residues suffice to prove inequality. The complete integer values of $N$ have not been calculated here.

**Proof of the congruence.** Let $X=\operatorname{diag}(x_1,\ldots,x_{25})$. Put $Q(X)=\det(I-XA)$ and $P(X)=\det(I-X(A-J))$. The determinant lemma gives
$$
S(X)=P(X)/Q(X)=1+\mathbf1^\top(I-XA)^{-1}X\mathbf1.
$$
The nonconstant terms enumerate open walks by vertex occupation. Thus $N=[\prod x_i^{12}]S(X)$. Over $\mathbb F_{13}$ one can replace $S$ by $P Q^{12}$ for this coefficient, since $Q^{13}=Q(X^{13})$ has constant term one and each of its other terms has some exponent at least thirteen. Both determinants are multiaffine. Put $Y=\operatorname{diag}(y_i)$ and substitute $x_i=1/y_i$. Reversal in degree thirteen in each variable turns the desired coefficient into
$$
[y_1\cdots y_{25}]\det(Y-A)^{13}
 \left(1+\mathbf1^\top(Y-A)^{-1}\mathbf1\right).
$$
The spectrum gives $\det(-A)\equiv1\pmod {13}$. Thus the inverse has a power-series expansion at $Y=0$, and only the constant of $\det(Y-A)^{13}$ contributes. In the term of squarefree degree 25 in the inverse, each ordering of the variables gives a path through 25 different vertices. The two end factors are $1/12$, since $A^{-1}\mathbf1=\mathbf1/12$. Furthermore
$$
A^{-1}=(A+I)/6-J/12.
$$
For $i\ne j$ its entries are $\sigma_{ij}/12$, where $\sigma_{ij}=1$ on edges and $-1$ on nonedges. Expanding $(Y-A)^{-1}=-A^{-1}(I-YA^{-1})^{-1}$ gives
$$
N(G)\equiv-\sum_{\pi\in S_{25}}\prod_{i=1}^{24}\sigma_{\pi_i,\pi_{i+1}}\pmod {13}.
$$
Indeed $12^{26}=1$ in this field. To evaluate the sum, start $D(\{v\},v)=1$ and use $D(S,v)=\sum_{u\in S-\{v\}}\sigma_{uv}D(S-\{v\},u)$. Splitting the order after twelve vertices gives the exact signed sums $45\,196\,103\,909\,376\,000$ and $45\,922\,360\,900\,976\,640$. A separate full-set recurrence modulo 13 gave the same residues.

Replace every vertex by twelve independent labeled copies and replace every edge by all edges between the two sets of copies. Each occupation word lifts to exactly $(12!)^{25}$ ordered Hamiltonian paths. These two 300-vertex graphs remain cospectral, since their adjacency matrices are $A\otimes J_{12}$. Proposition 6.6 identifies the resulting path counts with full-boundary-rank orders after isolated-vertex insertion. By Wilson's theorem those counts are respectively **9 and 2 modulo 13**.

## 6. The unrestricted next order

Here is a connected adjacency-cospectral pair on 17 vertices with the same degree sequence. On the vertices $0,\ldots,9$ take the following two edge sets and in each case adjoin the path $0,10,11,12,13,14,15,16$.

| First tree | Second tree |
|---|---|
| 01, 02, 23, 34, 05, 56, 67, 68, 89 | 01, 02, 03, 34, 35, 56, 67, 78, 89 |

Both have five vertices of degree one, ten of degree two, one of degree three, and one of degree four. The matching counts for sizes zero through seven are $(1,16,101,323,557,508,222,36)$ in both cases, with zero larger matchings. For a tree these are the unsigned coefficients of the adjacency characteristic polynomial, by expansion of the determinant. In the second tree the vertices of degrees 4 and 3 are adjacent, and in the first their distance is two. The unmodified degree word $(4,3)$ therefore occurs in just the second tree. In fact the open-walk languages give ordinary RSHEC totals $E(7,2)=0$ and $70$, respectively, since the only possible words are $(3,4)$ and $(4,3)$. Counting open walks in which every vertex occurs its degree number of times gives $1680$ and $1728$. The program `trees17.py` checks these two larger counts by direct enumeration. The order 17 is minimal strictly above 16; many pairs occur at that order.

## Reproducing the counts

The [study guide](../experiments/cospectral_degree_fibers.md) gives commands to regenerate the census, the two tree counts, and the Hamiltonian and occupation counts. All positions are labeled and reversals are distinguished, except for the unoriented Hamiltonian cycle counts explicitly labeled in the program output.

The catalogue supplies the graphs, and the scripts supply the finite separation claims. Priority for the two specific separating statistics is undetermined.
