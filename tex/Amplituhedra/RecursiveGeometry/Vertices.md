# Which real region does a residue flag determine?

Fix a positive real $8\times6$ matrix $Z$ with rows $z_i$. Start with the amplituhedron in [Theorem 1.1](RecursiveGeometry.pdf) and take successive boundary components in the sense of that theorem. A flag is a sequence of these choices. We count the resulting pairs $(X,D)$ of a complex variety and its closed real positive part, forgetting orientation. For each pair put

$$
P_{ij}=\langle z_i,z_j\rangle,\qquad
V(D)=\{\{i,j\}: 1\le i<j\le 8,\ P_{ij}\in D\}.
$$

**Proposition.** For every such $Z$, the set $V(D)$ determines the pair among all pairs reached by flags, including the initial pair. Every one of these 28 membership tests is necessary if the same subset of tests must distinguish all pairs. The proper pairs number 2,852 on 2,636 complex varieties.

| Dimension | Signed sums up to reversal | Pairs | Varieties |
|---:|---:|---:|---:|
| 7 | 20 | 20 | 20 |
| 6 | 154 | 152 | 152 |
| 5 | 460 | 456 | 392 |
| 4 | 806 | 800 | 648 |
| 3 | 760 | 760 | 760 |
| 2 | 468 | 468 | 468 |
| 1 | 168 | 168 | 168 |
| 0 | 28 | 28 | 28 |

The varieties carrying several positive parts are exactly the eight loci of planes meeting $\langle z_i,z_{i+1}\rangle$ and the eight loci of planes containing $z_i$, with cyclic indices. Each of the former carries nine positive parts and each of the latter twenty.

## Proof

**The inverse image of a test plane.** Write $e_i$ for the standard basis of $\mathbb R^8$. The only nonnegative plane mapping to $P_{ij}$ is $\langle e_i,e_j\rangle$. Indeed, if $WZ=P_{ij}$, take $w\in W$ with $wZ=z_i$. Every vector of $W$ has at most one sign change after zeros are removed. To see this, represent $W$ by a two-row matrix with nonnegative ordered minors. Its nonzero columns have weakly increasing arguments in a closed semicircle starting with the first nonzero column. This follows by comparing each pair of columns, using rank two to exclude a return from the opposite end of the semicircle to its beginning. Applying a linear functional gives the sign bound.

Thus $w-e_i$ has at most three changes. Every nonzero vector in the left kernel of $Z$ has at least six. Indeed the complementary minor formula gives a positive two-plane on multiplying alternate coordinates of that kernel by $-1$. Each nonzero vector of this positive plane has at most one sign change and at most one zero. If it has a zero, the signs on opposite sides of the zero are opposite, by strict positivity of the two-row minors. Undoing the alternating signs therefore gives at least six changes also in this case. Hence $w=e_i$ and likewise $e_j\in W$.

For a source cell $C$, the plane $\langle e_i,e_j\rangle$ lies in its closure exactly when $i,j$ belong to distinct supported blocks. A minor vanishing on the cell vanishes on its closure. Conversely, retain the two independent columns and scale all others to zero by a positive parameter tending to zero. Consequently the union of the supported pairs in the summands of Section 3 gives exactly $V(D)$. Testing membership in the complex variety alone would lose this information.

**Equality of positive parts.** The finite step uses [vertices.py](vertices.py) after the checks in Section 6. It retains all signed sums up to reversal. It groups them by their sets of supported pairs across all dimensions. Including the initial sum, 2,841 groups have one member and twelve have two members. For every two-member group the program verifies the following statements.

1. Both sums have the single incidence condition of Section 4 with the same set $F$.
2. Every summand uses the same cyclic gap in both sums. Each uses five rays.
3. The two unions of ray indices in that gap agree.

These statements suffice. The base orthant is the same. Over every point of it, Section 4 identifies each fiber in the line chart with the hull of the indicated rays restricted to that chart. A single summand with five rays gives the simplex itself by the same coordinate calculation. Hence the two sets agree there. Taking closures gives equal positive parts, since the chart over the open orthant contains the dense union of open cell images. The complex varieties already agree by the first test. Distinct sets of supported pairs give distinct closed real sets by the inverse image argument. Counting the groups and their incident varieties gives the table and the multiplicities above.

**Necessity.** The calculation checks that every singleton occurs and that for each pair $p$ there is a one-dimensional region with set $\{p,q\}$ for some $q\ne p$. Omitting the test at $p$ identifies that region with the point having set $\{q\}$. This proves the assertion for fixed subsets of the 28 specified tests. It gives no lower bound for arbitrary encodings.

## Inclusion and successive residues

The program also checks that the immediate boundary components have the same sets of vertices for either representative of a repeated group, and that the union of the component sets is the parent set in every positive dimension. Thus $V(D)$ is precisely the set of points reached by continuing the flag to dimension zero, with each point identified by its pair of labels.

Strict inclusion of vertex sets does not characterize descent along a flag. Write $B_F$ for the locus of planes meeting $\langle z_i:i\in F\rangle$ and abbreviate a set of labels by its digits. The two flags

$$
\begin{aligned}
B_{1238}&\supset B_{128}\supset B_{18}\supset B_1,\\
B_{1678}&\supset B_{178}\supset B_{17}\supset B_1
\end{aligned}
$$

give respectively $\{\{1,j\}:2\le j\le8\}$ and $\{\{1,j\}:2\le j\le7\}$. Both regions have dimension four. A proper descent decreases dimension. In the whole calculation there are 5,672 ordered pairs of regions with strict inclusion of vertex sets and no such descent. This count compares inclusion with the transitive closure of the immediate boundary relation.

Run the commands in [README.md](README.md) to reproduce [vertices.txt](vertices.txt). The script uses zero-based labels internally. The two displayed flags use the manuscript's one-based labels.
