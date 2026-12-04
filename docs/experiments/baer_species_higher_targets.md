# The first nonzero tensor coefficients in three 2-primary Bocksteins

The integral Lie calculations for three of [Baer's unstable sphere groups](https://arxiv.org/abs/2609.23984) give candidate representatives at tensor weights 128 and 256. In each case one can count every nonzero coefficient at the lowest possible pair count. For weight 256 this is a 1,272-digit integer. Each coefficient is $+1$ or $-1$. The count describes a specified chain. Changing its representative by a boundary can change its support.

Use the [consecutive complementary shuffles and integral orientations](baer_higher_coefficients.md). A normalized tensor word of weight $w$ and degree $q$ consists of $w$ labeled factors, each with $r$ cuts in $\{1,\ldots,q\}$, and every cut occurs. If cut $j$ occurs in $m_j$ factors, let $\nu=\sum_j\binom{m_j}{2}$ and $\tau=\sum_j\binom{m_j}{3}$. The group under consideration is $\pi_{q+1}(S^{r+1})_{(2)}$. The subgroup column specifies the target of the earlier sphere calculation, with $H$ denoting that group.

## An exact tensor count

The shuffle lift in each row has the least pair count among the even-ending sequences in the [indicated summand](baer_higher_coefficients.md#integral-bounds). Let $b_s=\binom{2s}{s}$. The support column counts ordered tensor words of the integral Bockstein at its lowest pair count.

| Target | Subgroup | Weight | Shuffle indices | Lowest $\nu$ | Support at that count |
|---|---|---:|---|---:|---:|
| $\pi_{43}(S^{10})$ | $2H$ | 128 | $(18,2,1,1,1,2)$ | 17,259 | $b_9^{64}b_{18}^{32}b_2^{17}b_1^{14}/3$ |
| $\pi_{44}(S^{10})$ | $4H$ | 256 | $(18,2,1,1,1,1,2)$ | 70,187 | $b_9^{128}b_{18}^{64}b_2^{33}b_1^{30}/3$ |
| $\pi_{44}(S^{11})$ | $4H$ | 128 | $(10,18,1,1,1,1,2)$ | 21,547 | $b_{10}^{64}b_{18}^{32}b_2 b_1^{30}/3$ |

To see the factor $1/3$, form the ordered binary tree of the lift. A node with $2s$ tail cuts chooses $s$ for the left child and assigns the rest to the right. Both children inherit its common prefix. The children uniquely recover their parent and its split, so the number $N$ of distinct lift words is the product of $b_s$ over the nodes. All coefficients in the lift are units. The occupancy of a cut is independent of these choices. While a cut is in the common prefix, both children receive it. At each later split just one child receives it in each branch containing it. The prefix lengths decrease down a branch. In these three trees the last four cuts are singletons, and every earlier cut has occupancy at least four.

A nonzero face of a normalized word merges two adjacent disjoint fibers of sizes $a,b>0$ and adds $ab$ pairs. The first possible increase is one, from merging two adjacent singleton cuts. Each resulting word has a unique doubleton fiber and hence exactly two possible lift parents. They differ by transposing the two cuts at that position. For the integral Bockstein, add the two signed coefficients and divide by two.

Consider the first node, starting at the root, that puts the two adjacent cuts in separate children. All other shuffle signs agree after transposition. At earlier nodes the cuts travel together. At later nodes each branch contains at most one, and transposing adjacent cut labels preserves the ordering within that branch. At the separating node one inversion changes parity. If the least tail cut stays on the same side, the two signs cancel. If the two cuts are the least two tail cuts, the ordered-bracket convention also exchanges the two halves. Exchanging halves contributes the bracket sign $-1$ and the shuffle sign $(-1)^{s^2}$. Including the changed inversion, the two coefficients agree precisely when $s$ is even.

At the root, $s=2$. Four of its six splits place the first two of the four singleton cuts on different sides. Their merged face therefore has Bockstein coefficient $\pm1$. If the cuts first separate farther down the tree, the node contains at most two of the four singleton cuts. For $s=1$ the two coefficients cancel. For $s\ge2$ some tail cut is smaller than the two cuts being transposed, so the coefficients again cancel. Thus $4N/6$ parents each contribute one face, and two parents give each nonzero coefficient. The support has size $N/3$.

Direct signed expansion gives support sizes 8, 128 and 10,368 for $r=2$ and the index sequences $(1,2)$, $(1,1,2)$ and $(2,1,2)$ respectively. All surviving coefficients are units.

## One coordinate and its incoming boundary

Choose the coordinate obtained by merging the first two singleton cuts across the root split, then taking consecutive halves at earlier shuffle stages. A normalized tensor with fiber sizes $m_j$ has $\sum_j(2^{m_j}-2)$ normalized inverse faces. Only the two ordered partitions of the unique doubleton can be in the lift. The comparison chain is the balanced iterated Lie bracket on the ordered factors of the first such parent, with that split ordered as in the program.

| Weight and sphere | All normalized inverse faces of the coordinate | Candidates at the lift pair count | Bockstein coefficient | Comparison boundary coefficient |
|---|---:|---:|---:|---:|
| 128, $S^{10}$ | 146,029,084,868 | 2 | $-1$ | $+1$ |
| 256, $S^{10}$ | 627,189,298,519,009,722,562 | 2 | $+1$ | $-1$ |
| 128, $S^{11}$ | 36,893,488,297,743,024,322 | 2 | $+1$ | $-1$ |

The comparison uses the same two parents. Every word in a bracket on fixed factors permutes those factors and thus has the same pair count. To evaluate the bracket at one ordered word, split the word into its two halves at each internal node and subtract the two products of coefficients prescribed by the commutator. This computes a coordinate of a genuine integral boundary. A unit at that coordinate precludes detection of homology by its coefficient alone.

## Equal pair and triple counts at the next weight

At [lower weights](baer_fiber_species.md) the triple count excluded every heavier word under the pair cutoff in two examples. For all three coordinates above, a normalized word of weight $w+1$ has exactly the same pair and triple counts. Each row replaces the indicated occupancies in the weight-$w$ word. The other occupancies stay fixed.

| Weight and sphere | Removed sizes | Replacement sizes | Common $(\nu,\tau)$ |
|---|---|---|---|
| 128, $S^{10}$ | $1,1,2,4,16,16,16$ | $3,6,8,8,8,11,21$ | $(17259,170380)$ |
| 256, $S^{10}$ | $1,1,2,8,16,32,32$ | $3,5,6,12,12,27,36$ | $(70187,1432076)$ |
| 128, $S^{11}$ | $1,1,16,32,32,32$ | $3,15,18,19,30,39$ | $(21547,257548)$ |

The substitutions preserve the number of occupied cuts and add $r$ incidences. Assign the new incidences cyclically to the $w+1$ tensor labels, proceeding in cut order. Every cut has size at most $w+1$, so each label occurs at most once per cut. There are $r(w+1)$ incidences, giving precisely $r$ cuts per label. This realizes the collisions by tensor words. Thus the pair and triple counts cannot isolate these coordinates from the next weight. Determining the image of a sphere class still requires control of the incoming boundaries and the higher-weight terms of a group representative.

## What Gaussian counts distinguish

For a cut with label set $U$, give the vector space $\mathbb F_t^U$ its basis indexed by $U$, where $t$ is a prime power. If $m=|U|\ge2$, the number of two-dimensional subspaces is the Gaussian binomial

$$
g_m(t)=\frac{(t^m-1)(t^{m-1}-1)}{(t^2-1)(t-1)}.
$$

Set $g_0(t)=g_1(t)=0$ and sum over the cuts to obtain $G_t(W)=\sum_j g_{m_j}(t)$. A face that merges disjoint nonempty fibers preserves each plane from either fiber. The span of a basis vector from each is an additional plane. Thus $G_t$ increases under every surviving interior face, and a degeneracy preserves it. The field serves to count subspaces; the Bockstein calculation above still uses integers.

The following differences subtract the count at weight $w$ from the count for its specified replacement at weight $w+1$.

| Weight and sphere | Four-element subsets | Two-planes over $\mathbb F_2$ |
|---|---:|---:|
| 128, $S^{10}$ | 1,079 | 730,860,048,964 |
| 256, $S^{10}$ | 3,655 | 780,915,168,155,947,168,684 |
| 128, $S^{11}$ | 8,257 | 50,362,877,931,944,551,967,410 |

At $t=3,5,7$ all three Gaussian differences are positive and congruent to $2$ modulo $t$. Indeed $g_m(t)\equiv1\pmod t$ for $m\ge2$, and each replacement removes two singleton cuts. Counting individual labels at every cut already gives $\sum_j m_j=rw$ and recovers the weight. Gaussian counts can recover more.

**Proposition.** At fixed normalized degree $d$, the single integer $G_t(W)$ determines the multiplicity of every fiber size if $t^2\ge d$.

For $m\ge3$ one has $g_m(t)/g_{m-1}(t)=(t^m-1)/(t^{m-2}-1)>t^2$. At the largest size whose multiplicities differ, one extra fiber contributes more than $d$ smaller fibers can contribute. Since $g_2(t)=1$, the multiplicities at every size at least two are determined. The remaining cuts are singletons. In particular $t=7$ recovers the three full histograms in the table.

For the weight-256 coordinate, each of its two contributing parents splits a two-element fiber into singletons. The Gaussian count of each parent is therefore exactly one below the count of the coordinate at every $t$. Any upper cutoff retaining the coordinate also retains these parents, and the computed incoming boundary still has coefficient $-1$ there.

The single-coordinate obstruction applies to other species as well. Suppose a statistic is invariant under permuting the tensor factors and never decreases under a nonzero face. An upper cutoff retaining the chosen word retains its parent. Every term of the comparison bracket is a permutation of that parent's factors, so the whole bracket survives. Its boundary coefficient on the chosen word remains a unit. A test using several coordinates can escape this obstruction. For the [first odd-primary sphere class](odd_prime_cut_species.md), a signed sum of evaluations on two types of cut pairs cancels on every incoming boundary modulo the prime.

Run the [calculation](../../experiments/baer_species_higher_targets.py) from the repository root.

~~~sh
PYTHONPATH=src python3 experiments/baer_species_higher_targets.py
~~~
