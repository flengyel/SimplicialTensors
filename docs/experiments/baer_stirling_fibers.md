# Two cycles or two blocks on a tensor fiber

Consider a normalized tensor word with $w$ factors, $r$ cuts in each factor, and $d$ occupied cut positions. If $m_j$ factors use position $j$, then $m_j>0$ and $\sum_jm_j=rw$. The [three Baer coordinates](baer_species_higher_targets.md) each have a word of the next higher weight with the same pair and triple counts. To distinguish them, consider two species on the set of labels at each cut.

* A permutation with two cycles has unsigned first-kind Stirling count $a_m=\left[{m\atop 2}\right]$.
* A partition into two nonempty blocks has second-kind Stirling count $b_m=\left\{{m\atop 2}\right\}=2^{m-1}-1$ for $m\ge1$.

Forgetting the cyclic orders sends the first structure to the second. A partition into blocks of sizes $s$ and $m-s$ has $(s-1)!(m-s-1)!$ preimages. Thus a split into singletons contributes equally to the two counts, while large blocks receive different weights. Write $A=\sum_ja_{m_j}$ and $B=\sum_jb_{m_j}$, and let $P=\sum_j\binom{m_j}{2}$ count pairs at common cuts.

## What the first-kind count determines

For each of the three coordinates, exactly two fiber-size histograms in degree $d$ give its value of $A$. They differ only by the replacement $(1,1,2,4)\longleftrightarrow(3,3,3,3)$. Indeed $a_1=0$, $a_2=1$, $a_3=3$, and $a_4=11$. The replacement adds four incidences. In these examples $r$ is 9 or 10, so exactly the original histogram has an incidence sum divisible by $r$. Its first-kind count therefore determines its entire histogram among tensor words in that degree, at every weight.

Here is an exhaustive way to check the assertion. Compute the increasing sequence $a_m$ from $a_1=0$ and $a_{m+1}=ma_m+(m-1)!$. Start with the largest $m$ for which $a_m\le A$. If there are $n$ fibers to assign and score $R$ still to allocate, the multiplicity $h$ of size $m\ge2$ must satisfy
$$
0\le h\le n,\qquad h a_m\le R\le h a_m+(n-h)a_{m-1}.
$$
For every such integer $h$, continue with $m-1$, $n-h$, and $R-ha_m$. At size one accept precisely when the remaining score is zero. This enumerates each histogram once and uses no pair bound. The [experiment](../../experiments/baer_stirling_fibers.py) gives the two histograms in each case and checks both Stirling sequences independently with SymPy.

## Where the second-kind count coincides

The following replacements in the same three original histograms preserve $B$ and add one tensor factor. The last column gives the new pair count beside the original one.

| Sphere and original weight | Sizes removed | Sizes inserted | Original and new $P$ |
|---|---|---|---:|
| $S^{10}$, 128 | $1,1,2,16,16,32,32$ | $3,14,14,15,15,15,33$ | $17,259$ and $17,054$ |
| $S^{10}$, 256 | $1,1,2,16,32,64,64$ | $3,15,15,30,30,31,65$ | $70,187$ and $69,166$ |
| $S^{11}$, 128 | $1,1,2,16,32,32,64,64$ | $3,15,15,31,31,31,31,65$ | $21,547$ and $20,555$ |

Equality of $B$ follows by summing the powers $2^{m-1}$ on either side. To realize each new histogram, distribute the incidences successively around a cycle on $w+1$ factor labels. No fiber has more than $w+1$ elements, so it meets distinct labels. The incidence sum is $r(w+1)$, giving each label exactly $r$ distinct cuts. Thus higher-weight words with the same second-kind count occur even under the original pair cutoff.

At weight 256, a known integral Lie boundary has coefficient $-1$ where the Bockstein has coefficient $+1$. The two contributing parents replace the unique double fiber by two singletons. For both species this decreases the score by exactly one. Both counts are nondecreasing on a nonzero face: each sequence, extended by zero at $m=0$, has nondecreasing first differences and hence is superadditive under merging two disjoint fibers. Every term of the comparison bracket permutes the same factors. An upper cutoff for either score retaining the chosen coordinate therefore retains this boundary there. Detecting the homology class requires a relation among coefficients. [Boundary calculation](baer_species_higher_targets.md#one-coordinate-and-its-incoming-boundary)

## Varying the number of blocks or cycles

On all three targets, counting partitions into **three** blocks distinguishes the displayed higher-weight word from the original. Counting permutations with three cycles also distinguishes the two histograms left by $A$: a size-four fiber allows six such permutations, while four size-three fibers allow four in total.

There is an exact limit to what varying this parameter can recover. If $h_m$ is the number of size-$m$ fibers and $M$ the largest size, then the totals $B_k=\sum_{m=k}^M h_m S(m,k)$ for $1\le k\le M$ determine every $h_m$. Start with $h_M=B_M$ and subtract its contributions before descending to $M-1$. The same inversion works with the unsigned first-kind numbers, since both triangles have diagonal entries one. Thus either complete sequence records the same multiset of sizes. It cannot record which factors occur together at different cuts. Both incoming parents are obtained by splitting the target’s double fiber into two singletons. For every $k\ge3$, this changes neither Stirling score. The [quartic computation](stirling_lie_boundaries.md) instead keeps track of which factors share a cut.

Run the calculation from the repository root.

~~~sh
PYTHONPATH=src python3 experiments/baer_stirling_fibers.py
~~~
