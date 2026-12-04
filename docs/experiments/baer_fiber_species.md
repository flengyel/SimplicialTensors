# Species on tensor fibers in three 2-primary examples

Two faces of a Lie bracket in the calculation for $\pi_{43}(S^{10})$ have the same 195 pairs of tensor factors at common cuts. Remembering the position of a cut within each factor distinguishes these faces. Counting triples at a common cut separates specific coordinates in the calculations for $\pi_{49}(S^{16})$ and $\pi_{48}(S^{15})$ from every higher tensor weight in the same degree and pair range. The sphere targets come from [Baer's unstable Adams calculations](https://arxiv.org/abs/2609.23984). The chains used here come from the [tensor-fiber filtration](sphere_fiber_filtration.md).

## What is counted at a cut

In simplicial degree $q$, a word of weight $w$ in the sphere model has $w$ factors. Factor $a$ has an increasing list $D_a$ of $r$ cuts in $\{1,\dots,q\}$. At cut $j$ the set of tensor labels present is $U_j=\{a:j\in D_a\}$. A normalized word meets every cut. The corresponding sphere homotopy group is $\pi_{q+1}(S^{r+1})$.

Three species on the finite set $U_j$ select an unordered pair, select an unordered triple, or partition the set into two nonempty blocks. For $m=|U_j|>0$, their counts are $\binom m2$, $\binom m3$, and the Stirling number $S(m,2)=2^{m-1}-1$. Write $\nu$ and $\tau$ for the sums of the first two counts over all cuts. A nonzero interior face merges adjacent disjoint fibers. Every pair or triple already present survives the merge, so both counts weakly increase. An ordered split of a fiber is a two-block partition with a choice of first block. Thus twice the Stirling sum already counts the normalized inverse faces of a word. It gives the splitting multiplicity before the signs and the shuffle coefficients enter.

## Which higher weights can contribute?

Each row concerns a particular word with a nonzero integral Bockstein coefficient. The last column is the largest $\tau$ attainable one weight higher at the same degree and with $\nu$ at most the value in the table.

| Sphere group | Weight | Shuffle indices | $\nu$ | $\tau$ | Normalized inverse faces | Bockstein coefficient | Maximum $\tau$ one weight higher |
|---|---:|---|---:|---:|---:|---:|---:|
| $\pi_{49}(S^{16})$ | 8 | $(11,8)$ | 129 | 76 | 296 | $-1$ | 46 |
| $\pi_{48}(S^{15})$ | 16 | $(14,17,1,2)$ | 507 | 748 | 3,258 | $+1$ | 624 |

For example, a weight-nine word in the first row has 135 incidences among 48 occupied cuts. Put $\delta(m)=(m-2)(m-3)/2$. Summing over the 48 occupancies gives $\nu=126+\sum\delta(m)$ and $\tau=39+\frac13\sum(m+2)\delta(m)$. At $\nu\le129$ every occupancy is at most five and $\sum\delta(m)\le3$. Hence $\tau\le46$. The maximum occurs with eleven fibers of size two, thirty-six of size three, and one of size five. For the second row the maximizing sizes at weight 17 are six fours, thirty-eight fives, one six, one seven, and one eleven. The program enumerates the possible occupancy multiplicities and realizes each maximizing profile by assigning its incidences cyclically to distinct tensor labels within each cut. Weight ten in the first row requires at least 162 pairs, and weight eighteen in the second requires at least 555. The minimum increases thereafter.

Consequently $\tau\ge47$ in the first pair quotient and $\tau\ge625$ in the second give subcomplexes containing the respective words and excluding every heavier word **in the indicated degree**. An incoming boundary still has to be tested in the degree above. The first row gives one coordinate of the representative surviving the [first ordinary lower central series differential](baer_integral_lambda.md). Transposing cuts 35 and 42 gives another coordinate. The candidate takes values $(-1,1)$ there, and two integral Lie boundaries restrict to $(1,0)$ and $(0,1)$. Every linear functional on just those coordinates that vanishes on boundaries therefore vanishes on the candidate. The second row tests a weight-sixteen shuffle whose survival is unresolved by this calculation.

## Distinguishing the two faces on the 10-sphere

At weight sixteen the [comparison bracket](baer_double_cut_probe.md) has exactly two nonzero faces after discarding terms with $\nu\ge196$. Each contains 32,768 distinct ordered words. The cut permutation $(28\;32)(29\;37)$ identifies the signed $d_{28}$ with the negative of the signed $d_{37}$ while fixing every tensor label. Any invariant of the unordered family of uncolored fibers consequently takes the same values on corresponding words.

Give label $a$ at cut $j$ the color $1+\#\{i\in D_a:i<j\}$. It records whether $j$ is the first, second, or later cut of that factor. Let $M$ count the pairs at a common cut with different colors. When adjacent disjoint fibers merge, each factor keeps the order of its cuts. Every old mixed pair survives. Inserting an empty cut leaves $M$ unchanged.

Every word in $d_{28}$ has $M=0$. In $d_{37}$ four pairs of colors $(1,1)$ become four pairs of colors $(5,9)$, giving $M=4$. The quotient retaining $\nu<196$ and $M=0$ therefore exhibits the whole $d_{28}$ polynomial as the boundary of the comparison bracket. This settles the two-face ambiguity for that bracket. Filling the entire Bockstein is a separate question. The earlier [bound for the actual sphere double](baer_higher_coefficients.md) already puts its detection at much higher weight.

## Counting structures with automorphisms

For a groupoid $G$ with finitely many isomorphism classes and finite automorphism groups, its cardinality is $|G|=\sum_{[x]}1/|\mathrm{Aut}(x)|$. The groupoid $\mathrm{Fun}(BC_2,G)$ counts objects equipped with an automorphism whose square is the identity, including the identity itself. Here $BC_2$ is the one-object groupoid of the cyclic group of order two. Both cardinalities serve as filtration indices. All boundary calculations retain their ordinary integral or mod-two coefficients. [Zehr on stuff types and groupoid cardinality](https://arxiv.org/abs/2502.03585)

At each cut, mark a pair of labels and assign each a color from a palette of three, allowing the same color only if the labels have equal cut ordinals. Permutations of the palette are the morphisms over a fixed label set. A bijection preserving cut ordinals transports both the marked pair and its assignments. Forgetting the marks and assignments gives a stuff type over finite sets labeled by cut ordinal. If the ordinals differ, there is one isomorphism class over the marked pair, with trivial stabilizer. If they agree, there is also a monochrome class with stabilizer $C_2$. Summing over the cuts, write $E=\nu-M$ for the number of equal-ordinal pairs. The resulting groupoid has cardinality $3E/2+M$, and its $BC_2$ probe has cardinality $2E+M$. The two numbers together recover $E$ and $M$.

For a small example, abbreviate a factor with cuts $1,2$ by $12$. The words $(12,13,23,34)$ and $(13,14,23,24)$ both give cardinality six. Their probe values are seven and eight. For the Baer faces the two evaluations $(|G|,|\mathrm{Fun}(BC_2,G)|)$ are $(585/2,390)$ and $(581/2,386)$. Here the mixed-pair count alone makes the distinction.

A second experiment records intersections across cuts. Choose three factor labels and color them, up to permutation of the three colors. Labels with at least $h$ cuts in common must receive different colors. Varying $h$ partitions the 296 inverse faces of the 16-sphere word into eight classes. The two contributing shuffle terms have identical profiles. Adding the $BC_2$ probe gives no further subdivision there. In a control, two words with 16 labels and 64 two-element fibers have the same ordinary cardinality 1,744 at $h=1$, while the probes give 1,822 and 1,808. Thus the probe can distinguish words even with their entire fiber-size histogram and ordinary cardinality fixed.

## Checks against Hopf cycles

In the normalized Lie complex over $\mathbb F_2$, adjoining a cycle to the incoming boundary matrix increases its rank by one precisely when the cycle represents a nonzero homology class. The table uses the leading Lie cycles of $\eta_3\in\pi_4(S^3)$ and $\eta_3\circ\eta_4\in\pi_5(S^3)$.

| Leading cycle | Full matrix, rows × columns | Rank before and after adjoining the cycle | Matrix retaining $M=0$ | Rank before and after |
|---|---:|---:|---:|---:|
| $\eta_3$ | 3 × 3 | 2 → 3 | 2 × 3 | 1 → 2 |
| $\eta_3\circ\eta_4$ | 243 × 1,080 | 224 → 225 | 78 × 396 | 71 → 72 |

Both cycles remain detectable after the mixed-pair quotient. Cutting below the pair count of either representative removes its entire support and leaves the incoming rank unchanged.

Run from the repository root.

~~~sh
PYTHONPATH=src python3 experiments/baer_species_coordinates.py
PYTHONPATH=src python3 experiments/baer_ordinal_fibers.py
PYTHONPATH=src python3 experiments/baer_fiber_controls.py
PYTHONPATH=src python3 experiments/baer_stuff_types.py
~~~
