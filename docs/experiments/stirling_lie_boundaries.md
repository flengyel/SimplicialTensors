# A five-term representative for the quartic sphere calculation

The [order-two image in the quartic quotient](cut_pair_lie_benchmark.md) of a class in $\pi_6(S^3)$ has an integral cycle representative with five signed terms. The earlier representative has 42. The two cycles differ by an explicit integral boundary in the full normalized Lie complex.

## Two Stirling counts on the same four factors

Let $A$ be the reduced free simplicial abelian group on $S^2$, and put $C=N L^4 A$. Each letter in a basis bracket of $C$ uses two cuts. Form a graph $G$ on its four letter positions, joining two positions if their letters share a cut. Thus each cut contributes a clique on the factors that use it. The graph records when the same factor occurs at several cuts.

Write $P(G)$ for the number of partitions of the four positions into two nonempty independent sets. Write $C(G)$ for the number of permutations of the four positions with two cycles, each supported on an independent set. For every partition counted by $P(G)$, with blocks $B_1,B_2$, its contribution to $C(G)$ is $(|B_1|-1)!(|B_2|-1)!$. For the edgeless graph these are the usual second-kind and unsigned first-kind Stirling numbers at $(4,2)$. Here the same exclusion rule applies to both.

A nonzero internal face merges cuts, so it preserves every edge and can add edges. The number of admissible structures can only decrease. Permuting the positions in a Lie expansion leaves both counts invariant. Thus the words with score below a chosen threshold span a subcomplex. We project onto the quotient and also impose the earlier pair cutoff $\nu=\sum_j\binom{|U_j|}{2}$, where $U_j$ is the set of factors using cut $j$.

The table gives the rank of the projected incoming boundary over $\mathbb F_2$ before and after adjoining the indicated chain. A rank increase detects its class. The nonzero entries are counted over $\mathbb Z$.

| Incoming boundary and target | Conditions retained | Rows × columns | Nonzeros | Rank before → after |
|---|---|---:|---:|---:|
| $C_7\to C_6$, lift $y$ modulo 2 | $\nu\le2,\ P\ge2$ | 1,755 × 1,890 | 7,194 | 1,239 → 1,240 |
| | $\nu\le2,\ C(G)\ge3$ | 1,215 × 1,890 | 4,962 | 1,121 → 1,121 |
| | $\nu\le2,\ P\ge4$ or $C(G)\ge6$ | 135 × 1,890 | 480 | 135 → 135 |
| $C_6\to C_5$, integral cycle $z$ modulo 2 | $\nu\le3$ | 510 × 2,115 | 3,088 | 486 → 487 |
| | $\nu\le3,\ P\ge2$ or $C(G)\ge2$ | 90 × 1,755 | 496 | 84 → 85 |

In degree six, two disjoint edges have scores $(P,C(G))=(2,2)$. Two incident edges and an isolated vertex have scores $(2,3)$ because one proper bipartition has a three-element block, with two cyclic orders. A single edge has scores $(4,6)$. Thus raising the first-kind threshold to three discards precisely the 540 rows with two disjoint edges among the 1,755 rows. The mod-two class ceases to be detected. In degree five the two thresholds in the last row agree: three independent letters would require six distinct cuts, so every proper bipartition is into two pairs.

## Returning to the full integral complex

The older six-chain $y$ satisfies $\partial y=2z$. Its class modulo two can be represented entirely on words with two disjoint edges. To find a representative, restrict the incoming boundary modulo two to the rows outside this graph shape and solve for a correction there. In the full degree-seven Lyndon basis, one correcting chain $a$ has coefficient $+1$ at each of the indices

~~~
60 61 62 90 91 92 120 121 122 150 151 152 180 210 240
~~~

The odd coordinates of $y+\partial a$ give 20 degree-six brackets. Choosing signs on these coordinates changes the integral lift by even coefficients. One sign choice, recorded in the script, gives $y'$ with

$$
z'=\tfrac12\partial y'=-e_{234}-e_{479}+e_{483}+e_{511}-e_{745}.
$$

Here $e_i$ is the bracket of index $i$ in the full zero-based degree-five Lyndon basis. Write $ab$ for the letter $x_{ab}$. Each row below denotes the standard Lyndon bracket of the indicated word.

| Index | Coefficient in $z'$ | Cut word |
|---:|---:|---|
| 234 | $-1$ | $12,34,12,35$ |
| 479 | $-1$ | $13,23,14,25$ |
| 483 | $+1$ | $13,23,15,24$ |
| 511 | $+1$ | $13,24,13,25$ |
| 745 | $-1$ | $14,23,15,23$ |

The check constructs $b=(y'-y-\partial a)/2$ over the integers, verifies $z'-z=\partial b$ and $\partial z'=0$, and pairs $z'$ with the earlier parity detector. Its value is $-1$ at index 234 and zero at the other three indices. The five terms therefore represent the same nonzero class. The Stirling counts isolate a support for the mod-two lift, and the signed boundary calculation gives the reduction from 42 terms to five. Minimal support in the homology class remains open.

Run the check from the repository root.

~~~sh
PYTHONPATH=src python3 experiments/stirling_lie_boundaries.py
~~~
