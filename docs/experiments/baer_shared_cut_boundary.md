# Can two marked tensor factors detect the weight-256 Bockstein?

Take the integral shuffle lift $y$ in degree 44 on nine-cut letters, with indices $(18,2,1,1,1,1,2)$. Write $z=\partial y/2$. This is the weight-256 Lie cycle studied in connection with $4\pi_{44}(S^{10})_{(2)}$. To detect its mod-two homology class, a linear functional on degree 43 must vanish on every incoming Lie boundary and take the value one on $z$. [Construction and integral coefficients](baer_species_higher_targets.md)

## Keeping the positions of the common cuts

Join two tensor slots by an edge when they share a cut. Aguiar and Mahajan’s graph invariant sums over partitions of the vertices into independent sets. It sees which slots meet, while the boundary also depends on *where* they meet. The test here retains the positions of the cuts witnessed by one edge. [Aguiar and Mahajan, §13.2.2, formula (13.13)](https://pi.math.cornell.edu/~maguiar/a.pdf#page=503)

Number the tensor slots from 1 to 256. For a basis word $W=(D_1,\ldots,D_{256})$, let $J(W)=D_{64}\cap D_{192}$. At the previously selected coordinate, the two contributing parents have the same $J$, namely $\{28,29,30,31,32,33,34,37\}$. Their common face adds cut 41. This allows a function of $J$ to distinguish this face from these parents. The boundary test asks what happens after summing coefficients over *all* words with that value of $J$.

Every such sum vanishes on $z$. Interchange slots 1 and 2. They form the two entries of an innermost commutator in $y$, so their interchange sends $y$ to $-y$. The faces act on individual letters and commute with this interchange. Thus the coefficients of $z$ on the two interchanged words are negatives, and a word fixed by the interchange has integral coefficient zero. The marked slots retain both of their cut lists. For the selected word the calculation gives $+1$ and $-1$ on its partner. The argument works even if the function reads the two marked lists in order. More generally, invariance under any one of the 128 innermost swaps suffices for this cancellation.

For the particular positions 64 and 192, one can also answer the boundary half of the test directly. **Every symmetric function of these two letters, summed against tensor coefficients modulo two, vanishes on the ordinary weight-256 free Lie algebra itself.** Thus it vanishes on every incoming Lie boundary.

To see this, let $V$ have the cut letters as basis over $\mathbb F_2$. Extend the symmetric lookup on the two marked letters bilinearly. In all other slots apply the linear form $\epsilon$ that sends each basis letter to one. Choose a basis letter $a$ and decompose $V=\mathbb F_2 a\oplus\ker\epsilon$. Expand a bracket multilinearly in this decomposition. With three or more kernel entries the evaluation vanishes, since at least one is in an unmarked slot. A bracket with only $a$'s and weight greater than one vanishes.

With one kernel entry $u$, the only bracket up to sign is $(\mathrm{ad}\,a)^{255}u$, where $(\mathrm{ad}\,a)v=[a,v]$. The coefficients at the two marked positions are $\binom{255}{63}$ and $\binom{255}{191}$. Both are odd and the lookup is symmetric, so they cancel.

With two kernel entries $u,v$, Jacobi's identity reduces the calculation to brackets of $(\mathrm{ad}\,a)^i u$ with $(\mathrm{ad}\,a)^{254-i}v$. Indeed, at the first bracket where $u$ and $v$ meet, each child contains just one kernel entry. Any further bracketing with $a$ distributes over those two children. In the forward product the parity of the coefficient placing $u$ at 64 and $v$ at 192 is the parity of

$$
\binom{i}{63}\binom{254-i}{64}.
$$

The binomial factors choose the 63 copies of $a$ preceding $u$ and the 64 following $v$ within their respective factors. The first factor is odd only for $i=63,127,191$. Among these, the second is odd only at $127$. Reversing the product replaces $i$ by $254-i$ and interchanges $u$ and $v$. The only two surviving contributions cancel. Both normalization and restriction to a pair count preserve whole multidegrees (multisets of letters), so the same argument applies there. The experiment checks all 255 splits. Moving the first mark to slot 63 gives four unpaired splits as a control.

## Keeping all tensor positions at the lowest pair count

For cut $j$ let $m_j$ be its number of occurrences across the letters. Write $\nu=\sum_j\binom{m_j}{2}$. Work in the normalized weight-256 Lie complex modulo words with $\nu\ge70{,}188$. This is a chain quotient because each surviving interior face merges disjoint nonempty fibers of sizes $a,b$ and increases $\nu$ by $ab$; both endpoint faces vanish on normalized words. In this quotient $z$ is supported at $\nu=70{,}187$. The ordered sizes of its nonzero words are 34 copies of 64, three of 32, and then $16,8,4,2,1,1$. [Filtration](sphere_fiber_filtration.md) · [Shuffle support](baer_species_higher_targets.md)

Fix one multidegree in that support. Exactly one letter contains cut 42. It contains at least seven of the first 34 cuts: before the last two subdivisions of its branch the 36-cut list contains all of $1,\ldots,34$. Passing to any nine-element subset leaves room for at most two later cuts. The merge at 41 preserves this bound. Hence the letter contains some $j$ between 2 and 33.

Split cut $j$ into two adjacent cuts. Give the left one to that unique letter, the right one to the other 63 occurrences, and shift the later cut indices up by one. This renaming of letters extends to a homomorphism $s$ on Lie polynomials of the chosen multidegree. Its source words in degree 44 have $\nu=70{,}124$. Face $d_j$ recovers every letter and hence every bracket.

Only $d_j$ returns to $70{,}187$. Its increment is $1\cdot63$. The other possible increments at most 63 are $1,2,8,32$, from adjacent fibers at the end of the list. For the selected word $j=28$; evaluating all 45 normalized faces realizes all four lower counts. In the quotient, subtracting $(-1)^j\partial s$ from the identity therefore moves any Lie polynomial of this multidegree onto the four counts

$$
70{,}125,\qquad 70{,}126,\qquad 70{,}132,\qquad 70{,}156.
$$

For a definite representative, choose the **first** eligible $j$ for the unique letter in each multidegree $M$. Write $z_M$ for its contribution to $z$, and set $R=z-\partial\sum_M(-1)^j s_M(z_M)$. A cocycle detecting $z$ in the quotient must have a nonzero restriction at one of these four counts because $R$ represents the same class.

## The four residual coefficients

Let $W$ be the selected ordered word and $P=s(W)$ its lift at cut 28. We computed the coefficient of $R$ at each of the four words $d_iP$ below the original count. The table concerns one ordered coordinate at each count. The three middle columns group the antecedents allowed by the chosen section according to their original coefficient in $z$.

| Pair count | Face $i$ | Original $+1$ | Original $-1$ | Original zero | Coefficient in $R$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 70,125 | 43 | 1 | 0 | 0 | $+1$ |
| 70,126 | 42 | 1 | 0 | 0 | $-1$ |
| 70,132 | 41 | 2 | 2 | 11 | $0$ |
| 70,156 | 40 | 8 | 8 | 479 | $0$ |

The ordered sizes of $d_iP$ locate the $1,63$ split at 28 and determine the tail face $i$. We enumerated every split of that tail fiber with the prescribed left size, restored cut 28, and reapplied the chosen section. This leaves respectively 1 of 2, 1 of 3, 15 of 15, and 495 of 495 inverse splits in table order. Each original coefficient is the signed sum of the two admissible shuffle coefficients divided by two. Subtracting the signed section boundary multiplies it by $-(-1)^{28+i}$.

## Removing all four counts together

There is an integral change of representative that removes the **entire four counts** simultaneously. For each bracket monomial in an integral expansion of $z_M$, split a cut of size 64 between 2 and 33 into fibers of sizes 2 and 62. Choose two occurrences among the leaves for the left fiber. Two equal letters may receive different lifts: evaluate the given bracket tree on the lifted leaves. Applying the restoring face returns its original bracket leaf by leaf. Choosing an expansion suffices to construct a chain whose boundary has the required projection.

This split lowers the parent count from $70{,}187$ to $70{,}063$. The restoring face adds $124$. The two neighboring products are $64\cdot2$ and $62\cdot64$; every other surviving face below the restoring count adds one of $1,2,8,32$. Consequently the new representative, obtained by subtracting this signed boundary from $z$, is supported on $70{,}064$, $70{,}065$, $70{,}071$, and $70{,}095$ in the quotient. Subtracting the two choices of lift gives a single boundary relating the old and new representatives. In particular neither lone odd coefficient in the table gives a homology obstruction at those four counts.

A $31,33$ split sharpens the bound. Its parent has count $69{,}164$; the restoring face adds $1{,}023$. A competing face below that count can add only $1,2,8,32,128$ or $512$. Thus this representative is supported at pair counts at most $69{,}676$. The largest permitted count can depend on the word: the face that adds $512$ vanishes on the specific ordered lift tested. The code checks all 45 normalized faces of each sample and all 32 interior choices of split position in the occupancy calculation. In the full integral Lie complex the cycle has order two. Its first sphere differential is nonzero. [Full-cycle calculation](baer_full_bockstein.md)

The [companion calculation](baer_shared_cut_orientations.md) gives an explicit integral boundary on 36 ordered coordinates and evaluates its residual on a further coordinate. Run the [marked-cut test](../../experiments/baer_shared_cut_boundary.py) from the repository root with

~~~sh
PYTHONPATH=src python3 experiments/baer_shared_cut_boundary.py
~~~
