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

Apply this separately to the multidegree components of $z$. A cocycle detecting $z$ in this quotient must have a nonzero restriction at **at least one of these four counts**, even if it can distinguish every ordered tensor word at $70{,}187$. Determining whether the resulting representative bounds requires comparing the lower counts together. Survival to sphere homotopy is a separate question.

The [companion calculation](baer_shared_cut_orientations.md) gives an explicit integral boundary on 36 ordered coordinates and evaluates its residual on a further coordinate. Run the [marked-cut test](../../experiments/baer_shared_cut_boundary.py) from the repository root with

~~~sh
PYTHONPATH=src python3 experiments/baer_shared_cut_boundary.py
~~~
