# Which cut fibers support the prime shuffle cycle?

At prime seven, the signed boundary defining the shuffle cycle vanishes on all but 23,040 of its 810,810 target multisets. One can recognize each surviving multiset by the order in which its letters first appear. This gives the support before expanding a single bracket.

## The two inverse faces

Let $r\ge2$ be even and let $p$ be an odd prime. Put $A=\widetilde{\mathbb Z}[S^r]$ and write $NL^p A$ for the normalized chains of its degree-$p$ free Lie algebra. In degree $pr$ the cuts partition the positions $1,\ldots,pr$ into $p$ disjoint sets of size $r$. We call these sets letters and order them lexicographically. The integral chain $y$ uses the sum of all right-nested brackets ending in the largest letter of each partition, multiplied by the sign of the shuffle. In the ordered tensor expansion the coefficient, before applying the shuffle sign, is
$$
c_i=(-1)^{p-i}\binom{p-1}{i-1}
$$
when the largest letter occupies slot $i$. Since all $c_i$ are congruent to one modulo $p$, reduction gives the signed shuffle. Its integral Bockstein is represented by $z=\partial y/p$. [The integral lift and proof of exact order](prime_shuffle_bockstein.md)

In degree $pr-1$ every normalized word has a unique position $j$ shared by two letters. Splitting this double position gives two source words, both mapping back by the same face. Their shuffle signs are opposite. The only way they can assign different coefficients is by choosing different letters as largest. In the source the cuts are disjoint, so the largest letter is the one with the latest first appearance. Hence the multiset contributes precisely when the two letters sharing $j$ both start there and all other letters start earlier. In that case the two lifts distinguish the last two target letters. Their contributions to any ordered word give, up to a common sign, $(c_i-c_k)/p$, where $i$ and $k$ are the slots occupied by these letters. Some pair of slots gives a nonzero value.

Let $M_{r,p}$ count multisets meeting this first-appearance condition. The condition also makes sense for any number $b\ge2$ of letters. With two letters, the double is at position one. Partition the remaining $2r-2$ positions into two unlabeled sets of size $r-1$. With $b\ge3$ letters, the one containing position one lies outside the distinguished pair. Deleting its $r$ positions and reindexing gives an admissible multiset on $b-1$ letters. To recover the original, insert a letter containing position one and choose its other $r-1$ positions from the remaining $br-2$. Thus
$$
M_{r,2}=\tfrac12\binom{2r-2}{r-1},\qquad
M_{r,b}=\binom{br-2}{r-1}M_{r,b-1}.
$$
At $r=2$ this gives $M_{2,p}=2^{p-2}(p-1)!$. At $p=3$ it recovers the [cubic support formula for every even cut size](cut_gaussian_boundaries.md#which-lyndon-coefficients-survive).

## Involutions count the surviving fibers by position

For two cuts per letter, put $n=p-2$. Just before position $j$, all $n$ earlier letters have opened. If $k$ of them have also closed, the prefix has $n+k=j-1$ positions. Matched positions form $k$ transpositions of an involution and the $n-k$ unmatched positions are its fixed points. The prefix count is $(n+k)!/(2^k k!(n-k)!)$. After $j$ there is one closing position for each of the $n-k$ unmatched letters and one for each of the two letters that just opened. Interchanging the latter two closings preserves the unordered multiset. The number supported at position $j=n+k+1$ is therefore
$$
\frac{(n+k)!}{2^k k!(n-k)!}\,\frac{(n-k+2)!}{2}.
$$

For seven letters, the counts for $j=6,7,8,9,10,11$ are respectively $2{,}520$, $5{,}400$, $6{,}300$, $5{,}040$, $2{,}835$ and $945$. The calculation pairs the two inverse faces of every target multiset, compares their distinguished letters under the library's sphere face, and checks their shuffle signs. The resulting six counts agree with the involution formula.

| Prime | Top matchings | Target multisets | Multisets supporting $z$ | Ordered tensor terms of $z$ | Right-nested bracket terms |
|---:|---:|---:|---:|---:|---:|
| 3 | 15 | 30 | 4 | 16 | 4 |
| 5 | 945 | 3,780 | 192 | 18,432 | 3,456 |
| 7 | 135,135 | 810,810 | 23,040 | 99,532,800 | 13,824,000 |

For a supported multiset, equality of $c_i$ and $c_k$ at distinct slots occurs precisely for $i+k=p+1$. This follows from the symmetry and strict increase of the binomial coefficients to the middle. There are $(p-1)^2$ ordered pairs of slots with unequal coefficients, and $(p-2)!$ orders of the other letters. For integral right-nested brackets ending in the greatest target letter, the coordinates are the coefficients of ordered words ending in that letter. Fixing one slot to be $p$ leaves $(p-2)(p-2)!$ nonzero coordinates. At seven, their absolute values on each supported multiset are one on 240 brackets, two on 240 brackets, and three on 120 brackets. Expanding these 600 coefficients once checks the full ordered coefficient pattern on every supported multiset, up to relabeling and sign.

The cut-pair count $\nu$ adds $\binom{m_j}{2}$ over positions, where $m_j$ counts the factors cutting at $j$. In the fixed Lie power $NL^p A$, the quotient retaining $\nu<2$ keeps every top chain and every chain one degree below. Thus it preserves the incoming boundaries that decide whether $z$ bounds. It also retains the relation $p z=\partial y$. In particular, for $p=7$ the projected class has exact order seven in degree thirteen. [Definition of the cut filtration](sphere_fiber_filtration.md)

Run the prime-three, prime-five and prime-seven checks from the repository root.

~~~sh
PYTHONPATH=src python3 experiments/shuffle_fiber_support.py
~~~

## Comparison with direct expansion

At prime five, both methods give $60,72,45,15$ supported multisets at cut positions $4,5,6,7$, respectively. Direct expansion computes the signed integral boundary on $945\cdot 5!=113{,}400$ ordered source words and then collects its support. Pairing inverse faces examines the 3,780 target multisets and obtains the same support counts. The direct calculation also supplies the individual coefficients.

The median elapsed times in three fresh Python processes per method on one machine were 15.95 seconds for direct expansion and 0.087 seconds for pairing. These timings compare the two implementations on this support question. Run the comparison with:

~~~sh
PYTHONPATH=src python3 experiments/shuffle_fiber_support.py --compare-five
~~~
