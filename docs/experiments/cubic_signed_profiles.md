# Signed enumeration of ordered position fibers

Fix a word of three tensor factors. Its cuts cover the positions $1,\ldots,d$. Let $C_j$ be the nonempty set of factors that have a cut at $j$, and let $h_C$ count the positions at which $C_j=C$. The collection $h=(h_C)$ is the profile. Order the subsets of factors by their binary masks, assigning the three factors the bits $1,2,4$. Let $I(\mathbf C)$ count the inversions in the sequence of masks $(C_1,\ldots,C_d)$. This order compares entire position fibers. An inversion count on the flattened sequence of factor labels is a different statistic.

Write $e_{\mathbf C}$ for the ordered tensor word specified by those fibers. In the integral normalized tensor complex form the polynomial chain
$$
E_h(t)=\sum_{\operatorname{prof}(\mathbf C)=h}t^{I(\mathbf C)}e_{\mathbf C}.
$$
Summing its coefficients gives the Gaussian multinomial for $h$. Retaining the individual words reveals an additional cancellation. Each coefficient of $\partial E_h(t)$ is divisible by $1+t$. Indeed, the endpoint faces vanish. An interior face survives precisely when the two neighboring fibers $A,B$ are disjoint. Swapping these nonempty fibers preserves the profile, the merged fiber $A\cup B$, the face index and its boundary sign. Their inversion numbers differ by one. This fixed-point-free pairing proves the divisibility, in any tensor length. In particular $E_h(-1)$ is an integral cycle.

Here each factor has $r$ cuts and $d=r+4$. A nonzero is counted once per profile and target word. The calculation also compares the enumerated inversion polynomial with the Gaussian multinomial for every profile.

| $r$ | Profiles | Ordered source words | Signed boundary terms before summing over words | Nonzeros at $t=1$ | Nonzeros at $t=-1$ |
|---:|---:|---:|---:|---:|---:|
| 3 | 7 | 5,670 | 19,800 | 8,052 | 0 |
| 4 | 22 | 87,570 | 259,560 | 84,840 | 0 |

The profile and inversion count do not determine the boundary of an individual Lie bracket. In degree eight, write $1234$ for the cut set $\{1,2,3,4\}$. The Lyndon words $(1234,1236,5678)$ and $(1234,1245,5678)$ have the same profile and five inversions each. In the standard Lyndon basis the boundary of the first bracket is $+(1234,1235,4567)$. The boundary of the second is zero.

Can a linear combination of the signed sums detect the known order-three classes? In the target degree $r+3$, assign one integral coefficient to each $E_h(-1)$. In each multiset of three letters, subtract the standard Lyndon expansions in increasing word order. The remaining coefficients must vanish for the chain to belong to the Lie cube. Integral changes of basis give the full lattice of solutions. The final column evaluates the [order-three functional](odd_cubic_cutoffs.md) on a basis of that lattice.

| Sphere group | Profiles in target degree | Rank of integral Lie lattice in their signed span | Nonzero pairings modulo three |
|---|---:|---:|---:|
| $\pi_7(S^4)$ | 13 | 4 | 0 |
| $\pi_8(S^5)$ | 19 | 6 | 0 |

Thus the inversion sign produces cycles and explains their cancellation. In these two cases every integral Lie cycle in this signed span pairs to zero with the specified detector, whereas the previously constructed cycles have nonzero pairing.

Run the calculation from the repository root.

~~~sh
PYTHONPATH=src python3 experiments/cubic_signed_profiles.py
~~~
