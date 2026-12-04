# Ordered fibers in the Magnus filtration

The weight-two Curtis class for $S^7$ in simplicial degree 11 has a representative whose normalized weight-four boundary has 9,152 ordered monomials. The count comes from 1,144 crossings of inverse commutator pairs. The boundary represents the nonzero differential $d^2$ from weight two to weight four in the ordinary lower-central-series indexing, localized at two.

## Coefficient fibers

Let $F[S^r]_q$ be Milnor's free group in degree $q$ on the non-basepoint simplices of $\Delta[r]/\partial\Delta[r]$. Such a simplex is a nondecreasing surjection $[q]\to[r]$. Its cut set $C\subseteq\{1,\ldots,q\}$ consists of the $r$ positions where its value increases. Write $g_C$ for the corresponding generator and $X_C$ for a noncommuting variable. The integral Magnus map sends $g_C$ to $1+X_C$. For a nonidentity word in a free group, the least positive degree in this series is its lower-central weight. In particular, vanishing in positive degrees through a cutoff $N$ puts the word in $\gamma_{N+1}$. [Bartholdi and Mikhailov, §1](https://arxiv.org/html/1805.10894#S1)

Write a group word as $g_{C_1}^{e_1}\cdots g_{C_\ell}^{e_\ell}$. For an ordered monomial $U$, its coefficient is the sum
$$
\sum_{\substack{j_1,\ldots,j_\ell\ge0\\
 X_{C_1}^{j_1}\cdots X_{C_\ell}^{j_\ell}=U}}
 \prod_{a=1}^{\ell}\binom{e_a}{j_a}.
$$
The indexing family is the fiber over $U$ of the map from term choices to monomials. The generalized binomial coefficient gives the inverse powers when $e_a<0$. The weight is the length of $U$. An implementation can retain every monomial through degree $N$, or compute one coefficient by walking through prefixes of $U$. In a prefix state of length $b$, the $a$-th factor can consume $j$ more positions only if all $j$ contain $X_{C_a}$. That update has weight $\binom{e_a}{j}$. The number of prefix states is at most $|U|+1$, independently of the size of the complete truncated series.

A face $d_i$ deletes vertex $i$. Shift every cut greater than $i$ down by one. A cut that becomes 0 or $q$, or a collision of two cuts, means that the face is the basepoint. Algebraically, a surviving $X_C$ becomes its image variable and a basepoint becomes 0. The experiment substitutes directly in the group word, with free reduction, before taking the Magnus coefficients. This retains cuts at every position, including gaps common to all monomial factors. Common gaps are discarded only when passing to normalized chains in the associated graded.

Use the Moore convention that $d_0,\ldots,d_{q-1}$ vanish on representatives, with $d_q$ the last face. To arrange this, in increasing order of $i$ replace $u$ by $u(s_i d_i u)^{-1}$. The identity $d_i s_i=1$ kills the current face, and the simplicial identities preserve all the earlier ones. The corresponding normalized differential is $(-1)^q d_q$. When every original face of $u$ lies in $\gamma_b$, every correction does too. In weight $b$, the corrections are sums of degeneracies, so the normalized alternating sum of the original weight-$b$ faces gives the same result as the signed last face of the projected representative.

## Two checks on representatives

For the simplicial circle in degree three, take $x_0=g_{\{1\}}$, $x_1=g_{\{1\}}^{-1}g_{\{2\}}$, and $x_2=g_{\{2\}}^{-1}g_{\{3\}}$. Use the group commutator $[a,b]=a^{-1}b^{-1}ab$. The words
$$
 [[x_0,x_2],[x_1,x_2]]
 \qquad\text{and}\qquad
 [[x_0,x_2],[x_0x_1,x_2]]
$$
have the same weight-four term. The first has three trivial faces and a last face beginning in weight five. The second has four exactly trivial group faces. The lift in the second expression shows that the weight-five term of the first is removable. [Bartholdi and Mikhailov, Example 8.4](https://arxiv.org/html/1805.10894#S8)

For the second calculation let $m\ge1$ be odd, $r=m+1$, and $q=2m+1$. Choose complementary $m$-subsets $A,B$ of $\{2,\ldots,q\}$, with $2\in A$. Take the product, in lexicographic order of $A$, of
$$
 [g_{\{1\}\cup A},g_{\{1\}\cup B}]^{\epsilon(A,B)},
 \qquad
 \epsilon(A,B)=(-1)^{|\{(a,b)\in A\times B:b<a\}|}.
$$
The endpoint faces and $d_1$ kill each commutator. For $d_2$, the surviving factors have $3\in B$. Complementing the assignment on $\{4,\ldots,q\}$ reverses their order and exchanges their two images. The sign is unchanged, since $m-1$ is even. Thus $d_2$ is exactly trivial.

At an interior face $3\le i\le 2m$, a surviving factor has $i$ and $i+1$ in opposite cut sets. Exchanging those choices gives the same factor with opposite exponent. The face therefore lies in $\gamma_4$, since these commutators have weight two and commute modulo $\gamma_4$. Fix the prefix membership in $A$ on $\{3,\ldots,i-1\}$, and let $k$ be its cardinality. The surviving factors with $i\in A$ occur as a block, followed by their inverses in the same suffix order. Each pair of suffix choices contributes one bracket in weight four. Different prefix blocks already have total weight four, so their weight-four terms add. The number of bracket terms at face $i$ is
$$
 \sum_k \binom{i-3}{k}
        \binom{\binom{2m-i}{m-2-k}}{2}.
$$
Writing $a=i-3$, $b=2m-i$, and $c=m-2$, Vandermonde’s identity also writes the count as $\tfrac12(\sum_k\binom ak\binom b{c-k}^2-\binom{a+b}c)$. The first sum is a terminating hypergeometric sum. Each bracket has eight ordered monomials. The two generator pairs are distinct and each generator determines its partner by complementation outside the shared cuts $\{1,i\}$. Thus the bracket supports are disjoint within the face. The shared cuts distinguish terms from different faces. For $m=5$, the bracket counts at faces 3 through 10 are $595,295,145,69,30,10,0,0$, summing to 1,144. Expanding the balanced face products independently gives the same counts and 4,576 coefficients of each sign.

At $m=5$, a mod-two cochain detects the weight-two source. In degree 12 the normalized weight-two brackets have complementary 6-cut sets. Regard them as vertices, identifying a two-color word with its global color swap. An adjacent transposition of opposite colors determines an edge. The edge is the corresponding degree-11 bracket, with one shared cut at the merged positions. The mod-two boundary of a degree-12 bracket records its incident edges. The bubble-sort path from $A^6B^6$ to $B^6A^6$ is closed after the color-swap identification. The parity of its edge traversals defines a cochain that vanishes on each vertex boundary. Its pairing with the 126 source brackets is one, since just one traversal has the shared cut at position 1.

Kan's first-page computation gives three factors of order two in simplicial degree 9, at weights $2,4,8$. The stable 3-stem gives $\pi_{10}(S^7)_{(2)}\cong\mathbb Z/8$, so all three survive. In degree 10 the weight-four term has order two, and the stable 4-stem gives $\pi_{11}(S^7)_{(2)}=0$. Its outgoing differentials have degree-9 targets, which survive. Its only possible incoming differential starts at weight two in degree 11. The weight-one term lies in degree 6 and the weight-three term vanishes at two. Hence $d^2$ sends the detected weight-two source to the nonzero weight-four class. The above computation gives an ordered representative for this differential, with nonvanishing in page homology deduced from these group orders. [Kan's allowable words](https://arxiv.org/html/1808.00681#S5) · [Curtis grading](https://arxiv.org/html/1808.00681#S14.E3) · [Stable stems, Table 1.1](https://arxiv.org/html/2001.04511)

## Run the experiment

From the repository root, run the two examples with Python 3.10 or later. Faces and Moore degeneracies use the [library’s sphere cut operations](../api/rank_shifted.md#ordered-sphere-tensors).

```sh
PYTHONPATH=src python3 experiments/filtered_sphere_fibers.py
```

Enter a group word with space-separated signed generators. For $r>1$, write each cut set with commas. The example below requests two ordered weight-two coefficients, which are $1$ and $-1$, respectively.

```sh
PYTHONPATH=src python3 experiments/filtered_sphere_fibers.py --degree 2 --through 2 \
  --word='1 2 -1 -2' --target='1 2' --target='2 1'
```

Omit the target options to obtain the full truncated series and its first nonzero weight, if one occurs within the cutoff. Repeat the face option to compose faces in the indicated order. The Moore option first kills the initial faces and takes the last one. Targets refer to the resulting degree. A full expansion can grow exponentially with the cutoff. Targeted evaluation keeps the prefix states and the reduced group word.
