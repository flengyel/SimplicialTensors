# The full weight-256 cycle has order two

Let $A_m=\widetilde{\mathbb Z}[S^m]$ be the reduced free simplicial abelian group on the simplicial $m$-sphere. Write $N L^k A_m$ for the normalized chains of its degreewise integral free Lie power of weight $k$. The [degree-44 shuffle](baer_species_higher_targets.md) gives an integral chain $y$ in $N L^{256} A_9$ with even boundary. The cycle $z=\partial y/2$ represents a class of **exact order two** in degree 43 of this complex, with every pair count retained.

## Why the full cycle has no integral filling

First perform the seven quadratic operations with indices $I=(18,2,1,1,1,1,2)$ on $A_{18}$. Let $C=N L^{128} A_{18}$ and let $Y\in C_{44}$ be their signed shuffle lift. Its reduction modulo two represents the mod-two basis element $\beta_I$. Here is the identification with the cut construction.

* The top quadratic operation $\beta_i$ splits $2i$ cuts into two complementary $i$-sets. Modulo two its representative has one bracket for each unordered split. In a face merging consecutive cuts, a factor containing both cuts vanishes. Otherwise, interchanging the two cuts pairs equal face images, or the resulting bracket has equal entries and vanishes. Both endpoint faces vanish. The shuffle is nonzero, and degree $2i+1$ has no normalized pair of $i$-cut letters. It therefore represents the generator of the top quadratic group modulo two.
* Each suspension prepends one common cut. Composition substitutes the corresponding shuffle in each letter, relabeling its cuts in increasing order. Starting on $A_{18}$, the common prefix lengths at the seven stages are $0,34,37,38,39,40,40$. These are the suspensions in the formula for $\beta_I$. The weight is $2^7=128$ and the degree is $18+\sum i_j=44$. [Suspension in cut coordinates](suspended_cubic_obstruction.md#prepending-a-common-cut) · [Mikhailov, Proposition 5.1](https://arxiv.org/html/1808.00681#S5.SS1)

In $H_{44}(C\otimes\mathbb F_2)$, the image of integral reduction has as its basis the words ending in an odd index. The word $I$ is admissible and ends in $2$. If $\partial Y/2=\partial b$ for some integral $b\in C_{44}$, then $Y-2b$ would be an integral cycle reducing to $\beta_I$. This contradicts the description of the reduction image. Equivalently, the connecting homomorphism for multiplication by two sends $\beta_I$ to the nonzero class $[\partial Y/2]$. [Mikhailov, §5.1, after Proposition 5.1](https://arxiv.org/html/1808.00681#S5.SS1)

To recover $y$, substitute the integral top quadratic shuffle $\alpha_9$ on $A_9$ for the generator of $A_{18}$. Its primitive integral representative has unit coefficients on the ordered complementary pairs of nine-element cut sets. Exchanging the two factors reverses the shuffle sign since nine is odd. Transposing adjacent cuts in opposite factors also reverses the sign, so each face cancels. Degree 19 has no normalized pair. This gives a generator of $H_{18}(N L^2 A_9)\cong\mathbb Z$. The induced substitution on $C$ commutes with the boundary, sends $Y$ to $y$, and sends $\partial Y/2$ to $z$. By Kan's splitting it includes $H_{43}(C)$ as a direct summand of $H_{43}(N L^{256} A_9)$. Thus $[z]\ne0$, and the identity $2z=\partial y$ gives its order. [Mikhailov, Theorem 5.2](https://arxiv.org/html/1808.00681#S5)

In the earlier [quotient by high pair counts](baer_shared_cut_boundary.md#removing-all-four-counts-together), one boundary removed four entire counts at once. The argument above decides the full integral Lie problem. It leaves open which cut quotient first detects this class.

## The first differential for the sphere

The prefix $(18,2,1,1,1,1)$ ends in $1$, so its mod-two class lifts integrally in degree 42. Represent the lift by a simplicial map $A_{42}\to L^{64}A_{18}$. The last operation is the suspended $\beta_2$ on $A_{42}$. Its integral Bockstein generates $H_{43}(N L^2 A_{42})\cong\mathbb Z/2$, and its reduction is the unique degree-43 basis element, the suspended $\beta_1$. Naturality lets us apply the prefix map to this quadratic calculation. Substitution of $\alpha_9$ adds the initial index $9$. Under the comparison with the mod-two restricted Lie power, the resulting admissible monomial in the lambda algebra is
$$
x=\lambda_9\lambda_{18}\lambda_2\lambda_1^5.
$$
Here the power denotes five successive copies. The quadratic inclusion sends $\beta_i$ to $\lambda_i$: its quotient in weight two is the Frobenius copy of $A_i\otimes\mathbb F_2$, whose homotopy vanishes in degrees $2i$ and $2i+1$ for $i>0$. [Ordinary and restricted Lie comparison](baer_integral_lambda.md#the-ordinary-lie-classes-and-their-differential) · [Bousfield and Curtis, §§7–8](https://math.mit.edu/~hrm/palestine/bousfield-curtis-spectral-sequence.pdf#page=11)

The first differential $d_1x$ is nonzero. To see one coefficient, apply the algebraic Hopf chain map, which removes the initial $\lambda_9$ in $\Lambda(10)$ and kills admissible words with smaller first index. The term $\lambda_{17}\lambda_0$ of $d\lambda_{18}$ contributes $\lambda_{17}\lambda_1^7$ because $\lambda_0\lambda_2=\lambda_1^2$. Every other term of $d\lambda_{18}$ starts with an index at most 15 and remains admissible after appending $\lambda_2\lambda_1^5$. Differentiating the tail contributes zero since $d\lambda_2=\lambda_1\lambda_0$, $\lambda_0\lambda_1=0$ and $d\lambda_1=0$. Thus $\lambda_9\lambda_{17}\lambda_1^7$ has coefficient one in $d_1x$. By naturality from the ordinary to the restricted lower central series, the pure class cannot be the leading class of an element of $\pi_{44}(S^{10})$. This test allows cancellation with other classes at the same weight. [Baer, §2, equation (2.1) and Proposition 2.1](https://arxiv.org/html/2609.23984v1#S2)

The [calculation](../../experiments/baer_full_bockstein.py) checks the full quadratic boundary matrix on $A_2$ as a small example, the signs of the integral shuffle on $A_9$, both parents of the selected weight-256 tensor coordinate, the degree-44 basis counts, and the differential of $x$. It finds 8,632 odd-ending and 6,921 even-ending words in degree 44 on $A_{18}$. The differential has 14 nonzero terms. Run from the repository root with

~~~sh
PYTHONPATH=src python3 experiments/baer_full_bockstein.py
~~~
