# Whitehead squares from complementary cuts

The Whitehead square of $S^6$ has coefficient $2$ on a single pair of complementary cuts. This coordinate detects its infinite order. The same computation exhibits the sign cancellation that makes the quadratic test vanish for $S^5$.

Use Milnor's free simplicial group $G=F[S^r]$, with $\pi_q G\cong\pi_{q+1}(S^{r+1})$, and write $A$ for its abelianization. A letter $x_I$ in degree $q$ is indexed by an $r$-element subset of $\{1,\dots,q\}$. A word survives normalization modulo degeneracies when its letters together cover every position. Let $m_j$ count its letters containing $j$. The pair count is $\nu=\sum_j\binom{m_j}{2}$. The quotient $Q_t$ retains the Magnus coefficients of words with $\nu<t$. Signed boundaries in a Lie power of $A$ use ordinary integral brackets. [Definition of the filtration](sphere_fiber_filtration.md)

Write $\iota_{r+1}$ for the identity of $S^{r+1}$. Under loop adjunction its Whitehead square is the Samelson product of the fundamental class with itself. Its quadratic component is obtained by applying the commutator to the signed shuffle of two fundamental simplices. For $I=\{i_1<\cdots<i_r\}\subseteq\{1,\ldots,2r\}$, put $\epsilon(I)=(-1)^{\sum_k(i_k-k)}$. With one choice of orientation the resulting cycle is

$$
\sum_{|I|=r}\epsilon(I)[x_I,x_{I^c}].
$$

Interchanging the two blocks multiplies the shuffle sign by $(-1)^{r^2}$ and the bracket by $-1$. Thus the coefficient for an unordered complementary pair, oriented by $I<I^c$ in lexicographic order, is $\epsilon(I)(1-(-1)^r)$. Every such word has $\nu=0$. [Curtis, §§5.6 and 7.10](https://math.mit.edu/~hrm/palestine/curtis-simplicial-homotopy.pdf)

For $r\ge2$ every word of length at least three in degrees through $2r+1$ has a repeated cut. In those degrees $Q_1$ is a central extension of $A$ by the quadratic layer on disjoint pairs. In the normalized central layer disjoint pairs occur only in degree $2r$. There is no incoming quadratic boundary there, and $\pi_{2r+1}A=0$. Evaluation on any one complementary pair therefore detects infinite order when its coefficient is $2$.

Before imposing the cutoff, each nonzero row of the top quadratic boundary relates two complementary-pair coefficients by a sign. Propagating these equations on their incidence graph computes the integral kernel. In each case below the graph is connected. A consistent assignment of signs gives a primitive generator. A sign conflict forces every integer coefficient to vanish.

| Sphere group | Complementary pairs | Rank of the full top quadratic kernel | Square on the first pair |
|---|---:|---:|---:|
| $\pi_5(S^3)$ | 3 | 0 | 0 |
| $\pi_7(S^4)$ | 10 | 1 | 2 |
| $\pi_9(S^5)$ | 35 | 0 | 0 |
| $\pi_{11}(S^6)$ | 126 | 1 | 2 |
| $\pi_{15}(S^8)$ | 1,716 | 1 | 2 |

For $S^6$ this identifies a generator of the whole group once one uses the classical fifth stable stem. The EHP sequence gives $\mathbb Z=\pi_{13}(S^{13})\longrightarrow\pi_{11}(S^6)\longrightarrow\pi_{12}(S^7)=\pi_5^S=0$. The first map sends a generator to the Whitehead square. Its infinite order gives $\pi_{11}(S^6)\cong\mathbb Z$. For $S^5$ the Whitehead square has order two, although it vanishes in the quadratic calculation. [EHP sequence](https://pi.math.cornell.edu/~hatcher/AT/ATch5.pdf) · [Isaksen–Wang–Xu, Table 1](https://arxiv.org/pdf/2001.04247) · [Miller on Whitehead squares](https://math.mit.edu/~hrm/papers/bourbaki-kervaire.pdf#page=5)

## Reproduction

Run the integral tensor boundary and signed-graph checks from the repository root. The default cut sizes are 2, 3, 4, 5 and 7.

~~~sh
PYTHONPATH=src python3 experiments/whitehead_cut_squares.py
~~~

The [cubic calculation](odd_cubic_cutoffs.md) detects an order-three image in the same group in which the ten complementary pairs detect the Whitehead square.
