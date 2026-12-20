# Dyadic errors, rank and wire bounds

[Main guide](run_atg.md) · [Python source](../../../experiments/arithmetic_tensor_geometry/errors.py) · [Tests](../../../tests/test_atg_errors.py)

These calculations use Chapters 8–10 of *Arithmetic Tensor Geometry Done Right*.
After installing the package, run the following from the repository root.

~~~sh
python -m experiments.arithmetic_tensor_geometry.run_atg --chapter 8 --chapter 9 --chapter 10
~~~

Definition 8.1 on p. 51 splits an approximation error into two parts.
Given a target array $Y$, write

$$
Y=Z+G+L,\qquad Z_i\in 2^{-b}\mathbb Z,\qquad
G_i\in 2^q\mathbb Z,\qquad \|L\|_F\le\varepsilon\|Y\|_F .
$$

The index $i$ ranges over all entries. The integers $b\ge 0$ and $q\ge 1$
control denominators in $Z$ and divisibility in $G$. The squared Frobenius
norm is the sum of squared absolute entries. Only $L$ has a norm bound.
All logarithms below have base two. The JSON output represents nonintegral
rational values as strings.

## A rank-one approximation to the identity

**`rank_one_impostor`** follows pp. 51–52 and Problem 8.5, pp. 55 and 114.

Take $Y=I_4$, $q=3$ and $M=2^q=8$. For three positive integer steps,
let $e_0=0$ and $e_i$ be the sum of the first $i$ steps. The entries

$$
Z_{ij}=M^{e_i-e_j}=M^{e_i}M^{-e_j}
$$

give a rank-one matrix over the rationals with unit diagonal. Negate the
strictly lower part to obtain $G$ and the strictly upper part to obtain
$L$, setting the remaining entries of both to zero. Each lower entry is
divisible by $8$. The top right entry $M^{-e_3}$ forces $b\ge 3e_3$,
and this suffices for the entire matrix.

| Steps | Exponents | Minimum $b$ | Squared relative error $\lVert L\rVert_F^2/4$ |
| --- | --- | ---: | ---: |
| $(1,1,1)$ | $(0,1,2,3)$ | 9 | $12417/1048576$ |
| $(1,3,2)$ | $(0,1,4,6)$ | 18 | $1090785345/274877906944$ |

Each row's squared error is at most the sum of the first three terms
of $\sum_{k\ge 1}8^{-2k}$. Averaging the four rows gives a squared
relative error strictly below $1/63$. The smaller error in the second
case requires twice as many denominator bits, illustrating the cost in
denominators when reducing approximation error at fixed divisibility.

For comparison with a conjugate trace decomposition, see
[quadratic transfer](places.md#quadratic-transfer). For integral tensors
$A,B$ let $T^\pm=A\pm\sqrt{2}\,B$. If $T^+$ approximates $Y$ and $V$
approximates $T^-$, then

$$
Y = -V + 2A + \bigl[(Y - T^+) + (V - T^-)\bigr].
$$

The trace $2A$ is even, and in general the triangle inequality bounds the
combined residual norm by $\|Y - T^+\|_F + \|V - T^-\|_F$. In the specific
`quadratic_transfer` example of Chapter 11, $T^+$ has trace $6728Y$ and
$V = 6727Y$, where the two residuals $Y - T^+$ and $V - T^-$ cancel each other
exactly (combined error $0$); that exact cancellation is a special property of
the chosen conjugate example rather than a consequence of the general triangle
bound.

## Rank retained across a cut

**`cut_rank_bound`** uses Theorem 8.2 and Problem 8.2, pp. 54–55 and 114.

For a product of shared labels, fix a cut grouping the indices into
two sets. Let $r$ be the rank of the resulting matrix for $Y$.
For $0\le\varepsilon<1$, the theorem bounds the corresponding rank $R$
of $Z$ by

$$
R\ge (1-\varepsilon^2)r\,
\frac{q-\log_2(1+\varepsilon/\sqrt{1-\varepsilon^2})}{q+b}.
$$

With $r=100$, $\varepsilon=1/10$, $q=9$ and $b=1$, the intermediate
matrix $Z+G$ has rank at least $99$. For $Y=I_{100}$, $L$ fixes each
vector in the kernel of $Z+G$, so the nullity is bounded by
$\lVert L\rVert_F^2\le 1$. For $Z$ alone, the right side is
approximately $87.7322$. The program bounds $1+1/\sqrt{99}$ between
$11/10$ and $10/9$ and compares their 99th powers with powers of two.
This puts the expression between $175/2$ and $439/5$. Both endpoints
round up to **88**.

## Binary wires on a triangle

**`triangle_wire_bound`** evaluates the finite bound on pp. 57–59,
using Cited Result 9.2 and the proof of Theorem 9.3.

Place $1000$ independent shared bits at the three vertices of a unit
equilateral triangle. Suppose $Z$ is the sum of $1024$ tensors, each
obtained by local linear maps from a product of binary wires on the
triangle. Write $c$ for the largest number of wires in any summand.
Take $q=99$ and $\varepsilon=1/1000$. For each tested $b$, put

$$
t=\log_2(1.003)+\frac{b}{b+99}<1 .
$$

The target costs $1500$ and the log of its total number of entries is
$3000$. The finite inequality is

$$
c\ge 1500-4500t-\frac32\log_2(3\cdot1024).
$$

| $b$ | Right side, approximate | Required wires in some summand | Can this rule out 1400 per summand? |
| ---: | ---: | ---: | --- |
| 1 | 1418.1753 | 1419 | Yes |
| 10 | 1050.3313 | 1051 | No |

For exact rounding, put $H=(1003/1000)^{9000}(3\cdot1024)^3$.
The logarithmic terms together subtract $\tfrac12\log_2 H$.
Locating $H^4$ between consecutive powers of two encloses the deduction
within $1/8$ bit. At $b=10$ the existence of a construction using at
most 1400 wires per summand remains undecided by this test.

## Choosing the divisible correction

**`nearest_multiple`** follows Problem 9.4, pp. 60 and 115.

To minimize the squared Frobenius norm, round each entry of $Y-Z$ to
the nearest multiple of $2^q$. Either nearest multiple works in a tie.
For $Y=1$, $Z=521/8$ and $q=5$, the nearest multiple of $32$ is
$G=-64$. The residual $L=-1/8$ gives $Z+G+L=1$.

## Averaging a Gram matrix

**`signed_gram`** follows Problem 10.3, pp. 66 and 116.

$$
V=\begin{pmatrix}2&1\\0&1\end{pmatrix},\qquad
V^\mathsf{T}V=\begin{pmatrix}4&2\\2&2\end{pmatrix}.
$$

The calculation enumerates all eight signed column permutations of $V$.
Averaging over signs cancels the off-diagonal terms. Averaging the two
orders equalizes the diagonal entries. The mean Gram matrix is $3I_2$.

## Determining an assignment modulo five

**`modular_checks`** follows Problem 10.4, pp. 66 and 116.

Work in $\mathbb F_5$ with $u+v+z=0$ and $z+w+s=0$.
Each input triple $(u,v,w)$ determines $z$ and then $s$, giving
$5^3=125$ assignments in the order $(u,v,w,z,s)$. The input $(1,3,4)$
gives $(1,3,4,1,0)$.

The program projects the assignments onto each of the ten coordinate
triples. Eight projections are injective. The exceptions are $(u,v,z)$
and $(w,z,s)$, each constrained by one equation while leaving five
choices for the missing pair. The tests independently examine all
$5^5$ possible assignments.
