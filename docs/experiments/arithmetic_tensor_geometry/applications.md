# Finite calculations in Chapters 14–17

Run these examples with the [chapter runner](run_atg.md). The
[implementation](../../../experiments/arithmetic_tensor_geometry/applications.py)
uses explicit finite arrays, exact ranks and rational interpolation. Logarithms
and distances are numerical. The exercises isolate specific calculations in
the applications. They imply no conclusion about the number-theoretic
conjectures discussed there.

~~~sh
python -m experiments.arithmetic_tensor_geometry.run_atg --chapter 14 --chapter 15
python -m experiments.arithmetic_tensor_geometry.run_atg --chapter 16 --chapter 17
~~~

## Inspection at a third site

In Problem 14.1 the segment has length 2. Raising a station at its midpoint
to height $h$ increases the half-perimeter by

$$
\sqrt{1+h^2}-1=\frac{h^2}{\sqrt{1+h^2}+1}.
$$

The second expression retains precision even at $h=2^{-30}$.
For Problem 14.5 give the two endpoints the same two bits $(p,b)$ and the
station just $p$. At each endpoint replace $(p,b)$ by $(b,p\mathbin{\oplus}b)$,
where $\oplus$ is addition modulo two. This permutation has inverse
$(x,y)\mapsto(x\oplus y,x)$. The station reads the parity of the new pair.
On a unit equilateral triangle one bit shared by all three sites costs
$3/2$, and the other bit costs 1 on the base. The total is $5/2$.

## Position tests and the radical

For Problem 15.1 the distinct prime factors of $3\cdot125\cdot128$ are
$2,3,5$, giving radical 30. The ratio of logarithms is $\log_2(30)/7$.

For Problems 15.3 and 15.5, the true position set $I$ and guess $J$ have
the same size. The test returns 1 exactly when every guessed position
lies in $I$. Its matrix is the identity since $J\subseteq I$ forces equality.
The two examples have three singleton choices and six two-position choices.
The two testers retain their guess. With the position register present the
output is $\sum_j e_j\otimes e_j\otimes e_j$. Contract its first factor
with the all-ones functional. What remains is the identity matrix, a wire
of the original size $d$. The extra cost on the unit equilateral triangle
drops from $\frac12\log_2 d$ to zero.

## Reduction and joint observation

In Problem 16.2 the two rows $(1,0)$ and $(1,5)$ become identical modulo
five. Their determinant over the integers is 5. In contrast, two distinct
basis vectors in dimension six stay independent. In Problem 16.5 the
calculation enumerates all 25 pairs $(v,b)$ modulo five. Each of $b$ and
$v-b$ separately allows five values of $v$. Together they determine $v$,
so appending $v$ then gives no increase in the number of labels.

## Orders and evaluation

The filtration in Problem 17.3 has dimension at level $j$ equal to the
number of orders at least $j$. Summing dimensions counts each order once
per level. The mean of $0,0,1,3,6$ is 2, falling to $7/5$ after capping at 3.

Problem 17.5 asks for tests of polynomials of degree at most two in **each**
variable. The nine monomials are independent over the rationals. On the
grid $\{0,1,2\}^2$ the evaluation matrix is $V\otimes V$, with
$V_{xi}=x^i$ for $0\le x,i\le2$. Its determinant is 64. Nine evaluations
suffice, and fewer linear functionals cannot separate a space of dimension
nine. The last column of the inverse gives $x(x-1)y(y-1)/4$, which vanishes
on the first eight nodes and equals one at $(2,2)$. Reducing the original
evaluation matrix modulo two leaves just four independent rows.
