# Cuts, widths and placements in the plane

[Main guide](run_atg.md) · [Python source](../../../experiments/arithmetic_tensor_geometry/plane.py) · [Tests](../../../tests/test_atg_plane.py)

The five calculations use the printed pages of *Arithmetic Tensor Geometry Done Right*.
After installing the package, run the following from the repository root.

~~~sh
python -m experiments.arithmetic_tensor_geometry.run_atg --chapter 0 --chapter 4 --chapter 6 --chapter 7
~~~

Each site carries one tensor factor at a specified point of the plane. A shared label of
size $d$ uses the same index $j$ at every participating site, summing over
$j=1,\ldots,d$. A wire is a label shared by two sites. Logs have base two.
A wire of length $s$ costs $s\log_2 d$ in bits times length.

## Weighting the three cuts

**`triangle_cuts`** uses Problems 0.2–0.3 and 6.1, pp. 13 and 46.

Place $A=(3,0)$, $B=(0,4)$ and $C=(0,0)$. Suppose the wires along
$AB,BC,CA$ carry $x,y,z$ bits. To give all three sites $n$ shared bits,
each cut isolating one site must have capacity at least $n$. Multiply
the three inequalities by $2,3,1$, respectively, and add.

$$
2(x+z)+3(x+y)+(y+z)=5x+4y+3z\ge 6n.
$$

The weights are the half-perimeter minus each opposite side. The
coefficients of $x,y,z$ in the resulting sum are the wire lengths.
This argument supplies a necessary bound. For a single bit already
available at $A,B$, adding $C$ increases the half-perimeter cost from
$5$ to $6$. Sending a wire from the closer endpoint costs $3$.
Moving $C$ to the midpoint of $AB$ makes the increase zero.

## Measuring a triangle by its shadows

**`shadow_width`** uses Definition 4.1, Theorems 4.2–4.3 and Problem 4.2,
pp. 28–32, together with the midpoint construction on the cover.

For a finite set of sites $I$ and $u_\theta=(\cos\theta,\sin\theta)$,
the normalized mean width is

$$
\Delta(I)=\frac12\int_0^\pi
\left(\max_{x\in I} x\cdot u_\theta-\min_{x\in I} x\cdot u_\theta\right)
\,d\theta .
$$

The program integrates numerically, splitting at directions perpendicular
to edges. The tests independently compute half the perimeter. The widths
are $6$ for the triangle above and $3$ for the triangle of its three side
midpoints. A size-eight shared label on $ABC$ and an independent size-four
wire on $CA$ cost $6\log_2 8+3\log_2 4=24$. Doubling the coordinates gives $48$.

## What changes under direct sum

**`wire_direct_sum`** uses the adjacent wires of pp. 30–31 and Definition 4.4.

Place sites at $0,1,2$ on a line. Let $U$ be a size-three wire on the
first interval and $V$ a size-three wire on the second. Each has a
one-dimensional factor at the unused site. The direct sum uses disjoint
basis blocks at each site. Its array has shape $(4,6,4)$.

A cut in either interval gives a matrix by grouping the indices on
each side. The run computes its rank over the rationals. With unit
intervals, the integrated log cut rank $J$ is the sum of the logs of
the two ranks.

| Tensor | First interval | Second interval | $J$ |
| --- | ---: | ---: | ---: |
| $U$ | 3 | 1 | $\log_2 3$ |
| $V$ | 1 | 3 | $\log_2 3$ |
| $U\oplus V$ | 4 | 4 | $4$ |

The two matrices for the direct sum are block diagonal after reordering.
Replacing $3$ by $d$ gives $J(U\oplus V)=2\log_2(d+1)$, whose excess
over $\max(J(U),J(V))=\log_2 d$ grows without bound.

## Revealing only parity

**`parity_reader`** follows Problem 6.5, pp. 46 and 112.

On a unit equilateral triangle, $A$ and $B$ read $j\in\{1,\ldots,8\}$,
while $C$ reads $j\bmod 2$. With the axes ordered $C,A,B$ the array
has ones at $(j\bmod 2,j-1,j-1)$ and zeros elsewhere. Its three
single-site cut ranks are $(2,8,8)$.

Writing $j-1=2s+b$ separates a four-valued index $s$ for $A,B$ and a
bit $b$ shared by all three sites. The parity of $j$ is $1-b$.
The cost is $1\log_2 4+(3/2)\log_2 2=7/2$, an increase of $1/2$
over a single size-eight wire. The program obtains the same answer
from the [relation tensor formula](../../api/tensor_geometry.md)
with fiber sizes $(4,4)$.

## Optimizing the triangle

**`triangle_placement`** uses Theorem 7.1 and Problems 7.1–7.3, pp. 47–50 and 113.

Suppose a size-$d$ shared label on $ABC$ is a sum of three tensors, each
obtained by local linear maps from a wire of size $d^{a_i}$ on the
corresponding side. Write $x_i$ for the side lengths in order $AB,BC,CA$.
Normalize the half-perimeter to one. Then $\sum_i x_i=2$ and each
$x_i\le 1$. Equality is allowed for collinear sites.

Put $t=\max_i a_i x_i$ and $q_i=1/a_i$. Since $x_i\le tq_i$ and
each pair of sides sums to at least one,

$$
t\ge\max\left(\frac{2}{\sum_i q_i},\frac{1}{\sum_i q_i-\max_i q_i}\right).
$$

In each row the program substitutes this lower bound for $t$ and verifies
that $x_i=\min(1,tq_i)$ attains it, using exact fractions. The book's sum
bound gives $(1-t)\log_2 d\le \log_2 3$.

| Exponents | Optimal sides | $t$ | Consequence |
| --- | --- | ---: | --- |
| $(2,1,1)$ | $(2/5,4/5,4/5)$ | $4/5$ | $d\le 243$ |
| $(1,1,1)$ | $(2/3,2/3,2/3)$ | $2/3$ | $d\le 27$ |
| $(4,4,1)$ | $(1/2,1/2,1)$ | $2$ | No upper bound from this inequality |

These are necessary conditions. For the first row, if both endpoint
output spaces have dimension $d$, the $AB$ matrix has rank at most $d$.
Factoring that matrix through a size-$d$ wire permits the second row's
stronger bound.
