# Tensor geometry for finite fibers and boundary operators

The module [tensor_geometry.py](../../src/simplicial_tensors/tensor_geometry.py)
evaluates explicit Euclidean and local arithmetic tensor prices, constructs
incidence and operator tensors, and computes Hermitian and integral invariants.
Its closed formulas concern relation tensors, products of matrix algebras,
matrices, and diagonal operators. Single-axis flattening ranks are recorded
separately from these prices.

## Finite fibers

A finite surjection is specified by a nonempty sequence `labels`, with one
integer in `0, ..., q-1` for each source object and every target label occupied.
The source objects retain their given order. These conventions matter when
the diagonal simplicial boundary is applied.

```python
from simplicial_tensors.tensor_geometry import (
    fiber_sizes, fiber_histogram, incidence_matrix, fiber_relation_tensor,
    fiber_gram, fiber_averaging_projection, fiber_euclidean_price,
    fiber_multiplication_price,
)

labels = (0, 0, 1, 1, 1)
assert fiber_sizes(labels) == (2, 3)
assert fiber_histogram(labels) == {2: 1, 3: 1}
P = incidence_matrix(labels)          # shape (2, 5), integral coefficients
T = fiber_relation_tensor(labels)     # shape (2, 5, 5), target factor first
G = fiber_gram(labels)                # diag(2, 3)
E = fiber_averaging_projection(labels)  # numerical orthogonal averaging
```

For fiber sizes $r_y$, the relation tensor is
$T_f=\sum_x e_{f(x)}\otimes e_x\otimes e_x$. Write $G$ for its geometric
price in base-two units. Its three-site price is

$$
G(T_f)=W\log_2\sum_y r_y^{d/W},\qquad 0\leq d\leq W,
$$

where $W$ is normalized mean width and $d$ is the distance between the two
source factors. Use `fiber_euclidean_price(sizes, mean_width=W,
wire_distance=d)`. The default is the normalized equilateral case $W=1$,
$d=2/3$. At coincident sites use $W=d=0$; a nonzero tensor has price zero.
An empty size list represents zero and has price negative infinity.

The algebra $\prod_y\operatorname{Mat}_{r_y}$ has multiplication-tensor
price $W\log_2\sum_y r_y^2$, evaluated by `fiber_multiplication_price`.
The function `fiber_moment(sizes, alpha)` evaluates $\sum_y r_y^\alpha$.
These moment and logarithm routines return floating-point values; retain
integer sums directly when exact integer moments are required.

The optional `weights` of `fiber_gram` are positive real atom masses. Its
diagonal is $\sum_{f(x)=y}w_x$, corresponding to incidence amplitudes
$\sqrt{w_x}$. Complex amplitudes must be handled with a conjugate transpose,
as in the [fiber experiment](../experiments/fiber_enumeration_geometry.md).

## The diagonal lift and the existing boundary

`diagonal_lift(M)` embeds a matrix in a three-axis tensor by

$$
\mathcal D(M)_{y,x,x'}=M_{y,x}\delta_{x,x'}.
$$

It preserves the coefficient dtype, including object arrays of exact
integers or rationals. For the repository's diagonal face and boundary,

$$
d_i\mathcal D(M)=\mathcal D(d_iM),\qquad
\partial\mathcal D(M)=\mathcal D(\partial M).
$$

Coordinate-duplication degeneracies do not commute with this lift. It is a
map of semisimplicial objects and of unnormalized chain complexes. Since it
commutes with every face, it also restricts to the Moore kernels and their
$d_0$ differential. The Moore projection itself need not commute with the
lift, and the lift need not preserve the subspace of degenerate tensors.

The small-reference routine `boundary_matrix(shape, max_entries=1000000)`
applies the existing `tensor_ops.bdry` to each coordinate unit and returns
the integral matrix of that linear operator. It never substitutes another
boundary implementation. The dense matrix has
$\prod_a(s_a-1)$ rows and $\prod_a s_a$ columns. The allocation limit is
checked before constructing it.

`boundary_operator_tensor(shape)` regroups the matrix into one local factor
of dimension $(s_a-1)s_a$ per axis, with output and input at the same site.
It represents the boundary acting only on the original input factors.
Calling `bdry` on axes enlarged by auxiliary factors would define another
operator.

For positive degree $p=\min(s)-1$, this operator tensor is locally equivalent
over every field to a shared label with $p+1$ values. Its Euclidean price is
$W\log_2(p+1)$. The [proof note](../research/tensor_geometry_and_boundaries.md)
gives the integral split maps and the sharp interpretation with local
auxiliary factors.

## Hermitian matrices

Metrics are Hermitian positive-definite Gram matrices. For a matrix $M$
from a domain with metric $G_D$ to a codomain with metric $G_C$, use

```python
from simplicial_tensors.tensor_geometry import (
    hermitian_adjoint, hermitian_singular_values, matrix_archimedean_price,
)

adjoint = hermitian_adjoint(M, domain_metric=G_D, codomain_metric=G_C)
singular_values = hermitian_singular_values(M, G_D, G_C)
```

The adjoint is $G_D^{-1}M^*G_C$. Singular values are computed after
orthonormalization; a matrix written in a nonorthonormal basis must not be
passed as though its coordinate basis were orthonormal. The defaults are
identity metrics, and complex coefficients are preserved.

At sites a distance $\ell$ apart, the archimedean local price is

$$
P_{\infty,\lambda}(M)
=\left(\ell+\frac\lambda2\right)
\log\sum_j \sigma_j^{\lambda/(\ell+\lambda/2)}.
$$

`matrix_archimedean_price(M, distance=ell, lam=lam, ...)` evaluates this
formula in natural logarithms. The parameter `lam` must be positive and
`distance` nonnegative. Numerical singular values below the absolute
`rank_tolerance` are omitted. Its default is
`max(M.shape) * machine_epsilon * largest_singular_value`. These numerical
rank decisions do not certify rank over a prime field.

Changing the Hermitian metrics changes the local norm measurements. The
global comparison theorem also uses an arithmetic lattice and specified
metrics at every place.

## Integral and finite-place calculations

`exact_matrix_rank(M, modulus=None)` uses the repository's `ExactField`
backend over $\mathbb Q$ or $\mathbb F_p$. Entries must be exact integers
or rationals; a rational denominator must be invertible modulo $p$.
`flattening_ranks(T, modulus=None)` applies that calculation to each
single-axis flattening. It does not compute tensor rank.

`integer_smith_invariants(M)` returns the nonzero positive Smith factors
of an integer matrix, including unit entries. The free cokernel rank is
the number of rows minus the length of this tuple. For a positive diagonal,
`diagonal_smith_invariants(values)` obtains the same invariant factors by
sorting prime valuations. Thus `(2, 3)` has invariant factors `(1, 6)`.

For an exact rational diagonal, use

```python
from simplicial_tensors.tensor_geometry import diagonal_local_price

sizes = (1,) * 9 + (2, 2, 2, 3)
archimedean = diagonal_local_price(sizes)           # 2*log(18)
at_two = diagonal_local_price(sizes, prime=2)       # log(10 + 3/4)
at_three = diagonal_local_price(sizes, prime=3)     # log(12 + 1/9)
```

For finite $p$ and $\ell>0$, the formula is

$$
P_{p,\lambda}(\operatorname{diag}(c_j))
=\ell\log\sum_{c_j\ne0}p^{-\lambda v_p(c_j)/\ell}.
$$

At $\ell=0$ it is $\lambda\log\max_j|c_j|_p$. At infinity the direct-sum
scale is $\ell+\lambda/2$. Zero diagonal entries are omitted; a zero
operator has price negative infinity. Prime valuations are exact, while
the final logarithmic evaluations are numerical.

These local formulas use the standard integral bases and counting metrics
of the [adelic comparison theorem](https://github.com/openai/math/blob/main/preprints/Adelic-comparison-for-tensors-and-Hodge-filtrations-December-11-2026/build/main.tex).

## Reproducible studies

- [A289587 fibers, compression, and arithmetic multiplicities](../experiments/fiber_enumeration_geometry.md).
- [Boundary prices, Hermitian norms, and integral comparisons](../experiments/tensor_boundary_geometry.md).
- [Tensor geometry and diagonal boundaries: definitions and proofs](../research/tensor_geometry_and_boundaries.md).
