# Tensor geometry of the diagonal boundary

[The experiment](../../experiments/tensor_boundary_geometry.py) gives small,
reproducible certificates connecting finite fiber tensors to the repository's
actual `face`, `degen`, `bdry`, `cobdry`, and adjoint operators. It separates
Euclidean spectral prices, Hermitian singular values, and integer invariants.
It does not claim to evaluate an arbitrary tensor's asymptotic spectral point.

## Running the study

NumPy and SymPy are the required dependencies. From the repository root:

```sh
python -m pip install -e .
python experiments/tensor_boundary_geometry.py --help
python experiments/tensor_boundary_geometry.py
python -m pytest -q tests/test_tensor_boundary_geometry.py
```

Alternatively prefix the experiment command with `PYTHONPATH=src`. The default
seed is `20261217`; `--seed` accepts another nonnegative integer. The fixed shapes
are `(1,2)`, `(3,)`, `(2,2)`, `(3,3)`, `(3,4)`, `(2,2,2)`, and `(3,3,3)`.
The study checks rational ranks and reductions modulo 2, 3, and 5. The default
JSON destination is
`experiments/results/tensor_boundary_geometry/runs/latest/summary.json`;
`--output PATH` selects another destination. Importing the script performs no
experiment and writes no files.

The output records input parameters, exact certificates, numerical residuals,
and the interpretation of every reported price. It intentionally omits a
timestamp so identical parameters produce reproducible data.
The retained [reference.json](../../experiments/results/tensor_boundary_geometry/reference.json)
records the default run.

## Faces and the alternating boundary have different costs

Write \(G\) for geometric price in base-two units. A face deletes the same
coordinate index on every axis and is a tensor product of local coordinate
projections, so

\[
G(d_iT)\le G(T).
\]

Degeneracy duplicates a coordinate on every axis. Its local linear maps are
injective and have face left inverses. Consequently `degen` preserves spectral
price, as does a face adjoint, which inserts zero coordinates. These statements
do not assert preservation of Hermitian norms.

For a tensor of shape \((n_1,\ldots,n_k)\), put \(m=\min n_a\). At fixed sites
of normalized mean width \(W>0\), spectral additivity on direct sums and local
addition give

\[
G(\partial T)
\le W\log_2\sum_{i=0}^{m-1}2^{G(d_iT)/W}
\le G(T)+W\log_2m.
\]

A zero face contributes zero to the sum. The signs can be absorbed into local
scalar maps. The boundary itself is a sum of local maps, and need not decrease
price. The experiment verifies

\[
T=\operatorname{diag}(0,1,0),\qquad \partial T=I_2.
\]

At two sites a unit distance apart these prices are 0 and 1. The only nonzero
faces have rank one, so this attains the sum bound with two nonzero faces.
The same construction is \(e_1^{\otimes k}\mapsto\Delta_k(2)\) for any
\(k\ge2\). Its second boundary is zero.

In contrast, `hbdry` and `vbdry` sum deletions on one matrix factor only. Each
is one local linear map and cannot increase a spectral price. On the displayed
matrix they both retain rank one.

## The boundary operator carries a shared face label

Write \(p=m-1\ge1\), \(V_a=\mathbb F^{n_a}\), and
\(W_a=\mathbb F^{n_a-1}\). Let \(D_{a,i}:V_a\to W_a\) be deletion of index
\(i\). Let \(S\) be the set of sites occupied by the axes, with coincident
sites counted once. The operator tensor, with each output/input-dual pair
grouped at its original site, is

\[
\operatorname{Choi}(B_p)
=\sum_{i=0}^{p}(-1)^i\bigotimes_{a=1}^kD_{a,i}.
\]

The deletion matrices are linearly independent over the integers. For a matrix
\(M=\sum_i c_iD_{a,i}\), an integral left inverse recovers

\[
c_0=M_{0,1},\qquad
c_j=M_{j,j+1}-M_{j-1,j}\quad(1\le j<p),\qquad
c_p=M_{p-1,p-1}.
\]

These formulas remain valid for rectangular offsets. They identify the
operator tensor, by split local maps, with a diagonal tensor whose common label
is the face index. Hence

\[
G(\operatorname{Choi}(B_p);S)=W(S)\log_2(p+1).
\]

The script constructs each deletion matrix by calling the existing `face` on
coordinate vectors. It reconstructs the boundary operator from the common face
label, and recovers the signed diagonal from the separately constructed
boundary operator tensor, over the integers and modulo each test prime. This
certifies both restriction directions, rather than checking only flattening
ranks.

This price is the exact largest possible increase when arbitrary local
ancillas are allowed. Evaluation at each site turns
\(T\otimes\operatorname{Choi}(B_p)\) into \((B_p\otimes I)T\), proving the
upper bound. The input

\[
\bigotimes_a\left(\sum_j e_j\otimes e_j^*\right)
\]

is a product across sites and has price zero. Applying \(B_p\) to its original
input subfactors produces the Choi tensor and attains the bound. The experiment
implements this by holding the ancilla coordinates fixed and calling `bdry` on
each input slice. Calling `bdry` on the enlarged axes would be a different
operation.

Ancillas are necessary for this sharpness statement: at degree one with no
offsets the ordinary boundary has scalar output. Degree zero is also an
exception: the repository uses \(B_0=0\), whose price is \(-\infty\). With only
one site every nonzero operator tensor has price zero.

## Incidence tensors retain a matrix description

For a finite surjection \(f:X\to Y\), the helper uses factor order
**core, object, object**:

\[
P_f[y,x]=[f(x)=y],\qquad
T_f[y,x,x']=[f(x)=y]\,\delta_{x,x'}.
\]

More generally the library helper `diagonal_lift` gives
\(\mathcal D(P)[y,x,x']=P[y,x]\delta_{x,x'}\). Simultaneous deletion gives the
exact identities

\[
d_i\mathcal D(P)=\mathcal D(d_iP),\qquad
\partial\mathcal D(P)=\mathcal D(\partial P).
\]

Thus \(\mathcal D\) is a semisimplicial map, hence a map of the unnormalized
chain complexes. A boundary of a fiber relation remains a copied-input tensor
of a matrix, which need not remain an incidence matrix of a function.
Degeneracy does not commute with \(\mathcal D\): duplication of array
coordinates introduces off-diagonal object entries. Thus it is not a
simplicial map.

Face commutation also shows that \(\mathcal D\) restricts to a chain map on
the Moore kernels \(N_p=\bigcap_{i=1}^p\ker d_i\), with differential
\(d_0\). This must be distinguished from commuting with the Moore projection,
which uses degeneracies. The experiment calls `split_normalized` to verify
that a degree-two Moore tensor and its lift are both normalized. It also
checks a counterexample to commuting with the projection: the all-ones
\(2\times2\) matrix is degenerate, whereas its diagonal lift has nonzero
Moore projection. Consequently \(\mathcal D\) does not descend directly to
the quotient by degenerate tensors.

If the original fiber sizes are \(r_y\), the \(i\)-th face has surviving sizes

\[
r_y^{(i)}=r_y-[f(i)=y]\quad(y\ne i).
\]

Zero sizes are omitted when evaluating its fiber price. The face deletes the
entire fiber labeled \(i\), as well as object \(i\) if that object lies in
another fiber. Consequently every individual face still has an exact fiber
power-sum formula.

For \(f=(0,1,2,1)\), the script obtains

\[
\partial P_f=\begin{pmatrix}1&0&1\\0&1&1\end{pmatrix}.
\]

Its three columns have distinct projective directions in a two-dimensional
space. The study reports bounds for its copied-input tensor, not an exact
fiber-price formula for that boundary. At the equilateral placement with
\(W=1\) and side length \(2/3\), contracting the core with \((1,1)\) leaves
\(\operatorname{diag}(1,1,2)\), a three-dimensional wire over \(\mathbb Q\) or
\(\mathbb C\). The resulting bounds are

\[
\frac23\log_2 3\le G(\partial T_f)\le\log_2 3.
\]

Relabeling the cores gives \(g=(0,2,1,2)\), with the same input fiber
histogram and input price. Its boundary is locally equivalent to
\(\Delta_3(2)\), of price 1. Since \((2/3)\log_2 3>1\), this proves a
strict difference between the boundary prices. Label ordering and padding are
therefore part of a boundary experiment's input; the boundary measurement is
not an invariant of an unlabeled finite map.

## Gram operators, arithmetic, and Hermitian checks

The counting Gram is \(P_fP_f^*=\operatorname{diag}(r_y)\), but taking a Gram
does not commute with the boundary. The same example gives

\[
(\partial P_f)(\partial P_f)^*
=\begin{pmatrix}2&1\\1&2\end{pmatrix},\qquad
\partial(P_fP_f^*)=2I_2.
\]

The original Gram has Smith factors \((1,1,2)\), hence cokernel torsion
\(\mathbb Z/2\). The displayed matrices have Smith factors \((1,3)\) and
\((2,2)\), hence torsion \(\mathbb Z/3\) and \((\mathbb Z/2)^2\).
Boundary therefore creates new Gram torsion at the prime 3 in this example;
fiber-size divisibility is not preserved. Similarly, the boundary
matrix for shape \((2,2)\) has Smith factor 1 and rank one over every tested
field, whereas its Gram has Smith factor 2 and becomes zero modulo two. The
study records ranks and Smith factors of both operators without identifying
these different invariants.

The exact Hodge identity and norm are checked against
[the boundary-spectrum note](../research/exact_boundary_spectrum.md). For
positive degree,

\[
\operatorname{spec}_{>0}(B_p^*B_p)=
\{2,\ldots,\min(k,p)+1\},\qquad
\|B_p\|_2^2=\min(k,p)+1.
\]

The script verifies an annihilating polynomial and all eigenspace dimensions
exactly, then compares the predicted norm with numerical Hermitian singular
values. This operator spectrum is different from Strassen's asymptotic
spectrum used for the Euclidean prices.

Seeded complex inputs check the face and boundary adjoint identities, the
dense-matrix adjoint, a positive Hermitian change of metric, and decrease of
boundary energy under a sufficiently small adjoint-gradient step. Matrix local
archimedean prices are recorded in natural logarithms and concern the
linearized boundary as a two-site matrix. They are separate from the
multipartite Choi price in base-two units.

Finally, `cobdry` is the alternating sum of degeneracies, not the Hermitian
boundary adjoint. On the scalar matrix \([1]\), the script records

\[
\operatorname{cobdry}([1])=
\begin{pmatrix}1&1\\1&1\end{pmatrix},\qquad
B_1^*([1])=
\begin{pmatrix}-1&0\\0&1\end{pmatrix}.
\]

Their matrix ranks are one and two.
