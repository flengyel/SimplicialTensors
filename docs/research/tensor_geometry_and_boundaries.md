# Tensor geometry of fibers and diagonal boundaries

Each face of a tensor acts separately on the factors. Their alternating sum can increase geometric price because all factors use the same face index. We compute the largest possible increase with auxiliary factors, determine the Euclidean and finite-place operator norms, and give an integral contraction of the ambient complex. For incidence tensors, even a permutation of the target labels can change the geometric price of the boundary.

## Finite fibers and their tensors

Let $\mathbb F$ be a field, let $f:X\to Y$ be a surjection of nonempty finite sets, and put $r_y=|f^{-1}(y)|$. Its incidence matrix $P_f:\mathbb F^X\to\mathbb F^Y$ and its relation tensor, with the core factor first, are

$$
(P_f)_{y,x}=[f(x)=y],
\qquad
T_f=\sum_{x\in X}e_{f(x)}\otimes e_x\otimes e_x.
$$

Over $\mathbb C$ with orthonormal coordinate bases, the counting Gram operator is $\Gamma_f=P_fP_f^*=\operatorname{diag}(r_y)$, where an asterisk denotes conjugate transpose. The groupoid $\mathcal G_f=X\times_Y X\rightrightarrows X$ is the disjoint union of the pair groupoids of the fibers. Each pair $(x,x')$ in a fiber gives the arrow $x'\to x$. These arrows multiply as matrix units, so

$$
\mathbb F[\mathcal G_f]\cong\prod_{y\in Y}\operatorname{Mat}_{r_y}(\mathbb F).
$$

The same blocks occur in an endomorphism construction for the Rational-Submonoid Hypergeometric Enumeration Conjecture (RSHEC) under the following hypotheses. Let $(U_x)_{x\in X}$ be objects of an $\mathbb F$-linear additive category. Suppose each scalar map $\mathbb F\to\operatorname{End}(U_x)$ is an isomorphism, objects in the same fiber are isomorphic, and Hom spaces between different fibers vanish. Choose an isomorphism $u_x:U_x\to V_{f(x)}$ to a representative of each fiber. For $f(x)=f(x')$ the map $u_x^{-1}u_{x'}:U_{x'}\to U_x$ represents the matrix unit $(x,x')$ in $\operatorname{End}(\bigoplus_x U_x)$. Composition cancels the two middle isomorphisms, giving the displayed product algebra.

Place the three factors of the relation tensor and of the multiplication tensor at points $A,B,C$ of a Euclidean plane, with $A$ the core site for $T_f$. Denote the multiplication tensor of an algebra $R$ by $\mu_R\in R^*\otimes R^*\otimes R$. Write $G$ for geometric price in base-two units, $W$ for the normalized mean width of the sites, and $d=|B-C|$. The shared-label and direct-sum rules in [Euclidean geometry in the asymptotic spectrum of tensors, Theorem 1.1](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf) give

$$
G(T_f)=W\log_2\sum_y r_y^{d/W},
\qquad
G(\mu_{\mathbb F[\mathcal G_f]})=W\log_2\sum_y r_y^2
\quad(W>0).
\tag{1}
$$

At $y$ the relation tensor has a core vector and a wire $\sum_{j=1}^{r_y}e_j\otimes e_j$ between $B$ and $C$. Multiplication of matrix units pairs three independent indices, one on each side of the triangle. The three wires have total length $2W$. The direct-sum rule gives (1) because the fibers occupy separate blocks at every site. When two sites coincide, projecting the grouped factors onto the matching fiber blocks and including them back removes only unused coordinates. If all three sites coincide, both nonzero tensors have price zero. The [fiber enumeration study](../experiments/fiber_enumeration_geometry.md) develops the counting examples and arithmetic Gram invariants.

## Geometric conventions

A placed tensor has finite-dimensional factors assigned to sites. Factors at the same site can be grouped, and a local map acts on all factors at one site. For a finite nonempty set of sites $S\subset\mathbb R^2$, define

$$
W(S)=\sqrt{2\pi}\,\mathbb E\max_{x\in S}\langle x,g\rangle,
\qquad g\sim N(0,I_2).
$$

This normalization gives $W(\{x,y\})=|x-y|$. For three sites it is half the perimeter, including a degenerate triangle.

The functional $G$ is invariant under nonzero scalar multiplication, additive under tensor product, and nonincreasing under local linear maps. For the shared-label tensor

$$
\Delta_S(q)=\sum_{j=1}^q\bigotimes_{x\in S}e_j
$$

it satisfies $G(\Delta_S(q))=W(S)\log_2q$. In a direct sum on $S$, the summands occupy separate coordinate blocks at every site of $S$. For $W(S)>0$ the rule is

$$
G\left(\bigoplus_j U_j\right)
=W(S)\log_2\sum_j2^{G(U_j)/W(S)}.
$$

At width zero this rule is the maximum. The zero tensor has value $-\infty$. In the arithmetic comparison below, $H=(\ln2)G$ uses natural logarithms.

## Faces, degeneracies, and the diagonal boundary

Fix an integer $k\ge1$ and nonnegative integer offsets $c_1,\ldots,c_k$ with $\min_a c_a=0$. In simplicial degree $p\ge0$, set

$$
C_p=\bigotimes_{a=1}^k\mathbb F^{p+1+c_a}.
$$

For $0\le i\le p$, the diagonal face $d_i:C_p\to C_{p-1}$ deletes coordinate $i$ along every axis. For $p\ge1$, the diagonal boundary is

$$
B_p=\sum_{i=0}^p(-1)^i d_i.
\tag{2}
$$

Use the unaugmented convention $C_{-1}=0$ and $B_0=0$. In the array implementation, a degree-zero boundary has an empty output because at least one resulting axis has length zero. The face identities imply $B_{p-1}B_p=0$.

For fixed $i$, write $D_{a,i}:\mathbb F^{p+1+c_a}\to\mathbb F^{p+c_a}$ for deletion on axis $a$. Then $d_i=\bigotimes_aD_{a,i}$ is a product of local maps, so $G(d_iT)\le G(T)$. A diagonal degeneracy $s_i$ duplicates coordinate $i$ on every axis. It too is a product of local maps, and $d_i s_i=1$. Consequently $G(s_iT)=G(T)$.

The common index $i$ in (2) coordinates the choice of deletion across the sites. The matrix operations `hbdry` and `vbdry` in [tensor_ops.py](../../src/simplicial_tensors/tensor_ops.py) apply an alternating deletion map to just the row factor or just the column factor. Each is a single local map and cannot increase $G$.

The diagonal lift

$$
\mathcal D:\operatorname{Mat}_{q\times N}(\mathbb F)
\longrightarrow
\mathbb F^q\otimes\mathbb F^N\otimes\mathbb F^N,
\qquad
\mathcal D(M)_{y,x,x'}=M_{y,x}\delta_{x,x'},
$$

commutes with every diagonal face because deleting the same coordinate from both object axes preserves equality of their remaining indices. Hence

$$
d_i\mathcal D(M)=\mathcal D(d_iM),
\qquad
B\mathcal D(M)=\mathcal D(BM).
\tag{3}
$$

Along fixed offsets, $\mathcal D$ is therefore a map of the unnormalized chain complexes. It also restricts to the Moore subspaces $N_p=\bigcap_{i=1}^p\ker d_i$ and commutes with their differential $d_0$. It need not commute with degeneracies. Duplicating an object coordinate can create entries between the two copies, whereas $\mathcal D(s_iM)$ still has equal object indices.

The normalization projection and the quotient by degenerate tensors consequently require a different comparison. For an explicit failure, let $u=(1,1)$ and $M=u\otimes u$. This matrix is the degeneracy of the one-entry matrix $(1)$, whereas $\mathcal D(M)$ is not a multiple of the sole degree-one degeneracy $u^{\otimes3}$. Moreover, the degree-one Moore projection $\Pi_1=1-s_0d_1$ satisfies

$$
\Pi_1M=0,\qquad
\Pi_1\mathcal D(M)=\mathcal D(M)-u^{\otimes3}\ne0.
$$

## The operator tensor of the boundary

The linear operation $B_p$ itself is a placed tensor if each input dual is grouped with its corresponding output. Its operator tensor is

$$
\mathcal B_p
=\sum_{i=0}^p(-1)^i\bigotimes_{a=1}^k D_{a,i}
\in
\bigotimes_{a=1}^k
\operatorname{Hom}
\left(\mathbb F^{p+1+c_a},\mathbb F^{p+c_a}\right).
\tag{4}
$$

We call this rearrangement of the coefficients of $B_p$ its Choi tensor. We use no normalization.

**Proposition 1.** Let $k,p\ge1$ be integers, and let $c_1,\ldots,c_k$ be nonnegative integers with minimum zero. Place the $a$th input and output factors at the same site $x_a$, and put $S=\{x_a:1\le a\le k\}$. The operator tensor $\mathcal B_p$ and $\Delta_S(p+1)$ are local restrictions of each other. Consequently

$$
G(\mathcal B_p)=W(S)\log_2(p+1).
\tag{5}
$$

**Proof.** The deletion matrices $D_{a,0},\ldots,D_{a,p}$ are linearly independent. More precisely, if

$$
M=\sum_{i=0}^p t_iD_{a,i},
$$

then their coefficients are recovered by

$$
t_0=M_{0,1},\qquad
t_j=M_{j,j+1}-M_{j-1,j}\quad(1\le j<p),
\qquad
t_p=M_{p-1,p-1}.
\tag{6}
$$

The entry $M_{j,j+1}$ is the prefix sum $t_0+\cdots+t_j$, and $M_{p-1,p-1}$ receives a contribution only from $D_{a,p}$. All entries in (6) exist for every allowed offset. Thus the map $e_i\mapsto D_{a,i}$ has an integral linear left inverse. On one axis multiply both the image of $e_i$ and the $i$th coefficient extractor by $(-1)^i$. The maps now send the shared label to (4), and their left inverses recover it since $(-1)^{2i}=1$.

If several axes occupy the same site, the family $\bigotimes_{a:x_a=x}D_{a,i}$ remains independent. Coefficient extraction on one axis, and linear functionals taking value one on every $D_{a,i}$ on the other axes, give a left inverse. Such integral functionals are obtained by summing the coefficient extractors in (6). Grouping therefore replaces the axis list by its set of sites $S$. The shared-label formula proves (5). $\square$

The same argument applies to the alternating degeneracy operator `cobdry`. For its one-axis duplication matrices $S_i$, the entry at row $j+1$, column $j$ of $\sum_i t_iS_i$ is $\sum_{i\le j}t_i$. Consecutive differences recover all coefficients. Its operator tensor is therefore locally equivalent to $\Delta_S(p+1)$, now also in degree zero.

### Sharpness when auxiliary factors are allowed

For an operation $L$, define its uniform geometric increase as the supremum of

$$
G((L\otimes1)U)-G(U)
$$

over nonzero inputs $U$, allowing arbitrary additional tensor factors on which $L$ acts as the identity.

**Proposition 2.** Under the hypotheses of Proposition 1, the uniform geometric increase of $B_p$ is exactly $W(S)\log_2(p+1)$.

**Proof.** Contracting $U\otimes\mathcal B_p$ at each site implements $B_p$ on the input factors. Each contraction is local, so additivity and monotonicity give the upper bound.

For equality, introduce at each site an auxiliary copy of the input dual and use the input

$$
\Omega=\bigotimes_{a=1}^k
\left(\sum_{j=0}^{p+c_a}e_j\otimes e_j^*\right).
$$

Each parenthesis is a nonzero vector entirely at one site, hence has geometric value zero. Applying $B_p$ to the original input factors and leaving the auxiliary factors unchanged produces $\mathcal B_p$. Equation (5) attains the bound. $\square$

The operation in this proof acts on the original input factors. Regrouping an input with an auxiliary factor and then calling the array boundary on the enlarged axis would define a different operation.

Even without auxiliary factors, a boundary can increase geometric value. On a tensor with $k\ge2$ axes of length three,

$$
B_2(e_1^{\otimes k})
=e_0^{\otimes k}+e_1^{\otimes k}.
$$

The input is a product tensor of value zero, while the output has value $W(S)$ when the sites are not all equal. Rescaling $B_2$ to operator norm one leaves this geometric example unchanged, because $G$ ignores nonzero scalar factors. A contraction for a Hilbert norm therefore need not be local for tensor geometry.

## Exact Euclidean and finite-place norms

Give each coordinate basis its orthonormal Hermitian metric, and write $B_p^*$ for the adjoint. The [spectrum of the diagonal tensor boundary](exact_boundary_spectrum.md) is

$$
\operatorname{spec}_{>0}(B_p^*B_p)
=\{2,\ldots,\min(k,p)+1\},
\qquad p\ge1.
\tag{7}
$$

In particular,

$$
\|B_p\|_2=\sqrt{\min(k,p)+1}.
\tag{8}
$$

To prove (7), group coordinate vectors by their equality pattern, the order of their active labels, and their tail labels. A label at most $p$ is active. Record each larger label relative to $p+1$. At least one axis has length $p+1$, so every vector has an active label. If there are $r$ distinct active labels, let $g_0,\ldots,g_r$ count unused active labels in the gaps before, between, and after them. Changing the sign of that basis vector by

$$
(-1)^{\sum_{j=0}^r jg_j}
$$

identifies the differential in this summand with the tensor-product differential of $K^{\otimes(r+1)}$, shifted in degree by $r-1$. Here $K_j=\mathbb C$ for $j\ge0$ and $K_j=0$ for $j<0$. The differential out of nonnegative degree $j$ is the identity for odd $j$ and zero for even $j$.

Indeed, a face deleting an occupied label kills the coordinate vector. All deletions in gap $j$ give the same vector with $g_j$ decreased by one. Their alternating signs cancel when $g_j$ is even. When it is odd, the first deletion has index $j+\sum_{i<j}g_i$, so the sum of the signs is $(-1)^{j+\sum_{i<j}g_i}$. The change of basis contributes $(-1)^j$, leaving the tensor-product sign $(-1)^{\sum_{i<j}g_i}$.

The full Hodge operator of $K$ is the identity. Cross terms cancel in a tensor product, so the full Hodge operator on this pattern summand is $(r+1)I$. Equivalently, for a coordinate unit $e_m$,

$$
\left(B_p^*B_p+B_{p+1}B_{p+1}^*\right)e_m
=(r(m)+1)e_m,
\qquad
r(m)=|\{m_a:m_a\le p\}|.
\tag{9}
$$

The lower and upper Hodge operators have product zero. On the summand in (9), the lower operator can consequently have only the eigenvalues zero and $r+1$. It is nonzero in degree $p$ exactly when $1\le r\le\min(k,p)$. At the minimal degree $r-1$ all gaps are empty. In every higher degree one can choose a gap of size one and place the remaining unused labels in another gap. Each such $r$ occurs by assigning $r$ distinct active labels to $r$ axes and repeating one of them on any remaining axes. This proves (7), including sharpness of (8).

At a finite place $v$ of a number field, give arrays the maximum coefficient norm and linear maps the corresponding operator norm. Then

$$
\|B_p\|_v=1\qquad(p\ge1).
\tag{10}
$$

To prove this, fix an input coordinate $u$ and an output coordinate $w$. A deletion index $i$ contributes to the matrix entry $(B_p)_{w,u}$ only if, for every axis $a$, either

$$
w_a=u_a\ \text{ and }\ i>u_a,
\qquad\text{or}\qquad
w_a=u_a-1\ \text{ and }\ i<u_a.
$$

The contributing indices form an interval of integers inside $\{0,\ldots,p\}$. Their alternating sum is zero or $\pm1$. Every matrix entry of $B_p$ is therefore zero or a unit integer. The entry from $u=(1,\ldots,1)$ to $w=(0,\ldots,0)$ is uniquely contributed by $i=0$ and equals one, proving (10).

### Arithmetic local bounds

Let $K$ be a totally imaginary number field and let $\lambda>0$. Choose the geometric functional $H$ and the distributions of local functionals supplied by [Adelic comparison for tensors and Hodge filtrations, Theorem A.1](https://github.com/openai/math/blob/main/preprints/Adelic-comparison-for-tensors-and-Hodge-filtrations-December-11-2026/paper.pdf). In this subsection put $G=H/\ln2$. The restriction proof of Proposition 2 applies to this choice, so the uniform increase in $H$ is $W(S)\ln(p+1)$.

Let $P_{v,\lambda}$ be any functional in the support at the place $v$. Part 4 bounds the uniform increase under a $K$-linear operation $L$ by its uniform increase in $H$ plus $\lambda\ln\|L\|_v$. Thus for $p\ge1$ and every nonzero placed input $U$ over $K_v$, allowing arbitrary auxiliary factors on which $B_p$ acts as the identity, equations (8) and (10) give the following bounds. Here $P_{\infty,\lambda}$ denotes a supported functional at any archimedean place, and all logarithms are natural.

$$
\begin{aligned}
P_{\infty,\lambda}((B_p\otimes1)U)
&\le P_{\infty,\lambda}(U)
+W(S)\ln(p+1)
+\frac{\lambda}{2}\ln(\min(k,p)+1),\\
P_{v,\lambda}((B_p\otimes1)U)
&\le P_{v,\lambda}(U)+W(S)\ln(p+1)
\qquad(v\text{ finite}).
\end{aligned}
\tag{11}
$$

These inequalities use the global operator norm of $B_p$. Tensoring it with an identity does not change either the Euclidean or the maximum-norm operator norm. The geometric increase and the operator norm in (11) are individually sharp. Their combined contribution gives an upper bound for the local increase. Degree zero has $B_0=0$ and is excluded from these nonzero-operator formulas.

## Hermitian metrics, averaging, and Gram operators

A positive Hermitian form $h$ on a complex space of sites gives the real Euclidean inner product $\operatorname{Re}h$, with unchanged distances. This extends the Euclidean site geometry by realification. An invertible change at one site leaves $G$ unchanged. Adjoints and singular values also require a choice of Hermitian metric on the coefficient spaces.

For a matrix $M:V\to W$, let $A$ and $C$ be the positive Hermitian Gram matrices of its domain and codomain bases. The adjoint and operator norm are

$$
M^\dagger=A^{-1}M^*C,
\qquad
\|M\|_{A,C}
=\|C^{1/2}MA^{-1/2}\|_2.
\tag{12}
$$

Thus the canonical complex extension of (7) has the same spectrum as the real operator. Changing the metrics generally changes both that spectrum and the finite polynomial formulas based on it. For tensor-product metrics, (12) applies with $A$ and $C$ equal to the respective products of the axis metrics.

For a finite map, suppose the squared norms of the coordinate vectors are $a_x>0$ on $X$ and $b_y>0$ on $Y$, with distinct coordinate vectors orthogonal. Then

$$
P_fP_f^\dagger
=\operatorname{diag}\left(
b_y\sum_{f(x)=y}a_x^{-1}
\right).
\tag{13}
$$

Choosing $a_x=1/w_x$ and $b_y=1$ makes (13) enumerate positive masses $w_x$ in each fiber. For a surjection of nonempty finite sets, every $r_y$ is positive. With the counting metrics, the operator

$$
E_f=P_f^*\Gamma_f^{-1}P_f
$$

is the orthogonal projection onto functions constant on each fiber. It replaces their values by the fiber average. Its Euclidean norm is one. At a finite place, its nonzero entries are $1/r_y$, so its maximum-norm operator norm is $\max_y|r_y|_v^{-1}$. Averaging is therefore contractive in the counting Hilbert norm but can introduce arithmetic denominators.

The archimedean matrix functional in Theorem A.1 detects these metrics. For a matrix with positive singular values $\sigma_j$ and two sites separated by $\ell\ge0$, put $s=\lambda/2$. Unitary invariance and the direct-sum rule give

$$
P_{\infty,\lambda}(M)
=(\ell+s)\ln\sum_j\sigma_j^{\lambda/(\ell+s)}.
\tag{14}
$$

For counting incidence matrices, $\sigma_y=\sqrt{r_y}$. Writing $Z_f(t)=\sum_y r_y^t$, we obtain

$$
P_{\infty,\lambda}(P_f)=(\ell+s)\ln Z_f\left(\frac{s}{\ell+s}\right).
$$

The exponent is one at $\ell=0$ and strictly between zero and one at positive distance. Independent changes of the metrics at the infinite places can invalidate the adelic comparison without a metric-degree adjustment. Even a one-dimensional vector with norm $c<1$ at every infinite place and norm one at every finite place has negative total log norm.

### Boundary and Gram formation

Gram formation does not commute with the diagonal boundary. For

$$
P=\begin{pmatrix}1&1&0\\0&0&1\end{pmatrix},
$$

the actual deletion convention gives

$$
BP=(-1,1),\qquad
B(PP^*)=(-1),\qquad
(BP)(BP)^*=(2).
\tag{15}
$$

In particular, a diagonal boundary need not preserve positive semidefiniteness. Fiber averaging also need not be a map of chain complexes. In the one-axis degrees one and zero, take

$$
B_1=(-1,1),\qquad
E_1=\frac12\begin{pmatrix}1&1\\1&1\end{pmatrix},
\qquad E_0=(1).
$$

Then $B_1E_1=0$ while $E_0B_1=B_1$. Compatibility requires the degreewise identities $B_pE_p=E_{p-1}B_p$. Orthogonality alone does not imply them.

The alternating sum `cobdry` of duplication maps differs from the Hermitian adjoint of the boundary. On a one-entry vector, `cobdry` sends $(1)$ to $(1,1)$, whereas $B_1^*(1)=(-1,1)$. The implementation [bdry_adjoint](../../src/simplicial_tensors/adjoint_ops.py) uses alternating zero insertions, as required by the adjoint identity.

## Dependence on the ordered presentation

The geometric formulas (1) depend on fiber cardinalities. A diagonal boundary additionally uses the coordinate order and the simplicial degree.

For an example over $\mathbb Q$ or $\mathbb C$ where the geometric value of the boundary itself changes, take $X=\{0,1,2,3\}$ and $Y=\{0,1,2\}$, and list the values of two functions in source order:

$$
f=(0,1,2,1),\qquad g=(0,2,1,2).
$$

These functions differ only by interchanging the core labels 1 and 2. Their relation tensors are locally isomorphic and have the same geometric value. Direct deletion gives

$$
BP_f=\begin{pmatrix}1&0&1\\0&1&1\end{pmatrix},
\qquad
BP_g=\begin{pmatrix}0&1&0\\1&0&0\end{pmatrix}.
\tag{16}
$$

By (3), the tensor $BT_g$ is a shared label of size two, with unused coordinates. Its value is $W$. Contracting the core of $BT_f$ by the functional $(1,1)$ produces the object wire $\operatorname{diag}(1,1,2)$, which has rank three. At an equilateral placement, where $d=2W/3$,

$$
G(BT_f)\ge\frac{2W}{3}\log_2 3>W=G(BT_g)
\qquad(W>0).
$$

This proves order dependence of the geometric boundary value, without an algorithm for arbitrary tensor spectral values.

The third column of $BP_f$ in (16) has two nonzero entries, so $BT_f$ is a diagonal lift but is no longer a function-relation tensor. Its Gram arithmetic changes as well:

$$
\Gamma_f=\operatorname{diag}(1,2,1),\qquad
(BP_f)(BP_f)^*=
\begin{pmatrix}2&1\\1&2\end{pmatrix},
\qquad
B\Gamma_f=2I_2.
$$

The initial Gram matrix has cokernel $\mathbb Z/2$. The Gram matrix of the boundary has Smith factors $(1,3)$ and cokernel $\mathbb Z/3$.

Zero padding changes the degree even though it is a local split injection. For example,

$$
B_1(1,1)=0,\qquad B_2(1,1,0)=(1,1).
$$

Consequently a boundary analysis of fiber data must specify its ordered incidence presentation and its grading.

## Integral contraction and genuine homology

The full ambient complex has an integral contraction. Let $h_p:C_p\to C_{p+1}$ shift every coordinate up by one, inserting zero hyperplanes at coordinate zero. This is the coordinate inclusion $d_0^*$. It satisfies

$$
d_0h_p=1,\qquad d_ih_p=h_{p-1}d_{i-1}\quad(i\ge1),
$$

and hence

$$
B_{p+1}h_p+h_{p-1}B_p=1.
\tag{17}
$$

For degree zero, put $h_{-1}=0$. The other face of $h_0$ is zero because an axis of $C_0$ has length one, so (17) also holds there.

All matrices in (17) are integral. Thus the full ambient complex is exact over $\mathbb Z$ and after reduction modulo every prime. Its boundary images are saturated since $\operatorname{im}B_p=\ker B_{p-1}$ is the kernel of a map between free abelian groups. Every nonzero Smith invariant of $B_p$ is therefore one.

Gram cokernels can nevertheless have torsion. The smallest example is $B_1=(-1,1)$, which is surjective over $\mathbb Z$, while $B_1B_1^*=(2)$ has cokernel $\mathbb Z/2$. After reduction modulo two, that full Hodge operator is zero although the chain complex is still exact. More generally, (9) can acquire a kernel modulo a prime dividing $r(m)+1$. Such modular Hodge kernels do not compute homology by the positive-definite Hodge argument.

A subcomplex or a quotient can have nonzero homology because the contraction $h$ need not preserve its defining subspaces or relations. For these complexes, integral homology requires the integral chain lattices and their differentials. Recomputing an image-generated complex separately over $\mathbb Q$ and $\mathbb F_\ell$ need not compute the reduction of a fixed lattice. For example, the lattice generated by the coordinate vector $(2)$ is $2\mathbb Z$, whose tensor product with $\mathbb F_2$ has dimension one. Reducing its displayed generator inside the ambient coordinate space gives zero.

The [integral homology note](integral_tensor_generated_homology.md) gives
the lattice construction, the exact sequence measuring the difference
between the reductions, and the relative horn calculation. Its compression
theorem applies to both incidence matrices and relation tensors.

### Metrics on generated complexes

The exact APIs [generated_chain_complex](../../src/simplicial_tensors/tensor_chain_complex.py) and [generated_homology](../../src/simplicial_tensors/homology.py) compute over $\mathbb Q$ or a prime field. Their normalized differential is $d_0$ on the Moore subspace $\bigcap_{i=1}^p\ker d_i$. Moore normalization is an algebraic projection onto that subspace. The orthogonal cycle projection in [adjoint_ops.py](../../src/simplicial_tensors/adjoint_ops.py) instead projects onto $\ker B_p$.

For a genuine subcomplex over $\mathbb C$, let $L_p$ be a full-column-rank matrix lifting its chosen coordinates into an ambient orthonormal basis. Its induced metric is

$$
A_p=L_p^*L_p.
$$

If $D_p$ is its differential matrix, the adjoint in that induced metric is

$$
D_p^\dagger=A_p^{-1}D_p^*A_{p-1}.
\tag{18}
$$

Using $D_p^*$ alone would instead declare the chosen chain coordinates orthonormal.

For a quotient, let $R_p$ have independent columns spanning the relation subspace and let the columns of $L_p$ represent a basis of the quotient. Their independence modulo the relations means $\operatorname{rank}[R_p\ L_p]=\operatorname{rank}R_p+\operatorname{cols}L_p$. The quotient metric is

$$
A_p=L_p^*
\left(I-R_p(R_p^*R_p)^{-1}R_p^*\right)L_p.
\tag{19}
$$

Formula (19) measures the shortest representative of each class. It requires the relation subspace as well as the chosen lifts. The stored lifts of a quotient complex need not intertwine a separate ambient differential, and lifts alone do not recover this quotient metric.

## Distinguishing partitions by positive integer weights

The [partition-weight note](partition_weight_minima.md) applies the same block-algebra construction to all set partitions of a fixed finite set. It minimizes the total positive integer weight subject to distinct sums of squared block sums, proves the reductions used in the exhaustive search, and derives the corresponding single Euclidean tensor measurement. The [experiment guide](../experiments/partition_weight_minima.md) records the seven exact minima and the bounds for eight elements.

## Computation

The reusable constructions are in [tensor_geometry.py](../../src/simplicial_tensors/tensor_geometry.py). They include finite-fiber tensors and Gram operators, their closed geometric price formulas, exact ranks and Smith invariants, Hermitian adjoints and singular values, and dense reference matrices for the existing boundary. The price routines evaluate closed formulas for the specified tensor families.

The [boundary study](../experiments/tensor_boundary_geometry.md) checks (9) and (17) on seven shapes, tests the operator tensor and norm formulas in positive degree, and computes (15)–(16). The [fiber study](../experiments/fiber_enumeration_geometry.md) computes the enumerations and their Gram invariants. For finite spectral filters, see the [exact spectrum note](exact_boundary_spectrum.md) and [adjoint_ops.py](../../src/simplicial_tensors/adjoint_ops.py).

## References

- OpenAI, [Euclidean geometry in the asymptotic spectrum of tensors](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf), November 24, 2026. The placed-tensor functional and its Euclidean shared-label rule supply the geometric identities.
- OpenAI, [Adelic comparison for tensors and Hodge filtrations](https://github.com/openai/math/blob/main/preprints/Adelic-comparison-for-tensors-and-Hodge-filtrations-December-11-2026/paper.pdf), manuscript dated December 9, 2026, Theorem A.1. Its local operator comparison supplies (11) and its archimedean direct-sum rule supplies (14).
- OpenAI, [Arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf), manuscript dated December 9, 2026. This develops the integral tensor framework underlying the arithmetic comparison.
