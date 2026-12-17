# Fiber enumeration, Hermitian masses, and integral multiplicities

The [experiment](../../experiments/fiber_enumeration_geometry.py) constructs the
fibers behind OEIS A289587 and checks their tensor and arithmetic refinements.
All permutation counts come from finite objects. The displayed generating
functions supply independent coefficient checks and explanations of the results.

## Objects and maps

Let \(\mathcal A_n\) be the permutations of length \(n\) avoiding the classical
pattern \(321\) and the mesh pattern

\[
(12,\{(0,1),(0,2),(1,0),(1,2),(2,1)\}).
\]

This is mesh label 174. Its inverse has label 234 and the same enumeration.
The original [OEIS entry](https://oeis.org/A289587) gives the sequence.
Petar Kozomora's [A proof of the conjectured generating function of OEIS
A289587](https://oeis.org/A289587/a289587.pdf), December 2026, Lemmas 4–5 and
7–8 in §§4–5, supplies the component characterization and run compression
used here.

A left-to-right maximum is *linked* when the next entry is the next larger
value. Let \(\mathcal J\) consist of indecomposable \(321\)-avoiders of length
at least two having no such linked pair. Let
\(\mathcal B=\operatorname{Seq}(\mathcal J)\), where concatenation means direct
sum of permutations. Write \(J(x)=\sum_{n\ge0}j_nx^n\) and
\(B(x)=1/(1-J(x))=\sum_{n\ge0}b_nx^n\) for their counting series, and put
\(a_n=|\mathcal A_n|\).

Every element of \(\mathcal A\) has a unique direct-sum decomposition with
components in \(\mathcal J\) and at most one singleton. Delete that singleton
when present. At a fixed length this defines

\[
d_n:\mathcal A_n\longrightarrow\mathcal B_n\sqcup\mathcal B_{n-1}.
\]

The convention is \(\mathcal B_{-1}=\varnothing\). The fiber over
\(\beta\in\mathcal B_n\) has cardinality one. Over a core
\(\beta\in\mathcal B_{n-1}\) with \(k\) indecomposable components, it has
cardinality \(k+1\), since the singleton can occupy any of the component gaps.
Unique direct-sum decomposition distinguishes the resulting permutations.

For example, the core \(2143=21\oplus21\) has three length-five lifts:

\[
13254,\qquad21354,\qquad21435.
\]

### Compression of indecomposable permutations

The script also compresses every maximal consecutive increasing run of
left-to-right maxima to its first entry, then standardizes. For an
indecomposable \(321\)-avoider of length at least two the result is a member
\(\beta\in\mathcal J\). If \(|\beta|=m\) and \(\beta\) has \(\ell\)
left-to-right maxima, the length-\(n\) fiber has size

\[
\binom{n-m+\ell-1}{\ell-1}.
\]

Its elements correspond to positive run lengths \(r_1,\ldots,r_\ell\) with
\(\sum r_i=n-m+\ell\). The experiment verifies these fiber cardinalities
against all indecomposable permutations generated at each length.

Compression of an arbitrary \(321\)-avoider need not yield a mesh avoider:
\(1324=1\oplus21\oplus1\) is already run-free but has two singleton
components. The experiment keeps compression and singleton deletion as
separate maps.

## Geometric moments

For a finite surjection \(f:X\to Y\), put \(r_y=|f^{-1}(y)|\) and

\[
T_f=\sum_{x\in X}e_{f(x)}\otimes e_x\otimes e_x,
\qquad Z_f(\alpha)=\sum_y r_y^\alpha.
\]

The tensor is a direct sum, over \(y\), of a scalar factor and an identity
matrix of size \(r_y\). With normalized mean width one and distance
\(\alpha\in[0,1]\) between the two fine-data sites, the Euclidean-price rules
give \(\log_2 Z_f(\alpha)\). This uses the direct-sum and wire rules of
[Euclidean geometry in the asymptotic spectrum of tensors, Theorem 1.1](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/build/intro.tex).
The calculation is explicit for these block tensors. It does not compute a
spectral point on arbitrary tensors.

For singleton deletion,

\[
Z_n(\alpha)=b_n+\sum_{k\ge0}(k+1)^\alpha[x^{n-1}]J(x)^k,
\]

and hence

\[
\sum_{n\ge0}Z_n(\alpha)x^n
=B(x)+x\sum_{k\ge0}(k+1)^\alpha J(x)^k.
\]

The endpoints are \(Z_n(0)=b_n+b_{n-1}\) and \(Z_n(1)=a_n\).
Integer moments are stored exactly. The fractional moments and prices are
stored as floating-point evaluations of their explicit formulas.

Two further examples have fiber sizes \((4,1,1)\) and \((2,2,2)\).
Both relation tensors have flattening ranks \((3,6,6)\), but their
\(2/3\)-moments are respectively \(4^{2/3}+2\) and \(3\cdot2^{2/3}\).
The script checks the ranks by exact matrix algebra.

## Hermitian masses

For incidence \(M_{yx}=1_{f(x)=y}\) and complex amplitudes \(w_x\), form
\(M_w=M\operatorname{diag}(w_x)\). Then

\[
M_wM_w^*=\operatorname{diag}\left(\sum_{x\in f^{-1}(y)}|w_x|^2\right).
\]

The exact example has labels \((0,0,1,1,1)\) and amplitudes
\((1,-1,1,i,2)\). Its fiber cardinalities are \((2,3)\), its amplitude
sums are \((0,3+i)\), and its Hermitian masses are \((2,6)\).
The normalized coarse masses are \((1/4,3/4)\). The count is five and the
total Hermitian mass is eight. These quantities are recorded separately.

The script verifies with Gaussian integers and rational arithmetic that

\[
P=M_w^*(M_wM_w^*)^{-1}M_w
\]

is Hermitian and idempotent and that \(M_wP=M_w\). The library's positive
`weights` argument means atom masses \(|w_x|^2\), rather than amplitudes.

## Integral multiplicities and prime torsion

For unweighted incidence define

\[
G_f=M_fM_f^{\mathsf T}=\operatorname{diag}(r_y),
\qquad C_f=\operatorname{coker}G_f
\cong\bigoplus_y\mathbb Z/r_y\mathbb Z.
\]

The report distinguishes the displayed cyclic summands from the Smith
invariant factors. For instance, the length-five fiber histogram is
\(1^9,2^3,3^1\), whereas the Smith diagonal is \(1^{10},2^2,6^1\).
Both describe a torsion group of order 24 and exponent 6.

Write \(c_{m,k}=[x^m]J(x)^k\). For singleton deletion,

\[
C_n\cong\bigoplus_{k\ge0}
\left(\mathbb Z/(k+1)\mathbb Z\right)^{c_{n-1,k}}.
\]

Negative coefficient indices have value zero; in particular \(C_0=0\).

For a prime \(p\) and \(j\ge1\), put
\(\tau_{p,j}(n)=\dim_{\mathbb F_p}(p^{j-1}C_n/p^jC_n)\).
One cyclic summand contributes exactly when \(p^j\mid k+1\), so

\[
\sum_{n\ge0}\tau_{p,j}(n)x^n
=\frac{xJ(x)^{p^j-1}}{1-J(x)^{p^j}}.
\]

For \(j=1\) this also counts the nullity of \(G_n\) modulo \(p\).
The coefficient recurrence and the observed fiber cardinalities give
independent finite computations of these values.

Because \(J(x)=x^2+\cdots\), the first element of order \(p^j\) occurs at
\(n=2p^j-1\). Every allowed component count occurs: the permutation
\(m12\cdots(m-1)\) belongs to \(\mathcal J_m\) for every \(m\ge2\).
It follows that

\[
\exp C_n=
\operatorname{lcm}\left(1,2,\ldots,\left\lfloor\frac{n+1}{2}\right\rfloor\right)
\quad(n\ge1).
\]

This is also the least positive integer clearing the denominators of the
orthogonal averaging projector
\(M_f^{\mathsf T}G_f^{-1}M_f\).
The torsion describes fiber multiplicities; it does not give the prime
factorization of \(a_n\). Already \(a_3=3\), whereas
\(C_3\cong\mathbb Z/2\mathbb Z\).

At two sites a unit distance apart, the local-price rules of
[Adelic comparison for tensors and Hodge filtrations, Theorem A.1](https://github.com/openai/math/blob/main/preprints/Adelic-comparison-for-tensors-and-Hodge-filtrations-December-11-2026/build/main.tex)
give, with \(\lambda=2\),

\[
P_{\infty,2}(G_f)=2\log\sum_y r_y,
\qquad P_{p,2}(G_f)=\log\sum_y p^{-2v_p(r_y)}.
\]

These logarithms are natural, unlike the binary logarithm of the Euclidean
price above. The report evaluates these formulas and separately records the
exact prime valuations and torsion layers. A single local price at a fixed
\(\lambda\) need not recover the entire valuation profile.

## A finite occupancy-profile example

For a small example relevant to profile enumeration, consider all functions
\([m]\to[n]\) with fiber sizes at most three. Let \(\nu_s\) be the number
of target labels with fiber size \(s\). Forgetting the function while retaining
\(\nu=(\nu_0,\nu_1,\nu_2,\nu_3)\) has fiber size

\[
\frac{n!\,m!}{\prod_{s=0}^3\nu_s!\;\prod_{s=0}^3(s!)^{\nu_s}}.
\]

First assign sizes to the labeled targets, then distribute the labeled domain
among those targets. These two choices give the two multinomial factors.
For \(m=6,n=4\), the program enumerates all \(4^6\) functions and retains
3,480 of them. The five profile fibers are:

| \(\nu\) | Fiber size | \(p=\nu_2+3\nu_3\) |
|---|---:|---:|
| \((0,2,2,0)\) | 1,080 | 2 |
| \((0,3,0,1)\) | 480 | 3 |
| \((1,0,3,0)\) | 360 | 3 |
| \((1,1,1,1)\) | 1,440 | 4 |
| \((2,0,0,2)\) | 120 | 6 |

For fixed \(m,n,p\), setting \(j=\nu_3\) leaves
\(\nu_2=p-3j\), \(\nu_1=m-2p+3j\), and \(\nu_0=n-m+p-j\).
Thus a statistic fiber is a finite sum of the profile fibers; at \(p=3\)
the example has cardinality \(480+360=840\).
This checks an ordinary labeled-function profile map. It makes no claim
about the full RSHEC admissible term class or a nonrepresentation theorem.

## Reproduction and output

Run from the repository root with Python 3 and the project's NumPy, SymPy,
and SciPy dependencies installed:

```sh
PYTHONPATH=src python3 experiments/fiber_enumeration_geometry.py
```

The default output is
`experiments/results/fiber_enumeration_geometry/runs/latest/report.json`.
It records parameters, counts, moment evaluations, component and fiber
histograms, Smith invariants, prime layers, exact-check outcomes, and hashes
of the enumerated permutation sets. It has no timestamp or randomness;
identical arguments give identical bytes in the same software environment.

The default enumerates through length eight. An independent scan of all
permutations checks the raw 321 and mesh definitions through length seven.
Dense exact incidence, Gram, Smith-form, and averaging checks run through
length five. Larger levels use the explicit fiber diagonal and exact
integer invariant-factor calculations.
The retained [reference_n8.json](../../experiments/results/fiber_enumeration_geometry/reference_n8.json)
uses `--max-n 8 --mesh-max 8`, including the additional length-eight raw mesh
check shown in the command below.

| \(n\) | \(j_n\) | \(b_n\) | \(a_n\) |
|---:|---:|---:|---:|
| 0 | 0 | 1 | 1 |
| 1 | 0 | 0 | 1 |
| 2 | 1 | 1 | 1 |
| 3 | 1 | 1 | 3 |
| 4 | 3 | 4 | 6 |
| 5 | 7 | 9 | 18 |
| 6 | 19 | 27 | 47 |
| 7 | 53 | 76 | 139 |
| 8 | 153 | 227 | 405 |

To extend the raw mesh check by one length or select another output folder:

```sh
PYTHONPATH=src python3 experiments/fiber_enumeration_geometry.py \
  --max-n 8 --mesh-max 8 --primes 2 3 5 7 \
  --output-dir experiments/results/fiber_enumeration_geometry/runs/mesh8
```

The permitted bounds are `--max-n 0..12` and `--mesh-max 0..8`; a mesh check
never goes beyond the requested maximum length. The permutation generator
uses Catalan many objects, while the independent mesh check scans factorially
many permutations. The focused regression tests are:

```sh
python -m pytest -q tests/test_fiber_enumeration_geometry.py
```
