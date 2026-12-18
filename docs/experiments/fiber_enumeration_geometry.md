# Fiber enumeration, Hermitian masses, and integral multiplicities

The [experiment](../../experiments/fiber_enumeration_geometry.py) constructs the
fibers behind OEIS A289587 and checks their tensor and arithmetic refinements.
Singleton deletion and compression of increasing runs give two maps on
permutations. The sizes of their fibers determine the moments and integer
invariants computed here.

## Objects and maps

Let $\mathcal A_n$ be the permutations of length $n$ avoiding the classical
pattern $321$ and the mesh pattern

$$
(12,\{(0,1),(0,2),(1,0),(1,2),(2,1)\}).
$$

This is mesh label 174. Its inverse has label 234 and the same enumeration.
The original [OEIS entry](https://oeis.org/A289587) gives the sequence.
Petar Kozomora's [A proof of the conjectured generating function of OEIS
A289587](https://oeis.org/A289587/a289587.pdf), December 2026, Lemmas 4–5 and
7–8 in §§4–5, supplies the component characterization and run compression
used here.

A left-to-right maximum is an entry larger than all preceding entries.
In a permutation $\pi$, positions $i,i+1$ are *linked* if $\pi(i)$ is a left-to-right maximum and
$\pi(i+1)=\pi(i)+1$. Let $\mathcal J$ consist of indecomposable $321$-avoiders of length
at least two having no such linked pair. Let
$\mathcal B=\operatorname{Seq}(\mathcal J)$, where concatenation means direct
sum of permutations. Write $J(x)=\sum_{n\ge0}j_nx^n$ and
$B(x)=1/(1-J(x))=\sum_{n\ge0}b_nx^n$ for their counting series, where
$j_n=|\mathcal J_n|$ and $b_n=|\mathcal B_n|$. Put $a_n=|\mathcal A_n|$.

The permutations in $\mathcal A_n$ are precisely the direct sums of total
length $n$ with components in $\mathcal J$ and at most one singleton.
Delete that singleton when present. This defines the map

$$
d_n:\mathcal A_n\longrightarrow\mathcal B_n\sqcup\mathcal B_{n-1}.
$$

The convention is $\mathcal B_{-1}=\varnothing$. The fiber over
$\beta\in\mathcal B_n$ has cardinality one. Over a core
$\beta\in\mathcal B_{n-1}$ with $k$ indecomposable components, it has
cardinality $k+1$, since the singleton can occupy any of the component gaps.
Unique direct-sum decomposition distinguishes the resulting permutations.

For example, the three length-five lifts of $2143=21\oplus21$ are

$$
13254,\qquad21354,\qquad21435.
$$

### Compression of indecomposable permutations

A run is a maximal interval of positions in the permutation occupied by
left-to-right maxima whose values increase by one at each step. Keep the
first entry of each run, delete the others, and standardize. For example,
$231$ compresses to $21$. In $3142$ the maxima $3,4$ occupy nonadjacent
positions, and in $2413$ the adjacent maxima $2,4$ differ by two.
Both permutations remain unchanged.

An indecomposable $321$-avoider of length at least two compresses to
$\beta\in\mathcal J$. For a core of length $m\le n$ with $\ell$
left-to-right maxima, the length-$n$ fiber has size

$$
\binom{n-m+\ell-1}{\ell-1}.
$$

Its elements correspond to positive run lengths $r_1,\ldots,r_\ell$ with
$\sum r_i=n-m+\ell$. The experiment verifies these fiber cardinalities
against all indecomposable permutations generated at each length.

Compression of an arbitrary $321$-avoider need not yield a mesh avoider.
For instance, $1324=1\oplus21\oplus1$ has no linked pair and has two
singleton components.

## Geometric moments

For a finite surjection $f:X\to Y$, put $r_y=|f^{-1}(y)|$ and

$$
T_f=\sum_{x\in X}e_{f(x)}\otimes e_x\otimes e_x,
\qquad Z_f(\alpha)=\sum_y r_y^\alpha.
$$

The tensor is a direct sum, over $y$, of a scalar factor and an identity
matrix of size $r_y$. With normalized mean width one and distance
$\alpha\in[0,1]$ between the two fine-data sites, the Euclidean-price rules
give $\log_2 Z_f(\alpha)$. This uses the direct-sum and wire rules of
[Euclidean geometry in the asymptotic spectrum of tensors, Theorem 1.1](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/build/intro.tex).

For singleton deletion put $Z_n=Z_{d_n}$. Counting the possible gaps gives

$$
Z_n(\alpha)=b_n+\sum_{k\ge0}(k+1)^\alpha[x^{n-1}]J(x)^k,
$$

and hence

$$
\sum_{n\ge0}Z_n(\alpha)x^n
=B(x)+x\sum_{k\ge0}(k+1)^\alpha J(x)^k.
$$

The endpoints are $Z_n(0)=b_n+b_{n-1}$ and $Z_n(1)=a_n$, with $b_{-1}=0$.
Integer moments are stored exactly. The fractional moments and prices are
stored as floating-point evaluations of their explicit formulas.

Two further examples have fiber sizes $(4,1,1)$ and $(2,2,2)$.
Both relation tensors have flattening ranks $(3,6,6)$, but their
$2/3$-moments are respectively $4^{2/3}+2$ and $3\cdot2^{2/3}$.
The script checks the ranks by exact matrix algebra.

## Hermitian masses

For the incidence matrix $(M_f)_{y,x}=[f(x)=y]$ and complex amplitudes
$w_x$, put $M_w=M_f\operatorname{diag}(w_x)$. Then

$$
M_wM_w^*=\operatorname{diag}\left(\sum_{x\in f^{-1}(y)}|w_x|^2\right).
$$

The exact example has labels $(0,0,1,1,1)$ and amplitudes
$(1,-1,1,i,2)$. Its fiber cardinalities are $(2,3)$, its amplitude
sums are $(0,3+i)$, and its Hermitian masses are $(2,6)$.
The normalized coarse masses are $(1/4,3/4)$. The count is five and the
total Hermitian mass is eight. These quantities are recorded separately.

Each fiber in this example has positive mass, so the Gram matrix is
invertible. The script verifies with Gaussian integers and rational arithmetic that

$$
P=M_w^*(M_wM_w^*)^{-1}M_w
$$

is Hermitian and idempotent and that $M_wP=M_w$. The `weights` argument of
`fiber_gram` takes the positive masses $|w_x|^2$.

## Integral multiplicities and prime torsion

For the unweighted incidence matrix $M_f$ define

$$
G_f=M_fM_f^{\mathsf T}=\operatorname{diag}(r_y),
\qquad C_f=\operatorname{coker}G_f
\cong\bigoplus_y\mathbb Z/r_y\mathbb Z.
$$

The report distinguishes the displayed cyclic summands from the Smith
invariant factors. For instance, the length-five fiber histogram is
$1^9,2^3,3^1$, whereas the Smith diagonal is $1^{10},2^2,6^1$.
Both describe a torsion group of order 24 and exponent 6.

Write $c_{m,k}=[x^m]J(x)^k$. For singleton deletion put $G_n=G_{d_n}$
and $C_n=C_{d_n}$. Grouping the cores by component count gives

$$
C_n\cong\bigoplus_{k\ge0}
\left(\mathbb Z/(k+1)\mathbb Z\right)^{c_{n-1,k}}.
$$

Negative coefficient indices have value zero. In particular $C_0=0$.

For a prime $p$ and $j\ge1$, put
$\tau_{p,j}(n)=\dim_{\mathbb F_p}(p^{j-1}C_n/p^jC_n)$.
A summand of order $k+1$ contributes one dimension exactly when
$p^j\mid k+1$. Summing over these indices gives

$$
\sum_{n\ge0}\tau_{p,j}(n)x^n
=\frac{xJ(x)^{p^j-1}}{1-J(x)^{p^j}}.
$$

For $j=1$ this also counts the nullity of $G_n$ modulo $p$.
The coefficient recurrence and the observed fiber cardinalities give
independent finite computations of these values.

Since $J(x)=x^2+\cdots$, the first element of order $p^j$ occurs at
$n=2p^j-1$. A core of length $n-1$ has at most $\lfloor(n-1)/2\rfloor$
components. For any positive $k$ up to this bound take $k-1$ copies of
$21$ followed by $(m,1,2,\ldots,m-1)$, where $m=n-1-2(k-1)$. The last
component belongs to $\mathcal J_m$ because it starts at its maximum and
its remaining entries increase. Thus every fiber size from two to
$\lfloor(n+1)/2\rfloor$ occurs, and

$$
\exp C_n=
\operatorname{lcm}\left(1,2,\ldots,\left\lfloor\frac{n+1}{2}\right\rfloor\right)
\quad(n\ge1).
$$

This is also the least positive integer clearing the denominators of the
orthogonal averaging projector $M_{d_n}^{\mathsf T}G_n^{-1}M_{d_n}$,
whose nonzero entries are the reciprocals of the fiber sizes.
Torsion primes need not divide $a_n$. Already $a_3=3$, whereas
$C_3\cong\mathbb Z/2\mathbb Z$.

At two sites a unit distance apart, the local-price rules of
[Adelic comparison for tensors and Hodge filtrations, Theorem A.1](https://github.com/openai/math/blob/main/preprints/Adelic-comparison-for-tensors-and-Hodge-filtrations-December-11-2026/build/main.tex)
give, with $\lambda=2$,

$$
P_{\infty,2}(G_f)=2\log\sum_y r_y,
\qquad P_{p,2}(G_f)=\log\sum_y p^{-2v_p(r_y)}.
$$

These logarithms are natural, unlike the binary logarithm of the Euclidean
price above. The report evaluates these formulas and separately records the
exact prime valuations and torsion layers. A single local price at a fixed
$\lambda$ need not recover the entire valuation profile.

## A finite occupancy-profile example

Consider functions $[m]\to[n]$ whose fiber sizes are at most three.
In the Rational-Submonoid Hypergeometric Enumeration Conjecture this is
the full language $\{0,1,2,3\}^*$ of fiber-size words. Let $\nu_s$ be the number
of target labels with fiber size $s$. Forgetting the function while retaining
$\nu=(\nu_0,\nu_1,\nu_2,\nu_3)$ has fiber size

$$
\frac{n!\,m!}{\prod_{s=0}^3\nu_s!\;\prod_{s=0}^3(s!)^{\nu_s}}.
$$

First assign sizes to the labeled targets, then distribute the labeled domain
among those targets. These two choices give the two multinomial factors.
The statistic $p=\nu_2+3\nu_3$ counts unordered pairs of distinct inputs
with the same image. For $m=6,n=4$, the program enumerates all $4^6$
functions and retains 3,480 of them in five profile fibers.

| $\nu$ | Fiber size | $p=\nu_2+3\nu_3$ |
|---|---:|---:|
| $(0,2,2,0)$ | 1,080 | 2 |
| $(0,3,0,1)$ | 480 | 3 |
| $(1,0,3,0)$ | 360 | 3 |
| $(1,1,1,1)$ | 1,440 | 4 |
| $(2,0,0,2)$ | 120 | 6 |

For fixed $m,n,p$, setting $j=\nu_3$ leaves
$\nu_2=p-3j$, $\nu_1=m-2p+3j$, and $\nu_0=n-m+p-j$.
Each fiber of the statistic is a disjoint union of profile fibers.
For $p=3$ the two corresponding profiles give $480+360=840$ functions.

The [full occupancy calculation](occupancy_6_4.md) computes integral
homology of this ordered profile map. The [compression study](occupancy_compression.md)
uses profile counts and a lexicographic prefix for larger inputs, including
the two-doubleton, three-tripleton occupancy pattern.

## Reproduction and output

Run the script from the repository root with Python 3.10 or later and
the project's NumPy, SymPy, and SciPy dependencies installed.

```sh
PYTHONPATH=src python3 experiments/fiber_enumeration_geometry.py
```

The default output is
`experiments/results/fiber_enumeration_geometry/runs/latest/report.json`.
It records parameters, counts, moment evaluations, component and fiber
histograms, Smith invariants, prime layers, exact-check outcomes, and hashes
of the enumerated permutation sets. Identical arguments give identical bytes
in the same software environment.

The default enumerates through length eight. An independent scan of all
permutations checks the raw 321 and mesh definitions through length seven.
Dense exact incidence, Gram, Smith-form, and averaging checks run through
length five. Larger levels use the explicit fiber diagonal and exact
integer invariant-factor calculations.
The retained [reference_n8.json](../../experiments/results/fiber_enumeration_geometry/reference_n8.json)
contains the following counts.

| $n$ | $j_n$ | $b_n$ | $a_n$ |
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

The following command reproduces the retained report, including the raw
mesh check at length eight.

```sh
PYTHONPATH=src python3 experiments/fiber_enumeration_geometry.py \
  --max-n 8 --mesh-max 8 --primes 2 3 5 7 \
  --output-dir experiments/results/fiber_enumeration_geometry/runs/mesh8
```

The permitted bounds are `--max-n 0..12` and `--mesh-max 0..8`. A mesh check
never goes beyond the requested maximum length. The permutation generator
uses Catalan many objects, while the independent mesh check scans factorially
many permutations. Run the focused regression tests with

```sh
python -m pytest -q tests/test_fiber_enumeration_geometry.py
```
