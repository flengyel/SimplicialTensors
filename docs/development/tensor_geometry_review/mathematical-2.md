# Mathematical referee 2 — initial independent report

C1–C5 survive this independent review under the hypotheses stated in the frozen note. I found no mathematical counterexample. I recommend acceptance after the minor source-and-scope clarifications listed below; the arithmetic inequalities remain consequences of the cited adelic theorem, whose statement and relevant conventions I checked, rather than a new proof of that external theorem.

## Identity, independence, and scope

- Record: `/workspace/scratch/ec9ba0abde41/tmp/fiber_geometry/review-20261217`.
- SHA256 of `SHA256SUMS`: `3294d86b87f18c79d4bb37d966be0bc0dbcfe3d3a6635d2510c5a9638e47bed4`, matching the assigned digest. All fourteen entries verified when the manifest was checked from `snapshot/`.
- At initial identity verification, the separate repository had HEAD `1764010f99ca554dd2fc0e5fe1d578c29d052d33` and tree `98bea9c68906947e013caacf20f6abeacb1eee9e`; both were independently read. Before filing, the coordinator advanced the checkout to `4689da4eff836b98cd767546ed172218c6e13e57`, whose parent I independently verified is the stated base. All fourteen snapshot entries still verify. The mathematical object reviewed here is the checksum-verified snapshot, not a subsequently changing working tree.
- No peer report was read before this initial filing. No repository source was edited. Python verification after the first import used `python -B`; the initial import generated only unmanifested bytecode caches, already reported to the coordinator for cleanup.
- Read personally: the main research note; its spectrum note, API guide, and both experiment guides; the relevant frozen implementations and retained JSON; `sources/euclidean.txt`, especially Theorem 1.1 and its placed-tensor conventions; `sources/adelic.tex`, the conventions immediately preceding Theorem A.1, parts (1)–(4), and the support/inheritance discussion; and Knuth–Larrabee–Roberts, §§1, 4, 15–17.
- Also read the original A289587 proof supplied at `/workspace/scratch/ec9ba0abde41/tmp/pdfs/a289587.pdf`, especially §§3–5 and Lemmas 3–8. Its SHA256 is `039bba30d1a8b2bf7209aa8fef111d97b06e11e8c1961d9cbaeb552bae46a3ef`. This is Petar Kozomora's December 2026 proof. A web search independently confirmed the OEIS sequence definition and prefix; direct web opening of the proof URL failed, so the supplied PDF, not a search snippet, is the proof source used here.

Confidence: High for C1–C5 conditional on the cited geometric and adelic theorems. This report does not certify the complete proofs of those external theorems.

## C1. Integral deletion maps, operator tensor, and sharp increase

**Verdict: correct, including positive characteristic, repeated sites, and arbitrary permitted offsets.**

For one axis of input length `p+1+c`, the deletion matrix has a superdiagonal contribution in entry `(j,j+1)` exactly for deletion indices `i <= j`. Hence the prefix-sum formula in equation (6) is correct. The diagonal entry `(p-1,p-1)` is contributed only by deletion `i=p`. The first coefficient, the successive prefix differences, and the last diagonal entry therefore give an integral left inverse to

\[
e_i\longmapsto D_i.
\]

The formulas use no division. They split over the integers, every field, and every commutative coefficient ring. For `p=1`, the two extractors are the distinct entries `(0,1)` and `(0,0)`, so there is no endpoint collision. Offsets merely add unused available rows and columns.

At a site carrying several axes, tensor the extractor on one axis with functionals equal to one on each deletion matrix on the other axes. Summing their individual coefficient extractors supplies those functionals integrally. The grouped family is consequently split independent. The alternating signs are units and can be absorbed into one local map, also in characteristic two. This proves both restriction directions with the shared label of size `p+1` and proves Proposition 1 using the source's shared-label rule.

For Proposition 2, evaluating the input against the input-dual legs of the operator tensor is a local map at each original site. Additivity gives the upper bound even if the input already has additional legs at arbitrary sites. The product of the local input/dual identity vectors has geometric value zero; applying the boundary only to its original input legs yields exactly the unnormalized operator tensor. This attains the upper bound.

The qualification about auxiliary factors is essential. For degree one and all offsets zero, the ordinary output is scalar, so an unassisted input cannot realize a positive increase. The ancilla construction still realizes `W(S) log_2 2`. The note states this distinction correctly. At one site the width and the sharp increase are zero. Degree zero is excluded because the stipulated boundary is zero.

## C2. Norms and the exact scope of Theorem A.1(4)

**Verdict: the Euclidean and finite-place norms, and the resulting inequalities (11), are correct.**

The pattern decomposition preserves the ordered active-label pattern and the tail labels: a face deleting an occupied active label annihilates the coordinate vector, while deleting an unused label only shortens one gap. A gap of length `g_j` contributes zero when its length is even and one signed term when its length is odd. Conjugation by

\[
(-1)^{\sum_j jg_j}
\]

removes the extra sign from the `j` preceding occupied labels, leaving the usual tensor-complex sign from the preceding gap degrees. Thus the summand really is the stated shift of `K^{\otimes(r+1)}`. The Hodge operator of `K` is the identity even in degree zero, and the mixed terms cancel. This proves equation (9).

The assumption `min c_a=0` guarantees `r>=1`. For the lower Hodge operator, the degree is minimal precisely when all gaps vanish, giving no nonzero boundary. At any higher degree, choose one gap of length one and put the remaining unused labels into a second gap. This produces a nonzero lower operator. Together with the chain identity and positivity, its positive spectrum is exactly

\[
\{2,\ldots,\min(k,p)+1\}.
\]

The norm follows. For the independently checked rectangular example `(3,4)`, the positive eigenvalues are 2 and 3, each twice, and the squared norm is 3.

At a finite place, the contributing deletion indices for any matrix entry form the intersection of strict upper and lower integer intervals. Their alternating sum is in `{0,1,-1}`. The entry taking `(1,...,1)` to `(0,...,0)` has the sole contributor `i=0`, so the maximum coefficient norm of the matrix, hence its nonarchimedean operator norm, equals one. This argument works at every finite place, including places above two.

The external theorem has the following precise scope, all relevant to equation (11):

1. `K` is a totally imaginary number field; absolute values extend the usual rational absolute values, and one embedding is selected per complex place.
2. Coefficient arrays use Euclidean norm at infinity and maximum coefficient norm at finite places; the operator norm is the induced norm on the entire coefficient space.
3. `lambda>0`, and logarithms are natural.
4. The geometric functional `H` is the one supplied by that theorem, or a choice identified with it. The uniform increase allows arbitrary auxiliary legs, not merely ordinary inputs.
5. The theorem supplies distributions of local functionals. Its individual rules hold for every functional in their supports; no expectation is required for part (4). Expectations belong to the separate global inequality in part (3).
6. `L` is `K`-linear. Here it is integral. Tensoring with an identity preserves both relevant induced norms.

The Choi argument proves the required uniform geometric estimate for any functional obeying these geometric axioms, in particular for this `H`. It follows that part (4) applies with `a=W(S) ln(p+1)`. Its archimedean norm term is `lambda/2 * ln(min(k,p)+1)`; its finite norm term is zero. The note properly calls their sum an upper bound: separate sharpness of the two ingredients does not prove simultaneous sharpness for a local functional.

**Minor repair R1:** immediately before (11), identify `H` as a choice from Theorem A.1, set `G=H/ln 2` there, and say that `P_{v,lambda}` is any member of the theorem's support. Use “at each archimedean place” when explaining the notation `P_{infinity,lambda}`. This makes the theorem invocation self-contained and avoids suggesting a unique canonical local functional or an unproved identification of two arbitrary spectral choices. No displayed inequality changes.

## C3. Diagonal lift and normalization

**Verdict: the semisimplicial, unnormalized-chain, and Moore-kernel claims are correct; the failures involving degeneracies and the normalization projection are genuine.**

Let `rho_i` be the increasing inclusion of the surviving indices after deletion. Since `rho_i` is injective,

\[
\delta_{\rho_i(x),\rho_i(x')}=\delta_{x,x'}.
\]

Substituting this identity into the definition of the diagonal lift proves face commutation, with the same degree convention on the source and target. Linearity gives boundary commutation. Intersecting the kernels of the faces `d_i`, `i>=1`, proves the Moore-subspace assertion, and face commutation for `d_0` proves compatibility of its differential. None of these steps needs a degeneracy identity.

For the all-ones `2 x 2` matrix `M`, the degree-one degeneracy is `M` itself, so `(1-s_0d_1)M=0`. The diagonal lift has only equal-object-index entries, whereas `s_0d_1 D(M)` is the all-ones `2 x 2 x 2` tensor. Their difference has entries `-1` at unequal object indices, hence is nonzero over every field. Thus the lift neither commutes with the Moore projection nor maps the degenerate subspace into the degenerate subspace. The note does not confuse these failures with failure of its valid Moore-kernel chain map.

## C4. Integral contraction, Gram torsion, and metrics

**Verdict: correct. The distinction between Gram cokernels and homology is necessary and is made correctly.**

Write `h_p(e_m)=e_{m+(1,...,1)}`. Then `d_0h_p=1` and `d_i h_p=h_{p-1}d_{i-1}` for `i>=1`. Alternating the identities cancels the remaining terms and gives equation (17). In degree zero, the minimum-offset axis has length one; deleting index one after the shift annihilates that axis. Therefore the same identity holds with `h_{-1}=0`.

The identity is integral, so the full complex is contractible over the integers and after every base change. Its images equal kernels of maps between free abelian groups and are saturated. Hence all its nonzero boundary Smith invariants are units. This is stronger than equality of ranks in finitely many characteristics.

The example `B=(-1,1)` checks the limitation sharply: `B` is integrally surjective and has Smith invariant 1, but `BB^T=(2)` has cokernel `Z/2`. In characteristic two that Hodge matrix vanishes even though the boundary remains surjective and the complex remains exact. Positivity, used in the characteristic-zero Hodge argument, has disappeared. A modular Hodge kernel is not homology in this situation.

The warning about recomputing generated images over different fields is also correct: `(2Z) tensor F_2` is one-dimensional, while the reduction of the displayed generator `2` in the ambient lattice is zero. These are different constructions. The inspected exact APIs select bases over `Q` or a prime field and do not by themselves furnish an integral chain lattice whose torsion has been computed.

For a subcomplex with lift matrix `L_p`, the pullback of the ambient metric is `L_p^*L_p`; equation (18) is the corresponding adjoint. For a quotient, minimizing over vectors in `im R_p` gives orthogonal projection onto its complement, yielding equation (19). Independence of quotient coordinates guarantees positive definiteness of this pullback metric.

The relation subspace cannot be recovered from the representative lifts alone. For example, use the same lift `L=e_1` in `C^2`. Quotienting by `span(e_2)` gives metric 1, while quotienting by `span(e_1+e_2)` gives metric `1/2`. In each case the single lift is a valid quotient basis. This independently confirms the note's warning.

**Minor repair R2:** after (19), explicitly state the basis condition `rank[R_p L_p]=rank(R_p)+number_of_columns(L_p)`. If a future implementation promises quotient metrics from the returned complex, it must retain a relation basis: the inspected implementation currently discards `relation_basis` when constructing its `ChainComplex`. The present note only gives the theoretical formula, so this is an implementation limitation, not a false existing result.

## C5. A289587, fibers, prime layers, and exponent

**Verdict: correct. The infinite formulas follow from the structural bijections, not from the finite tables alone.**

The supplied primary PDF's Lemmas 3–5 justify precisely the class used by the implementation. A mesh occurrence is an interval block beginning at its smallest value, which is an LR maximum, and ending at its largest value. If a smaller value remains to the right, 321-avoidance forces the block to increase consecutively, yielding a linked pair. If no smaller value remains to the right, the endpoints are two singleton direct-sum components. Conversely either a linked pair or two singleton components gives such a block. The unique direct-sum decomposition consequently gives components in `J` and at most one singleton, exactly as the guide states.

Deleting that singleton gives a fiber of size `k+1` over a core with `k` components; cores already of length `n` contribute singleton fibers. The gap choice is injective because the direct-sum decomposition is unique. It follows without an asymptotic argument that

\[
Z_n(\alpha)=b_n+\sum_k (k+1)^\alpha[x^{n-1}]J(x)^k.
\]

The original proof's Lemmas 7–8 establish the compression/inflation inverse on indecomposable 321-avoiders of length at least two. Inflation replaces the `ell` LR maxima of a run-free core by positive run lengths. Their excess lengths sum to `n-m`, giving exactly

\[
\binom{n-m+\ell-1}{\ell-1}.
\]

Restricting this statement to indecomposables is essential. The guide's separate example `1324=1 direct_sum 21 direct_sum 1` correctly shows why arbitrary run compression is not the singleton-deletion map.

For the counting Gram, each core contributes the cyclic factor `Z/(k+1)` and each unit fiber contributes no torsion. For a cyclic group `Z/r`, the layer `p^{j-1}C/p^j C` has dimension one exactly when `p^j` divides `r`. Setting `q=p^j` and summing over `k=q-1,2q-1,...` gives

\[
\sum_{n\ge0}\tau_{p,j}(n)x^n
=x\sum_{t\ge1}J(x)^{tq-1}
=\frac{xJ(x)^{q-1}}{1-J(x)^q}.
\]

This also explains why the first nonzero layer, and first element of order `q`, occurs at `n=2q-1`: the least term of `J` is `x^2`, with coefficient one.

For each `m>=2`, the permutation `m,1,2,...,m-1` is indecomposable, avoids 321, and has no linked LR maximum. Thus `J_m` is nonempty at every such length. For every `1<=k<=floor((n-1)/2)`, use `k-1` components of size two and one component of size `n-1-2(k-1)` to realize exactly `k` components. All nontrivial fiber sizes `2,...,floor((n+1)/2)` therefore occur, and none larger can occur. Their least common multiple is the claimed exponent. Every block of the averaging matrix has the actual entry `1/r`, so the same least common multiple is the least denominator-clearing positive integer.

At `n=5`, `b_5=9`, `[x^4]J=3`, and `[x^4]J^2=1`. Hence the fibers are `1^9,2^3,3^1`. Sorting prime valuations gives Smith diagonal `1^10,2^2,6`, order 24, and exponent 6. In particular the first 2- and 3-layers have dimensions 3 and 1. These assertions agree with both the direct combinatorics and the frozen report. The warning that this torsion does not factor `a_n` is justified already at `n=3`.

**Minor repair R3:** name Petar Kozomora and the December 2026 proof in the fiber guide, citing Lemmas 4–5 and 7–8 rather than only an unnamed “linked proof.” State `C_0=0` and the zero convention for negative coefficient indices if the formulas are to be read independently of the preceding `B_{-1}=empty` convention. These are attribution and endpoint clarifications; no numerical formula needs repair.

## Independent computational corroboration

Both frozen experiments were imported from the snapshot without importing a mutable package initializer. The generated reports, normalized through a JSON serialization round trip, agree exactly with the retained parsed JSON, including the fiber report's actual `max_n=8, mesh_max=8` parameters. Thus the retained report contains the extra length-eight raw mesh check, although the documented default is seven. No output file in the snapshot was overwritten.

A separate Kronecker-product model of deletion and a separate simultaneous-shift inclusion were checked on 38 shapes, covering one through four axes, degrees zero through three, and offsets zero, one, and two subject to a size bound. For each shape the independently assembled boundary agreed with the frozen implementation; the full Hodge identity, integral homotopy, lower-Hodge annihilating polynomial, and `{0,+1,-1}` entry bound held as exact integer matrix identities. Numerical singular values corroborated the proved sharp norm. These checks supplement the proofs above and do not replace their general arguments.

## Refereeing principles actually used

KLR §1's self-contained theorem and defined-notation principles motivate R1 and the endpoint clarification. Section 4's distinction between mathematical claims and programming notation motivates the separation between exact algebraic statements and finite/numerical certificates. Sections 15–17 ask for technical accuracy and useful, concrete corrections; §16 also explains why an apparent objection can diagnose ambiguity even when the mathematics is sound. Accordingly, the three repairs above are classified as minor clarifications, not manufactured counterexamples. No principle is attributed here to an unread part of KLR.

Initial filing complete at 2026-12-17 20:29 UTC. Awaiting the assigned factual spot-check and peer-challenge stage.
