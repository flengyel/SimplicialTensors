# Mathematical referee 1: initial independent report

**Recommendation: accept the mathematical substance of C1–C5, with minor expository revisions.** No counterexample or invalid inference was found in the five specified claims. The applications of the two tensor-price existence theorems are checked conditional on those source theorems; this report does not certify their entire proofs. Confidence: High for the claims and applications reviewed here.

## Frozen identity and scope

- Manifest SHA-256: `3294d86b87f18c79d4bb37d966be0bc0dbcfe3d3a6635d2510c5a9638e47bed4`.
- All 14 entries of `SHA256SUMS` passed verification from `snapshot/`.
- The separate repository clone has HEAD `1764010f99ca554dd2fc0e5fe1d578c29d052d33`, as stated. Its working tree is not the review object; the verified snapshot is.
- No peer report or peer mathematical conclusion was consulted before this filing. No repository source or snapshot source was edited. Python checks used `PYTHONDONTWRITEBYTECODE=1`.
- Personally read the frozen research note, exact-spectrum note, API and experiment guides, the relevant implementations, the Euclidean source's Theorem 1.1 and conventions, and the Adelic source's definitions and Theorem A.1, especially part (4).
- Personally read `sources/klr.txt` §1 in full, §4, and §§15–17. The editorial observations below follow its requirements to distinguish correctness from exposition, make the report useful to author and reader, and specify limitations.

The externally supplied primary proof `/workspace/scratch/ec9ba0abde41/tmp/pdfs/a289587.pdf`, Petar Kozomora, *A proof of the conjectured generating function of OEIS A289587* (December 2026), was read through §5, with §6 also inspected. Its SHA-256 is `039bba30d1a8b2bf7209aa8fef111d97b06e11e8c1961d9cbaeb552bae46a3ef`. It is an external source, not an addition to the frozen manuscript. Direct web opening of the OEIS PDF failed; the local primary copy supplied the source check.

## C1 — Integral splitting, shared-label operator tensor, and sharp auxiliary-factor cost

**Finding: correct, including arbitrary characteristic, rectangular offsets, and coincident sites.** In equation (6), an entry `(j,j+1)` of `sum t_i D_i` receives exactly the terms with `i <= j`, whereas `(p-1,p-1)` receives exactly `t_p`. Thus the displayed integer coefficient functionals send each `D_i` to its coordinate vector. This proves an integral split injection, stronger than independence over a field. Reducing modulo any prime retains the split identity.

Applying the split injections to the shared face label, with its alternating sign absorbed at one site, gives the operator tensor in (4); the integral left inverses give the reverse restriction. When several axes share a site, select the coefficient on one axis and apply the sum of coefficient functionals on the others. That sum is one on every deletion matrix, in every characteristic. The same split argument therefore survives grouping at coincident sites.

For the upper bound in Proposition 2, local evaluation contracts the operator tensor with the original input factors. The extra idle factors can be retained at arbitrary sites: product additivity and local monotonicity still apply. The product of local input–dual identity vectors has value zero and is mapped to the operator tensor. This proves equality, rather than merely a rank-based lower bound. The operation acts on input subfactors; the manuscript correctly excludes replacing it by the boundary on enlarged axes. Degree zero is correctly excluded. The duplication-matrix prefix extraction also proves the accompanying `cobdry` assertion, including degree zero.

Evidence: research note equations (4)–(6), Propositions 1–2; frozen `tensor_ops.py` face/duplication definitions; `boundary_operator_tensor` reshaping; Euclidean source Theorem 1.1 and its compatible spectral-point rules.

## C2 — Exact Euclidean/finite norms and Adelic A.1(4)

**Finding: correct under the stated coordinate metrics and fixed offsets with minimum zero.** For a fixed active-label pattern with `r` distinct active labels, the gap degrees sum to `p+1-r`; the change of sign in the note gives the usual tensor-product differential on `r+1` copies of the alternating one-dimensional complex. Each copy has full Hodge operator one, including its degree zero. Tensor-product cross terms cancel. Consequently the full Hodge operator is `(r+1)I` on that pattern.

The chain identity makes the lower and upper Hodge operators annihilate one another. Therefore the lower operator has only eigenvalues `0` and `r+1` on that summand. Its degree `r-1` differential vanishes. In every higher degree, choose one gap of size one and place the remaining unused labels in another gap; the nonzero term cannot cancel with a deletion in a different gap. All `1 <= r <= min(k,p)` patterns exist. This proves the complete positive spectrum and the norm `sqrt(min(k,p)+1)`, not only an upper estimate.

For a fixed input/output coordinate pair, the face indices contributing to its matrix entry form an integer interval. The alternating sum is `0` or `+/-1`; the `(1,...,1)` to `(0,...,0)` entry is one. Hence the nonarchimedean maximum-coefficient operator norm is exactly one at every finite place. This reasoning also makes clear why a characteristic-dependent cancellation cannot invalidate the unit-norm assertion.

The supplied `adelic.tex`, lines 325–414, specifies the same Euclidean/max norms, natural logarithms, arbitrary extra idle legs in the definition of uniform increase, and a `K`-linear operation in part (4). The boundary is integral, hence `K`-linear. Tensoring with an identity preserves both norms. Substitution of `a=W(S) ln(p+1)` gives exactly (11). The two terms are separately exact; the note correctly does not claim their sum is an attained local-price increase.

One clarification would remove a possible notational doubt: state explicitly that the geometric functional in this paragraph is the one supplied by Adelic A.1. Its shared-label and restriction rules give the same sharp increase by the preceding proof, whether or not a previously selected Euclidean spectral assignment is uniquely determined on arbitrary tensors. This is an expository clarification, not a defect in inequality (11).

Independent exact checks used a coordinate-index construction of the boundary, separate from the frozen implementation, and compared it with `boundary_matrix`. For shapes `(1)`, `(1,3)`, `(2)`, `(3)`, `(4)`, `(2,4)`, `(3,4)`, `(4,4)`, `(2,2,3)`, `(3,4,3)`, and `(3,3,3,3)`, the full Hodge diagonal, lower spectrum, and integral homotopy identity all passed. Additional exact lower spectra were:

| Shape | Eigenvalue: multiplicity |
|---|---|
| `(4,4,4)` | `0:44, 2:2, 3:12, 4:6` |
| `(4,5,4)` | `0:54, 2:4, 3:16, 4:6` |

These finite checks support, but do not replace, the general argument above.

## C3 — Diagonal lift, Moore kernels, and normalization projection

**Finding: correct.** Simultaneous deletion from the two object axes preserves their equality relation, so the coefficient identity `d_i D(M)=D(d_i M)` is exact over any field. It follows immediately that the lift carries the intersection of the positive-face kernels into the corresponding intersection and intertwines `d_0` there.

Duplicating an object coordinate creates off-diagonal entries between its two copies, so duplication does not intertwine the lift. For the displayed all-ones `2 x 2` matrix, the degree-one Moore projection is zero, while the projection of its lift equals the lift minus the all-ones `2 x 2 x 2` tensor and is nonzero. This directly disproves commutation with the Moore projection and preservation of the degenerate subspace. The example works in every characteristic. I verified it against frozen `split_normalized`, and verified face commutation on matrices of shapes `(2,3)`, `(3,4)`, and `(4,2)`.

The statement distinguishing the Moore projection from orthogonal projection onto the boundary kernel is necessary and correctly made. No simplicial-map claim is inferred merely from face commutation.

## C4 — Integral contraction and Gram torsion versus homology

**Finding: correct.** Shifting every coordinate up by one is integral. Its face identities cancel all terms in `B_(p+1) h_p + h_(p-1) B_p` except the identity. At degree zero, a zero-offset axis forces the other face of `h_0` to vanish, so the unaugmented convention is consistent.

The contraction proves exactness over the integers and after arbitrary base change. An image equals a kernel in a free abelian group, hence is saturated; equivalently the nonzero Smith factors of every boundary are units. The independent exact checks listed under C2 verified both the homotopy identity and unit Smith factors.

The example `B_1=(-1,1)` separates these facts from Gram arithmetic: `B_1` is integrally surjective, while `B_1 B_1^*=(2)` has nontrivial cokernel and vanishes modulo two. The modular Hodge kernel therefore cannot be substituted for homology. The warning about reducing a displayed generating set instead of tensoring a fixed integral lattice is also correct: `2Z` is a free rank-one group, although its ambient image reduces to zero modulo two. Equations (18)–(19) correctly distinguish induced subspace and quotient metrics; arbitrary coordinate lifts alone do not determine a quotient metric.

## C5 — A289587 fibers, compression, prime layers, and exponents

**Finding: correct, with primary-source support and independent finite checks.** Kozomora's §§4–5 contain precisely the component characterization and compression/inflation bijection used by the guide. The key structural argument can also be checked directly: a mesh occurrence has an interval of values between its two endpoints, with its first entry an LR maximum. If a smaller value follows that interval, 321-avoidance forces its entries to increase consecutively, giving a linked LR pair. If no smaller value follows it, both endpoints are singleton components. Conversely either obstruction gives a mesh occurrence. This yields the claimed direct-sum characterization.

Unique component decomposition gives singleton-deletion fibers of sizes one and `k+1`. Inflating the LR maxima of a run-free indecomposable core by positive increasing run lengths is inverse to compression and preserves 321-avoidance and indecomposability. Counting the positive run lengths gives the displayed binomial coefficient. These are finite-object bijections, rather than deductions from matching series coefficients.

For `q=p^j`, each cyclic summand of order `k+1` contributes one to the layer exactly when `q` divides `k+1`. Therefore summing over `k=q-1,2q-1,...` gives `x J^(q-1)/(1-J^q)`. Since `J=x^2+...`, its first possible nonzero coefficient is at `n=2q-1`, and that coefficient is attained by `q-1` copies of `21`. For fixed `n`, every positive component count up to `floor((n-1)/2)` is realized: use length-two components and one component `m12...(m-1)` for the remaining length. This proves the stated least-common-multiple exponent, with the trivial small cases `n=1,2` included. The averaging projector has an actual entry `1/r` in every fiber block, so its least common denominator is the same least common multiple.

I ran the frozen fiber study with `max_n=8, mesh_max=8`, extending the retained default raw mesh scan by one length. Counts for both mesh labels were `1,1,1,3,6,18,47,139,405`; exponents were `1,1,1,2,2,6,6,12,12`. The binomial compression fibers, cyclic/Smith comparison, and prime layers passed. The guide's separation of these torsion groups from prime factorization of the total enumeration is mathematically warranted.

## Requested minor revisions

1. Use one notation convention across the research note and companion guides. The research note uses `G` for the binary geometric price and `H=(ln 2)G`; the API and boundary experiment guide use `H` for a binary price. Each local formula is correct, but a reader following links could miss the conversion. This is a concrete application of KLR §1's instruction to keep notation consistent.
2. In the arithmetic paragraph, identify `H` as the Adelic theorem's geometric functional, with the same sharp increase established by the restriction proof; see C2.
3. Give the author and title of the A289587 proof in the guide's reference, in addition to the URL and section numbers. The current section citation is accurate; fuller bibliographic identification makes it independently recoverable, as emphasized in KLR §§4 and 17.

No major mathematical revision is requested. The limits of this recommendation are the frozen files and C1–C5; it is not a claim of novelty, a complete independent proof audit of the external tensor-price existence theorems, or a certification of arbitrary tensor-price computation.
