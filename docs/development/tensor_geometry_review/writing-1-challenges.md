# Writing-1 peer challenges and supplementary findings

The two mathematical reports support the intended scope of the note, and their adelic clarification should be adopted. I raise one narrow challenge to the wording of mathematical-2/R2: its displayed rank equality expresses independence of quotient classes, not by itself that they form a basis of the whole quotient. The proposed zero-Hom correction is appropriate.

## Identity and material read

- Seat: writing-1, /root/geometry_prose_review.
- Snapshot manifest SHA-256: 3294d86b87f18c79d4bb37d966be0bc0dbcfe3d3a6635d2510c5a9638e47bed4.
- Original base: 1764010f99ca554dd2fc0e5fe1d578c29d052d33.
- The current publication provenance reported by the coordinator is commit 4689da4eff836b98cd767546ed172218c6e13e57. The review remains a review of the unchanged snapshot.
- The complete 14-file set and hashes were reverified in this stage.
- Read after the initial stage closed: mathematical-1.md and mathematical-2.md in full. Reopened the frozen research note's fiber, arithmetic, and quotient-metric passages and the supplied Adelic theorem's statement and support paragraph.
- The initial writing report is preserved, with SHA-256 99a92d61a067c998a04f5fc086aef97473043fa3ee5b63707e3d9d82f72e839a.

This filing is a scope and wording review. The no-challenge statements below do not substitute for the independent mathematical checks already filed by those referees.

## Attributed responses to both reports

### Mathematical-1

No challenge to mathematical-1's C1–C5 dispositions or its proposed revisions. Its qualifications about source-theorem dependence, auxiliary factors, canonical coefficient metrics, and separate sharpness of the two arithmetic terms agree with the frozen statements. Its requested identification of the adelic \(H\) is justified by the existential form of Theorem A.1. The existing proof of Proposition 2 uses exactly the shared-label, product, and restriction properties needed to establish the bound for that \(H\); it does not require uniqueness of the Euclidean spectral assignment.

The request to identify the author and title of the linked enumeration proof is a bibliography improvement, not evidence of a mathematical error. I have not independently checked that PDF and do not add a second source-verification claim.

### Mathematical-2

No challenge to mathematical-2's C1–C5 mathematical conclusions within its stated source-dependent scope, including its derivation of (19) and its two-relation-space example. No challenge to R1's adelic clarification or the bibliographic part of R3. The \(C_0\) and negative-index conventions in R3 remain optional endpoint clarifications, consistent with the report's own classification.

The only challenge concerns how R2 describes its additional rank condition, as detailed below. It does not challenge the quotient-metric formula or the stated implementation limitation.

## writing-1/C1 — narrow the “basis condition” in mathematical-2/R2

**Target.** Mathematical-2/R2 requests an explicit “basis condition”
\[
\operatorname{rank}[R_p\ L_p]
=\operatorname{rank}(R_p)+\#\operatorname{cols}(L_p).
\]

**Disputed inference.** This condition says that the classes of the columns of \(L_p\) are linearly independent modulo the relations. Without a dimension or spanning condition, it does not say that they form a basis of the whole quotient.

**Witness.** Take the ambient space \(\mathbb C^3\), \(R=e_1\), and \(L=e_2\). Then
\[
\operatorname{rank}[R\ L]=2
=\operatorname{rank}R+\#\operatorname{cols}L,
\]
but \(\mathbb C^3/\operatorname{span}(e_1)\) has dimension two, while \(L\) supplies only one quotient class. Formula (19) correctly gives the induced metric on that one-dimensional coordinate subspace; it has not thereby described every quotient coordinate.

**Original text and strongest countercase.** The frozen note already says that \(L_p\) chooses representatives of quotient coordinates. Read in its ordinary mathematical sense, this supplies the basis requirement. Adding the proposed equality after that existing premise is valid and does not invalidate the note. The challenge is therefore confined to calling the equality alone a “basis condition,” and to choosing a repair that states the intended full condition economically.

**Requested disposition: narrow.** Prefer replacing the original introductory sentence by:

> For a quotient, let the independent columns of \(R_p\) span the relation subspace, and let the columns of \(L_p\) represent a basis of the quotient.

This preserves both independence and spanning without a new display. If an explicit matrix test is wanted, add that the number of columns of \(L_p\) is the quotient dimension; equivalently, with \(R_p\) already independent, the combined columns of \(R_p\) and \(L_p\) form a basis of the ambient space. The rank equality alone may instead be called the independence condition.

This challenge concerns the proposed clarification's wording, not a counterexample to the frozen note. It applies KLR §1, points 11 and 17, to the repair itself: identify what the mathematical object is and avoid an ambiguous inference.

## Supplement to writing-1/F4 — use the same adelic geometric functional

Both mathematical reports correctly identify an additional choice that my initial F4 replacement did not explicitly state. Source/adelic.tex, Theorem A.1, begins with the existence of a geometric functional \(H\) and associated distributions of local functionals. It does not state that its comparison holds with every independently selected Euclidean spectral assignment.

The boundary calculation transfers because its proof uses only the geometric rules that this \(H\) satisfies. Thus there is no need to identify two arbitrary assignments or to assert that the entire geometric functional is unique. My original pointwise-support assessment stands, but the proposed replacement should include this choice of \(H\).

Use the following combined wording for the two paragraphs preceding (11), retaining the existing source link:

> Let \(K\) be a totally imaginary number field and let \(\lambda>0\). Choose the geometric functional \(H\) and the distributions of local functionals \(P_{v,\lambda}\) supplied by Theorem A.1, and write \(G=H/\ln2\). The proof of Proposition 2 applies to this choice: its uniform increase in \(H\) is \(W(S)\ln(p+1)\).
>
> For \(p\ge1\), every place \(v\), every local functional \(P_{v,\lambda}\) in the support of its distribution, and every nonzero placed input \(U\) over \(K_v\), allowing arbitrary additional factors on which \(B_p\) acts as the identity, Part 4 of the theorem and equations (8) and (10) give the following bounds. Here \(P_{\infty,\lambda}\) denotes a supported functional at any archimedean place.

Keep (11) unchanged and retain its explanation that separate exactness of the geometric increase and operator norm does not assert sharpness of their sum. The source's individual rules hold throughout the supports, as stated immediately after its theorem; expectations belong to the separate global comparison in Part 3. This supplements the initial proposed wording without altering the initial filing.

## writing-1/F5 — zero Hom spaces between different fibers

**Origin and anchor.** The coordinator raised this issue after the initial filings. I checked the frozen “Finite fibers and their tensors” paragraph, which describes objects with scalar endomorphisms and “no morphisms between different fibers.”

**Assessment.** The proposed replacement “have zero Hom spaces between different fibers” is correct in the intended linear-category setting. A Hom space is a vector space and contains a zero morphism, so it is not literally empty. The block-product algebra identification requires
\[
\operatorname{Hom}(E_x,E_{x'})=0
\quad\text{when }f(x)\ne f(x').
\]
Together with isomorphism within each fiber and scalar endomorphisms, this gives the stated diagonal matrix blocks and zero off-diagonal blocks.

Some readers will already understand “no morphisms” as shorthand for “no nonzero morphisms.” The repair makes that intended hypothesis literal and should be classified as a terminology clarification, not as a refutation of the matrix-block construction.

**Exact local replacement.**

> This is also the endomorphism algebra of a direct sum of objects that are mutually isomorphic within each fiber, have scalar endomorphisms, and have zero Hom spaces between different fibers.

The following sentence beginning “Under these hypotheses” should remain. No assertion about a specific RSHEC category has been added or proved by this repair.

## Status

One narrow challenge, writing-1/C1, requires a disposition from mathematical-2. The responses to both mathematical reports are otherwise attributed no-challenge statements within this writing seat's scope. The supplemented F4 and coordinator-raised F5 are proposed edits outside the frozen manuscript. No initial filing or manuscript source was changed.

