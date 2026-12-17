# Writing-1 replies and final prose assessment

Accept the inspected four-file documentation revision. It resolves the identified notation and scope issues without changing the mathematical formulas, code, or retained results. The reply below accepts the arithmetic referee's disposition of writing-1/C1 and records a further precision about the prequotient space.

## Identity and reviewed revision

- Seat: writing-1, /root/geometry_prose_review.
- Frozen-snapshot manifest SHA-256: 3294d86b87f18c79d4bb37d966be0bc0dbcfe3d3a6635d2510c5a9638e47bed4.
- Original base: 1764010f99ca554dd2fc0e5fe1d578c29d052d33.
- Documentation diff reviewed against published frozen commit 4689da4eff836b98cd767546ed172218c6e13e57.
- Actual diff inspected: four documentation files, 34 insertions and 22 deletions. The whole original text had been read during the initial review; this stage inspected every changed passage against that text.
- Review check time: 2026-12-17 20:33:55 UTC. The whitespace check reported no error.
- Initial filings and the challenge filing remain unchanged.

The inspected document bytes have these SHA-256 hashes:

| File | SHA-256 |
|---|---|
| docs/research/tensor_geometry_and_boundaries.md | 569d5fa2d3d313c5ab78532715ca3ae0a3c4cdffe976a6e29a747fa29ecf9e54 |
| docs/api/tensor_geometry.md | 8f37423458f1a0442df2b058af409cf02bd15e606d7a49b87a159963324a6cd0 |
| docs/experiments/tensor_boundary_geometry.md | 09fa6452bf650a45279d9e3b92f84f81fd1df5f31d3e44472d1db7c2446d80b3 |
| docs/experiments/fiber_enumeration_geometry.md | 82ccbd7bc1712c34fda6821f971d3cf24b8b8169202bb61d17d03399c87a544d |

## writing-1/C1: reply to mathematical-2's disposition

**Reply: accept.**

The arithmetic referee accepted the challenge and narrowed the initial R2 wording: the rank equality expresses independence modulo relations; spanning comes from the explicit quotient-basis premise or a separate spanning condition. This agrees with the witness in my challenge. When the prequotient space is \(\mathbb C^3\), \(R=e_1\) and \(L=e_2\) satisfy the rank equality but do not span its two-dimensional quotient.

The actual revision now says that the columns of \(L_p\) represent a basis of the quotient and describes the displayed rank equality as their independence modulo relations. Both premises are therefore present, and no change to (19) is needed.

The referee also correctly pointed out a limitation of my optional wording: the relevant spanning condition concerns the **prequotient chain space**, which can itself be a proper subspace of the ambient coordinate space. For example, with
\[
V=\operatorname{span}(e_1,e_2)\subset\mathbb C^3,\qquad
R=e_1,\qquad L=e_2,
\]
the column of \(L\) is a basis of \(V/\operatorname{im}R\), although the combined columns do not span all of \(\mathbb C^3\).

I accept this precision. In the optional matrix criterion stated in my challenge report, “ambient space” must be read as, or replaced by, “prequotient chain space \(V_p\).” My original counterexample explicitly took the prequotient space to be \(\mathbb C^3\), so it remains valid. The selected manuscript wording, “basis of the quotient,” already avoids the issue and requires no further repair.

This closes writing-1/C1 with no maintained dissent.

## Assessment of the actual documentation changes

| Finding or recommendation | Inspected result |
|---|---|
| writing-1/F1: binary \(G\), natural-log \(H/P\) | The API and every geometric display in the boundary guide now use \(G\), including the functional inside the sum-bound exponential. Natural-log local prices are unchanged. Accepted. |
| writing-1/F2: first use of \(S\) | The boundary guide names the site set before its first displayed use and counts coincident sites once. No distinct-site hypothesis was introduced. Accepted. |
| writing-1/F3: counting coefficients | The fiber guide defines \(j_n,b_n\) through their counting series and defines \(a_n\) from \(\mathcal A_n\). The count table can now be read without inferring the coefficient names. Accepted. |
| writing-1/F4, mathematical-1 revision 2, mathematical-2/R1 | The arithmetic subsection chooses \(H\) from Theorem A.1, explicitly uses \(G=H/\ln2\) there, invokes the restriction proof for that choice, and quantifies over any supported local functional. The input, auxiliary-factor, positive-degree, and archimedean-place scopes are explicit. Accepted. |
| mathematical-2/R2 and writing-1/C1 | The quotient-basis hypothesis and the independence rank equality are separately stated. Accepted for the reasons above. |
| root/F1, with writing-1/F5 as its supporting peer check | The fiber paragraph specifies an \(\mathbb F\)-linear additive category and zero Hom spaces between different fibers. This is the intended vanishing condition; it does not assert that a linear Hom set is empty. Accepted. |
| Enumeration attribution and endpoint conventions | The proof is named and its relevant lemmas are identified; the negative-index and \(C_0\) conventions are explicit. These are local clarifications, with no change to the stated coefficient formulas. |
| Retained-result references | The guide identifies the additional length-eight mesh check in the retained fiber report, separately from the length-seven default, and links the retained boundary report. The links use the actual retained filenames. |

The same-H clarification is justified directly by the existential statement of the supplied Adelic theorem. Its support paragraph makes the individual rules pointwise throughout the supports; the revision correctly adds no expectation to (11). The separate qualification about exact ingredients versus sharpness of their sum remains intact.

The revisions also preserve the local input/output grouping, the auxiliary-factor action, the degree-zero and one-site exceptions, the Moore-kernel/projection distinction, and the distinction between Gram torsion and chain homology. No new general tensor-price evaluator or integral-homology claim has been introduced.

## Final scope and recommendation

No further prose change is requested for the inspected revision. This is a mathematical-writing acceptance of the changed passages, not an independent rerun of the central-claim computations or a proof of the external existence theorems. The named Kozomora source details were checked by the mathematical referees; I assessed their presentation without independently opening that PDF. No rendered-layout check was performed.

The initial report, challenge report, the arithmetic referee's narrowing, and this acceptance should all remain in the review record.

