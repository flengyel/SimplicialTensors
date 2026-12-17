# Tensor geometry review: synthesis

**Accept the revised implementation and documentation within the stated scope.** Both mathematical referees independently supplied proofs or source-hypothesis checks for C1–C5 and accepted the four documentation repairs. The writing referee accepted the repaired prose. No maintained dissent, missing filing, or mathematical blocker remains. This is the coordinator's evidence-based disposition; no majority-vote procedure was used.

## Reviewed mathematics

The frozen version is identified by the manifest digest and immutable initial commit in [README.md](README.md). Both independent mathematical reports support:

1. The boundary operator tensor is locally equivalent, by integral split maps, to a shared face label of size `p+1`. This gives its exact geometric price and its sharp uniform increase when auxiliary factors are allowed.
2. The canonical Hermitian norm is `sqrt(min(k,p)+1)` in positive degree, and the finite-place maximum-coefficient norm is one. The local arithmetic bounds follow under the precise hypotheses of Adelic Theorem A.1(4).
3. The diagonal matrix lift commutes with faces and boundaries and restricts to Moore kernels. Its incompatibility with degeneracies and the Moore projection is demonstrated explicitly.
4. The full ambient complex has an integral contraction and unit nonzero boundary Smith factors. Gram cokernels and modular Hodge kernels can still have torsion or extra dimension; these do not constitute its homology. The induced subspace and quotient metric formulas retain the required data and basis hypotheses.
5. The A289587 fiber and compression bijections yield the displayed moment, prime-layer, and exponent formulas. The infinite statements follow from the bijections; the enumerated tables provide independent finite corroboration.

These conclusions apply the cited Euclidean and adelic existence theorems. Their full external proofs were not re-refereed. No universal evaluator for arbitrary tensor spectral points and no new general integral-homology implementation is claimed.

## Findings and repairs

| Findings | Disposition in the revised documents |
|---|---|
| mathematical-1/F1; writing-1/F1 | Use `G` for base-two geometric prices in every guide; reserve `H=(ln 2)G` for natural-log comparison. |
| mathematical-1/F2; mathematical-2/R1; writing-1/F4 and its supplement | Choose `H` from Adelic A.1, apply the axiomatic boundary proof to that choice, and quantify over supported local functionals and the allowed nonzero inputs. No expectation is inserted into the local inequality. |
| mathematical-1/F3; mathematical-2/R3 | Name Kozomora's proof and its relevant lemmas. Make the negative coefficient indices and `C_0=0` explicit. |
| writing-1/F2–F3 | Define the set of distinct occupied sites and the counting-table coefficients at first use. |
| mathematical-2/R2 | Explicitly require a quotient basis. Describe the rank equality as independence modulo relations, preserving the separate spanning premise. |
| root/F1, supported by mathematical-2/R4 and writing-1/F5 | State an `F`-linear additive category and zero cross-fiber Hom spaces. The literal initial phrase “no morphisms” omitted the ever-present zero morphism. The intended matrix-block argument is unchanged. |

The four repaired document hashes are recorded in [validation.json](validation.json). Both mathematical readers and the writing reader inspected those exact versions. Source code and retained outputs did not change after the complete test run.

## Challenges and replies

| Challenge | Disposition | Challenger's reply |
|---|---|---|
| mathematical-2/CH1, also named mathematical-2-challenges/CH1 | Mathematical 1 sustained the correction: its independent length-eight scan extended the **documented default** of seven, while the retained reference already checked eight. No result or independent execution changed. | Mathematical 2 accepted the correction. Resolved. |
| mathematical-1/CH1 against mathematical-2/R2 | Mathematical 2 narrowed its proposed “basis condition”: the rank equality establishes independence; a quotient basis must also span. | Mathematical 1 accepted the disposition and inspected the repaired sentence. Resolved. |
| writing-1/C1 against mathematical-2/R2 | The same narrowing was explicitly addressed to the writing referee under its separate identifier. | Writing 1 accepted. Its reply also clarifies that a spanning test concerns the prequotient chain space, which may be a proper ambient subspace. Resolved. |

The label mathematical-2-challenges/CH2 records the accepted incoming mathematical-1/CH1 qualification; it is not a fourth independent challenge. The initial reports were not rewritten. The challenge and reply files preserve both the original wording and the corrections.

The factual draw selected Q1 from the six questions fixed before filing. The exact integer calculation gives a left-inverse composite `I_3` for both axis lengths 3 and 4, agreeing with the two filed proofs. [spot-check.json](spot-check.json) records all matrices and the initial Python Boolean-conversion error, corrected without changing the mathematical computation.

## Completion and participation

All nine required filings arrived before their deadlines. The reply stage closed at 20:34:34 UTC on 17 December 2026, when the final reply arrived. All actual challenges received dispositions and reasoned replies. No seat maintained dissent and no filing is missing.

| Seat | Initial report | Peer challenge | Disposition/reply | Charged stages | Final participation score |
|---|---|---|---|---|---:|
| Mathematical 1 | Filed | Filed | Filed | None | 0 |
| Mathematical 2 | Filed | Filed | Filed | None | 0 |
| Writing 1 | Filed | Filed | Filed | None | 0 |

The complete suite passed with **693 passed, 19 skipped**, including 57 new focused tests. The optional SageMath and Dask skips and the single third-party pytest warning are recorded in [validation.json](validation.json). The independently reproduced reports, proofs, counterexamples, and preserved review exchange support the final acceptance.
