# Initial mathematical-writing report — writing-1

Retain the present organization and mathematical qualifications. The principal editorial repair is to harmonize the base-two geometric notation across the linked documents; two small local definition additions would also help. The arithmetic bounds have the pointwise interpretation supported by the cited source. This writing report identifies no mathematical blocker and does not certify the central claims assigned to the mathematical referees.

## Identity and independence

- Seat: writing-1; agent /root/geometry_prose_review.
- Frozen note: *Tensor geometry of fibers and diagonal boundaries*, together with its API page and the two experiment guides.
- Snapshot manifest SHA-256: 3294d86b87f18c79d4bb37d966be0bc0dbcfe3d3a6635d2510c5a9638e47bed4.
- Base commit: 1764010f99ca554dd2fc0e5fe1d578c29d052d33.
- Identity verified: the repository HEAD is that commit; all 14 manifest entries and the complete snapshot file set matched at 2026-12-17 20:26:28 UTC.
- During review, other executions briefly created unmanifested Python bytecode caches. The coordinator removed them. No manifest-listed bytes changed, and the final complete-file-set check matched.
- No peer report was opened before this filing. No repository or snapshot source was edited.

I personally read the supplied sources/klr.txt: §1, printed pp. 1–6; §4, pp. 9–10; and §§15–17, pp. 31–36. The text identifies itself as Knuth, Larrabee, and Roberts's Stanford report based on the autumn 1987 course. Page references here are printed pages, not PDF indices. Section 17 is an OCR rendering of Knuth's handout; the passages used are legible in substance, and no exact quotation from that OCR is relied upon.

## Actual outline and dependencies

The central question is how the existing diagonal array boundary interacts with placed-tensor geometry, coefficient norms, fiber arithmetic, and chain homology. The note distinguishes those measurements and supplies explicit formulas and examples, while the guides explain their finite computational witnesses.

### Research note

| Existing section, in order | Mathematical function and prerequisites |
|---|---|
| Opening paragraph | States the geometric, metric, and homological questions and explains the role of fibers. |
| Finite fibers and their tensors | Defines incidence, relation, Gram, and pair-groupoid objects; derives the two geometric fiber formulas using the shared-label and direct-sum rules. |
| Geometric conventions | Fixes sites, normalized width, local maps, base-two \(G\), direct sums, zero values, and the natural-log conversion. |
| Faces, degeneracies, and the diagonal boundary | Defines the fixed-offset chain groups and unaugmented boundary; distinguishes individual local faces from their alternating sum; proves the diagonal lift's face compatibility and its failure to preserve degeneracies. |
| The operator tensor of the boundary | Defines the grouping convention and proves local equivalence with a shared label by integral coefficient extraction. |
| Sharpness when auxiliary factors are allowed | Defines uniform increase and obtains equality from a product of local input–dual pairs; then gives an ordinary input with positive increase. |
| Exact Euclidean and finite-place norms | Gives the canonical-metric spectrum and norm, explains the pattern decomposition, and proves the maximum-norm formula from integral entries. |
| Arithmetic local bounds | Applies the cited operation inequality to the geometric increase and the two operator norms, in natural-log units. |
| Hermitian metrics, averaging, and Gram operators | Separates the site metric from coefficient metrics; defines adjoints, weighted fiber masses, averaging, and the two-site local matrix formula. |
| Boundary and Gram formation | Supplies counterexamples to Gram and averaging compatibility and distinguishes duplication from adjunction. |
| Dependence on the ordered presentation | Exhibits an order-sensitive boundary value and explains the effect of padding on degree. |
| Integral contraction and genuine homology | Gives an integral contraction and its exactness consequences; separates Gram torsion and modular Hodge kernels from homology. |
| Metrics on generated complexes | Distinguishes Moore and cycle projections; gives the induced subspace and quotient metrics. |
| Computation | Identifies the reusable implementations and the scope of their closed formulas. |
| References | Gives the sources' mathematical roles. |

The main chain of dependencies is: the placed-tensor rules and deletion-matrix independence imply Proposition 1; Proposition 1 and local contraction imply Proposition 2; Proposition 2 and the two operator norms imply (11). The integral contraction proves ambient exactness independently of the Gram calculations. These dependencies are visible in the current order.

### API guide

| Existing section, in order | Function |
|---|---|
| Opening description | States the implemented object families and distinguishes prices from flattening ranks. |
| Finite fibers | Gives input conventions, constructors, fiber formulas, and the meaning of positive weights. |
| The diagonal lift and the existing boundary | Specifies the lift, its compatibility limits, dense reference matrices, and operator-tensor grouping. |
| Hermitian matrices | Gives metric-aware calls, adjoints, singular values, and the natural-log local formula. |
| Integral and finite-place calculations | Gives exact-field ranks, Smith invariants, rational diagonal prices, and zero conventions. |
| Reproducible studies | Links the explanatory documents. |

### Boundary experiment guide

| Existing section, in order | Function |
|---|---|
| Opening description | Identifies the existing operators and the measured invariants. |
| Running the study | Gives dependencies, invocation, fixed inputs, output location, and reproducibility conventions. |
| Faces and the alternating boundary have different costs | Explains local monotonicity, the sum bound, and the ordinary product-input example. |
| The boundary operator carries a shared face label | Gives coefficient extraction, mutual restrictions, the auxiliary-factor witness, and degree-zero/one-site qualifications. |
| Incidence tensors retain a matrix description | Explains the diagonal lift, Moore kernels, the failed projection comparison, face fibers, and order dependence. |
| Gram operators, arithmetic, and Hermitian checks | Explains the distinct Smith, Gram, spectral, adjoint, and metric calculations. |

### Fiber experiment guide

| Existing section, in order | Function |
|---|---|
| Opening description | States the enumeration and the role of independent coefficient checks. |
| Objects and maps | Defines the avoidance class, component class, singleton-deletion map, and its fibers. |
| Compression of indecomposable permutations | Defines the second map, states its fiber count, and explains why it is distinct from singleton deletion. |
| Geometric moments | Defines the relation tensor and moment function, derives the counting series, and compares fibers with equal flattening ranks. |
| Hermitian masses | Distinguishes amplitudes, sums, and squared masses and gives an exact projector example. |
| Integral multiplicities and prime torsion | Defines Gram cokernels and torsion layers, derives their series and exponent, and gives local-price formulas. |
| A finite occupancy-profile example | Gives the labeled-function map, its exact fiber sizes, and the passage from profiles to a statistic fiber. |
| Reproduction and output | Gives the enumerated bounds, outputs, count table, and commands. |

No alternative outline is warranted. In particular, the early fiber formulas motivate the later formal convention block; their placement is compatible with §4 of the governing source, which permits some definition details to follow the motivating action.

## Findings and recommendations

| Identifier | Anchor | Reader's difficulty | Source principle or rationale | Recommended action |
|---|---|---|---|---|
| writing-1/F1 | API, “Finite fibers,” display beginning \(H(T_f)=W\log_2\cdots\); boundary guide, all geometric displays using \(H\); compare research note, “Geometric conventions” | The research note reserves \(G\) for base two and \(H=(\ln2)G\) for natural units, but two linked guides call the binary quantity \(H\). A reader carrying notation across the links can introduce a factor of \(\ln2\). | KLR §1, point 14, printed p. 3: keep notation consistent for the same object. | Harmonize the guides on \(G\) for the binary quantity. This is a documentation consistency repair, not a claim that their displayed numerical formulas are false. |
| writing-1/F2 | Boundary guide, “The boundary operator carries a shared face label,” first display involving \(S\) | \(S\) first appears in the exact price formula without being named in this guide. The distinction between axes and distinct sites matters when several axes share a site. | KLR §1, point 11, p. 2: introduce variables at least informally; point 17, p. 3: remove ambiguity in reading order. | Name \(S\) in the preceding grouping sentence, with coincident sites counted once. |
| writing-1/F3 | Fiber guide, “Objects and maps”; later endpoint formula and final count table | \(b_n\) is explicitly defined, whereas \(a_n\) and \(j_n\) are left to the conventional inference from \(\mathcal A_n\) and \(J(x)\). This is readily inferable, but the table is easier to use with explicit definitions. | KLR §1, point 11, p. 2. The choice to make these conventional abbreviations explicit is a minor editorial recommendation. | Define the coefficients in the existing counting-series sentence; no extra paragraph or section is needed. |
| writing-1/F4 | Research note, “Arithmetic local bounds,” immediately before (11) | The reference to “the local functionals” inherits the source's support quantifier, but a reader consulting this subsection alone may wonder whether the displayed bound is pointwise or averaged. | Source/adelic.tex, Theorem A.1(4) and the paragraph immediately after the theorem; KLR §1, points 5 and 11. | Optional clarification of the inherited quantifiers. The original pointwise bound is supported; no expectation should be inserted. |

### Evidence and limits of F1

The research note explicitly defines \(G\) in base two and \(H=(\ln2)G\). The API's fiber formula and every \(H\)-display in the boundary guide use base-two units. The retained boundary JSON confirms “base-two units” for spectral prices and “natural logarithms” for the separate matrix local invariant; the implementation of fiber_euclidean_price divides its natural-log evaluation by \(\log 2\).

The source Euclidean paper itself uses the letter \(H\) for its base-two assignment: Theorem 1.1, printed p. 2, and §2, printed p. 7. Thus the guides are individually understandable and follow that source's notation. The objection is specifically to the incompatibility among the linked project documents after the research note has adopted \(G/H\) to distinguish units. Standardizing on the note's convention fixes that incompatibility without changing a value.

### Evidence and limits of F4

The supplied adelic source states that its logarithms are natural, gives a distribution of local functionals at each place, and says that the individual rules hold throughout the supports. Part 4 bounds the uniform increase for a \(K\)-linear operation. The definition immediately before the theorem includes arbitrary extra legs and nonzero inputs. Therefore (11) is a pointwise statement for every supported local functional and every such input over the completion. Only the separate global comparison in Part 3 uses expectations.

The note already states \(K\) totally imaginary, \(\lambda>0\), and the canonical Euclidean/maximum coefficient norms; the positive-degree hypothesis is inherited from (8), (10), and Proposition 2 and is reiterated after (11). The following sentence correctly distinguishes separately sharp ingredients from sharpness of their sum. F4 is not a mathematical error finding.

## Definition, type, and convention audit

| Item | Location and assessment |
|---|---|
| Incidence versus relation tensor | \(P_f:\mathbb F^X\to\mathbb F^Y\) and \(T_f\) are introduced together; the core factor is explicitly first. The guides preserve the same order. Retain. |
| Sites versus tensor axes | The research note explicitly groups factors at one site and defines \(S=\{x_a\}\) in Proposition 1. Its proof addresses repeated sites. The API says input and output are at the same site. Only the local naming addition in F2 is proposed. |
| \(W\), \(d\), and geometric units | The fiber section introduces the meaning of \(W\) and \(d\) before using them; the following section supplies the Gaussian normalization and two-/three-site interpretations. This is adequate definition order. Apply F1 to the two guides. |
| Degree zero and width zero | The note defines \(C_{-1}=0\), \(B_0=0\), restricts the nonzero boundary propositions to \(p\ge1\), and excludes degree zero from the norm formulas. Width zero is treated separately. The boundary guide explicitly mentions both degree zero and the one-site value. Retain these qualifications. |
| Ordinary inputs versus auxiliary factors | The supremum in Proposition 2 permits arbitrary auxiliary factors. The witness specifies that the boundary acts only on the original input factors. The guide additionally gives the scalar-output obstruction without auxiliaries in degree one. This is a substantive distinction; do not remove it as repetition. |
| “Choi tensor” | The note immediately specifies unnormalized coefficient reshaping and output/input-dual grouping. It does not leave normalization to a quantum-information convention. Retain. |
| Diagonal lift and Moore objects | The lift is typed; face commutation establishes restriction to Moore kernels and their \(d_0\) differential. The all-ones example separately shows failure of projection commutation and of descent through degenerate tensors. These are different assertions with an explicit witness. Retain. |
| Adjoint and coboundary | The note defines conjugate transpose, then metric adjoint, and exhibits duplication versus zero insertion. The guide gives the corresponding matrix example. No terminology repair is needed. |
| Gram cokernel versus homology | The integral contraction, saturated image argument, Gram torsion example, modular Hodge warning, and fixed-lattice example each serve a different inference. The note does not identify these cokernels with chain homology. Retain. |
| Generated subspace versus quotient metric | Equations (18)–(19) type the lift and relation matrices and explain their different roles. The qualification about quotient lifts is needed to prevent an unwarranted ambient-chain interpretation. Retain. |
| Arithmetic quantifiers | The cited theorem supports a local pointwise bound, including auxiliary factors. The source's expectation belongs to its global statement. F4 makes the existing reading explicit, if desired. |
| Counting symbols | \(\mathcal A_n,\mathcal J,\mathcal B,J,B,b_n\) are introduced in reading order. F3 supplies the remaining conventional coefficient names rather than alleging an absent definition of the combinatorial classes. |
| Prime versus degree notation | The letter \(p\) is locally scoped in the relevant sections. The API's prime-place formulas and the boundary's degree formulas have sufficient surrounding explanations; no mechanical renaming is proposed. |

The complete prose pass found introductions, definitions, proofs, comparisons, examples, and computational instructions with recognizable mathematical functions. In particular, the negative statements about general tensor evaluation, metric changes, normalization, and homology limit concrete inferences made nearby; they should not be deleted merely because they are negative.

## Exact replacement wording

### F1 — harmonize binary geometric notation

In the API fiber display, replace \(H(T_f)\) by \(G(T_f)\). Use this lead-in:

> For fiber sizes \(r_y\), the relation tensor is \(T_f=\sum_x e_{f(x)}\otimes e_x\otimes e_x\). Write \(G\) for its geometric price in base-two units. Its three-site price is
>
> \[
> G(T_f)=W\log_2\sum_y r_y^{d/W},\qquad 0\le d\le W.
> \]

In the boundary guide, replace the mathematical functional \(H\) by \(G\) in the geometric displays, including every occurrence on both sides and inside the exponential in the direct-sum bound. Replace its first geometric lead-in with:

> Write \(G\) for geometric price in base-two units. A face deletes the same coordinate index on every axis and is a tensor product of local coordinate projections, so
> \[
> G(d_iT)\le G(T).
> \]

Keep \(P_{\infty,\lambda}\), all natural logarithms, Hodge terminology, implementation identifiers, and numerical data unchanged. The repaired sum bound is

\[
G(\partial T)\le W\log_2\sum_{i=0}^{m-1}2^{G(d_iT)/W}
\le G(T)+W\log_2m.
\]

This replacement preserves the existing hypotheses \(W>0\), the number of faces, and the treatment of zero faces.

### F2 — name the site set at its first use

Replace the sentence introducing the operator tensor in the boundary guide by:

> Let \(S\) be the set of sites occupied by the axes, with coincident sites counted once. The operator tensor, with each output/input-dual pair grouped at its original site, is

Keep the following display unchanged apart from F1's notation harmonization. This names the existing set and does not introduce a distinct-site hypothesis.

### F3 — define the count-table coefficients

Replace the counting-series sentence in the fiber guide with:

> Write \(J(x)=\sum_{n\ge0}j_nx^n\) and \(B(x)=1/(1-J(x))=\sum_{n\ge0}b_nx^n\) for their counting series, and put \(a_n=|\mathcal A_n|\).

The existing preceding sentence identifies the classes counted by \(J\) and \(B\), so this replacement defines all three numerical columns without repeating the class definitions.

### F4 — optional explicit pointwise scope

Replace the sentence immediately preceding (11) by:

> Part 4 of that theorem applies to every local functional in the support of its distribution. For \(p\ge1\) and every nonzero placed input \(U\) over \(K_v\), allowing arbitrary auxiliary factors on which \(B_p\) acts as the identity, equations (8) and (10) give the following bounds. Here \(P_{\infty,\lambda}\) denotes a supported functional at any archimedean place.

The preceding paragraph already supplies \(K,\lambda,H\), and the geometric increase. Keep (11) and its subsequent qualification about separately exact ingredients. This wording records the source's quantifiers and changes no inequality.

## Governing-source passages actually used

- KLR §1, point 5, printed p. 2: theorem statements should usually be self-contained. Applied with judgment to the optional local-bound clarification, not as a demand to restate every prior definition.
- KLR §1, points 10–11, p. 2: connect formulas by exposition, use complementary descriptions, and introduce variables at least informally. Applied to retain the explanatory examples and to F2–F3.
- KLR §1, points 12–14 and 17, p. 3: consider the reader's current knowledge, make the prose intelligible when formulas are skimmed, use consistent notation, and avoid reading-order ambiguity. Applied to retain the present sequence and to F1–F2.
- KLR §4, printed p. 9: some aspects of definitions can follow their use in motivating action; placement requires judgment. Applied to retain the initial fiber example before the complete geometric convention block.
- KLR §15, printed pp. 31–33: constructive criticism should serve authors and readers; reports can disagree or miss an error. Applied by separating an actual notation conflict from a mathematical refutation.
- KLR §16, printed p. 34: an erroneous referee objection can reveal misleading exposition. Applied as a caution to identify the precise reading of the arithmetic scope rather than manufacture an expectation error.
- KLR §17, printed p. 36, Knuth's handout: technical accuracy, intelligibility, and a useful separate report. Applied by preserving hypotheses and keeping proposed edits outside the snapshot.

These are paraphrases and applications of the personally read passages. The report format and reciprocal-review procedure are skill instructions, not claims about requirements imposed by the book.

## Scope

All prose in the research note, API guide, and both experiment guides was read. The relevant theorem statement and conventions in sources/adelic.tex, the opening theorem and logarithm conventions in sources/euclidean.txt, the price implementation, and retained JSON unit labels were inspected. I did not independently referee the complete cited research papers, verify the OEIS-linked proof, run the experiments, or certify C1–C5. Those mathematical checks remain with their assigned readers. No rendering or compilation check was performed, and no layout defect is asserted.

This is the initial independent filing. Proposed source changes remain in this report pending the peer-challenge stage.

