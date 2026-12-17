# Mathematical referee 2 — peer challenges and revision check

The mathematical recommendation remains acceptance of C1–C5, conditional on the cited tensor-price existence theorems. The peer exchange produced one accepted correction to a verification description and one accepted refinement of my proposed quotient-basis wording. Neither changes a theorem or displayed formula. The coordinator's four-file documentation repair resolves the outstanding wording points.

## Identity and reports read

This stage concerns the frozen manifest with SHA256 `3294d86b87f18c79d4bb37d966be0bc0dbcfe3d3a6635d2510c5a9638e47bed4`. Its fourteen files remain the original review object. The repaired working-copy documents were inspected separately by a four-file Git diff against commit `4689da4eff836b98cd767546ed172218c6e13e57`.

I read both `mathematical-1.md` and `writing-1.md` after the independent stage closed. The initial `mathematical-2.md` has not been rewritten. This report records the corrections, stable finding identifiers, and review of the subsequent proposed wording.

## Challenge CH1 — mathematical-1 verification description

**Attributed challenge:** `mathematical-1.md`, C5, describes its `max_n=8, mesh_max=8` run as extending the “retained default raw mesh scan” by one length. The actual retained `reference_n8.json` already records `max_n=8, mesh_max=8`. The documented default command uses `mesh_max=7`.

The accurate statement is that the run extends the **documented default**, not the retained reference. I independently read the retained JSON parameters and reproduced its parsed contents during the initial review. Referee 1 accepted this correction in the peer exchange and will preserve the original report while recording the correction in the addendum.

This is a verification-provenance correction, not a challenge to the enumerated counts, structural bijections, prime layers, exponent formula, or mathematical recommendation. The new fiber-guide sentence explicitly identifying the retained length-eight mesh check is accurate.

## Challenge CH2 — refinement of mathematical-2/R2

**Accepted challenge from mathematical-1's referee:** the condition

\[
\operatorname{rank}[R_p\ L_p]
=\operatorname{rank}R_p+\operatorname{cols}L_p
\]

ensures that the chosen representatives are independent modulo the relations. By itself it does not ensure that they span the intended quotient. For example, in `C^3`, `R=e_1` and `L=e_2` satisfy the rank equality but omit the quotient direction represented by `e_3`.

My initial R2 suggested that rank equality as an explicit “basis condition.” That terminology needs the additional spanning hypothesis when read on its own. The precise replacement is:

> Let the columns of `L_p` project to a basis of `V_p/im(R_p)`.

Equivalently, require both `im[R_p L_p]=V_p` and the displayed rank equality. Here `V_p` is the chain space before taking the quotient, with its induced ambient metric. Independence alone is enough for the pullback in (19) to be positive definite on the represented subspace, but spanning is needed to call it the metric on the full quotient in those coordinates.

The coordinator's revised sentence explicitly assumes that the columns represent a basis of the quotient, then labels the rank equality as independence modulo relations. That resolves this challenge. Formula (19) and the initial mathematical conclusion remain unchanged.

## Attributed no-challenge: mathematical-1.md

Apart from CH1, I have no challenge to referee 1's mathematical analysis of C1–C5 or its requested revisions. Its integer split maps, ancillary-factor witness, gap-complex argument, finite-place interval argument, Moore-kernel distinction, integral contraction, and cyclic-group calculations agree with the direct proofs in my initial report. It appropriately limits the audit of the two external tensor-price theorems to their statements and application.

Its three proposed repairs are supported: harmonize binary geometric notation; identify the adelic theorem's selected geometric functional; and give the author and title of the A289587 proof. None requires changing a mathematical value or weakening the stated conclusions.

## Attributed no-challenge: writing-1.md

I have no challenge to findings `writing-1/F1` through `writing-1/F4` or their exact replacement text.

- **F1:** the research note's `G/H` distinction conflicts with binary `H` in the API and boundary guide. Replacing only the binary functional by `G`, including its occurrence in the exponent of the sum bound, preserves the formulas and removes a genuine cross-document ambiguity.
- **F2:** defining `S` as the set of occupied sites, with repeated sites counted once, preserves Proposition 1's grouping convention and adds no distinct-site assumption.
- **F3:** writing the counting-series coefficients explicitly defines the table entries without changing either combinatorial class or generating series.
- **F4:** the pointwise scope is correct. The paragraph following Adelic A.1 explicitly extends the individual rules throughout the supports of the distributions. Part (4) bounds uniform increase, and the definition of uniform increase permits arbitrary idle legs. Expectations occur in the separate global comparison, not in (11). The proposed wording must not acquire an expectation symbol.

F4 and my R1 address related but separate points: F4 makes the supported-local-functional quantifier explicit, while R1 fixes the choice of geometric `H`. Combining them is appropriate. The coordinator's revised arithmetic paragraph does so.

## Coordinator wording issue: zero Hom spaces

**Confirmed repair, attributed to the coordinator's question:** replace “have no morphisms between different fibers” with “have zero Hom spaces between different fibers,” and name the ambient category as `F`-linear and additive.

The original wording is literally unsuitable for an additive category, since a zero morphism always exists between any two objects. The intended hypothesis is

\[
\operatorname{Hom}(E_x,E_{x'})=0
\quad\text{whenever } f(x)\ne f(x').
\]

Together with mutual isomorphism inside each fiber and `End(E_x)` equal to the scalar algebra `F`, it gives the claimed decomposition. Choose a representative in each fiber and isomorphisms to the other objects. The Hom spaces within that fiber become matrix entries over `F`, composition becomes matrix multiplication, and the zero cross-fiber Hom spaces remove all off-block entries. Thus

\[
\operatorname{End}\left(\bigoplus_{x\in X}E_x\right)
\cong\prod_{y\in Y}\operatorname{Mat}_{r_y}(\mathbb F).
\]

The revised working-copy sentence states precisely these categorical conventions. No additional categorical generalization is required for the note's purpose.

## Stable finding index and disposition

| Stable identifier | Original or new anchor | Disposition after peer exchange and repair |
|---|---|---|
| `mathematical-2/R1` | Initial report, C2, “Minor repair R1” | Resolved. The revised paragraph selects `H` from A.1, defines `G=H/ln 2` there, applies the axiomatic proof to that choice, and specifies supported local functionals, positive degree, arbitrary allowed auxiliary factors, and archimedean-place notation. |
| `mathematical-2/R2` | Initial report, C4, “Minor repair R2” | Resolved with CH2's refinement. Quotient basis is explicitly assumed; the rank equality is correctly described as independence modulo relations. Returning a relation basis from a future metric API remains an optional implementation enhancement, not a requirement imposed on the existing APIs. |
| `mathematical-2/R3` | Initial report, C5, “Minor repair R3” | Resolved. The guide names Kozomora, the title, date, and relevant lemmas, and specifies the negative-index and `C_0=0` conventions. |
| `mathematical-2/R4` | New coordinator-originated categorical wording issue | Resolved. The text now says `F`-linear additive category and zero cross-fiber Hom spaces. |
| `mathematical-2-challenges/CH1` | Referee 1's description of its length-eight run | Accepted by referee 1; correction belongs to its challenge-stage addendum. The guide now distinguishes the documented default from the retained reference parameters. |
| `mathematical-2-challenges/CH2` | Referee 1's objection to my standalone rank-condition wording | Accepted here. The refined R2 is reflected in the working-copy sentence. |

## Revised-document recommendation

I inspected the actual diff for the research note, API guide, boundary guide, and fiber guide. Its changes are limited to the reviewed definitions, notation, source attribution, reference-report parameters, source quantifiers, and categorical wording. The inequalities, tensor formulas, prime-layer and exponent formulas, normalization qualifications, and homological claims are preserved.

The repaired documentation is mathematically acceptable within the reviewed scope. No additional source-code change or mathematical repair is requested. This remains a conditional application audit of the cited tensor-price theorems, not a full referee certification of those external manuscripts.

Filed at 2026-12-17 20:33 UTC, before the 20:35 UTC peer-challenge deadline.
